import argparse, random, re, shutil, zipfile, collections, yaml, cv2
import numpy as np
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--zips", nargs="+", required=True)
ap.add_argument("--out", default="data/merged")
ap.add_argument("--split", choices=["temporal", "video"], default="temporal",
                help="temporal: inside every video, first 70%% of frames train, next 15%% val, last 15%% test (rare classes appear in all splits). "
                     "video: whole videos go to one split (strict, but rare classes live in 1-2 videos)")
ap.add_argument("--gap", type=int, default=1, help="temporal: frames dropped at each block boundary")
ap.add_argument("--keep-aug", action="store_true", help="train: keep ALL grayscale augmented copies")
ap.add_argument("--no-gray-train", action="store_true", help="ablation: no grayscale images in train")
ap.add_argument("--tries", type=int, default=60000)
a = ap.parse_args()

RF = r"_(jpg|png|jpeg)\.rf\.[0-9a-f]+$"
def frame_key(stem): return re.sub(RF, "", stem)
def group_key(stem): return re.sub(r"[_\-\.]?\d+$", "", frame_key(stem))
def frame_no(f):
    m = re.search(r"(\d+)$", f); return int(m.group(1)) if m else 0
def is_gray(path):
    im = cv2.imread(str(path))
    return im is None or float(np.abs(im[..., 0].astype(int) - im[..., 2].astype(int)).mean()) < 2

out = Path(a.out); tmp = out.parent / "_tmp"
shutil.rmtree(out, ignore_errors=True); shutil.rmtree(tmp, ignore_errors=True)

items, names = [], None
for zi, z in enumerate(a.zips):
    d = tmp / f"v{zi}"; zipfile.ZipFile(z).extractall(d)
    ymp = next(d.rglob("data.yaml")); y = yaml.safe_load(open(ymp)); base = ymp.parent
    n = y["names"]; n = [n[i] for i in sorted(n)] if isinstance(n, dict) else list(n)
    if names is None: names = sorted(set(n))
    for split in ("train", "valid", "val", "test"):
        idir = base / split / "images"
        if not idir.exists(): continue
        for img in sorted(idir.glob("*.*")):
            lf = base / split / "labels" / (img.stem + ".txt")
            lines = []
            if lf.exists():
                for ln in lf.read_text().splitlines():
                    p = ln.split()
                    if p: lines.append(" ".join([str(names.index(n[int(p[0])]))] + p[1:]))
            items.append(dict(img=img, lines=lines, pre=f"v{zi}_", name=img.name,
                              frame=frame_key(img.stem), group=group_key(img.stem), gray=is_gray(img)))
print(f"{len(items)} images read | gray: {sum(i['gray'] for i in items)} | colour: {sum(not i['gray'] for i in items)}")

by_frame = collections.defaultdict(list)
for it in items: by_frame[it["frame"]].append(it)
eval_pick = {f: sorted(l, key=lambda x: (x["gray"], x["pre"], x["name"]))[0] for f, l in by_frame.items()}
videos = collections.defaultdict(list)
for f, it in eval_pick.items(): videos[it["group"]].append(f)
print(f"{len(eval_pick)} unique frames, {len(videos)} videos")

frame_split = {}                       # frame -> train/val/test/None(gap)
if a.split == "temporal":
    for g, fs in videos.items():
        fs = sorted(fs, key=frame_no); n = len(fs)
        if n < 10:
            for f in fs: frame_split[f] = "train"
            continue
        c1, c2 = int(.70 * n), int(.85 * n)
        for k, f in enumerate(fs):
            frame_split[f] = ("train" if k < c1 - a.gap else None if k < c1 else
                              "val" if k < c2 - a.gap else None if k < c2 else "test")
else:
    gc = {g: np.zeros(len(names)) for g in videos}; gn = {g: len(fs) for g, fs in videos.items()}
    for f, it in eval_pick.items():
        for ln in it["lines"]: gc[it["group"]][int(ln.split()[0])] += 1
    tot = sum(gc.values()); N = sum(gn.values()); tgt = np.array([.70, .15, .15]); best = None
    rng = random.Random(0)
    for _ in range(a.tries):
        asg = {g: rng.choices([0, 1, 2], [.7, .15, .15])[0] for g in videos}
        if min(sum(v == k for v in asg.values()) for k in range(3)) < 2: continue
        S = np.zeros((3, len(names))); F = np.zeros(3)
        for g, k in asg.items(): S[k] += gc[g]; F[k] += gn[g]
        sc = max((np.abs(S / np.where(tot == 0, 1, tot) - tgt[:, None]) * (tot > 0)).max(), np.abs(F / N - tgt).max())
        if best is None or sc < best[0]: best = (sc, asg)
    print(f"video split: worst share drift {best[0]:.3f} (high = rare classes concentrated in few videos)")
    for g, fs in videos.items():
        for f in fs: frame_split[f] = ("train", "val", "test")[best[1][g]]

chosen = collections.defaultdict(list)
for f, it in eval_pick.items():
    if frame_split[f] in ("val", "test"): chosen[frame_split[f]].append(it)
seen_gray = set()
for it in sorted(items, key=lambda x: (x["pre"], x["name"])):
    if frame_split[it["frame"]] != "train": continue
    if it["gray"]:
        if a.no_gray_train: continue
        if not a.keep_aug:
            if it["frame"] in seen_gray: continue
            seen_gray.add(it["frame"])
    chosen["train"].append(it)

fr = {s: {i["frame"] for i in chosen[s]} for s in chosen}
assert not (fr["train"] & fr["val"]) and not (fr["train"] & fr["test"]) and not (fr["val"] & fr["test"]), "frame leak!"

cnt = {s: [0] * len(names) for s in ("train", "val", "test")}
for s in ("train", "val", "test"):
    (out / s / "images").mkdir(parents=True, exist_ok=True); (out / s / "labels").mkdir(parents=True, exist_ok=True)
    for it in chosen[s]:
        shutil.copy2(it["img"], out / s / "images" / (it["pre"] + it["name"]))
        (out / s / "labels" / (it["pre"] + it["img"].stem + ".txt")).write_text("\n".join(it["lines"]))
        for ln in it["lines"]: cnt[s][int(ln.split()[0])] += 1
yaml.dump({"path": ".", "train": "train/images", "val": "val/images", "test": "test/images",
           "nc": len(names), "names": names}, open(out / "data.yaml", "w"))
for s in ("train", "val", "test"):
    g = sum(i["gray"] for i in chosen[s])
    print(f"{s:5} {len(chosen[s]):4} images ({len(chosen[s]) - g} colour, {g} gray) | videos: {len({i['group'] for i in chosen[s]})}")
    print("     ", dict(zip(names, cnt[s])))
shutil.make_archive(str(out), "zip", out); shutil.rmtree(tmp)
print("wrote", str(out) + ".zip")