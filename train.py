"""
Train a YOLO11 segmentation model locally and save the best weights.

Folder layout (relative to this file):
    data/<your_roboflow_export>.zip   <- dataset zip (YOLO11 / YOLOv8 export, segmentation polygons)
    models/best.pt                    <- created after training (the previous file is backed up first)
    runs/<name>*/                     <- Ultralytics training output + test_metrics.json

Typical use:
    python train.py --zip data/overtake_v3.zip --fresh --model yolo11s-seg.pt --epochs 100 --patience 30 --name overtake_s --save-as models/best_s.pt
    python train.py --zip data/overtake_v3.zip --fresh --model yolo11n-seg.pt --epochs 100 --patience 30 --name overtake_n --save-as models/best_n.pt
    python train.py --resume runs/overtake_s/weights/last.pt
"""
import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP = ROOT / "data" / "Traffic Car Segmentation.v4-full-rgb-version.yolov11.zip"
DATASET_DIR = ROOT / "data" / "dataset"
MODELS_DIR = ROOT / "models"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def pick_device():
    """CUDA GPU if available, then Apple Silicon, otherwise CPU."""
    import torch

    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def find_yaml(folder: Path):
    for name in ("data.yaml", "data.yml"):
        matches = sorted(folder.rglob(name))
        if matches:
            return matches[0]
    return None


def prepare_dataset(zip_path: Path, dataset_dir: Path, fresh: bool = False) -> Path:
    """Unzip the dataset and write a data_local.yaml with correct absolute paths.

    The original data.yaml from the zip is left untouched.
    fresh=True deletes dataset_dir first, so the zip is ALWAYS re-extracted.
    """
    if fresh and dataset_dir.exists():
        print(f"--fresh: deleting old dataset folder {dataset_dir}")
        shutil.rmtree(dataset_dir)

    if find_yaml(dataset_dir) is None:
        if not zip_path.exists():
            sys.exit(
                f"Dataset zip not found: {zip_path}\n"
                "Put it there, or pass --zip /path/to/dataset.zip"
            )
        print(f"Extracting {zip_path.name} ...")
        dataset_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dataset_dir)
    else:
        print(f"NOTE: reusing the dataset already extracted in {dataset_dir}.\n"
              "      If you downloaded a NEW dataset version, run again with --fresh.")

    src_yaml = find_yaml(dataset_dir)
    if src_yaml is None:
        sys.exit(f"Could not find data.yaml inside {dataset_dir}")

    base = src_yaml.parent.resolve()
    with open(src_yaml, "r") as f:
        config = yaml.safe_load(f)

    # Roboflow exports often use "../train/images", which only resolves correctly
    # from some locations. Try the entry as written, then with leading "../" removed.
    for split in ("train", "val", "test"):
        entry = config.get(split)
        if not entry:
            continue
        stripped = str(entry)
        while stripped.startswith(("../", "..\\")):
            stripped = stripped[3:]
        resolved = next(
            ((base / c).resolve() for c in (str(entry), stripped) if (base / c).exists()),
            None,
        )
        if resolved is None:
            if split == "test":
                config.pop("test")  # test split is optional
                continue
            sys.exit(f"Could not locate '{split}' images (data.yaml says: {entry}) under {base}")
        config[split] = resolved.as_posix()

    config["path"] = base.as_posix()
    out_yaml = base / "data_local.yaml"
    with open(out_yaml, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Dataset ready. YAML: {out_yaml}")
    return out_yaml


def class_names(config):
    names = config["names"]
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def summarize(config) -> dict:
    """Print images per split and instances per class, and flag problems that would ruin a training run."""
    names = class_names(config)
    print(f"\nClasses ({len(names)}): {', '.join(names)}")
    rows, warnings, fractions = {}, [], {}
    for split in ("train", "val", "test"):
        img_dir = config.get(split)
        if not img_dir:
            print(f"  {split:5}: not in data.yaml")
            continue
        img_dir = Path(img_dir)
        images = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT]
        label_dir = img_dir.parent / "labels"
        counts, no_label, boxes_only, fr = [0] * len(names), 0, 0, []
        for im in images:
            lf = label_dir / (im.stem + ".txt")
            if not lf.exists() or lf.stat().st_size == 0:
                no_label += 1
                continue
            for line in lf.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                c = int(float(parts[0]))
                if 0 <= c < len(names):
                    counts[c] += 1
                else:
                    warnings.append(f"{split}: class id {c} is outside the {len(names)} classes in data.yaml")
                vals = [float(v) for v in parts[1:]]
                if len(parts) <= 5:
                    boxes_only += 1
                    if len(vals) == 4:
                        fr.append(vals[2] * vals[3])            # normalised w * h
                elif len(vals) >= 6:
                    xs, ys = vals[0::2], vals[1::2]
                    fr.append((max(xs) - min(xs)) * (max(ys) - min(ys)))
        rows[split] = (len(images), counts)
        fractions[split] = sorted(fr)
        if no_label:
            warnings.append(f"{split}: {no_label} image(s) have no labels")
        if boxes_only:
            warnings.append(f"{split}: {boxes_only} label line(s) are boxes, not polygons (segmentation needs polygons)")

    print(f"\n{'split':8}{'images':>8}   " + "  ".join(f"{n[:9]:>9}" for n in names))
    for split, (n_img, counts) in rows.items():
        print(f"{split:8}{n_img:>8}   " + "  ".join(f"{c:>9}" for c in counts))
    total = sum(n for n, _ in rows.values())
    print(f"\nTotal images in the splits: {total}")

    # objects per image and how much of the picture a typical object fills
    stats = {}
    for split, (n_img, counts) in rows.items():
        fr = fractions[split]
        stats[split] = (sum(counts) / max(n_img, 1), fr[len(fr) // 2] if fr else 0.0)
        print(f"  {split:6}: {stats[split][0]:.2f} objects per image, typical object fills {stats[split][1] * 100:.0f}% of the image")

    critical = []
    if "train" in rows:
        tr = rows["train"][1]
        empty = [n for n, c in zip(names, tr) if c == 0]
        if empty:
            critical.append(f"no training examples at all for: {', '.join(empty)} (the model can never detect them)")
        opi, med = stats["train"]
        if med >= 0.9 and opi < 1.3:
            critical.append("every image holds ONE object that fills the whole frame: these are isolated crops "
                            "(Roboflow 'Isolate Objects'), not full road scenes. A model trained on them will not "
                            "find vehicles in a real camera view.")
        few = [f"{n} ({c})" for n, c in zip(names, tr) if 0 < c < 30]
        if few:
            warnings.append("very few training examples: " + ", ".join(few))
    for split in ("val", "test"):
        if split in rows:
            empty = [n for n, c in zip(names, rows[split][1]) if c == 0]
            if empty:
                warnings.append(f"{split}: no examples of {', '.join(empty)}, so these classes cannot be evaluated")
    print("(If Roboflow augmentation was ON, the train count is larger than the number of original photos.)")
    for w in sorted(set(warnings)):
        print("WARNING:", w)
    for c in critical:
        print("CRITICAL:", c)
    return {"total": total, "problems": warnings, "critical": critical, "rows": rows}


def evaluate_on_test(YOLO, weights: Path, data_yaml: Path, imgsz, device, run_dir: Path):
    """Evaluate the best weights on the TEST split and save the numbers as JSON."""
    cfg = yaml.safe_load(open(data_yaml))
    if not cfg.get("test"):
        print("\nNo test split in data.yaml; skipping test evaluation.")
        return
    print("\n=== Evaluating the best weights on the TEST split ===")
    m = YOLO(str(weights)).val(data=str(data_yaml), split="test", imgsz=imgsz, device=device,
                               project=str(ROOT / "runs"), name=Path(run_dir).name + "_test", plots=True)
    out = {}
    try:
        out["summary"] = {k: round(float(v), 4) for k, v in m.results_dict.items()}
        names, per = m.names, {}
        for i, c in enumerate(m.ap_class_index):
            p, r, ap50, ap = m.seg.class_result(i)
            per[names[int(c)]] = {"precision": round(float(p), 3), "recall": round(float(r), 3),
                                  "mask_AP50": round(float(ap50), 3), "mask_AP50-95": round(float(ap), 3)}
        out["per_class_mask"] = per
    except Exception as e:  # keep the console table even if the API differs between versions
        print(f"(Could not read the per-class numbers automatically: {e})")
    path = Path(run_dir) / "test_metrics.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Test metrics saved to {path}")


def main():
    p = argparse.ArgumentParser(description="Train YOLO11-seg and save best weights")
    p.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="dataset zip (Roboflow YOLO export)")
    p.add_argument("--fresh", action="store_true", help="delete data/dataset and re-extract the zip (use for a NEW dataset version)")
    p.add_argument("--model", default="yolo11n-seg.pt",
                   help="'yolo11n-seg.pt' (smallest), 'yolo11s-seg.pt', 'yolo11m-seg.pt' ... or 'yolo11n.pt' for plain boxes")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=8, help="960px is heavy: 8 for s-seg, 4 for m-seg, -1 = auto")
    p.add_argument("--workers", type=int, default=4, help="dataloader workers (use 0 if you hit errors on Windows)")
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--copy-paste", type=float, default=0.3)
    p.add_argument("--close-mosaic", type=int, default=15)
    p.add_argument("--device", default=None, help="0, 'cpu', 'mps' ... (default: auto-detect)")
    p.add_argument("--name", default="overtake", help="run name inside runs/ (Ultralytics adds 2, 3 ... if it exists)")
    p.add_argument("--save-as", type=Path, default=MODELS_DIR / "best.pt", help="where to copy the best weights")
    p.add_argument("--no-test", action="store_true", help="skip the final evaluation on the test split")
    p.add_argument("--force", action="store_true", help="train even if the dataset check reports CRITICAL problems")
    p.add_argument("--resume", type=Path, default=None, help="path to a last.pt to resume an interrupted run")
    args = p.parse_args()

    from ultralytics import YOLO  # imported here so --help works instantly

    if args.resume:
        model = YOLO(str(args.resume))
        model.train(resume=True)
        data_yaml = Path(str(model.trainer.args.data))
    else:
        data_yaml = prepare_dataset(args.zip, DATASET_DIR, fresh=args.fresh)
        report = summarize(yaml.safe_load(open(data_yaml)))
        if report["critical"] and not args.force:
            sys.exit("\nNot training: fix the CRITICAL problem(s) above first (or add --force if you are sure).")
        device = args.device if args.device is not None else pick_device()
        print(f"\nTraining {args.model} on device: {device}")
        model = YOLO(args.model)
        model.train(
            data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=device, workers=args.workers, patience=args.patience,
            seed=args.seed, mosaic=args.mosaic,
            copy_paste=args.copy_paste, close_mosaic=args.close_mosaic,
            cos_lr=True, hsv_v=0.4,
            project=str(ROOT / "runs"), name=args.name,
        )

    # Ultralytics tracks the best epoch (by fitness) and writes it as best.pt
    best = Path(model.trainer.best)
    final = args.save_as
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():  # never overwrite a previous model silently
        backup = final.with_name(f"{final.stem}_prev_{time.strftime('%Y%m%d_%H%M%S')}{final.suffix}")
        shutil.move(final, backup)
        print(f"\nPrevious {final.name} backed up as {backup.name}")
    shutil.copy2(best, final)
    print(f"Best epoch weights : {best}")
    print(f"Copied to          : {final}")

    if not args.no_test:
        evaluate_on_test(YOLO, best, data_yaml, model.trainer.args.imgsz, str(model.trainer.device), model.trainer.save_dir)


if __name__ == "__main__":  # required on Windows for dataloader workers
    main()
