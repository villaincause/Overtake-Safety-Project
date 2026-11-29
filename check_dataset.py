"""
Check a Roboflow YOLO export BEFORE training: images per split, instances per class,
missing labels, box-only labels. Nothing is trained or changed.

    python check_dataset.py --zip data/overtake_v3.zip
    python check_dataset.py --dir data/dataset
"""
import argparse
import tempfile
from pathlib import Path

import yaml

import train


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--zip", type=Path, help="dataset zip to inspect (extracted to a temporary folder)")
    g.add_argument("--dir", type=Path, help="an already extracted dataset folder")
    args = p.parse_args()

    if args.zip:
        tmp = Path(tempfile.mkdtemp(prefix="dscheck_"))
        data_yaml = train.prepare_dataset(args.zip, tmp / "ds")
    else:
        data_yaml = train.prepare_dataset(Path("__no_zip__"), args.dir)
    train.summarize(yaml.safe_load(open(data_yaml)))


if __name__ == "__main__":
    main()
