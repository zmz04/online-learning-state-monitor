import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image


SOURCE = {
    "name": "abhilash88/fer2013-enhanced",
    "homepage": "https://huggingface.co/datasets/abhilash88/fer2013-enhanced",
    "license": "MIT, based on FER2013",
    "files": {
        "train": "https://huggingface.co/datasets/abhilash88/fer2013-enhanced/resolve/main/train.csv",
        "validation": "https://huggingface.co/datasets/abhilash88/fer2013-enhanced/resolve/main/validation.csv",
    },
}

CLASS_ALIASES = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "sad": "sad",
    "surprise": "surprise",
    "neutral": "neutral",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Download and convert FER2013 Enhanced CSV files to ImageFolder layout.")
    parser.add_argument("--download-dir", default="downloads/fer2013_enhanced")
    parser.add_argument("--output-dir", default="datasets/FER_2013")
    parser.add_argument("--train-per-class", type=int, default=300)
    parser.add_argument("--val-per-class", type=int, default=80)
    parser.add_argument("--force", action="store_true", help="Re-download CSV files even when cached copies exist.")
    return parser.parse_args()


def download_file(url, dest, force=False):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 and not force:
        print(f"Using cached file: {dest}")
        return dest

    print(f"Downloading: {url}")
    started = time.time()

    def report(block_count, block_size, total_size):
        if total_size <= 0:
            return
        done = min(block_count * block_size, total_size)
        percent = done / total_size * 100
        sys.stdout.write(f"\r  {percent:5.1f}% {done / 1024 / 1024:7.1f}MB / {total_size / 1024 / 1024:7.1f}MB")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, reporthook=report)
    print(f"\nSaved: {dest} ({time.time() - started:.1f}s)")
    return dest


def row_to_image(row):
    pixels = row.get("pixels", "")
    values = np.fromstring(pixels, dtype=np.uint8, sep=" ")
    if values.size != 48 * 48:
        return None
    image = values.reshape((48, 48))
    return Image.fromarray(image, mode="L").convert("RGB")


def emotion_name(row):
    name = (row.get("emotion_name") or "").strip().lower()
    if name in CLASS_ALIASES:
        return CLASS_ALIASES[name]

    label = str(row.get("emotion", "")).strip()
    label_map = {
        "0": "angry",
        "1": "disgust",
        "2": "fear",
        "3": "happy",
        "4": "sad",
        "5": "surprise",
        "6": "neutral",
    }
    return label_map.get(label)


def convert_csv(csv_path, output_root, split, per_class):
    output_root = Path(output_root)
    split_root = output_root / split
    counts = {label: 0 for label in CLASS_ALIASES.values()}

    for label in counts:
        (split_root / label).mkdir(parents=True, exist_ok=True)

    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label = emotion_name(row)
            if not label or counts[label] >= per_class:
                continue

            image = row_to_image(row)
            if image is None:
                continue

            file_name = f"{label}_{counts[label]:04d}.png"
            image.save(split_root / label / file_name)
            counts[label] += 1

            if all(count >= per_class for count in counts.values()):
                break

    return counts


def main():
    args = parse_args()
    download_dir = Path(args.download_dir)
    output_dir = Path(args.output_dir)

    train_csv = download_file(SOURCE["files"]["train"], download_dir / "train.csv", force=args.force)
    val_csv = download_file(SOURCE["files"]["validation"], download_dir / "validation.csv", force=args.force)

    print("Converting CSV pixels to image folders...")
    train_counts = convert_csv(train_csv, output_dir, "train", args.train_per_class)
    val_counts = convert_csv(val_csv, output_dir, "val", args.val_per_class)

    manifest = {
        "source": SOURCE,
        "output_dir": str(output_dir),
        "train_counts": train_counts,
        "val_counts": val_counts,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "FER2013 labels are basic facial expressions, not online-learning mental states.",
    }
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    manifest_path = reports / "fer2013_enhanced_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
