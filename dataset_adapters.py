import argparse
import csv
import hashlib
import json
import time
from pathlib import Path


DATASETS = {
    "FER-2013": {
        "modality": "表情",
        "expected": "CSV 或按类别分文件夹的表情图片",
        "targetSamples": 300,
        "path": "FER_2013",
        "extensions": [".jpg", ".jpeg", ".png", ".csv"],
    },
    "MPII Human Pose": {
        "modality": "肢体动作",
        "expected": "姿态标注 mat/json/csv 或图片",
        "targetSamples": 300,
        "path": "MPII_Human_Pose",
        "extensions": [".mat", ".json", ".csv", ".jpg", ".jpeg", ".png"],
    },
    "TED-LIUM 3": {
        "modality": "语音",
        "expected": "音频与转写文本",
        "targetSamples": 300,
        "path": "TED_LIUM_3",
        "extensions": [".wav", ".flac", ".sph", ".stm", ".txt", ".csv"],
    },
    "KDD Cup 2010": {
        "modality": "答题行为",
        "expected": "教育行为日志 CSV/TXT",
        "targetSamples": 300,
        "path": "KDD_Cup_2010",
        "extensions": [".csv", ".txt", ".tsv"],
    },
    "Minimal_1200": {
        "modality": "四模态弱标注子集",
        "expected": "expression/pose/voice/quiz/fusion manifests",
        "targetSamples": 1200,
        "path": "Minimal_1200",
        "extensions": [".csv", ".png", ".wav"],
    },
}


CACHE_DIR = Path(".cache/dataset_adapters")


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect local dataset folders with cache and batch loading.")
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--output", default="reports/dataset_manifest.json")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def cache_key(path):
    resolved = str(Path(path).resolve()).encode("utf-8", errors="ignore")
    return hashlib.sha1(resolved).hexdigest()


def directory_fingerprint(path):
    if not path.exists():
        return {"exists": False}
    latest_mtime = 0.0
    file_count = 0
    total_size = 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        try:
            stat = item.stat()
        except OSError:
            continue
        file_count += 1
        total_size += stat.st_size
        latest_mtime = max(latest_mtime, stat.st_mtime)
    return {
        "exists": True,
        "file_count": file_count,
        "total_size": total_size,
        "latest_mtime": round(latest_mtime, 3),
    }


def load_cache(path, fingerprint):
    cache_path = CACHE_DIR / f"{cache_key(path)}.json"
    if not cache_path.exists():
        return None
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if cached.get("fingerprint") == fingerprint:
        payload = cached.get("payload")
        if isinstance(payload, dict):
            payload["cache"] = "hit"
            return payload
    return None


def save_cache(path, fingerprint, payload):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{cache_key(path)}.json"
    cache_path.write_text(
        json.dumps(
            {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "fingerprint": fingerprint,
                "payload": payload,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def iter_csv_batches(path, batch_size=5000):
    delimiter = "\t" if path.suffix.lower() in [".tsv", ".txt"] else ","
    with open(path, "r", newline="", encoding="utf-8-sig", errors="ignore") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        batch = []
        for row in reader:
            batch.append(row)
            if len(batch) >= batch_size:
                yield batch, reader.fieldnames or []
                batch = []
        if batch:
            yield batch, reader.fieldnames or []


def count_rows_in_batches(path, batch_size=5000):
    rows = 0
    columns = []
    try:
        for batch, fieldnames in iter_csv_batches(path, batch_size=batch_size):
            rows += len(batch)
            if fieldnames and not columns:
                columns = list(fieldnames)
    except Exception:
        return {"rows": 0, "columns": [], "readable": False}
    return {"rows": rows, "columns": columns, "readable": True}


def scan_files(path, extensions):
    counts = {extension: 0 for extension in extensions}
    total = 0
    csv_like = []
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        suffix = item.suffix.lower()
        if suffix in counts:
            counts[suffix] += 1
            total += 1
            if suffix in [".csv", ".txt", ".tsv"]:
                csv_like.append(item)
    return counts, total, csv_like[:20]


def inspect_dataset(root, name, config, batch_size=5000, use_cache=True):
    path = root / config["path"]
    fingerprint = directory_fingerprint(path)
    if use_cache:
        cached = load_cache(path, fingerprint)
        if cached:
            return cached

    if not path.exists():
        payload = {
            "name": name,
            "path": str(path),
            "modality": config["modality"],
            "expected": config["expected"],
            "fileCount": 0,
            "rowCount": 0,
            "targetSamples": config["targetSamples"],
            "adaptedSamples": 0,
            "ready": False,
            "status": "missing",
            "cache": "miss",
        }
        if use_cache:
            save_cache(path, fingerprint, payload)
        return payload

    extension_counts, file_count, csv_like_files = scan_files(path, config["extensions"])
    row_count = 0
    csv_summaries = []
    for csv_path in csv_like_files:
        summary = count_rows_in_batches(csv_path, batch_size=batch_size)
        row_count += summary["rows"]
        csv_summaries.append(
            {
                "path": str(csv_path),
                "rows": summary["rows"],
                "columns": summary["columns"][:20],
                "readable": summary["readable"],
            }
        )

    adapted = row_count if row_count else file_count
    target = config["targetSamples"]
    payload = {
        "name": name,
        "path": str(path),
        "modality": config["modality"],
        "expected": config["expected"],
        "fileCount": file_count,
        "rowCount": row_count,
        "extensionCounts": extension_counts,
        "csvLikeFilesScanned": csv_summaries,
        "targetSamples": target,
        "adaptedSamples": min(target, adapted),
        "ready": adapted >= target,
        "status": "ready" if adapted >= target else "missing_or_insufficient",
        "cache": "miss",
        "batchSize": batch_size,
    }
    if use_cache:
        save_cache(path, fingerprint, payload)
    return payload


def inspect_all(root, batch_size=5000, use_cache=True):
    return [inspect_dataset(root, name, config, batch_size, use_cache) for name, config in DATASETS.items()]


def main():
    args = parse_args()
    root = Path(args.root)
    output = Path(args.output)
    output.parent.mkdir(exist_ok=True)
    items = inspect_all(root, batch_size=args.batch_size, use_cache=not args.no_cache)
    manifest = {
        "datasetRoot": str(root.resolve()),
        "createdAt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cacheDir": str(CACHE_DIR),
        "batchSize": args.batch_size,
        "totalTargetSamples": sum(item["targetSamples"] for item in DATASETS.values()),
        "totalAdaptedSamples": sum(item["adaptedSamples"] for item in items),
        "allReady": all(item["ready"] for item in items),
        "items": items,
    }
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Dataset manifest written to", output)
    for item in items:
        print(
            f"{item['name']}: {item['status']} "
            f"({item['adaptedSamples']}/{item['targetSamples']}, cache={item['cache']})"
        )


if __name__ == "__main__":
    main()
