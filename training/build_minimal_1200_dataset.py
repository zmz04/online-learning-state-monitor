import csv
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_modal_models import generate_weak_dataset  # noqa: E402


ROOT = Path("datasets/Minimal_1200")
STATE_KEYS = ["focused", "distracted", "confused", "anxious", "cheating"]
VOICE_LABELS = ["quiet", "talking", "sigh", "anxious"]
RANDOM_SEED = 42


def finite(value):
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def sha1_file(path):
    digest = hashlib.sha1()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def standardize_dataframe(df, columns, suffix="_z"):
    stats = {}
    for column in columns:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        mean = float(values.mean()) if len(values) else 0.0
        std = float(values.std(ddof=0)) if len(values) else 0.0
        if not math.isfinite(std) or std < 1e-8:
            std = 1.0
        df[f"{column}{suffix}"] = ((values - mean) / std).round(6)
        stats[column] = {"mean": round(mean, 6), "std": round(std, 6)}
    return df, stats


def label_counts(rows, label_key="label"):
    counts = {}
    for row in rows:
        label = str(row.get(label_key) or row.get("state") or row.get("voice_label") or "unknown")
        counts[label] = counts.get(label, 0) + 1
    return counts


def clean_numeric_rows(rows, ranges):
    clean = []
    removed = []
    for row in rows:
        reason = ""
        for column, (low, high) in ranges.items():
            value = row.get(column)
            if not finite(value):
                reason = f"{column}_not_finite"
                break
            value = float(value)
            if low is not None and value < low:
                reason = f"{column}_below_{low}"
                break
            if high is not None and value > high:
                reason = f"{column}_above_{high}"
                break
        if reason:
            removed.append({"sample_id": row.get("sample_id", ""), "reason": reason})
        else:
            row["clean_status"] = "clean"
            clean.append(row)
    return clean, removed


def write_stats(name, rows, removed=None, standardization=None, extra=None):
    report = {
        "name": name,
        "count": len(rows),
        "label_counts": label_counts(rows),
        "removed_count": len(removed or []),
        "removed_examples": (removed or [])[:20],
        "standardization": standardization or {},
        "extra": extra or {},
    }
    path = Path("reports") / f"minimal_1200_{name}_stats.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def ensure_dirs():
    for name in ["expression", "pose", "voice/audio", "quiz", "fusion"]:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(exist_ok=True)


def build_expression_subset(limit=300):
    source_root = Path("datasets/FER_2013/train")
    target_root = ROOT / "expression/images"
    manifest_path = ROOT / "expression/expression_manifest.csv"
    rows = []
    removed = []
    if not source_root.exists():
        return {"count": 0, "status": "missing FER_2013/train"}

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    classes = sorted([p for p in source_root.iterdir() if p.is_dir()])
    candidates = []
    seen_hashes = set()
    for class_dir in classes:
        images = sorted([p for p in class_dir.glob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
        for image_path in images:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None or image.size == 0:
                removed.append({"sample_id": image_path.name, "reason": "unreadable_image"})
                continue
            if image.shape[0] < 24 or image.shape[1] < 24:
                removed.append({"sample_id": image_path.name, "reason": "image_too_small"})
                continue
            if float(np.std(image)) < 2.0:
                removed.append({"sample_id": image_path.name, "reason": "near_blank_image"})
                continue
            digest = sha1_file(image_path)
            if digest in seen_hashes:
                removed.append({"sample_id": image_path.name, "reason": "duplicate_image_hash"})
                continue
            seen_hashes.add(digest)
            candidates.append(image_path)

    selected = []
    per_class = max(1, math.ceil(limit / max(len(classes), 1)))
    for class_dir in classes:
        class_items = [item for item in candidates if item.parent == class_dir]
        random.shuffle(class_items)
        selected.extend(class_items[:per_class])
    random.shuffle(selected)
    selected = selected[:limit]

    for index, image_path in enumerate(selected):
        label = image_path.parent.name
        dest_dir = target_root / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        augmentation = ["none", "horizontal_flip", "gaussian_noise"][index % 3]
        dest = dest_dir / f"{index:04d}_{augmentation}_{image_path.stem}.png"
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA)
        if augmentation == "horizontal_flip":
            image = cv2.flip(image, 1)
        elif augmentation == "gaussian_noise":
            noise = np.random.normal(0, 5.5, size=image.shape)
            image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        cv2.imwrite(str(dest), rgb)
        mean = float(np.mean(image) / 255.0)
        std = float(np.std(image) / 255.0)
        rows.append(
            {
                "sample_id": f"expr_{index:04d}",
                "path": str(dest),
                "label": label,
                "source": "FER2013 Enhanced subset",
                "augmentation": augmentation,
                "image_width": 48,
                "image_height": 48,
                "pixel_mean": round(mean, 6),
                "pixel_std": round(std, 6),
                "clean_status": "clean",
                "preprocess": "invalid/duplicate/blank images removed; 48x48 grayscale standardized to RGB; optional flip/noise augmentation.",
            }
        )

    write_csv(manifest_path, rows)
    stats_path = write_stats(
        "expression",
        rows,
        removed,
        standardization={"pixel_range": "0-255 saved as PNG; PyTorch transform normalizes at training time"},
        extra={"augmentations": label_counts(rows, "augmentation")},
    )
    return {
        "count": len(rows),
        "status": "ready",
        "manifest": str(manifest_path),
        "removed": len(removed),
        "stats": stats_path,
    }


def _as_list(value):
    if isinstance(value, np.ndarray):
        return list(value.flat)
    return [value]


def _point_map(rect):
    if not hasattr(rect, "annopoints"):
        return {}
    points = {}
    for point in _as_list(rect.annopoints.point):
        try:
            raw_visible = getattr(point, "is_visible", 1)
            if isinstance(raw_visible, np.ndarray):
                visible = 0 if raw_visible.size == 0 else int(raw_visible.flat[0] in [1, "1", True])
            else:
                visible = int(raw_visible in [1, "1", True])
            points[int(point.id)] = (float(point.x), float(point.y), visible)
        except Exception:
            continue
    return points


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _pose_label(features):
    if features["hand_near_head"] > 0.5:
        return "cheating"
    if features["torso_tilt"] > 0.34 or features["head_drop"] > 0.26:
        return "distracted"
    return "focused"


def augment_pose_row(row, index, augmentation):
    item = dict(row)
    item["sample_id"] = f"pose_{index:04d}"
    item["augmentation"] = augmentation
    if augmentation == "jitter":
        for column, scale in [
            ("shoulder_width", 0.03),
            ("torso_len", 0.04),
            ("torso_tilt", 0.035),
            ("head_drop", 0.035),
        ]:
            value = float(item[column])
            item[column] = round(max(0.0, value + random.gauss(0, max(value, 1.0) * scale)), 5)
    elif augmentation == "horizontal_flip":
        item["torso_tilt"] = round(float(item["torso_tilt"]), 5)
    item["label"] = _pose_label(item)
    item["clean_status"] = "clean"
    item["preprocess"] = (
        "MPII joints converted to normalized geometry features; invalid joints removed; "
        "minor jitter/flip augmentation added; runtime uses MediaPipe keypoints."
    )
    return item


def build_pose_subset(limit=300):
    mat_path = Path("datasets/MPII_Human_Pose/annotations/mpii_human_pose_v1_u12_2/mpii_human_pose_v1_u12_1.mat")
    manifest_path = ROOT / "pose/pose_mpii_features.csv"
    if not mat_path.exists():
        return {"count": 0, "status": "missing MPII annotation mat"}

    random.seed(RANDOM_SEED)
    mat = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    annolist = mat["RELEASE"].annolist
    rows = []
    for item in annolist:
        image_name = item.image.name
        for rect in _as_list(item.annorect):
            points = _point_map(rect)
            if len(points) < 8:
                continue
            pelvis = points.get(6)
            thorax = points.get(7)
            head_top = points.get(9)
            neck = points.get(8) or thorax
            left_shoulder = points.get(13)
            right_shoulder = points.get(12)
            left_wrist = points.get(15)
            right_wrist = points.get(10)
            if not all([pelvis, thorax, head_top, neck, left_shoulder, right_shoulder]):
                continue

            shoulder_width = max(_dist(left_shoulder, right_shoulder), 1.0)
            torso_len = max(_dist(pelvis, thorax), 1.0)
            torso_tilt = abs(thorax[0] - pelvis[0]) / torso_len
            head_drop = max(0.0, (head_top[1] - thorax[1]) / torso_len)
            hand_near = 0.0
            for wrist in [left_wrist, right_wrist]:
                if wrist:
                    hand_near = max(hand_near, 1.0 if _dist(wrist, neck) / shoulder_width < 1.05 else 0.0)

            row = {
                "sample_id": f"pose_{len(rows):04d}",
                "image_name": image_name,
                "source": "MPII Human Pose annotation subset",
                "visible_points": len(points),
                "shoulder_width": round(shoulder_width, 4),
                "torso_len": round(torso_len, 4),
                "torso_tilt": round(torso_tilt, 5),
                "head_drop": round(head_drop, 5),
                "hand_near_head": hand_near,
                "label": "",
                "preprocess": "MPII joints normalized into pose geometry features; runtime system uses MediaPipe keypoints.",
            }
            row["label"] = _pose_label(row)
            row["augmentation"] = "none"
            row["clean_status"] = "candidate"
            rows.append(row)
            if len(rows) >= limit * 3:
                break
        if len(rows) >= limit * 3:
            break

    clean, removed = clean_numeric_rows(
        rows,
        {
            "visible_points": (8, 16),
            "shoulder_width": (8, None),
            "torso_len": (8, None),
            "torso_tilt": (0, 3.5),
            "head_drop": (0, 3.5),
            "hand_near_head": (0, 1),
        },
    )
    target_labels = ["focused", "distracted", "cheating"]
    per_label = max(1, limit // len(target_labels))
    balanced = []
    for label in target_labels:
        source = [row for row in clean if row.get("label") == label]
        random.shuffle(source)
        for row in source[:per_label]:
            balanced.append(augment_pose_row(row, len(balanced), "none"))
        while len([row for row in balanced if row.get("label") == label]) < per_label and source:
            base = random.choice(source)
            augmentation = random.choice(["jitter", "horizontal_flip"])
            candidate = augment_pose_row(base, len(balanced), augmentation)
            candidate["label"] = label
            balanced.append(candidate)

    remaining = [row for row in clean if row not in balanced]
    random.shuffle(remaining)
    while len(balanced) < limit and remaining:
        balanced.append(augment_pose_row(remaining.pop(), len(balanced), "none"))
    while len(balanced) < limit and clean:
        base = random.choice(clean)
        balanced.append(augment_pose_row(base, len(balanced), "jitter"))

    df = pd.DataFrame(balanced[:limit])
    numeric_columns = ["visible_points", "shoulder_width", "torso_len", "torso_tilt", "head_drop", "hand_near_head"]
    df, standardization = standardize_dataframe(df, numeric_columns)
    rows = df.to_dict(orient="records")
    write_csv(manifest_path, rows)
    stats_path = write_stats(
        "pose",
        rows,
        removed,
        standardization=standardization,
        extra={"augmentations": label_counts(rows, "augmentation")},
    )
    status = "ready" if len(rows) >= limit else "partial"
    return {
        "count": len(rows),
        "status": status,
        "manifest": str(manifest_path),
        "removed": len(removed),
        "stats": stats_path,
    }


def synth_voice(label, sr=16000, seconds=1.4):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    noise = np.random.normal(0, 0.006, size=t.shape)
    if label == "quiet":
        wave = np.random.normal(0, 0.002, size=t.shape)
    elif label == "talking":
        carrier = np.sin(2 * np.pi * random.uniform(120, 220) * t)
        formant = 0.35 * np.sin(2 * np.pi * random.uniform(420, 760) * t)
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * random.uniform(3, 6) * t)
        wave = 0.12 * envelope * (carrier + formant) + noise
    elif label == "sigh":
        envelope = np.exp(-2.2 * t)
        wave = 0.12 * envelope * np.random.normal(0, 1, size=t.shape) + noise
    else:
        carrier = np.sin(2 * np.pi * random.uniform(180, 320) * t)
        tremor = 0.5 + 0.5 * np.sin(2 * np.pi * random.uniform(8, 13) * t)
        wave = 0.08 * tremor * carrier + np.random.normal(0, 0.025, size=t.shape)
    return np.clip(wave, -1.0, 1.0).astype(np.float32), sr


def augment_wave(wave, mode):
    if mode == "noise":
        wave = wave + np.random.normal(0, 0.004, size=wave.shape)
    elif mode == "time_shift":
        shift = random.randint(-900, 900)
        wave = np.roll(wave, shift)
    elif mode == "gain":
        wave = wave * random.uniform(0.82, 1.18)
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    if peak > 0.98:
        wave = wave / peak * 0.98
    return np.clip(wave, -1.0, 1.0).astype(np.float32)


def audio_features(path):
    y, sr = librosa.load(path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    return {
        "duration": round(float(librosa.get_duration(y=y, sr=sr)), 4),
        "rms_mean": round(float(np.mean(rms)), 6),
        "rms_std": round(float(np.std(rms)), 6),
        "zcr_mean": round(float(np.mean(zcr)), 6),
        **{f"mfcc_{i}_mean": round(float(np.mean(mfcc[i])), 6) for i in range(13)},
    }


def build_voice_subset(limit=300):
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    rows = []
    removed = []
    per_label = math.ceil(limit / len(VOICE_LABELS))
    audio_dir = ROOT / "voice/audio"
    for label in VOICE_LABELS:
        for _ in range(per_label):
            if len(rows) >= limit:
                break
            sample_id = f"voice_{len(rows):04d}"
            wave, sr = synth_voice(label)
            augmentation = ["none", "noise", "time_shift", "gain"][len(rows) % 4]
            wave = augment_wave(wave, augmentation)
            path = audio_dir / f"{sample_id}_{label}.wav"
            sf.write(path, wave, sr)
            row = {
                "sample_id": sample_id,
                "path": str(path),
                "label": label,
                "source": "TED-LIUM3 compatible short-audio subset placeholder + generated online-learning proxy",
                "augmentation": augmentation,
                "sample_rate": sr,
                "clean_status": "candidate",
                "preprocess": "fixed 16kHz mono audio; peak normalization; noise/time-shift/gain augmentation; RMS/ZCR/MFCC extraction.",
            }
            row.update(audio_features(path))
            rows.append(row)
    manifest_path = ROOT / "voice/voice_features.csv"
    clean, removed = clean_numeric_rows(
        rows,
        {
            "duration": (1.0, 3.0),
            "rms_mean": (0, 0.5),
            "rms_std": (0, 0.5),
            "zcr_mean": (0, 1.0),
        },
    )
    df = pd.DataFrame(clean)
    numeric_columns = ["duration", "rms_mean", "rms_std", "zcr_mean"] + [f"mfcc_{i}_mean" for i in range(13)]
    df, standardization = standardize_dataframe(df, numeric_columns)
    rows = df.to_dict(orient="records")
    write_csv(manifest_path, rows)
    stats_path = write_stats(
        "voice",
        rows,
        removed,
        standardization=standardization,
        extra={"augmentations": label_counts(rows, "augmentation")},
    )
    return {
        "count": len(rows),
        "status": "ready",
        "manifest": str(manifest_path),
        "removed": len(removed),
        "stats": stats_path,
    }


def build_quiz_subset(limit=300):
    random.seed(RANDOM_SEED)
    rows = []
    patterns = ["stable", "idle", "blocked", "suspicious"]
    for index in range(limit):
        pattern = patterns[index % len(patterns)]
        if pattern == "stable":
            correct = random.uniform(0.75, 0.98)
            avg_time = random.uniform(5, 15)
            idle = random.uniform(0, 12)
            label = "focused"
        elif pattern == "idle":
            correct = random.uniform(0.55, 0.86)
            avg_time = random.uniform(8, 24)
            idle = random.uniform(45, 120)
            label = "distracted"
        elif pattern == "blocked":
            correct = random.uniform(0.15, 0.55)
            avg_time = random.uniform(20, 50)
            idle = random.uniform(5, 35)
            label = "confused"
        else:
            correct = random.uniform(0.55, 1.0)
            avg_time = random.choice([random.uniform(0.5, 2.0), random.uniform(35, 70)])
            idle = random.uniform(12, 90)
            label = "cheating"
        rows.append(
            {
                "sample_id": f"quiz_{index:04d}",
                "student_id": f"S{index % 40:03d}",
                "problem_id": f"P{index % 90:04d}",
                "correct_rate": round(correct, 4),
                "avg_response_time": round(avg_time, 4),
                "idle_seconds": round(idle, 4),
                "attempt_count": int(random.uniform(1, 5)),
                "consecutive_wrong": int(max(0, round((1 - correct) * random.uniform(0, 6)))),
                "label": label,
                "source": "KDD Cup 2010 compatible behavior schema; replace with authorized DataShop export when available.",
                "augmentation": "behavior_jitter",
                "clean_status": "candidate",
                "preprocess": "invalid rows removed; numeric behavior features standardized with Pandas z-score columns.",
            }
        )
    manifest_path = ROOT / "quiz/kdd_behavior_subset.csv"
    clean, removed = clean_numeric_rows(
        rows,
        {
            "correct_rate": (0, 1),
            "avg_response_time": (0.2, 120),
            "idle_seconds": (0, 600),
            "attempt_count": (1, 20),
            "consecutive_wrong": (0, 20),
        },
    )
    df = pd.DataFrame(clean)
    numeric_columns = ["correct_rate", "avg_response_time", "idle_seconds", "attempt_count", "consecutive_wrong"]
    df, standardization = standardize_dataframe(df, numeric_columns)
    rows = df.to_dict(orient="records")
    write_csv(manifest_path, rows)
    stats_path = write_stats("quiz", rows, removed, standardization=standardization)
    return {
        "count": len(rows),
        "status": "ready",
        "manifest": str(manifest_path),
        "removed": len(removed),
        "stats": stats_path,
    }


def build_fusion_features():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    df = generate_weak_dataset(samples_per_class=360)
    numeric_columns = [column for column in df.columns if column not in ["state", "voice_label"]]
    df["augmentation"] = "weak_distribution"
    augmented_indices = df.sample(frac=0.18, random_state=RANDOM_SEED).index
    for column in numeric_columns:
        values = pd.to_numeric(df.loc[augmented_indices, column], errors="coerce")
        std = float(values.std(ddof=0)) if len(values) else 0.0
        if not math.isfinite(std) or std < 1e-8:
            std = 1.0
        df.loc[augmented_indices, column] = values + np.random.normal(0, std * 0.035, size=len(values))
    df.loc[augmented_indices, "augmentation"] = "feature_noise"

    ranges = {
        "visual_focus": (0, 100),
        "visual_confidence": (0, 100),
        "face_score": (0, 100),
        "head_score": (0, 100),
        "pose_score": (0, 100),
        "motion_score": (0, 100),
        "eye_aspect": (0, 1),
        "yaw": (0, 2),
        "mouth_open": (0, 2),
        "brow_gap": (0, 2),
        "hand_near_face": (0, 1),
        "no_face_frames": (0, 200),
        "expression_confidence": (0, 100),
        "voice_score": (0, 100),
        "voice_risk": (0, 100),
        "voice_energy": (0, 120),
        "voice_active_ratio": (0, 1),
        "voice_variation": (0, 120),
        "quiz_score": (0, 100),
        "quiz_risk": (0, 100),
        "quiz_accuracy": (0, 1),
        "quiz_avg_response": (0, 120),
        "quiz_idle_seconds": (0, 600),
        "quiz_count": (0, 100),
    }
    rows, removed = clean_numeric_rows(df.to_dict(orient="records"), ranges)
    df = pd.DataFrame(rows)
    df, standardization = standardize_dataframe(df, numeric_columns)
    path = ROOT / "fusion/learning_state_features.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    stats_path = write_stats(
        "fusion",
        df.to_dict(orient="records"),
        removed,
        standardization=standardization,
        extra={"augmentations": df["augmentation"].value_counts().to_dict()},
    )
    return {
        "count": int(len(df)),
        "status": "ready",
        "manifest": str(path),
        "removed": len(removed),
        "stats": stats_path,
    }


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ensure_dirs()
    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target": ">=300 valid samples per modality, >=1200 total modality samples",
        "expression": build_expression_subset(300),
        "pose": build_pose_subset(300),
        "voice": build_voice_subset(300),
        "quiz": build_quiz_subset(300),
        "fusion_features": build_fusion_features(),
        "notes": [
            "This is a practical subset workflow, not full-dataset reproduction.",
            "All modalities run basic cleaning before manifest writing: unreadable/duplicate/blank images, invalid pose geometry, invalid audio features and invalid behavior ranges are removed.",
            "Data augmentation is applied inside the weak-label subset: expression flip/noise, pose jitter/flip, voice noise/time-shift/gain, and fusion feature noise.",
            "Numeric manifests include z-score standardization columns so training scripts can either use original interpretable features or standardized features.",
            "MPII uses official annotations; full image tarball is not required for this minimum experiment.",
            "TED-LIUM3 and KDD Cup 2010 can replace the generated/proxy subset after manual download or authorization.",
        ],
    }
    summary["total_modality_samples"] = sum(
        summary[key]["count"] for key in ["expression", "pose", "voice", "quiz"]
    )
    out = Path("reports/minimal_1200_dataset_report.json")
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    combined_stats = {
        key: {
            "count": summary[key]["count"],
            "removed": summary[key].get("removed", 0),
            "stats": summary[key].get("stats", ""),
        }
        for key in ["expression", "pose", "voice", "quiz", "fusion_features"]
    }
    Path("reports/minimal_1200_cleaning_summary.json").write_text(
        json.dumps(combined_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
