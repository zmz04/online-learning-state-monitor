import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path


VALID_LABELS = {"focused", "distracted", "confused", "anxious", "cheating"}
VALID_QUALITY = {"good", "usable", "bad", ""}
REQUIRED_COLUMNS = {"sample_id", "label"}
RECOMMENDED_COLUMNS = {
    "file_path",
    "annotator",
    "quality",
    "note",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Check annotation CSV quality for the study-monitor project.")
    parser.add_argument("--path", default="datasets/annotations", help="CSV file or folder containing annotation CSV files.")
    parser.add_argument("--output", default="reports/annotation_quality_report.json")
    parser.add_argument("--strict", action="store_true", help="Return non-zero exit code when errors are found.")
    return parser.parse_args()


def annotation_files(path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".csv":
        return [path]
    if path.is_dir():
        return sorted(path.rglob("*.csv"))
    return []


def read_rows(path):
    with open(path, "r", newline="", encoding="utf-8-sig", errors="ignore") as handle:
        reader = csv.DictReader(handle)
        return list(reader), reader.fieldnames or []


def check_file(path):
    rows, columns = read_rows(path)
    issues = []
    warnings = []
    sample_ids = Counter()
    label_counts = Counter()
    quality_counts = Counter()
    annotator_counts = Counter()

    missing_required = sorted(REQUIRED_COLUMNS - set(columns))
    if missing_required:
        issues.append({"level": "error", "type": "missing_required_columns", "columns": missing_required})

    missing_recommended = sorted(RECOMMENDED_COLUMNS - set(columns))
    if missing_recommended:
        warnings.append({"level": "warning", "type": "missing_recommended_columns", "columns": missing_recommended})

    for index, row in enumerate(rows, start=2):
        sample_id = (row.get("sample_id") or "").strip()
        label = (row.get("label") or "").strip()
        quality = (row.get("quality") or "").strip()
        annotator = (row.get("annotator") or "").strip()
        note = (row.get("note") or "").strip()
        file_path = (row.get("file_path") or row.get("path") or "").strip()

        if not sample_id:
            issues.append({"level": "error", "line": index, "type": "missing_sample_id"})
        else:
            sample_ids[sample_id] += 1

        if label not in VALID_LABELS:
            issues.append({"level": "error", "line": index, "type": "invalid_label", "value": label})
        else:
            label_counts[label] += 1

        if quality not in VALID_QUALITY:
            warnings.append({"level": "warning", "line": index, "type": "invalid_quality", "value": quality})
        quality_counts[quality or "empty"] += 1

        if annotator:
            annotator_counts[annotator] += 1

        if label == "cheating" and not note:
            warnings.append(
                {
                    "level": "warning",
                    "line": index,
                    "type": "cheating_without_observable_note",
                    "message": "cheating/疑似异常样本建议写明低头看手机、交谈、离屏等可观察原因。",
                }
            )

        if file_path and not Path(file_path).exists():
            warnings.append({"level": "warning", "line": index, "type": "file_path_not_found", "value": file_path})

    duplicates = [sample_id for sample_id, count in sample_ids.items() if count > 1]
    if duplicates:
        issues.append({"level": "error", "type": "duplicate_sample_id", "sample_ids": duplicates[:50]})

    if len(annotator_counts) < 2 and rows:
        warnings.append(
            {
                "level": "warning",
                "type": "single_annotator_only",
                "message": "建议至少两名标注者独立标注，并对冲突样本复核。",
            }
        )

    return {
        "path": str(path),
        "rows": len(rows),
        "columns": columns,
        "label_counts": dict(label_counts),
        "quality_counts": dict(quality_counts),
        "annotator_counts": dict(annotator_counts),
        "issues": issues,
        "warnings": warnings,
    }


def summarize(results):
    total_rows = sum(item["rows"] for item in results)
    total_issues = sum(len(item["issues"]) for item in results)
    total_warnings = sum(len(item["warnings"]) for item in results)
    labels = Counter()
    issue_types = Counter()
    warning_types = Counter()
    for item in results:
        labels.update(item["label_counts"])
        for issue in item["issues"]:
            issue_types[issue["type"]] += 1
        for warning in item["warnings"]:
            warning_types[warning["type"]] += 1
    return {
        "files": len(results),
        "rows": total_rows,
        "issues": total_issues,
        "warnings": total_warnings,
        "label_counts": dict(labels),
        "issue_types": dict(issue_types),
        "warning_types": dict(warning_types),
    }


def main():
    args = parse_args()
    files = annotation_files(args.path)
    results = [check_file(path) for path in files]
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checked_path": str(Path(args.path)),
        "valid_labels": sorted(VALID_LABELS),
        "summary": summarize(results),
        "files": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Annotation quality report written to {output}")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if args.strict and report["summary"]["issues"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
