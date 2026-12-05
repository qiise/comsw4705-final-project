"""Validate selected human references against zero-based development rows."""
import argparse
import csv
import re
from pathlib import Path

from src.training.config import ROOT, file_hash, save_json
from src.training.prepare_data import load_pairs

DEFAULT_SELECTION = ROOT / "data/analysis/cka_selected_ids.csv"
DEFAULT_DATA = ROOT / "outputs/representations/analysis_data.csv"
DEFAULT_DEV = ROOT / "data/raw/dev.tsv"


def validate_selection(selection, dev=DEFAULT_DEV):
    original = load_pairs(dev)
    with Path(selection).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"example_id", "reference_cs"} <= set(reader.fieldnames or []):
            raise ValueError("Selection requires example_id,reference_cs columns")
        selected = list(reader)
    errors, result, seen = [], [], set()
    if not selected:
        errors.append("Selection has no data examples")
    for line, row in enumerate(selected, 2):
        key = row.get("example_id") or ""
        if key in seen:
            errors.append(f"Line {line}: duplicate ID {key!r}")
        seen.add(key)
        if not re.fullmatch(r"dev:(0|[1-9][0-9]*)", key):
            errors.append(f"Line {line}: missing/invalid ID {key!r}")
            continue
        index = int(key.split(":")[1])
        if index >= len(original):
            errors.append(f"Line {line}: {key} does not exist in dev.tsv")
            continue
        reference = original[index]["CS"]
        if row.get("reference_cs") != reference:
            errors.append(f"{key}: reference mismatch: selected={row.get('reference_cs')!r}; original={reference!r}")
        if None in row:
            errors.append(f"Line {line}: malformed CSV row")
        if "source_en" in row and row["source_en"] != original[index]["EN"]:
            errors.append(f"{key}: source_en mismatch")
        result.append({"example_id": key, "source_en": original[index]["EN"], "reference_cs": reference})
    if errors:
        raise ValueError("Selection validation failed:\n" + "\n".join(errors))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    rows = validate_selection(args.selection, args.dev)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["example_id", "source_en", "reference_cs"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save_json(args.output.with_suffix(".manifest.json"), {
        "examples": len(rows), "example_ids": [r["example_id"] for r in rows],
        "selection_path": str(args.selection), "selection_sha256": file_hash(args.selection),
        "dev_path": str(args.dev), "dev_sha256": file_hash(args.dev),
        "analysis_dataset_sha256": file_hash(args.output),
    })
    print(f"Validated {len(rows)} human references; saved {args.output}")


if __name__ == "__main__":
    main()
