"""Pinned, data-only loading of the official HF LinCE lid_spaeng config."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import html
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
LINCE_REPO = "lince-benchmark/lince"
LINCE_REVISION = "3f0fa9502a59c2b020f05870742749c42e76198a"
LINCE_CONFIG = "lid_spaeng"
GOLD_MAP = {"lang1": "en", "lang2": "es", "ne": "ne", "fw": "fw",
            "ambiguous": "ambiguous", "mixed": "mixed", "other": "other", "unk": "unknown"}


def load_lince():
    # The main branch uses a legacy Python loader. Its official converted
    # Parquet branch retains idx/words/lid without executing remote code.
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    files = {split: hf_hub_download(
        LINCE_REPO, f"{LINCE_CONFIG}/{split}/0000.parquet",
        repo_type="dataset", revision=LINCE_REVISION,
    ) for split in ("train", "validation", "test")}
    ds = load_dataset("parquet", data_files=files)
    for split, data in ds.items():
        if set(data.column_names) != {"idx", "words", "lid"}:
            raise ValueError(f"Unexpected LinCE schema: {data.features}")
        for row in data:
            if len(row["words"]) != len(row["lid"]) or not row["words"]:
                raise ValueError(f"Invalid alignment in {split}, idx={row['idx']}")
            for label in row["lid"]:
                if label not in GOLD_MAP and not (split == "test" and label == ""):
                    raise ValueError(f"Unverified LinCE label: {label!r}")
    return ds


def load_en2cs_train():
    """Intentionally exposes only training; decode standard TSV quoting."""
    path = ROOT / "data/raw/train.tsv"
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["CS", "EN"]:
            raise ValueError(f"Expected CS, EN header; got {reader.fieldnames}")
        rows = list(reader)
    if any(set(row) != {"CS", "EN"} or any(v is None for v in row.values()) for row in rows):
        raise ValueError("Malformed EN2CS training TSV")
    return rows


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_key(text, compact=False):
    """NFC, case-sensitive; compact keys ignore whitespace, not punctuation."""
    text = unicodedata.normalize("NFC", text)
    return "".join(text.split()) if compact else " ".join(text.split())


def anonymized_key(text):
    """Loose candidate key only: casefold and normalize handles/URLs/entities."""
    text = html.unescape(text)
    text = re.sub(r"https?://\S+|www\.\S+", "<url>", text, flags=re.IGNORECASE)
    text = re.sub(r"@\w+", "<user>", text)
    return text_key(text.casefold(), True)


def overlap_report(ds, training_rows):
    """Content-based matches, never row-index joins; EN2CS test is not read."""
    report = {"en2cs_split": "train", "rows": len(training_rows), "splits": {}}
    for split, data in ds.items():
        exact = {text_key(" ".join(r["words"])) for r in data}
        compact = {text_key(" ".join(r["words"]), True) for r in data}
        anonymized = {anonymized_key(" ".join(r["words"])) for r in data}
        report["splits"][split] = {
            "exact_whitespace_normalized_rows": sum(text_key(r["CS"]) in exact for r in training_rows),
            "whitespace_removed_candidate_rows": sum(text_key(r["CS"], True) in compact for r in training_rows),
            "anonymized_casefolded_candidate_rows": sum(anonymized_key(r["CS"]) in anonymized for r in training_rows),
        }
    report["limitations"] = ("Compact/anonymized matches are candidates, not verified identity; detokenization "
                              "or text edits can evade both checks. Counts across splits may overlap. "
                              "Only lid_spaeng is checked; EN2CS creation code traverses multiple LinCE folders. "
                              "Model training membership is not published. No EN2CS test data read.")
    return report


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
