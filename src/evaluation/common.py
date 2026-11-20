"""Shared I/O, provenance and sentence-level summaries for Fp experiments."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_hash(text):
    key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def read_table(path, required):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ",")
        if not set(required) <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: required columns {required}; got {reader.fieldnames}")
        rows = list(reader)
    if any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError(f"{path}: malformed rows")
    return rows


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_scores(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    fields = [key for key in records[0] if key != "tokens"] if records else ["sentence_id", "sentence", "mean_fp"]
    with path.with_suffix(".tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def valid_record(row):
    # Partial-prefix scores are exported for inspection but excluded from the
    # default sentence-level aggregate and h-score denominator.
    return row["error"] is None and not row["truncated"] and row["mean_fp"] is not None


def correlation(x, y):
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def ranks(values):
    ordered = sorted(enumerate(values), key=lambda x: x[1])
    result = [0.] * len(values)
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        for k in range(i, j):
            result[ordered[k][0]] = (i + j - 1) / 2
        i = j
    return result


def summarize(records):
    valid = [r for r in records if valid_record(r)]
    scores = [r["mean_fp"] for r in valid]
    lengths = [r["num_scored_tokens"] for r in valid]
    words = [len(r["sentence"].split()) for r in valid]
    ratios = [n / w for n, w in zip(lengths, words) if w]
    return {"num_input_sentences": len(records), "num_evaluated": len(valid),
        "errors": dict(Counter(r["error"] for r in records if r["error"])),
        "num_truncated": sum(r["truncated"] for r in records),
        "mean_fp": statistics.mean(scores) if scores else None,
        "std_sentence_fp": statistics.stdev(scores) if len(scores) > 1 else None,
        "quantiles_fp": dict(zip(["min", "p25", "median", "p75", "max"],
                                 np.quantile(scores, [0, .25, .5, .75, 1]).tolist())) if scores else None,
        "mean_bpe_tokens": statistics.mean(lengths) if lengths else None,
        "mean_whitespace_words": statistics.mean(words) if words else None,
        "mean_bpe_per_whitespace_word": statistics.mean(ratios) if ratios else None,
        "pearson_fp_bpe_length": correlation(scores, lengths),
        "spearman_fp_bpe_length": correlation(ranks(scores), ranks(lengths)),
        "pearson_fp_whitespace_length": correlation(scores, words)}


def add_scorer_arguments(parser):
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--long-policy", choices=["error", "truncate"], default="error")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--save-tokens", action="store_true")


def make_scorer(args):
    from .probability_fraction import ProbabilityFractionScorer
    return ProbabilityFractionScorer(device=args.device, threads=args.threads,
        max_length=args.max_length, long_policy=args.long_policy, local_files_only=args.local_files_only)


def membership(rows):
    """Reserve IDs and normalized text across inputs, references and outputs."""
    ids = {str(r[k]) for r in rows for k in ("example_id", "sentence_id") if k in r}
    columns = ("text", "sentence", "source_en", "reference_cs", "generated_cs", "EN", "CS")
    hashes = {text_hash(r[k]) for r in rows for k in columns if k in r and r[k].strip()}
    return {"ids": sorted(ids), "text_hashes": sorted(hashes)}


def require_disjoint(a, b):
    if set(a["ids"]) & set(b["ids"]) or set(a["text_hashes"]) & set(b["text_hashes"]):
        raise ValueError("Calibration/evaluation overlap in IDs or normalized text")


def implementation_hashes():
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
