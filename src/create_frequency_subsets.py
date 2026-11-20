"""Recalculate SPF and export original-text training subsets; standard library only."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import unicodedata

try:
    from .switching_metrics import punctuation_transparent_statistics, switching_statistics
except ImportError:
    from switching_metrics import punctuation_transparent_statistics, switching_statistics

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("low", "medium", "high")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def frequency_group(spf):
    if spf is None:
        return "undefined"
    if spf == 0:
        return "zero"
    return "low" if spf <= .1 else "medium" if spf <= .3 else "high"


def candidate(row, minimum=10):
    return (row["english_word_count"] > 0 and row["spanish_word_count"] > 0
            and row["reliable_word_count"] >= minimum
            and row["eligible_boundary_count"] >= 5
            and row["reliable_fraction"] >= .6 and (row["spf"] or 0) > 0)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def duplicate_audit(rows):
    return {column: {policy: sum(n - 1 for n in Counter(
        key(row[column]) for row in rows).values())
        for policy, key in (("exact", str), ("normalized", normalized))}
        for column in ("EN", "CS")}


def deduplicate(rows, seed):
    """Seeded greedy retention, globally unique on either normalized sentence."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    seen = {column: set() for column in ("EN", "CS")}
    kept = []
    for row in shuffled:
        keys = {column: normalized(row[column]) for column in seen}
        if any(keys[column] in seen[column] for column in seen):
            continue
        kept.append(row)
        for column in seen:
            seen[column].add(keys[column])
    return sorted(kept, key=lambda row: row["train_row_id"])


def distribution(rows):
    return dict(sorted(Counter(row["reliable_word_count"] for row in rows).items()))


def grouped_summary(rows):
    return {g: {"count": len(part := [r for r in rows if r["frequency_group"] == g]),
                "reliable_word_histogram": distribution(part)} for g in GROUPS}


def load_records(root):
    raw = root / "data/raw/train.tsv"
    cached = root / "data/processed/train_switching_full.tsv"
    tokens = root / "data/processed/train_switching_full_tokens.jsonl"
    provenance = root / "results/generated/train_switching_full_summary.json"
    paths = [raw, cached, tokens, provenance]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing required input: {path}")
    hashes = {str(p.relative_to(root)): sha256(p) for p in paths}
    metadata = json.loads(provenance.read_text(encoding="utf-8"))
    threshold = metadata.get("model", {}).get("threshold")
    if threshold is None:
        raise ValueError("Missing metadata model.threshold")
    if metadata.get("input_sha256") != sha256(raw) or metadata.get("full_training_split") is not True:
        raise ValueError("Cached provenance does not match full raw training split")
    source, old = read_tsv(raw), read_tsv(cached)
    if len(source) != 10703 or len(old) != len(source):
        raise ValueError("Expected all 10,703 source and cached training rows")
    if set(metadata.get("train_row_ids", [])) != set(range(len(source))):
        raise ValueError("Missing/incomplete provenance train_row_ids")
    old_by_id = {}
    for row in old:
        required = {"train_row_id", "EN", "CS", "spf", "projected_spf", "switch_count", "eligible_boundary_count", "reliable_fraction"}
        if missing := required - row.keys():
            raise ValueError(f"Cached table missing fields: {sorted(missing)}")
        row_id = int(row["train_row_id"])
        if row_id in old_by_id or not 0 <= row_id < len(source):
            raise ValueError(f"Invalid/duplicate cached row ID: {row_id}")
        if any(row[c] != source[row_id][c] for c in ("EN", "CS")):
            raise ValueError(f"Cached sentence differs from original at row {row_id}")
        old_by_id[row_id] = row
    records, seen = [], set()
    with tokens.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            item = json.loads(line)
            if missing := {"train_row_id", "predictions"} - item.keys():
                raise ValueError(f"Annotation line {line_number} missing fields: {sorted(missing)}")
            row_id = item["train_row_id"]
            if type(row_id) is not int or row_id not in old_by_id or row_id in seen:
                raise ValueError(f"Invalid/duplicate annotation row ID: {row_id}")
            seen.add(row_id)
            previous = old_by_id[row_id]
            try:
                stats = punctuation_transparent_statistics(source[row_id]["CS"], item["predictions"], threshold)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Training row {row_id}: {exc}") from exc
            strict = switching_statistics(p["label"] for p in item["predictions"])
            for key in ("spf", "projected_spf", "switch_count", "eligible_boundary_count", "reliable_fraction"):
                value = float(previous[key]) if previous[key] else None
                if value != strict[key]:
                    raise ValueError(f"Cached table/annotations disagree: row {row_id}, {key}")
            record = {"train_row_id": row_id, **source[row_id], **stats,
                      "strict_spf": strict["spf"], "strict_switch_count": strict["switch_count"],
                      "strict_eligible_boundary_count": strict["eligible_boundary_count"],
                      "strict_reliable_fraction": strict["reliable_fraction"],
                      "old_projected_spf": strict["projected_spf"],
                      "strict_frequency_group": frequency_group(strict["spf"]),
                      "frequency_group": frequency_group(stats["spf"])}
            record["group_candidate"] = candidate(record)
            records.append(record)
    if seen != set(range(len(source))):
        raise ValueError(f"Missing annotation row IDs: {sorted(set(range(len(source))) - seen)}")
    return sorted(records, key=lambda r: r["train_row_id"]), source, hashes, threshold


def select_subsets(records, seed=42, target=250):
    pool = [r for r in records if candidate(r) and 10 <= r["reliable_word_count"] <= 19]
    unique = deduplicate(pool, seed)
    buckets = {(g, n): [r for r in unique if r["frequency_group"] == g and r["reliable_word_count"] == n]
               for g in GROUPS for n in range(10, 20)}
    capacities = {n: min(len(buckets[g, n]) for g in GROUPS) for n in range(10, 20)}
    # One slot denotes one example of this exact length from EACH group.
    slots = [n for n, count in capacities.items() for _ in range(count)]
    rng = random.Random(seed)
    quotas = Counter(rng.sample(slots, min(target, len(slots))))
    selected = {g: [] for g in GROUPS}
    for n, count in sorted(quotas.items()):
        for g in GROUPS:
            selected[g].extend(rng.sample(buckets[g, n], count))
    used = {r["train_row_id"] for part in selected.values() for r in part}
    baseline = []
    for n, count in sorted(quotas.items()):
        remaining = [r for r in unique if r["reliable_word_count"] == n and r["train_row_id"] not in used]
        if len(remaining) < count:
            raise ValueError(f"Insufficient disjoint baseline at length {n}: {len(remaining)} < {count}")
        baseline.extend(rng.sample(remaining, count))
    selected["random"] = baseline
    for part in selected.values():
        part.sort(key=lambda row: row["train_row_id"])
    return selected, {"before_deduplication": grouped_summary(pool),
                      "duplicate_audit_before": duplicate_audit(pool),
                      "after_deduplication": grouped_summary(unique),
                      "deduplicated_pool_size": len(unique),
                      "exact_length_capacities": capacities,
                      "maximum_balanced_size_after_seeded_deduplication": len(slots),
                      "selected_per_group": sum(quotas.values()),
                      "matched_length_histogram": dict(sorted(quotas.items()))}


def validate_selection(selected, source):
    combined = [r for part in selected.values() for r in part]
    ids = [r["train_row_id"] for r in combined]
    if len(ids) != len(set(ids)):
        raise ValueError("Selected row overlap")
    if any(n for col in duplicate_audit(combined).values() for n in col.values()):
        raise ValueError("Selected exact/normalized sentence duplicates")
    for group, part in selected.items():
        if distribution(part) != distribution(selected["low"]):
            raise ValueError("Length distributions differ")
        for r in part:
            if not 0 <= r["train_row_id"] < len(source) or any(r[c] != source[r["train_row_id"]][c] for c in ("EN", "CS")):
                raise ValueError("Source text/ID mismatch")
            if not candidate(r) or not 10 <= r["reliable_word_count"] <= 19:
                raise ValueError("Selected row fails quality/length rule")
            if group != "random" and frequency_group(r["spf"]) != group:
                raise ValueError("Incorrect SPF range")


def build(root=ROOT, output=None, seed=42, target=250):
    output = output or root / "data/processed"
    records, source, hashes, threshold = load_records(root)
    selected, feasibility = select_subsets(records, seed, target)
    validate_selection(selected, source)
    repeated, _ = select_subsets(records, seed, target)
    if selected != repeated:
        raise ValueError("Selection is not reproducible")
    report = {"seed": seed, "target_per_group": target, "training_rows": len(records),
              "confidence_threshold": threshold, "input_sha256": hashes,
              "implementation_sha256": {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("switching_metrics.py"))},
              "candidate_groups_min10": grouped_summary([r for r in records if candidate(r)]),
              "candidate_groups_min8": grouped_summary([r for r in records if candidate(r, 8)]),
              "all_frequency_counts": dict(Counter(r["frequency_group"] for r in records)),
              "changed_frequency_groups": sum(r["strict_frequency_group"] != r["frequency_group"] for r in records),
              "strict_to_transparent": dict(sorted(Counter(r["strict_frequency_group"] + " -> " + r["frequency_group"] for r in records).items())),
              "sampling": feasibility, "selected": {},
              "validation": {"source_pairs_exact": True, "training_only": True,
                             "dev_test_read": False, "mutually_exclusive": True,
                             "baseline_overlap_rows": 0, "same_seed_reproduces_selection": True,
                             "combined_duplicate_audit": duplicate_audit([r for part in selected.values() for r in part])}}
    output.mkdir(parents=True, exist_ok=True)
    write_tsv(output / "train_switching_punctuation_transparent.tsv", records, list(records[0]))
    metadata = []
    for group, part in selected.items():
        path = output / f"train_{group}_spf.tsv"
        write_tsv(path, part, ["EN", "CS"])
        if read_tsv(path) != [{c: r[c] for c in ("EN", "CS")} for r in part]:
            raise ValueError(f"Export roundtrip changed original text: {path}")
        report["selected"][group] = {"count": len(part), "reliable_word_histogram": distribution(part),
            "frequency_counts": dict(sorted(Counter(r["frequency_group"] for r in part).items())),
            "spf_min": min((r["spf"] for r in part), default=None),
            "spf_max": max((r["spf"] for r in part), default=None),
            "en_whitespace_tokens": sum(len(r["EN"].split()) for r in part),
            "cs_whitespace_tokens": sum(len(r["CS"].split()) for r in part),
            "cs_cached_tokens": sum(r["original_token_count"] for r in part),
            "cs_nonpunctuation_tokens": sum(r["token_count"] for r in part),
            "cs_reliable_words": sum(r["reliable_word_count"] for r in part), "sha256": sha256(path)}
        metadata.extend({"dataset": group, **r, "en_whitespace_tokens": len(r["EN"].split()),
                         "cs_whitespace_tokens": len(r["CS"].split())} for r in part)
    fields = ["dataset", "train_row_id", "frequency_group", "spf", "strict_spf", "old_projected_spf",
              "switch_count", "eligible_boundary_count", "english_word_count", "spanish_word_count",
              "reliable_word_count", "token_count", "original_token_count", "punctuation_token_count",
              "reliable_fraction", "en_whitespace_tokens", "cs_whitespace_tokens"]
    write_tsv(output / "train_spf_subset_metadata.tsv", metadata, fields)
    for relative, digest in hashes.items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Input changed during execution: {relative}")
    report["validation"]["original_input_hashes_unchanged"] = True
    (output / "train_spf_subset_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (output / "README_spf_subsets.txt").write_text(construction_notes(report), encoding="utf-8")
    return report


def construction_notes(report):
    counts = {g: v["count"] for g, v in report["candidate_groups_min10"].items()}
    relaxed = {g: v["count"] for g, v in report["candidate_groups_min8"].items()}
    return f"""Punctuation-transparent SPF fine-tuning datasets

Reproduce from repository root (Python 3.10+, standard library only):
  python src/create_frequency_subsets.py --seed 42 --target 250
  python -m unittest discover -s tests -p test_frequency_subsets.py -v

All {report['training_rows']} rows originate in data/raw/train.tsv, with zero-based
row IDs. Cached effective labels, confidence, words and offsets are validated.
No language-ID model is imported or run. No dev/test files are read; this proves
training provenance, not absence of pre-existing content overlap with dev/test.
Original raw data, token cache and prior analysis/report files are preserved.

SPF removes ONLY whole cached tokens consisting entirely of Unicode P* characters.
Unknown, ambiguous, mixed, foreign, named-entity and low-confidence words, URLs,
handles, emoji and symbols remain and interrupt reliable en/es adjacency. Scores
below the cached threshold ({report['confidence_threshold']}) cannot be reliable.
Attached punctuation does not remove a word. No retokenization or inferred labels.
Cached tokenization may split abbreviations/combining characters or unusual
apostrophes; these boundaries/labels cannot be repaired without new annotation.
Emoji sequences remain symbols/marks; punctuation-only emoticon pieces can be
removed under the P* rule. Pure symbols such as +, <, > are not punctuation.

Coverage = reliable en/es words / all remaining non-punctuation tokens. The
analysis also retains original token counts, strict coverage, strict SPF/counts,
and old projected SPF (which can bridge uncertain words). token_count is the
non-punctuation CS sentence length; reliable_word_count is the matching length.
Undefined SPF is blank in TSV and null in JSON.

Candidates: both languages, >=10 reliable words, >=5 eligible boundaries,
coverage >=0.6 and positive SPF. Low (0,0.1], medium (0.1,0.3], high (0.3,1].
These thresholds are provisional experimental definitions.
Candidate counts: {counts}
Sensitivity only, >=8 reliable words: {relaxed}
Old strict to new frequency group changes: {report['changed_frequency_groups']}
Full transition table and candidate length histograms are in the JSON summary.

Sampling: restrict to 10-19 reliable words. Seeded shuffle and greedy deduplication
retain at most one of either normalized EN or CS (NFKC, casefold, whitespace
collapse; punctuation preserved). This also eliminates exact duplicates. The
deduplicated pool is fixed before sampling. At each exact integer length, capacity
is the minimum available across the three groups. Sum of capacities gives the
largest exactly length-matched balanced size for this retained pool:
{report['sampling']['maximum_balanced_size_after_seeded_deduplication']} per group.
This is conditional on the documented deduplication policy and exact-length
matching, not a global optimum over alternative representatives/coarser bins.
Sample up to 250 capacity slots without replacement with seed 42; then sample
each group at each length. Selected: {report['sampling']['selected_per_group']} per group.
Exact reliable-length histogram: {report['sampling']['matched_length_histogram']}
Baseline uses the same quality-eligible, deduplicated pool without restricting
frequency, excludes all selected group rows and sentence duplicates, and matches
the same length histogram exactly. It is a disjoint conditional random control,
not an unrestricted sample of all training rows. Baseline overlap: zero.
Baseline frequency composition: {report['selected']['random']['frequency_counts']}.
Disjoint sampling depletes the scarce high-SPF pool, so the baseline need not
represent the original pool's frequency proportions.

Files train_low_spf.tsv, train_medium_spf.tsv, train_high_spf.tsv and
train_random_spf.tsv have ONLY EN and CS, copied exactly from parsed raw fields.
Standard TSV quoting may differ at byte level; decoded strings are identical.
train_spf_subset_metadata.tsv supplies source IDs, lengths, counts and scores.
train_switching_punctuation_transparent.tsv contains all 10,703 scored rows.
train_spf_subset_summary.json records hashes, transitions, distributions,
duplicates, token totals and validation. Whitespace/cached token counts are
proxies, NOT Llama subword training-token counts: obtain those later with the
partner's exact tokenizer, prompt template, EOS and truncation configuration.
No Llama tokenizer/model is loaded here. Matching reliable word counts does not
guarantee equal subword budgets or control for topic/content/coverage.

Exports are checked against raw training text after reading them back; selection
is repeated to verify seed reproducibility. All four files are mutually unique
on IDs and exact/normalized EN and CS. Input hashes are checked unchanged.
Generated data/processed files are gitignored; transfer the files to your partner.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", type=int, default=250)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.target < 1:
        parser.error("--target must be positive")
    try:
        report = build(output=args.output_dir, seed=args.seed, target=args.target)
    except (ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Dataset preparation stopped: {exc}\nNo inference fallback is available.\n")
    print(json.dumps({"changed_frequency_groups": report["changed_frequency_groups"],
                      "candidates": {g: v["count"] for g, v in report["candidate_groups_min10"].items()},
                      "sampling": report["sampling"], "selected": report["selected"]}, indent=2))


if __name__ == "__main__":
    main()
