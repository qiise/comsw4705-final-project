"""Validated, reproducible switching analysis of EN2CS training sentences only."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random

try:
    from .language_identification import LanguageIdentifier
    from .lince_data import ROOT, LINCE_REVISION, load_en2cs_train, write_json, sha256_file
    from .switching_metrics import switching_statistics
except ImportError:
    from language_identification import LanguageIdentifier
    from lince_data import ROOT, LINCE_REVISION, load_en2cs_train, write_json, sha256_file
    from switching_metrics import switching_statistics


def frequency_range(spf):
    if spf is None:
        return "undefined"
    if spf == 0:
        return "zero"
    if spf <= .1:
        return "low_(0,0.1]"
    if spf <= .3:
        return "medium_(0.1,0.3]"
    return "high_(0.3,1]"


def check_validation(report, metadata):
    if not report.get("passed") or not report.get("complete_split") or report.get("split") != "validation":
        raise ValueError("Full LinCE validation must pass before switching analysis")
    if report.get("lince_revision") != LINCE_REVISION:
        raise ValueError("Validation uses a different LinCE revision")
    for key in ("model", "revision", "threshold", "alignment", "max_length", "implementation_sha256", "versions"):
        if report["model"].get(key) != metadata.get(key):
            raise ValueError(f"Stale validation ({key} differs). Rerun language_identification.py --validate")


def summarize(records, minimum_group_size):
    import pandas as pd
    frame = pd.DataFrame(records)
    ranges = ["undefined", "zero", "low_(0,0.1]", "medium_(0.1,0.3]", "high_(0.3,1]"]
    candidates = frame[frame["group_candidate"]]
    groups = {name: int((candidates["frequency_range"] == name).sum()) for name in ranges[2:]}
    by_range = {}
    for name in ranges:
        subset = frame[frame["frequency_range"] == name]
        by_range[name] = {"sentences": len(subset),
                          "median_reliable_words": float(subset.reliable_word_count.median()) if len(subset) else None,
                          "median_boundaries": float(subset.eligible_boundary_count.median()) if len(subset) else None}
    frame["length_band"] = pd.cut(frame.reliable_word_count, [-1, 9, 19, 39, float("inf")],
                                  labels=["0-9", "10-19", "20-39", "40+"])
    cross = pd.crosstab(frame.length_band, frame.frequency_range, dropna=False).to_dict(orient="index")
    candidate_cross = pd.crosstab(frame.loc[frame.group_candidate, "length_band"],
                                 frame.loc[frame.group_candidate, "frequency_range"], dropna=False).to_dict(orient="index")
    return {"sentences": len(frame), "frequency_ranges": by_range,
            "raw_switch_counts": dict(sorted(Counter(str(r["switch_count"]) for r in records).items(), key=lambda x: int(x[0]))),
            "monolingual_observed": int(frame.monolingual_observed.sum()),
            "insufficient_reliable_labels": int(frame.insufficient_reliable_labels.sum()),
            "mean_reliable_fraction": float(frame.reliable_fraction.mean()),
            "length_by_range": cross, "candidate_length_by_range": candidate_cross,
            "candidate_rule": "Both languages observed, >=10 reliable words, >=5 eligible boundaries, reliable fraction >=0.6, SPF>0",
            "candidate_groups": groups, "minimum_group_size": minimum_group_size,
            "all_groups_meet_size_screen": all(n >= minimum_group_size for n in groups.values()),
            "caution": "Descriptive bins and size screen only; not a power analysis. No resampling or balanced groups created. Match length/coverage/content before causal comparisons. SPF is not naturalness.",
            "projected_vs_adjacent": {"sentences_with_different_switch_counts": int((frame.switch_count != frame.projected_switch_count).sum()),
                                      "total_adjacent_switches": int(frame.switch_count.sum()),
                                      "total_projected_switches": int(frame.projected_switch_count.sum())}}


def save_plots(records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    spf = [r["spf"] for r in records if r["spf"] is not None]
    switches = [r["switch_count"] for r in records]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(spf, bins=np.linspace(0, 1, 21), color="#345995", edgecolor="white")
    axes[0].set(xlabel="Adjacent reliable-boundary SPF", ylabel="Training sentences",
                title=f"SPF ({len(records) - len(spf)} undefined excluded)")
    axes[1].hist(switches, bins=np.arange(max(switches) + 2) - .5, color="#3c8d78", edgecolor="white")
    axes[1].set(xlabel="Raw switch count", ylabel="Training sentences", title="Switch opportunities depend on length")
    axes[2].scatter([r["reliable_word_count"] for r in records if r["spf"] is not None], spf,
                    s=8, alpha=.2, color="#734f96")
    axes[2].set(xlabel="Reliable English + Spanish words", ylabel="SPF", title="Length versus switching frequency")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample", type=int, help="Seeded random sample (default 100)")
    selection.add_argument("--all", action="store_true", help="Process the entire training split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=.8)
    parser.add_argument("--minimum-group-size", type=int, default=500)
    parser.add_argument("--validation", type=Path, default=ROOT / "results/generated/lid_validation.json")
    args = parser.parse_args()
    if args.sample is not None and args.sample < 1 or args.minimum_group_size < 1:
        parser.error("Sample size and minimum group size must be positive")
    if not args.validation.exists():
        parser.error("Run python src/language_identification.py --validate first")
    identifier = LanguageIdentifier(args.threshold, args.batch_size, args.threads)
    validation = json.loads(args.validation.read_text(encoding="utf-8"))
    metadata = identifier.metadata()
    check_validation(validation, metadata)
    rows = load_en2cs_train()
    indices = list(range(len(rows)))
    if not args.all:
        indices = sorted(random.Random(args.seed).sample(indices, min(args.sample or 100, len(indices))))
    # Similar-length batches reduce CPU padding work; restore source order below.
    processing_order = sorted(indices, key=lambda i: (len(rows[i]["CS"]), i))
    records, annotations = [], []
    for offset in range(0, len(indices), args.batch_size):
        selected = processing_order[offset:offset + args.batch_size]
        predictions = identifier.predict_batch([rows[i]["CS"] for i in selected])
        for row_id, preds in zip(selected, predictions):
            stats = switching_statistics(p.label for p in preds)
            candidate = (stats["english_word_count"] > 0 and stats["spanish_word_count"] > 0
                         and stats["reliable_word_count"] >= 10 and stats["eligible_boundary_count"] >= 5
                         and stats["reliable_fraction"] >= .6 and (stats["spf"] or 0) > 0)
            records.append({"train_row_id": row_id, **rows[row_id], **stats,
                            "frequency_range": frequency_range(stats["spf"]), "group_candidate": candidate})
            annotations.append({"train_row_id": row_id, "predictions": [asdict(p) for p in preds]})
        if offset % (args.batch_size * 20) == 0:
            print(f"Analyzed {min(offset + args.batch_size, len(indices))}/{len(indices)}", flush=True)
    import pandas as pd
    records.sort(key=lambda record: record["train_row_id"])
    annotations.sort(key=lambda record: record["train_row_id"])
    stem = "train_switching_full" if args.all else f"train_switching_sample{len(indices)}_seed{args.seed}"
    processed = ROOT / "data/processed"
    results = ROOT / "results/generated"
    processed.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(processed / f"{stem}.tsv", sep="\t", index=False)
    with (processed / f"{stem}_tokens.jsonl").open("w", encoding="utf-8") as stream:
        for item in annotations:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = {"model": metadata, "seed": args.seed, "full_training_split": args.all,
              "training_rows_available": len(rows), "train_row_ids": indices,
              "input_sha256": sha256_file(ROOT / "data/raw/train.tsv"),
              "validation_sha256": sha256_file(args.validation),
              "metric_implementation_sha256": sha256_file(Path(__file__).with_name("switching_metrics.py")),
              "analysis_implementation_sha256": sha256_file(__file__),
              "summary": summarize(records, args.minimum_group_size)}
    write_json(results / f"{stem}_summary.json", report)
    save_plots(records, results / f"{stem}.png")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved {processed / stem} (.tsv, _tokens.jsonl); plots and summary: {results}")


if __name__ == "__main__":
    main()
