"""Compare supplied real generations with a single frozen Fp discriminator."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from .common import (ROOT, add_scorer_arguments, implementation_hashes, make_scorer,
                     membership, read_table, require_disjoint, sha256, summarize,
                     valid_record, write_json, write_scores)
from .human_likeliness import human_likeliness

COLUMNS = ["example_id", "model_name", "source_en", "reference_cs", "generated_cs"]


def validate_generations(rows):
    if not rows:
        raise ValueError("No supplied generations")
    by_model, sources = defaultdict(set), {}
    for row in rows:
        row_id, model = row["example_id"], row["model_name"]
        if not row_id or not model or row_id in by_model[model]:
            raise ValueError("Empty ID/model or duplicate (model_name, example_id)")
        by_model[model].add(row_id)
        pair = (row["source_en"], row["reference_cs"])
        if row_id in sources and sources[row_id] != pair:
            raise ValueError(f"Inconsistent source/reference for {row_id}")
        sources[row_id] = pair
    if any(ids != next(iter(by_model.values())) for ids in by_model.values()):
        raise ValueError("All model conditions must supply the same example IDs")
    return sorted(by_model)


def load_calibration(path, signature, rows):
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if artifact.get("schema") != "fp_calibration_v1" or artifact.get("scoring_signature") != signature:
        raise ValueError("Calibration must match the frozen discriminator and ALL scoring settings")
    if not artifact.get("human_description") or not artifact.get("machine_description"):
        raise ValueError("Calibration provenance missing")
    if min(artifact["fit"]["human_count"], artifact["fit"]["machine_count"]) < 1:
        raise ValueError("Both calibration classes required")
    require_disjoint(artifact["calibration_membership"], membership(rows))
    return artifact["fit"]["threshold"]


def aggregate_comparisons(records, model_names, threshold=None):
    # Exclude failed/empty/partial examples from ALL conditions, so every
    # aggregate uses the same evaluation IDs. Keep every record in raw exports.
    valid_ids = [{r["example_id"] for r in records if r["model_name"] == name and valid_record(r)}
                 for name in model_names]
    common_ids = set.intersection(*valid_ids)
    summaries = {}
    for name in model_names:
        all_rows = [r for r in records if r["model_name"] == name]
        common = [r for r in all_rows if r["example_id"] in common_ids]
        summaries[name] = {**summarize(common), "num_supplied": len(all_rows),
            "num_excluded_for_paired_comparison": len(all_rows) - len(common),
            "all_supplied_diagnostics": summarize(all_rows), "threshold": threshold,
            "h_score": human_likeliness([r["mean_fp"] for r in common], threshold)["h_score"] if threshold is not None else None}
    return summaries, sorted(common_ids)


def comparison_plots(summaries, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    valid = [(name, r) for name, r in summaries.items() if r["mean_fp"] is not None]
    # Remove only this tool's old plots so an uncalibrated/failed rerun cannot
    # leave a previous h-score chart looking like a current result.
    for filename in ("model_fp_comparison.png", "model_h_score_comparison.png"):
        (output / filename).unlink(missing_ok=True)
    if not valid:
        return
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.bar([n for n, _ in valid], [r["mean_fp"] for _, r in valid],
             yerr=[r["std_sentence_fp"] or 0 for _, r in valid], capsize=4)
    axis.set(ylabel="Mean sentence Fp (error bars: sentence SD)", title="Frozen GPT-2 probability fractions")
    axis.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output / "model_fp_comparison.png", dpi=160)
    plt.close(fig)
    if valid[0][1]["threshold"] is not None:
        fig, axis = plt.subplots(figsize=(9, 5))
        axis.bar([n for n, _ in valid], [r["h_score"] for _, r in valid])
        axis.set(ylim=(0, 1), ylabel="h-score", title="Equation 1; common calibrated threshold")
        axis.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(output / "model_h_score_comparison.png", dpi=160)
        plt.close(fig)


def run(args):
    rows = read_table(args.input, COLUMNS)
    names = validate_generations(rows)
    scorer = make_scorer(args)
    threshold = load_calibration(args.calibration, scorer.signature, rows) if args.calibration else None
    records = scorer.score([r["generated_cs"] for r in rows],
                           [r["example_id"] for r in rows], args.batch_size, args.save_tokens)
    for record, original in zip(records, rows):
        # Extra CSV columns must not override computed scores/error metadata.
        record.update({column: original[column] for column in COLUMNS})
    summaries, common_ids = aggregate_comparisons(records, names, threshold)
    args.output.mkdir(parents=True, exist_ok=True)
    write_scores(args.output / "generation_scores", records)
    report = {"input_sha256": sha256(args.input), "settings": scorer.settings,
        "scoring_signature": scorer.signature, "implementation_sha256": implementation_hashes(),
        "calibration_sha256": sha256(args.calibration) if args.calibration else None,
        "threshold_status": "separate empirical calibration supplied" if args.calibration else "not calibrated; h-score omitted",
        "common_evaluated_ids": common_ids, "models": summaries}
    write_json(args.output / "comparison_summary.json", report)
    with (args.output / "comparison_table.tsv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["model_name", "num_supplied", "num_evaluated", "mean_fp", "std_sentence_fp", "threshold", "h_score", "num_excluded_for_paired_comparison"]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows({"model_name": name, **summary} for name, summary in summaries.items())
    comparison_plots(summaries, args.output)
    if not common_ids:
        raise ValueError("No common successfully scored examples; inspect generation_scores for errors")
    print(f"Evaluated {len(common_ids)} common examples across {len(names)} conditions; saved {args.output}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV/TSV with the five generation columns")
    parser.add_argument("--calibration", type=Path, help="Optional empirical calibration.json; no default threshold")
    parser.add_argument("--output", type=Path, default=ROOT / "results/generated/naturalness/model_comparison")
    add_scorer_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
