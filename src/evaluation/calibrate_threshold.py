"""Fit a scalar Fp threshold on separate, genuine human/machine examples."""
import argparse
from pathlib import Path
import json

from .common import (ROOT, add_scorer_arguments, implementation_hashes, make_scorer,
                     membership, read_table, require_disjoint, sha256, valid_record,
                     write_json, write_scores)
from .human_likeliness import calibrate_threshold


def run(args):
    human = read_table(args.human, ["example_id", "text"])
    machine = read_table(args.machine, ["example_id", "text"])
    if not human or not machine:
        raise ValueError("Nonempty genuine human and machine examples are required")
    for name, rows in (("human", human), ("machine", machine)):
        if (any(not r["example_id"] for r in rows) or len({r["example_id"] for r in rows}) != len(rows)
                or len(membership(rows)["text_hashes"]) != len(rows)):
            raise ValueError(f"Duplicate/empty calibration IDs or texts in {name}")
    require_disjoint(membership(human), membership(machine))
    reserved = {"ids": [], "text_hashes": []}
    for path in args.held_out:
        other = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else membership(read_table(path, []))
        if not other.get("text_hashes"):
            raise ValueError(f"{path}: no held-out texts recognized")
        for key in reserved:
            reserved[key] = sorted(set(reserved[key]) | set(other[key]))
    calibration_membership = membership(human + machine)
    require_disjoint(calibration_membership, reserved)
    scorer = make_scorer(args)
    records = scorer.score([r["text"] for r in human + machine],
                           [r["example_id"] for r in human + machine], args.batch_size, args.save_tokens)
    for i, record in enumerate(records):
        record["known_class"] = "h" if i < len(human) else "m"
    if not all(valid_record(r) for r in records):
        write_scores(args.output.with_name(args.output.stem + "_failed_scores"), records)
        raise ValueError("Calibration contains empty, failed or truncated scores; inspect failed_scores")
    fitted = calibrate_threshold([r["mean_fp"] for r in records[:len(human)]],
                                 [r["mean_fp"] for r in records[len(human):]])
    report = {"schema": "fp_calibration_v1", "settings": scorer.settings,
        "scoring_signature": scorer.signature, "fit": fitted,
        "human_description": args.human_description, "machine_description": args.machine_description,
        "input_sha256": {str(p): sha256(p) for p in [args.human, args.machine, *args.held_out]},
        "calibration_membership": calibration_membership, "reserved_evaluation_membership": reserved,
        "implementation_sha256": implementation_hashes(),
        "caution": "Threshold fitted on calibration only; domain suitability and independent validation still required"}
    write_scores(args.output.with_name(args.output.stem + "_scores"), records)
    write_json(args.output, report)
    print(f"Saved empirical threshold {fitted['threshold']:.6f} to {args.output}; fit accuracy is not held-out performance")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", type=Path, required=True, help="CSV/TSV: example_id,text")
    parser.add_argument("--machine", type=Path, required=True, help="CSV/TSV: example_id,text")
    parser.add_argument("--human-description", required=True)
    parser.add_argument("--machine-description", required=True)
    parser.add_argument("--held-out", type=Path, nargs="+", required=True,
                        help="Held-out CSV/TSV or held_out_manifest.json; used ONLY for overlap exclusion")
    parser.add_argument("--output", type=Path, default=ROOT / "results/generated/naturalness/calibration.json")
    add_scorer_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
