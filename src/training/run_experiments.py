"""Preflight all four subsets; full runs require an explicit flag and passed smoke."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .config import CONDITIONS, DEFAULT_CONFIG, ROOT, dataset_for, load_config, save_json
from .train_qlora import verify_smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-all", action="store_true", help="Explicitly run independent GPU experiments after preflight")
    parser.add_argument("--download-tokenizer", action="store_true")
    parser.add_argument("--smoke-report", type=Path, default=ROOT / "outputs/smoke/random/smoke_result.json")
    args = parser.parse_args()
    if args.run_all:
        verify_smoke(args.smoke_report, load_config(args.config))
    reports = {}
    for condition in CONDITIONS:
        cmd = [sys.executable, "-m", "src.training.train_qlora", "--dry-run", "--dataset", str(dataset_for(condition)),
               "--config", str(args.config.resolve())]
        if args.download_tokenizer:
            cmd.append("--download-tokenizer")
        subprocess.run(cmd, cwd=ROOT, check=True)
        reports[condition] = json.loads((ROOT / f"outputs/dry_runs/{condition}/dry_run.json").read_text(encoding="utf-8"))
    save_json(ROOT / "outputs/dry_runs/all_conditions.json", reports)
    if args.run_all:
        if not all(r["tokenizer_available"] for r in reports.values()):
            raise ValueError("Actual Llama tokenizer must pass preflight for every condition before full runs")
        for condition in CONDITIONS:
            # New interpreter, base checkpoint and fresh adapter each time.
            subprocess.run([sys.executable, "-m", "src.training.train_qlora", "--dataset", str(dataset_for(condition)),
                "--config", str(args.config.resolve()), "--smoke-report", str(args.smoke_report.resolve())], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
