"""Fixed dev sources to the evaluator's exact five-column generation CSV."""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import random

from .config import CONDITIONS, DEFAULT_CONFIG, ROOT, digest, file_hash, load_config, protocol, save_json
from .prepare_data import load_pairs, load_tokenizer, encode_prompt

FIELDS = ["example_id", "model_name", "source_en", "reference_cs", "generated_cs"]
MODEL_NAMES = {"base": "base_llama", "random": "random_ft_llama", "low": "low_spf_ft_llama",
               "medium": "medium_spf_ft_llama", "high": "high_spf_ft_llama"}


def evaluation_rows(rows, sample_size, seed):
    if not 1 <= sample_size <= len(rows):
        raise ValueError("Evaluation sample exceeds development split")
    indices = sorted(random.Random(seed).sample(range(len(rows)), sample_size))
    return [{"example_id": f"dev:{i}", "source_en": rows[i]["EN"], "reference_cs": rows[i]["CS"]} for i in indices]


def write_generations(path, records):
    if any(set(r) != set(FIELDS) for r in records):
        raise ValueError("Generation CSV must have exactly the five evaluator columns")
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def verify_adapter(run_directory, config):
    path = Path(run_directory)
    report = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    if (report.get("training_complete") is not True or report.get("mode") != "full_training"
            or report.get("protocol_hash") != digest(protocol(config))):
        raise ValueError(f"Adapter is unfinished, a smoke adapter, or uses different settings/code: {path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["base", *CONDITIONS, "all"], required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--adapters-root", type=Path, default=ROOT / "outputs/adapters")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/generations")
    parser.add_argument("--dry-run", action="store_true", help="Validate dev IDs/prompts only; generate no text")
    args = parser.parse_args()
    config = load_config(args.config)
    dev = ROOT / "data/raw/dev.tsv"
    selected = evaluation_rows(load_pairs(dev), config["evaluation_sample_size"], config["seed"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity = {"dev_sha256": file_hash(dev), "example_ids": [r["example_id"] for r in selected],
                "protocol_hash": digest(protocol(config)), "decoding": {"do_sample": False, "num_beams": 1,
                "max_new_tokens": config["generation_max_new_tokens"], "seed": config["seed"]},
                "base_inference": "same NF4 FP16 loading as adapter conditions"}
    if args.dry_run:
        save_json(args.output_dir / "generation_dry_run.json", identity)
        print(f"Generation dry run: {len(selected)} fixed dev IDs; no weights loaded and no outputs invented")
        return
    manifest_path = args.output_dir / "evaluation_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Existing evaluation directory has different inputs/settings; select a new --output-dir")
    save_json(manifest_path, identity)
    names = ["base", *CONDITIONS] if args.condition == "all" else [args.condition]
    for name in names:
        if name != "base":
            run = verify_adapter(args.adapters_root / name, config)
            if run["condition"] != name:
                raise ValueError("Adapter directory condition mismatch")
    from .runtime import check_gpu, load_base, seed_runtime, greedy_response
    check_gpu()
    tokenizer = load_tokenizer(config, allow_download=True)
    tokenizer_signature = {"chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
                           "tokenizer_backend_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()}
    for name in names:
        if name != "base" and verify_adapter(args.adapters_root / name, config).get("tokenizer_signature") != tokenizer_signature:
            raise ValueError("Generation tokenizer differs from the training tokenizer")
    combined = []
    for name in names:
        seed_runtime(config["seed"])
        model = load_base(config)
        if name != "base":
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(args.adapters_root / name / "adapter"), is_trainable=False)
        records, diagnostics = [], []
        for row in selected:
            response, detail = greedy_response(model, tokenizer, encode_prompt(tokenizer, row["source_en"]),
                                                config["generation_max_new_tokens"])
            records.append({**row, "model_name": MODEL_NAMES[name], "generated_cs": response})
            diagnostics.append({"example_id": row["example_id"], **detail})
        write_generations(args.output_dir / f"{name}.csv", records)
        save_json(args.output_dir / f"{name}_generation_details.json", diagnostics)
        combined.extend(records)
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        print(f"Saved {name}: {len(records)} dev outputs", flush=True)
    if args.condition == "all":
        write_generations(args.output_dir / "all_conditions.csv", combined)


if __name__ == "__main__":
    main()
