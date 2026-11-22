"""CPU preflight, five-step GPU smoke, and independent Llama QLoRA training."""
import argparse
import gc
import json
import math
from pathlib import Path
import random

from .config import (DEFAULT_CONFIG, ROOT, digest, file_hash, infer_condition, load_config,
                     output_directory, protocol, save_json)
from .prepare_data import (TargetOnlyCollator, load_pairs, load_tokenizer, messages,
                           tokenize_pairs, encode_prompt)


def verify_smoke(path, config):
    if not Path(path).is_file():
        raise ValueError(f"Run the five-step GPU smoke first; missing {path}")
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if (report.get("success") is not True or report.get("protocol_hash") != digest(protocol(config))
            or report.get("optimizer_steps", 0) < config["smoke_optimizer_steps"]
            or not report.get("adapter_updated") or not report.get("adapter_reloaded")):
        raise ValueError("Smoke report failed or does not match this configuration/code; repeat the GPU smoke")
    return report


def dry_run(args, config, rows, condition):
    output = args.output_dir or output_directory(condition, "dry_run")
    report = {"mode": "cpu_dry_run", "condition": condition, "dataset": str(args.dataset),
        "dataset_sha256": file_hash(args.dataset), "examples": len(rows),
        "protocol": protocol(config), "protocol_hash": digest(protocol(config)),
        "training_output_directory": str(output_directory(condition, "train")),
        "preview_messages": messages(rows[0]["EN"]) + [{"role": "assistant", "content": rows[0]["CS"]}],
        "model_weights_loaded": False, "cuda_initialized_by_pipeline": False,
        "tokenizer_available": False, "actual_llama_token_totals": None,
        "tokenization_status": "not tested: compatible tokenizer not cached"}
    try:
        tokenizer = load_tokenizer(config, args.tokenizer_path, args.download_tokenizer)
    except OSError as exc:
        if args.download_tokenizer or args.tokenizer_path:
            raise RuntimeError("Requested tokenizer unavailable; obtain official gated access and retry") from exc
    else:
        _, token_report = tokenize_pairs(rows, tokenizer, config["max_sequence_length"])
        report.update(tokenizer_available=True, tokenization_status="validated with compatible Llama tokenizer",
                      actual_llama_token_totals=token_report["totals"], tokenization=token_report)
    save_json(output / "dry_run.json", report)
    print(f"CPU dry run: {len(rows)} {condition} pairs; {report['tokenization_status']}; saved {output}")
    if report.get("tokenization", {}).get("overlength_examples"):
        raise ValueError("Overlength examples: inspect dry_run.json; no targets were truncated")
    return report


def train(args, config, rows, condition):
    # No GPU helper/model/PEFT imports occur before the dry-run dispatch.
    from .runtime import check_gpu, load_base, seed_runtime, greedy_response
    hardware = check_gpu()
    smoke_report = None
    if not args.smoke_test:
        smoke_report = verify_smoke(args.smoke_report, config)
    seed_runtime(config["seed"])
    tokenizer = load_tokenizer(config, args.tokenizer_path, allow_download=True)
    all_features, token_report = tokenize_pairs(rows, tokenizer, config["max_sequence_length"])
    tokenizer_signature = {k: token_report[k] for k in ("chat_template_sha256", "tokenizer_backend_sha256")}
    if smoke_report is not None and smoke_report.get("tokenizer_signature") != tokenizer_signature:
        raise ValueError("Training tokenizer differs from the successful smoke tokenizer")
    if token_report["overlength_examples"]:
        save_json(ROOT / "outputs/preflight" / f"{condition}_overlength.json", token_report)
        raise ValueError("Overlength examples found; revise shared maximum length and repeat smoke for all conditions")
    # Check the smoke generation source before downloading or training 3B.
    smoke_source = load_pairs(ROOT / "src/data/raw/dev.tsv")[0]["EN"] if args.smoke_test else None
    output = args.output_dir or output_directory(condition, "smoke" if args.smoke_test else "train")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite existing run: {output}; choose a new --output-dir")
    output.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(rows)))
    if args.smoke_test:
        indices = sorted(random.Random(config["seed"]).sample(indices, min(config["smoke_examples"], len(rows))))
    features = [all_features[i] for i in indices]
    manifest = {"condition": condition, "mode": "gpu_smoke" if args.smoke_test else "full_training",
        "dataset": str(args.dataset), "dataset_sha256": file_hash(args.dataset),
        "protocol": protocol(config), "protocol_hash": digest(protocol(config)), "hardware": hardware,
        "selected_subset_row_ids": indices, "tokenization": token_report, "tokenizer_signature": tokenizer_signature,
        "initialized_from": "fresh original base weights and fresh LoRA adapter", "training_complete": False}
    save_json(output / "run_manifest.json", manifest)
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments, TrainerCallback

    class LogCallback(TrainerCallback):
        def __init__(self):
            self.successful_updates = 0
            self.skipped_updates = 0

        def on_step_end(self, arguments, state, control, optimizer=None, **kwargs):
            if getattr(optimizer, "step_was_skipped", False):
                self.skipped_updates += 1
            else:
                self.successful_updates += 1

        def on_log(self, arguments, state, control, logs=None, **kwargs):
            with (output / "training_log.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")

    try:
        model = load_base(config)
        found = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
        if not set(config["target_modules"]) <= found:
            raise ValueError("Configured LoRA target modules are missing from the loaded model")
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(r=config["lora_rank"], lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"], target_modules=config["target_modules"], bias="none", task_type="CAUSAL_LM"))
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not trainable or any("lora_" not in name for name in trainable):
            raise ValueError("Expected only LoRA parameters to be trainable")
        before = {name: p.detach().float().cpu().clone() for name, p in trainable.items()}
        training_args = TrainingArguments(output_dir=str(output / "checkpoints"),
            per_device_train_batch_size=config["per_device_batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            num_train_epochs=config["num_train_epochs"], max_steps=config["smoke_optimizer_steps"] if args.smoke_test else -1,
            learning_rate=config["learning_rate"], lr_scheduler_type=config["lr_scheduler_type"], warmup_ratio=config["warmup_ratio"],
            weight_decay=config["weight_decay"], max_grad_norm=config["max_grad_norm"], optim=config["optimizer"],
            fp16=True, bf16=False, tf32=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, seed=config["seed"], data_seed=config["seed"],
            eval_strategy="no", save_strategy="no" if args.smoke_test else "epoch", save_total_limit=config["save_total_limit"],
            logging_strategy="steps", logging_steps=config["logging_steps"], logging_nan_inf_filter=False, report_to=[],
            dataloader_num_workers=0, remove_unused_columns=False, label_names=["labels"])
        callback = LogCallback()
        trainer = Trainer(model=model, args=training_args, train_dataset=features,
                          data_collator=TargetOnlyCollator(tokenizer.pad_token_id), callbacks=[callback])
        torch.cuda.reset_peak_memory_stats()
        result = trainer.train()
        if not math.isfinite(result.training_loss):
            raise ValueError("Non-finite training loss")
        deltas = {name: float((p.detach().float().cpu() - before[name]).abs().max()) for name, p in trainable.items()}
        if not all(math.isfinite(x) for x in deltas.values()) or max(deltas.values()) <= 0:
            raise ValueError("LoRA parameters did not receive a finite update")
        if args.smoke_test and trainer.state.global_step != config["smoke_optimizer_steps"]:
            raise ValueError("Smoke did not complete all requested optimizer steps")
        if args.smoke_test and callback.successful_updates != config["smoke_optimizer_steps"]:
            raise ValueError("FP16 optimizer updates were skipped; smoke is not successful")
        adapter = output / "adapter"
        model.save_pretrained(adapter, safe_serialization=True)
        tokenizer.save_pretrained(adapter)
        trainer.save_state()
        metrics = {"optimizer_steps": trainer.state.global_step, "training_loss": result.training_loss,
            "successful_optimizer_updates": callback.successful_updates, "skipped_optimizer_updates": callback.skipped_updates,
            "max_adapter_parameter_change": max(deltas.values()), "adapter_updated": True,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "adapter_reloaded": False}
        if args.smoke_test:
            # Release trainer/optimizer/model references before reloading 3B.
            del trainer, model, trainable, before
            gc.collect()
            torch.cuda.empty_cache()
            reloaded = PeftModel.from_pretrained(load_base(config), str(adapter), is_trainable=False)
            generated, generation_info = greedy_response(reloaded, tokenizer, encode_prompt(tokenizer, smoke_source),
                                                          config["generation_max_new_tokens"])
            if not generated.strip():
                raise ValueError("Adapter reloaded but produced an empty response; smoke not passed")
            metrics.update(adapter_reloaded=True, generation_source=smoke_source, generated_cs=generated,
                           generation_info=generation_info)
            save_json(output / "smoke_result.json", {"success": True, "protocol_hash": manifest["protocol_hash"],
                                                      "hardware": hardware, "tokenizer_signature": tokenizer_signature, **metrics})
        manifest.update(training_complete=True, metrics=metrics)
        save_json(output / "run_manifest.json", manifest)
        save_json(output / "metrics.json", metrics)
        print(f"Completed {'GPU smoke' if args.smoke_test else condition + ' training'}; adapter: {adapter}")
        return manifest
    except Exception as exc:
        save_json(output / "failure.json", {"success": False, "error": f"{type(exc).__name__}: {exc}",
                                           "protocol_hash": manifest["protocol_hash"]})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--download-tokenizer", action="store_true", help="Dry run may download tokenizer files only")
    parser.add_argument("--smoke-report", type=Path, default=ROOT / "outputs/smoke/random/smoke_result.json")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    condition = infer_condition(args.dataset)
    rows = load_pairs(args.dataset, config["expected_examples"])
    if args.dry_run:
        return dry_run(args, config, rows, condition)
    return train(args, config, rows, condition)


if __name__ == "__main__":
    main()
