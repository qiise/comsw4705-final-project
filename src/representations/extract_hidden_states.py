"""Extract final text-token states for one NF4 model per invocation."""
import argparse
import hashlib
from pathlib import Path

from src.training.config import CONDITIONS, DEFAULT_CONFIG, ROOT, file_hash, load_config
from src.training.generate import verify_adapter
from src.training.prepare_data import load_tokenizer
from .prepare_analysis_data import DEFAULT_DATA, DEFAULT_DEV, validate_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["base", *CONDITIONS], required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV)
    parser.add_argument("--adapters-root", type=Path, default=Path("/content/google_drive_backup/MyDrive/NLP_Final_Project/outputs/adapters"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/representations/activations")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit is not None and args.limit < 1:
        parser.error("batch-size and limit must be positive")
    config = load_config(args.config)
    rows = validate_selection(args.data, args.dev)
    if args.limit is not None:
        rows = rows[:args.limit]
    adapter = args.adapters_root / args.condition / "adapter"
    run = None
    if args.condition != "base":
        run = verify_adapter(adapter.parent, config)
        if run.get("condition") != args.condition:
            raise ValueError("Adapter condition mismatch")

    import torch
    from src.training.runtime import check_gpu, load_base, seed_runtime
    runtime = check_gpu()
    seed_runtime(config["seed"])
    tokenizer = load_tokenizer(config, allow_download=True)
    signature = {
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "tokenizer_backend_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
    }
    if run is not None and run.get("tokenizer_signature") != signature:
        raise ValueError("Tokenizer differs from training manifest")
    # Plain reference text with one BOS, no chat prompt, EOS, or EOT.
    encoded = []
    for row in rows:
        tokens = tokenizer.encode(row["reference_cs"], add_special_tokens=False)
        if not tokens or any(t in tokenizer.all_special_ids for t in tokens):
            raise ValueError(f"Empty text or reserved token in {row['example_id']}")
        encoded.append([tokenizer.bos_token_id, *tokens])
    model = load_base(config)
    if run is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    layers = model.config.num_hidden_layers
    if max(map(len, encoded)) > model.config.max_position_embeddings:
        raise ValueError("Reference exceeds model context; truncation is forbidden")
    batches = []
    with torch.inference_mode():
        for start in range(0, len(encoded), args.batch_size):
            sequences = encoded[start:start + args.batch_size]
            width = max(map(len, sequences))
            ids = torch.tensor([s + [tokenizer.pad_token_id] * (width - len(s)) for s in sequences], device="cuda:0")
            mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences], device="cuda:0")
            output = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False, return_dict=True)
            if len(output.hidden_states) != layers + 1:
                raise ValueError("Unexpected hidden-state indexing")
            last = mask.sum(dim=1) - 1
            batch_indices = torch.arange(len(sequences), device=ids.device)
            batches.append(torch.stack([h[batch_indices, last].float().cpu() for h in output.hidden_states[1:]]))
            del output, ids, mask, last, batch_indices
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{args.condition}.pt"
    torch.save({
        "condition": args.condition, "example_ids": [r["example_id"] for r in rows],
        "layer_indices": list(range(1, layers + 1)), "hidden_states": torch.cat(batches, dim=1),
        "analysis_dataset_sha256": file_hash(args.data),
        "model_metadata": {"model_id": config["model_id"], "revision": config["revision"],
                           "quantization": "nf4", "compute_dtype": "float16", "double_quantization": config["double_quantization"]},
        "tokenizer_metadata": {**signature, "bos_token_id": tokenizer.bos_token_id, "pad_token_id": tokenizer.pad_token_id},
        "representation": "BOS + raw reference; final text token; no EOS; HF hidden_states[1:] (last layer includes final RMSNorm)",
        "adapter_manifest": run, "runtime": runtime,
    }, path)
    print(f"Saved {args.condition}: [{layers}, {len(rows)}, {model.config.hidden_size}] to {path}")


if __name__ == "__main__":
    main()
