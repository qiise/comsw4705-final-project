"""Preserve TSV text and create explicitly response-only Llama chat labels."""
import argparse
import csv
import hashlib
from pathlib import Path

from .config import DEFAULT_CONFIG, INSTRUCTION, ROOT, file_hash, load_config, save_json


def load_pairs(path, expected_count=None):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not {"EN", "CS"} <= set(reader.fieldnames or []):
            raise ValueError("TSV must contain EN and CS columns")
        rows = list(reader)
    for i, row in enumerate(rows):
        if None in row or any(row.get(k) is None or not row[k].strip() for k in ("EN", "CS")):
            raise ValueError(f"Malformed/empty EN or CS at row {i}")
        if any(marker in row[k] for k in ("EN", "CS") for marker in
               ("<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")):
            raise ValueError(f"Reserved Llama control token in source text at row {i}")
    if not rows or expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} rows; found {len(rows)}")
    return [{"EN": r["EN"], "CS": r["CS"]} for r in rows]


def messages(source):
    return [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": source}]


def configure_tokenizer(tokenizer):
    if tokenizer.bos_token_id != 128000 or tokenizer.convert_tokens_to_ids("<|eot_id|>") != 128009:
        raise ValueError("Not a compatible Llama 3.2 3B Instruct tokenizer")
    
    template = tokenizer.chat_template
    if not isinstance(template, str) or "<|start_header_id|>" not in template or "<|eot_id|>" not in template:
            raise ValueError("Expected the official Llama 3 chat template")
   
    #Preserve source and target whitespace while retaining Llama's 
    #original chat serialization. 
    replacements = {
        "messages[0]['content']|trim": "messages[0]['content']",
        "message['content'] | trim": "message['content']",
    }

    for old, new in replacements.items():
        template = template.replace(old, new)
    if "trim" in template:
        raise ValueError("Unrecognized whitespace-trimming chat template; inspect before use")
    
    tokenizer.pad_token = "<|eot_id|>"
    tokenizer.padding_side = "right"
    return tokenizer


def load_tokenizer(config, local_path=None, allow_download=False):
    if not local_path and not allow_download:
        snapshot = (ROOT / ".cache/huggingface/hub" / ("models--" + config["model_id"].replace("/", "--"))
                    / "snapshots" / config["revision"])
        if not (snapshot / "tokenizer.json").is_file():
            raise OSError("Official Llama tokenizer is not in the project cache")
    from transformers import AutoTokenizer
    kwargs = {"local_files_only": not allow_download, "trust_remote_code": False, "use_fast": True}
    if local_path:
        tokenizer = AutoTokenizer.from_pretrained(str(local_path), **kwargs)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["revision"],
                    cache_dir=str(ROOT / ".cache/huggingface/hub"), **kwargs)
    return configure_tokenizer(tokenizer)


def prompt_text(tokenizer, source):
    return tokenizer.apply_chat_template(messages(source), tokenize=False, add_generation_prompt=True)


def encode_prompt(tokenizer, source):
    text = prompt_text(tokenizer, source)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
        raise ValueError("Tokenizer altered the prompt text")
    return ids


def tokenize_pairs(rows, tokenizer, max_length):
    features, details, overlength = [], [], []
    for i, row in enumerate(rows):
        prefix = prompt_text(tokenizer, row["EN"])
        eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        rendered = tokenizer.apply_chat_template(messages(row["EN"]) + [{"role": "assistant", "content": row["CS"]}],
                                                  tokenize=False, add_generation_prompt=False)
        if rendered != prefix + row["CS"] + "<|eot_id|>":
            raise ValueError(f"Chat template changed source/target formatting at row {i}")
        prompt_ids = encode_prompt(tokenizer, row["EN"])
        # Separate encoding guarantees a fixed generation prefix and an exact
        # target-loss boundary even if BPE would merge whitespace at the join.
        target_ids = tokenizer.encode(row["CS"], add_special_tokens=False)
        if tokenizer.decode(target_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != row["CS"]:
            raise ValueError(f"Tokenizer altered target text at row {i}")
        ids = prompt_ids + target_ids + [eot]
        labels = [-100] * len(prompt_ids) + target_ids + [eot]
        item = {"row_id": i, "source_text_tokens": len(tokenizer.encode(row["EN"], add_special_tokens=False)),
                "prompt_tokens": len(prompt_ids), "target_text_tokens": len(target_ids),
                "supervised_tokens_including_eot": len(target_ids) + 1, "sequence_tokens": len(ids)}
        details.append(item)
        if len(ids) > max_length:
            overlength.append(item)
        features.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    report = {"examples": len(rows), "tokenizer_available": True,
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "tokenizer_backend_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
            if hasattr(tokenizer, "backend_tokenizer") else "mock_test_only",
        "totals": {key: sum(r[key] for r in details) for key in details[0] if key != "row_id"},
        "maximum_sequence_tokens": max(r["sequence_tokens"] for r in details),
        "overlength_examples": overlength, "per_example_tokens": details,
        "truncation": "none; any overlength example blocks training"}
    return features, report


class TargetOnlyCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        import torch
        longest = max(len(row["input_ids"]) for row in examples)
        output = {key: [] for key in ("input_ids", "attention_mask", "labels")}
        for row in examples:
            n = len(row["input_ids"])
            if not n == len(row["attention_mask"]) == len(row["labels"]):
                raise ValueError("Misaligned training feature")
            for key, fill in (("input_ids", self.pad_token_id), ("attention_mask", 0), ("labels", -100)):
                output[key].append(row[key] + [fill] * (longest - n))
        return {key: torch.tensor(value, dtype=torch.long) for key, value in output.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--download-tokenizer", action="store_true", help="Tokenizer only; never model weights")
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/token_counts.json")
    args = parser.parse_args()
    config = load_config(args.config)
    rows = load_pairs(args.dataset, config["expected_examples"])
    tokenizer = load_tokenizer(config, args.tokenizer_path, args.download_tokenizer)
    _, report = tokenize_pairs(rows, tokenizer, config["max_sequence_length"])
    save_json(args.output, {"dataset_sha256": file_hash(args.dataset), **report})
    print(f"{len(rows)} examples; Llama token totals: {report['totals']}; overlength: {len(report['overlength_examples'])}")
    if report["overlength_examples"]:
        raise SystemExit("Overlength examples found; adjust the shared configuration before any run")


if __name__ == "__main__":
    main()
