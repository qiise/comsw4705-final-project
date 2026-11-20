"""Standard-library configuration and experiment provenance."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/llama3_qlora.json"
CONDITIONS = ("random", "low", "medium", "high")
INSTRUCTION = ("Convert the following English sentence into natural Spanish-English "
               "code-switched text while preserving its original meaning. Return only the code-switched sentence.")


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    required = set(json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8")))
    if set(config) != required:
        raise ValueError(f"Configuration fields differ: missing {required-set(config)}, extra {set(config)-required}")
    if config["model_id"] != "meta-llama/Meta-Llama-3-8B-Instruct":
        raise ValueError("This pipeline requires the specified official Llama 3 8B Instruct checkpoint")
    if len(config["revision"]) != 40 or any(c not in "0123456789abcdef" for c in config["revision"]):
        raise ValueError("Pin model revision to a full commit SHA")
    for key in ("expected_examples", "max_sequence_length", "lora_rank", "lora_alpha", "per_device_batch_size",
                "gradient_accumulation_steps", "num_train_epochs", "logging_steps", "save_total_limit",
                "generation_max_new_tokens", "evaluation_sample_size", "smoke_examples", "smoke_optimizer_steps"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("Invalid seed")
    if not 2 <= config["max_sequence_length"] <= 8192:
        raise ValueError("Sequence limit must fit Llama 3's 8192-token context")
    for key in ("lora_dropout", "warmup_ratio"):
        if not isinstance(config[key], (int, float)) or not 0 <= config[key] < 1:
            raise ValueError(f"Invalid {key}")
    for key in ("learning_rate", "max_grad_norm", "weight_decay"):
        if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"Invalid {key}")
    if config["learning_rate"] == 0 or config["max_grad_norm"] == 0:
        raise ValueError("Learning rate and gradient norm must be positive")
    allowed = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if not config["target_modules"] or not set(config["target_modules"]) <= allowed or len(set(config["target_modules"])) != len(config["target_modules"]):
        raise ValueError("Invalid Llama LoRA targets")
    if config["quantization"] != "nf4" or config["compute_dtype"] != "float16":
        raise ValueError("This T4 protocol requires NF4 and FP16")
    for key in ("double_quantization", "gradient_checkpointing", "generation_do_sample"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if not config["gradient_checkpointing"] or config["generation_do_sample"]:
        raise ValueError("This controlled protocol requires checkpointing and greedy generation")
    if config["optimizer"] != "paged_adamw_8bit" or config["lr_scheduler_type"] not in {"inverse_sqrt", "linear", "cosine"}:
        raise ValueError("Unsupported optimizer/scheduler")
    return config


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol(config):
    return {"config": config, "instruction": INSTRUCTION, "format": "llama3_chat_preserve_whitespace_v1",
            "loss": "target_and_eot_only", "truncation": "reject_all_overlength",
            "implementation": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dataset_for(condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown training condition")
    return ROOT / f"data/processed/train_{condition}_spf.tsv"


def infer_condition(dataset):
    matches = [c for c in CONDITIONS if Path(dataset).resolve() == dataset_for(c).resolve()]
    if not matches:
        raise ValueError("Use one of the four validated training subset paths")
    return matches[0]


def output_directory(condition, mode):
    return ROOT / "outputs" / ("dry_runs" if mode == "dry_run" else "smoke" if mode == "smoke" else "adapters") / condition
