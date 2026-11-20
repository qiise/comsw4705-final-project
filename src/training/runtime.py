"""GPU-only helpers; deliberately never imported by the CPU dry-run path."""
import importlib.metadata
import os

from .config import ROOT

VERSIONS = {"torch": "2.7.1", "transformers": "4.53.2", "peft": "0.16.0",
            "accelerate": "1.8.1", "bitsandbytes": "0.46.1"}


def check_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --dry-run locally; QLoRA requires the GPU VM.")
    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Single-GPU protocol: set CUDA_VISIBLE_DEVICES=0 and run without torchrun")
    actual = {}
    for package, expected in VERSIONS.items():
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"Missing {package}; install requirements-training.txt") from exc
        actual[package] = version
        if version.split("+")[0] != expected:
            raise RuntimeError(f"Expected {package}=={expected}, found {version}; use the pinned training environment")
    try:
        import bitsandbytes as bnb
        layer = bnb.nn.Linear4bit(16, 16, bias=False, compute_dtype=torch.float16,
                                 quant_type="nf4", compress_statistics=True).to("cuda:0")
        x = torch.randn(2, 16, dtype=torch.float16, device="cuda:0", requires_grad=True)
        layer(x).float().sum().backward()
        del layer, x
        torch.cuda.empty_cache()
    except Exception as exc:
        raise RuntimeError("bitsandbytes NF4 GPU forward/backward failed; check CUDA wheel/driver compatibility") from exc
    return {"versions": actual, "gpu": torch.cuda.get_device_name(0),
            "total_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch_cuda": torch.version.cuda, "capability": list(torch.cuda.get_device_capability(0))}


def seed_runtime(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from transformers import set_seed
    import torch
    set_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_base(config):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=config["double_quantization"])
    model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["revision"],
        cache_dir=str(ROOT / ".cache/huggingface/hub"), quantization_config=quantization,
        torch_dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa",
        trust_remote_code=False, use_safetensors=True, low_cpu_mem_usage=True)
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Model was not loaded in 4 bits")
    if any(str(p.device).startswith(("cpu", "meta")) for p in model.parameters()):
        raise RuntimeError("CPU/disk offloading is not permitted by this protocol")
    return model


def decode_response(tokenizer, full_sequence_ids, prompt_length):
    """Exclude the entire input prefix; preserve response whitespace/spelling."""
    return tokenizer.decode(list(full_sequence_ids)[prompt_length:], skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)


def greedy_response(model, tokenizer, prompt_ids, max_new_tokens):
    import torch
    from transformers import GenerationConfig
    if len(prompt_ids) + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Generation prompt plus response budget exceeds model context; no silent truncation")
    model.eval()
    model.config.use_cache = True
    inputs = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
    # Fresh config prevents checkpoint defaults (temperature/top_p) from changing
    # decoding across conditions. Include both Llama end markers as stops.
    generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
        bos_token_id=tokenizer.bos_token_id, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[tokenizer.convert_tokens_to_ids("<|eot_id|>"), tokenizer.convert_tokens_to_ids("<|end_of_text|>")],
        use_cache=True)
    with torch.inference_mode():
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=generation)
    response_ids = output[0, len(prompt_ids):].tolist()
    text = decode_response(tokenizer, output[0].tolist(), len(prompt_ids))
    return text, {"generated_tokens_including_stop": len(response_ids),
                  "hit_length_limit": len(response_ids) == max_new_tokens and response_ids[-1] not in generation.eos_token_id}
