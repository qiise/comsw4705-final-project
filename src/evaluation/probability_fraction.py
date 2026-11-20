"""Section 3.2 probability fractions, using frozen causal GPT-2 BPE logits.

Fp_t = exp(z[t-1, actual_token_t] - max_v z[t-1, v]).
This is a probability ratio, not probability, token rank, or log-likelihood.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch

MODEL_ID = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/huggingface/hub"


def causal_probability_fractions(logits, input_ids, attention_mask):
    """Return [batch, length-1] ratios and valid-target mask.

    Logits at i predict input_ids at i+1. Both context and target must be
    unmasked. Invalid positions are zero and MUST be excluded from the mean.
    Callers prepend BOS if the first lexical token should be scored.
    """
    if logits.ndim != 3 or input_ids.shape != logits.shape[:2] or attention_mask.shape != input_ids.shape:
        raise ValueError("Expected logits [B,L,V] and aligned IDs/mask [B,L]")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("Attention mask must contain only 0 and 1")
    valid = attention_mask[:, 1:].bool() & attention_mask[:, :-1].bool()
    shifted = logits[:, :-1, :]
    if shifted.dtype in (torch.float16, torch.bfloat16):
        shifted = shifted.float()
    if not torch.isfinite(shifted[valid]).all():
        raise ValueError("Non-finite logits at a scored prediction position")
    actual = shifted.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    ratios = torch.exp(actual - shifted.amax(dim=-1))
    return torch.where(valid, ratios, torch.zeros_like(ratios)), valid


class ProbabilityFractionScorer:
    """Right-padded causal batches, original text preserved, no generated output.

    Use GPT-2's end-of-text/BOS ID solely as initial context. Score every text
    BPE token including punctuation, never BOS/padding or an appended EOS.
    Default overlength behavior is an explicit error, not silent truncation.
    """
    def __init__(self, device="cpu", max_length=None, long_policy="error", threads=4,
                 local_files_only=False, model=None, tokenizer=None):
        if long_policy not in {"error", "truncate"} or threads < 1:
            raise ValueError("Invalid long_policy or thread count")
        torch.set_num_threads(threads)
        if (model is None) != (tokenizer is None):
            raise ValueError("Supply both model and tokenizer, or neither")
        injected = model is not None
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION,
                cache_dir=str(CACHE), local_files_only=local_files_only, use_fast=True)
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION,
                cache_dir=str(CACHE), local_files_only=local_files_only, use_safetensors=True,
                torch_dtype=torch.float32, attn_implementation="eager")
        self.model = model.to(device).eval()
        self.model.requires_grad_(False)
        self.tokenizer = tokenizer
        self.device = device
        self.long_policy = long_policy
        self.max_length = max_length if max_length is not None else model.config.max_position_embeddings
        if not 2 <= self.max_length <= model.config.max_position_embeddings:
            raise ValueError("max_length must be between 2 and the model context limit")
        self.bos_id = tokenizer.bos_token_id
        if self.bos_id is None:
            raise ValueError("Tokenizer must define BOS")
        self.settings = {"metric": "cano_bojar_2020_probability_fraction_v1",
            "metric_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_id": MODEL_ID if not injected else "injected_test_model",
            "revision": REVISION if not injected else "test",
            "max_length_including_bos": self.max_length, "long_policy": long_policy,
            "first_token": "prepend_bos_context", "bos_token_id": self.bos_id,
            "unit": "BPE_subword", "append_eos": False, "dtype": str(next(model.parameters()).dtype),
            "attention": "eager", "device": str(device),
            "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "tokenizers")}}
        self.signature = hashlib.sha256(json.dumps(self.settings, sort_keys=True).encode()).hexdigest()

    def score(self, sentences, sentence_ids=None, batch_size=8, include_tokens=False):
        sentences = list(sentences)
        ids = list(range(len(sentences))) if sentence_ids is None else list(sentence_ids)
        if len(ids) != len(sentences) or batch_size < 1:
            raise ValueError("IDs must align with sentences and batch_size must be positive")
        records, ready = [], []
        for i, (sentence_id, text) in enumerate(zip(ids, sentences)):
            if not isinstance(text, str):
                raise ValueError(f"Sentence {sentence_id}: expected a string")
            encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                     truncation=False, verbose=False)
            token_ids = encoded["input_ids"]
            record = {"sentence_id": sentence_id, "sentence": text,
                "num_input_tokens": len(token_ids), "num_scored_tokens": 0,
                "mean_fp": None, "model_id": self.settings["model_id"],
                "model_revision": self.settings["revision"], "scoring_signature": self.signature,
                "truncated": False, "num_omitted_tokens": 0, "error": None}
            if include_tokens:
                record["tokens"] = []
            records.append(record)
            if not token_ids:
                record["error"] = "empty_input_no_tokens"
                continue
            capacity = self.max_length - 1
            if len(token_ids) > capacity:
                if self.long_policy == "error":
                    record["error"] = f"context_limit_exceeded: {len(token_ids)} text tokens > {capacity}"
                    record["num_omitted_tokens"] = len(token_ids)
                    continue
                record["truncated"] = True
                record["num_omitted_tokens"] = len(token_ids) - capacity
            ready.append((i, token_ids[:capacity], encoded["offset_mapping"][:capacity]))
        for start in range(0, len(ready), batch_size):
            chunk = ready[start:start + batch_size]
            length = max(len(item[1]) + 1 for item in chunk)
            inputs = torch.full((len(chunk), length), self.bos_id, dtype=torch.long, device=self.device)
            mask = torch.zeros_like(inputs)
            for j, (_, token_ids, _) in enumerate(chunk):
                inputs[j, :len(token_ids) + 1] = torch.tensor([self.bos_id, *token_ids], device=self.device)
                mask[j, :len(token_ids) + 1] = 1
            try:
                with torch.inference_mode():
                    logits = self.model(input_ids=inputs, attention_mask=mask, use_cache=False).logits
                    fractions, valid = causal_probability_fractions(logits, inputs, mask)
                for j, (i, token_ids, offsets) in enumerate(chunk):
                    values = fractions[j][valid[j]].double().cpu().tolist()
                    record = records[i]
                    record["num_scored_tokens"] = len(values)
                    record["mean_fp"] = sum(values) / len(values)
                    if include_tokens:
                        record["tokens"] = [{"token_id": token_id,
                            "bpe_token": self.tokenizer.convert_ids_to_tokens(token_id),
                            "start": span[0], "end": span[1], "fp": value}
                            for token_id, span, value in zip(token_ids, offsets, values)]
            except (RuntimeError, ValueError) as exc:
                for i, _, _ in chunk:
                    records[i]["error"] = f"inference_error: {type(exc).__name__}: {exc}"
        return records
