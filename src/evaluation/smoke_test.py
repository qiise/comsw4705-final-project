"""Small real-checkpoint CPU smoke test; no generated text or training."""
import argparse
import math

import torch

from .common import ROOT, write_json
from .probability_fraction import ProbabilityFractionScorer


def run_smoke(local_files_only=False):
    scorer = ProbabilityFractionScorer(local_files_only=local_files_only)
    texts = ["Hello, world!", "I want tacos pero no tengo dinero.", "", "¡Hola! ¿Cómo estás?"]
    single = scorer.score(texts, batch_size=1, include_tokens=True)
    batched = scorer.score(texts, batch_size=4, include_tokens=True)
    for a, b in zip(single, batched):
        if a["mean_fp"] is None:
            if a["error"] != "empty_input_no_tokens":
                raise AssertionError(a)
            continue
        if b["error"] or a["num_scored_tokens"] != b["num_scored_tokens"]:
            raise AssertionError(b)
        for x, y in zip(a["tokens"], b["tokens"]):
            if not math.isclose(x["fp"], y["fp"], rel_tol=2e-5, abs_tol=2e-6):
                raise AssertionError("Batch-size-dependent token ratio")
    # Independent prefix-only calculation: actual target is absent from input.
    ids = scorer.tokenizer(texts[0], add_special_tokens=False)["input_ids"]
    prefix_values = []
    with torch.inference_mode():
        for i, target in enumerate(ids):
            prefix = torch.tensor([[scorer.bos_id, *ids[:i]]])
            logits = scorer.model(input_ids=prefix, use_cache=False).logits[0, -1]
            probabilities = logits.softmax(-1)
            value = (probabilities[target] / probabilities.max()).item()
            prefix_values.append(value)
            if not math.isclose(value, single[0]["tokens"][i]["fp"], rel_tol=2e-5, abs_tol=2e-6):
                raise AssertionError("Prefix-only probability ratio disagrees with causal scorer")
    return {"passed": True, "settings": scorer.settings, "scoring_signature": scorer.signature,
            "batch_sizes_checked": [1, 4], "prefix_only_fractions": prefix_values, "records": batched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    report = run_smoke(args.local_files_only)
    path = ROOT / "results/generated/naturalness/gpt2_smoke.json"
    write_json(path, report)
    print(f"Real GPT-2 smoke passed; saved {path}")


if __name__ == "__main__":
    main()
