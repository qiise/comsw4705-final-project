"""Compute matching-layer linear CKA using centered example Gram matrices."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.training.config import ROOT

PAIRS = [("base", c) for c in ("random", "low", "medium", "high")] + [
    ("random", "low"), ("random", "medium"), ("random", "high"), ("low", "high")]


def centered_gram(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():
        raise ValueError("CKA requires finite matrices with at least two examples")
    x = x - x.mean(axis=0, keepdims=True)
    return x @ x.T


def gram_cka(k, l):
    denominator = np.linalg.norm(k) * np.linalg.norm(l)
    if denominator == 0 or not np.isfinite(denominator):
        raise ValueError("CKA undefined for zero-variance or overflowing representations")
    return float(np.sum(k * l) / denominator)


def linear_cka(x, y):
    if len(x) != len(y):
        raise ValueError("Example counts differ")
    return gram_cka(centered_gram(x), centered_gram(y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations-dir", type=Path, default=ROOT / "outputs/representations/activations")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/representations")
    args = parser.parse_args()
    import torch
    grams, identity = {}, None
    for condition in ("base", "random", "low", "medium", "high"):
        data = torch.load(args.activations_dir / f"{condition}.pt", map_location="cpu", weights_only=True)
        current = {k: data[k] for k in ("example_ids", "layer_indices", "analysis_dataset_sha256", "model_metadata", "tokenizer_metadata", "representation")}
        if identity is None:
            identity = current
        if current != identity or data["condition"] != condition:
            raise ValueError(f"Mismatched examples, layers, dataset, or extraction protocol: {condition}")
        states = data["hidden_states"]
        if (states.ndim != 3 or states.shape[:2] != (len(data["layer_indices"]), len(data["example_ids"]))
                or len(set(data["example_ids"])) != len(data["example_ids"])
                or data["layer_indices"] != list(range(1, states.shape[0] + 1))):
            raise ValueError(f"Invalid activation shape/IDs/layers: {condition}")
        grams[condition] = [centered_gram(h.numpy()) for h in states]
        del states, data
    records = [{"model_a": a, "model_b": b, "layer": layer, "cka": gram_cka(x, y)}
               for a, b in PAIRS for layer, x, y in zip(identity["layer_indices"], grams[a], grams[b])]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "cka_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model_a", "model_b", "layer", "cka"])
        writer.writeheader()
        writer.writerows(records)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for condition in ("random", "low", "medium", "high"):
        points = [r for r in records if r["model_a"] == "base" and r["model_b"] == condition]
        ax.plot([r["layer"] for r in points], [r["cka"] for r in points], label=f"base vs {condition}")
    ax.set(xlabel="Transformer layer (1-based)", ylabel="Linear CKA", title="Human-reference representational similarity", ylim=(0, 1.01))
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "cka_by_layer.png", dpi=180)
    plt.close(fig)
    print(f"Saved {len(records)} layer comparisons to {args.output_dir}")


if __name__ == "__main__":
    main()
