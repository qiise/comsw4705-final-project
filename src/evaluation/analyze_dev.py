"""Paired EN2CS development diagnostics, not human/machine classification."""
import argparse
from collections import Counter
import random
import re
import statistics
from pathlib import Path

import numpy as np

from .common import (ROOT, add_scorer_arguments, implementation_hashes, make_scorer,
                     membership, read_table, sha256, summarize, valid_record, write_json, write_scores)


def shuffle_words(text, seed):
    # Keep all whitespace slots and punctuation attached to each original chunk.
    # Only this explicitly labeled control changes word order; references stay exact.
    chunks = re.split(r"(\s+)", text)
    positions = [i for i, chunk in enumerate(chunks) if chunk and not chunk.isspace()]
    words = [chunks[i] for i in positions]
    shuffled = list(words)
    random.Random(seed).shuffle(shuffled)
    if shuffled == words and len(set(words)) > 1:
        shuffled = words[1:] + words[:1]
    for i, word in zip(positions, shuffled):
        chunks[i] = word
    return "".join(chunks)


def paired_differences(a, b, seed):
    # Both lists are in the same source-row order.
    differences = [x["mean_fp"] - y["mean_fp"] for x, y in zip(a, b)
                   if valid_record(x) and valid_record(y)]
    if not differences:
        return {"paired_count": 0}
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(differences, size=(2000, len(differences)), replace=True).mean(axis=1)
    return {"paired_count": len(differences), "mean_difference": statistics.mean(differences),
            "median_difference": statistics.median(differences),
            "fraction_first_lower": sum(d < 0 for d in differences) / len(differences),
            "bootstrap_95pct_mean_difference": np.quantile(bootstrap, [.025, .975]).tolist(),
            "bootstrap_note": "Exploratory paired-row bootstrap; duplicate/dependent rows may overstate precision"}


def plots(groups, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = ["#2864a0", "#b04a44", "#66862f"]
    for (label, rows), color in zip(groups.items(), colors):
        valid = [r for r in rows if valid_record(r)]
        scores = [r["mean_fp"] for r in valid]
        axes[0].hist(scores, bins=np.linspace(0, 1, 26), alpha=.45, label=label, color=color)
        axes[1].scatter([r["num_scored_tokens"] for r in valid], scores, s=14, alpha=.5, label=label, color=color)
        if label != "shuffled_cs":
            axes[2].scatter([len(r["sentence"].split()) for r in valid],
                            [r["num_input_tokens"] for r in valid], s=14, alpha=.5, label=label, color=color)
    axes[0].set(xlabel="Sentence mean Fp", ylabel="Sentences", title="Probability-fraction distributions")
    axes[1].set(xlabel="Scored GPT-2 BPE tokens", ylabel="Sentence mean Fp", title="Length association")
    axes[2].set(xlabel="Whitespace-delimited words", ylabel="GPT-2 BPE tokens", title="Tokenization diagnostic")
    for axis in axes:
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "dev_diagnostics.png", dpi=160)
    plt.close(fig)


def run(args):
    source = ROOT / "data/raw/dev.tsv"
    rows = read_table(source, ["EN", "CS"])
    if not 1 <= args.sample <= len(rows):
        raise ValueError(f"--sample must be between 1 and {len(rows)}")
    indices = sorted(random.Random(args.seed).sample(range(len(rows)), args.sample))
    scorer = make_scorer(args)
    groups = {}
    for condition, column in (("spanglish", "CS"), ("english", "EN"), ("shuffled_cs", "CS")):
        texts = [rows[i][column] if condition != "shuffled_cs" else shuffle_words(rows[i][column], args.seed + i)
                 for i in indices]
        scored = scorer.score(texts, [f"dev:{i}" for i in indices], args.batch_size, args.save_tokens)
        for row, i in zip(scored, indices):
            row.update(condition=condition, dev_row_id=i)
        groups[condition] = scored
        print(f"Scored {len(scored)} {condition} sentences", flush=True)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_scores(output / "dev_scores", [r for part in groups.values() for r in part])
    # Illustrative matched meanings, not language-ID annotations or a corpus estimate.
    pairs = [("hello", "hola"), ("friend", "amigo"), ("tomorrow", "mañana"),
             ("because", "porque"), ("money", "dinero"), ("beautiful", "hermoso"),
             ("thank", "gracias"), ("want", "quiero"), ("family", "familia"), ("always", "siempre")]
    tokenization = []
    for english, spanish in pairs:
        item = {}
        for language, word in (("en", english), ("es", spanish)):
            ids = scorer.tokenizer(" " + word, add_special_tokens=False)["input_ids"]
            item[language] = {"word": word, "leading_space": True, "bpe_count": len(ids),
                              "pieces": scorer.tokenizer.convert_ids_to_tokens(ids)}
        tokenization.append(item)
    report = {"source": str(source.relative_to(ROOT)), "source_sha256": sha256(source),
        "split": "dev", "available_rows": len(rows), "sample_size": args.sample, "seed": args.seed,
        "dev_row_ids": indices, "settings": scorer.settings, "scoring_signature": scorer.signature,
        "implementation_sha256": implementation_hashes(),
        "groups": {name: summarize(part) for name, part in groups.items()},
        "spanglish_minus_english": paired_differences(groups["spanglish"], groups["english"], args.seed),
        "shuffled_minus_spanglish": paired_differences(groups["shuffled_cs"], groups["spanglish"], args.seed),
        "unchanged_shuffle_controls": sum(a["sentence"] == b["sentence"] for a, b in zip(groups["spanglish"], groups["shuffled_cs"])),
        "sample_exact_duplicate_cs_excess": sum(n - 1 for n in Counter(rows[i]["CS"] for i in indices).values()),
        "illustrative_word_tokenization": tokenization, "threshold": None, "h_score": None,
        "machine_generations": "not supplied; shuffled controls are not machine calibration examples",
        "limitations": ["Both reference columns are human-side data, not h/m classes",
                        "English references may be translations; language, translation and domain effects are confounded",
                        "BPE means weight split words more heavily; no word-level naturalness validation",
                        "Fp is not a grammaticality score; shuffling can reduce Fp",
                        "No empirical threshold without separate genuine human/machine calibration data"]}
    write_json(output / "dev_summary.json", report)
    # Reserve ALL dev rows, not just the scored sample, for downstream overlap checks.
    write_json(output / "held_out_manifest.json", membership(
        [{"example_id": f"dev:{i}", **r} for i, r in enumerate(rows)]))
    plots(groups, output)
    write_json(output / "tokenization_examples.json", tokenization)
    (output / "findings.txt").write_text(findings(report), encoding="utf-8")
    print({name: part["mean_fp"] for name, part in report["groups"].items()})
    return report


def findings(report):
    def number(value):
        return f"{value:.6f}" if value is not None else "undefined"
    rows = ["Condition | N | mean Fp | sentence SD | BPE/whitespace word | Pearson Fp/BPE length"]
    for name, group in report["groups"].items():
        rows.append(f"{name} | {group['num_evaluated']} | {number(group['mean_fp'])} | "
                    f"{number(group['std_sentence_fp'])} | {number(group['mean_bpe_per_whitespace_word'])} | "
                    f"{number(group['pearson_fp_bpe_length'])}")
    return "\n".join(rows) + f"""

Seed {report['seed']}; {report['sample_size']} paired EN2CS dev rows; frozen GPT-2.
Spanglish minus English mean Fp: {report['spanglish_minus_english'].get('mean_difference')}.
Shuffled minus original Spanglish mean Fp: {report['shuffled_minus_spanglish'].get('mean_difference')}.
See dev_summary.json for quantiles, paired bootstrap intervals, Spearman
correlations, errors/truncation and pinned scoring provenance.

Interpretation: compare the language difference, segmentation difference and
shuffling control together. Lower Fp is the human-like direction in the paper's
hypothesis, not a validated measure of better grammar. A lower shuffled score
therefore exposes a limitation rather than successful corruption detection.
Higher English Fp is consistent with an English-trained discriminator favoring
English continuations; its human-like threshold direction can conversely favor
less predictable Spanish or corrupted text. Paired translations, social-media
spelling, lengths and BPE segmentation confound any isolated language effect.
This diagnostic cannot establish a causal bias or validate Spanglish naturalness.

The illustrative word-tokenization pairs are hand-selected, with a leading
space, not a representative language-labeled corpus. Byte-level BPE pieces can
look garbled when rendered individually; the original text is never changed.
Sentence Fp weights each BPE piece equally, including punctuation. The first
token uses BOS context; this can have a larger influence on short sentences.
This is one source of possible length effects, not an estimated causal effect.

No genuine machine outputs were supplied. No threshold or h-score was fitted.
Shuffled controls are not used as machine calibration data. All dev rows are
reserved in held_out_manifest.json for calibration overlap exclusion.
The sample has {report['sample_exact_duplicate_cs_excess']} exact duplicate CS row(s)
beyond first occurrences; bootstrap intervals are exploratory, not independent
population inference. No original data or fine-tuning subsets were modified.

Method: Çano and Bojar (2020), Automating Text Naturalness Evaluation of NLG
Systems, https://arxiv.org/pdf/2006.13268, Sections 3.1-3.3 and 4.
Fp is the unnumbered formula in Section 3.2; h-score is Equation 1 and the
binary threshold rule is Equation 2. No log-likelihood/perplexity substitution.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/generated/naturalness/dev_sample100_seed42")
    add_scorer_arguments(parser)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
