# comsw4705-final-project
Spanglish code switching language generation using finetuning techniques :)

This preprocessing stage estimates English–Spanish switching frequency in EN2CS
**training data only**. It does not fine-tune an LLM. SPF measures switching
frequency, not naturalness.

## Setup and commands

### Prepare frequency subsets from the existing full cache

```bash
python src/create_frequency_subsets.py --seed 42 --target 250
python -m unittest discover -s tests -p test_frequency_subsets.py -v
```

This standard-library-only path performs **no language-ID inference or fine-tuning**.
It validates all 10,703 cached rows against the raw training sentences and removes
only standalone Unicode punctuation for SPF. All other uncertain tokens still
interrupt adjacency. Coverage excludes punctuation from its denominator.
The strict metric described below remains available for historical comparison.

The current cache yields 2,437 low, 3,840 medium and 559 high candidates. With
seed 42, deduplication and exact reliable-word length matching permit **250 rows
per group**, plus a disjoint 250-row random baseline. All four have the same
11–19 reliable-word length distribution; 3,326 rows change frequency groups.

Outputs in `data/processed/`:

- `train_{low,medium,high}_spf.tsv` and `train_random_spf.tsv`: original `EN, CS`
  fields only, ready for the training loader.
- `train_switching_punctuation_transparent.tsv`: all rows with new and old scores.
- `train_spf_subset_metadata.tsv`: selected IDs, scores, lengths and token counts.
- `train_spf_subset_summary.json`: candidate distributions, transition counts,
  feasibility, hashes, duplicate checks and validation.
- `README_spf_subsets.txt`: construction details, limitations and commands.

The random baseline uses the same quality-eligible pool, excludes group samples,
and matches their lengths exactly. Token totals are whitespace/cached-word
proxies; actual Llama token totals depend on the partner's tokenizer and prompt.
These generated files are gitignored and must be transferred separately.
Original raw files, cached annotations and previous reports are unchanged.

### Historical language-ID preprocessing commands

Run from the repository root using your working Python installation (Python 3.10+
recommended). A virtual environment is optional. The existing `explore_data.py`
is unchanged; the commands below use the already downloaded `data/raw/train.tsv`.
They never read EN2CS dev/test sentences or change any raw TSV.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Inspect actual features, counts, annotated examples, and content overlap.
python src/explore_lince.py --examples 3

# Predict words, raw model labels, confidence, effective labels and offsets.
python src/language_identification.py --text "I want tacos pero no tengo dinero."

# Evaluate ALL 3,332 labeled LinCE validation sentences, then print 10 seeded
# EN2CS training examples for manual review. This must pass before analysis.
python src/language_identification.py --validate

# First run the small end-to-end sample (default is also 100).
python src/analyze_switching.py --sample 100 --seed 42

# After reviewing validation and the sample:
python src/analyze_switching.py --all
```

CPU inference is the default, with `--batch-size 16 --threads 4`. Both inference
commands accept these options and `--threshold 0.8`. Full analysis can take
several minutes or longer on CPU. First use downloads approximately 710 MB of
model weights plus the small dataset and tokenizer. The cache defaults to
`.cache/huggingface/` (ignored); an existing `HF_HOME` setting takes precedence.
After download, `HF_HUB_OFFLINE=1` can be used in Linux/WSL to run offline.
No access token is required for these public resources.

For a quick validation smoke test, use `--validate --limit 100 --output
results/generated/lid_smoke.json`. Partial validation deliberately does **not**
pass the analysis gate and exits nonzero. A failed full validation also stops
analysis; investigate labels/alignment/per-class results rather than bypassing
the gate. Changing the threshold, inference implementation, model revision, or
recorded package versions requires rerunning full validation.

## Verified data and model

The [official LinCE dataset](https://huggingface.co/datasets/lince-benchmark/lince)
`lid_spaeng` configuration has `idx: int32`, `words: list[string]`, and
`lid: list[string]`. These are string labels, **not** integer `ClassLabel`s.
There are 21,030 training, 3,332 validation, and 8,289 test sentences. Public test
labels are empty strings and cannot be scored.

The main branch's legacy loader requires remote Python execution and its original
download host was unreachable during implementation. `lince_data.py` instead
loads the **same official repository's converted Parquet files** using
`datasets.load_dataset("parquet", data_files=...)`, pinned to revision
`3f0fa9502a59c2b020f05870742749c42e76198a`, under `lid_spaeng/{split}/0000.parquet`.
This works without `trust_remote_code=True` or downgrading `datasets`.
The inspected main-branch loader was revision
`88298d41cff1ca21d9b57fb26bf145f391047c39`. Schema, label vocabulary, and word/label
lengths are checked at runtime; unexpected changes raise an error.

The [pretrained model](https://huggingface.co/sagorsarker/codeswitch-spaeng-lid-lince)
is multilingual BERT for token classification. Model and tokenizer are pinned
to `66d0e899b3fcf70d8727e4521c7a9c3f7a1fa73c`; only safetensors weights are loaded.
Its `id2label` and inverse are verified before inference. Generic `LABEL_n`
values or changed mappings cause a hard failure.

| LinCE label | Model label (ID) | Internal label | Interpretation |
|---|---|---|---|
| `lang1` | `en` (2) | `en` | English |
| `lang2` | `spa` (7) | `es` | Spanish |
| `ne` | `ne` (5) | `ne` | Named entity |
| `fw` | `fw` (3) | `fw` | Foreign word outside this language pair |
| `ambiguous` | `ambiguous` (1) | `ambiguous` | Could belong to either language |
| `mixed` | `mixed` (4) | `mixed` | One word combines languages |
| `other` | `other` (6) | `other` | Non-language material, punctuation, etc. |
| `unk` | `unk` (8) | `unknown` | Unrecognizable/unknown |
| — | `O` (0) | `unknown` | Extra model class; never assumed English/Spanish |

Label definitions follow the [LinCE paper's annotation scheme](https://aclanthology.org/2020.lrec-1.223/).
Actual annotated examples confirm `lang1` as English and `lang2` as Spanish;
the model's semantic labels provide the corresponding model mapping.

## Alignment and uncertainty policy

- Raw text is split with a deterministic Unicode-aware regex. Surrounding
  punctuation is separate; internal apostrophes/hyphens, hashtags, handles,
  URLs, `<user>`, and `<url>` are retained as units. Original character offsets
  are saved. This tokenizer is an approximation for social-media text.
- LinCE evaluation uses the **provided words**, without joining and retokenizing
  them. A fast tokenizer's `word_ids()` aligns BERT subwords to those words.
  The first subword's prediction supplies each word's label/confidence. This
  follows the usual token-classification convention; the checkpoint's exact
  historical alignment settings were not published, so validation checks this
  choice empirically.
- Long sentences are divided into whole-word windows within BERT's context
  limit. No words are silently truncated. Oversized, unalignable, and `[UNK]`
  words remain in order with `unknown` labels. Windows lose cross-window
  context; inspect these cases if they occur.
- Predictions below 0.8 confidence become `unknown`. Scores are softmax values,
  **not calibrated certainty**. Punctuation/symbols, usernames, URLs and EN2CS
  placeholders are explicitly `other`. Hashtags use the model's prediction;
  mixed/ambiguous/named-entity/foreign labels remain distinct and excluded from
  SPF. Raw model labels and reasons for overrides are retained for auditing.
- The threshold is a prespecified conservative heuristic, not tuned to EN2CS.
  Rare classes can perform poorly even when aggregate accuracy is high.

Validation reports token accuracy and per-class precision/recall/F1 for both
raw model predictions and the effective uncertainty policy. The sanity gate
requires full validation, raw accuracy and English/Spanish F1 >= 0.90, plus
effective English/Spanish precision >= 0.90 and recall >= 0.80. These are
engineering checks, not a guarantee of unbiased switching estimates.

## SPF and experiment feasibility

`calculate_spf(tags)` retains its original interface. For primary SPF, an eligible
boundary is an **originally adjacent pair** with both labels in `{en, es}`.
Count it as a switch if the labels differ. SPF = switches / eligible boundaries.
All excluded labels break adjacency, including punctuation. For example:

| Labels | Switches | Eligible boundaries | SPF |
|---|---:|---:|---:|
| `en en es` | 1 | 2 | 0.5 |
| `en other es` | 0 | 0 | undefined |
| `en unknown es es` | 0 | 1 | 0.0 |

Undefined SPF is `None` in Python/JSON and an empty TSV field, never silently zero.
The output also contains `projected_*` statistics that remove excluded tokens
before counting. For `en unknown es es`, projected SPF is 0.5. This secondary
measure exposes sensitivity to skipped material; it can create an apparent
switch across an unknown span. Use one documented policy consistently.

`monolingual_observed` means only one language occurs among reliable labels;
it is not a claim that every word is monolingual. No reliable words means this
flag is false. `insufficient_reliable_labels` means no eligible boundary exists.
Coverage and both language counts are reported so low-evidence rows can be
filtered more strictly for later experiments.

Reports use descriptive ranges: undefined, zero, low `(0, 0.1]`, medium
`(0.1, 0.3]`, and high `(0.3, 1]`. These cutoffs are illustrative, not empirical
quantiles or established linguistic categories. Counts of raw switches are
reported separately. Candidate experiment groups require both languages,
at least 10 reliable words, at least 5 eligible boundaries, reliable-token
fraction >= 0.6, and positive SPF. `--minimum-group-size 500` is only a size
screen, not a statistical power calculation. No balancing or resampling occurs.

The report cross-tabulates frequency with reliable-word length bands (0–9,
10–19, 20–39, 40+) for all rows and candidates, and reports median lengths and
boundary counts. High SPF in a short sentence can mean only one switch.
Future comparisons should control length, label coverage, topic and duplication;
sample-size feasibility alone does not establish a causal frequency effect.

## Overlap and interpretation

EN2CS derives from LinCE. The original
[creation parser](https://github.com/hitz-zentroa/cs-generation/blob/main/parallel-data-creation/lince_parse.py)
traverses multiple LinCE folders and selects sentences with at least two tokens
in each language; the pipeline detokenizes text. It does not establish a
one-to-one row-index correspondence with `lid_spaeng`.

`explore_lince.py` compares **EN2CS train only** with each LinCE LID split using
case-sensitive NFC/whitespace normalization, whitespace removal, and a looser
casefolded/anonymized candidate key (HTML entities decoded, handles/URLs replaced).
The looser keys can collide and are not proof of sentence identity. Unmatched
sentences are not proof of independence: other LinCE tasks and text edits are
outside these checks. No EN2CS test sentences are inspected for this analysis.

The model card says it was trained on LinCE but does not establish exact training
membership. Its published `eval_results.txt` and `test_results.txt` contain
identical scores. Our validation split is separate from LinCE's nominal training
split, but may have been used in checkpoint selection or training. Validation
also reports results excluding compact matches to LinCE train; this still does
not establish independent generalization. Review the ten EN2CS examples and
eventually obtain independent, manually annotated target-domain labels.

## Outputs and reproducibility

Generated artifacts remain local and ignored:

- `results/generated/lince_inspection.json`: schema, labels and overlap counts.
- `results/generated/lid_validation.json`: validation, gate and provenance.
- `results/generated/lid_validation_examples.json`: ten seeded EN2CS examples.
- `data/processed/train_switching_sample100_seed42.tsv` / `train_switching_full.tsv`:
  row IDs, original decoded CS/EN fields, counts, SPF, coverage, flags and ranges.
- Matching `*_tokens.jsonl` files: every word, offsets, model/effective labels,
  confidence and override reason.
- `results/generated/train_switching_*.png`: SPF histogram, raw switch-count
  histogram and length-versus-SPF scatterplot.
- Matching `*_summary.json`: range/group/length counts, sensitivity and provenance.

Open PNGs in an image viewer or a notebook; inspect TSVs with pandas:

```python
import pandas as pd
df = pd.read_csv("data/processed/train_switching_full.tsv", sep="\t")
print(df.groupby("frequency_range").size())
print(df[["CS", "switch_count", "eligible_boundary_count", "spf"]].head())
```

Sampling uses seed 42 and retains zero-based source row IDs. Reports record
model/dataset revisions, relevant package versions, threshold, source hashes,
validation hash and raw-training SHA-256. Floating point scores may differ
slightly across hardware/library versions. See `results/preliminary.md` for
the implementation run's results and limitations. Datasets, model weights,
cache, environments, and generated results are excluded from Git.
