# comsw4705-final-project
Spanglish code switching language generation using finetuning techniques :)

This preprocessing stage estimates English–Spanish switching frequency in EN2CS
**training data only**. It does not fine-tune an LLM. SPF measures switching
frequency, not naturalness.

## Setup and commands

### Llama 3 8B QLoRA training pipeline

The training pipeline is in `src/training/`; its single shared configuration is
`configs/llama3_qlora.json`. See [the Google Cloud training guide](docs/google_cloud_training.md)
for verified authors' settings, our documented T4 adaptations, gated model
access, environment installation, token counts, adapter reloads and backups.
Training dependencies are isolated in `requirements-training.txt`.

CPU-only preparation (no Llama weights or CUDA initialization):

```bash
python -m unittest discover -s tests -p test_training.py -v
python -m src.training.train_qlora --dry-run --dataset data/processed/train_random_spf.tsv
python -m src.training.run_experiments
python -m src.training.generate --condition all --dry-run
```

All four dry runs recognize 250 examples. Without the official cached tokenizer,
reports explicitly leave actual Llama token counts unavailable; mocked unit
tests are not reported as real tokenization. After obtaining Hugging Face access,
`python -m src.training.run_experiments --download-tokenizer` performs real
tokenization checks without fetching weights. Prompts and padding have `-100`
labels; only the original CS response and end-of-turn token contribute to loss.
Original punctuation/whitespace is preserved. Overlength examples block training.

After setting up the GPU VM as described in the guide, run the smoke first:

```bash
python -m src.training.train_qlora --smoke-test --dataset data/processed/train_random_spf.tsv
```

Only after it passes, run the four independent conditions:

```bash
python -m src.training.train_qlora --dataset data/processed/train_random_spf.tsv
python -m src.training.train_qlora --dataset data/processed/train_low_spf.tsv
python -m src.training.train_qlora --dataset data/processed/train_medium_spf.tsv
python -m src.training.train_qlora --dataset data/processed/train_high_spf.tsv
python -m src.training.generate --condition all
```

The explicit launcher `python -m src.training.run_experiments --run-all` is an
alternative to the four training commands; it requires a matching successful
smoke and preflights all subsets before training. Adapters are separate under
`outputs/adapters/<condition>/adapter/`. Generation writes the evaluator's exact
five-column CSV to `outputs/generations/all_conditions.csv` and one file per
condition. All five conditions use identical dev IDs/prompts and greedy decoding.
`outputs/` is gitignored. No cloud resources are provisioned by these commands.

Local testing includes CPU data/masking tests and a two-step random tiny-Llama
LoRA Trainer test with verified adapter updates, save/reload and hidden states.
This is not a successful Llama 3 8B QLoRA run: official tokenizer checks, CUDA
NF4/FP16 behavior, T4 memory fit, GPU smoke and full training remain pending.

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
The four fine-tuning datasets are allowed by `.gitignore`; other generated
analysis and metadata files remain ignored and must be transferred separately.
Original raw files, cached annotations and previous reports are unchanged.

### Probability-fraction naturalness evaluation

Implemented in `src/evaluation/`, separately from SPF preprocessing. It never
strips punctuation, reruns language ID, alters training subsets, or fine-tunes
a model. Existing requirements already supply the needed packages.

**Method and scope.** [Çano and Bojar (2020), *Automating Text Naturalness
Evaluation of NLG Systems*](https://arxiv.org/pdf/2006.13268), Section 3.2,
defines the unnumbered probability-fraction formula:

```text
Fp_t = P_D(actual_token_t | preceding_context)
       / max_v P_D(v | preceding_context)
     = exp(logit_actual - max_v(logit_v))
Fp_sentence = mean_t(Fp_t)
```

Section 3.1, Equation 1 defines `h_score = n_h / (n_h + n_m)`.
Section 3.2, Equation 2 assigns `h` when `Fp_sentence < threshold`, otherwise
`m` (including equality). The hypothesis is that generated text tends to select
more high-probability terms; lower Fp is consequently the human-like direction.
Thresholds require empirical selection. Section 3.3 discusses discretization
loss, alternative classes (Equations 3–4), and malformed-text limitations.
Section 4 compares English news-summary probability fractions with GPT-2 small
and BERT; it does not establish Spanglish validity or a universal threshold.
We implement the primary two-class scheme, not the optional three-class scheme.

**Scoring protocol.** `probability_fraction.py` loads `openai-community/gpt2`
(the `gpt2` checkpoint) at pinned revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`, using safetensors and float32.
It freezes weights, calls `eval()` and `torch.inference_mode()`, and defaults
to CPU with four threads. Its signature records revision, implementation hash,
package versions, dtype, device, context limit and first-token/length policies.
Batch size does not change the scoring definition; floating-point values may
differ slightly across hardware/batch configurations.

GPT-2's end-of-text/BOS token (50256) is prepended as context. For input
`[BOS, x1, x2, ...]`, logits at positions `[0, 1, ...]` predict `[x1, x2, ...]`.
Thus every original token, including the first, is scored without looking ahead.
No terminal EOS is appended or scored. Right-padding positions are excluded.
The paper's word-level description is implemented over GPT-2 **BPE subwords**;
we do not merge subwords, substitute token ranks, or average log-likelihoods.
This reproduces the probability-ratio calculation with explicit implementation
choices, not a claim to replicate the paper's numerical experiment exactly.

The maximum input length is 1,024 tokens including BOS (1,023 text tokens).
Overlength text returns an error by default. `--long-policy truncate` explicitly
scores the first 1,023 text tokens, reports omitted counts, and retains the full
original string. Truncated records are excluded from aggregate Fp and h-score.
Empty inputs have no score, never a fabricated zero. Scoring errors are exported.
The h-score denominator includes only successfully scored full sentences.

**Reproduce the implemented tests and diagnostic.** Run from the repository root:

```powershell
python -m unittest discover -s tests -p test_probability_fraction.py -v
python -m src.evaluation.smoke_test
python -m src.evaluation.analyze_dev --sample 100 --seed 42 --batch-size 8 --save-tokens
```

The first real-model run downloads approximately 550 MB into the ignored
`.cache/huggingface/hub/`. After caching, append `--local-files-only` to the
smoke and analysis commands for fully offline inference. To include the actual
GPT-2 smoke in the complete test suite:

```powershell
$env:RUN_GPT2_SMOKE = '1'
python -m unittest discover -s tests -v
Remove-Item Env:RUN_GPT2_SMOKE
```

Unit tests cover synthetic probability ratios, causal shift, padding, range,
numerical stability, mean aggregation, empty/overlength inputs, text preservation,
batching, calibration and integration. The real-model smoke also checks batched
results against separate prefix-only softmax-ratio calculations.

**Initial development diagnostic (seed 42, 100 of 791 dev rows).** Each selected
row is scored as original CS, corresponding EN, and a reproducibly shuffled CS
control. The controls preserve whitespace slots and punctuation-bearing chunks;
they are explicitly labeled and never used as machine calibration examples.
No references are rewritten. All 300 sentences scored without errors/truncation.

| Condition | Mean Fp | Sentence SD | Mean BPE pieces / whitespace word | Pearson Fp vs BPE length |
|---|---:|---:|---:|---:|
| Spanglish reference | 0.21648 | 0.08782 | 1.774 | 0.420 |
| English reference | 0.28932 | 0.10008 | 1.341 | 0.207 |
| Shuffled Spanglish | 0.15118 | 0.07338 | 1.774 | 0.389 |

Spanglish Fp is lower than English in 78% of pairs. Shuffling lowers Fp in 87%
of pairs, so interpreting lower Fp as better grammar would favor corrupted text.
The observed English preference in continuation probabilities can reverse into
an apparent human-likeness preference for less predictable Spanish/corrupt text.
This is consistent with language sensitivity, not proof of a causal language
bias: translations, spelling, lengths and domain are also confounded.

GPT-2 is an English-trained byte-level BPE model; see its
[model card](https://huggingface.co/openai-community/gpt2).
Illustrative leading-space words `hello` and `tomorrow` take one BPE piece each,
whereas `hola` takes two and `mañana` three. Splitting words changes their weight
in the mean and creates predictable within-word continuations. These examples
are not representative estimates for all Spanish words. The paired corpus
token-density comparison is a diagnostic, not a new word-level metric.
The sample includes one repeated CS text; paired bootstrap intervals are
exploratory. First-token BOS scoring may also contribute to length effects.

Results are in the ignored `results/generated/naturalness/` directory:

- `gpt2_smoke.json`: real checkpoint checks and per-token scores.
- `dev_sample100_seed42/dev_scores.tsv` and `.jsonl`: original text, IDs,
  token counts, Fp, model identity, errors/truncation; JSONL includes token IDs,
  BPE spellings, offsets and individual ratios with `--save-tokens`.
- `dev_sample100_seed42/dev_summary.json`: quantiles, correlations, paired
  differences/bootstrap intervals, tokenization diagnostics and provenance.
- `dev_sample100_seed42/dev_diagnostics.png`: distributions, length and
  tokenization plots; `findings.txt` gives an interpretation.
- `dev_sample100_seed42/held_out_manifest.json`: hashes/IDs reserving **all**
  dev rows against calibration leakage.

**Empirical threshold calibration, when genuine data is available.** No machine
outputs were supplied, so this run reports Fp only: no threshold or h-score.
Prepare separate human and machine CSV/TSV files with `example_id,text`, unique
IDs (for example `cal_h:1`, `cal_m:1`), and genuine provenance. Exclude all held-out
prompts, references and outputs; supply their files/manifests to `--held-out`.
The following commands are for future real files, not bundled synthetic data:

```powershell
python -m src.evaluation.calibrate_threshold --human human_calibration.csv --machine machine_calibration.csv --human-description "Describe human data provenance" --machine-description "Describe generator, checkpoint and decoding" --held-out results/generated/naturalness/dev_sample100_seed42/held_out_manifest.json held_out_generations.csv --local-files-only
```

`human_likeliness.py` implements Equations 1–2. Calibration selects a scalar
threshold maximizing balanced accuracy over score partitions, with smallest
threshold breaking ties; this optimization criterion is our documented protocol,
not a criterion prescribed by the paper. No neural classifier is trained.
Both genuine classes must be present and fully scored. Exact/normalized text
and ID overlap with held-out examples is rejected. IDs must be consistent across
files; normalized matching cannot detect all paraphrase or near-duplicate leakage.
Calibration accuracy is fit accuracy, not independent validation. The resulting
`calibration.json` records provenance, memberships, all candidate thresholds and
settings. Validate its transfer and human-judgment agreement before treating
h-score as naturalness. Neither current Fp nor a future h-score is a validated
direct measure of Spanglish naturalness.

**Compare future Llama outputs.** Supply a CSV/TSV with exactly these required
columns (additional columns are permitted):

```text
example_id,model_name,source_en,reference_cs,generated_cs
```

Use model names such as `base_llama`, `random_ft_llama`, `low_spf_ft_llama`,
`medium_spf_ft_llama`, and `high_spf_ft_llama`. Every supplied condition must have
the same unique IDs and identical corresponding sources/references. The scorer
evaluates the standalone `generated_cs`, without conditioning on source/reference.
It never generates model responses itself.

```powershell
# Fp-only comparison; works before calibration exists:
python -m src.evaluation.compare_generations --input generations.csv --save-tokens --local-files-only
# With separate empirical calibration, using identical scoring settings:
python -m src.evaluation.compare_generations --input generations.csv --calibration results/generated/naturalness/calibration.json --save-tokens --local-files-only
```

All models share one frozen scorer and one optional calibrated threshold.
Calibration settings/signature and overlap are checked again at comparison time.
All conditions use the same intersection of successfully scored, untruncated IDs;
excluded counts and all raw records remain available. Sentence means receive
equal weight; SD is sample sentence-level SD (`ddof=1`). Output includes
`generation_scores.tsv/.jsonl`, `comparison_table.tsv`, `comparison_summary.json`,
and Fp plots (error bars are sentence SD, not confidence intervals); h-score plots
appear only with calibration. No fabricated Llama outputs or model rankings are
included in this repository.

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
