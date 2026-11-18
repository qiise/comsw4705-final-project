# Preprocessing validation and feasibility run

Run date: November 18, 2026. This report covers EN2CS **train only**; no EN2CS
dev/test sentences were read and no LLM was fine-tuned. Raw files were not edited.

The implementation uses the pinned official LinCE Parquet dataset and pinned
Spanish–English BERT checkpoint documented in the README. This session ran
Windows Python 3.12.6 because WSL access was unavailable; the CLI also supports
Linux/WSL. Installed versions included torch 2.7.1+cpu, transformers 4.53.2,
datasets 3.6.0 and huggingface_hub 0.33.0. Per-run JSON records further versions.

## Verification

All 16 unit tests passed, including subword-to-word alignment, whole-word
windowing, empty/unknown/oversized inputs, special-label boundaries, the original
SPF examples, offsets, and validation-gate checks. Python compilation and
`git diff --check` passed. A real model smoke test returned aligned English and
Spanish words for `I want tacos pero no tengo dinero.` and excluded punctuation.

The legacy LinCE remote-code loader was not executed. Its source and model
metadata were inspected; official Parquet data was loaded with `datasets`.
Verified split sizes were 21,030 train, 3,332 validation, and 8,289 test. Test
labels are blank, so only validation can be scored. The model's semantic
`id2label` mapping was verified; no generic numeric language guesses were used.

## Overlap audit

Comparison of 10,703 EN2CS training rows against `lid_spaeng`:

| LinCE split | NFC/whitespace match | Whitespace-removed candidate | Casefolded/anonymized candidate |
|---|---:|---:|---:|
| train | 50 | 159 | 2,880 |
| validation | 3 | 4 | 361 |
| test (LinCE, not EN2CS) | 24 | 44 | 762 |

The last column normalizes handles and URLs, HTML entities, case and whitespace.
It is a candidate-match count, not verified sentence identity. Counts across
splits may overlap. This audit covers only LinCE LID; the original EN2CS parser
traverses multiple LinCE folders, and detokenization/text edits can hide matches.
There is no row-index join. Absence of a match does not demonstrate independence.

The checkpoint's exact training membership is not documented. Its published
evaluation and test score files are identical. Even validation examples without
matches to nominal LinCE training data may have been used for checkpoint
selection. Treat validation as an in-domain sanity check, not independent
generalization evidence.

## Full LinCE validation

All 3,332 validation sentences (40,391 tokens) were scored with their original
word boundaries. The prespecified English/Spanish gate passed at threshold 0.8.

| Measure | Raw model | Effective uncertainty policy |
|---|---:|---:|
| Token accuracy | 98.324% | 94.964% |
| English precision | 98.462% | 98.886% |
| English recall | 98.815% | 97.714% |
| English F1 | 98.638% | 98.297% |
| Spanish precision | 98.343% | 98.791% |
| Spanish recall | 98.816% | 98.322% |
| Spanish F1 | 98.579% | 98.556% |

The effective accuracy counts abstentions as errors against the original gold
classes. `[UNK]` overrides also turn some gold `other` tokens into `unknown`;
both categories are excluded from SPF. Precision gains are modest and confidence
does not guarantee correctness.

Rare-class results are substantially worse: raw F1 is 0 for ambiguous (39 gold
tokens), mixed (6), and foreign (2); named-entity F1 is 79.03% (815), and unknown
F1 is 21.05% (32). Raw macro F1 across eight classes is 49.62%. Do not describe
98.32% aggregate accuracy as uniform accuracy across categories. The gate tests
the dominant English/Spanish labels; it does not certify the special classes.

There are 35 validation rows with compact text matches to nominal LinCE train;
the JSON also reports metrics excluding those rows. Our raw accuracy exactly
matches the checkpoint's published evaluation/test accuracy, reinforcing that
this is a reproduction/sanity check rather than fresh independent evaluation.

Ten seeded EN2CS training examples are saved with full word annotations. Manual
inspection exposes confident errors: in row 409, Spanish `has` in `me has
enamorao` is labeled English; rows with names/fandom words such as `zomber` can
also acquire apparent English labels. Such errors can create spurious switches.
Rows 1424 and 8935 illustrate genuine language changes separated by punctuation
that the conservative adjacent-boundary SPF intentionally excludes. Review
both primary and projected metrics before using frequency groups for training.

## Seeded 100-row end-to-end sample

The sample completed before launching the full training run. The table and
token JSONL each contain 100 matching source row IDs. All token offsets,
word counts, switch/boundary bounds and SPF ratios were checked successfully;
the generated three-panel plot was inspected.

| Primary SPF range | Sample rows |
|---|---:|
| Undefined | 0 |
| Zero | 36 |
| Low: (0, 0.1] | 12 |
| Medium: (0.1, 0.3] | 40 |
| High: (0.3, 1] | 12 |

All 12 high-SPF sample rows had fewer than 10 reliable words. The candidate
rules therefore left 12 low, 32 medium and 0 high rows in this small sample.
This is a sample diagnostic, not an estimate that the full high group is empty.
Raw switch counts 0/1/2/3/4/5 occurred in 36/27/19/11/6/1 rows. One row was
observed monolingual; zero adjacent SPF is clearly not equivalent to monolingual.
Skipping excluded tokens changed switch counts in 63 rows and raised total
switches from 127 (adjacent) to 218 (projected), making boundary policy material.

## Full training distribution and feasibility

All **10,703** EN2CS training rows were processed successfully. The saved outputs
were checked for exactly one occurrence of every source row ID, preserved CS/EN
text, valid token offsets, matching word counts, and correctly recomputed
switch counts, boundary counts, language counts and SPF. The raw training file's
SHA-256 remains `83fc79bf8145d187227985568e49761717dd5a5bcf6ea184fb1a4594a5be4d6e`.

| Primary SPF range | All rows | Median reliable words | Median eligible boundaries | Candidate rows |
|---|---:|---:|---:|---:|
| Undefined | 5 | 3 | 0 | — |
| Zero | 3,234 | 12 | 8 | — |
| Low: (0, 0.1] | 1,742 | 17 | 14 | 1,681 |
| Medium: (0.1, 0.3] | 4,311 | 12 | 9 | 2,750 |
| High: (0.3, 1] | 1,411 | 8 | 6 | 405 |

Candidate rows require both languages, at least 10 reliable words, at least 5
eligible boundaries, reliable-token fraction >= 0.6, and positive SPF.
**Three groups of 500 are not supported under these rules:** the high group has
only 405 candidates before further deduplication or manual quality checks.
This is a transparent size screen, not a statistical power analysis.

Length is a major confound. Of all high-SPF rows, 966/1,411 have fewer than 10
reliable words. Within the 10–19-word band there are 1,085 low, 2,237 medium and
396 high candidates; within 20–39 words, only 9 high candidates remain (versus
592 low and 513 medium). Four low candidates have 40+ reliable words. A smaller
pilot within a common length band may be feasible, but its usable size can only
decrease after auditing labels, duplicates and content. Do not force balance or
interpret these unadjusted bins as a causal frequency experiment. No groups
were sampled, resampled, or used to fine-tune a model.

| Raw adjacent switch count | Training rows |
|---|---:|
| 0 | 3,239 |
| 1 | 3,610 |
| 2 | 2,167 |
| 3 | 1,070 |
| 4 | 454 |
| 5 | 116 |
| 6 | 29 |
| 7 | 6 |
| 8 | 7 |
| 9–10 | 0 |
| 11 | 5 |

Five zero-switch rows have undefined SPF. Only 98 rows are observed monolingual,
so most zero-SPF rows contain both languages separated by excluded material.
Mean per-sentence reliable-token coverage is 75.64%. Across all predictions,
2,252 tokens were excluded for low confidence, 2,163 for tokenizer `[UNK]`, and
2 were unalignable and retained as unknown. No oversized-word exclusions occurred.

Boundary policy changes switch counts in **5,924 sentences**: total switches
increase from **13,877 adjacent** to **21,788 projected** when excluded tokens
are removed. Neither value is a naturalness score. Before investing in GPU
training, manually audit a stratified sample from the candidate groups and
decide whether punctuation should interrupt a switch boundary. Any revised
policy or cutoffs should be documented and chosen using training data only.

The full plots are in `results/generated/train_switching_full.png`, the complete
aggregate/length tables in `results/generated/train_switching_full_summary.json`,
and row/word-level outputs in `data/processed/train_switching_full.tsv` and
`data/processed/train_switching_full_tokens.jsonl`.

## Reproduction and interpretation

See the README for commands and full definitions. Threshold 0.8, sample seed 42,
and primary SPF based on originally adjacent reliable en/es pairs are fixed in
advance. All excluded labels break adjacency. A projected SPF that removes
excluded labels is reported separately as a sensitivity check.

Generated tables, token annotations, plots, validation reports and summaries
are local under `data/processed/` and `results/generated/`, both ignored by Git.
The versioned report contains aggregate findings only. SPF measures frequency,
not naturalness; no balanced experimental groups are manufactured.
