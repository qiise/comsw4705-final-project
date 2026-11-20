# Llama 3 8B QLoRA: CPU preparation and Google Cloud execution

This guide assumes an already provisioned Linux Compute Engine VM with one T4.
It does not create resources or launch training automatically. Commands below
are Bash commands for the VM unless marked local. Run Python modules from the
repository root. The four datasets remain unchanged.

## What was verified in the original implementation

Reviewed the authors' repository at commit
`882b0c8a833061dc7e08c2ed249394d907e4cb30` alongside
[Heredia et al. (2026)](https://aclanthology.org/2026.lrec-1.703/).
These findings describe the released code, not independently reproduced runs.

| Item | Verified authors' code | Our controlled T4 protocol |
|---|---|---|
| Models | `Undi95/Meta-Llama-3-8B-hf`, `Undi95/Meta-Llama-3-8B-Instruct-hf`, `mistralai/Mistral-7B-v0.3`, `mistralai/Mistral-7B-Instruct-v0.3` | Official `meta-llama/Meta-Llama-3-8B-Instruct`, pinned revision |
| Decoder data | Concatenated `EN=CS` | Instruct chat only |
| Instruct data | Bilingual system instruction, English user, CS assistant; tokenizer chat template | Same roles/task; fixed instruction requesting only the meaning-preserving CS sentence |
| Prompt loss | No explicit prompt masking; default TRL causal-LM collator | Only CS response plus end-of-turn marker receives labels; other labels `-100` |
| LoRA | Rank 16, alpha 16, dropout .05; q/k/v/o projections and gate projection | Rank 8, same alpha/dropout/targets |
| Quantization | NF4, BF16 compute, no double quantization | NF4, FP16 compute, double quantization for memory |
| Batch | 32/device | 1/device, accumulation 8 |
| Learning rate | `all-models.sh` supplies 5e-4 | Conservative initial 2e-4 |
| Epochs | Maximum 20, dev early stopping with patience 5 | Fixed 20; no dev-based selection or early stopping |
| Optimizer/schedule | `paged_adamw_8bit`, inverse-square-root schedule, warmup .1 | Same choices |
| Sequence length | 1,024 | 256; reject overlength rather than lose targets |
| Checkpointing | Enabled | Enabled, non-reentrant |
| Generation | Same system/user prompt, up to 50 new tokens, sampling enabled, batch 500; strips to first output line | Greedy, one example at a time, 50 new tokens, no first-line clipping |

Primary source files:

- [all-models.sh](https://github.com/hitz-zentroa/cs-generation/blob/882b0c8a833061dc7e08c2ed249394d907e4cb30/fine-tuning/all-models.sh)
- [train_instruct.py](https://github.com/hitz-zentroa/cs-generation/blob/882b0c8a833061dc7e08c2ed249394d907e4cb30/fine-tuning/train_instruct.py)
- [train_decoder.py](https://github.com/hitz-zentroa/cs-generation/blob/882b0c8a833061dc7e08c2ed249394d907e4cb30/fine-tuning/train_decoder.py)
- [load_parallel.py](https://github.com/hitz-zentroa/cs-generation/blob/882b0c8a833061dc7e08c2ed249394d907e4cb30/fine-tuning/load_parallel.py)
- [generate.py](https://github.com/hitz-zentroa/cs-generation/blob/882b0c8a833061dc7e08c2ed249394d907e4cb30/automatic-evaluation/generate.py)
- [requirements.txt](https://github.com/hitz-zentroa/cs-generation/blob/882b0c8a833061dc7e08c2ed249394d907e4cb30/requirements.txt)

The authors pin Transformers 4.42.3, Torch 2.5.1, Accelerate .34.2, PEFT .12.0,
TRL .10.1 and bitsandbytes .43.3. Their trainer receives already formatted text
and no completion-only collator; [TRL .10.1's default non-packed
collator](https://github.com/huggingface/trl/blob/v0.10.1/trl/trainer/sft_trainer.py)
is causal language modeling. This is the basis for the prompt-loss finding.
Their instruct formatting also requests an extra generation prompt after the
assistant answer. We omit that trailing assistant header. Their generation
function does not explicitly set temperature/top-p; those are inherited from
checkpoint defaults, not verified numeric settings. We avoid those legacy APIs
and use Transformers `Trainer` with explicit, already tokenized labels.

The changes in the right column are our choices, not claims of exact replication.
Target-only loss is a project requirement. FP16/rank/batch/length/double
quantization reduce memory pressure; the lower LR is provisional. Fixed epochs
keep training exposure comparable and reserve dev for the main comparison.
The original optimizer, schedule, warmup, epochs ceiling and LoRA targets are
retained where practical. All conditions must share any later revised config.

## Data, chat template, and loss policy

`configs/llama3_qlora.json` is the single experiment configuration. Its
`smoke_examples=20` and `smoke_optimizer_steps=5` define the GPU smoke mode;
smoke does not change LoRA, precision, batch size or other hyperparameters.
Every full run starts from the same original checkpoint and a fresh adapter.
The initial budget is 20 passes over 250 pairs per condition. Actual completed
steps, skipped FP16 updates, loss and memory are recorded rather than assumed.

The fixed instruction is in `src/training/config.py`. Training uses system,
user and assistant roles; generation uses only system and user roles followed
by the assistant header. References are never inserted into generation prompts.

The [official tokenizer metadata](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
uses a content-trimming chat template. We preserve its Llama 3 special-token
structure but remove that trimming operation. Raw EN/CS values, including edge
whitespace, remain exact. We validate that full rendering equals generation
prefix + original CS + `<|eot_id|>` and check encode/decode round trips.

The prefix and CS response are encoded separately without extra special tokens,
then concatenated. This makes the generation prefix and loss boundary exact,
even if whole-string BPE would merge bytes at the join. BOS occurs only in the
chat prefix. The response ends with exactly one end-of-turn marker. Labels for
the prefix are `-100`; CS and its terminal marker are supervised. The model
performs the causal label shift internally. Right padding reuses end-of-turn as
the pad ID, but padding is masked **by position**, so real end-of-turn labels
remain supervised. No text normalization, SPF calculation or punctuation removal
occurs. Reserved Llama control-token strings in data are rejected, not rewritten.

Every overlength example is reported with its row ID and token counts. No example
is silently truncated/dropped; any overlength row blocks training. If 256 is too
short, change the shared maximum, preflight all four subsets, repeat the smoke,
and use that configuration for every condition. Token reports distinguish source
text, prompt, target text, supervised target-plus-EOT, and complete sequence
tokens. Equal reliable-word lengths do not guarantee equal Llama token budgets.

## Local CPU preparation: what has and has not run

```bash
python -m unittest discover -s tests -p test_training.py -v
python -m src.training.train_qlora --dry-run --dataset data/processed/train_random_spf.tsv
python -m src.training.run_experiments
python -m src.training.generate --condition all --dry-run
```

The last two commands preflight all four conditions and the stable dev selection;
they do not train or produce invented generations. Dry run never loads base model
weights, imports GPU runtime helpers, or initializes CUDA. It checks the official
tokenizer in the project cache without networking. If unavailable, data/config
checks succeed but the report explicitly marks tokenization **not tested** and
actual Llama token totals `null`. It does not substitute mock counts.

Local validation completed for all four 250-row datasets and 100 stable dev IDs.
Unit tests exercise exact text, roles, target masking, EOS/padding, overlength
reporting, config fingerprints, smoke gating, and the exact evaluation CSV schema.
Tokenizer-sensitive tests use a clearly labeled character-level mock; they do
not establish the real Llama BPE totals or whether all sequences fit 256 tokens.

An additional CPU integration test used a randomly initialized, one-layer tiny
Llama with PEFT LoRA and Transformers Trainer: two optimizer updates, finite loss,
changed adapter weights, saved/reloaded matching logits, and available hidden
states. No pretrained weights were downloaded for that test. This is **not**
8B QLoRA, NF4, FP16 CUDA, or a T4 memory test. The recorded local CPU loss was
3.46837; it is a plumbing check, not a language-generation result.

In the training virtual environment, reproduce that optional CPU test with:

```bash
python -m src.training.cpu_adapter_test --output outputs/cpu_adapter_test_new
```

The official gated tokenizer was unavailable locally, so actual Llama subword
counts and real chat-tokenizer validation remain pending. No full Llama weights,
GPU smoke, full fine-tuning, or model generations were run locally. GPU compatibility
and memory fit are specifically unresolved until the smoke succeeds.

## Connect to the existing Google Cloud VM

From a machine with the Google Cloud CLI configured for your course project:

```bash
gcloud compute ssh YOUR_VM --zone YOUR_ZONE --project YOUR_PROJECT
```

See the [official SSH command documentation](https://cloud.google.com/sdk/gcloud/reference/compute/ssh).
Inside the VM:

```bash
nvidia-smi
git clone https://github.com/qiise/comsw4705-final-project.git
cd comsw4705-final-project
git rev-parse HEAD
python3 --version
```

Use a compatible Ubuntu/Deep Learning image with Python 3.10–3.12, a working
NVIDIA driver and sufficient disk space for the gated base checkpoint/cache,
adapters and optimizer checkpoints. The full base download is much larger than
its 4-bit in-memory representation. The `n1-standard-4` host also has limited RAM;
loading/CPU memory pressure must be checked during smoke. The loader uses
`low_cpu_mem_usage=True`, one CUDA device, and no CPU/disk model offloading.

If `nvidia-smi` fails, resolve the VM driver setup using
[Google's GPU driver instructions](https://cloud.google.com/compute/docs/gpus/install-drivers-gpu)
before installing/troubleshooting Python training libraries. No driver-install or
VM-provisioning commands are run by this repository.

## Create a separate GPU environment

```bash
python3 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-training.txt
python -m pip check
export CUDA_VISIBLE_DEVICES=0
python -c "import torch; print(torch.__version__, torch.version.cuda); print('CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -m bitsandbytes
```

The CUDA 12.6 PyTorch wheel requires a compatible NVIDIA driver; installing
the Python wheel does not install the kernel driver. Choose a compatible Deep
Learning image or follow the driver guide. Official references:
[PyTorch wheels](https://pytorch.org/get-started/previous-versions/),
[Transformers 4.53.2 quantization](https://huggingface.co/docs/transformers/v4.53.2/quantization/bitsandbytes),
[PEFT .16 quantization](https://huggingface.co/docs/peft/v0.16.0/developer_guides/quantization).

Pinned training packages: Torch 2.7.1, Transformers 4.53.2, PEFT .16.0,
Accelerate 1.8.1, bitsandbytes .46.1, plus tokenizer/hub dependencies in
`requirements-training.txt`. The CPU Trainer/PEFT combination was exercised;
the Linux CUDA/bitsandbytes combination still requires the GPU smoke. Runtime
checks reject missing CUDA, multiple visible GPUs, unexpected core versions,
and a failed tiny bitsandbytes NF4 GPU forward/backward probe before loading 8B.
There is no silent architecture, precision, or offloading fallback.

## Obtain gated model access and preflight the real tokenizer

Request/accept access through the official
[Meta Llama 3 8B Instruct repository](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
using your own Hugging Face account. Approval is required; repository visibility
alone is not access. Authenticate interactively with a read token:

```bash
huggingface-cli login
python -m src.training.run_experiments --download-tokenizer
```

The download flag fetches **tokenizer files only** in dry-run mode. It uses the
official pinned revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`. No weights are
downloaded until an actual GPU training/generation command. Do not put tokens
in configuration, source files, shell command arguments, logs or Git.

Inspect `outputs/dry_runs/all_conditions.json` and individual `dry_run.json`
files. Require `tokenizer_available=true` and zero overlength examples in all
four conditions. Compare the actual token totals and record any differences.
The datasets are committed; raw `data/raw/dev.tsv` is ignored. Copy the existing
original dev file from your project workstation to the same VM path if missing.
Do not replace it with training targets or download a different split silently.

For example, from the local repository on your workstation after cloning on
the VM (adjust the remote home path if needed):

```bash
gcloud compute scp data/raw/dev.tsv YOUR_VM:~/comsw4705-final-project/data/raw/dev.tsv --zone YOUR_ZONE --project YOUR_PROJECT
```

## First GPU training command: five-step smoke only

After the environment and tokenizer checks above:

```bash
python -m src.training.train_qlora --smoke-test --dataset data/processed/train_random_spf.tsv
```

This selects 20 pairs with seed 42, loads official 8B weights in NF4 with FP16
compute, checks actual Llama module names, prepares k-bit training, and creates a
fresh rank-8 adapter. It requests five optimizer steps at batch 1/accumulation 8,
logs loss, measures peak allocated/reserved VRAM, verifies finite adapter changes,
saves adapter/tokenizer, frees the original model, reloads a fresh quantized base
with the saved adapter, and generates a short response to a dev source.

Success requires all five actual optimizer updates (no skipped FP16 steps),
finite loss, changed LoRA weights, successful reload and a nonempty response.
It does not assert that the response is natural or code-switched. Review:

```text
outputs/smoke/random/run_manifest.json
outputs/smoke/random/training_log.jsonl
outputs/smoke/random/metrics.json
outputs/smoke/random/smoke_result.json
outputs/smoke/random/adapter/
```

Do not proceed merely because model loading worked. A T4 may still run out of
memory. Inspect `failure.json` and the traceback. Adjust the single shared
configuration, rerun all preflights and the smoke, and keep all full conditions
identical. After a failed run, retain its logs and use a new output directory:

```bash
python -m src.training.train_qlora --smoke-test --dataset data/processed/train_random_spf.tsv --output-dir outputs/smoke/retry1
```

For full runs using that retry, pass
`--smoke-report outputs/smoke/retry1/smoke_result.json`. Existing nonempty run
directories are never overwritten. A config/code/tokenizer change invalidates
the old smoke approval; this is an experimental consistency check.

## Four independent full experiments

Only after a successful smoke with the final shared configuration:

```bash
python -m src.training.train_qlora --dataset data/processed/train_random_spf.tsv
python -m src.training.train_qlora --dataset data/processed/train_low_spf.tsv
python -m src.training.train_qlora --dataset data/processed/train_medium_spf.tsv
python -m src.training.train_qlora --dataset data/processed/train_high_spf.tsv
```

Alternatively, the explicit opt-in launcher preflights all conditions and runs
each in a new process, stopping on any failure:

```bash
python -m src.training.run_experiments --run-all
```

Every process initializes a new base model and fresh LoRA parameters. None loads
another condition's adapter. Seeds for model/adapter initialization and training
sampling are 42. CUDA reduction/kernel differences can prevent bitwise equality
across machines; hardware and installed versions are recorded. There is no
naturalness metric or reference-based evaluation in the training objective:
only causal cross-entropy on CS target tokens and EOT.

Each `outputs/adapters/{random,low,medium,high}/` contains an `adapter/` directory,
saved tokenizer, `run_manifest.json`, `training_log.jsonl`, `metrics.json`, and
epoch checkpoints (at most two). The final adapter is the fixed-budget result;
there is no dev-based best-checkpoint selection. Interrupted runs retain epoch
checkpoints/logs but do not produce a successful final manifest. Automatic resume
is intentionally not implemented: archive the partial run and rerun that same
condition from the original base in a new directory, or add/test an explicit
resume protocol before claiming comparable training exposure.

## Generate consistent evaluation outputs

Use the original `data/raw/dev.tsv`. The shared config selects 100 rows using
seed 42 and stable IDs `dev:<zero-based-row-index>`, matching the existing Fp
diagnostic's selection policy. The manifest includes the dev file hash. All
five model conditions use the same chat template, prompts, greedy decoding,
50-token budget, seed and NF4/FP16 inference configuration. Base Llama here means
the original Instruct model evaluated under that same quantized inference setup.

```bash
python -m src.training.generate --condition base
python -m src.training.generate --condition random
python -m src.training.generate --condition low
python -m src.training.generate --condition medium
python -m src.training.generate --condition high
```

Or generate all five and a combined CSV:

```bash
python -m src.training.generate --condition all
```

Outputs are `outputs/generations/{base,random,low,medium,high}.csv` and, for
`--condition all`, `all_conditions.csv`. Each CSV has exactly:

```text
example_id,model_name,source_en,reference_cs,generated_cs
```

Only newly generated token IDs are decoded into `generated_cs`. Source/reference
fields remain exact, and output text is not stripped, clipped to the first line,
or post-edited. End-of-turn/end-of-text control tokens are excluded from decoded
responses. Per-model JSON sidecars report whether the response hit its length
limit. A shared manifest prevents mixing different dev sets or decoding configs
within one output directory. Failed generation does not invent substitute text.

The existing evaluator can consume the combined file directly in its analysis
environment (keep evaluation dependencies separate from the GPU training venv):

```bash
python -m src.evaluation.compare_generations --input outputs/generations/all_conditions.csv --local-files-only
```

No new chrF, SPF, CKA or human-evaluation implementation is introduced here.

## Reload adapters for later hidden-state extraction

After activating the GPU environment, the following uses the same quantized base
and PEFT loading path. It does not merge adapters into base weights:

```python
import torch
from peft import PeftModel
from src.training.config import load_config
from src.training.prepare_data import load_tokenizer, encode_prompt
from src.training.runtime import check_gpu, load_base

config = load_config()
check_gpu()
tokenizer = load_tokenizer(config, allow_download=True)
model = PeftModel.from_pretrained(
    load_base(config), "outputs/adapters/low/adapter", is_trainable=False
).eval()
ids = torch.tensor([encode_prompt(tokenizer, "I will see you tomorrow.")], device="cuda:0")
with torch.inference_mode():
    result = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   output_hidden_states=True, use_cache=False)
hidden_states = result.hidden_states
```

Keep tokenizer identity, quantization, prompts and layer selection comparable
when designing the later representation study. This example only demonstrates
reload compatibility; it does not implement CKA.

## Preserve work before stopping/deleting the VM

Adapters, checkpoints and caches are ignored by Git. Back up `outputs/`, the
exact config, source commit, and an environment freeze to durable storage. Do
not back up access tokens or the entire home directory. Stopping a VM and
deleting its attached disks have different persistence consequences; confirm
where the files live before any deletion. This guide performs neither action.

```bash
python -m pip freeze > outputs/training_environment.txt
git rev-parse HEAD > outputs/source_commit.txt
cp configs/llama3_qlora.json outputs/shared_training_config.json
```

If your course permits it and you already have an authorized bucket, use a fresh
experiment prefix (no bucket creation or deletion is implied):

```bash
gcloud storage rsync outputs/ gs://YOUR_EXISTING_BUCKET/comsw4705/EXPERIMENT_ID/ --recursive --dry-run
gcloud storage rsync outputs/ gs://YOUR_EXISTING_BUCKET/comsw4705/EXPERIMENT_ID/ --recursive
gcloud storage ls --recursive gs://YOUR_EXISTING_BUCKET/comsw4705/EXPERIMENT_ID/
```

Review transfer results before removing anything. See the
[official rsync documentation](https://cloud.google.com/sdk/gcloud/reference/storage/rsync).
Alternatively, copy artifacts to your workstation using `gcloud compute scp
--recurse`. Save source/config changes in Git, but never commit base weights,
adapters, optimizer states or credentials.
