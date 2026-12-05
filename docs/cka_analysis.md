# Human-reference CKA analysis

The repository training configuration pins `meta-llama/Llama-3.2-3B-Instruct`
at `0cb88a4f764b7a12671c53f0838cd831a0843b95`. Extraction reuses its
NF4, double-quantized FP16 loader and training tokenizer. Adapter loading requires
the existing `run_manifest.json` beside each `adapter/` folder and verifies the
training protocol, condition, and tokenizer. Copy the whole condition directory
from the training backup if the manifest is missing; do not fabricate one.

The supplied selection currently lives at `src/data/raw/analysis/cka_selected_ids.csv`.
It contains **100 examples**, all exactly matching human CS references in
`data/raw/dev.tsv`. The default CLI selection path is `data/analysis/cka_selected_ids.csv`;
the commands below explicitly use the actual location. No input files are moved.

## VS Code terminal (repository root)

```bash
python -m src.representations.prepare_analysis_data --selection src/data/raw/analysis/cka_selected_ids.csv
python -m unittest discover -s tests -p test_representations.py
git add src/representations tests/test_representations.py docs/cka_analysis.md src/data/raw/analysis/cka_selected_ids.csv
git commit -m "Add human-reference layer-wise CKA pipeline"
git push origin HEAD
```

Validation rejects duplicate, missing, invalid, and out-of-range IDs, and reports
exact reference mismatches without writing a new dataset. It preserves order and
whitespace and writes `analysis_data.csv` and `analysis_data.manifest.json` under
`outputs/representations/`. The manifest records selected IDs and SHA256 hashes.
Raw data and outputs are ignored by Git; ensure the original `data/raw/dev.tsv`
is also present in the Colab checkout (copy it from your existing dataset backup).

## Google Colab (T4 runtime)

Mount Drive in a Python cell:

```python
from google.colab import drive
drive.mount('/content/google_drive_backup')
```

Pull your pushed branch in the existing checkout (replace `main` if needed):

```python
%cd /content/comsw4705-final-project
!git pull --ff-only origin main
!pip install -r requirements-training.txt
```

Restart the Colab runtime after installation if packages were already imported.
NumPy is already in the training requirements; plotting uses Colab's installed
Matplotlib. If absent, install it with `!pip install matplotlib`.

Authenticate with an account granted access to the gated base checkpoint. This
checks access by downloading only the small model configuration, not weights:

```python
from huggingface_hub import login, hf_hub_download
from src.training.config import load_config
login()
config = load_config()
print(hf_hub_download(config['model_id'], 'config.json', revision=config['revision']))
```

Validate the data and run **one five-sentence adapter smoke test**:

```python
!python -m src.representations.prepare_analysis_data --selection src/data/raw/analysis/cka_selected_ids.csv
!python -m src.representations.extract_hidden_states --condition random --adapters-root /content/google_drive_backup/MyDrive/NLP_Final_Project/outputs/adapters --batch-size 1 --limit 5 --output-dir outputs/representations/smoke
```

After it succeeds, run each full extraction separately. Each process loads only
one model and exits, releasing its GPU memory. The base uses the same quantization
as the adapter conditions. Smoke outputs are kept in a separate directory.

```python
!python -m src.representations.extract_hidden_states --condition base --batch-size 1
!python -m src.representations.extract_hidden_states --condition random --batch-size 1 --adapters-root /content/google_drive_backup/MyDrive/NLP_Final_Project/outputs/adapters
!python -m src.representations.extract_hidden_states --condition low --batch-size 1 --adapters-root /content/google_drive_backup/MyDrive/NLP_Final_Project/outputs/adapters
!python -m src.representations.extract_hidden_states --condition medium --batch-size 1 --adapters-root /content/google_drive_backup/MyDrive/NLP_Final_Project/outputs/adapters
!python -m src.representations.extract_hidden_states --condition high --batch-size 1 --adapters-root /content/google_drive_backup/MyDrive/NLP_Final_Project/outputs/adapters
!python -m src.representations.compute_cka
```

Back up the matrices, dataset/manifest, CSV, and plot to Drive:

```python
import shutil
shutil.copytree('/content/comsw4705-final-project/outputs/representations',
                '/content/google_drive_backup/MyDrive/NLP_Final_Project/outputs/representations',
                dirs_exist_ok=True)
```

## Definitions and outputs

Inputs are BOS followed by raw human `reference_cs` text, with no chat prompt,
added EOS, or truncation. The selected state belongs to the final actual text
token, before right padding. CPU float32 tensors have shape
`[layers, examples, hidden_size]` in `activations/{condition}.pt`.
Layer indices are 1-based Hugging Face `hidden_states[1:]`, excluding embeddings;
the final returned layer includes the model's final RMSNorm. This convention is
identical for all five conditions. Extraction runs in eval/inference mode, without
generation or KV caching. Files include ordered IDs, dataset hash, model/tokenizer
metadata, representation definition, and adapter/runtime provenance.

CKA uses float64 centered example Gram matrices, comparing matching layers only.
It rejects misaligned IDs, dataset hashes, layer definitions, and model/tokenizer
protocols; constant representations make CKA undefined and raise an error.
`cka_results.csv` contains the eight requested pairings and
`cka_by_layer.png` plots the four base-versus-adapter curves.
CKA measures representational similarity, not naturalness: lower CKA alone is
not evidence of better Spanglish. No GPU extraction or model downloads are part
of the local tests.
