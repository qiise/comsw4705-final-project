# Spanglish code-switching generation

For our COMS W4705 final project, we fine-tune Llama 3 8B with QLoRA to see how
often it switches between English and Spanish when trained on different examples.
We compare the base model with four adapters trained on random, low, medium,
and high switching-frequency subsets of [EN2CS](https://huggingface.co/datasets/HiTZ/EN2CS).

## Local setup

Run these commands from the repository root with Python 3.10–3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.training.run_experiments
```

The last command runs a CPU dry run on the four 250-example subsets in
`data/processed/`. It skips tokenizer checks if the tokenizer isn't cached.
You can start here without downloading model weights or rebuilding the subsets.

## Run order

1. **Download the data** with `python src/explore_data.py`. This saves the
   EN2CS splits in `data/raw/`. Generation needs `dev.tsv`.
2. **Train the adapters** in a separate Linux GPU environment. Follow the
   [GPU setup guide](docs/google_cloud_training.md) for CUDA, the packages in
   `requirements-training.txt`, and Hugging Face access to Llama 3. Run the
   smoke test first. Once it passes, train all four adapters.

   ```bash
   python -m src.training.train_qlora --smoke-test --dataset data/processed/train_random_spf.tsv
   python -m src.training.run_experiments --run-all
   ```

3. **Generate text** on the GPU with `python -m src.training.generate --condition all`.
   This runs the base model and all four adapters on the same development prompts.
4. **Evaluate the generations** back in the local environment. If you used a
   remote GPU, copy the combined CSV to the same path locally first.

   ```bash
   python -m src.evaluation.compare_generations --input outputs/generations/all_conditions.csv
   ```

   This uses GPT-2 to score naturalness. Switching point fraction (SPF) measures
   how often the language changes between adjacent words.

## Optional steps

To rebuild the training subsets after downloading the data, run these before
training. Review the language identification results and sample before processing
the full training set.

```bash
python src/language_identification.py --validate
python src/analyze_switching.py --sample 100 --seed 42
python src/analyze_switching.py --all
python src/create_frequency_subsets.py --seed 42 --target 250
```

For the Colab workflow, start with `notebooks/Final_Project.ipynb` for training
and generation. Once the adapters are available, use
`NLP_project_part_2_CKA_boundary_analysis (2).ipynb` for representation analysis
or `Spanglish_Activation_Steering_Fresh_Colab.ipynb` for activation steering.
Check the Google Drive paths before running the cells.

See the [experiment notes](docs/experiment_notes.md) for metric definitions,
validation results, and evaluation options.
