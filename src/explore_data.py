
from pathlib import Path
from huggingface_hub import hf_hub_download
import pandas as pd

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

for split in ["train", "dev", "test"]:
    # Download from the original paper's dataset
    file_path = hf_hub_download(
        repo_id="HiTZ/EN2CS",
        repo_type="dataset",
        filename=f"{split}.tsv",
        local_dir=str(DATA_DIR)
    )

    print(f"\n===== {split.upper()} =====")

    # Check first few raw lines
    with open(file_path, "r", encoding="utf-8") as f:
        for _ in range(3):
            print(repr(f.readline()))

    # Load dataset
    df = pd.read_csv(file_path, sep="\t")

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("\nFirst examples:")
    print(df.head(5).to_string(index=False))
