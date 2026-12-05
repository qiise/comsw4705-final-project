import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

train = pd.read_csv(ROOT / "data/raw/train.tsv", sep="\t")

used = set()

for name in ["random", "low", "medium", "high"]:
    subset = pd.read_csv(
        ROOT / f"data/processed/train_{name}_spf.tsv",
        sep="\t"
    )

    used.update(
        zip(subset["EN"], subset["CS"])
    )

unused = train[
    ~pd.Series(
        list(zip(train["EN"], train["CS"])),
        index=train.index
    ).isin(used)
]

print("Original training examples:", len(train))
print("Unique fine-tuning pairs:", len(used))
print("Unused training examples:", len(unused))
