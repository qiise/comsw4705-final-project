"""Inspect actual LinCE schema, labels, annotated examples, and EN2CS overlap."""
import argparse
from collections import Counter
import json

try:
    from .lince_data import GOLD_MAP, LINCE_REVISION, ROOT, load_lince, load_en2cs_train, overlap_report, write_json
except ImportError:
    from lince_data import GOLD_MAP, LINCE_REVISION, ROOT, load_lince, load_en2cs_train, overlap_report, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args()
    ds = load_lince()
    print(ds)
    print("Verified string-label mapping:", GOLD_MAP)
    summary = {"revision": LINCE_REVISION, "mapping": GOLD_MAP, "splits": {}}
    for split, data in ds.items():
        counts = Counter(label for row in data for label in row["lid"])
        print(split, data.features, dict(counts))
        summary["splits"][split] = {"rows": len(data), "features": str(data.features), "labels": dict(counts)}
        # Evenly spaced examples avoid printing only the first short tweets.
        for i in range(min(max(0, args.examples), len(data))):
            row = data[i * len(data) // max(1, args.examples)]
            print(json.dumps(list(zip(row["words"], row["lid"])), ensure_ascii=False))
    summary["overlap"] = overlap_report(ds, load_en2cs_train())
    print(json.dumps(summary["overlap"], indent=2))
    write_json(ROOT / "results/generated/lince_inspection.json", summary)


if __name__ == "__main__":
    main()
