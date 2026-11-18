"""Word-aligned Spanish/English LinCE inference and validation (CPU by default)."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

try:
    from .lince_data import (GOLD_MAP, LINCE_REVISION, ROOT, load_lince,
                            load_en2cs_train, text_key, write_json, sha256_file)
except ImportError:
    from lince_data import (GOLD_MAP, LINCE_REVISION, ROOT, load_lince,
                           load_en2cs_train, text_key, write_json, sha256_file)

MODEL_ID = "sagorsarker/codeswitch-spaeng-lid-lince"
MODEL_REVISION = "66d0e899b3fcf70d8727e4521c7a9c3f7a1fa73c"
EXPECTED_ID2LABEL = {0: "O", 1: "ambiguous", 2: "en", 3: "fw", 4: "mixed",
                     5: "ne", 6: "other", 7: "spa", 8: "unk"}
MODEL_MAP = {"O": "unknown", "ambiguous": "ambiguous", "en": "en", "fw": "fw",
             "mixed": "mixed", "ne": "ne", "other": "other", "spa": "es", "unk": "unknown"}
# Keep URLs, handles, hashtags and internal apostrophes/hyphens whole. Split
# surrounding punctuation; Unicode letters, digits and underscores are supported.
WORD_RE = re.compile(r"<user>|<url>|https?://[^\s]+|www\.[^\s]+|[@#]\w+|\w+(?:['’\-]\w+)*|[^\w\s]", re.UNICODE | re.IGNORECASE)


def tokenize_text(text):
    return [(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def check_label_mapping(mapping):
    normalized = {int(k): v for k, v in mapping.items()}
    if normalized != EXPECTED_ID2LABEL:
        raise ValueError(f"Unverified model id2label mapping: {normalized}. Stop and inspect metadata.")
    return normalized


def effective_label(word, model_label, confidence, threshold, has_unk=False):
    if has_unk:
        return "unknown", "tokenizer_unknown"
    if not any(c.isalnum() for c in word):
        return "other", "punctuation_or_symbol"
    if word.lower() in {"<user>", "<url>"} or word.startswith("@") or word.lower().startswith(("http://", "https://", "www.")):
        return "other", "handle_or_url"
    if confidence < threshold:
        return "unknown", "low_confidence"
    return MODEL_MAP[model_label], "model"


@dataclass
class WordPrediction:
    word: str
    label: str
    confidence: float
    model_label: str
    reason: str
    start: int | None = None
    end: int | None = None


class LanguageIdentifier:
    def __init__(self, threshold=0.8, batch_size=16, threads=4):
        if not 0 <= threshold <= 1 or batch_size < 1 or threads < 1:
            raise ValueError("Threshold must be in [0,1]; batch size and threads must be positive")
        import torch
        from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer
        self.torch = torch
        torch.manual_seed(42)
        torch.set_num_threads(threads)
        self.threshold, self.batch_size = threshold, batch_size
        config = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
        self.id2label = check_label_mapping(config.id2label)
        if config.label2id != {v: k for k, v in self.id2label.items()}:
            raise ValueError("Model label2id is inconsistent with id2label")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                                       use_fast=True, trust_remote_code=False)
        if not self.tokenizer.is_fast:
            raise ValueError("A fast tokenizer with word_ids() is required")
        self.model = AutoModelForTokenClassification.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, config=config, use_safetensors=True,
            trust_remote_code=False).to("cpu").eval()
        self.max_length = min(config.max_position_embeddings, self.tokenizer.model_max_length)

    def metadata(self):
        import importlib.metadata
        return {"model": MODEL_ID, "revision": MODEL_REVISION, "threshold": self.threshold,
                "alignment": "first_subword; whole-word nonoverlapping windows; no truncation",
                "max_length": self.max_length, "id2label": self.id2label,
                "implementation_sha256": sha256_file(__file__),
                "versions": {p: importlib.metadata.version(p) for p in
                             ("torch", "transformers", "tokenizers", "datasets", "numpy")}}

    def predict_words_batch(self, sentences):
        """Preserve supplied word boundaries (especially LinCE gold tokens).

        Use the first subword's softmax, the usual token-classification training
        convention. Long inputs get whole-word windows; missing/oversize words
        remain unknown, never silently discarded. Scores are not calibrated.
        """
        output = [[WordPrediction(w, "unknown", 0.0, "unk", "unalignable") for w in words]
                  for words in sentences]
        windows = []
        budget = self.max_length - self.tokenizer.num_special_tokens_to_add(pair=False)
        for si, words in enumerate(sentences):
            if not words:
                continue
            if any(not isinstance(w, str) or not w for w in words):
                raise ValueError("Supplied words must be nonempty strings")
            encoded = self.tokenizer(words, is_split_into_words=True, add_special_tokens=False,
                                     truncation=False, return_attention_mask=False)
            counts = [0] * len(words)
            for wi in encoded.word_ids():
                if wi is not None:
                    counts[wi] += 1
            start, used = 0, 0
            for wi, count in enumerate(counts):
                if count > budget or count == 0:
                    if start < wi:
                        windows.append((si, start, words[start:wi]))
                    output[si][wi].reason = "oversize_word" if count > budget else "unalignable"
                    start, used = wi + 1, 0
                else:
                    if used + count > budget:
                        windows.append((si, start, words[start:wi]))
                        start, used = wi, 0
                    used += count
            if start < len(words):
                windows.append((si, start, words[start:]))
        for offset in range(0, len(windows), self.batch_size):
            chunk = windows[offset:offset + self.batch_size]
            enc = self.tokenizer([w[2] for w in chunk], is_split_into_words=True,
                                 padding=True, truncation=False, return_tensors="pt")
            if enc["input_ids"].shape[1] > self.max_length:
                raise ValueError("Window exceeds model context; refusing silent truncation")
            with self.torch.inference_mode():
                probs = self.model(**enc).logits.softmax(-1)
                scores, ids = probs.max(-1)
            for bi, (si, start, words) in enumerate(chunk):
                positions = {}
                for ti, wi in enumerate(enc.word_ids(batch_index=bi)):
                    if wi is not None:
                        positions.setdefault(wi, []).append(ti)
                for wi, token_positions in positions.items():
                    ti = token_positions[0]
                    raw = self.id2label[int(ids[bi, ti])]
                    score = float(scores[bi, ti])
                    unknown = any(int(enc["input_ids"][bi, p]) == self.tokenizer.unk_token_id
                                  for p in token_positions)
                    label, reason = effective_label(words[wi], raw, score, self.threshold, unknown)
                    output[si][start + wi] = WordPrediction(words[wi], label, score, raw, reason)
        return output

    def predict_batch(self, texts):
        tokenized = [tokenize_text(text) for text in texts]
        predictions = self.predict_words_batch([[t[0] for t in row] for row in tokenized])
        for row, tokens in zip(predictions, tokenized):
            for prediction, (_, start, end) in zip(row, tokens):
                prediction.start, prediction.end = start, end
        return predictions

    def predict(self, text):
        return self.predict_batch([text])[0]


def classification_metrics(gold, predicted):
    from sklearn.metrics import accuracy_score, classification_report
    labels = sorted(set(GOLD_MAP.values()) | set(predicted))
    return {"accuracy": float(accuracy_score(gold, predicted)),
            "per_class": classification_report(gold, predicted, labels=labels,
                                                output_dict=True, zero_division=0)}


def validate(identifier, limit=None, seed=42):
    ds = load_lince()
    data = ds["validation"]
    indices = list(range(len(data)))
    if limit is not None:
        if limit < 1:
            raise ValueError("Validation limit must be positive")
        indices = sorted(random.Random(seed).sample(indices, min(limit, len(indices))))
    train_keys = {text_key(" ".join(row["words"]), True) for row in ds["train"]}
    gold, raw, effective = [], [], []
    novel_gold, novel_pred = [], []
    overlap = 0
    for offset in range(0, len(indices), identifier.batch_size):
        rows = [data[i] for i in indices[offset:offset + identifier.batch_size]]
        predictions = identifier.predict_words_batch([row["words"] for row in rows])
        for row, preds in zip(rows, predictions):
            if not row["lid"] or any(not label for label in row["lid"]):
                raise ValueError("Cannot evaluate unlabeled rows")
            expected = [GOLD_MAP[label] for label in row["lid"]]
            predicted = [p.label for p in preds]
            gold.extend(expected)
            raw.extend(MODEL_MAP[p.model_label] for p in preds)
            effective.extend(predicted)
            seen = text_key(" ".join(row["words"]), True) in train_keys
            overlap += int(seen)
            if not seen:
                novel_gold.extend(expected)
                novel_pred.extend(predicted)
        if offset % (identifier.batch_size * 20) == 0:
            print(f"Validated {min(offset + identifier.batch_size, len(indices))}/{len(indices)}", flush=True)
    raw_metrics = classification_metrics(gold, raw)
    effective_metrics = classification_metrics(gold, effective)
    # A prespecified sanity gate, not evidence that frequency estimates are unbiased.
    passed = (len(indices) == len(data) and raw_metrics["accuracy"] >= 0.90 and
              all(raw_metrics["per_class"][lang]["f1-score"] >= .90 and
                  effective_metrics["per_class"][lang]["precision"] >= .90 and
                  effective_metrics["per_class"][lang]["recall"] >= .80 for lang in ("en", "es")))
    report = {"model": identifier.metadata(), "lince_revision": LINCE_REVISION,
              "split": "validation", "sentences": len(indices), "tokens": len(gold),
              "seed": seed, "complete_split": len(indices) == len(data), "passed": passed,
              "gate": "Full validation; raw accuracy and en/es F1 >= .90; effective en/es precision >= .90, recall >= .80",
              "raw_model": raw_metrics, "effective_policy": effective_metrics,
              "validation_rows_matching_lince_train_compact": overlap,
              "effective_excluding_train_matches": classification_metrics(novel_gold, novel_pred) if novel_gold else None,
              "caveat": "Validation may have been used for model selection or training. Published eval/test scores are identical. Independence is unverified."}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threshold", type=float, default=.8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "results/generated/lid_validation.json")
    args = parser.parse_args()
    if not args.text and not args.validate:
        parser.error("Provide --text or --validate")
    identifier = LanguageIdentifier(args.threshold, args.batch_size, args.threads)
    if args.text:
        print(json.dumps([asdict(p) for p in identifier.predict(args.text)], ensure_ascii=False, indent=2))
    if args.validate:
        report = validate(identifier, args.limit, args.seed)
        write_json(args.output, report)
        print(json.dumps(report, indent=2))
        training = load_en2cs_train()
        selected = sorted(random.Random(args.seed).sample(range(len(training)), min(10, len(training))))
        examples = []
        for i, preds in zip(selected, identifier.predict_batch([training[i]["CS"] for i in selected])):
            item = {"train_row_id": i, "CS": training[i]["CS"], "predictions": [asdict(p) for p in preds]}
            examples.append(item)
            print(json.dumps(item, ensure_ascii=False))
        write_json(args.output.with_name(args.output.stem + "_examples.json"), examples)
        if not report["passed"]:
            raise SystemExit("Validation gate failed or validation is incomplete; do not generate switching statistics.")


if __name__ == "__main__":
    main()
