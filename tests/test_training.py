"""No Llama weights, network access, bitsandbytes or GPU required."""
import csv
from contextlib import contextmanager
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from src.training.config import ROOT, digest, load_config, output_directory, protocol, save_json
from src.training.prepare_data import (TargetOnlyCollator, configure_tokenizer, encode_prompt,
    load_pairs, messages, prompt_text, tokenize_pairs)
from src.training.generate import FIELDS, evaluation_rows, write_generations, verify_adapter
from src.training.train_qlora import dry_run, verify_smoke


class MockLlamaTokenizer:
    """Character vocabulary with the actual Llama control IDs; NOT BPE counts."""
    bos_token_id = 128000
    pad_token_id = 128009
    chat_template = "<|start_header_id|> message['content'] | trim <|eot_id|>"
    special = {"<|begin_of_text|>": 128000, "<|end_of_text|>": 128001,
               "<|start_header_id|>": 128006, "<|end_header_id|>": 128007, "<|eot_id|>": 128009}

    def __init__(self):
        self.chars = {}

    def convert_tokens_to_ids(self, value):
        return self.special[value]

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False):
        text = "<|begin_of_text|>"
        for item in conversation:
            content = item["content"].strip() if "trim" in self.chat_template else item["content"]
            text += "<|start_header_id|>" + item["role"] + "<|end_header_id|>\n\n" + content + "<|eot_id|>"
        if add_generation_prompt:
            text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return self.encode(text) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        self.last_add_special_tokens = add_special_tokens
        result = []
        for piece in re.split("(" + "|".join(re.escape(s) for s in self.special) + ")", text):
            if piece in self.special:
                result.append(self.special[piece])
            else:
                for character in piece:
                    if character not in self.chars:
                        self.chars[character] = len(self.chars) + 10
                    result.append(self.chars[character])
        return result

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        inverse = {v: k for k, v in self.chars.items()}
        inverse.update({v: "" if skip_special_tokens else k for k, v in self.special.items()})
        return "".join(inverse[i] for i in ids)


@contextmanager
def workspace_temp():
    parent = (ROOT / "outputs/test_training").resolve()
    folder = parent / uuid.uuid4().hex
    folder.mkdir(parents=True)
    try:
        yield folder
    finally:
        if folder.resolve().parent != parent:
            raise ValueError("Unsafe test cleanup path")
        for path in sorted(folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if path.is_file():
                path.unlink()
            else:
                path.rmdir()
        folder.rmdir()


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = configure_tokenizer(MockLlamaTokenizer())

    def test_tsv_mapping_exact_text(self):
        pairs = [{"EN": '  Hello, "world"!\t\n', "CS": " ¡Hola, world! 😀  "}]
        with workspace_temp() as folder:
            path = folder / "pairs.tsv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["EN", "CS"], delimiter="\t")
                writer.writeheader()
                writer.writerows(pairs)
            self.assertEqual(load_pairs(path, 1), pairs)
            with self.assertRaises(ValueError):
                load_pairs(path, 250)

    def test_invalid_tsv_and_reserved_markers(self):
        with workspace_temp() as folder:
            path = folder / "bad.tsv"
            for text in ["english\tspanish\na\tb\n", "EN\tCS\na\t\n", "EN\tCS\na\t<|eot_id|>\n"]:
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_pairs(path)

    def test_chat_prompt_never_contains_target(self):
        source, target = "  English input!  ", "A unique Spanish answer"
        prompt = prompt_text(self.tokenizer, source)
        self.assertIn(source, prompt)
        self.assertNotIn(target, prompt)
        self.assertEqual([m["role"] for m in messages(source)], ["system", "user"])
        self.assertTrue(prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n"))

    def test_mask_preserves_entire_target_and_eot(self):
        pairs = [{"EN": "  Hello! ", "CS": "  ¡Hola, world! 😀 \n"}]
        features, report = tokenize_pairs(pairs, self.tokenizer, 1000)
        item = features[0]
        prompt_ids = encode_prompt(self.tokenizer, pairs[0]["EN"])
        self.assertEqual(item["labels"][:len(prompt_ids)], [-100] * len(prompt_ids))
        supervised = item["labels"][len(prompt_ids):]
        self.assertEqual(supervised, item["input_ids"][len(prompt_ids):])
        self.assertEqual(supervised[-1], 128009)
        self.assertEqual(self.tokenizer.decode(supervised[:-1]), pairs[0]["CS"])
        self.assertEqual(item["input_ids"].count(128000), 1)
        self.assertEqual(sum(item["attention_mask"]), len(item["input_ids"]))
        self.assertEqual(report["totals"]["supervised_tokens_including_eot"], len(supervised))
        self.assertFalse(self.tokenizer.last_add_special_tokens)

    def test_padding_masks_positions_not_eot_ids(self):
        features, _ = tokenize_pairs([{"EN": "x", "CS": "hola"}, {"EN": "longer", "CS": "hola amigo"}], self.tokenizer, 1000)
        batch = TargetOnlyCollator(128009)(features)
        n = len(features[0]["labels"])
        self.assertEqual(batch["labels"][0, n - 1].item(), 128009)
        self.assertTrue((batch["labels"][0, n:] == -100).all())
        self.assertTrue((batch["attention_mask"][0, n:] == 0).all())
        self.assertTrue((batch["input_ids"][0, n:] == 128009).all())

    def test_overlength_is_reported_without_truncation(self):
        features, report = tokenize_pairs([{"EN": "abc", "CS": "long answer"}], self.tokenizer, 5)
        self.assertEqual(len(report["overlength_examples"]), 1)
        self.assertGreater(len(features[0]["input_ids"]), 5)
        self.assertEqual(features[0]["labels"][-1], 128009)

    def test_incompatible_tokenizer_rejected(self):
        tokenizer = MockLlamaTokenizer()
        tokenizer.bos_token_id = 1
        with self.assertRaises(ValueError):
            configure_tokenizer(tokenizer)

    def test_four_real_datasets_unchanged_and_250_rows(self):
        for condition in ("random", "low", "medium", "high"):
            self.assertEqual(len(load_pairs(ROOT / f"data/processed/train_{condition}_spf.tsv", 250)), 250)


class TrainingProtocolTests(unittest.TestCase):
    def test_shared_configuration_reproducibility_and_validation(self):
        config = load_config()
        self.assertEqual(digest(protocol(config)), digest(protocol(load_config())))
        self.assertNotEqual(digest(protocol(config)), digest(protocol({**config, "seed": 7})))
        with workspace_temp() as folder:
            for key, value in [("lora_rank", 0), ("compute_dtype", "bfloat16"), ("revision", "main"),
                               ("target_modules", ["not_a_llama_module"]), ("learning_rate", float("nan"))]:
                path = folder / "config.json"
                path.write_text(json.dumps({**config, key: value}))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_dry_run_cannot_load_weights_or_initialize_cuda(self):
        import torch
        config = load_config()
        with workspace_temp() as folder:
            dataset = ROOT / "data/processed/train_random_spf.tsv"
            args = SimpleNamespace(dataset=dataset, output_dir=folder, tokenizer_path=None, download_tokenizer=False)
            with patch("torch.cuda.is_available", side_effect=AssertionError("CUDA queried")), \
                 patch("torch.cuda.init", side_effect=AssertionError("CUDA initialized")), \
                 patch("src.training.train_qlora.load_tokenizer", side_effect=OSError("not cached")):
                result = dry_run(args, config, load_pairs(dataset), "random")
            self.assertEqual(result["examples"], 250)
            self.assertFalse(result["model_weights_loaded"])
            self.assertFalse(result["tokenizer_available"])
            self.assertIsNone(result["actual_llama_token_totals"])
            self.assertEqual(output_directory("random", "train"), ROOT / "outputs/adapters/random")

    def test_gpu_smoke_gate_and_independent_adapter_gate(self):
        config = load_config()
        with workspace_temp() as folder:
            smoke = folder / "smoke.json"
            with self.assertRaises(ValueError):
                verify_smoke(smoke, config)
            save_json(smoke, {"success": True, "protocol_hash": digest(protocol(config)),
                             "optimizer_steps": 5, "adapter_updated": True, "adapter_reloaded": True})
            verify_smoke(smoke, config)
            with self.assertRaises(ValueError):
                verify_smoke(smoke, {**config, "learning_rate": .001})
            save_json(folder / "run_manifest.json", {"training_complete": True, "mode": "gpu_smoke",
                                                    "protocol_hash": digest(protocol(config))})
            with self.assertRaises(ValueError):
                verify_adapter(folder, config)

    def test_stable_development_ids_and_no_training_sources(self):
        rows = load_pairs(ROOT / "data/raw/dev.tsv")
        a, b = evaluation_rows(rows, 100, 42), evaluation_rows(rows, 100, 42)
        self.assertEqual(a, b)
        self.assertEqual(len({r["example_id"] for r in a}), 100)
        for row in a:
            index = int(row["example_id"].split(":")[1])
            self.assertEqual((row["source_en"], row["reference_cs"]), (rows[index]["EN"], rows[index]["CS"]))

    def test_evaluation_csv_exact_columns_and_unicode(self):
        rows = [{"example_id": "dev:1", "model_name": "base_llama", "source_en": 'Hi, "world"',
                 "reference_cs": "¡Hola!", "generated_cs": "Hola, world!\n😀"}]
        with workspace_temp() as folder:
            path = folder / "test.csv"
            write_generations(path, rows)
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, FIELDS)
                self.assertEqual(list(reader), rows)

    def test_response_extraction_excludes_prompt_and_keeps_whitespace(self):
        from src.training.runtime import decode_response
        tokenizer = configure_tokenizer(MockLlamaTokenizer())
        prefix = encode_prompt(tokenizer, "English sentence")
        response = "  Hola, world!\n😀 "
        full_ids = prefix + tokenizer.encode(response) + [128009]
        self.assertEqual(decode_response(tokenizer, full_ids, len(prefix)), response)

    def test_missing_cuda_fails_before_loading_weights(self):
        from src.training.runtime import check_gpu
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                check_gpu()


if __name__ == "__main__":
    unittest.main()
