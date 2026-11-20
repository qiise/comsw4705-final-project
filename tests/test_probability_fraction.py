import math
import os
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import torch

from src.evaluation.probability_fraction import ProbabilityFractionScorer, causal_probability_fractions
from src.evaluation.human_likeliness import classify, human_likeliness, calibrate_threshold
from src.evaluation.common import ROOT, membership, require_disjoint, summarize
from src.evaluation.compare_generations import (aggregate_comparisons, load_calibration,
                                                 validate_generations)
from src.evaluation.analyze_dev import shuffle_words


class TinyTokenizer:
    bos_token_id = 0

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) % 3 + 1 for c in text],
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def convert_ids_to_tokens(self, token_id):
        return str(token_id)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.))
        self.config = SimpleNamespace(max_position_embeddings=8)

    def forward(self, input_ids, attention_mask, use_cache=False):
        if self.training or torch.is_grad_enabled():
            raise AssertionError("Expected eval and inference_mode")
        # Each distribution depends on its context token, not the next token.
        logits = torch.zeros((*input_ids.shape, 4))
        logits.scatter_(-1, ((input_ids + 1) % 4).unsqueeze(-1), math.log(5))
        return SimpleNamespace(logits=logits)


def tiny(**kwargs):
    return ProbabilityFractionScorer(model=TinyModel(), tokenizer=TinyTokenizer(), **kwargs)


class ProbabilityFractionTests(unittest.TestCase):
    def test_known_probability_ratio_and_causal_shift(self):
        # position 0 predicts token 1: .10/.50=.20; position 1 predicts
        # token 2: .60/.60=1. The final logits must never be used.
        logits = torch.tensor([[[.5, .1, .4], [.1, .3, .6], [.99, .005, .005]]], dtype=torch.float64).log()
        ratios, mask = causal_probability_fractions(logits, torch.tensor([[0, 1, 2]]), torch.ones(1, 3))
        torch.testing.assert_close(ratios, torch.tensor([[.2, 1.]], dtype=torch.float64))
        self.assertAlmostEqual(ratios[mask].mean().item(), .6)

    def test_padding_does_not_contribute(self):
        ratios, valid = causal_probability_fractions(torch.zeros(2, 4, 3),
            torch.zeros(2, 4, dtype=torch.long), torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]))
        self.assertEqual(valid.sum(dim=1).tolist(), [3, 1])
        self.assertEqual(ratios[1].tolist(), [1, 0, 0])

    def test_numerical_stability_and_range(self):
        logits = torch.tensor([[[10000., 9998., -10000.], [0., 0., 0.]]], dtype=torch.float64)
        ratios, _ = causal_probability_fractions(logits, torch.tensor([[0, 1]]), torch.ones(1, 2))
        self.assertAlmostEqual(ratios.item(), math.exp(-2))
        shifted, _ = causal_probability_fractions(logits - 10000, torch.tensor([[0, 1]]), torch.ones(1, 2))
        torch.testing.assert_close(ratios, shifted)
        zeros, _ = causal_probability_fractions(logits, torch.tensor([[0, 2]]), torch.ones(1, 2))
        self.assertTrue(0 <= zeros.item() <= 1)

    def test_empty_input(self):
        record = tiny().score([""], ["empty"])[0]
        self.assertEqual(record["num_scored_tokens"], 0)
        self.assertIsNone(record["mean_fp"])
        self.assertEqual(record["error"], "empty_input_no_tokens")
        self.assertEqual(tiny().score([]), [])

    def test_bos_alignment_and_mean(self):
        scorer = tiny()
        record = scorer.score(["abc"], include_tokens=True)[0]
        tokens = scorer.tokenizer("abc")["input_ids"]
        expected = [1. if target == (context + 1) % 4 else .2
                    for context, target in zip([0] + tokens, tokens)]
        self.assertEqual(record["num_scored_tokens"], 3)
        for row, value in zip(record["tokens"], expected):
            self.assertAlmostEqual(row["fp"], value)
        self.assertAlmostEqual(record["mean_fp"], sum(expected) / 3)

    def test_batch_size_and_padding_invariance(self):
        scorer = tiny()
        texts = ["a", "", "abcdef", "xy", "punct!"]
        self.assertEqual(scorer.score(texts, batch_size=1, include_tokens=True),
                         scorer.score(texts, batch_size=4, include_tokens=True))

    def test_long_input_error_and_explicit_truncation(self):
        text = "a" * 10
        record = tiny().score([text])[0]
        self.assertIn("context_limit_exceeded", record["error"])
        self.assertIsNone(record["mean_fp"])
        truncated = tiny(long_policy="truncate").score([text])[0]
        self.assertTrue(truncated["truncated"])
        self.assertEqual(truncated["num_scored_tokens"], 7)
        self.assertEqual(truncated["num_omitted_tokens"], 3)
        self.assertEqual(truncated["sentence"], text)
        self.assertEqual(summarize([truncated])["num_evaluated"], 0)

    def test_original_unicode_punctuation_and_whitespace(self):
        text = " ¡é!? "
        record = tiny().score([text], include_tokens=True)[0]
        self.assertEqual(record["sentence"], text)
        self.assertEqual(record["num_scored_tokens"], len(text))

    def test_nonfinite_logits_fail(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            causal_probability_fractions(torch.full((1, 2, 3), float("nan")),
                                        torch.zeros(1, 2, dtype=torch.long), torch.ones(1, 2))

    def test_errors_are_reported(self):
        scorer = tiny()
        def fail(**kwargs):
            raise RuntimeError("synthetic inference failure")
        scorer.model.forward = fail
        record = scorer.score(["hi"])[0]
        self.assertIsNone(record["mean_fp"])
        self.assertIn("synthetic inference failure", record["error"])


class HumanLikelinessTests(unittest.TestCase):
    def test_equations_and_equality_boundary(self):
        self.assertEqual(classify(.19, .2), "h")
        self.assertEqual(classify(.2, .2), "m")
        self.assertEqual(human_likeliness([.1, .2, .3], .2)["h_score"], 1 / 3)
        self.assertIsNone(human_likeliness([], .2)["h_score"])

    def test_no_invalid_score_or_threshold(self):
        for score, threshold in [(None, .2), (float("nan"), .2), (.5, None), (.5, 1.1)]:
            with self.assertRaises((ValueError, TypeError)):
                classify(score, threshold)

    def test_calibration_and_missing_machine_data(self):
        result = calibrate_threshold([.1, .2], [.7, .8])
        self.assertAlmostEqual(result["threshold"], .45)
        self.assertEqual(result["balanced_accuracy"], 1)
        with self.assertRaises(ValueError):
            calibrate_threshold([.1], [])

    def test_calibration_eval_overlap(self):
        a = membership([{"example_id": "cal1", "text": "Héllo  WORLD"}])
        with self.assertRaises(ValueError):
            require_disjoint(a, membership([{"example_id": "eval1", "generated_cs": "héllo world"}]))
        with self.assertRaises(ValueError):
            require_disjoint(a, membership([{"example_id": "cal1", "text": "different"}]))
        require_disjoint(a, membership([{"example_id": "eval1", "text": "different"}]))


class EvaluationPipelineTests(unittest.TestCase):
    def test_generated_alignment_requirements(self):
        rows = [dict(example_id="1", model_name=model, source_en="source", reference_cs="reference", generated_cs="text")
                for model in ("fixture_a", "fixture_b")]
        self.assertEqual(validate_generations(rows), ["fixture_a", "fixture_b"])
        with self.assertRaises(ValueError):
            validate_generations(rows + [rows[0]])
        with self.assertRaises(ValueError):
            validate_generations([rows[0], {**rows[1], "example_id": "2"}])
        with self.assertRaises(ValueError):
            validate_generations([rows[0], {**rows[1], "reference_cs": "different"}])

    def test_failed_examples_excluded_from_all_models(self):
        scorer = tiny()
        records = []
        for model, texts in (("a", ["ab", "bc"]), ("b", ["cd", ""])):
            part = scorer.score(texts, ["1", "2"])
            records.extend({**r, "example_id": r["sentence_id"], "model_name": model} for r in part)
        summaries, ids = aggregate_comparisons(records, ["a", "b"])
        self.assertEqual(ids, ["1"])
        self.assertTrue(all(r["num_evaluated"] == 1 and r["h_score"] is None for r in summaries.values()))

    def test_shuffled_control_preserves_chunks(self):
        from collections import Counter
        text = " Hello,  mundo!\t¿cómo estás? "
        shuffled = shuffle_words(text, 42)
        self.assertEqual(Counter(text.split()), Counter(shuffled.split()))
        self.assertNotEqual(text, shuffled)
        self.assertEqual(shuffled, shuffle_words(text, 42))

    def test_calibration_and_comparison_files_with_synthetic_test_fixtures(self):
        from src.evaluation.calibrate_threshold import run as calibrate
        from src.evaluation.compare_generations import run as compare
        parent = (ROOT / "results/generated").resolve()
        output = parent / ("test_fp_" + uuid.uuid4().hex)
        output.mkdir(parents=True)
        def save(name, rows):
            path = output / name
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            return path
        try:
            human = save("human.csv", [{"example_id": "h1", "text": "ab"}, {"example_id": "h2", "text": "a"}])
            machine = save("machine.csv", [{"example_id": "m1", "text": "bc"}, {"example_id": "m2", "text": "cd"}])
            heldout = save("heldout.csv", [{"example_id": "eval1", "text": "xy"}])
            args = SimpleNamespace(human=human, machine=machine, held_out=[heldout],
                human_description="synthetic unit fixture only", machine_description="synthetic unit fixture only",
                batch_size=2, save_tokens=True, output=output / "calibration.json")
            with patch("src.evaluation.calibrate_threshold.make_scorer", return_value=tiny()):
                report = calibrate(args)
            self.assertEqual(report["schema"], "fp_calibration_v1")
            generations = [{"example_id": "eval1", "model_name": model, "source_en": "source",
                            "reference_cs": "reference", "generated_cs": text, "mean_fp": "not a computed score"}
                           for model, text in [("fixture_a", "xy"), ("fixture_b", "yz")]]
            path = save("generations.csv", generations)
            compare_args = SimpleNamespace(input=path, output=output, calibration=args.output,
                                           batch_size=2, save_tokens=True)
            with patch("src.evaluation.compare_generations.make_scorer", return_value=tiny()):
                compared = compare(compare_args)
            self.assertTrue(all(r["h_score"] is not None for r in compared["models"].values()))
            self.assertTrue((output / "model_fp_comparison.png").is_file())
            with self.assertRaises(ValueError):
                load_calibration(args.output, "different settings", generations)
            with self.assertRaises(ValueError):
                load_calibration(args.output, tiny().signature, [{**generations[0], "generated_cs": "ab"}])
            compare_args.calibration = None
            with patch("src.evaluation.compare_generations.make_scorer", return_value=tiny()):
                uncalibrated = compare(compare_args)
            self.assertTrue(all(r["h_score"] is None for r in uncalibrated["models"].values()))
        finally:
            if output.resolve().parent != parent:
                raise ValueError("Unsafe test cleanup")
            for file in output.iterdir():
                file.unlink()
            output.rmdir()


@unittest.skipUnless(os.environ.get("RUN_GPT2_SMOKE") == "1", "opt-in real checkpoint; run module smoke_test")
class RealGPT2Tests(unittest.TestCase):
    def test_real_checkpoint(self):
        from src.evaluation.smoke_test import run_smoke
        self.assertTrue(run_smoke(local_files_only=True)["passed"])


if __name__ == "__main__":
    unittest.main()
