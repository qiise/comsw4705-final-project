import unittest
from types import SimpleNamespace

from src.switching_metrics import calculate_spf, switching_statistics
from src.language_identification import (EXPECTED_ID2LABEL, LanguageIdentifier,
                                         check_label_mapping, effective_label, tokenize_text)
from src.lince_data import text_key
from src.analyze_switching import frequency_range, check_validation


class SwitchingTests(unittest.TestCase):
    def test_original_examples(self):
        self.assertEqual(calculate_spf(["en", "en", "es"]), .5)
        self.assertEqual(calculate_spf(["en", "es", "en"]), 1)
        self.assertEqual(calculate_spf(["es", "es", "es"]), 0)

    def test_unknown_breaks_adjacency(self):
        result = switching_statistics(["en", "unknown", "es", "es"])
        self.assertEqual(result["eligible_boundary_count"], 1)
        self.assertEqual(result["switch_count"], 0)
        self.assertEqual(result["projected_switch_count"], 1)
        self.assertEqual(result["projected_spf"], .5)

    def test_all_special_labels_break(self):
        for special in ["other", "ambiguous", "mixed", "ne", "fw", "unknown", None, "LABEL_0"]:
            with self.subTest(special=special):
                self.assertIsNone(calculate_spf(["en", special, "es"]))

    def test_empty_and_singleton(self):
        for tags in [[], ["en"], ["other"], ["ne", "other"]]:
            self.assertIsNone(calculate_spf(tags))
            self.assertTrue(switching_statistics(tags)["insufficient_reliable_labels"])
        self.assertFalse(switching_statistics([])["monolingual_observed"])

    def test_counts_and_mono(self):
        result = switching_statistics(["en", "en", "es", "other", "es"])
        self.assertEqual((result["switch_count"], result["eligible_boundary_count"]), (1, 2))
        self.assertEqual((result["english_word_count"], result["spanish_word_count"]), (2, 2))
        self.assertFalse(result["monolingual_observed"])
        self.assertTrue(switching_statistics(["es", "other", "es"])["monolingual_observed"])


class PolicyTests(unittest.TestCase):
    def test_mapping_verified(self):
        self.assertEqual(check_label_mapping({str(k): v for k, v in EXPECTED_ID2LABEL.items()}), EXPECTED_ID2LABEL)
        with self.assertRaises(ValueError):
            check_label_mapping({0: "LABEL_0", 1: "LABEL_1"})
        wrong = {**EXPECTED_ID2LABEL, 2: "spa", 7: "en"}
        with self.assertRaises(ValueError):
            check_label_mapping(wrong)

    def test_uncertainty_and_specials(self):
        self.assertEqual(effective_label("hola", "spa", .6, .8)[0], "unknown")
        self.assertEqual(effective_label("hola", "spa", .99, .8, True)[0], "unknown")
        for word in ["@name", "<user>", "<url>", "https://example.com", "!!!", "😀"]:
            self.assertEqual(effective_label(word, "en", .99, .8)[0], "other")
        self.assertEqual(effective_label("#hola", "spa", .99, .8)[0], "es")
        self.assertEqual(effective_label("Spanglish", "mixed", .99, .8)[0], "mixed")
        self.assertEqual(effective_label("zzz", "O", .99, .8)[0], "unknown")

    def test_raw_tokenization_and_offsets(self):
        text = "  ¡Hola, @ana! don't #Spanglish <user>  "
        tokens = tokenize_text(text)
        self.assertEqual([t[0] for t in tokens], ["¡", "Hola", ",", "@ana", "!", "don't", "#Spanglish", "<user>"])
        self.assertTrue(all(text[start:end] == word for word, start, end in tokens))
        self.assertEqual(tokenize_text("   "), [])

    def test_range_endpoints(self):
        self.assertEqual([frequency_range(x) for x in [None, 0, .1, .3, 1]],
                         ["undefined", "zero", "low_(0,0.1]", "medium_(0.1,0.3]", "high_(0.3,1]"])

    def test_overlap_keys(self):
        self.assertEqual(text_key("hola , amigo", True), text_key("hola, amigo", True))
        self.assertNotEqual(text_key("Hola", True), text_key("hola", True))

    def test_validation_gate(self):
        with self.assertRaises(ValueError):
            check_validation({"passed": False}, {})
        from src.lince_data import LINCE_REVISION
        metadata = {key: key for key in ["model", "revision", "threshold", "alignment", "max_length", "implementation_sha256", "versions"]}
        report = {"passed": True, "complete_split": True, "split": "validation",
                  "lince_revision": LINCE_REVISION, "model": metadata}
        check_validation(report, metadata)
        with self.assertRaises(ValueError):
            check_validation(report, {**metadata, "threshold": .5})


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import BertTokenizerFast
        from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "hola", "play", "##ing", "."]
        backend = Tokenizer(models.WordPiece({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]"))
        backend.normalizer = normalizers.BertNormalizer(lowercase=False)
        backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        backend.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
        tokenizer = BertTokenizerFast(tokenizer_object=backend, do_lower_case=False)
        class Model:
            def __call__(self, input_ids, **kwargs):
                logits = torch.full((*input_ids.shape, 9), -10.)
                for b in range(input_ids.shape[0]):
                    for t in range(input_ids.shape[1]):
                        # Deliberately disagree on the continuation of 'playing'.
                        label = 7 if int(input_ids[b, t]) in [6, 8] else 2
                        logits[b, t, label] = 10
                return SimpleNamespace(logits=logits)
        cls.identifier = LanguageIdentifier.__new__(LanguageIdentifier)
        cls.identifier.torch = torch
        cls.identifier.tokenizer = tokenizer
        cls.identifier.model = Model()
        cls.identifier.max_length = 6  # only four subwords per window
        cls.identifier.batch_size = 2
        cls.identifier.threshold = .8
        cls.identifier.id2label = EXPECTED_ID2LABEL

    def test_first_subword_and_window_alignment(self):
        words = ["hello", "playing", "hola", "hello", "hola", "playing", "hola"]
        results = self.identifier.predict_words_batch([words, [], ["hola"]])
        self.assertEqual([p.word for p in results[0]], words)
        self.assertEqual([p.label for p in results[0]], ["en", "en", "es", "en", "es", "en", "es"])
        self.assertEqual(results[1], [])
        self.assertEqual(results[2][0].label, "es")

    def test_unknown_is_retained(self):
        preds = self.identifier.predict_words_batch([["hello", "unrecognized", "hola"]])[0]
        self.assertEqual([p.label for p in preds], ["en", "unknown", "es"])
        self.assertEqual(preds[1].reason, "tokenizer_unknown")

    def test_raw_alignment(self):
        text = "hola. hello"
        result = self.identifier.predict(text)
        self.assertEqual([p.label for p in result], ["es", "other", "en"])
        self.assertTrue(all(text[p.start:p.end] == p.word for p in result))

    def test_invalid_words(self):
        with self.assertRaises(ValueError):
            self.identifier.predict_words_batch([[""]])

    def test_oversize_word_is_not_lost(self):
        result = self.identifier.predict_words_batch([["playinginginging", "hola"]])[0]
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].reason, "oversize_word")
        self.assertEqual(result[1].label, "es")


if __name__ == "__main__":
    unittest.main()
