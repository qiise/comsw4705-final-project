import copy
from contextlib import contextmanager
from pathlib import Path
import unittest
import uuid

from src.switching_metrics import is_punctuation, punctuation_transparent_statistics
from src.create_frequency_subsets import (ROOT, build, candidate, deduplicate,
                                          duplicate_audit, frequency_group, read_tsv)


@contextmanager
def output_directory():
    # Normal inherited Windows ACLs; tempfile's private-directory ACL policy can
    # make its directories inaccessible to the managed workspace process.
    parent = (ROOT / "data/processed").resolve()
    path = parent / (".test_frequency_" + uuid.uuid4().hex)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        if path.resolve().parent != parent:
            raise ValueError("Test cleanup escaped output directory")
        for file in path.iterdir():
            file.unlink()
        path.rmdir()


def annotate(words, labels, scores=None):
    text, predictions = " ".join(words), []
    start = 0
    for word, label, score in zip(words, labels, scores or [.99] * len(words)):
        predictions.append(dict(word=word, label=label, confidence=score,
                                model_label=label, reason="model", start=start,
                                end=start + len(word)))
        start += len(word) + 1
    return text, predictions


def stats(words, labels, scores=None):
    return punctuation_transparent_statistics(*annotate(words, labels, scores), .8)


class PunctuationTransparentTests(unittest.TestCase):
    def test_commas_periods_and_multiple_punctuation(self):
        for punctuation in [[","], ["."], [",", ".", "!"], ["—", "…", "¿", "。"]]:
            with self.subTest(punctuation=punctuation):
                result = stats(["one", "two", *punctuation, "uno", "dos"],
                               ["en", "en", *(["other"] * len(punctuation)), "es", "es"])
                self.assertEqual(result["switch_count"], 1)
                self.assertEqual(result["eligible_boundary_count"], 3)
                self.assertEqual(result["spf"], 1 / 3)
                self.assertEqual(result["reliable_fraction"], 1)

    def test_attached_punctuation_and_apostrophes(self):
        result = stats(["hello,", "pero!", "don't", "d’accord"], ["en", "es", "en", "fw"])
        self.assertEqual(result["token_count"], 4)
        self.assertEqual(result["spf"], 1)

    def test_uncertain_words_interrupt(self):
        for label in ["unknown", "ambiguous", "mixed", "fw", "ne", "other"]:
            result = stats(["one", "two", "uncertain", "uno", "dos"], ["en", "en", label, "es", "es"])
            self.assertEqual(result["switch_count"], 0)
            self.assertEqual(result["eligible_boundary_count"], 2)
            self.assertEqual(result["spf"], 0)

    def test_mixed_punctuation_and_unknown(self):
        result = stats(["hello", ",", "hola", "zzz", "yes"], ["en", "other", "es", "unknown", "en"])
        self.assertEqual((result["switch_count"], result["eligible_boundary_count"], result["spf"]), (1, 1, 1))

    def test_low_confidence_breaks_adjacency(self):
        result = stats(["hello", "perhaps", "hola"], ["en", "en", "es"], [.99, .79, .99])
        self.assertIsNone(result["spf"])
        self.assertEqual(result["reliable_word_count"], 2)
        self.assertEqual(result["token_count"], 3)

    def test_monolingual(self):
        self.assertEqual(stats(["one", ",", "two"], ["en", "other", "en"])["spf"], 0)

    def test_empty_and_no_eligible_boundaries(self):
        for words, labels in [([], []), (["hola"], ["es"]), (["!"], ["other"]),
                              (["hello", "zzz", "hola"], ["en", "unknown", "es"])]:
            self.assertIsNone(stats(words, labels)["spf"])

    def test_special_text_is_not_removed(self):
        for word in ["https://example.org/a!", "#hola", "@ana", "😀", "👩‍💻", "<user>", "U.S.", "+", "<", "3.14"]:
            self.assertFalse(is_punctuation(word))
            result = stats(["hello", word, "hola"], ["en", "other", "es"])
            self.assertIsNone(result["spf"])
            self.assertEqual(result["token_count"], 3)

    def test_original_text_and_annotations_preserved(self):
        text, predictions = annotate(['"Hello,', "@Ána", "pero!", "😀"], ["en", "other", "es", "other"])
        before = copy.deepcopy(predictions)
        original = text
        punctuation_transparent_statistics(text, predictions, .8)
        self.assertEqual(predictions, before)
        self.assertEqual(text, original)
        with output_directory() as tmp:
            from src.create_frequency_subsets import write_tsv
            path = Path(tmp) / "roundtrip.tsv"
            rows = [{"EN": '  "Hello"\tthere\n!', "CS": text}]
            write_tsv(path, rows, ["EN", "CS"])
            self.assertEqual(read_tsv(path), rows)

    def test_missing_metadata_and_bad_offsets_stop(self):
        text, predictions = annotate(["hello", "hola"], ["en", "es"])
        for key in predictions[0]:
            bad = copy.deepcopy(predictions)
            del bad[0][key]
            with self.assertRaisesRegex(ValueError, key):
                punctuation_transparent_statistics(text, bad, .8)
        with self.assertRaises(ValueError):
            punctuation_transparent_statistics(text + " missing", predictions, .8)
        with self.assertRaises(ValueError):
            punctuation_transparent_statistics(text, predictions, None)
        bad = copy.deepcopy(predictions)
        bad[0]["start"] = 1
        with self.assertRaises(ValueError):
            punctuation_transparent_statistics(text, bad, .8)

    def test_frequency_endpoints(self):
        self.assertEqual([frequency_group(n) for n in [None, 0, .1, .10001, .3, .30001, 1]],
                         ["undefined", "zero", "low", "medium", "medium", "high", "high"])

    def test_normalized_deduplication_on_either_column(self):
        rows = [dict(train_row_id=0, EN="Hello  WORLD", CS="hola"),
                dict(train_row_id=1, EN="hello world", CS="buenas"),
                dict(train_row_id=2, EN="different", CS="ＨＯＬＡ")]
        unique = deduplicate(rows, 42)
        self.assertEqual(unique, deduplicate(rows, 42))
        self.assertTrue(all(n == 0 for col in duplicate_audit(unique).values() for n in col.values()))


@unittest.skipUnless((ROOT / "data/processed/train_switching_full_tokens.jsonl").is_file(), "full cache not present")
class CachedExportIntegrationTests(unittest.TestCase):
    def test_full_export_and_byte_reproducibility(self):
        with output_directory() as tmp:
            output = Path(tmp)
            report = build(output=output)
            first = {p.name: p.read_bytes() for p in output.iterdir()}
            second_report = build(output=output)
            self.assertEqual(report, second_report)
            self.assertEqual(first, {p.name: p.read_bytes() for p in output.iterdir()})
            self.assertEqual(report["training_rows"], 10703)
            self.assertTrue(report["validation"]["original_input_hashes_unchanged"])
            source = read_tsv(ROOT / "data/raw/train.tsv")
            metadata = read_tsv(output / "train_spf_subset_metadata.tsv")
            for group in ("low", "medium", "high", "random"):
                exported = read_tsv(output / f"train_{group}_spf.tsv")
                selected_meta = [r for r in metadata if r["dataset"] == group]
                self.assertEqual(len(exported), 250)
                for row, meta in zip(exported, selected_meta):
                    self.assertEqual(set(row), {"EN", "CS"})
                    self.assertEqual(row, source[int(meta["train_row_id"])])
                    if group != "random":
                        self.assertEqual(frequency_group(float(meta["spf"])), group)


if __name__ == "__main__":
    unittest.main()
