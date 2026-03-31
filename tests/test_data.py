"""
Tests for data loading and preprocessing pipeline.
"""

import os
import sys
import tempfile
import unittest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocessing import (
    normalize_romanian_diacritics,
    preprocess_token,
)
from src.data.dataset import (
    parse_cupt_file,
    _convert_mwe_to_bio,
    collect_training_mwes,
    LABEL_TO_ID,
    ID_TO_LABEL,
    MWE_TYPES,
)
from src.data.tokenization import align_predictions_to_words


class TestPreprocessing(unittest.TestCase):
    """Test Romanian diacritics normalization."""

    def test_cedilla_to_comma_below(self):
        """Test that cedilla forms are converted to comma-below."""
        # s-cedilla -> s-comma-below
        self.assertEqual(normalize_romanian_diacritics("ş"), "ș")
        self.assertEqual(normalize_romanian_diacritics("Ş"), "Ș")
        # t-cedilla -> t-comma-below
        self.assertEqual(normalize_romanian_diacritics("ţ"), "ț")
        self.assertEqual(normalize_romanian_diacritics("Ţ"), "Ț")

    def test_already_normalized(self):
        """Test that already normalized text is unchanged."""
        text = "și țara"
        self.assertEqual(normalize_romanian_diacritics(text), text)

    def test_mixed_diacritics(self):
        """Test text with mixed cedilla and comma-below forms."""
        text = "ş şi ș ţ ți"
        expected = "ș și ș ț ți"
        self.assertEqual(normalize_romanian_diacritics(text), expected)

    def test_preprocess_token(self):
        """Test token preprocessing."""
        self.assertEqual(preprocess_token("ţară", normalize_diacritics=True), "țară")
        self.assertEqual(preprocess_token("hello", normalize_diacritics=False), "hello")


class TestCuptParsing(unittest.TestCase):
    """Test PARSEME .cupt file parsing."""

    def setUp(self):
        """Create a temporary .cupt file for testing."""
        self.cupt_content = """# global.columns = ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC PARSEME:MWE
# source_sent_id = test_1
# text = El se gândește la viitor
1	El	el	PRON	_	_	3	nsubj	_	_	*
2	se	se	PRON	_	_	3	expl:pv	_	_	1:IRV
3	gândește	gândi	VERB	_	_	0	root	_	_	1
4	la	la	ADP	_	_	5	case	_	_	*
5	viitor	viitor	NOUN	_	_	3	obl	_	_	*

# source_sent_id = test_2
# text = A dat foc casei
1	A	avea	AUX	_	_	2	aux	_	_	*
2	dat	da	VERB	_	_	0	root	_	_	1:LVC.cause
3	foc	foc	NOUN	_	_	2	obj	_	_	1
4	casei	casă	NOUN	_	_	2	iobj	_	_	*

"""
        self.temp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".cupt", delete=False, encoding="utf-8"
        )
        self.temp_file.write(self.cupt_content)
        self.temp_file.close()

    def tearDown(self):
        os.unlink(self.temp_file.name)

    def test_parse_sentences(self):
        """Test that correct number of sentences are parsed."""
        sentences = parse_cupt_file(self.temp_file.name)
        self.assertEqual(len(sentences), 2)

    def test_parse_words(self):
        """Test that words are correctly extracted."""
        sentences = parse_cupt_file(self.temp_file.name)
        self.assertEqual(sentences[0]["words"], ["El", "se", "gândește", "la", "viitor"])
        self.assertEqual(sentences[1]["words"], ["A", "dat", "foc", "casei"])

    def test_parse_lemmas(self):
        """Test that lemmas are correctly extracted."""
        sentences = parse_cupt_file(self.temp_file.name)
        self.assertEqual(sentences[0]["lemmas"], ["el", "se", "gândi", "la", "viitor"])

    def test_bio_labels_irv(self):
        """Test BIO conversion for IRV (inherently reflexive verb)."""
        sentences = parse_cupt_file(self.temp_file.name)
        labels = sentences[0]["labels"]
        self.assertEqual(labels, ["O", "B-IRV", "I-IRV", "O", "O"])

    def test_bio_labels_lvc_cause(self):
        """Test BIO conversion for LVC.cause."""
        sentences = parse_cupt_file(self.temp_file.name)
        labels = sentences[1]["labels"]
        self.assertEqual(labels, ["O", "B-LVC.cause", "I-LVC.cause", "O"])

    def test_mwe_spans(self):
        """Test that MWE spans are correctly extracted."""
        sentences = parse_cupt_file(self.temp_file.name)

        # First sentence: IRV span at positions 1, 2
        spans = sentences[0]["mwe_spans"]
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["type"], "IRV")
        self.assertEqual(spans[0]["positions"], (1, 2))
        self.assertEqual(spans[0]["words"], ("se", "gândește"))

        # Second sentence: LVC.cause span at positions 1, 2
        spans = sentences[1]["mwe_spans"]
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["type"], "LVC.cause")
        self.assertEqual(spans[0]["positions"], (1, 2))

    def test_multiword_token_skip(self):
        """Test that multi-word token lines (e.g., 3-4) are skipped."""
        cupt = """# text = test
1	word1	lemma1	NOUN	_	_	0	root	_	_	*
2-3	word23	_	_	_	_	_	_	_	_	_
2	word2	lemma2	VERB	_	_	1	dep	_	_	*
3	word3	lemma3	DET	_	_	1	det	_	_	*

"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".cupt", delete=False, encoding="utf-8"
        ) as f:
            f.write(cupt)
            f.flush()

            sentences = parse_cupt_file(f.name)
            # Should have 3 words (skipping multi-word token line)
            self.assertEqual(len(sentences[0]["words"]), 3)

        os.unlink(f.name)


class TestCollectTrainingMWEs(unittest.TestCase):
    """Test training MWE vocabulary collection."""

    def test_collect_mwes(self):
        sentences = [
            {
                "words": ["se", "gândește"],
                "lemmas": ["se", "gândi"],
                "labels": ["B-IRV", "I-IRV"],
                "mwe_spans": [
                    {
                        "type": "IRV",
                        "positions": (0, 1),
                        "words": ("se", "gândește"),
                        "lemmas": ("se", "gândi"),
                    }
                ],
            }
        ]
        mwes = collect_training_mwes(sentences)
        # PARSEME standard: sorted lemma multiset, no type, case-sensitive
        self.assertIn(("gândi", "se"), mwes)
        self.assertEqual(len(mwes), 1)

    def test_collect_mwes_no_type(self):
        """Canonical form should NOT include MWE type (PARSEME standard)."""
        sentences = [
            {
                "words": ["da", "foc"],
                "lemmas": ["da", "foc"],
                "labels": ["B-LVC.cause", "I-LVC.cause"],
                "mwe_spans": [
                    {
                        "type": "LVC.cause",
                        "positions": (0, 1),
                        "words": ("da", "foc"),
                        "lemmas": ("da", "foc"),
                    }
                ],
            }
        ]
        mwes = collect_training_mwes(sentences)
        # Should be sorted tuple of lemmas without type
        self.assertIn(("da", "foc"), mwes)
        # Old format with type should NOT be present
        self.assertNotIn("LVC.cause:da foc", mwes)


class TestLabelScheme(unittest.TestCase):
    """Test label scheme consistency."""

    def test_all_mwe_types_have_bio_labels(self):
        """Every MWE type should have B- and I- labels."""
        for mwe_type in MWE_TYPES:
            self.assertIn(f"B-{mwe_type}", LABEL_TO_ID)
            self.assertIn(f"I-{mwe_type}", LABEL_TO_ID)

    def test_o_label_is_zero(self):
        """O label should map to index 0."""
        self.assertEqual(LABEL_TO_ID["O"], 0)

    def test_id_to_label_inverse(self):
        """ID_TO_LABEL should be the inverse of LABEL_TO_ID."""
        for label, idx in LABEL_TO_ID.items():
            self.assertEqual(ID_TO_LABEL[idx], label)


class TestAlignPredictions(unittest.TestCase):
    """Test prediction alignment from subwords to words."""

    def test_basic_alignment(self):
        predictions = [0, 1, 0, 0, 0]  # CLS, word1, word2, SEP, PAD
        word_ids = [None, 0, 1, None, None]
        id_to_label = {0: "O", 1: "B-VID"}

        result = align_predictions_to_words(predictions, word_ids, id_to_label)
        self.assertEqual(result, ["B-VID", "O"])

    def test_subword_alignment(self):
        """Only first subword of each word should be used."""
        predictions = [0, 1, 2, 0, 0, 0]  # CLS, word1-sub1, word1-sub2, word2, SEP, PAD
        word_ids = [None, 0, 0, 1, None, None]
        id_to_label = {0: "O", 1: "B-VID", 2: "I-VID"}

        result = align_predictions_to_words(predictions, word_ids, id_to_label)
        # Should take prediction of first subword for word 0 (B-VID)
        self.assertEqual(result, ["B-VID", "O"])


class TestMWEMetrics(unittest.TestCase):
    """Test PARSEME-style MWE evaluation metrics."""

    def setUp(self):
        from src.utils.metrics import compute_mwe_metrics
        self.compute = compute_mwe_metrics

    def test_perfect_prediction(self):
        """All predictions correct → F1 = 100%."""
        gold = [[{"type": "VID", "positions": (1, 2), "lemmas": ("fura", "somn")}]]
        pred = [[{"type": "VID", "positions": (1, 2)}]]
        sent = [{"words": ["El", "fură", "somnul"], "lemmas": ["el", "fura", "somn"]}]
        train = set()  # no training MWEs → everything unseen

        r = self.compute(pred, gold, sent, train)
        self.assertAlmostEqual(r["global_f1"], 100.0)
        self.assertAlmostEqual(r["unseen_f1"], 100.0)

    def test_unlabeled_matching(self):
        """Matching should be position-only (unlabeled), ignoring MWE type."""
        # Gold says VID, prediction says IRV — but same positions → should match
        gold = [[{"type": "VID", "positions": (1, 2), "lemmas": ("fura", "somn")}]]
        pred = [[{"type": "IRV", "positions": (1, 2)}]]
        sent = [{"words": ["El", "fură", "somnul"], "lemmas": ["el", "fura", "somn"]}]
        train = set()

        r = self.compute(pred, gold, sent, train)
        self.assertAlmostEqual(r["global_f1"], 100.0)

    def test_unseen_fp_only_counts_unseen_predictions(self):
        """
        Bug fix verification: unseen FP should only count predictions
        with unseen lemma patterns, not ALL wrong predictions.
        """
        # Gold: 1 seen MWE at (0,1), 1 unseen MWE at (3,4)
        gold = [[
            {"type": "VID", "positions": (0, 1), "lemmas": ("fura", "somn")},
            {"type": "IRV", "positions": (3, 4), "lemmas": ("se", "gândi")},
        ]]
        # Pred: wrong prediction at (5,6) with SEEN lemma pattern
        pred = [[
            {"type": "VID", "positions": (0, 1)},  # correct (seen)
            {"type": "VID", "positions": (5, 6)},  # wrong, but lemmas are seen
        ]]
        sent = [{"words": ["fură", "somnul", "și", "nu", "se", "gândește", "fură", "somnul"],
                 "lemmas": ["fura", "somn", "și", "nu", "se", "gândi", "fura", "somn"]}]
        train = {("fura", "somn")}  # "fura somn" is seen

        r = self.compute(pred, gold, sent, train)
        # Global: TP=1 (0,1 matches), FP=1 (5,6 wrong), FN=1 (3,4 missed)
        self.assertEqual(r["global_tp"], 1)
        self.assertEqual(r["global_fp"], 1)
        self.assertEqual(r["global_fn"], 1)
        # Unseen: gold unseen = {(3,4)}. Pred unseen = {} (5,6 has seen lemmas "fura","somn")
        # So unseen TP=0, FP=0, FN=1
        self.assertEqual(r["unseen_tp"], 0)
        self.assertEqual(r["unseen_fp"], 0)  # THIS is the key fix
        self.assertEqual(r["unseen_fn"], 1)

    def test_unseen_partition_filters_both(self):
        """Both gold and predictions should be filtered for unseen partition."""
        gold = [[
            {"type": "IRV", "positions": (0, 1), "lemmas": ("se", "gândi")},
        ]]
        pred = [[
            {"type": "IRV", "positions": (0, 1)},  # correct unseen match
            {"type": "VID", "positions": (3, 4)},  # wrong & unseen (new lemma combo)
        ]]
        sent = [{"words": ["se", "gândește", "la", "mare", "adâncă"],
                 "lemmas": ["se", "gândi", "la", "mare", "adânc"]}]
        train = set()

        r = self.compute(pred, gold, sent, train)
        # Unseen: pred_unseen={(0,1),(3,4)}, gold_unseen={(0,1)}
        # TP=1, FP=1, FN=0
        self.assertEqual(r["unseen_tp"], 1)
        self.assertEqual(r["unseen_fp"], 1)
        self.assertEqual(r["unseen_fn"], 0)

    def test_canonical_form_is_sorted_multiset(self):
        """Canonical form should be sorted multiset (order-independent)."""
        # Same lemmas in different order → same canonical form
        gold = [[{"type": "VID", "positions": (0, 1), "lemmas": ("somn", "fura")}]]
        pred = [[{"type": "VID", "positions": (0, 1)}]]
        sent = [{"words": ["somnul", "fură"], "lemmas": ["somn", "fura"]}]
        train = {("fura", "somn")}  # sorted form matches

        r = self.compute(pred, gold, sent, train)
        # The gold MWE should be classified as SEEN
        self.assertEqual(r["unseen_fn"], 0)
        self.assertEqual(r["unseen_tp"], 0)

    def test_no_predictions(self):
        """No predictions → precision undefined (0), recall 0."""
        gold = [[{"type": "VID", "positions": (1, 2), "lemmas": ("fura", "somn")}]]
        pred = [[]]
        sent = [{"words": ["El", "fură", "somnul"], "lemmas": ["el", "fura", "somn"]}]
        train = set()

        r = self.compute(pred, gold, sent, train)
        self.assertAlmostEqual(r["global_recall"], 0.0)
        self.assertAlmostEqual(r["global_f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
