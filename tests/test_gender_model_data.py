"""Regression tests for Model/Gender_Model_Fail.py label handling.

Bugs covered (all in the original script):
1. Names with no token in the GloVe vocabulary were filtered out of
   name_indices, but labels were then zipped with the *filtered* list,
   so every label after the first dropped name landed on the wrong row.
2. 'F' is encoded as 1 (sigmoid = P(female)) yet predict_gender
   returned 'male' when proba >= 0.5: every answer was inverted.
3. Unknown labels silently became male (1.0 if label == 'F' else 0.0),
   including ' F' with a stray space.
4. calculate_precision counted per-class false negatives as false
   positives, so it returned per-class recall, not precision.

The script itself downloads GloVe, trains and reads stdin on import,
so the pure helpers are tested directly and the wiring is checked by
AST. Stdlib only:

    python3 -m unittest discover -s tests -v
"""

import ast
import os
import sys
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Model")
)

from gender_model_data import (  # noqa: E402
    align_indices_and_labels,
    encode_label,
    label_from_probability,
    precision_per_class,
)

SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Model",
    "Gender_Model_Fail.py",
)


class TestEncodeLabel(unittest.TestCase):
    def test_male_female(self):
        self.assertEqual(encode_label("M"), 0.0)
        self.assertEqual(encode_label("F"), 1.0)

    def test_whitespace_and_case(self):
        self.assertEqual(encode_label(" F "), 1.0)
        self.assertEqual(encode_label("m"), 0.0)

    def test_unknown_rejected(self):
        for bad in ("", "X", "unknown", None):
            with self.assertRaises(ValueError):
                encode_label(bad)


class TestAlignIndicesAndLabels(unittest.TestCase):
    def test_dropped_name_drops_its_label(self):
        # First name fully OOV: kept rows are M, F, M. The old
        # filter-then-zip produced [1.0, 0.0, 1.0] (3/3 wrong).
        kept, labels = align_indices_and_labels(
            [[], [10], [20], [30]], ["F", "M", "F", "M"]
        )
        self.assertEqual(kept, [[10], [20], [30]])
        self.assertEqual(labels, [0.0, 1.0, 0.0])

    def test_no_drop_keeps_everything(self):
        kept, labels = align_indices_and_labels([[1], [2]], ["M", "F"])
        self.assertEqual(kept, [[1], [2]])
        self.assertEqual(labels, [0.0, 1.0])

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            align_indices_and_labels([[1]], ["M", "F"])


class TestLabelFromProbability(unittest.TestCase):
    def test_high_proba_is_female(self):
        self.assertEqual(label_from_probability(0.9), "female")
        self.assertEqual(label_from_probability(0.1), "male")

    def test_threshold_matches_binary_predictions(self):
        self.assertEqual(label_from_probability(0.5), "female")


class TestPrecisionPerClass(unittest.TestCase):
    def test_precision_not_recall(self):
        # labels M,M,F ; preds M,F,F. Male precision 1/1, female 1/2.
        # The old counters returned the recalls: 1/2 and 1/1.
        male, female = precision_per_class([0, 1, 1], [0, 0, 1])
        self.assertEqual(male, 1.0)
        self.assertEqual(female, 0.5)

    def test_never_predicted_class_is_zero(self):
        male, female = precision_per_class([1, 1], [0, 1])
        self.assertEqual(male, 0.0)
        self.assertEqual(female, 0.5)


class TestScriptWiring(unittest.TestCase):
    """The script is not importable in tests; check its AST instead."""

    @classmethod
    def setUpClass(cls):
        with open(SCRIPT, encoding="utf-8") as fh:
            cls.source = fh.read()
        cls.tree = ast.parse(cls.source)

    def test_uses_helpers(self):
        for name in (
            "align_indices_and_labels",
            "label_from_probability",
            "precision_per_class",
        ):
            self.assertIn(name, self.source)

    def test_no_inverted_decode_left(self):
        self.assertNotIn("'male' if predictions.item() >= 0.5", self.source)

    def test_no_filter_then_zip_left(self):
        self.assertNotIn("zip(labels, name_indices)", self.source)


if __name__ == "__main__":
    unittest.main()
