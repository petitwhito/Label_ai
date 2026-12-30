"""Regression tests for Gender_Basic.py / Gender_Basic_Upgrade.py.

Both scripts encoded training labels with ``0 if x == 'M' else 1``, so
'm', 'unknown' and '' all silently became Female (1) and a NaN label
crashed on ``x.strip()``; both also classified an empty / fully unknown
name from an all-zero CountVectorizer row (biases only). The scripts
train and read stdin on import, so the pure helpers in
``utils/gender_basic.py`` are tested directly and the wiring of both
scripts is checked by AST. Stdlib only (no torch/sklearn needed):

    python3 -m unittest discover -s tests -v
"""

import ast
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.gender_basic import (
    encode_gender_label,
    ensure_known_ngrams,
    normalize_name,
)

SCRIPTS = ["Gender_Basic.py", "Gender_Basic_Upgrade.py"]


class FakeSparseRow:
    """Stand-in for a scipy sparse row: only ``nnz`` is read."""

    def __init__(self, nnz):
        self.nnz = nnz


class EncodeGenderLabelTest(unittest.TestCase):
    def test_male_is_zero_female_is_one(self):
        self.assertEqual(encode_gender_label("M"), 0)
        self.assertEqual(encode_gender_label("F"), 1)

    def test_case_and_whitespace_do_not_flip_the_label(self):
        # Old code: 'm' -> 1 (Female).
        self.assertEqual(encode_gender_label("m"), 0)
        self.assertEqual(encode_gender_label(" f "), 1)

    def test_unknown_or_missing_label_raises_instead_of_becoming_female(self):
        # Old code: 'unknown', '' and 'masc' -> 1; NaN crashed on strip().
        for bad in ["unknown", "", "masc", "  ", float("nan"), None]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                encode_gender_label(bad)


class NormalizeNameTest(unittest.TestCase):
    def test_strips_and_lowers_like_training(self):
        self.assertEqual(normalize_name("  Alice "), "alice")

    def test_empty_name_raises(self):
        for bad in ["", "   ", None]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                normalize_name(bad)


class EnsureKnownNgramsTest(unittest.TestCase):
    def test_all_zero_row_raises(self):
        with self.assertRaises(ValueError):
            ensure_known_ngrams("123", FakeSparseRow(nnz=0))

    def test_nonempty_row_passes_through(self):
        row = FakeSparseRow(nnz=3)
        self.assertIs(ensure_known_ngrams("alice", row), row)


class WiringTest(unittest.TestCase):
    """Both scripts must use the helpers, not the old inline logic."""

    def _source(self, script):
        with open(os.path.join(ROOT, script), encoding="utf-8") as handle:
            return handle.read()

    def test_both_scripts_encode_labels_with_helper(self):
        for script in SCRIPTS:
            src = self._source(script)
            self.assertIn("apply(encode_gender_label)", src, script)
            self.assertNotIn("0 if x == 'M' else 1", src, script)

    def test_both_scripts_guard_prediction_input(self):
        for script in SCRIPTS:
            src = self._source(script)
            tree = ast.parse(src)
            predict = next(
                node for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "predict_gender"
            )
            called = {
                node.func.id
                for node in ast.walk(predict)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            }
            self.assertIn("normalize_name", called, script)
            self.assertIn("ensure_known_ngrams", called, script)


if __name__ == "__main__":
    unittest.main()
