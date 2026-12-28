"""Regression tests for utils/modify_csv.py (qualification encoding).

The script reads ../dataset/job_descriptions.csv and writes the updated
CSV at import time, so it cannot be imported in a test. Instead, the
real ``replace_qualification`` function is extracted from the file with
``ast`` and executed on its own (stdlib only, no pandas needed):

    python3 -m unittest discover -s tests -v

Covered regressions: a missing qualification (empty string, or the NaN
pandas produces for an empty cell) crashed the conversion with
IndexError/TypeError, and values with surrounding whitespace or lower
case (" bachelor", "master") silently fell through to 0, which
Job_Description_Improved_AI.csv.py decodes as "PHD degree".
"""

import ast
import math
import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODIFY_CSV = os.path.join(REPO_ROOT, "utils", "modify_csv.py")


def load_replace_qualification():
    with open(MODIFY_CSV, encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "replace_qualification":
            namespace = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]), MODIFY_CSV, "exec"), namespace)
            return namespace["replace_qualification"]
    raise AssertionError("replace_qualification not found in utils/modify_csv.py")


replace_qualification = load_replace_qualification()


class TestReplaceQualification(unittest.TestCase):
    def test_known_degrees_unchanged(self):
        self.assertEqual(replace_qualification("Bachelor's degree"), 1)
        self.assertEqual(replace_qualification("BSc"), 1)
        self.assertEqual(replace_qualification("Master's degree"), 2)
        self.assertEqual(replace_qualification("MBA"), 2)
        self.assertEqual(replace_qualification("PhD"), 0)
        self.assertEqual(replace_qualification("Doctorate"), 0)

    def test_case_and_whitespace_do_not_become_phd(self):
        # Used to return 0 ("PHD degree" downstream) for all of these.
        self.assertEqual(replace_qualification("bachelor's degree"), 1)
        self.assertEqual(replace_qualification(" master"), 2)
        self.assertEqual(replace_qualification("  Bachelor  "), 1)
        self.assertEqual(replace_qualification("\tMSc"), 2)

    def test_missing_qualification_raises_instead_of_crashing_or_mislabelling(self):
        # Empty cell in the CSV -> NaN (float) once read by pandas;
        # "" and whitespace-only used to raise IndexError / return 0.
        for missing in ("", "   ", math.nan, None):
            with self.subTest(missing=missing):
                with self.assertRaises(ValueError):
                    replace_qualification(missing)

    def test_non_string_raises_value_error(self):
        with self.assertRaises(ValueError):
            replace_qualification(1)


if __name__ == "__main__":
    unittest.main()
