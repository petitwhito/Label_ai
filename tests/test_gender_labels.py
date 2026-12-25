"""Regression tests for the inverted prediction in Gender_Scraping_Fail.py.

Training encodes 'm' as 0 and 'f' as 1, so the sigmoid output is
P(female); the old predict_gender returned 'male' when proba >= 0.5,
inverting every interactive prediction. The script itself scrapes,
trains and reads stdin on import, so the pure helpers are tested
directly and the wiring is checked by AST. Stdlib only:

    python3 -m unittest discover -s tests -v
"""

import ast
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.gender_labels import encode_gender, label_from_probability

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class EncodeGenderTest(unittest.TestCase):
    def test_male_is_zero_female_is_one(self):
        self.assertEqual(encode_gender("m"), 0)
        self.assertEqual(encode_gender("f"), 1)

    def test_strips_and_lowers(self):
        self.assertEqual(encode_gender(" M "), 0)
        self.assertEqual(encode_gender("F"), 1)

    def test_unknown_value_raises_instead_of_becoming_female(self):
        # Old code: 0 if x == 'm' else 1 -> 'x', '' and 'masc' all
        # silently became FEMALE (1) in the training labels.
        for bad in ["x", "", "masc", "fem", None, 1]:
            with self.assertRaises(ValueError):
                encode_gender(bad)


class LabelFromProbabilityTest(unittest.TestCase):
    def test_high_probability_is_female(self):
        # Regression: the old mapping returned 'male' here.
        self.assertEqual(label_from_probability(0.9), "female")
        self.assertEqual(label_from_probability(1.0), "female")

    def test_low_probability_is_male(self):
        self.assertEqual(label_from_probability(0.1), "male")
        self.assertEqual(label_from_probability(0.0), "male")

    def test_boundary_matches_torch_round_evaluation(self):
        # Evaluation uses torch.round(output): round(0.5) == 0 == male.
        self.assertEqual(label_from_probability(0.5), "male")

    def test_round_trip_with_encoding(self):
        for value, label in [("m", "male"), ("f", "female")]:
            proba = float(encode_gender(value))  # perfect model output
            self.assertEqual(label_from_probability(proba), label)


class WiringTest(unittest.TestCase):
    def _tree(self):
        with open(os.path.join(ROOT, "Gender_Scraping_Fail.py")) as f:
            return ast.parse(f.read())

    def _called_names(self, node):
        return {n.func.id for n in ast.walk(node)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}

    def test_predict_gender_uses_shared_decoder(self):
        tree = self._tree()
        predict = next(n for n in tree.body
                       if isinstance(n, ast.FunctionDef)
                       and n.name == "predict_gender")
        self.assertIn("label_from_probability", self._called_names(predict))

    def test_training_labels_use_shared_encoder(self):
        # Passed to data['Gender'].apply(...), so look for the name
        # reference rather than a direct call.
        names = {n.id for n in ast.walk(self._tree())
                 if isinstance(n, ast.Name)}
        self.assertIn("encode_gender", names)


if __name__ == "__main__":
    unittest.main()
