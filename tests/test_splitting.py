"""Alignment tests for utils.splitting.split_tokenized (stdlib only).

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.splitting import split_tokenized


def marker_data(n):
    """Rows whose id, mask and label all carry the same marker value."""
    input_ids = [[i, i] for i in range(n)]
    attention_masks = [[i, i] for i in range(n)]
    labels = list(range(n))
    return input_ids, attention_masks, labels


class FakeTensor:
    """Minimal stand-in for a torch tensor: indexable by a list of rows."""

    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, indices):
        return FakeTensor([self.rows[i] for i in indices])


class SplitTokenizedTest(unittest.TestCase):
    def assert_aligned(self, inputs, masks, labels):
        for ids_row, mask_row, label in zip(inputs, masks, labels):
            self.assertEqual(ids_row, mask_row)
            self.assertEqual(ids_row[0], label)

    def test_masks_stay_aligned_with_inputs_and_labels(self):
        # Regression test: the old code shuffled input_ids/labels with
        # train_test_split but sliced attention_masks sequentially, so
        # almost every sequence got another example's mask.
        splits = split_tokenized(*marker_data(1024), test_size=0.2,
                                 random_state=42)
        (train_inputs, validation_inputs, train_masks, validation_masks,
         train_labels, validation_labels) = splits
        self.assertEqual(len(train_inputs), 819)
        self.assertEqual(len(validation_inputs), 205)
        self.assert_aligned(train_inputs, train_masks, train_labels)
        self.assert_aligned(validation_inputs, validation_masks,
                            validation_labels)

    def test_split_is_a_partition(self):
        splits = split_tokenized(*marker_data(100), test_size=0.2,
                                 random_state=42)
        train_labels, validation_labels = splits[4], splits[5]
        self.assertEqual(sorted(train_labels + validation_labels),
                         list(range(100)))
        self.assertTrue(set(train_labels).isdisjoint(validation_labels))

    def test_same_seed_same_split(self):
        first = split_tokenized(*marker_data(50), random_state=7)
        second = split_tokenized(*marker_data(50), random_state=7)
        self.assertEqual(first, second)

    def test_int_test_size(self):
        splits = split_tokenized(*marker_data(10), test_size=3)
        self.assertEqual(len(splits[1]), 3)
        self.assertEqual(len(splits[0]), 7)

    def test_tensor_like_inputs_stay_tensor_like(self):
        input_ids, attention_masks, labels = marker_data(20)
        splits = split_tokenized(FakeTensor(input_ids),
                                 FakeTensor(attention_masks),
                                 FakeTensor(labels), test_size=0.25)
        for part in splits:
            self.assertIsInstance(part, FakeTensor)
        self.assert_aligned(splits[0].rows, splits[2].rows, splits[4].rows)
        self.assert_aligned(splits[1].rows, splits[3].rows, splits[5].rows)

    def test_mismatched_lengths_rejected(self):
        input_ids, attention_masks, labels = marker_data(10)
        with self.assertRaises(ValueError):
            split_tokenized(input_ids, attention_masks[:-1], labels)

    def test_invalid_test_size_rejected(self):
        data = marker_data(10)
        for bad in (0.0, 1.0, 0, 10, -1, "0.2"):
            with self.assertRaises(ValueError, msg=f"test_size={bad!r}"):
                split_tokenized(*data, test_size=bad)


if __name__ == "__main__":
    unittest.main()
