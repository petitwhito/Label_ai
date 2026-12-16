"""Train/validation splitting that keeps tokenized rows aligned.

``input_ids``, ``attention_masks`` and ``labels`` describe the same examples
row by row, so they must be shuffled with one shared permutation. Splitting
only some of them and slicing the rest sequentially pairs each sequence with
another example's attention mask.
"""

import math
import random


def _take(data, indices):
    """Select ``indices`` from a list, NumPy array or torch tensor alike."""
    try:
        return data[indices]
    except (TypeError, IndexError, KeyError):
        return [data[index] for index in indices]


def split_tokenized(input_ids, attention_masks, labels, test_size=0.2,
                    random_state=42):
    """Split tokenized examples into train/validation sets, masks included.

    Args:
        input_ids: Token ids, one row per example.
        attention_masks: Attention mask for the example at the same row.
        labels: Label for the example at the same row.
        test_size: Fraction (float in ``(0, 1)``) or count (int) of examples
            assigned to validation. A fraction is rounded up, like
            scikit-learn's ``train_test_split``.
        random_state: Seed making the shuffle reproducible.

    Returns:
        ``(train_inputs, validation_inputs, train_masks, validation_masks,
        train_labels, validation_labels)``, each in the same container type
        as its input (lists stay lists, tensors stay tensors).

    Raises:
        ValueError: If the three inputs have different lengths, hold fewer
            than two examples, or ``test_size`` leaves an empty split.
    """
    lengths = (len(input_ids), len(attention_masks), len(labels))
    if len(set(lengths)) != 1:
        raise ValueError(
            "input_ids, attention_masks and labels must have the same "
            f"length, got {lengths}"
        )
    n_samples = lengths[0]
    if n_samples < 2:
        raise ValueError("need at least 2 examples to split")

    if isinstance(test_size, float):
        if not 0.0 < test_size < 1.0:
            raise ValueError(
                f"float test_size must be in (0, 1), got {test_size}")
        n_validation = math.ceil(n_samples * test_size)
    elif isinstance(test_size, int) and not isinstance(test_size, bool):
        n_validation = test_size
    else:
        raise ValueError(
            f"test_size must be a float fraction or an int count, "
            f"got {test_size!r}")
    if not 1 <= n_validation < n_samples:
        raise ValueError(
            f"test_size={test_size!r} leaves an empty split for "
            f"{n_samples} examples")

    indices = list(range(n_samples))
    random.Random(random_state).shuffle(indices)
    validation_indices = indices[:n_validation]
    train_indices = indices[n_validation:]

    return (
        _take(input_ids, train_indices),
        _take(input_ids, validation_indices),
        _take(attention_masks, train_indices),
        _take(attention_masks, validation_indices),
        _take(labels, train_indices),
        _take(labels, validation_indices),
    )
