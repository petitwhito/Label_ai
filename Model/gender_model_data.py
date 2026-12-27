"""Pure helpers for Gender_Model_Fail.py (stdlib only, unit-testable).

The training script downloads GloVe, trains and reads stdin on import,
so the label logic lives here where it can be tested without torch.

Encoding convention, shared by training and prediction:
'M' -> 0, 'F' -> 1, so the sigmoid output is P(female).
"""


def encode_label(label):
    """Encode a dataset gender label: 'M' -> 0.0, 'F' -> 1.0.

    Raises ValueError on anything else instead of silently mapping
    unknown values (or ' F' with a stray space) to male.
    """
    normalized = str(label).strip().upper()
    if normalized == "M":
        return 0.0
    if normalized == "F":
        return 1.0
    raise ValueError(f"unknown gender label: {label!r} (expected 'M' or 'F')")


def align_indices_and_labels(name_indices, labels):
    """Drop empty (fully out-of-vocabulary) names WITH their labels.

    Returns (kept_indices, encoded_labels) paired row by row. Filtering
    the indices first and only then zipping with the full label list
    shifts every label after the first dropped name onto the wrong row.
    """
    if len(name_indices) != len(labels):
        raise ValueError(
            f"name_indices ({len(name_indices)}) and labels ({len(labels)}) "
            "must have the same length before filtering"
        )
    kept_indices = []
    encoded_labels = []
    for indices, label in zip(name_indices, labels):
        if indices:
            kept_indices.append(list(indices))
            encoded_labels.append(encode_label(label))
    return kept_indices, encoded_labels


def label_from_probability(proba):
    """Decode P(female): 'female' at or above 0.5, else 'male'.

    The >= threshold matches the binary predictions used for precision
    in the training script.
    """
    return "female" if proba >= 0.5 else "male"


def precision_per_class(binary_predictions, labels):
    """Return (male_precision, female_precision) for 0/1 predictions.

    Precision of a class is TP / (TP + FP) where FP counts rows
    *predicted* as that class but belonging to the other one. Counting
    rows of the class predicted as the other class instead gives the
    per-class recall, not precision. A class that is never predicted
    gets precision 0.0.
    """
    if len(binary_predictions) != len(labels):
        raise ValueError("binary_predictions and labels must have the same length")
    precisions = []
    for target in (0, 1):  # male, then female
        predicted_as_target = [
            label for pred, label in zip(binary_predictions, labels) if pred == target
        ]
        if not predicted_as_target:
            precisions.append(0.0)
        else:
            true_positives = sum(1 for label in predicted_as_target if label == target)
            precisions.append(true_positives / len(predicted_as_target))
    return precisions[0], precisions[1]
