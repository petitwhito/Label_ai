"""Shared label encoding / input checks for Gender_Basic*.py.

Both scripts used to encode the training labels with
``0 if x == 'M' else 1``: every value that was not exactly ``'M'``
(lowercase ``'m'``, ``'unknown'``, an empty cell, ...) silently became
Female (1), and a missing value (NaN from pandas) crashed on
``x.strip()``. They also fed the network an all-zero CountVectorizer
row for an empty name or a name with no known character n-gram, so the
answer came from the biases alone, with no signal that the input
carried no information. Keeping the checks here makes them testable
without torch / sklearn (the scripts train and read stdin on import).
"""


def encode_gender_label(value):
    """'M' -> 0, 'F' -> 1 (sigmoid output is P(female)).

    Case and surrounding whitespace are ignored; anything else raises
    ValueError instead of silently becoming Female.
    """
    if not isinstance(value, str):
        raise ValueError(f"missing or non-string gender label: {value!r}")
    normalized = value.strip().upper()
    if normalized == "M":
        return 0
    if normalized == "F":
        return 1
    raise ValueError(f"unknown gender label: {value!r} (expected 'M' or 'F')")


def normalize_name(name):
    """Same normalization as training (strip + lower), rejecting empty."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"empty name: {name!r}")
    return name.strip().lower()


def ensure_known_ngrams(name, name_vec):
    """Reject an all-zero vectorizer row (no known character n-gram).

    ``name_vec`` is the sparse row returned by
    ``CountVectorizer.transform``; ``nnz`` counts its non-zero entries.
    """
    if getattr(name_vec, "nnz", None) == 0:
        raise ValueError(
            f"no known character n-gram in {name!r}: "
            "the model would only see an all-zero vector"
        )
    return name_vec
