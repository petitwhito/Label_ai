"""Shared name normalization / features for Real_Gender.py.

Training lowercases names before computing features, so prediction must
apply the exact same normalization; keeping both in one place prevents
train/serve skew (e.g. count_vowels("Anna") == 1 vs count_vowels("anna") == 2).
"""


def normalize_name(name):
    return name.strip().lower()


def count_vowels(name):
    """Count vowels of an already-normalized (lowercase) name."""
    vowels = 'aeiou'
    return sum(1 for char in name if char in vowels)
