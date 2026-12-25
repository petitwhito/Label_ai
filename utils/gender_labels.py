"""Shared gender label encoding/decoding for Gender_Scraping_Fail.py.

Training encodes 'm' as 0 and 'f' as 1, so the sigmoid output is
P(female). Decoding must use the same convention: a high probability
means 'female', not 'male'. Keeping both directions in one place
prevents the train/serve inversion that made every interactive
prediction in Gender_Scraping_Fail.py the opposite of the model's
output.
"""

MALE = 0
FEMALE = 1


def encode_gender(value):
    """Encode a scraped gender value ('m'/'f') as 0/1.

    Raises ValueError on anything else instead of silently mapping
    unknown values to FEMALE, as the old ``0 if x == 'm' else 1`` did.
    """
    if not isinstance(value, str):
        raise ValueError(f"unknown gender value: {value!r}")
    normalized = value.strip().lower()
    if normalized == "m":
        return MALE
    if normalized == "f":
        return FEMALE
    raise ValueError(f"unknown gender value: {value!r}")


def label_from_probability(proba):
    """Decode a sigmoid output (P(female), since 'f' is encoded as 1).

    The 0.5 boundary matches the evaluation path: torch.round(0.5)
    is 0, i.e. 'male', so only proba > 0.5 is 'female'.
    """
    return "female" if proba > 0.5 else "male"
