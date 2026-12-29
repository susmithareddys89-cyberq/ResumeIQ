"""Text cleaning and normalization shared by extraction, matching, and similarity."""

from __future__ import annotations

import re
import unicodedata


def preprocess_text(text: str) -> str:
    """Normalize Unicode, case, punctuation, and whitespace.

    Punctuation that is part of skill names (+, #, ., &, /, -) is preserved so
    ``C++``, ``C#``, ``.NET``, ``Node.js``, and ``R&D`` remain distinguishable;
    all other punctuation becomes whitespace.
    """
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    for source, target in {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
    }.items():
        text = text.replace(source, target)

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s+#.&/\-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
