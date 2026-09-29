"""Search-key normalization for Vietnamese administrative names.

The key is for candidate search only and must never replace source spelling.
"""

from __future__ import annotations

import re
import unicodedata


def normalize_admin_name(name: str) -> str:
    """Make a province-neutral, accent-insensitive administrative search key."""

    folded = unicodedata.normalize("NFD", name.casefold().replace("đ", "d"))
    ascii_text = "".join(char for char in folded if not unicodedata.combining(char))
    tokens = re.sub(r"[^a-z0-9]+", " ", ascii_text).split()
    if tokens[:2] == ["thanh", "pho"] or tokens[:2] == ["thi", "tran"]:
        tokens = tokens[2:]
    elif tokens and tokens[0] in {"phuong", "xa", "quan", "huyen"}:
        tokens = tokens[1:]
    return " ".join(tokens)
