"""Conservative, target-free apartment normalization and bounded imputation."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def plain(value):
    text = unicodedata.normalize("NFD", str(value or "").lower().replace("đ", "d"))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def normalize_attribute(field, value):
    """Unknown stays missing; floor ranges never become exact numeric floors."""
    t = plain(value).strip(" .")
    if not t or t in {"none", "unknown"}:
        return None
    if field == "listing_floor":
        if re.fullmatch(r"(?:tang\s*)?\d{1,2}", t):
            n = int(re.search(r"\d+", t)[0])
            return f"exact_{n}" if 1 <= n <= 90 else None
        if re.fullmatch(r"(?:tang\s*)?\d{1,2}\s*[-–]\s*\d{1,2}", t):
            return "range_" + re.sub(r"\s+", "", t.replace("tang", ""))
        return {
            "cao": "high_unspecified",
            "tang cao": "high_unspecified",
            "trung": "middle_unspecified",
            "thap": "low_unspecified",
            "tang thap": "low_unspecified",
            "lung": "mezzanine",
            "tang lung": "mezzanine",
            "ham": "basement",
            "penthouse": "penthouse",
        }.get(t)
    if field == "listing_furniture":
        if any(
            s in t
            for s in ("khong noi that", "chua noi that", "nha tho", "ban giao tho")
        ):
            return "unfurnished"
        if "co ban" in t:
            return "basic"
        if any(s in t for s in ("day du", "full")):
            return "fully_furnished"
        if t in {"co noi that", "noi that", "noi that cao cap"}:
            return "furnished_unspecified"
        return None
    if field in {"listing_house_orientation", "listing_balcony_orientation"}:
        return (
            t.upper()
            if t.upper() in {"N", "NE", "E", "SE", "S", "SW", "W", "NW"}
            else None
        )
    if field == "area_basis":
        return (
            "net"
            if t in {"thong thuy", "net"}
            else "gross"
            if t in {"tim tuong", "gross"}
            else None
        )
    return None


def recover_rooms(text, field):
    """Only a unique explicit room count in the permitted unit evidence."""
    suffix = (
        r"(?:pn\b|phong ngu\b)"
        if field == "bedrooms"
        else r"(?:wc\b|phong tam\b|ve sinh\b)"
    )
    values = {
        int(x) for x in re.findall(r"(?<![\d.,])([0-8])\s*" + suffix, plain(text))
    }
    return (
        next(iter(values))
        if len(values) == 1 and (field == "bedrooms" or 0 not in values)
        else None
    )


def floor_from_unit_text(text):
    """Preserve categorical floor precision; reject building-total contexts."""
    t = plain(text)
    candidates = set()
    pattern = (
        r"\btang\s*:?\s*(\d{1,2}\s*[-–]\s*\d{1,2}|\d{1,2}|cao|trung|thap|lung|ham)\b"
    )
    for match in re.finditer(pattern, t):
        prefix = t[max(0, match.start() - 45) : match.start()]
        if re.search(r"(?:toa nha|tong so|quy mo|xay dung|chieu cao|so)\s*$", prefix):
            continue
        if re.search(
            r"(?:toa nha|toa|building|tong so tang)\b[^.;,]{0,35}$", prefix
        ) and not re.search(r"\bcan(?: ho)?\b[^.;,]*$", prefix):
            continue
        v = normalize_attribute("listing_floor", match[1])
        if v is not None:
            candidates.add(v)
    if "penthouse" in t and not candidates:
        return "penthouse"
    return next(iter(candidates)) if len(candidates) == 1 else None


class GroupRoomImputer(BaseEstimator, TransformerMixin):
    """Fit-only cluster-deduplicated modes; no target/reference features read.

    Preset hierarchy: city/district/20m2 band (>=20 clusters), city/band
    (>=30), band (>=50), global mode. Missing indicators remain downstream.
    """

    def __init__(self, logical_order):
        self.logical_order = logical_order

    def _keys(self, row):
        names = list(self.logical_order)
        area = float(np.exp(float(row[names.index("area_log")])))
        city, district = (str(row[names.index(f)]) for f in ("city", "district"))
        band = int(area // 20)
        return [(city, district, band), (city, band), (band,), ()]

    def fit(self, X, y=None, *, cluster_ids=None):
        a = np.asarray(X, dtype=object)
        if cluster_ids is None:
            raise ValueError("cluster_ids_required_for_group_imputation")
        self.modes_ = {}
        for name in ("bedrooms", "bathrooms"):
            j = list(self.logical_order).index(name)
            buckets = defaultdict(dict)
            for row, cluster in zip(a, cluster_ids, strict=True):
                v = float(row[j])
                if np.isfinite(v) and v.is_integer() and 0 <= v <= 8:
                    for key in self._keys(row):
                        buckets[key].setdefault(str(cluster), int(v))
            for key, values in buckets.items():
                minimum = {3: 20, 2: 30, 1: 50, 0: 1}[len(key)]
                if len(values) >= minimum:
                    counts = Counter(values.values())
                    self.modes_[(name, key)] = min(
                        counts, key=lambda v: (-counts[v], v)
                    )
        return self

    def transform(self, X):
        a = np.asarray(X, dtype=object).copy()
        original_missing = np.asarray(
            [
                [
                    not np.isfinite(float(row[list(self.logical_order).index(name)]))
                    for name in ("bedrooms", "bathrooms")
                ]
                for row in a
            ],
            dtype=float,
        )
        for row in a:
            for name in ("bedrooms", "bathrooms"):
                j = list(self.logical_order).index(name)
                if not np.isfinite(float(row[j])):
                    row[j] = next(
                        (
                            self.modes_[(name, key)]
                            for key in self._keys(row)
                            if (name, key) in self.modes_
                        ),
                        np.nan,
                    )
        return np.column_stack((a, original_missing))
