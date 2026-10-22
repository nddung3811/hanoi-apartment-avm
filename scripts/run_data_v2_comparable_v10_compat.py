"""Typed encoded equality bridge for the v10 runner's unchanged v6 algorithm."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse

from scripts import run_data_v2_comparable_v10 as runner


def _float_array(value: Any) -> np.ndarray:
    if sparse.issparse(value):
        value = value.toarray()
    return np.asarray(value, dtype=np.float64)


def same_encoded_numeric(left: Any, right: Any) -> bool:
    try:
        a, b = _float_array(left), _float_array(right)
    except (TypeError, ValueError):
        return False
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def run_candidate(**kwargs: Any) -> dict[str, Any]:
    runner._same_encoded = same_encoded_numeric
    return runner.run_candidate(**kwargs)
