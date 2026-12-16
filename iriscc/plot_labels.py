"""Plot labels and axis limits taken from the data, not from fixed years or kelvin ranges."""

from __future__ import annotations

import numpy as np
import pandas as pd


def year_span(dates) -> str:
    """First and last year of ``dates`` as ``"2003-2018"`` (``"2003"`` when they are the same)."""
    years = pd.to_datetime(np.asarray(dates).ravel()).year
    if len(years) == 0:
        msg = "year_span needs at least one date"
        raise ValueError(msg)
    first, last = int(years.min()), int(years.max())
    return str(first) if first == last else f"{first}-{last}"


def value_range(*arrays, pad_fraction: float = 0.02) -> tuple[float, float]:
    """(low, high) covering every finite value of ``arrays``, widened by ``pad_fraction`` of the span."""
    parts = [np.asarray(a, dtype=float).ravel() for a in arrays if a is not None]
    values = np.concatenate(parts) if parts else np.array([])
    values = values[np.isfinite(values)]
    if values.size == 0:
        msg = "value_range needs at least one finite value"
        raise ValueError(msg)
    low, high = float(values.min()), float(values.max())
    pad = (high - low) * pad_fraction or 1.0
    return low - pad, high + pad
