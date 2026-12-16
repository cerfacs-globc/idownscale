"""Check that predictor and target maps of phase-1 samples share one orientation.

A phase-1 sample ``sample_YYYYMMDD.npz`` holds ``x`` (channels, lat, lon) and ``y``
(1, lat, lon). If the predictor channel is stored north-up while the target is
south-up (or the reverse), a network can still be trained on the pair but cannot
learn a meaningful mapping. This module detects that situation from the data
themselves, using time-mean maps over a sparse subset of the samples.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

ORIENTATIONS = {
    "identity": lambda a: a,
    "flipud": np.flipud,
    "fliplr": np.fliplr,
    "rot180": lambda a: np.flipud(np.fliplr(a)),
}


class SampleAlignmentError(RuntimeError):
    """Raised when predictor and target maps are not spatially aligned."""


def _map_correlation(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 30:
        return float("nan")
    a, b = a[mask], b[mask]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def check_sample_alignment(
    sample_dir: str | Path,
    *,
    x_channel: int = 1,
    target_dir: str | Path | None = None,
    n_samples: int = 60,
    max_side: int = 256,
    min_corr: float = 0.5,
    margin: float = 0.1,
    raise_on_failure: bool = False,
) -> dict:
    """Correlate the time-mean predictor and target maps under four orientations.

    Args:
        sample_dir: directory holding ``sample_*.npz`` files.
        x_channel: index of the predictor channel compared with the target
            (channel 0 is elevation in the standard layout, channel 1 the variable).
        target_dir: optional directory whose samples provide ``y`` (matched by file name). Use it to
            check test inputs, which carry no target, against the phase-1 target of the same dates.
        n_samples: number of samples, evenly spread over the record, to average.
        max_side: spatial subsampling so that the largest side stays near this value.
        min_corr: smallest acceptable correlation for the identity orientation.
        margin: a flipped orientation must not beat the identity by more than this.
        raise_on_failure: raise :class:`SampleAlignmentError` instead of returning ``ok=False``.

    Returns
    -------
        dict with ``ok``, ``correlations`` (per orientation), ``best``, ``n_samples`` and ``message``.
    """
    files = sorted(Path(sample_dir).glob("sample_*.npz"))
    if not files:
        message = f"No sample_*.npz files found in {sample_dir}"
        raise FileNotFoundError(message)
    picks = np.unique(np.linspace(0, len(files) - 1, min(n_samples, len(files))).round().astype(int))

    if target_dir is not None:
        target_dir = Path(target_dir)
        picks = np.array([k for k in picks if (target_dir / files[k].name).exists()], dtype=int)
        if picks.size == 0:
            message = f"No sample of {sample_dir} has a same-name sample in {target_dir}"
            raise FileNotFoundError(message)

    xs, ys = [], []
    stride = 1
    for i, k in enumerate(picks):
        with np.load(files[k], allow_pickle=True) as data:
            x = data["x"]
            y = data["y"] if target_dir is None else None
        if y is None:
            with np.load(target_dir / files[k].name, allow_pickle=True) as data:
                y = data["y"]
        if i == 0:
            stride = max(1, math.ceil(max(y.shape[-2:]) / max_side))
        xs.append(np.asarray(x[x_channel], dtype="float32")[::stride, ::stride])
        ys.append(np.asarray(y[0], dtype="float32")[::stride, ::stride])
    # Cells that are NaN in every sample (masked outside the footprint) give NaN here by design.
    # np.nanmean reports them with a Python warning, which np.errstate does not cover.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        x_mean = np.nanmean(np.stack(xs), axis=0)
        y_mean = np.nanmean(np.stack(ys), axis=0)

    correlations = {name: _map_correlation(fn(x_mean), y_mean) for name, fn in ORIENTATIONS.items()}
    finite = {k: v for k, v in correlations.items() if np.isfinite(v)}
    best = max(finite, key=finite.get) if finite else None
    identity = correlations["identity"]

    ok = bool(np.isfinite(identity) and identity >= min_corr
              and all(v <= identity + margin for k, v in finite.items() if k != "identity"))
    if ok:
        message = f"Predictor and target are aligned (identity correlation {identity:.3f})."
    elif best not in (None, "identity"):
        message = (
            f"Predictor channel {x_channel} looks '{best}'-transformed relative to the target "
            f"(correlation {finite[best]:.3f} vs {identity:.3f} as stored). Check latitude ordering."
        )
    else:
        message = f"Predictor and target maps are weakly correlated (identity correlation {identity:.3f})."
    if not ok and raise_on_failure:
        raise SampleAlignmentError(message)
    return {"ok": ok, "correlations": correlations, "best": best, "n_samples": len(picks), "message": message}
