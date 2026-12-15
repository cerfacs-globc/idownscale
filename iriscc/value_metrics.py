"""
Core logic for COST Action ES1102 (VALUE) validation metrics.

This module provides standardized implementations for marginal, temporal,
and spatial diagnostics used in downscaling validation.
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wasserstein_distance


def get_marginal_metrics(obs, pred):
    """Compute marginal distributional metrics."""
    return {
        "bias": np.nanmean(pred) - np.nanmean(obs),
        "std_ratio": np.nanstd(pred) / np.nanstd(obs),
        "q5_bias": np.nanquantile(pred, 0.05) - np.nanquantile(obs, 0.05),
        "q50_bias": np.nanquantile(pred, 0.50) - np.nanquantile(obs, 0.50),
        "q95_bias": np.nanquantile(pred, 0.95) - np.nanquantile(obs, 0.95),
        "wasserstein": wasserstein_distance(obs.flatten(), pred.flatten()),
    }


def get_temporal_metrics(obs, pred):
    """Compute temporal persistence metrics."""

    def lag1_autocorr(x):
        x = x.flatten()
        if len(x) < 2:
            return np.nan
        return pearsonr(x[:-1], x[1:])[0]

    return {"autocorr_obs": lag1_autocorr(obs), "autocorr_pred": lag1_autocorr(pred), "autocorr_error": lag1_autocorr(pred) - lag1_autocorr(obs)}


def get_spatial_metrics(obs_mean_map, pred_mean_map):
    """Compute spatial coherence metrics comparing time-mean maps."""
    obs_flat = obs_mean_map.flatten()
    pred_flat = pred_mean_map.flatten()

    # Mask NaNs for correlation
    mask = ~np.isnan(obs_flat) & ~np.isnan(pred_flat)
    if not np.any(mask):
        return {"spatial_corr": np.nan, "spatial_rmse": np.nan}

    return {"spatial_corr": pearsonr(obs_flat[mask], pred_flat[mask])[0], "spatial_rmse": np.sqrt(np.nanmean((pred_mean_map - obs_mean_map) ** 2))}


def get_spell_length(data, threshold, operator=">"):
    """Calculate mean spell length above/below a threshold."""
    # This is a simplified 1D version for temporal points
    if operator == ">":
        active = (data > threshold).astype(int)
    else:
        active = (data < threshold).astype(int)

    # Identify changes
    diff = np.diff(active, prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    durations = ends - starts
    return np.mean(durations) if len(durations) > 0 else 0.0


# --- Seasonal, common-mask evaluation for free-running (GCM/RCM-driven) runs -------------
# A free-running model is not synchronised with the observations, so evaluation is done
# on distributions and climatology, never on day-by-day or month-by-month pairing.

SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def season_mask(times, season=None):
    """Boolean mask over ``times`` for a season name (DJF/MAM/JJA/SON) or all steps."""
    months = pd.DatetimeIndex(times).month
    if season in (None, "all"):
        return np.ones(len(months), dtype=bool)
    return np.isin(months, SEASONS[season])


MIN_CLIMATOLOGY_YEARS = 20


def check_window_length(times, min_years=MIN_CLIMATOLOGY_YEARS):
    """Refuse windows shorter than ``min_years`` distinct years (None disables the check).

    Distributions, climatologies and variability of a free-running run are only comparable
    to observations over long windows (20-30 years): shorter ones mix model sampling noise
    into the score.
    """
    if min_years is None:
        return
    n_years = len(np.unique(pd.DatetimeIndex(times).year))
    if n_years < min_years:
        msg = f"window covers {n_years} year(s); at least {min_years} are needed for a climatological comparison"
        raise ValueError(msg)


def common_valid_pixels(obs, pred):
    """Pixels finite at every time step in both fields: shape (y, x)."""
    return np.isfinite(obs).all(axis=0) & np.isfinite(pred).all(axis=0)


def get_marginal_metrics_by_season(obs, pred, times, seasons=("all", "DJF", "MAM", "JJA", "SON"), *, min_years=MIN_CLIMATOLOGY_YEARS):
    """Marginal metrics per season on a common valid-pixel mask.

    ``obs`` and ``pred`` are (time, y, x) on the same grid and period. Adds the
    time-mean-map spatial metrics and the climatology correlation to the VALUE marginals.
    """
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if obs.shape != pred.shape:
        msg = f"shape mismatch: obs {obs.shape} vs pred {pred.shape}"
        raise ValueError(msg)
    if obs.shape[0] != len(times):
        msg = "times length does not match the time axis"
        raise ValueError(msg)

    check_window_length(times, min_years)
    out = {}
    for season in seasons:
        sel = season_mask(times, season)
        if not sel.any():
            msg = f"no time step in season {season!r}"
            raise ValueError(msg)
        mask = common_valid_pixels(obs[sel], pred[sel])
        if not mask.any():
            msg = "no pixel is valid for both fields"
            raise ValueError(msg)
        o, p = obs[sel][:, mask], pred[sel][:, mask]
        metrics = get_marginal_metrics(o, p)
        obs_map = np.full(mask.shape, np.nan)
        pred_map = np.full(mask.shape, np.nan)
        obs_map[mask], pred_map[mask] = o.mean(axis=0), p.mean(axis=0)
        metrics.update(get_spatial_metrics(obs_map, pred_map))
        out[season] = metrics
    return out


def get_frost_days_bias(obs, pred, times, threshold=0.0, season=None, *, min_years=MIN_CLIMATOLOGY_YEARS):
    """Bias (pred - obs) in number of days below ``threshold`` per year, per pixel average."""
    check_window_length(times, min_years)
    sel = season_mask(times, season)
    mask = common_valid_pixels(obs[sel], pred[sel])
    years = len(np.unique(pd.DatetimeIndex(times)[sel].year)) or 1
    frost_pred = (pred[sel][:, mask] < threshold).sum() / mask.sum() / years
    frost_obs = (obs[sel][:, mask] < threshold).sum() / mask.sum() / years
    return float(frost_pred - frost_obs)


def _monthly_climatology(data, months):
    """Per-pixel mean for each calendar month: shape (12, y, x)."""
    return np.stack([data[months == m].mean(axis=0) for m in range(1, 13)])


def get_variability_metrics(obs, pred, times, *, min_years=MIN_CLIMATOLOGY_YEARS):
    """Temporal and spatial variability of a free-running run against observations.

    ``obs`` and ``pred`` are (time, y, x) on the same grid and period. Nothing here pairs
    days or months between the two fields. Ratios are pred / obs (1 is perfect).

    - ``daily_anom_std_ratio``: std of daily anomalies from the monthly climatology.
    - ``seasonal_amplitude_ratio``, ``seasonal_cycle_rmse``: 12-month mean annual cycle.
    - ``annual_mean_std_ratio``: interannual std of yearly means.
    - ``spatial_std_ratio_mean_map``: spatial std of the time-mean map.
    - ``spatial_std_ratio_daily``: time-mean of the per-day spatial std.
    """
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if obs.shape != pred.shape:
        msg = f"shape mismatch: obs {obs.shape} vs pred {pred.shape}"
        raise ValueError(msg)
    if obs.shape[0] != len(times):
        msg = "times length does not match the time axis"
        raise ValueError(msg)
    check_window_length(times, min_years)

    mask = common_valid_pixels(obs, pred)
    if not mask.any():
        msg = "no pixel is valid for both fields"
        raise ValueError(msg)
    o, p = obs[:, mask], pred[:, mask]
    times = pd.DatetimeIndex(times)
    months, years = times.month.to_numpy(), times.year.to_numpy()
    if len(np.unique(months)) < 12:
        msg = "variability metrics need all 12 calendar months"
        raise ValueError(msg)

    def _ratio(a, b):
        return float(a / b) if b > 0 else float("nan")

    clim_o, clim_p = _monthly_climatology(o, months), _monthly_climatology(p, months)
    anom_o = o - clim_o[months - 1]
    anom_p = p - clim_p[months - 1]
    cycle_o, cycle_p = clim_o.mean(axis=1), clim_p.mean(axis=1)

    out = {
        "daily_anom_std_ratio": _ratio(anom_p.std(axis=0).mean(), anom_o.std(axis=0).mean()),
        "seasonal_amplitude_ratio": _ratio(np.ptp(cycle_p), np.ptp(cycle_o)),
        "seasonal_cycle_rmse": float(np.sqrt(np.mean((cycle_p - cycle_o) ** 2))),
    }

    uniq = np.unique(years)
    if len(uniq) >= 2:
        ann_o = np.stack([o[years == y].mean(axis=0) for y in uniq])
        ann_p = np.stack([p[years == y].mean(axis=0) for y in uniq])
        out["annual_mean_std_ratio"] = _ratio(ann_p.std(axis=0).mean(), ann_o.std(axis=0).mean())
    else:
        out["annual_mean_std_ratio"] = float("nan")
    out["n_years"] = len(uniq)

    map_o, map_p = o.mean(axis=0), p.mean(axis=0)
    out["spatial_std_ratio_mean_map"] = _ratio(map_p.std(), map_o.std())
    out["spatial_std_ratio_daily"] = _ratio(p.std(axis=1).mean(), o.std(axis=1).mean())
    out.update({f"autocorr_{k}": v for k, v in get_temporal_metrics(o.mean(axis=1), p.mean(axis=1)).items()})
    return out
