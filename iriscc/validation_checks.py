"""Checks of samples, inputs and predictions against observation files.

These checks catch problems that do not raise an error: a flipped channel, a misaligned static
field, a corrupted input year, a unit mismatch, a misselected day. Each function returns a dict
with an ``ok`` flag and the numbers behind it. The conventions they verify are described in the
documentation page "Data conventions".

Observation files are matched by **date label and by coordinates**, never by position: a file may
store latitude descending and its time axis may be unsorted.
"""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xarray as xr

KELVIN = 273.15


def _first_name(ds: xr.Dataset, names: tuple[str, ...]) -> str:
    for name in names:
        if name in ds.coords or name in ds.dims or name in ds.variables:
            return name
    message = f"none of {names} found in {list(ds.variables)}"
    raise KeyError(message)


def _data_var(ds: xr.Dataset, var: str | None = None) -> str:
    if var is not None:
        if var not in ds.data_vars:
            message = f"variable {var!r} not in {list(ds.data_vars)}"
            raise KeyError(message)
        return var
    candidates = [v for v in ds.data_vars if ds[v].ndim == 3]
    if not candidates:
        message = f"no 3-D variable in {list(ds.data_vars)}"
        raise KeyError(message)
    return candidates[0]


def _open_cube(path: str | Path, var: str | None = None) -> xr.DataArray:
    """Open a (time, lat, lon) variable with standard dimension names, latitude and longitude ascending."""
    ds = xr.open_dataset(path)
    da = ds[_data_var(ds, var)]
    renames = {}
    for target, names in (("time", ("time", "valid_time")), ("lat", ("lat", "latitude")), ("lon", ("lon", "longitude"))):
        found = _first_name(ds, names)
        if found != target:
            renames[found] = target
    da = da.rename(renames)
    if float(da.lon.max()) > 180:
        da = da.assign_coords(lon=((da.lon + 180) % 360) - 180)
    return da.sortby("time").sortby("lat").sortby("lon")


def _to_kelvin(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return the array in kelvin and whether a degC to K conversion was applied (decided from the mean)."""
    mean = float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")
    if np.isfinite(mean) and mean < 150:
        return arr + KELVIN, True
    return arr, False


def _same_grid(a: xr.DataArray, b: xr.DataArray, label: str) -> None:
    for dim in ("lat", "lon"):
        if a[dim].size != b[dim].size or not np.allclose(a[dim].values, b[dim].values, atol=1e-4):
            message = f"{label}: {dim} coordinates differ; refusing to compare by position"
            raise ValueError(message)


# --------------------------------------------------------------------------------------------
# 1. Target ``y`` of the samples against the observation file, by date label
# --------------------------------------------------------------------------------------------
def check_target_vs_obs(  # noqa: C901
    sample_dir: str | Path,
    obs_file: str | Path,
    start: str,
    end: str,
    *,
    var: str | None = None,
    offset: float = 0.0,
    tol: float = 1e-3,
) -> dict:
    """Compare ``y`` of each ``sample_YYYYMMDD.npz`` with the observations of the same date.

    ``offset`` is the expected constant ``y - obs`` (273.15 when the samples are in kelvin and the
    observation file in degrees Celsius). Latitude orientation is matched from the coordinates.
    """
    cube = xr.open_dataset(obs_file)
    name = _data_var(cube, var)
    tname, latname = _first_name(cube, ("time", "valid_time")), _first_name(cube, ("lat", "latitude"))
    lat = cube[latname].values
    flip = bool(lat[0] > lat[-1])
    times = pd.DatetimeIndex(cube[tname].values).floor("D")
    index = {t: i for i, t in enumerate(times)}
    duplicates = int(times.duplicated().sum())

    directory = Path(sample_dir)
    dates = pd.date_range(start, end, freq="D")
    missing, no_finite, obs_nan, mismatched, offsets = [], [], [], [], []
    max_spatial = 0.0
    for day in dates:
        file = directory / f"sample_{day:%Y%m%d}.npz"
        if not file.exists():
            missing.append(day.date().isoformat())
            continue
        with np.load(file, allow_pickle=True) as data:
            if "y" not in data.files:
                no_finite.append(day.date().isoformat())
                continue
            y = np.squeeze(data["y"])
        if day not in index:
            mismatched.append((day.date().isoformat(), "date not in observation file"))
            continue
        obs = np.squeeze(cube[name].isel({tname: index[day]}).values)
        if flip:
            obs = obs[::-1]
        if not np.isfinite(obs).any():
            obs_nan.append(day.date().isoformat())
        if not np.isfinite(y).any():
            no_finite.append(day.date().isoformat())
            continue
        if y.shape != obs.shape:
            mismatched.append((day.date().isoformat(), f"shape {y.shape} against {obs.shape}"))
            continue
        both = np.isfinite(y) & np.isfinite(obs)
        if both.sum() == 0:
            mismatched.append((day.date().isoformat(), "no common finite pixel"))
            continue
        diff = y[both].astype("float64") - obs[both].astype("float64")
        median = float(np.median(diff))
        spatial = float(np.abs(diff - median).max())
        offsets.append(median)
        max_spatial = max(max_spatial, spatial)
        if spatial > tol or abs(median - offset) > tol:
            mismatched.append((day.date().isoformat(), f"offset {median:+.4f}, spatial deviation {spatial:.4f}"))

    return {
        "ok": not missing and not mismatched and duplicates == 0,
        "n_days": len(dates),
        "missing_samples": missing,
        "no_finite_target": no_finite,
        "obs_all_nan": obs_nan,
        "mismatched": mismatched,
        "observation_time_monotonic": bool(times.is_monotonic_increasing),
        "observation_duplicate_dates": duplicates,
        "offset_min": min(offsets) if offsets else None,
        "offset_max": max(offsets) if offsets else None,
        "max_spatial_deviation": max_spatial,
    }


# --------------------------------------------------------------------------------------------
# 2. One input year against the observations (bias and RMSE per month)
# --------------------------------------------------------------------------------------------
def check_input_vs_obs(
    input_file: str | Path,
    obs_file: str | Path,
    year: int,
    *,
    input_var: str | None = None,
    obs_var: str | None = None,
    bias_limit: float = 2.5,
    rmse_limit: float = 3.5,
    margin: float = 0.5,
) -> dict:
    """Monthly bias (cos(lat)-weighted) and RMSE of an input file against observations on the observation grid.

    The input is interpolated bilinearly to the observation grid and compared on the observation land pixels.
    Months with an absolute bias above ``bias_limit`` or an RMSE above ``rmse_limit`` are flagged.
    """
    obs = _open_cube(obs_file, obs_var).sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
    if obs.time.size == 0:
        message = f"no observation day in {year}"
        raise ValueError(message)
    inp = _open_cube(input_file, input_var)
    inp = inp.assign_coords(time=inp.time.dt.floor("D")).sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
    inp = inp.sel(
        lat=slice(float(obs.lat.min()) - margin, float(obs.lat.max()) + margin),
        lon=slice(float(obs.lon.min()) - margin, float(obs.lon.max()) + margin),
    )
    weights = np.cos(np.deg2rad(obs.lat.values))[:, None] * np.ones(obs.lon.size)[None, :]

    first_obs, obs_converted = _to_kelvin(obs.isel(time=0).values)
    _, input_converted = _to_kelvin(inp.isel(time=0).values)
    rows = []
    for month in range(1, 13):
        obs_m = obs.sel(time=obs.time.dt.month == month)
        if obs_m.time.size == 0:
            continue
        days = obs_m.time.dt.floor("D").values
        common = np.intersect1d(inp.time.values, days)
        if common.size == 0:
            continue
        inp_m = inp.sel(time=common).interp(lat=obs.lat, lon=obs.lon, method="linear").astype("float32").values
        obs_v = obs_m.assign_coords(time=obs_m.time.dt.floor("D")).sel(time=common).astype("float32").values
        if input_converted:
            inp_m = inp_m + KELVIN
        if obs_converted:
            obs_v = obs_v + KELVIN
        diff = np.where(np.isfinite(obs_v) & np.isfinite(inp_m), inp_m - obs_v, np.nan)
        ok = np.isfinite(diff)
        w = np.broadcast_to(weights, diff.shape)
        rows.append(
            {
                "month": month,
                "n_days": int(common.size),
                "bias": float((diff[ok] * w[ok]).sum() / w[ok].sum()),
                "rmse": float(np.sqrt(np.nanmean(diff**2))),
                "input_mean": float(np.nanmean(np.where(np.isfinite(obs_v), inp_m, np.nan))),
            }
        )
    flagged = [r["month"] for r in rows if abs(r["bias"]) > bias_limit or r["rmse"] > rmse_limit]
    return {
        "ok": not flagged,
        "year": year,
        "months": rows,
        "flagged_months": flagged,
        "converted_from_celsius": {"observations": obs_converted, "input": input_converted},
        "unused_reference_mean": float(np.nanmean(first_obs)),
    }


# --------------------------------------------------------------------------------------------
# 3. Static channel (elevation) of a sample set against a reference sample set
# --------------------------------------------------------------------------------------------
def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 30 or np.std(a[mask]) == 0 or np.std(b[mask]) == 0:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def check_static_alignment(
    sample_dir: str | Path,
    reference_dir: str | Path,
    *,
    channel: int = 0,
    n_samples: int = 3,
    min_corr: float = 0.9,
    margin: float = 0.1,
) -> dict:
    """Compare a static channel (default: elevation, channel 0) with the same channel of an aligned reference set.

    Samples are matched by file name. The channel is correlated with the reference in the stored orientation
    and flipped north-south; it also reports how many finite target pixels of the reference are covered by
    finite channel values in each orientation.
    """
    files = sorted(Path(sample_dir).glob("sample_*.npz"))
    common = [f for f in files if (Path(reference_dir) / f.name).exists()]
    if not common:
        message = f"no sample of {sample_dir} has a same-name sample in {reference_dir}"
        raise FileNotFoundError(message)
    picks = np.unique(np.linspace(0, len(common) - 1, min(n_samples, len(common))).round().astype(int))
    results = []
    for k in picks:
        with np.load(common[k], allow_pickle=True) as cand, np.load(Path(reference_dir) / common[k].name, allow_pickle=True) as ref:
            c, r = cand["x"][channel], ref["x"][channel]
            y_ref = np.squeeze(ref["y"]) if "y" in ref.files else None
        row = {
            "file": common[k].name,
            "identity": _correlation(c, r),
            "flipud": _correlation(np.flipud(c), r),
        }
        if y_ref is not None and np.isfinite(y_ref).any():
            target = np.isfinite(y_ref)
            row["target_coverage_identity"] = float(np.isfinite(c)[target].mean())
            row["target_coverage_flipud"] = float(np.isfinite(np.flipud(c))[target].mean())
        results.append(row)
    ident = float(np.nanmean([r["identity"] for r in results]))
    flipped = float(np.nanmean([r["flipud"] for r in results]))
    ok = bool(ident >= min_corr and ident > flipped + margin)
    return {"ok": ok, "identity": ident, "flipud": flipped, "samples": results, "channel": channel}


# --------------------------------------------------------------------------------------------
# 4. Relative orientation stored in xESMF weight files
# --------------------------------------------------------------------------------------------
_WEIGHTS_NAME = re.compile(r"weights_(?P<m>.+?)_(?P<a>\d+)x(?P<b>\d+)_[-\d.]+_[-\d.]+_[-\d.]+_[-\d.]+_to_(?P<c>\d+)x(?P<e>\d+)_")


def check_weights_orientation(weights_dir: str | Path, names: list[str]) -> list[dict]:
    """Say whether each stored weights file keeps source and target latitude in the same direction.

    The grid sizes come from the file name (``weights_<method>_<nlon>x<nlat>_..._to_<nlon>x<nlat>_...``).
    The stored matrix is applied to a field that increases with the source latitude (or longitude) index:
    the result increases along the target axis when the orientation is the same, decreases when opposite.
    """
    out = []
    for name in names:
        match = _WEIGHTS_NAME.match(name)
        if not match:
            out.append({"file": name, "error": "cannot parse the grid sizes from the file name"})
            continue
        nlon_s, nlat_s, nlon_t, nlat_t = (int(match.group(k)) for k in ("a", "b", "c", "e"))
        ds = xr.open_dataset(Path(weights_dir) / name)
        s = np.nan_to_num(ds["S"].values, nan=0.0)
        rows, cols = ds["row"].values - 1, ds["col"].values - 1
        matrix = sp.coo_matrix((s, (rows, cols)), shape=(nlat_t * nlon_t, nlat_s * nlon_s)).tocsr()
        sums = np.asarray(matrix.sum(axis=1)).ravel()
        has = sums > 1e-9
        jj, ii = np.meshgrid(np.arange(nlon_s), np.arange(nlat_s))
        entry = {"file": name, "target_points_with_weights": float(has.mean())}
        for label, field in (("lat", ii), ("lon", jj)):
            num = matrix @ field.reshape(-1).astype("float64")
            g = np.where(has, num / np.where(has, sums, 1.0), np.nan).reshape(nlat_t, nlon_t)
            with warnings.catch_warnings():
                # rows or columns without any weight are NaN by design
                warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
                profile = np.nanmean(g, axis=1) if label == "lat" else np.nanmean(g, axis=0)
            finite = np.isfinite(profile)
            if finite.sum() < 3 or np.nanstd(profile) == 0:
                entry[label] = "undefined"
                continue
            corr = float(np.corrcoef(np.arange(profile.size)[finite], profile[finite])[0, 1])
            entry[label] = "same" if corr > 0 else "opposite"
        out.append(entry)
    return out


# --------------------------------------------------------------------------------------------
# 5. Prediction against observations: masked, area-weighted bias and orientation line
# --------------------------------------------------------------------------------------------
def prediction_vs_obs(
    pred_file: str | Path,
    obs_file: str | Path,
    start: str,
    end: str,
    *,
    mask_file: str | Path | None = None,
    mask_var: str = "mask",
    pred_var: str | None = None,
    obs_var: str | None = None,
    chunk_days: int = 60,
    margin: float = 0.1,
) -> dict:
    """Land-masked, cos(lat)-weighted difference of means against observations, plus the orientation line.

    Predictions and observations are matched by date label and must share the same coordinates (latitude and
    longitude are sorted ascending first); otherwise a ``ValueError`` is raised. Observations absent on a
    date are ignored for that date. Temperatures in degrees Celsius are converted to kelvin.
    """
    pred = _open_cube(pred_file, pred_var)
    obs = _open_cube(obs_file, obs_var)
    _same_grid(pred, obs, "prediction/observations")
    pred = pred.assign_coords(time=pred.time.dt.floor("D")).sel(time=slice(start, end))
    if pred.time.size == 0:
        message = f"no prediction day between {start} and {end}"
        raise ValueError(message)
    obs = obs.assign_coords(time=obs.time.dt.floor("D"))
    obs = obs.sel(time=~obs.get_index("time").duplicated()).sortby("time").reindex(time=pred.time)

    lat = pred.lat.values
    weights = np.cos(np.deg2rad(lat))[:, None] * np.ones(pred.lon.size)[None, :]
    if mask_file is not None:
        mask_ds = xr.open_dataset(mask_file)
        mask = mask_ds[mask_var]
        mask = mask.rename({_first_name(mask_ds, ("lat", "latitude")): "lat", _first_name(mask_ds, ("lon", "longitude")): "lon"})
        mask = mask.sortby("lat").sortby("lon")
        _same_grid(pred.isel(time=0), mask, "prediction/mask")
        land = np.isfinite(mask.values) & (mask.values != 0)
    else:
        land = np.ones(weights.shape, dtype=bool)

    seasons = {"all": None, "summer": (6, 7, 8), "winter": (12, 1, 2)}
    sum_p = {k: np.zeros(weights.shape) for k in seasons}
    sum_o = {k: np.zeros(weights.shape) for k in seasons}
    count = {k: np.zeros(weights.shape) for k in seasons}
    months = pred.time.dt.month.values
    converted = {"prediction": False, "observations": False}
    for first in range(0, pred.time.size, chunk_days):
        sel = slice(first, first + chunk_days)
        p = pred.isel(time=sel).values.astype("float64")
        o = obs.isel(time=sel).values.astype("float64")
        if first == 0:
            _, converted["prediction"] = _to_kelvin(p[:1])
            _, converted["observations"] = _to_kelvin(o[:1])
        if converted["prediction"]:
            p = p + KELVIN
        if converted["observations"]:
            o = o + KELVIN
        valid = np.isfinite(p) & np.isfinite(o)
        for key, season in seasons.items():
            in_season = np.ones(p.shape[0], dtype=bool) if season is None else np.isin(months[sel], season)
            v = valid & in_season[:, None, None]
            sum_p[key] += np.where(v, p, 0.0).sum(axis=0)
            sum_o[key] += np.where(v, o, 0.0).sum(axis=0)
            count[key] += v.sum(axis=0)

    result: dict = {"n_days": int(pred.time.size), "land_pixels": int(land.sum()), "converted_from_celsius": converted}
    fields = {}
    for key in seasons:
        with np.errstate(all="ignore"):
            mean_p = np.where(count[key] > 0, sum_p[key] / count[key], np.nan)
            mean_o = np.where(count[key] > 0, sum_o[key] / count[key], np.nan)
        fields[key] = (mean_p, mean_o)
        ok = land & np.isfinite(mean_p) & np.isfinite(mean_o)
        result[f"bias_{key}"] = float(((mean_p - mean_o)[ok] * weights[ok]).sum() / weights[ok].sum()) if ok.any() else float("nan")
    mean_p, mean_o = fields["all"]
    orientations = {"identity": lambda a: a, "flipud": np.flipud, "fliplr": np.fliplr}
    corr = {}
    for name, fn in orientations.items():
        a = fn(mean_p)
        valid = land & np.isfinite(a) & np.isfinite(mean_o)
        corr[name] = _correlation(np.where(valid, a, np.nan), np.where(valid, mean_o, np.nan))
    result["time_mean_correlation"] = corr
    result["ok"] = bool(corr["identity"] > max(corr["flipud"], corr["fliplr"]) + margin)
    return result
