import numpy as np
import pandas as pd
import pytest
import xarray as xr

from iriscc.validation_checks import (
    check_input_vs_obs,
    check_static_alignment,
    check_target_vs_obs,
    check_weights_orientation,
    prediction_vs_obs,
)

NLAT, NLON = 24, 20
LAT = np.linspace(38.0, 54.0, NLAT)  # ascending
LON = np.linspace(-6.0, 10.0, NLON)
DATES = pd.date_range("2019-01-01", "2019-12-31", freq="D")


def _field(day_index, rng):
    gradient = 5 * np.linspace(0, 1, NLAT)[:, None] + 2 * np.linspace(0, 1, NLON)[None, :]
    seasonal = 10 * np.sin((day_index - 110) / 365 * 2 * np.pi)
    return (283 + seasonal - gradient + rng.normal(0, 0.5, (NLAT, NLON))).astype("float32")


@pytest.fixture
def truth():
    rng = np.random.default_rng(0)
    return np.stack([_field(i, rng) for i in range(len(DATES))])  # kelvin, lat ascending


def _write_obs(path, truth, *, celsius=True, descending=True, odd_order=True, nan_day=None):
    data = truth - 273.15 if celsius else truth.copy()
    if nan_day is not None:
        data[nan_day] = np.nan
    lat, times = LAT, DATES
    if descending:
        data, lat = data[:, ::-1], LAT[::-1]
    if odd_order:  # day of month first, then month, like the real France file
        order = sorted(range(len(times)), key=lambda i: (times[i].day, times[i].month))
        data, times = data[order], times[order]
    xr.Dataset({"tas_min": (("time", "lat", "lon"), data)}, coords={"time": times, "lat": lat, "lon": LON}).to_netcdf(path)


def _write_samples(directory, truth, *, flip=False, skip=(), nan_day=None):
    for i, day in enumerate(DATES):
        if i in skip:
            continue
        y = truth[i][::-1] if flip else truth[i]
        if i == nan_day:
            y = np.full_like(y, np.nan)
        np.savez(directory / f"sample_{day:%Y%m%d}.npz", x=np.zeros((2, NLAT, NLON), "float32"), y=y[None])


def test_target_matches_obs_despite_unsorted_time_axis_and_celsius(tmp_path, truth):
    _write_obs(tmp_path / "obs.nc", truth, nan_day=40)
    _write_samples(tmp_path, truth, nan_day=40)
    result = check_target_vs_obs(tmp_path, tmp_path / "obs.nc", "2019-01-01", "2019-03-31", offset=273.15)
    assert result["ok"], result["mismatched"][:3]
    assert result["observation_time_monotonic"] is False
    assert result["offset_min"] == pytest.approx(273.15, abs=1e-3)
    assert result["obs_all_nan"] == ["2019-02-10"]
    assert result["no_finite_target"] == ["2019-02-10"]


def test_target_flipped_samples_are_detected(tmp_path, truth):
    _write_obs(tmp_path / "obs.nc", truth)
    _write_samples(tmp_path, truth, flip=True)
    result = check_target_vs_obs(tmp_path, tmp_path / "obs.nc", "2019-01-01", "2019-01-10", offset=273.15)
    assert not result["ok"]
    assert len(result["mismatched"]) == 10


def test_target_missing_sample_is_reported(tmp_path, truth):
    _write_obs(tmp_path / "obs.nc", truth)
    _write_samples(tmp_path, truth, skip=(3,))
    result = check_target_vs_obs(tmp_path, tmp_path / "obs.nc", "2019-01-01", "2019-01-10", offset=273.15)
    assert not result["ok"]
    assert result["missing_samples"] == ["2019-01-04"]


def _write_input(path, truth, flat_summer=False):
    data = truth + 1.0  # normal year: about +1 K above the observations
    if flat_summer:
        data[(DATES.month >= 6) & (DATES.month <= 8)] = 282.8
    big_lat = np.linspace(30.0, 62.0, 33)[::-1]  # descending, coarser than the observations
    big_lon = np.linspace(-14.0, 18.0, 33)
    values = np.empty((len(DATES), big_lat.size, big_lon.size), "float32")
    for k in range(len(DATES)):
        values[k] = (
            xr.DataArray(data[k], coords={"lat": LAT, "lon": LON}, dims=("lat", "lon")).interp(lat=big_lat, lon=big_lon, kwargs={"fill_value": "extrapolate"}).values
        )
    xr.Dataset({"tas_min": (("time", "latitude", "longitude"), values)}, coords={"time": DATES, "latitude": big_lat, "longitude": big_lon}).to_netcdf(path)


def test_normal_input_year_passes(tmp_path, truth):
    _write_obs(tmp_path / "obs.nc", truth)
    _write_input(tmp_path / "era5.nc", truth)
    result = check_input_vs_obs(tmp_path / "era5.nc", tmp_path / "obs.nc", 2019)
    assert result["ok"], result["months"]
    assert all(0.5 < row["bias"] < 1.5 for row in result["months"])


def test_flat_summer_is_flagged(tmp_path, truth):
    _write_obs(tmp_path / "obs.nc", truth)
    _write_input(tmp_path / "era5.nc", truth, flat_summer=True)
    result = check_input_vs_obs(tmp_path / "era5.nc", tmp_path / "obs.nc", 2019)
    assert not result["ok"]
    assert set(result["flagged_months"]) <= {6, 7, 8, 9}
    assert {6, 7, 8} & set(result["flagged_months"])


def _write_static(directory, flip=False, names=("sample_20190101.npz",)):
    yy, xx = np.mgrid[0:NLAT, 0:NLON]
    elevation = (300 + 200 * np.sin(xx / 3) * np.cos(yy / 4) + 10 * yy).astype("float32")
    target = np.where(yy > 4, 280 - 0.005 * elevation, np.nan)
    for name in names:
        x0 = elevation[::-1] if flip else elevation
        np.savez(directory / name, x=np.stack([x0, np.zeros_like(x0)]), y=target[None])


def test_static_channel_aligned_and_flipped(tmp_path):
    ref, ok_dir, bad_dir = tmp_path / "ref", tmp_path / "ok", tmp_path / "bad"
    for d in (ref, ok_dir, bad_dir):
        d.mkdir()
    _write_static(ref)
    _write_static(ok_dir)
    _write_static(bad_dir, flip=True)
    assert check_static_alignment(ok_dir, ref)["ok"]
    bad = check_static_alignment(bad_dir, ref)
    assert not bad["ok"]
    assert bad["flipud"] > bad["identity"]


def _write_weights(  # noqa: PLR0917
    directory, name, nlat_s, nlon_s, nlat_t, nlon_t, flip_lat
):
    rows, cols = [], []
    for i in range(nlat_t):
        for j in range(nlon_t):
            si = round(i * (nlat_s - 1) / (nlat_t - 1))
            sj = round(j * (nlon_s - 1) / (nlon_t - 1))
            if flip_lat:
                si = nlat_s - 1 - si
            rows.append(i * nlon_t + j + 1)
            cols.append(si * nlon_s + sj + 1)
    xr.Dataset({"S": ("n_s", np.ones(len(rows))), "row": ("n_s", np.array(rows)), "col": ("n_s", np.array(cols))}).to_netcdf(directory / name)


def test_weights_orientation_same_and_opposite(tmp_path):
    same = "weights_bilinear_5x5_0.0_1.0_0.0_1.0_to_9x9_0.0_1.0_0.0_1.0.nc"
    opposite = "weights_bilinear_5x5_0.0_1.0_0.0_1.0_to_8x8_0.0_1.0_0.0_1.0.nc"
    _write_weights(tmp_path, same, 5, 5, 9, 9, flip_lat=False)
    _write_weights(tmp_path, opposite, 5, 5, 8, 8, flip_lat=True)
    results = {r["file"]: r for r in check_weights_orientation(tmp_path, [same, opposite, "not_a_weights_file.nc"])}
    assert results[same]["lat"] == "same"
    assert results[opposite]["lat"] == "opposite"
    assert results[opposite]["lon"] == "same"
    assert "error" in results["not_a_weights_file.nc"]


def _write_prediction(path, truth, flip=False, shift=0.0, descending=False):
    data = truth + shift
    lat = LAT
    if flip:
        data = data[:, ::-1]
    if descending:
        data, lat = data[:, ::-1], LAT[::-1]
    xr.Dataset({"tas_min": (("time", "lat", "lon"), data.astype("float32"))}, coords={"time": DATES, "lat": lat, "lon": LON}).to_netcdf(path)


def _write_mask(path):
    mask = np.ones((NLAT, NLON))
    mask[:5] = 0
    xr.Dataset({"mask": (("lat", "lon"), mask)}, coords={"lat": LAT[::-1], "lon": LON}).to_netcdf(path)  # descending like the obs file


def test_prediction_bias_and_orientation(tmp_path, truth):
    _write_obs(tmp_path / "obs.nc", truth)
    _write_mask(tmp_path / "mask.nc")
    _write_prediction(tmp_path / "pred.nc", truth, shift=-0.4, descending=True)  # stored descending: must still match
    result = prediction_vs_obs(tmp_path / "pred.nc", tmp_path / "obs.nc", "2019-01-01", "2019-12-31", mask_file=tmp_path / "mask.nc")
    assert result["ok"]
    assert result["bias_all"] == pytest.approx(-0.4, abs=1e-3)
    assert result["time_mean_correlation"]["identity"] > 0.9
    assert result["converted_from_celsius"] == {"prediction": False, "observations": True}


def test_prediction_flipped_is_detected(tmp_path, truth):
    _write_obs(tmp_path / "obs.nc", truth)
    _write_prediction(tmp_path / "pred.nc", truth, flip=True)
    result = prediction_vs_obs(tmp_path / "pred.nc", tmp_path / "obs.nc", "2019-01-01", "2019-12-31")
    assert not result["ok"]
    assert result["time_mean_correlation"]["flipud"] > result["time_mean_correlation"]["identity"]


def test_prediction_with_different_coordinates_refuses_to_compare(tmp_path, truth):
    _write_obs(tmp_path / "obs.nc", truth)
    data = truth[:, :-1]
    xr.Dataset({"tas_min": (("time", "lat", "lon"), data)}, coords={"time": DATES, "lat": LAT[:-1], "lon": LON}).to_netcdf(tmp_path / "pred.nc")
    with pytest.raises(ValueError, match="coordinates differ"):
        prediction_vs_obs(tmp_path / "pred.nc", tmp_path / "obs.nc", "2019-01-01", "2019-12-31")
