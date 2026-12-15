import numpy as np
import pandas as pd
import pytest

from iriscc.value_metrics import (
    get_frost_days_bias,
    get_marginal_metrics_by_season,
    get_variability_metrics,
    season_mask,
)

TIMES = pd.date_range("2019-01-01", periods=730, freq="D")


def _field(seed=0, loc=10.0, scale=4.0, shape=(6, 7)):
    return np.random.default_rng(seed).normal(loc, scale, size=(len(TIMES), *shape))


def test_identical_fields_have_zero_error():
    a = _field()
    res = get_marginal_metrics_by_season(a, a, TIMES, min_years=None)
    assert set(res) == {"all", "DJF", "MAM", "JJA", "SON"}
    assert res["all"]["bias"] == pytest.approx(0)
    assert res["all"]["std_ratio"] == pytest.approx(1)
    assert res["all"]["wasserstein"] == pytest.approx(0)
    assert res["all"]["spatial_corr"] == pytest.approx(1)


def test_constant_offset_is_seen_in_bias_and_quantiles():
    o = _field(1)
    res = get_marginal_metrics_by_season(o, o + 2.0, TIMES, seasons=("all",), min_years=None)["all"]
    assert res["bias"] == pytest.approx(2.0)
    assert res["q5_bias"] == pytest.approx(2.0)
    assert res["wasserstein"] == pytest.approx(2.0, rel=1e-2)


def test_unsynchronised_model_with_same_climate_scores_well_on_distribution():
    res = get_marginal_metrics_by_season(_field(1), _field(2), TIMES, seasons=("all",), min_years=None)["all"]
    assert abs(res["bias"]) < 0.1
    assert res["std_ratio"] == pytest.approx(1, abs=0.05)


def test_doubled_variance_is_detected():
    res = get_marginal_metrics_by_season(_field(1, scale=4.0), _field(2, scale=8.0), TIMES, seasons=("all",), min_years=None)["all"]
    assert res["std_ratio"] == pytest.approx(2.0, rel=0.05)


def test_pixel_missing_in_one_field_is_dropped_for_both():
    o = _field(1)
    p = o.copy()
    p[:, 0, 0] = np.nan
    res = get_marginal_metrics_by_season(o, p, TIMES, seasons=("JJA",), min_years=None)["JJA"]
    assert res["bias"] == pytest.approx(0)


def test_season_mask_selects_expected_months():
    assert season_mask(TIMES, "DJF").sum() == (np.isin(TIMES.month, (12, 1, 2))).sum()
    assert season_mask(TIMES, None).all()


def test_frost_days_bias():
    o = np.full((len(TIMES), 2, 2), 5.0)
    p = o.copy()
    p[:100] = -3.0  # 100 frost days over two years
    assert get_frost_days_bias(o, p, TIMES, min_years=None) == pytest.approx(50.0, abs=1.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        get_marginal_metrics_by_season(_field(shape=(3, 3)), _field(shape=(4, 4)), TIMES, min_years=None)





def _cycle_field(seed, *, anom_scale=1.0, amp=10.0, year_scale=1.0, n_years=8, shape=(5, 6)):
    times = pd.date_range("2003-01-01", periods=365 * n_years, freq="D")
    rng = np.random.default_rng(seed)
    doy = np.asarray(times.dayofyear)
    cycle = amp * np.sin(2 * np.pi * doy / 365.25)
    year_offsets = {y: rng.normal(0, 1.0) * year_scale for y in np.unique(times.year)}
    year_term = np.array([year_offsets[y] for y in times.year])
    daily = rng.normal(0, 3.0, size=(len(times), *shape)) * anom_scale
    return times, cycle[:, None, None] + year_term[:, None, None] + daily


def test_variability_identical_is_one():
    times, a = _cycle_field(1)
    res = get_variability_metrics(a, a, times, min_years=None)
    assert res["daily_anom_std_ratio"] == pytest.approx(1)
    assert res["seasonal_amplitude_ratio"] == pytest.approx(1)
    assert res["seasonal_cycle_rmse"] == pytest.approx(0, abs=1e-9)
    assert res["spatial_std_ratio_mean_map"] == pytest.approx(1)


def test_variability_doubled_daily_noise_is_detected():
    times, o = _cycle_field(1, anom_scale=1.0)
    _, p = _cycle_field(2, anom_scale=2.0)
    res = get_variability_metrics(o, p, times, min_years=None)
    assert res["daily_anom_std_ratio"] == pytest.approx(2.0, rel=0.1)


def test_variability_halved_seasonal_cycle_is_detected():
    times, o = _cycle_field(1, amp=10.0)
    _, p = _cycle_field(2, amp=5.0)
    res = get_variability_metrics(o, p, times, min_years=None)
    assert res["seasonal_amplitude_ratio"] == pytest.approx(0.5, rel=0.1)


def test_short_window_is_refused_by_default():
    times, a = _cycle_field(1, n_years=8)
    with pytest.raises(ValueError, match="at least 20"):
        get_variability_metrics(a, a, times)
    with pytest.raises(ValueError, match="at least 20"):
        get_marginal_metrics_by_season(a, a, times)
    with pytest.raises(ValueError, match="at least 20"):
        get_frost_days_bias(a, a, times)


def test_long_window_is_accepted_and_annual_variability_computed():
    times, a = _cycle_field(1, n_years=22, shape=(2, 2))
    res = get_variability_metrics(a, a, times)
    assert res["n_years"] == 22
    assert res["annual_mean_std_ratio"] == pytest.approx(1)


def test_variability_needs_all_months():
    times = pd.date_range("2019-01-01", periods=90, freq="D")
    a = np.zeros((90, 3, 3))
    with pytest.raises(ValueError, match="12 calendar months"):
        get_variability_metrics(a, a, times, min_years=None)
