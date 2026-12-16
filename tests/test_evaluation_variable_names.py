import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

START, END, NDAYS = "20010101", "20010105", 5


def load(relative_path):
    path = Path(__file__).resolve().parents[1] / relative_path
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _observations():
    rng = np.random.default_rng(0)
    return rng.normal(275.0, 4.0, size=(NDAYS, 6, 7))


def _write_samples(sample_dir, obs):
    sample_dir.mkdir(parents=True)
    for i, day in enumerate(pd.date_range(START, periods=NDAYS)):
        np.savez(sample_dir / f"sample_{day:%Y%m%d}.npz", x=np.zeros((2, 6, 7), dtype=np.float32), y=obs[i][None].astype(np.float32))


def _write_prediction(pred_dir, var, period, values, name):
    pred_dir.mkdir(exist_ok=True)
    ds = xr.Dataset({var: (("time", "y", "x"), values)}, coords={"time": pd.date_range(START, periods=NDAYS)})
    ds.to_netcdf(pred_dir / f"{var}_day_CNRM-CM6-1_{period}_r1i1p1f2_gr_{START}_{END}_unit_exp_{name}.nc")


@pytest.fixture
def setup(tmp_path):
    obs = _observations()
    return tmp_path, obs


def _period(module):
    return "historical" if pd.Timestamp(END) <= module.DATES_BC_TEST_HIST[-1] else "ssp585"


def _configure(module, monkeypatch, tmp_path):
    config = {"target_vars": ["tas_min"], "ssp": "ssp585", "prediction_frequency": "daily", "dataset": str(tmp_path / "samples")}
    monkeypatch.setitem(module.CONFIG, "unit_exp", config)
    monkeypatch.setattr(module, "PREDICTION_DIR", tmp_path / "pred", raising=False)
    monkeypatch.setattr(module, "METRICS_DIR", tmp_path / "metrics", raising=False)
    monkeypatch.setattr(module, "get_experiment_prediction_frequency", lambda exp: "daily", raising=False)


@pytest.mark.parametrize("with_stray_tas_file", [False, True])
def test_value_metrics_read_the_target_variable(setup, monkeypatch, with_stray_tas_file):
    tmp_path, obs = setup
    module = load("bin/evaluation/compute_value_metrics.py")
    _configure(module, monkeypatch, tmp_path)
    _write_samples(tmp_path / "samples", obs)
    period = _period(module)
    _write_prediction(tmp_path / "pred", "tas_min", period, obs + 1.5, "unet_all_gcm_bc")
    if with_stray_tas_file:
        _write_prediction(tmp_path / "pred", "tas", period, obs + 50.0, "unet_all_gcm_bc")
    monkeypatch.setattr(module, "resolve_runtime_sample_dir", lambda *a, **k: tmp_path / "samples")
    monkeypatch.setattr(sys, "argv", ["compute_value_metrics.py", "--exp", "unit_exp", "--simu-test", "gcm_bc", "--startdate", START, "--enddate", END])

    module.main()

    result = pd.read_csv(tmp_path / "metrics" / "unit_exp" / "value_metrics_unit_exp_unet_all_gcm_bc.csv")
    assert result["bias"].iloc[0] == pytest.approx(1.5, abs=1e-4)


@pytest.mark.parametrize("with_stray_tas_file", [False, True])
def test_fast_daily_metrics_read_the_target_variable(setup, monkeypatch, with_stray_tas_file):
    tmp_path, obs = setup
    module = load("bin/evaluation/compute_test_metrics_day_fast.py")
    _configure(module, monkeypatch, tmp_path)
    monkeypatch.setattr(module, "DATASET_BC_DIR", tmp_path / "bc", raising=False)
    _write_samples(tmp_path / "bc" / "dataset_unit_exp_test_gcm_bc", obs)
    period = _period(module)
    _write_prediction(tmp_path / "pred", "tas_min", period, obs + 1.5, "unet_all_gcm_bc")
    if with_stray_tas_file:
        _write_prediction(tmp_path / "pred", "tas", period, obs + 50.0, "unet_all_gcm_bc")
    monkeypatch.setattr(sys, "argv", ["compute_test_metrics_day_fast.py", "--exp", "unit_exp", "--startdate", START, "--enddate", END])

    module.main()

    result = pd.read_csv(tmp_path / "metrics" / "unit_exp" / "mean_metrics" / "metrics_test_mean_daily_unit_exp_unet_all_gcm_bc.csv", index_col=0)
    assert result.loc["all", "bias_spatial_mean"] == pytest.approx(1.5, abs=1e-4)
