from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr


def load_module():
    module_path = Path(__file__).resolve().parents[1] / "bin/preprocessing/bias_correction_ibicus.py"
    spec = spec_from_file_location("bias_correction_ibicus", module_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _reference(var):
    return xr.Dataset(
        data_vars={var: (("lat", "lon"), np.array([[270.0, 271.0], [272.0, 273.0]]))},
        coords={"lat": [45.0, 46.0], "lon": [3.0, 4.0]},
    )


def test_build_corrected_dataset_keeps_the_variable_name():
    module = load_module()
    values = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    dates = np.array(["2003-01-01", "2003-01-02"], dtype="datetime64[ns]")

    corrected = module.build_corrected_dataset(_reference("tas_min"), "tas_min", values, dates)

    assert list(corrected.data_vars) == ["tas_min"]
    assert corrected["tas_min"].dims == ("time", "lat", "lon")
    np.testing.assert_array_equal(corrected["tas_min"].values, values)


def test_materialize_corrected_samples_reads_the_requested_variable(tmp_path, monkeypatch):
    module = load_module()
    corrected_ds = xr.Dataset(
        data_vars={"tas_min": (("time", "lat", "lon"), np.array([[[270.0, 271.0], [272.0, 273.0]]]))},
        coords={"time": np.array(["2003-01-01"], dtype="datetime64[ns]"), "lat": [45.0, 46.0], "lon": [3.0, 4.0]},
    )
    monkeypatch.setitem(module.CONFIG, "unit_test_exp", {"perfect_model_target_method": "conservative_normed"})
    monkeypatch.setattr(module, "reformat_as_target", lambda ds_day, **kwargs: ds_day)
    monkeypatch.setattr(
        module, "target_sample_for_date", lambda **kwargs: np.full((1, 2, 2), 7.0, dtype=np.float32)
    )

    module.materialize_corrected_samples(
        corrected_ds=corrected_ds,
        dates=corrected_ds.time.values,
        dataset_bc_dir=tmp_path,
        orog=xr.DataArray(np.full((2, 2), 42.0, dtype=np.float32), dims=("lat", "lon"), coords={"lat": [45.0, 46.0], "lon": [3.0, 4.0]}),
        target_file=tmp_path / "target.nc",
        domain=[0.0, 1.0, 0.0, 1.0],
        get_data=object(),
        exp="unit_test_exp",
        var="tas_min",
        ssp="ssp585",
        include_target=True,
    )

    sample = np.load(tmp_path / "sample_20030101.npz")
    np.testing.assert_array_equal(sample["x"][1], corrected_ds["tas_min"].isel(time=0).values.astype(np.float32))
    assert sample["y"].shape == (1, 2, 2)


def test_debiaser_is_built_with_the_name_ibicus_knows():
    module = load_module()
    with pytest.raises(ValueError, match="not known as variable"):
        module.CDFt.from_variable(variable="tas_min")
    assert module.CDFt.from_variable(variable=module.get_ibicus_name("tas_min")) is not None


def test_plot_labels_use_the_variable_and_its_unit(tmp_path):
    module = load_module()
    days = 1500
    x = np.linspace(260.0, 285.0, days)
    z = x + 0.5
    module.plot_tprofiles_short_range(x, x, z, title="t", savedir=tmp_path / "a.png", var="tas_min", simu="gcm")
    assert plt.gcf().axes[0].get_ylabel() == "Daily tas_min (K)"
    plt.close("all")

    dates = pd.date_range("2003-01-01", periods=24, freq="MS")
    vals = np.linspace(262.0, 288.0, 24)
    module.plot_seasonal_hist(vals, vals, vals + 0.3, dates, title="t", savedir=tmp_path / "b.png", var="tas_min", simu="gcm")
    labels = [ax.get_xlabel() for ax in plt.gcf().axes]
    plt.close("all")
    assert labels == ["tas_min (K)", "tas_min (K)"]
