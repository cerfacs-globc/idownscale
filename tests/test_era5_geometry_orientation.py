import numpy as np
import xarray as xr

from iriscc.datautils import _standardize_geometry_by_name


def _era5_like(descending=True):
    lat = np.linspace(54.0, 38.0, 9) if descending else np.linspace(38.0, 54.0, 9)
    lon = np.linspace(-6.0, 10.0, 7)
    data = np.repeat(lat[:, None], lon.size, axis=1)
    return xr.Dataset(
        {"t2m": (("latitude", "longitude"), data)},
        coords={"latitude": lat, "longitude": lon},
    )


def test_era5_geometry_is_ascending_for_native_descending_input():
    out = _standardize_geometry_by_name(_era5_like(descending=True), "era5")
    assert out.lat.values[0] < out.lat.values[-1]
    # values must follow their latitude labels (no relabel-only flip)
    assert np.allclose(out["t2m"].values[:, 0], out.lat.values)


def test_era5_geometry_is_ascending_for_ascending_input():
    out = _standardize_geometry_by_name(_era5_like(descending=False), "era5")
    assert out.lat.values[0] < out.lat.values[-1]
    assert np.allclose(out["t2m"].values[:, 0], out.lat.values)
