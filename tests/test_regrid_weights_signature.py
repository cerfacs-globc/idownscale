import numpy as np
import xarray as xr

from iriscc.datautils import _grid_signature


def _grid(lat, lon):
    return xr.Dataset(coords={"lat": lat, "lon": lon})


def test_signature_distinguishes_latitude_orientation():
    lat = np.linspace(38.0, 54.0, 50)
    lon = np.linspace(-6.0, 10.0, 60)
    north_up = _grid(lat[::-1], lon)
    south_up = _grid(lat, lon)
    assert _grid_signature(north_up) != _grid_signature(south_up)


def test_signature_distinguishes_longitude_orientation():
    lat = np.linspace(38.0, 54.0, 50)
    lon = np.linspace(-6.0, 10.0, 60)
    assert _grid_signature(_grid(lat, lon)) != _grid_signature(_grid(lat, lon[::-1]))


def test_signature_is_stable_for_identical_grids():
    lat = np.linspace(38.0, 54.0, 50)
    lon = np.linspace(-6.0, 10.0, 60)
    assert _grid_signature(_grid(lat, lon)) == _grid_signature(_grid(lat.copy(), lon.copy()))


def test_signature_handles_two_dimensional_coordinates():
    yy, xx = np.mgrid[0:20, 0:30]
    lat2d = 40.0 + 0.1 * yy
    lon2d = -5.0 + 0.1 * xx
    ds = xr.Dataset(coords={"lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)})
    flipped = xr.Dataset(coords={"lat": (("y", "x"), lat2d[::-1]), "lon": (("y", "x"), lon2d)})
    assert _grid_signature(ds).endswith("lata_lona")
    assert _grid_signature(flipped).endswith("latd_lona")
