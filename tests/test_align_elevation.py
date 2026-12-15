import numpy as np
import pytest
import xarray as xr

from iriscc.datautils import align_elevation_to_grid

LAT = np.linspace(40.0, 44.0, 9)
LON = np.linspace(0.0, 3.0, 7)


def _elevation(lat):
    yy = np.asarray(lat)[:, None] * np.ones(LON.size)[None, :]
    return xr.DataArray(yy * 10 + LON[None, :], coords={"lat": lat, "lon": LON}, dims=("lat", "lon"))


def _grid(lat=LAT, lon=LON):
    return xr.Dataset(coords={"lat": lat, "lon": lon})


def test_descending_elevation_is_reordered_to_ascending_grid():
    out = align_elevation_to_grid(_elevation(LAT[::-1]), _grid())
    assert np.array_equal(out, _elevation(LAT).values)


def test_ascending_elevation_is_unchanged():
    out = align_elevation_to_grid(_elevation(LAT), _grid())
    assert np.array_equal(out, _elevation(LAT).values)


def test_descending_target_grid_gives_descending_values():
    out = align_elevation_to_grid(_elevation(LAT), _grid(LAT[::-1].copy()))
    assert np.array_equal(out, _elevation(LAT).values[::-1])


def test_latitude_longitude_names_are_accepted():
    elev = _elevation(LAT[::-1]).rename({"lat": "latitude", "lon": "longitude"})
    out = align_elevation_to_grid(elev, _grid())
    assert np.array_equal(out, _elevation(LAT).values)


def test_different_coordinates_raise():
    with pytest.raises(KeyError):
        align_elevation_to_grid(_elevation(LAT + 0.5), _grid())


def test_non_1d_grid_raises():
    grid = xr.Dataset(coords={"lat": (("y", "x"), np.zeros((2, 2))), "lon": (("y", "x"), np.zeros((2, 2)))})
    with pytest.raises(ValueError, match="1-D"):
        align_elevation_to_grid(_elevation(LAT), grid)


def test_bare_array_is_refused_with_a_clear_message():
    import numpy as np
    import pytest
    import xarray as xr

    from iriscc.datautils import align_elevation_to_grid

    grid = xr.Dataset(coords={"lat": [45.0, 46.0], "lon": [3.0, 4.0]})
    with pytest.raises(TypeError, match="DataArray"):
        align_elevation_to_grid(np.zeros((2, 2)), grid)
