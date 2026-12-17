import numpy as np
import pytest
import xarray as xr

from bin.preprocessing.aladin_reformat_target import _set_registry_units


@pytest.mark.parametrize(
    ("variable", "expected"),
    [("tas", "K"), ("tas_min", "K"), ("pr", "mm/day")],
)
def test_set_registry_units(variable, expected):
    dataset = xr.Dataset({variable: ("time", np.array([1.0]))})

    _set_registry_units(dataset, variable)

    assert dataset[variable].attrs["units"] == expected
