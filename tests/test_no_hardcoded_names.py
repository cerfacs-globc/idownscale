import numpy as np
import pytest
import xarray as xr

from iriscc.datautils import Data, mask_reference_variable


def _ds(**vars_):
    return xr.Dataset({k: (("lat", "lon"), np.array([[1.0, np.nan], [2.0, 3.0]])) for k in vars_})


def test_mask_var_inferred_when_single_variable():
    assert mask_reference_variable(_ds(tas_min=1)) == "tas_min"


def test_mask_var_explicit_wins():
    assert mask_reference_variable(_ds(a=1, b=1), "b") == "b"


def test_mask_var_ambiguous_raises():
    with pytest.raises(ValueError, match="pass mask_var"):
        mask_reference_variable(_ds(a=1, b=1))


def test_mask_var_missing_raises():
    with pytest.raises(ValueError, match="not in the target"):
        mask_reference_variable(_ds(a=1), "zzz")


def test_gcm_source_required():
    with pytest.raises(ValueError, match="no GCM source"):
        Data().get_gcm_dataset("tas", None)
