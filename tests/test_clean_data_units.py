import numpy as np
import pytest

from iriscc.datautils import Data


def _clean(var, vals, **kw):
    return Data.clean_data(object(), np.array(vals, dtype=float), var, **kw)


@pytest.mark.parametrize("var", ["tas", "tas_min", "tasmax"])
def test_temperature_uses_declared_units_not_magnitude(var):
    assert _clean(var, [-5.0, 3.0], units="K").tolist() == [-5.0, 3.0]
    assert _clean(var, [250.0, 260.0], units="degC").tolist() == [523.15, 533.15]
    assert _clean(var, [10.0], units="degree_Celsius")[0] == pytest.approx(283.15)


def test_temperature_unknown_units_falls_back_with_warning():
    with pytest.warns(UserWarning, match="not recognised"):
        assert _clean("tas_min", [10.0]).tolist() == [283.15]


def test_precipitation_units():
    assert _clean("pr", [1e-5], units="kg m-2 s-1")[0] == pytest.approx(0.864)
    assert _clean("pr", [2.0], units="mm/day", data_type="gcm")[0] == 2.0
    with pytest.warns(UserWarning, match="no units attribute"):
        assert _clean("pr", [1e-5], data_type="gcm")[0] == pytest.approx(0.864)
