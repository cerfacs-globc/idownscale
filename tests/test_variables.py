import numpy as np
import pytest

import importlib

from iriscc.datautils import Data, return_unit
from iriscc.variables import (
    DEFAULT_LAPSE_RATE,
    get_lapse_rate,
    get_unit,
    get_variable_spec,
    is_temperature,
)


@pytest.fixture
def overrides(monkeypatch):
    def _set(value):
        # Resolve at call time: other tests may swap iriscc.settings in sys.modules.
        settings = importlib.import_module("iriscc.settings")
        monkeypatch.setattr(settings, "VARIABLE_OVERRIDES", value, raising=False)

    return _set


@pytest.mark.parametrize("var", ["tas", "tasmin", "tasmax", "tas_min", "tas_max", "tas_mean"])
def test_temperature_variables_share_unit_and_lapse_rate(var):
    assert is_temperature(var)
    assert get_unit(var) == "K"
    assert get_lapse_rate(var) == DEFAULT_LAPSE_RATE


@pytest.mark.parametrize("var", ["pr", "sfcWind", "psl"])
def test_other_variables_get_no_lapse_correction(var):
    assert not is_temperature(var)
    assert get_lapse_rate(var) is None


def test_unknown_variable_raises_with_hint():
    with pytest.raises(ValueError, match="VARIABLE_OVERRIDES"):
        get_unit("tdps")
    with pytest.raises(ValueError, match="Unknown variable"):
        return_unit("tdps")


def test_unknown_variable_is_lenient_when_not_strict():
    assert get_variable_spec("tdps", strict=False) is None
    assert get_lapse_rate("tdps") is None
    assert not is_temperature("tdps")


def test_new_variable_can_be_declared_from_settings(overrides):
    overrides({"tdps": {"kind": "temperature", "unit": "K", "lapse_rate": 0.005}})
    assert is_temperature("tdps")
    assert get_unit("tdps") == "K"
    assert get_lapse_rate("tdps") == 0.005


def test_partial_override_of_a_registered_variable(overrides):
    overrides({"tas_min": {"lapse_rate": None}})
    assert is_temperature("tas_min")
    assert get_lapse_rate("tas_min") is None
    assert get_lapse_rate("tas_max") == DEFAULT_LAPSE_RATE


def test_new_variable_needs_kind_and_unit(overrides):
    overrides({"tdps": {"lapse_rate": 0.005}})
    with pytest.raises(ValueError, match="must define kind, unit"):
        get_unit("tdps")


def test_clean_data_converts_celsius_for_any_temperature_variable():
    data = Data()
    out = data.clean_data(np.array([10.0, 12.0]), "tas_min")
    assert out == pytest.approx([283.15, 285.15])
    kelvin = data.clean_data(np.array([283.0, 285.0]), "tasmax")
    assert kelvin == pytest.approx([283.0, 285.0])


def test_clean_data_leaves_unregistered_variables_untouched():
    data = Data()
    values = np.array([1.0, 2.0])
    assert data.clean_data(values.copy(), "tdps") == pytest.approx(values)


def test_clean_data_precipitation_unchanged():
    data = Data()
    out = data.clean_data(np.array([-1.0, 2.0]), "pr", data_type="gcm")
    assert out == pytest.approx([0.0, 2.0 * 3600 * 24])
