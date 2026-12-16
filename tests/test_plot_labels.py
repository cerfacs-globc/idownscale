import numpy as np
import pytest

from iriscc.plot_labels import value_range, year_span


def test_year_span_from_datetime64_and_strings():
    assert year_span(np.array(["2003-01-01", "2018-12-31"], dtype="datetime64[ns]")) == "2003-2018"
    assert year_span(["2019-01-01", "2024-06-30", "2021-03-03"]) == "2019-2024"


def test_year_span_single_year_and_empty():
    assert year_span(["2020-01-01", "2020-12-31"]) == "2020"
    with pytest.raises(ValueError, match="at least one date"):
        year_span([])


def test_value_range_covers_every_array_and_ignores_nan():
    low, high = value_range(np.array([250.0, np.nan]), None, np.array([[290.0, 270.0]]))
    assert low < 250.0
    assert high > 290.0
    assert high - low < 45.0


def test_value_range_constant_data_still_has_width():
    low, high = value_range(np.full(4, 280.0))
    assert low < 280.0 < high


def test_value_range_needs_finite_values():
    with pytest.raises(ValueError, match="finite"):
        value_range(np.array([np.nan]))
