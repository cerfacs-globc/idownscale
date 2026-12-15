import numpy as np
import pytest

from iriscc.datautils import mask_to_target_footprint


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_same_shape_matches_the_former_expression(dtype):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(5, 7)).astype(dtype)
    target = rng.normal(size=(5, 7))
    target[1, 2] = np.nan
    target[4, 6] = np.nan

    result = mask_to_target_footprint(data, target, "elevation")
    expected = np.where(np.isnan(target), np.nan, data)

    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)
    assert np.isnan(result[1, 2])
    assert np.isnan(result[4, 6])


def test_mismatch_names_both_shapes_and_the_source():
    data = np.zeros((1226, 1228))
    target = np.zeros((1228, 1228))

    with pytest.raises(ValueError, match="elevation") as error:
        mask_to_target_footprint(data, target, "elevation", source="/some/elevation.nc", target_label="target (custom_obs)")

    message = str(error.value)
    assert "elevation" in message
    assert "(1226, 1228)" in message
    assert "(1228, 1228)" in message
    assert "/some/elevation.nc" in message
    assert "target (custom_obs)" in message


def test_mismatch_in_one_dimension_only_is_still_refused():
    with pytest.raises(ValueError, match="Grid mismatch"):
        mask_to_target_footprint(np.zeros((4, 5)), np.zeros((4, 6)), "tas_min")
