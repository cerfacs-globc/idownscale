import warnings

import numpy as np
import pytest

from iriscc.sample_alignment import SampleAlignmentError, check_sample_alignment


def _write_samples(directory, flip_predictor=False, n=12, shape=(90, 96)):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    elevation = 300 + 200 * np.sin(xx / 17) * np.cos(yy / 23) + 4.0 * yy
    for i in range(n):
        base = 280 + rng.normal(0, 2) - 0.006 * elevation - 0.05 * yy
        target = (base + rng.normal(0, 0.5, shape)).astype("float32")
        predictor = base + rng.normal(0, 0.3, shape)
        if flip_predictor:
            predictor = np.flipud(predictor)
        x = np.stack([elevation, predictor]).astype("float32")
        np.savez(directory / f"sample_2003{(i // 28) + 1:02d}{(i % 28) + 1:02d}.npz", x=x, y=target[None])


def test_aligned_samples_pass(tmp_path):
    _write_samples(tmp_path)
    result = check_sample_alignment(tmp_path)
    assert result["ok"]
    assert result["best"] == "identity"
    assert result["correlations"]["identity"] > 0.9


def test_vertically_flipped_predictor_is_detected(tmp_path):
    _write_samples(tmp_path, flip_predictor=True)
    result = check_sample_alignment(tmp_path)
    assert not result["ok"]
    assert result["best"] == "flipud"
    assert "flipud" in result["message"]


def test_raise_on_failure(tmp_path):
    _write_samples(tmp_path, flip_predictor=True)
    with pytest.raises(SampleAlignmentError):
        check_sample_alignment(tmp_path, raise_on_failure=True)


def test_missing_samples_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        check_sample_alignment(tmp_path)


def test_target_dir_allows_checking_inputs_without_target(tmp_path):
    phase1 = tmp_path / "phase1"
    test_inputs = tmp_path / "test"
    phase1.mkdir()
    test_inputs.mkdir()
    _write_samples(phase1)
    for f in sorted(phase1.glob("sample_*.npz")):
        with np.load(f) as data:
            x = data["x"].copy()
        x[1] = np.flipud(x[1])
        np.savez(test_inputs / f.name, x=x, y=np.zeros((1, 1, 1), dtype="float32"))
    result = check_sample_alignment(test_inputs, target_dir=phase1)
    assert not result["ok"]
    assert result["best"] == "flipud"


def test_masked_cells_do_not_raise_runtime_warnings(tmp_path):
    """Cells that are NaN in every sample (outside the target footprint) are expected, not a warning."""
    _write_samples(tmp_path)
    for path in tmp_path.glob("sample_*.npz"):
        with np.load(path) as data:
            x, y = data["x"].copy(), data["y"].copy()
        x[:, :10, :] = np.nan
        y[:, :10, :] = np.nan
        np.savez(path, x=x, y=y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = check_sample_alignment(tmp_path)
    assert result["ok"]
