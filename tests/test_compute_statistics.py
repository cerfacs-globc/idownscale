import importlib
import json
import runpy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest


def load_compute_statistics_module():
    module_path = Path(__file__).resolve().parents[1] / "bin" / "preprocessing" / "compute_statistics.py"
    spec = spec_from_file_location("compute_statistics", module_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_update_statistics_skips_all_nan_input():
    module = load_compute_statistics_module()

    result = module.update_statistics(1.0, 2.0, 3, 4.0, 5.0, np.array([np.nan, np.nan]))

    assert result == (1.0, 2.0, 3, 4.0, 5.0)


def test_resolve_split_index_raises_with_available_range(tmp_path):
    module = load_compute_statistics_module()
    dataset = np.array(
        [
            str((tmp_path / "sample_20200504.npz").resolve()),
            str((tmp_path / "sample_20241231.npz").resolve()),
        ]
    )

    with pytest.raises(ValueError, match=r"Available sample range is 20200504\.\.20241231"):
        module.resolve_split_index(dataset, tmp_path, "20030101", "train")


def test_validate_split_order_requires_strictly_increasing_indices():
    module = load_compute_statistics_module()

    with pytest.raises(ValueError, match="Expected train < val < test"):
        module.validate_split_order(10, 10, 20)


@pytest.mark.parametrize(
    ("input_var", "overrides", "log_applied"),
    [("pr", None, True), ("prc", {"prc": {"kind": "precipitation", "unit": "mm/day"}}, True), ("tas_min", None, False)],
)
def test_statistics_log_transform_follows_the_variable_kind(tmp_path, monkeypatch, input_var, overrides, log_applied):
    settings = importlib.import_module("iriscc.settings")
    if overrides is not None:
        monkeypatch.setattr(settings, "VARIABLE_OVERRIDES", overrides, raising=False)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    rng = np.random.default_rng(1)
    x_values = []
    for day in range(1, 9):
        x = np.stack([rng.uniform(0, 500, (4, 5)), rng.uniform(0.0, 30.0, (4, 5))]).astype(np.float32)
        y = rng.uniform(0.0, 30.0, (1, 4, 5)).astype(np.float32)
        np.savez(dataset_dir / f"sample_2001010{day}.npz", x=x, y=y)
        x_values.append(x[1])
    monkeypatch.setitem(
        settings.CONFIG,
        "unit_stats_exp",
        {
            "channels": ["elevation", f"{input_var} input", f"{input_var} target"],
            "target_vars": [input_var],
            "dataset": dataset_dir,
            "train_split_dates": ["20010101", "20010104", "20010107"],
        },
    )
    script = Path(__file__).resolve().parents[1] / "bin" / "preprocessing" / "compute_statistics.py"
    monkeypatch.setattr("sys.argv", [str(script), "--exp", "unit_stats_exp", "--dataset_dir", str(dataset_dir)])

    runpy.run_path(str(script), run_name="__main__")

    stats = json.loads((dataset_dir / "statistics.json").read_text())
    train_inputs = np.stack(x_values[:3]).astype(np.float64)
    expected = np.log10(1 + train_inputs) if log_applied else train_inputs
    assert stats[f"{input_var} input"]["mean"] == pytest.approx(float(expected.mean()), rel=1e-6)
    assert stats[f"{input_var} input"]["max"] == pytest.approx(float(expected.max()), rel=1e-6)
