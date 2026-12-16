import importlib

from iriscc.hparams import IRISCCHyperParameters
from iriscc.settings import CONFIG
from iriscc.variables import get_variable_spec


def test_hparams_initialization():
    hparams = IRISCCHyperParameters()
    assert hparams.fill_value == 0.0
    assert hparams.loss == "masked_mse"
    assert hparams.exp == "exp5/unet_all"


def test_hparams_sample_dir_override(tmp_path):
    hparams = IRISCCHyperParameters(sample_dir=tmp_path)
    assert hparams.sample_dir == tmp_path
    assert hparams.statistics_dir == tmp_path


def test_hparams_statistics_dir_override(tmp_path):
    sample_dir = tmp_path / "samples"
    stats_dir = tmp_path / "stats"
    hparams = IRISCCHyperParameters(sample_dir=sample_dir, statistics_dir=stats_dir)
    assert hparams.sample_dir == sample_dir
    assert hparams.statistics_dir == stats_dir


def test_loss_follows_the_variable_kind_not_its_name(monkeypatch):
    base = dict(CONFIG["exp5"])
    monkeypatch.setitem(CONFIG, "unit_tmin", {**base, "target_vars": ["tas_min"]})
    monkeypatch.setitem(CONFIG, "unit_pr", {**base, "target_vars": ["pr"]})
    assert IRISCCHyperParameters(exp="unit_tmin").loss == "masked_mse"
    assert IRISCCHyperParameters(exp="unit_pr").loss == "masked_gamma_mae"
    assert get_variable_spec("pr")["kind"] == "precipitation"


def test_loss_for_a_precipitation_variable_declared_in_the_settings(monkeypatch):
    settings = importlib.import_module("iriscc.settings")
    monkeypatch.setattr(settings, "VARIABLE_OVERRIDES", {"prc": {"kind": "precipitation", "unit": "mm/day"}}, raising=False)
    monkeypatch.setitem(CONFIG, "unit_prc", {**CONFIG["exp5"], "target_vars": ["prc"]})
    assert IRISCCHyperParameters(exp="unit_prc").loss == "masked_gamma_mae"
