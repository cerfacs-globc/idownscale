"""Checkpoints trained before init_features existed must still load, whatever their width."""

import pytorch_lightning as pl
import pytest
import torch

from iriscc.inference import load_trained_module
from iriscc.lightning_module import IRISCCLightningModule


def _hparams(**extra):
    base = {
        "model": "unet", "fill_value": 0.0, "in_channels": 2, "img_size": [64, 64], "dropout": 0.0,
        "sample_dir": "/tmp",  # noqa: S108 (a config value, nothing is created there) "learning_rate": 1e-3,
    }
    base.update(extra)
    return base


def _write_checkpoint(path, width, record_width):
    module = IRISCCLightningModule(_hparams(init_features=width, runs_dir=str(path.parent)))
    recorded = _hparams(runs_dir=str(path.parent))
    if record_width:
        recorded["init_features"] = width
    torch.save(
        {"state_dict": module.state_dict(), "hyper_parameters": {"hparams": recorded}, "pytorch-lightning_version": pl.__version__},
        path,
    )


@pytest.mark.parametrize("width", [16, 32])
def test_checkpoint_without_recorded_width_loads_with_the_width_of_its_weights(tmp_path, width):
    ckpt = tmp_path / f"legacy_{width}.ckpt"
    _write_checkpoint(ckpt, width, record_width=False)
    module, hparams = load_trained_module(ckpt)
    assert hparams["init_features"] == width
    assert module.model.encoder1[0].weight.shape[0] == width


def test_recorded_width_is_not_overridden(tmp_path):
    ckpt = tmp_path / "recorded_16.ckpt"
    _write_checkpoint(ckpt, 16, record_width=True)
    module, hparams = load_trained_module(ckpt)
    assert hparams["init_features"] == 16
    assert module.model.encoder1[0].weight.shape[0] == 16
