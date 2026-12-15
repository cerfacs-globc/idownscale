import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from iriscc.lightning_module import get_model
from iriscc.loss import MaskedMSELoss

ROOT = Path(__file__).resolve().parents[1]


def _n_params(model):
    return sum(p.numel() for p in model.parameters())


def test_unet_width_is_a_parameter_and_defaults_to_32():
    default = get_model("unet", in_channels=2, out_channels=1, img_size=(32, 32))
    explicit32 = get_model("unet", in_channels=2, out_channels=1, img_size=(32, 32), init_features=32)
    narrow = get_model("unet", in_channels=2, out_channels=1, img_size=(32, 32), init_features=16)
    assert _n_params(default) == _n_params(explicit32)
    assert _n_params(narrow) < _n_params(default)


def test_masked_mse_unchanged_when_valid_pixels_exist():
    loss = MaskedMSELoss(ignore_value=0.0)
    y = torch.tensor([[0.0, 2.0], [4.0, 0.0]])
    y_hat = torch.tensor([[9.0, 3.0], [2.0, 9.0]])
    expected = torch.sqrt(torch.tensor((1.0 + 4.0) / 2))
    assert torch.isclose(loss(y_hat, y), expected)


def test_masked_mse_empty_batch_is_zero_and_backward_works():
    loss = MaskedMSELoss(ignore_value=0.0)
    y = torch.zeros(2, 4, 4)
    y_hat = torch.randn(2, 4, 4, requires_grad=True)
    value = loss(y_hat, y)
    assert value.item() == 0.0
    assert not torch.isnan(value)
    value.backward()
    assert torch.all(y_hat.grad == 0)


def _train_module():
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "bin" / "training" / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.append(str(ROOT))
    spec.loader.exec_module(module)
    return module


def test_train_parser_has_width_and_checkpoint_options(monkeypatch):
    train = _train_module()
    monkeypatch.setattr(sys, "argv", ["train.py"])
    args = train.parse_args()
    assert args.init_features == 32
    assert args.ckpt_path is None
    assert args.seed is None
    monkeypatch.setattr(sys, "argv", ["train.py", "--init-features", "16", "--ckpt-path", "x.ckpt", "--seed", "3"])
    args = train.parse_args()
    assert (args.init_features, args.ckpt_path, args.seed) == (16, "x.ckpt", 3)


def test_missing_checkpoint_is_refused(monkeypatch):
    train = _train_module()
    monkeypatch.setattr(sys, "argv", ["train.py", "--ckpt-path", "/nonexistent/x.ckpt"])
    with pytest.raises(FileNotFoundError):
        train.main()
