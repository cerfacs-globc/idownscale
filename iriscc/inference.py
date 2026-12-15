"""
Shared helpers for loading trained Lightning modules and running inference.
"""

from __future__ import annotations

from pathlib import Path

import torch

from iriscc.lightning_module import IRISCCLightningModule
from iriscc.lightning_module_ddpm import IRISCCCDDPMLightningModule


def _infer_unet_width(state_dict: dict) -> int | None:
    """Width of a unet/miniunet read from the first encoder convolution, shape [width, in_channels, 3, 3]."""
    for key, value in state_dict.items():
        if key.startswith("model.encoder1.") and key.endswith(".weight") and getattr(value, "ndim", 0) == 4:
            return int(value.shape[0])
    return None


def load_trained_module(checkpoint_path: str | Path, device: str | torch.device = "cpu"):
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hyper_parameters = checkpoint.get("hyper_parameters", {})
    hparams = hyper_parameters.get("hparams", hyper_parameters)
    model_name = hparams.get("model", "unet")
    module_cls = IRISCCCDDPMLightningModule if model_name == "cddpm" else IRISCCLightningModule

    load_kwargs = {}
    if model_name in ("unet", "miniunet") and "init_features" not in hparams:
        width = _infer_unet_width(checkpoint.get("state_dict", {}))
        if width is not None:
            # Checkpoints trained before the width became a parameter do not record it: read it from the weights.
            hparams = {**hparams, "init_features": width}
            load_kwargs["hparams"] = hparams
            print(f"[inference] init_features not recorded in the checkpoint: using {width}, read from the weights.", flush=True)

    module = module_cls.load_from_checkpoint(
        checkpoint_path,
        map_location=device,
        weights_only=False,
        **load_kwargs,
    )
    module.to(device)
    module.eval()

    if model_name == "cddpm":
        module.model.set_device(str(device))

    return module, hparams


def predict_tensor(module, x: torch.Tensor, hparams: dict, device: str | torch.device, num_samples: int = 1):
    model_name = hparams.get("model", "unet")
    with torch.no_grad():
        if model_name == "cddpm":
            draws = [
                module.model.sampling(
                    start_t=module.model.n_steps,
                    conditioning_image=x.to(device),
                    eta=None,
                )
                for _ in range(max(1, int(num_samples)))
            ]
            if len(draws) == 1:
                return draws[0]
            return torch.stack(draws, dim=0).mean(dim=0)
        return module(x.to(device))
