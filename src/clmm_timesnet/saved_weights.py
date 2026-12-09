"""Reuse weights saved by the q1350 observed-sensor run instead of training again.

The q1350 runner saved one ``weights.pt`` per dataset, seed and trainable model. The training routines are
replaced by functions that build the same network, load the saved weights and report the loaded network to the
existing early-stopping callback exactly once. All remaining steps (healthy-reference calibration, whitening
statistics, Local Scan references, scoring) run unchanged on the restored networks.
"""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from . import early_stop_baselines, post_block_audit
from .models.backbone import TimesNet, timesnet_config
from .targeted_checkpoints import make_network

BASELINE = "timesnet_native"
_CURRENT = {}


def weights_path(root, seed, dataset, model):
    return Path(root) / f"seed_{seed}" / dataset / model / "weights.pt"


def load_package(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _package(model):
    package = _CURRENT.get("package")
    if package is None or package["method"] != model:
        raise RuntimeError(f"Saved weights for {model} are not active")
    return package


def _check_shape(package, values):
    channels, length = values.shape[1:]
    if len(package["channels"]) != channels or package["points"] != length:
        raise ValueError(f"Saved weights are for {len(package['channels'])} channels and {package['points']} points, "
                         f"not {channels} and {length}")


def _restore_timesnet(fit, epochs, batch_size, device, epoch_callback=None):
    package = _package(BASELINE)
    _check_shape(package, fit)
    channels, length = fit.shape[1:]
    config = timesnet_config(channels, length)
    if vars(config) != package["config"]:
        raise ValueError("Saved TimesNet configuration differs from the current one")
    model = TimesNet(config).to(device)
    model.load_state_dict(package["backbone"], strict=True)
    model.eval().requires_grad_(False)
    if epoch_callback is not None:
        epoch_callback(1, 0.0, model)
    return model


def _restore_tranad(source, values, epochs, batch_size, device, epoch_callback=None):
    package = _package("tranad")
    _check_shape(package, values)
    normalizer = source.FitMinMax(values)
    model = source.TranAD(*values.shape[1:]).to(device)
    model.load_state_dict(package["backbone"], strict=True)
    model.eval().requires_grad_(False)
    if epoch_callback is not None:
        epoch_callback(1, 0.0, model, transform=normalizer.transform)


def _restore_scorer(source, name, values, epochs, batch_size, device, epoch_callback=None, *, score_batch_size=None):
    package = _package(name)
    _check_shape(package, values)
    channels, length = values.shape[1:]
    network = make_network(source, name, channels, length, package["config"])
    network.load_state_dict(package["backbone"], strict=True)
    network.to(device).eval().requires_grad_(False)
    if epoch_callback is not None:
        if name == "scatterad":
            epoch_callback(1, 0.0, network, edges=package["edges"].to(device))
        else:
            epoch_callback(1, 0.0, network)


def _restore_adapter(self, raw, seed, args, group):
    package = _package(BASELINE)
    self.adapter.load_state_dict(package["adapter"], strict=True)
    self.adapter.eval().requires_grad_(False)
    monitor = getattr(args, "adapter_epoch_callback", None)
    if monitor is not None:
        for rate in post_block_audit.RATES:
            monitor(self, dict(group=group, epoch=1, rate=rate, observed_mse=0.0))


@contextmanager
def use_saved_weights(package):
    """Patch the training entry points for one model, then restore them."""
    patches = [(early_stop_baselines, "fit_timesnet", _restore_timesnet),
               (early_stop_baselines, "fit_tranad", _restore_tranad),
               (early_stop_baselines, "fit_scorer", _restore_scorer),
               (post_block_audit.ResidualAudit, "fit", _restore_adapter)]
    originals = [getattr(owner, name) for owner, name, _ in patches]
    _CURRENT["package"] = package
    try:
        for owner, name, replacement in patches:
            setattr(owner, name, replacement)
        yield
    finally:
        for (owner, name, _), original in zip(patches, originals, strict=True):
            setattr(owner, name, original)
        _CURRENT.clear()


def check_pca(block, package):
    """PCA has no training randomness; the refitted components must equal the saved ones."""
    scorer, _, _ = block.models["pca_spe"]
    saved = package["pca"]
    np.testing.assert_allclose(np.abs(scorer.state.components_[:5]), np.abs(saved["components_"].numpy()[:5]),
                               rtol=1e-3, atol=1e-5)
