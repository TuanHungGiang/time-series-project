"""Baselines trained and scored the way their official code does.

Every deep baseline uses its official architecture, input length, optimiser,
learning-rate schedule, epoch budget and checkpoint rule. The only change made
on purpose is the training batch size, which is a command-line value shared by
all models.

The official settings come from:

* TimesNet: Time-Series-Library ``scripts/anomaly_detection/PSM/TimesNet.sh`` and
  ``run.py`` defaults (Adam 1e-4, ``lradj=type1``, early stopping patience 3).
* ModernTCN: ``ModernTCN-detection/scripts/SWaT.sh`` and ``run.py`` defaults.
* TranAD: ``src/models.py`` and ``main.py`` (AdamW 1e-4, StepLR(5, 0.9), five epochs,
  window 10, epoch-weighted two-phase loss, input min-max scaled on training data).
* ScatterAD: ``scripts/MSL.sh`` and ``solver.py`` (Adam 1e-4, ten epochs, window 110,
  temporal edges of radius 1, hidden size 512, two GAT layers).
* CNN-AE 1D: the Keras example (288-step sequences, Adam 1e-3, up to 50 epochs,
  early stopping patience 5 on validation loss, MSE training and MAE scoring).

Shared protocol, applied to every model:

* Inputs are z-scored per channel on the healthy fit windows, as the official
  loaders do with ``StandardScaler`` on the training split.
* Training uses every sub-window of the healthy fit windows at stride 1, as the
  official training loaders do. The healthy reference windows play the role of
  the official validation split.
* A 1,024-sample window is scored by tiling it with non-overlapping sub-windows
  (the official test loaders use stride = window); the final tile is aligned
  to the window end. Per-time-step scores are averaged where tiles overlap and
  then over time, giving one damage index per window.
* A missing channel is set to zero after z-scoring (the healthy mean). The
  damage index averages error only over the channels that are still measured.
* Each 1,024-sample window is scored on its own, so no score depends on which
  other windows were in the batch (TimesNet picks its periods from the batch).
"""

from dataclasses import dataclass, field
import math
from types import SimpleNamespace
import time

import numpy as np
from sklearn.decomposition import PCA
import torch
from torch import nn

from .data.hellbridge import Normalizer
from .models import cnn_ae_1d
from .models.backbone import seed_everything
from .models.timesnet import Model as TimesNet


@dataclass(frozen=True)
class Recipe:
    length: int
    optimizer: str
    lr: float
    epochs: int
    selection: str          # "best_val" (TSLib EarlyStopping) or "last" (official saves the final epoch)
    patience: int | None
    schedule: str           # "type1", "steplr_5_0.9" or "constant"
    source: str
    official_batch: int
    extra: dict = field(default_factory=dict)


RECIPES = {
    "timesnet": Recipe(100, "adam", 1e-4, 3, "best_val", 3, "type1",
                       "Time-Series-Library scripts/anomaly_detection/PSM/TimesNet.sh", 128,
                       dict(d_model=64, d_ff=64, e_layers=2, top_k=3, num_kernels=6, dropout=0.1)),
    "moderntcn": Recipe(100, "adam", 3e-4, 2, "best_val", 10, "type1",
                        "ModernTCN-detection/scripts/SWaT.sh", 128,
                        dict(patch_size=8, patch_stride=4, num_blocks=[3], large_size=[51], small_size=[5],
                             dims=[128], dw_dims=[256], ffn_ratio=1, dropout=0.1, head_dropout=0.0,
                             revin=1, affine=0, subtract_last=0)),
    "tranad": Recipe(10, "adamw", 1e-4, 5, "last", None, "steplr_5_0.9",
                     "TranAD src/models.py + main.py (num_epochs=5)", 128),
    "scatterad": Recipe(110, "adam", 1e-4, 10, "last", None, "constant",
                        "ScatterAD scripts/MSL.sh + solver.py", 128,
                        dict(hidden=512, layers=2, edge_radius=1)),
    "cnn_ae_1d": Recipe(288, "adam_keras", 1e-3, 50, "last", 5, "constant",
                        "keras-io examples/timeseries/timeseries_anomaly_detection.py", 128),
}


def tile_starts(points, length):
    starts = list(range(0, points - length + 1, length))
    if starts[-1] != points - length:
        starts.append(points - length)
    return np.asarray(starts)


def tile_counts(points, length):
    counts = np.zeros(points)
    for start in tile_starts(points, length):
        counts[start:start + length] += 1
    return counts


class SubWindows:
    """Index every stride-1 sub-window of [N, C, T] without copying it."""

    def __init__(self, values, length, stride=1):
        self.values = values
        self.length = length
        starts = np.arange(0, values.shape[-1] - length + 1, stride)
        self.index = np.stack(np.meshgrid(np.arange(len(values)), starts, indexing="ij"), -1).reshape(-1, 2)

    def __len__(self):
        return len(self.index)

    def batch(self, rows):
        window, start = self.index[rows, 0], self.index[rows, 1]
        offsets = torch.as_tensor(start, device=self.values.device)[:, None] + torch.arange(
            self.length, device=self.values.device)
        picked = self.values[torch.as_tensor(window, device=self.values.device)]        # B, C, T
        return torch.gather(picked, 2, offsets[:, None, :].expand(-1, picked.shape[1], -1))


def type1_lr(base, epoch):
    """Official ``adjust_learning_rate(optimizer, epoch + 1, args)`` with lradj=type1.

    TSLib calls it with the 1-based number of the epoch that just finished, so the
    first two epochs run at the base rate and the rate halves after that.
    """
    return base * (0.5 ** (epoch - 1))


class OfficialDeepBaseline:
    """Train once on healthy fit windows, then score any channel subset."""

    def __init__(self, name, fit, ref, seed, device, batch_size, log=None, dataset="",
                 max_epochs=None, patience=None):
        self.name = name
        # Shared budget: every model may run up to ``max_epochs`` and stops after
        # ``patience`` epochs without a lower healthy-validation loss; the best
        # epoch is restored. ``None`` keeps the official epochs and checkpoint rule.
        self.max_epochs = max_epochs
        self.patience = patience
        self.recipe = RECIPES[name]
        self.columns = (name,)
        self.device = device
        self.dataset = dataset
        self.scaler = Normalizer.fit(fit)
        xfit, xref = self.scaler.transform(fit), self.scaler.transform(ref)
        self.channels, self.points = xfit.shape[1:]
        if name == "tranad":
            # TranAD preprocess.normalize3: (x - min) / (max - min + 1e-4), statistics from training data.
            self.low = xfit.min(axis=(0, 2), keepdims=True)
            self.span = xfit.max(axis=(0, 2), keepdims=True) - self.low + 1e-4
        seed_everything(seed)
        self.model = self.build().to(device)
        if name == "scatterad":
            self.edges = self.edge_index(self.recipe.length, self.recipe.extra["edge_radius"])
        self.batch_size = batch_size
        self.log = log if log is not None else []
        started = time.perf_counter()
        self.train(self.native(xfit), self.native(xref), seed)
        self.train_seconds = time.perf_counter() - started
        self.parameters = sum(p.numel() for p in self.model.parameters())

    # ----- construction -------------------------------------------------
    def build(self):
        c, r = self.channels, self.recipe
        if self.name == "timesnet":
            return TimesNet(SimpleNamespace(
                task_name="anomaly_detection", seq_len=r.length, label_len=0, pred_len=0,
                enc_in=c, c_out=c, embed="timeF", freq="h", **r.extra))
        if self.name == "moderntcn":
            from .third_party.moderntcn.ModernTCN import Model
            return Model(SimpleNamespace(
                task_name="anomaly_detection", seq_len=r.length, pred_len=0, enc_in=c, stem_ratio=6,
                downsample_ratio=2, small_kernel_merged=False, use_multi_scale=False, freq="h",
                individual=0, kernel_size=25, decomposition=0, **r.extra))
        if self.name == "tranad":
            from .third_party.tranad import TranAD
            return TranAD(c, lr=r.lr)
        if self.name == "scatterad":
            from .third_party.scatterad import Model
            return Model(input_dim=c, hidden_dim=r.extra["hidden"], num_layers=r.extra["layers"])
        if self.name == "cnn_ae_1d":
            return cnn_ae_1d.ConvAutoencoder1D(c)
        raise KeyError(self.name)

    def edge_index(self, length, radius):
        pairs = [(i, j) for i in range(length) for j in range(max(0, i - radius), min(length, i + radius + 1))
                 if i != j]
        return torch.as_tensor(pairs, dtype=torch.long, device=self.device).t().contiguous()

    def native(self, values):
        """z-scored [N, C, T] array -> tensor in the model's own input scale."""
        if self.name == "tranad":
            values = (values - self.low) / self.span
        return torch.as_tensor(np.ascontiguousarray(values, dtype=np.float32), device=self.device)

    # ----- one forward pass on sub-windows [B, C, L] --------------------
    def graph(self, batch):
        size, channels, length = batch.shape
        nodes = batch.transpose(1, 2).reshape(size * length, channels)
        offsets = (torch.arange(size, device=self.device) * length)[:, None, None]
        edges = (self.edges[None] + offsets).transpose(0, 1).reshape(2, -1)
        return nodes, edges

    def tranad_windows(self, series):
        """Official convert_to_windows for one series [T, C]: the 10 samples ending at t (first value repeated)."""
        w = self.recipe.length
        padded = torch.cat([series[:1].expand(w, -1), series], 0)
        # Official window i is data[i-w:i]: it ends one step before i, and its last row is the target.
        return padded.unfold(0, w, 1)[:-1].permute(2, 0, 1)        # w, T, C

    def loss(self, batch, epoch):
        if self.name in ("timesnet", "moderntcn"):
            x = batch.transpose(1, 2)
            return nn.functional.mse_loss(self.model(x, None, None, None), x)
        if self.name == "cnn_ae_1d":
            return nn.functional.mse_loss(self.model(batch), batch)
        if self.name == "scatterad":
            nodes, edges = self.graph(batch)
            prediction, target = self.model(nodes, edges)
            return self.model.model.compute_loss(nodes, prediction, target, edges)
        raise KeyError(self.name)

    def tranad_loss(self, window, n):
        elem = window[-1:, :, :]
        z = self.model(window, elem)
        return (1 / n) * nn.functional.mse_loss(z[0], elem) + (1 - 1 / n) * nn.functional.mse_loss(z[1], elem)

    # ----- training -----------------------------------------------------
    def make_optimizer(self):
        r = self.recipe
        if r.optimizer == "adamw":
            return torch.optim.AdamW(self.model.parameters(), lr=r.lr, weight_decay=1e-5)
        if r.optimizer == "adam_keras":
            return torch.optim.Adam(self.model.parameters(), lr=r.lr, eps=1e-7)
        return torch.optim.Adam(self.model.parameters(), lr=r.lr)

    def train(self, xfit, xref, seed):
        r = self.recipe
        optimizer = self.make_optimizer()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 5, 0.9) if r.schedule == "steplr_5_0.9" else None
        rng = np.random.default_rng(seed)
        if self.name == "tranad":
            # Official TranAD treats each time step as one sample and does not shuffle.
            samples = torch.cat([self.tranad_windows(w.T) for w in xfit], 1)       # w, N*T, C
            order_size = samples.shape[1]
        else:
            samples = SubWindows(xfit, r.length)
            order_size = len(samples)
        shared = self.max_epochs is not None
        epochs = self.max_epochs if shared else r.epochs
        patience = self.patience if shared else r.patience
        keep_best = shared or r.selection == "best_val"
        self.best_epoch = self.epochs_run = 0
        best, best_state, wait = math.inf, None, 0
        for epoch in range(1, epochs + 1):
            self.model.train()
            started = time.perf_counter()
            order = np.arange(order_size) if self.name == "tranad" else rng.permutation(order_size)
            losses = []
            for begin in range(0, order_size, self.batch_size):
                rows = order[begin:begin + self.batch_size]
                optimizer.zero_grad(set_to_none=True)
                if self.name == "tranad":
                    loss = self.tranad_loss(samples[:, torch.as_tensor(rows, device=self.device)], epoch)
                else:
                    loss = self.loss(samples.batch(rows), epoch)
                loss.backward()
                optimizer.step()
                if self.name == "scatterad":
                    self.model.update_target()
                losses.append(loss.item())
            if scheduler is not None:
                scheduler.step()
            val = self.validation_loss(xref, epoch)
            self.log.append(dict(dataset=self.dataset, model=self.name, epoch=epoch, steps=len(losses),
                                 train_loss=float(np.mean(losses)), val_loss=val,
                                 lr=optimizer.param_groups[0]["lr"], seconds=time.perf_counter() - started))
            print(f"  {self.name} epoch {epoch}/{epochs} steps={len(losses)} "
                  f"train={np.mean(losses):.6f} val={val:.6f}", flush=True)
            if not np.isfinite(val):
                raise ValueError(f"Nonfinite validation loss for {self.name}")
            if val < best:
                best, wait = val, 0
                self.best_epoch = epoch
                if keep_best:
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                wait += 1
            self.epochs_run = epoch
            if patience is not None and wait >= patience:
                print(f"  {self.name} early stop at epoch {epoch}", flush=True)
                break
            if r.schedule == "type1":
                for group in optimizer.param_groups:
                    group["lr"] = type1_lr(r.lr, epoch)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        print(f"  {self.name} best epoch {self.best_epoch}, ran {self.epochs_run}/{epochs}", flush=True)
        self.model.eval()

    @torch.no_grad()
    def validation_loss(self, xref, epoch):
        self.model.eval()
        r = self.recipe
        total, count = 0.0, 0
        if self.name == "tranad":
            for w in xref:
                window = self.tranad_windows(w.T)
                # Phase-2 error only (the anomaly score), so every epoch is judged on the same objective.
                total += self.tranad_loss(window, math.inf).item() * window.shape[1]
                count += window.shape[1]
            return total / count
        tiles = SubWindows(xref, r.length, stride=r.length)
        for begin in range(0, len(tiles), self.batch_size):
            rows = np.arange(begin, min(begin + self.batch_size, len(tiles)))
            total += self.loss(tiles.batch(rows), epoch).item() * len(rows)
            count += len(rows)
        return total / count

    # ----- scoring ------------------------------------------------------
    @torch.no_grad()
    def step_scores(self, window, kept):
        """Score map over time for one z-scored, zero-filled window [C, T] -> [T]."""
        r = self.recipe
        visible = torch.as_tensor(kept, device=self.device)
        if self.name == "tranad":
            series = window.T
            windows = self.tranad_windows(series)
            elem = windows[-1:, :, :]
            _, z = self.model(windows, elem)
            return (z[0] - elem[0]).square()[:, visible].mean(1)
        starts = tile_starts(self.points, r.length)
        tiles = torch.stack([window[:, s:s + r.length] for s in starts])        # K, C, L
        if self.name == "scatterad":
            nodes, edges = self.graph(tiles)
            per_step = self.model.model.get_anomaly_scores(nodes, edges).reshape(len(starts), r.length)
        elif self.name == "cnn_ae_1d":
            per_step = (tiles - self.model(tiles)).abs()[:, visible].mean(1)
        else:
            x = tiles.transpose(1, 2)
            per_step = (self.model(x, None, None, None) - x).square()[:, :, visible].mean(-1)
        total = torch.zeros(self.points, device=self.device)
        for row, start in zip(per_step, starts):
            total[start:start + r.length] += row
        return total / torch.as_tensor(tile_counts(self.points, r.length), device=self.device, dtype=total.dtype)

    def prepare(self, raw):
        return (self.scaler.transform(raw),)

    def scores(self, data, kept):
        masked = data.copy()
        masked[:, ~kept, :] = 0.0
        values = self.native(masked)
        out = np.array([self.step_scores(w, kept).mean().item() for w in values], dtype=np.float64)
        return out[:, None]


class PCASPE:
    """PCA (95% variance) on flattened windows; SPE averaged over measured channels."""

    columns = ("pca_spe",)

    def __init__(self, fit, ref, seed, device, batch_size, log=None, dataset=""):
        self.scaler = Normalizer.fit(fit)
        xfit = self.scaler.transform(fit)
        started = time.perf_counter()
        self.pca = PCA(n_components=0.95, svd_solver="full").fit(xfit.reshape(len(xfit), -1))
        self.train_seconds = time.perf_counter() - started
        self.parameters = int(self.pca.components_.size)

    def prepare(self, raw):
        return (self.scaler.transform(raw),)

    def scores(self, data, kept):
        masked = data.copy()
        masked[:, ~kept, :] = 0.0
        flat = masked.reshape(len(masked), -1)
        error = (flat - self.pca.inverse_transform(self.pca.transform(flat))).reshape(masked.shape) ** 2
        return error[:, kept].mean((1, 2))[:, None].astype(np.float64)


def ar_coefficients(signals, order):
    """Least-squares AR(order) coefficients per channel of one window [C, T] (Svendsen et al. 2022)."""
    values = signals - signals.mean(axis=1, keepdims=True)
    values = values / np.maximum(values.std(axis=1, keepdims=True), 1e-12)
    windows = np.lib.stride_tricks.sliding_window_view(values, order + 1, axis=1)
    design = windows[:, :, :-1][:, :, ::-1]
    target = windows[:, :, -1]
    gram = np.einsum("sni,snj->sij", design, design)
    rhs = np.einsum("sni,sn->si", design, target)
    gram += 1e-8 * np.maximum(np.trace(gram, axis1=1, axis2=2) / order, 1.0)[:, None, None] * np.eye(order)
    return np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]                 # C, order


class AR5MSD:
    """AR(5) coefficients + Mahalanobis squared distance, with SNR-20 noise augmentation.

    Follows Svendsen et al. (2022): 20 noisy copies of each healthy training sample
    at SNR = mean |feature| / noise RMS = 20. Training uses the healthy fit and
    reference windows; the threshold still comes from the separate calibration windows.
    For a channel subset, the Gaussian model is marginalised by taking the
    sub-covariance of the measured channels' coefficients.
    """

    columns = ("ar5_msd",)
    ORDER, SNR, COPIES = 5, 20.0, 20

    def __init__(self, fit, ref, seed, device, batch_size, log=None, dataset=""):
        started = time.perf_counter()
        train = np.stack([ar_coefficients(w.astype(np.float64), self.ORDER) for w in np.concatenate((fit, ref))])
        self.channels = train.shape[1]
        flat = train.reshape(len(train), -1)
        rng = np.random.default_rng(seed)
        sigma = np.maximum(np.abs(flat).mean(0) / self.SNR, 1e-10)
        augmented = np.tile(flat, (self.COPIES, 1)) + rng.normal(0.0, sigma, size=(len(flat) * self.COPIES, flat.shape[1]))
        self.mean = augmented.mean(0)
        self.cov = np.cov(augmented, rowvar=False)
        self.cov += np.eye(len(self.cov)) * max(1e-12, np.trace(self.cov) / len(self.cov) * 1e-10)
        self.inverse = {}
        self.train_seconds = time.perf_counter() - started
        self.parameters = int(self.mean.size + self.cov.size)

    def prepare(self, raw):
        return (np.stack([ar_coefficients(w.astype(np.float64), self.ORDER) for w in raw]).reshape(len(raw), -1),)

    def scores(self, features, kept):
        columns = np.repeat(kept, self.ORDER)
        key = tuple(kept)
        if key not in self.inverse:
            self.inverse[key] = np.linalg.pinv(self.cov[np.ix_(columns, columns)], hermitian=True, rcond=1e-12)
        delta = features[:, columns] - self.mean[columns]
        return np.einsum("ni,ij,nj->n", delta, self.inverse[key], delta)[:, None]


FACTORIES = {name: OfficialDeepBaseline for name in RECIPES}
FACTORIES.update(pca_spe=PCASPE, ar5_msd=AR5MSD)
