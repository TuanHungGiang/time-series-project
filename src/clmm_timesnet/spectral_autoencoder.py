"""Held-out clean AVT/HellBridge trial of a deep two-stream spectral autoencoder."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from . import axis_compare as hb
from . import cross_spectral as cs
from . import pair_mask_detector as pair
from . import z24_v31 as z24
from .spectral_ladder import fit_pca, pca_score

SEED, WIDTH, EPOCHS, BATCH, NOISE = 20270905, 128, 50, 32, 0.05


class SpectralAutoencoder(nn.Module):
    def __init__(self, power_dim, phase_dim):
        super().__init__()
        self.power_encoder = nn.Linear(power_dim, WIDTH)
        self.phase_encoder = nn.Linear(phase_dim, WIDTH)
        self.fuse = nn.Linear(2 * WIDTH, WIDTH)
        self.interaction = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH),
                                         nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.expand = nn.Linear(WIDTH, 2 * WIDTH)
        self.power_decoder = nn.Linear(WIDTH, power_dim)
        self.phase_decoder = nn.Linear(WIDTH, phase_dim)
        self.act = nn.GELU()

    def forward(self, power, phase):
        p = self.act(self.power_encoder(power))
        c = self.act(self.phase_encoder(phase))
        z = self.fuse(torch.cat((p, c), dim=1))
        z = z + self.interaction(z)
        p, c = self.act(self.expand(z)).chunk(2, dim=1)
        return self.power_decoder(p), self.phase_decoder(c)


def train_and_score(power, phase, fit, ref, groups, device):
    torch.manual_seed(SEED)
    generator = np.random.default_rng(SEED)
    p = torch.from_numpy(np.ascontiguousarray(power)).to(device)
    c = torch.from_numpy(np.ascontiguousarray(phase)).to(device)
    net = SpectralAutoencoder(p.shape[1], c.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)

    def mse(pred, a, b):
        return 0.5 * ((pred[0] - a).square().mean(1) + (pred[1] - b).square().mean(1))

    @torch.no_grad()
    def get_score(indices):
        net.eval()
        scores = []
        for start in range(0, len(indices), 256):
            ids = np.array(indices[start:start + 256], copy=True)
            a, b = p[ids], c[ids]
            scores.append(mse(net(a, b), a, b).cpu().numpy())
        return np.concatenate(scores)

    best, weights, best_epoch = float("inf"), None, 0
    curve = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        data = generator.permutation(fit)
        losses = []
        for start in range(0, len(data), BATCH):
            ids = data[start:start + BATCH]
            a, b = p[ids], c[ids]
            noisy = (a + NOISE * torch.randn_like(a), b + NOISE * torch.randn_like(b))
            loss = mse(net(*noisy), a, b).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            losses.append(loss.detach())
        validation = float(get_score(ref).mean())
        curve.append(dict(epoch=epoch, train_loss=float(torch.stack(losses).mean().cpu()),
                          healthy_ref_loss=validation))
        if validation < best:
            best, best_epoch = validation, epoch
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if weights is None:
        raise RuntimeError("Training did not produce a finite healthy reference loss")
    net.load_state_dict(weights)
    stats = dict(best_epoch=best_epoch, healthy_ref_loss=best,
                 params=sum(w.numel() for w in net.parameters()))
    return {g: np.log1p(get_score(ids)) for g, ids in groups.items()}, stats, curve


def run_bridge(dataset, device, cli):
    if dataset == "z24":
        meta, raw = z24.load_z24(cli.z24_root)
        ep, ec = pair.pairs_for("z24", None)
        scope = "z24_avt"
    else:
        meta, raw = hb.load(cli.hell_h5)
        ep, ec = pair.pairs_for("hellbridge", hb.CHANNELS)
        scope = "hellbridge"
    lp, power, phase = pair.make_features(raw, ep, ec)
    del raw
    result, curves = [], []
    for held, tags, fit, ref, groups in cs.fold_inputs(dataset, meta):
        if dataset == "z24" and tags["excitation"] != "avt":
            continue
        assert not np.isin(np.r_[fit, ref, groups["cal"]], np.r_[groups["damage"], groups["new"]]).any()
        a = pair.standardize(power, fit)[0].reshape(len(power), -1)
        b = pair.standardize(phase, fit)[0].reshape(len(phase), -1)
        x = np.concatenate((a / np.float32(np.sqrt(a.shape[1])),
                            b / np.float32(np.sqrt(b.shape[1]))), axis=1)
        model = fit_pca(x[fit])
        relative = pair.relative_scores(lp, fit)
        visible = np.ones(lp.shape[1], dtype=bool)
        neural, stats, curve = train_and_score(a, b, fit, ref, groups, device)
        arms = {
            "pca_relative": {g: relative(ids, visible) for g, ids in groups.items()},
            "pca_pairs_observed": {g: pca_score(model, x[ids]) for g, ids in groups.items()},
            "spectral_autoencoder": neural,
        }
        for arm, scores in arms.items():
            values = z24.evaluate(scores, groups, meta)[0]
            result.append(dict(dataset=scope, held=held, arm=arm, **tags, **values,
                               **(stats if arm == "spectral_autoencoder" else {})))
        curves.extend(dict(dataset=scope, held=held, **entry) for entry in curve)
        situation = " ".join(f"{r['arm']}={r['auc_new']:.4f}" for r in result[-3:])
        print(f"{held}: {situation} best_epoch={stats['best_epoch']}", flush=True)
    return result, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path,
                        default=Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split"))
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=("z24", "hellbridge"),
                        default=("z24", "hellbridge"))
    cli = parser.parse_args()
    if "z24" in cli.datasets and not (cli.z24_root / "metadata" / "records_manifest.csv").is_file():
        parser.error("--z24-root must contain metadata/records_manifest.csv")
    if "hellbridge" in cli.datasets and not cli.hell_h5.is_file():
        parser.error("--hell-h5 must point to an existing HellBridge HDF5 file")
    cli.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device {device}, epoch cap {EPOCHS}, width {WIDTH}, seed {SEED}", flush=True)
    folds, traces = [], []
    with threadpool_limits(limits=2):
        for dataset in cli.datasets:
            metrics, curves = run_bridge(dataset, device, cli)
            folds.extend(metrics)
            traces.extend(curves)
            pd.DataFrame(folds).to_csv(cli.out / "by_fold.csv", index=False)
            pd.DataFrame(traces).to_csv(cli.out / "loss_curves.csv", index=False)
    table = pd.DataFrame(folds)
    cols = ["auc_new", "record_auc", "recall_fpr10", "recall_thr", "fpr_new_thr", "sep2"]
    summary = table.groupby(["dataset", "arm"])[cols].mean()
    summary.to_csv(cli.out / "summary.csv")
    print(summary.round(5).to_string(), flush=True)
    for dataset, block in table.groupby("dataset"):
        v = block.pivot(index="held", columns="arm", values="auc_new")
        for base in ("pca_relative", "pca_pairs_observed"):
            diff = v.spectral_autoencoder - v[base]
            print(dataset, base, f"delta={diff.mean():+.6f}, wins={int((diff>0).sum())}/{len(diff)}",
                  flush=True)


if __name__ == "__main__":
    main()
