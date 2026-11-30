"""Run SSRL (Jian et al., arXiv 2604.19658) on HellBridge and Z24.

The model, PSD head and VICReg loss are imported unchanged from a clone of
https://github.com/JxdEngineer/SSRL (passed as --ssrl-dir; the repository has no licence
file, so its code is not copied here). The training loop and scoring follow the authors'
``scripts/timeseries_MCC5/train.py`` and ``test_v2.py``:

* windows of 2,048 points, per-window z-score over all channels and samples;
* Welch PSD (nperseg 1024, noverlap 512, nfft 2048), 10*log10, minus its window mean;
* loss = 100 * time MSE + 1 * (25 sim + 25 var + 1 cov VICReg on baseline pairs)
  + 100 * PSD MSE; AdamW lr 1e-3, weight decay 1e-4, batch 256;
* VICReg pairs: baseline windows of a batch split into odd and even positions;
* score: Mahalanobis distance of the time-averaged z_dmg to the baseline windows with a
  Ledoit-Wolf covariance; threshold at the 95th percentile of the baseline windows.

Protocols:

* ``ladder``     changes one factor at a time from the authors' split to a held-out
                 session on one HellBridge regime (see ``protocol_ladder``).
* ``paper``      the authors' split on one HellBridge regime: overlapping windows, random
                 0.6/0.2/0.2 split of all windows, baseline = healthy training windows,
                 evaluation on validation and test windows (damage and healthy).
* ``hb_held``    one healthy HellBridge recording held out at a time (10 folds); training
                 uses only the healthy recordings of the pool (single, multi, cross_only).
* ``z24_held``   one healthy Z24 record held out at a time per AVT/FVT location pair.

``--pairing cross`` is an optional change (not the authors' method): each baseline window
is paired with a baseline window from a different recording when the pool has several.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .step0_sanity import git_commit, write_provenance

WINDOW, STRIDE, FS = 2048, 1024, 100.0
POOLS = ("single", "multi", "cross_only")
HB = re.compile(r"^MVS_(P\d)_(UDS|DS\d)_(NM|SM)_(Y|Z)_(\d+)$")


# ------------------------------------------------------------------ data

def cut(signal, stride):
    count = (signal.shape[1] - WINDOW) // stride + 1
    windows = np.stack([signal[:, i * stride:i * stride + WINDOW] for i in range(count)]).astype(np.float32)
    flat = windows.reshape(len(windows), -1)
    mean, std = flat.mean(1), np.maximum(flat.std(1), 1e-8)
    return (windows - mean[:, None, None]) / std[:, None, None]


def psd(windows):
    from scipy.signal import welch

    _, power = welch(windows, fs=FS, nperseg=1024, noverlap=512, nfft=2048, axis=-1)
    return power.astype(np.float32)


def load_hb(h5, regimes=None, stride=STRIDE):
    import h5py

    from .data.hellbridge import read_al40

    rows, parts = [], []
    with h5py.File(h5, "r") as source:
        for name in sorted(source):
            match = HB.match(name)
            if not match:
                continue
            position, state, excitation, axis, _ = match.groups()
            regime = f"{position}_{excitation}_{axis}"
            if regimes and regime not in regimes:
                continue
            windows = cut(read_al40(source[name]), stride)
            parts.append(windows)
            rows += [dict(record_id=name, regime=regime, state=state, label=int(state != "UDS"), index=i)
                     for i in range(len(windows))]
            print(f"  load {name} windows={len(windows)}", flush=True)
    return pd.DataFrame(rows), np.concatenate(parts)


def load_z24(root, stride=STRIDE):
    from .data.z24 import load_manifest, read_stable_vertical, stable_sensor_map
    from .z24_multi_condition import location_groups

    manifest = load_manifest(root)
    for setup, fvt_setup, channels in location_groups(stable_sensor_map(manifest)):
        frame = manifest.loc[(manifest.excitation.eq("avt") & manifest.setup.eq(setup))
                             | (manifest.excitation.eq("fvt") & manifest.setup.eq(fvt_setup))]
        rows, parts = [], []
        for record in frame.sort_values("record_id").itertuples():
            windows = cut(read_stable_vertical(Path(record.path), channels), stride)
            parts.append(windows)
            rows += [dict(record_id=record.record_id, excitation=record.excitation, state=str(record.state),
                          label=int(record.label), index=i) for i in range(len(windows))]
        print(f"  Z24 AVT {setup} + FVT {fvt_setup}: {len(frame)} records, {len(channels)} channels", flush=True)
        yield f"avt{setup}_fvt{fvt_setup}", pd.DataFrame(rows), np.concatenate(parts)


# ------------------------------------------------------------------ SSRL

def ssrl_modules(ssrl_dir):
    sys.path.insert(0, str(Path(ssrl_dir).resolve()))
    from models.autoencoder import TwoHeadAutoEncoder1D
    from models.mlp import PSDHead
    from utils.losses import vicreg_loss_individual
    return TwoHeadAutoEncoder1D, PSDHead, vicreg_loss_individual


def train_ssrl(x, power, baseline, sessions, cli, device, seed):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    Model, Head, vicreg = ssrl_modules(cli.ssrl_dir)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Model(in_ch=x.shape[1], z_dmg_ch=128, z_ndmg_ch=128).to(device)
    head = Head(in_dim=128, out_ch=x.shape[1], nfft=2048, hidden=512).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
    data = TensorDataset(torch.from_numpy(x), torch.from_numpy(power), torch.from_numpy(baseline.astype(np.int64)),
                         torch.from_numpy(sessions.astype(np.int64)))
    loader = DataLoader(data, batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    for epoch in range(1, cli.epochs + 1):
        model.train(), head.train()
        totals = np.zeros(4)
        for xb, pb, bb, sb in loader:
            xb, pb, bb, sb = xb.to(device), pb.to(device), bb.to(device).bool(), sb.to(device)
            x_hat, _, z_dmg = model(xb)
            h_dmg = z_dmg.mean(dim=2)
            loss_time = F.mse_loss(x_hat, xb)
            target = 10 * torch.log10(pb + 1e-12)
            target = target - target.mean(dim=(1, 2), keepdim=True)
            loss_psd = F.mse_loss(head(h_dmg)[:, :, :target.shape[-1]], target)
            loss_self = xb.new_zeros(())
            if bb.sum() >= 4:
                hb, sess = h_dmg[bb], sb[bb]
                h1, h2 = pair(hb, sess, cli.pairing)
                if h1 is not None:
                    sim, var, cov = vicreg(h1, h2, var_eps=1e-4)
                    loss_self = 25 * sim + 25 * var + 1 * cov
            loss = 100 * loss_time + 1 * loss_self + 100 * loss_psd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += np.array([loss.item(), loss_time.item(), loss_self.item(), loss_psd.item()]) * len(xb)
        if epoch == 1 or epoch % 100 == 0 or epoch == cli.epochs:
            t = totals / len(data)
            print(f"    epoch {epoch}/{cli.epochs} total={t[0]:.3f} time={t[1]:.4f} vicreg={t[2]:.3f} psd={t[3]:.4f}",
                  flush=True)
    return model.eval()


def pair(h, sessions, mode):
    """Authors' odd/even split, or pairs across different recordings ('cross')."""
    import torch

    if mode == "random" or sessions.unique().numel() < 2:
        m = (h.shape[0] // 2) * 2
        return h[:m:2], h[1:m:2]
    order = torch.randperm(h.shape[0], device=h.device)
    first, second = [], []
    for i in order.tolist():
        others = (sessions != sessions[i]).nonzero().flatten()
        first.append(i)
        second.append(others[torch.randint(len(others), (1,), device=h.device)].item())
    if len(first) < 2:
        return None, None
    return h[first], h[second]


def embed(model, x, device):
    import torch

    out_d, out_n = [], []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            _, z_ndmg, z_dmg = model(torch.from_numpy(x[start:start + 256]).to(device))
            out_d.append(z_dmg.mean(dim=2).cpu().numpy())
            out_n.append(z_ndmg.mean(dim=2).cpu().numpy())
    return np.concatenate(out_d), np.concatenate(out_n)


def mahalanobis(h, base):
    from sklearn.covariance import LedoitWolf

    mean = base.mean(axis=0, keepdims=True)
    precision = LedoitWolf().fit(base).precision_
    diff = h - mean
    return np.einsum("nd,dd,nd->n", diff, precision, diff)


def auc(pos, neg):
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def run_fold(meta, x, power, train_idx, base_idx, groups, cli, device, seed, info):
    """groups: name -> indices to score (must include 'damage' and at least one healthy group)."""
    baseline = np.zeros(len(train_idx), dtype=bool)
    baseline[np.isin(train_idx, base_idx)] = True
    sessions = pd.factorize(meta.record_id.to_numpy()[train_idx])[0]
    model = train_ssrl(x[train_idx], power[train_idx], baseline, sessions, cli, device, seed)
    rows = []
    base_d, base_n = embed(model, x[base_idx], device)
    for latent, base in (("z_dmg", base_d), ("z_ndmg", base_n)):
        threshold = float(np.percentile(mahalanobis(base, base), 95))
        scores = {}
        for name, idx in groups.items():
            emb = embed(model, x[idx], device)[0 if latent == "z_dmg" else 1]
            scores[name] = mahalanobis(emb, base)
        row = dict(info, latent=latent, threshold=threshold,
                   tpr=float((scores["damage"] > threshold).mean()))
        for name in groups:
            if name != "damage":
                row[f"auc_damage_vs_{name}"] = auc(scores["damage"], scores[name])
                row[f"fpr_{name}"] = float((scores[name] > threshold).mean())
        if "new" in groups and "same" in groups:
            row["auc_new_vs_same"] = auc(scores["new"], scores["same"])
        rows.append(row)
    return rows


# ------------------------------------------------------------------ protocols

def protocol_paper(cli, device, meta=None, x=None, power=None):
    if meta is None:
        meta, x = load_hb(cli.hell_h5, [cli.regime])
        power = psd(x)
    rng = np.random.default_rng(999)  # the authors' configs.seed
    order = rng.permutation(len(meta))
    n_tr, n_va = int(0.6 * len(order)), int(0.2 * len(order))
    train, evaluation = order[:n_tr], order[n_tr:]
    base = train[meta.label.to_numpy()[train] == 0]
    healthy = evaluation[meta.label.to_numpy()[evaluation] == 0]
    damage = evaluation[meta.label.to_numpy()[evaluation] == 1]
    rows = run_fold(meta, x, power, train, base, {"damage": damage, "healthy": healthy}, cli, device, cli.seed,
                    dict(protocol="paper", regime=cli.regime, train_windows=len(train), baseline=len(base)))
    for row in rows:
        row["tnr"] = 1 - row["fpr_healthy"]
        row["balanced_accuracy"] = 0.5 * (row["tpr"] + row["tnr"])
    return rows


def protocol_ladder(cli, device):
    """Change one factor at a time between the authors' split and a held-out session.

    step0  the authors' split (random 0.6/0.2/0.2 of overlapping windows, damage windows in training)
    step1  time-block split per recording: first 60% train, one guard window, rest evaluated;
           damage windows still in training
    step2  as step1, but training (and baseline) uses healthy windows only
    step3  as step2, but trained on one healthy recording; healthy test windows from that
           recording (same) and from the other healthy recording in full (new); two folds
    All steps score the same damage set except step0 (its own random evaluation windows).
    """
    meta, x = load_hb(cli.hell_h5, [cli.regime])
    power = psd(x)
    label = meta.label.to_numpy()
    position = meta["index"].to_numpy()
    length = meta.groupby("record_id")["index"].transform("max").to_numpy() + 1
    cut_at = (0.6 * length).astype(int)
    train_block, eval_block = position < cut_at, position > cut_at
    damage = np.flatnonzero(eval_block & (label == 1))
    healthy_records = sorted(meta.loc[label == 0, "record_id"].unique())
    rows = []
    for seed in cli.seeds:
        cli.seed = seed
        info = dict(protocol="ladder", regime=cli.regime, seed=seed)
        for row in protocol_paper(cli, device, meta, x, power):
            rows.append(dict(row, step="step0_authors_split"))
        train_all = np.flatnonzero(train_block)
        train_healthy = np.flatnonzero(train_block & (label == 0))
        same_all = np.flatnonzero(eval_block & (label == 0))
        for step, train in (("step1_block_split", train_all), ("step2_healthy_only", train_healthy)):
            print(f"=== ladder {step} seed={seed} train={len(train)} ===", flush=True)
            rows += [dict(r, step=step) for r in run_fold(
                meta, x, power, train, train_healthy, {"damage": damage, "same": same_all}, cli, device, seed,
                dict(info, train_windows=len(train)))]
        for own in healthy_records:
            other = [r for r in healthy_records if r != own][0]
            mine = meta.record_id.eq(own).to_numpy()
            fit = np.flatnonzero(train_block & mine)
            same = np.flatnonzero(eval_block & mine)
            new = np.flatnonzero(meta.record_id.eq(other).to_numpy())
            print(f"=== ladder step3 seed={seed} train={own} ===", flush=True)
            rows += [dict(r, step="step3_one_session", held_out=other) for r in run_fold(
                meta, x, power, fit, fit, {"damage": damage, "same": same, "new": new}, cli, device, seed,
                dict(info, train_windows=len(fit)))]
    for row in rows:
        if "fpr_same" in row:
            row["balanced_accuracy_same"] = 0.5 * (row["tpr"] + 1 - row["fpr_same"])
        if "fpr_new" in row:
            row["balanced_accuracy_new"] = 0.5 * (row["tpr"] + 1 - row["fpr_new"])
    return rows


def held_folds(meta, healthy_key):
    """Yield held-out record and pools; healthy_key groups records by condition."""
    healthy = meta.loc[meta.label.eq(0)].drop_duplicates("record_id")
    for held in healthy.record_id:
        own = healthy.loc[healthy.record_id.eq(held), healthy_key].iloc[0]
        others = healthy.loc[~healthy.record_id.eq(held)]
        yield held, own, {"single": others.loc[others[healthy_key].eq(own)].record_id.tolist(),
                          "multi": others.record_id.tolist(),
                          "cross_only": others.loc[~others[healthy_key].eq(own)].record_id.tolist()}


def run_held(meta, x, power, damage_mask_fn, cli, device, tag, out, rows):
    for held, own, pools in held_folds(meta, cli.condition_key):
        for pool in cli.pools:
            target = out / tag / held / pool
            if (target / "summary.csv").is_file():
                rows += pd.read_csv(target / "summary.csv").to_dict("records")
                continue
            train = meta.index[meta.record_id.isin(pools[pool])].to_numpy()
            if len(train) == 0:
                continue
            new = meta.index[meta.record_id.eq(held)].to_numpy()
            damage = meta.index[damage_mask_fn(meta, own)].to_numpy()
            # Same-session healthy windows: the last 20% of each training recording, after a
            # one-window guard, so no held window overlaps a fitted one (windows overlap 50%).
            position = meta["index"].to_numpy()[train]
            length = meta.groupby("record_id")["index"].transform("max").to_numpy()[train] + 1
            cut_at = (0.8 * length).astype(int)
            fit, hold = train[position < cut_at], train[position > cut_at]
            print(f"=== {tag} held={held} pool={pool} records={len(pools[pool])} fit={len(fit)} ===", flush=True)
            result = run_fold(meta, x, power, fit, fit, {"damage": damage, "new": new, "same": hold}, cli, device,
                              cli.seed, dict(protocol=cli.protocol, group=tag, held_out=held, condition=own,
                                             pool=pool, records=len(pools[pool]), pairing=cli.pairing))
            target.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(result).to_csv(target / "summary.csv", index=False)
            rows += result


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", choices=("paper", "ladder", "hb_held", "z24_held"), required=True)
    parser.add_argument("--ssrl-dir", type=Path, required=True)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--z24-root", type=Path,
                        default=Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split"))
    parser.add_argument("--regime", default="P2_NM_Z", help="HellBridge regime for the paper protocol")
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/ssrl"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--pools", nargs="+", choices=POOLS, default=list(POOLS))
    parser.add_argument("--pairing", choices=("random", "cross"), default="random")
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--seeds", type=int, nargs="+", default=[999, 1000, 1001], help="ladder protocol only")
    cli = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = cli.out
    write_provenance(out, method="SSRL (arXiv 2604.19658), authors' code imported unchanged",
                     ssrl_dir=str(cli.ssrl_dir), protocol=cli.protocol, epochs=cli.epochs, pairing=cli.pairing,
                     seed=cli.seed, regime=cli.regime, window=WINDOW, stride=STRIDE, fs=FS, device=str(device))
    rows = []
    if cli.protocol == "paper":
        rows = protocol_paper(cli, device)
    elif cli.protocol == "ladder":
        rows = protocol_ladder(cli, device)
    elif cli.protocol == "hb_held":
        cli.condition_key = "regime"
        meta, x = load_hb(cli.hell_h5)
        power = psd(x)
        run_held(meta, x, power, lambda m, own: m.label.eq(1) & m.regime.eq(own), cli, device, "hellbridge", out, rows)
    else:
        cli.condition_key = "excitation"
        for tag, meta, x in load_z24(cli.z24_root):
            power = psd(x)
            run_held(meta, x, power, lambda m, own: m.label.eq(1) & m.excitation.eq(own), cli, device, tag, out, rows)
    table = pd.DataFrame(rows)
    table.to_csv(out / f"ssrl_{cli.protocol}_{cli.pairing}.csv", index=False)
    pd.set_option("display.width", 220)
    if cli.protocol == "ladder":
        cols = [c for c in ("auc_damage_vs_healthy", "auc_damage_vs_same", "auc_damage_vs_new", "tpr",
                            "fpr_healthy", "fpr_same", "fpr_new", "balanced_accuracy", "balanced_accuracy_same",
                            "balanced_accuracy_new", "auc_new_vs_same") if c in table]
        view = table.loc[table.latent.eq("z_dmg")].groupby("step")[cols].agg(["mean", "std"])
        print(view.round(3).to_string())
    elif cli.protocol == "paper":
        print(table[["latent", "tnr", "tpr", "balanced_accuracy", "auc_damage_vs_healthy", "fpr_healthy"]]
              .round(4).to_string(index=False))
    else:
        cols = [c for c in ("auc_damage_vs_new", "auc_damage_vs_same", "auc_new_vs_same", "fpr_new", "fpr_same", "tpr")
                if c in table]
        summary = table.groupby(["latent", "pool"])[cols].mean()
        summary["folds"] = table.groupby(["latent", "pool"]).size()
        print(summary.round(3).to_string())
    print(f"SSRL_COMPLETE {out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
