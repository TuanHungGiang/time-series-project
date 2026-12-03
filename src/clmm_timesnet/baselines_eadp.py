"""Seven baselines, one common preprocessing, EADP partition (docs/en/protocol_baselines_eadp.md)."""

import argparse
import copy
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import eadp_split as ep

MODELS = ("pca_spe", "lstm_ae", "tranad", "timesnet", "moderntcn", "scatterad", "cnn_ae_1d")
SEEDS = (20270905, 20270913, 20270929)
MAX_EPOCHS, PATIENCE, BATCH, INFER = 50, 10, 32, 64
FS = 100.0


class Stop(Exception):
    pass


# ------------------------------------------------------------------ data

def preprocess(raw, fit):
    """Band-pass 0.5-30 Hz, window RMS normalisation, per-channel z-score from fit windows."""
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, [0.5, 30.0], btype="bandpass", fs=FS, output="sos")
    x = np.empty_like(raw, dtype=np.float32)
    for start in range(0, len(raw), 256):
        block = sosfiltfilt(sos, raw[start:start + 256].astype(np.float64), axis=-1)
        rms = np.sqrt(np.mean(np.square(block), axis=(1, 2), keepdims=True))
        x[start:start + 256] = block / np.maximum(rms, 1e-12)
    mean = x[fit].mean(axis=(0, 2), keepdims=True)
    std = np.maximum(x[fit].std(axis=(0, 2), keepdims=True), 1e-6)
    return ((x - mean) / std).astype(np.float32)


def load_bridge(cli, bridge):
    if bridge == "z24":
        from .z24_v31 import load_z24
        meta, raw = load_z24(cli.z24_root)
        role = ep.z24_partition(meta)
    else:
        meta, raw = ep.load_hellbridge(cli.hell_h5)
        rms = np.sqrt(np.square(raw).mean(axis=(1, 2)))
        role, _, _ = ep.hb_active_and_roles(meta, rms)
    keep = np.flatnonzero(role != "")
    meta, raw, role = meta.iloc[keep].reset_index(drop=True), raw[keep], role[keep]
    meta["role"] = role
    groups = {r: np.flatnonzero(role == r) for r in ("fit", "ref", "cal", "test", "damage", "state08")
              if (role == r).any()}
    x = preprocess(raw, groups["fit"])
    meta["raw_rms"] = np.sqrt(np.square(raw).mean(axis=(1, 2)))
    figure_data(cli.out / bridge, raw, x, groups)
    del raw
    meta.to_csv(cli.out / bridge / "partition.csv", index_label="row")
    print(bridge, {k: len(v) for k, v in groups.items()}, x.shape, flush=True)
    return meta, x, groups


def figure_data(target, raw, x, groups):
    """Example windows and mean log spectra per role, before and after preprocessing (for the figures)."""
    from scipy.signal import welch

    target.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    out = dict(example_healthy=np.r_[groups["test"][0]], example_damage=np.r_[groups["damage"][-1]])
    out["raw_healthy"], out["raw_damage"] = raw[groups["test"][0]], raw[groups["damage"][-1]]
    out["pre_healthy"], out["pre_damage"] = x[groups["test"][0]], x[groups["damage"][-1]]
    for role in ("fit", "test", "damage"):
        ids = groups[role]
        ids = np.sort(rng.choice(ids, min(len(ids), 600), replace=False))
        for tag, arr in (("raw", raw), ("pre", x)):
            f, p = welch(arr[ids], fs=FS, nperseg=256, noverlap=128, axis=-1)
            out[f"psd_{tag}_{role}"] = np.log10(p + 1e-20).mean(0).astype(np.float32)
    out["freq"] = f
    np.savez_compressed(target / "figure_data.npz", **out)


# ------------------------------------------------------------------ models

def seed_all(seed):
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Detector:
    def __init__(self, name, source, device):
        self.name, self.source, self.device = name, source, device
        self.model = self.edges = self.minmax = None

    def prepare(self, x):
        return self.minmax.transform(x) if self.minmax is not None else x

    def score(self, x):
        import torch

        x = self.prepare(x)
        if self.name == "pca_spe":
            flat = x.reshape(len(x), -1)
            return np.square(flat - self.model.inverse_transform(self.model.transform(flat))).mean(1)
        if self.name == "scatterad":
            return np.asarray(self.source.score_scatterad((self.model, self.edges), x, self.device))
        if self.name == "cnn_ae_1d":
            from .models import cnn_ae_1d
            return cnn_ae_1d.score(self.model, x, INFER, self.device)
        out = []
        with torch.no_grad():
            for start in range(0, len(x), INFER):
                batch = torch.from_numpy(x[start:start + INFER]).to(self.device)
                rec = self.source.model_forward(self.name, self.model, batch)
                out.append((batch - rec).square().mean((1, 2)).cpu().numpy())
        return np.concatenate(out)


def train(name, x_fit, x_ref, seed, source, device, curve):
    from sklearn.decomposition import PCA

    seed_all(seed)
    det = Detector(name, source, device)
    if name == "pca_spe":
        det.model = PCA(n_components=0.95, svd_solver="full").fit(x_fit.reshape(len(x_fit), -1))
        return det, dict(best_epoch=0, epochs_run=0, components=int(det.model.n_components_))
    if name == "tranad":
        det.minmax = source.FitMinMax(x_fit)
    fit_m = det.prepare(x_fit)
    best = dict(val=np.inf, epoch=0, state=None, bad=0, run=0)

    def callback(epoch, loss, model, edges=None, transform=None):
        det.model, det.edges = model, edges
        model.eval()
        val = float(np.mean(det.score(x_ref)))
        model.train()
        best["run"] = epoch
        curve.append(dict(model=name, seed=seed, epoch=epoch, train_loss=float(loss), val_loss=val))
        if val < best["val"]:
            best.update(val=val, epoch=epoch, state=copy.deepcopy(model.state_dict()), bad=0)
        else:
            best["bad"] += 1
            if best["bad"] >= PATIENCE:
                raise Stop
        print(f"    {name} seed={seed} epoch={epoch} train={loss:.5f} val={val:.5f}", flush=True)

    try:
        if name == "cnn_ae_1d":
            from .models import cnn_ae_1d
            cnn_ae_1d.fit(fit_m, MAX_EPOCHS, BATCH, device, epoch_callback=callback)
        elif name == "scatterad":
            source.fit_scatterad(fit_m, MAX_EPOCHS, device, epoch_callback=callback)
        else:
            source.fit_reconstructor(name, fit_m, MAX_EPOCHS, BATCH, device, epoch_callback=callback)
    except Stop:
        pass
    det.model.load_state_dict(best["state"])
    det.model.eval()
    return det, dict(best_epoch=best["epoch"], epochs_run=best["run"], best_val=best["val"])


# ------------------------------------------------------------------ run

def run_bridge(cli, bridge, source, device):
    import torch

    meta, x, groups = load_bridge(cli, bridge)
    states = meta.state.to_numpy()[groups["damage"]]
    for name in cli.models:
        for seed in cli.seeds:
            target = cli.out / bridge / name / str(seed)
            if (target / "metrics.csv").is_file():
                continue
            target.mkdir(parents=True, exist_ok=True)
            curve, start = [], time.time()
            print(f"== {bridge} {name} seed {seed}", flush=True)
            det, stats = train(name, x[groups["fit"]], x[groups["ref"]], seed, source, device, curve)
            s = {g: det.score(x[ids]) for g, ids in groups.items() if g != "fit"}
            params = (int(det.model.n_components_ * det.model.n_features_in_) if name == "pca_spe"
                      else int(sum(p.numel() for p in det.model.parameters())))
            row = dict(bridge=bridge, model=name, seed=seed, seconds=round(time.time() - start, 1),
                       params=params, **stats, **ep.metrics(s))
            per_state = [dict(bridge=bridge, model=name, seed=seed, state=st,
                              auroc=ep.rank_auc(s["test"], s["damage"][states == st])) for st in sorted(set(states))]
            np.savez_compressed(target / "scores.npz", **s)
            pd.DataFrame(curve).to_csv(target / "curve.csv", index=False)
            pd.DataFrame(per_state).to_csv(target / "states.csv", index=False)
            pd.DataFrame([row]).to_csv(target / "metrics.csv", index=False)
            print(f"   AUROC {row['auroc']:.4f} BA {row['ba']:.4f} best_epoch {stats['best_epoch']} "
                  f"({row['seconds']} s)", flush=True)
            del det
            if device.type == "cuda":
                torch.cuda.empty_cache()


def report(out):
    paths = sorted(out.glob("*/*/*/metrics.csv"))
    if not paths:
        return
    runs = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    runs.to_csv(out / "runs.csv", index=False)
    cols = ["auroc", "pauc05", "recall_fpr10", "recall_fpr05", "recall_thr", "fpr_thr", "ba", "best_epoch"]
    if "state08_alarm" in runs:
        cols.append("state08_alarm")
    agg = runs.groupby(["bridge", "model"])[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index().assign(seeds=runs.groupby(["bridge", "model"]).size().to_numpy())
    agg.to_csv(out / "summary.csv", index=False)
    show = ["bridge", "model", "seeds", "auroc_mean", "auroc_std", "pauc05_mean", "recall_fpr10_mean",
            "fpr_thr_mean", "ba_mean", "ba_std", "best_epoch_mean"]
    print(agg[show].round(4).to_string(index=False), flush=True)
    st = pd.concat([pd.read_csv(p.with_name("states.csv")) for p in paths], ignore_index=True)
    st.groupby(["bridge", "model", "state"]).auroc.mean().unstack().round(4).to_csv(out / "auroc_by_state.csv")
    wide = agg.pivot(index="model", columns="bridge", values=["auroc_mean", "ba_mean"])
    if {"z24", "hellbridge"} <= set(agg.bridge):
        rank = pd.DataFrame({"mean_auroc": wide["auroc_mean"].mean(1), "mean_ba": wide["ba_mean"].mean(1)})
        rank = rank.sort_values(["mean_auroc", "mean_ba"], ascending=False)
        rank.to_csv(out / "ranking.csv")
        print(rank.round(4).to_string(), flush=True)
        top = rank.iloc[0]
        close = rank[rank.mean_auroc >= top.mean_auroc - 0.005]
        best = close.sort_values("mean_ba", ascending=False).index[0]
        print(f"BEST_BASELINE {best}", flush=True)


def smoke(tmp, source_dir):
    import torch

    rng = np.random.default_rng(0)
    raw = rng.standard_normal((40, 5, 1024)).astype(np.float32)
    raw[:, 1] *= 3
    x = preprocess(raw, np.arange(20))
    assert np.allclose(x[:20].mean(axis=(0, 2)), 0, atol=1e-4) and np.allclose(x[:20].std(axis=(0, 2)), 1, atol=1e-3)
    scaled = preprocess(raw * 7.0, np.arange(20))
    assert np.allclose(scaled, x, atol=1e-4), "window RMS normalisation must remove a common gain"
    models = ["pca_spe", "cnn_ae_1d"]
    source = None
    if source_dir is not None:
        sys.path.insert(0, str(Path(source_dir).resolve()))
        source = importlib.import_module("run_hellbridge_source_baselines")
        models += ["lstm_ae", "tranad", "timesnet", "moderntcn"]
    global MAX_EPOCHS, PATIENCE
    MAX_EPOCHS, PATIENCE = 4, 2
    small = x[:, :, :128].copy()
    for name in models:
        det, stats = train(name, small[:20], small[20:26], 1, source, torch.device("cpu"), [])
        s = det.score(small[26:])
        assert s.shape == (14,) and np.isfinite(s).all(), name
        print(f"  {name}: ok best_epoch={stats['best_epoch']}", flush=True)
    print("BASELINES_EADP_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bridges", nargs="+", choices=("z24", "hellbridge"), default=("z24", "hellbridge"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-test", type=Path, metavar="TMPDIR")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke(cli.smoke_test, cli.baseline_dir)
        return
    if cli.out is None:
        parser.error("--out is required")
    if not cli.report_only:
        import torch
        if cli.baseline_dir is None:
            parser.error("--baseline-dir is required")
        sys.path.insert(0, str(cli.baseline_dir.resolve()))
        source = importlib.import_module("run_hellbridge_source_baselines")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device {device}, models {cli.models}, seeds {cli.seeds}", flush=True)
        for bridge in cli.bridges:
            run_bridge(cli, bridge, source, device)
    report(cli.out)


if __name__ == "__main__":
    main()
