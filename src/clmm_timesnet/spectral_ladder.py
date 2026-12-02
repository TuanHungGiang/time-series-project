"""Detectors on the 75-channel relative log spectrum of HellBridge (docs/en/protocol_spectral_ladder.md).

Same input, fit pool (nine other healthy recordings) and folds for every arm: PCA-SPE
(reference), Ledoit-Wolf Mahalanobis, nearest neighbour, MLP autoencoder, cross-sensor ridge
with the reference computed without the target (no leakage), and PCA scored only on excited
frequency bins (response-based mask, and the shaker accelerometer AS as an oracle).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .axis_compare import load, log_power, folds, save
from .step0_sanity import git_commit, write_provenance

ARMS = ("pca", "msd", "knn", "mlp_ae", "ridge_xs", "pca_excite", "pca_excite_as")
CONFIG = dict(seed=20270905, pca_var=0.95, ae_hidden=256, ae_code=32, ae_epochs=500, ae_lr=1e-3, ae_wd=1e-4,
              ridge_grid=(0.1, 1.0, 10.0, 100.0, 1000.0), excite_drop=3.0, excite_min_bins=5, proj_ridge=1e-6,
              margin=0.03, min_wins=6, boot=10000)


def load_as(h5, meta):
    """Shaker accelerometer AS, same windows as ``meta`` (recorded axis: y or z)."""
    import h5py
    from scipy.signal import detrend

    out = np.empty((len(meta), 1, 1024), np.float32)
    with h5py.File(h5, "r") as source:
        for record, rows in meta.groupby("record_id", sort=False):
            group = source[record]["acceleration"]["AS"]
            axis = "y" if "y" in group else "z"
            signal = np.asarray(group[axis], np.float32)
            for i, w in zip(rows.index, rows.window_index):
                out[i, 0] = detrend(signal[w * 1024:(w + 1) * 1024], type="linear")
    return out


def standardiser(z, fit):
    mu, sd = z[fit].mean(0), np.maximum(z[fit].std(0), 1e-6)
    return lambda v: (v - mu) / sd


# ------------------------------------------------------------------ arms on R

def fit_pca(z):
    from sklearn.decomposition import PCA

    return PCA(n_components=CONFIG["pca_var"], svd_solver="full").fit(z)


def pca_score(pca, v):
    return np.log1p(np.square(v - pca.inverse_transform(pca.transform(v))).mean(1))


def pca_observed_score(pca, v, keep):
    """Residual on the kept dimensions only, by least-squares projection on the restricted axes."""
    comp, mean = pca.components_, pca.mean_
    out = np.empty(len(v))
    for i in range(len(v)):
        o = keep[i]
        a_mat = comp[:, o]
        rhs = a_mat @ (v[i, o] - mean[o])
        coef = np.linalg.solve(a_mat @ a_mat.T + CONFIG["proj_ridge"] * np.eye(len(comp)), rhs)
        out[i] = np.log1p(np.square(v[i, o] - mean[o] - coef @ a_mat).mean())
    return out


def fit_msd(z):
    """Squared Mahalanobis distance under Ledoit-Wolf shrinkage, same as sklearn's LedoitWolf, computed
    in the n-dimensional sample space: Sigma = (1 - d) S + d tau I with S = X'X / n of rank < n."""
    from sklearn.covariance import ledoit_wolf_shrinkage

    loc = z.mean(0)
    x = z - loc
    d = ledoit_wolf_shrinkage(x, assume_centered=True)
    tau = np.square(x).sum() / x.size
    _, sv, vt = np.linalg.svd(x, full_matrices=False)
    lam = np.square(sv) / len(x)
    inv = 1.0 / ((1 - d) * lam + d * tau)
    base = 1.0 / (d * tau)

    def score(v):
        y = v - loc
        p = y @ vt.T
        return base * np.square(y).sum(1) + (np.square(p) * (inv - base)).sum(1)
    return score


def fit_knn(z):
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=1).fit(z)
    return lambda v: nn.kneighbors(v)[0][:, 0] / np.sqrt(z.shape[1])


def fit_ae(z, device):
    import torch
    from torch import nn

    torch.manual_seed(CONFIG["seed"])
    d, h, c = z.shape[1], CONFIG["ae_hidden"], CONFIG["ae_code"]
    model = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, c), nn.ReLU(),
                          nn.Linear(c, h), nn.ReLU(), nn.Linear(h, d)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["ae_lr"], weight_decay=CONFIG["ae_wd"])
    x = torch.from_numpy(z.astype(np.float32)).to(device)
    for _ in range(CONFIG["ae_epochs"]):
        loss = (model(x) - x).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()

    def score(v):
        with torch.no_grad():
            t = torch.from_numpy(v.astype(np.float32)).to(device)
            return (model(t) - t).square().mean(1).cpu().numpy()
    return score, float(loss.detach())


# ------------------------------------------------------------------ cross-sensor ridge

def fit_ridge_errors(lp, fit, ref, device):
    """One ridge per (target sensor, bin); reference = mean of the other sensors (no leakage).

    Returns ``errors(idx, signed=False)``: squared (or signed) standardised prediction errors, (len(idx), C, F).
    """
    import torch

    n_c = lp.shape[1]
    t = torch.from_numpy(lp.astype(np.float32)).to(device)  # N, C, F
    total = t.sum(1)
    fit_t, ref_t = torch.as_tensor(fit, device=device), torch.as_tensor(ref, device=device)
    models, val = [], np.zeros(len(CONFIG["ridge_grid"]))
    for c in range(n_c):
        m = (total - t[:, c]) / (n_c - 1)  # N, F
        others = [j for j in range(n_c) if j != c]
        x = t[:, others] - m[:, None]  # N, C-1, F
        y = t[:, c] - m  # N, F
        xm, xs = x[fit_t].mean(0), x[fit_t].std(0).clamp_min(1e-6)
        ym, ys = y[fit_t].mean(0), y[fit_t].std(0).clamp_min(1e-6)
        xf = ((x[fit_t] - xm) / xs).permute(2, 0, 1)  # F, n, C-1
        yf = ((y[fit_t] - ym) / ys).T[..., None]  # F, n, 1
        gram, rhs = xf.transpose(1, 2) @ xf, xf.transpose(1, 2) @ yf
        eye = torch.eye(n_c - 1, device=device)
        xr = ((x[ref_t] - xm) / xs).permute(2, 0, 1)
        yr = ((y[ref_t] - ym) / ys).T[..., None]
        weights = []
        for k, alpha in enumerate(CONFIG["ridge_grid"]):
            w = torch.linalg.solve(gram + alpha * eye, rhs)  # F, C-1, 1
            weights.append(w)
            val[k] += float((xr @ w - yr).square().mean())
        models.append((others, xm, xs, ym, ys, weights))
    best = int(np.argmin(val))
    scale = []
    for c, (others, xm, xs, ym, ys, weights) in enumerate(models):
        m = (total - t[:, c]) / (n_c - 1)
        x, y = t[:, others] - m[:, None], t[:, c] - m
        xf = ((x[fit_t] - xm) / xs).permute(2, 0, 1)
        yf = ((y[fit_t] - ym) / ys).T[..., None]
        scale.append((xf @ weights[best] - yf).square().mean(1).clamp_min(1e-6))  # F, 1

    def errors(idx, signed=False):
        idx_t = torch.as_tensor(idx, device=device)
        out = []
        for c, (others, xm, xs, ym, ys, weights) in enumerate(models):
            m = (total[idx_t] - t[idx_t, c]) / (n_c - 1)
            x = ((t[idx_t][:, others] - m[:, None] - xm) / xs).permute(2, 0, 1)
            y = ((t[idx_t, c] - m - ym) / ys).T[..., None]
            e = (x @ weights[best] - y) / scale[c][:, None].sqrt()
            out.append((e if signed else e.square())[..., 0].T)  # n, F
        return torch.stack(out, 1).cpu().numpy()
    return errors, CONFIG["ridge_grid"][best], val.tolist()


def fit_ridge_xs(lp, fit, ref, device):
    errors, alpha, val = fit_ridge_errors(lp, fit, ref, device)
    return (lambda idx: np.log1p(errors(idx).mean((1, 2)))), alpha, val


# ------------------------------------------------------------------ excitation mask

def excited_bins(spec):
    """spec: N, F log power. Keep bins within excite_drop of the window maximum, at least min_bins."""
    keep = spec >= spec.max(1, keepdims=True) - CONFIG["excite_drop"]
    top = np.argsort(-spec, axis=1)[:, :CONFIG["excite_min_bins"]]
    np.put_along_axis(keep, top, True, axis=1)
    return keep


def run(cli):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, raw = load(cli.hell_h5)
    lp = log_power(raw)  # N, 75, F
    del raw
    lp_as = log_power(load_as(cli.hell_h5, meta))[:, 0]  # N, F
    n, n_c, n_f = lp.shape
    rel = (lp - lp.mean(1, keepdims=True)).reshape(n, -1)
    keep = {"pca_excite": excited_bins(lp.mean(1)), "pca_excite_as": excited_bins(lp_as)}
    print(f"log power {lp.shape}, device {device}; kept bins: response median "
          f"{np.median(keep['pca_excite'].sum(1)):.0f}, AS median {np.median(keep['pca_excite_as'].sum(1)):.0f} of {n_f}",
          flush=True)
    for held, regime, plan, role, groups in folds(meta):
        dstate = meta.loc[groups["damage"], "state"].to_numpy()
        fit, ref = role(plan["multi"], "fit"), role(plan["multi"], "ref")
        std = standardiser(rel, fit)
        z = std(rel[fit])
        need = [a for a in cli.arms if not (cli.out / held / a / "metrics.csv").is_file()]
        pca = fit_pca(z) if {"pca", "pca_excite", "pca_excite_as"} & set(need) else None
        for arm in need:
            extra = dict(fit_windows=len(fit))
            if arm == "pca":
                s = {g: pca_score(pca, std(rel[i])) for g, i in groups.items()}
                extra["components"] = pca.n_components_
            elif arm in keep:
                dims = lambda i: np.repeat(keep[arm][i][:, None, :], n_c, axis=1).reshape(len(i), -1)
                s = {g: pca_observed_score(pca, std(rel[i]), dims(i)) for g, i in groups.items()}
                extra["kept_bins_new"] = float(keep[arm][groups["new"]].sum(1).mean())
            elif arm == "msd":
                f = fit_msd(z)
                s = {g: f(std(rel[i])) for g, i in groups.items()}
            elif arm == "knn":
                f = fit_knn(z)
                s = {g: f(std(rel[i])) for g, i in groups.items()}
            elif arm == "mlp_ae":
                f, loss = fit_ae(z, device)
                s = {g: f(std(rel[i])) for g, i in groups.items()}
                extra["final_train_loss"] = loss
            else:
                # amendment 1: CPU, batched CUDA solve (MAGMA) failed with an illegal memory access on Kaggle
                f, alpha, val = fit_ridge_xs(lp, fit, ref, torch.device("cpu"))
                s = {g: f(i) for g, i in groups.items()}
                extra.update(alpha=alpha, ref_mse=min(val))
            save(cli.out, held, regime, arm, s, dstate, extra)


def report(out):
    files = sorted(Path(out).glob("*/*/metrics.csv"))
    if not files:
        print("no results yet")
        return
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    st = pd.concat([pd.read_csv(f.with_name("states.csv")) for f in files], ignore_index=True)
    arms = [a for a in ARMS if a in set(t.arm)]
    cols = ["auc_new", "auc_same", "drift_auc", "recall_fpr10", "recall_fpr05", "recall_thr", "fpr_new_thr"]
    pd.set_option("display.width", 220)
    print(f"===== HellBridge 75-channel relative spectrum: mean over folds (folds per arm: {t.groupby('arm').size().to_dict()}) =====")
    print(t.groupby("arm")[cols].mean().reindex(arms).round(3).to_string())
    print("--- damage AUC against the new session by regime ---")
    print(t.pivot_table(index="arm", columns="regime", values="auc_new").reindex(arms).round(3).to_string())
    print("--- per held-out recording ---")
    print(t.pivot_table(index="held", columns="arm", values="auc_new")[arms].round(3).to_string())
    print("===== damage AUC by state (mean over folds) =====")
    sp = st.pivot_table(index="arm", columns="state", values="auc").reindex(arms)
    sp["DS4-7"] = sp[[c for c in ("DS4", "DS5", "DS6", "DS7") if c in sp]].mean(1)
    print(sp.round(2).to_string())
    for extra in ("alpha", "kept_bins_new"):
        if extra in t:
            print(f"--- {extra} per fold ---")
            print(t.dropna(subset=[extra]).pivot_table(index="held", columns="arm", values=extra).round(2).to_string())
    a = t.pivot_table(index="held", columns="arm", values="auc_new")
    r10 = t.groupby("arm").recall_fpr10.mean()
    if "pca" not in a or a["pca"].notna().sum() < 10:
        return
    rng = np.random.default_rng(CONFIG["seed"])
    print(f"\n===== Rule (candidate: mean AUC >= pca + {CONFIG['margin']}, recall@FPR10 not lower, "
          f">= {CONFIG['min_wins']}/10 folds above pca) =====")
    print(f"pca: AUC {a['pca'].mean():.3f}, recall@FPR10 {r10['pca']:.3f}")
    for arm in arms:
        if arm == "pca" or a[arm].notna().sum() < 10:
            continue
        d = (a[arm] - a["pca"]).to_numpy()
        boot = d[rng.integers(0, len(d), (CONFIG["boot"], len(d)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        wins = int((d > 0).sum())
        ok = d.mean() >= CONFIG["margin"] and r10[arm] >= r10["pca"] and wins >= CONFIG["min_wins"]
        print(f"{arm:14s} AUC {a[arm].mean():.3f} (diff {d.mean():+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}], above pca in {wins}/10), "
              f"recall@FPR10 {r10[arm]:.3f}: {'CANDIDATE (needs Z24)' if ok else 'not a candidate'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/spectral_ladder"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--report-only", action="store_true")
    cli = parser.parse_args(argv)
    if not cli.report_only:
        write_provenance(cli.out, protocol="docs/en/protocol_spectral_ladder.md", config=CONFIG, arms=cli.arms)
        run(cli)
    report(cli.out)
    print(f"SPECTRAL_LADDER_COMPLETE {cli.out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
