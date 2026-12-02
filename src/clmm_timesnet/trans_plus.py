"""Stage 1 of docs/en/protocol_trans_plus.md: variants of the pooled transmissibility detector.

Features: log Welch power per sensor (0.5-30 Hz) minus, at each frequency, its mean over the
40 sensors, standardised on the pooled fit windows of the nine other healthy recordings.
Folds, groups and thresholds as in ``timesnet_plus.py``. CPU, deterministic.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .step0_sanity import git_commit, write_provenance

ARMS = ("trans_pca", "trans_msd", "trans_knn", "trans_ae", "trans_pca_fine")
SIMPLER = ("trans_pca", "trans_pca_fine", "trans_msd", "trans_knn", "trans_ae")
CONFIG = dict(quantile=0.95, seed=20270905, ae_hidden=256, ae_code=32, ae_epochs=500, ae_lr=1e-3, ae_wd=1e-4)


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def trans_features(raw, nperseg, chunk=500):
    from scipy.signal import welch

    out = []
    for a in range(0, len(raw), chunk):
        f, p = welch(raw[a:a + chunk], fs=100.0, nperseg=nperseg, noverlap=nperseg // 2, detrend=False, axis=-1)
        keep = (f >= 0.5) & (f <= 30.0)
        s = np.log(p[..., keep] + 1e-20)
        s = s - s.mean(axis=1, keepdims=True)
        out.append(s.reshape(len(s), -1).astype(np.float32))
    return np.concatenate(out)


def fit_pca(z):
    from sklearn.decomposition import PCA

    pca = PCA(n_components=.95, svd_solver="full").fit(z)
    return lambda v: np.log1p(np.square(v - pca.inverse_transform(pca.transform(v))).mean(1))


def fit_msd(z):
    from sklearn.covariance import LedoitWolf

    model = LedoitWolf().fit(z)
    return model.mahalanobis


def fit_knn(z):
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=1).fit(z)
    return lambda v: nn.kneighbors(v)[0][:, 0] / np.sqrt(z.shape[1])


def fit_ae(z):
    import torch
    from torch import nn

    torch.manual_seed(CONFIG["seed"])
    torch.use_deterministic_algorithms(True)
    d = z.shape[1]
    h, c = CONFIG["ae_hidden"], CONFIG["ae_code"]
    model = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, c), nn.ReLU(), nn.Linear(c, h), nn.ReLU(), nn.Linear(h, d))
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["ae_lr"], weight_decay=CONFIG["ae_wd"])
    x = torch.from_numpy(z)
    for epoch in range(CONFIG["ae_epochs"]):
        loss = (model(x) - x).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"    ae final train loss {float(loss.detach()):.3f}", flush=True)
    model.eval()

    def score(v):
        with torch.no_grad():
            t = torch.from_numpy(v.astype(np.float32))
            return (model(t) - t).square().mean(1).numpy()
    return score


FIT = dict(trans_pca=fit_pca, trans_msd=fit_msd, trans_knn=fit_knn, trans_ae=fit_ae, trans_pca_fine=fit_pca)


def run(cli):
    from .multi_session import load_sessions, pools

    meta, raw = load_sessions(cli.hell_h5)
    feats = {256: trans_features(raw, 256), 512: trans_features(raw, 512)}
    print(f"features: {[(k, v.shape) for k, v in feats.items()]}", flush=True)
    held_all = sorted(meta.loc[meta.state.eq("UDS"), "record_id"].unique())
    rows, states = [], []
    for held in held_all:
        plan, regime = pools(meta, held)
        role = lambda recs, r: meta.index[meta.record_id.isin(recs) & meta.role.eq(r)].to_numpy()
        pool_fit = role(plan["multi"], "fit")
        groups = dict(cal=role(plan["single"], "cal"), same=role(plan["single"], "same"),
                      new=meta.index[meta.record_id.eq(held)].to_numpy(),
                      damage=meta.index[meta.regime.eq(regime) & meta.label.eq(1)].to_numpy())
        dstate = meta.loc[groups["damage"], "state"].to_numpy()
        for arm in ARMS:
            f = feats[512 if arm.endswith("_fine") else 256]
            mu, sd = f[pool_fit].mean(0), np.maximum(f[pool_fit].std(0), 1e-6)
            score = FIT[arm]((f[pool_fit] - mu) / sd)
            s = {g: score((f[idx] - mu) / sd) for g, idx in groups.items()}
            thr = float(np.quantile(s["cal"], CONFIG["quantile"], method="higher"))
            rows.append(dict(held=held, regime=regime, arm=arm, fit_windows=len(pool_fit), dim=f.shape[1],
                             auc_new=auc(s["damage"], s["new"]), auc_same=auc(s["damage"], s["same"]),
                             drift_auc=auc(s["new"], s["cal"]), recall=float((s["damage"] > thr).mean()),
                             fpr_new=float((s["new"] > thr).mean()), fpr_same=float((s["same"] > thr).mean())))
            states += [dict(held=held, arm=arm, state=d, auc=auc(s["damage"][dstate == d], s["new"]))
                       for d in sorted(set(dstate))]
            print(f"  {held} {arm}: AUC new {rows[-1]['auc_new']:.3f}, drift {rows[-1]['drift_auc']:.3f}", flush=True)
    cli.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cli.out / "metrics.csv", index=False)
    pd.DataFrame(states).to_csv(cli.out / "states.csv", index=False)


def report(out):
    t = pd.read_csv(Path(out) / "metrics.csv")
    s = pd.read_csv(Path(out) / "states.csv")
    cols = ["auc_new", "auc_same", "drift_auc", "recall", "fpr_new", "fpr_same"]
    pd.set_option("display.width", 200)
    print(f"===== Stage 1, HellBridge: mean over folds (folds: {t.held.nunique()}) =====")
    print(t.groupby("arm")[cols].mean().reindex(ARMS).round(3).to_string())
    print("--- P2_NM_Z folds only ---")
    print(t.loc[t.regime.eq("P2_NM_Z")].groupby("arm")[cols].mean().reindex(ARMS).round(3).to_string())
    print("--- damage AUC against the new session, per held-out recording ---")
    print(t.pivot_table(index="held", columns="arm", values="auc_new")[list(ARMS)].round(3).to_string())
    print("===== damage AUC by state (mean over folds) =====")
    print(s.pivot_table(index="arm", columns="state", values="auc").reindex(ARMS).round(2).to_string())
    m = t.groupby("arm").auc_new.mean()
    top = m.max()
    pick = next(a for a in SIMPLER if m[a] >= top - 0.005)
    print(f"\n===== Stage-1 selection (no verdict) =====")
    print(f"highest mean AUC {top:.3f} ({m.idxmax()}); carried to stage 2 on Z24: {pick} ({m[pick]:.3f})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/trans_plus"))
    parser.add_argument("--report-only", action="store_true")
    cli = parser.parse_args(argv)
    if not cli.report_only:
        write_provenance(cli.out, protocol="docs/en/protocol_trans_plus.md", config=CONFIG, hell_h5=str(cli.hell_h5))
        run(cli)
    report(cli.out)
    print(f"TRANS_PLUS_COMPLETE {cli.out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
