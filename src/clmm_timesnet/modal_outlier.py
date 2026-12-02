"""Modal features with outlier analysis on HellBridge (protocol: docs/en/protocol_modal_outlier.md).

Combines frequency domain decomposition (Brincker et al. 2001), Mahalanobis outlier analysis with
Ledoit-Wolf shrinkage (Worden et al. 2000) and PCA removal of benign variation (Yan et al. 2005).
Nothing is trained by gradient descent, so results are deterministic.

Layout and folds: ``multi_session.py`` (ten folds, each holding out one healthy recording).
Numerical safeguard not in the protocol text: normalised mode-shape entries are clipped to +-10
so that a window whose reference-sensor entry is near zero cannot dominate the distance.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .step0_sanity import git_commit, write_provenance

FS, NPERSEG, STEP, BAND, PEAKS, FMIN, FMAX = 100.0, 256, 128, 2, 8, 0.5, 30.0
ARMS = ("single_maha", "single_freq", "single_shape", "pooled_maha", "pooled_eov")
COMPARATOR = dict(model="TimesNet single, commit 751853d", auc_new_all=0.567, auc_new_p2=0.718)
RULE = dict(auc_new_all=0.617, auc_new_p2=0.718, arm="single_maha")


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


# ------------------------------------------------------------------ frequency domain decomposition

def fdd(raw, chunk=200):
    """First singular value s1 (n, F) and vector u1 (n, F, C) of each window's snapshot matrix."""
    from scipy.signal.windows import hann

    n, channels, length = raw.shape
    starts = range(0, length - NPERSEG + 1, STEP)
    freqs = np.fft.rfftfreq(NPERSEG, 1 / FS)
    keep = (freqs >= FMIN) & (freqs <= FMAX)
    taper = hann(NPERSEG, sym=False).astype(np.float32)
    s1, u1 = [], []
    for a in range(0, n, chunk):
        x = raw[a:a + chunk]
        seg = np.stack([x[:, :, s:s + NPERSEG] for s in starts], axis=1)  # n, S, C, L
        seg = seg - seg.mean(-1, keepdims=True)
        spec = np.fft.rfft(seg * taper, axis=-1)[..., keep].astype(np.complex64)  # n, S, C, F
        _, sv, vh = np.linalg.svd(spec.transpose(0, 3, 1, 2), full_matrices=False)  # n, F, S, C
        s1.append((sv[..., 0] ** 2).astype(np.float32))
        u1.append(vh[..., 0, :].conj())
    return freqs[keep], np.concatenate(s1), np.concatenate(u1)


def reference(s1_fit, u1_fit):
    """Reference peaks (bins) and, per peak, the sensor with the largest mean mode-shape magnitude."""
    from scipy.signal import find_peaks

    mean_log = np.log(s1_fit + 1e-30).mean(axis=0)
    peaks, props = find_peaks(mean_log, distance=3, prominence=0)
    order = np.argsort(props["prominences"])[::-1][:PEAKS]
    peaks = np.sort(peaks[order])
    sensors = np.array([int(np.abs(u1_fit[:, p, :]).mean(axis=0).argmax()) for p in peaks])
    return peaks, sensors


def features(s1, u1, freqs, peaks, sensors):
    """Per window: s1-weighted frequency centroid and normalised real mode shape at each peak."""
    n, nf = s1.shape
    rows = np.arange(n)
    freq, shape = [], []
    for p, r in zip(peaks, sensors):
        lo, hi = max(p - BAND, 0), min(p + BAND + 1, nf)
        band = s1[:, lo:hi]
        freq.append((band * freqs[lo:hi]).sum(1) / np.maximum(band.sum(1), 1e-30))
        u = u1[rows, lo + band.argmax(1), :]
        ref = u[:, r]
        ref = np.where(np.abs(ref) < 1e-12, 1e-12, ref)
        shape.append(np.clip(np.real(u / ref[:, None]), -10, 10))
    return np.stack(freq, axis=1), np.concatenate(shape, axis=1)


# ------------------------------------------------------------------ outlier scores

def mahalanobis(train, eov=False):
    from sklearn.covariance import LedoitWolf
    from sklearn.decomposition import PCA

    mu, sd = train.mean(0), train.std(0) + 1e-9
    z = (train - mu) / sd
    project = None
    if eov:
        pca = PCA().fit(z)
        q = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.5) + 1)
        basis, center = pca.components_[:q], pca.mean_
        project = lambda v: v - ((v - center) @ basis.T) @ basis
        z = project(z)
    model = LedoitWolf().fit(z)

    def score(x):
        v = (x - mu) / sd
        return model.mahalanobis(project(v) if project else v)

    return score


# ------------------------------------------------------------------ run

def run(cli):
    from .multi_session import load_sessions, pools

    meta, raw = load_sessions(cli.hell_h5)
    print(f"FDD on {len(raw)} windows", flush=True)
    freqs, s1, u1 = fdd(raw)
    held_all = sorted(meta.loc[meta.state.eq("UDS"), "record_id"].unique())
    rows, states = [], []
    for held in held_all:
        plan, regime = pools(meta, held)
        new = meta.index[meta.record_id.eq(held)].to_numpy()
        damage = meta.index[meta.regime.eq(regime) & meta.label.eq(1)].to_numpy()
        for arm in ARMS:
            pool = plan["single"] if arm.startswith("single") else plan["multi"]
            train = meta.record_id.isin(pool)
            pick = lambda role: meta.index[train & meta.role.eq(role)].to_numpy()
            fit, cal, same = pick("fit"), pick("cal"), pick("same")
            peaks, sensors = reference(s1[fit], u1[fit])
            freq, shape = features(s1, u1, freqs, peaks, sensors)
            x = {"freq": freq, "shape": shape}.get(arm.split("_")[1], np.concatenate([freq, shape], axis=1))
            score = mahalanobis(x[fit], eov=arm == "pooled_eov")
            s = {k: score(x[v]) for k, v in (("cal", cal), ("same", same), ("new", new), ("damage", damage))}
            thr = float(np.quantile(s["cal"], 0.95, method="higher"))
            row = dict(held=held, regime=regime, arm=arm, sessions=len(pool), fit_windows=len(fit),
                       peaks_hz=" ".join(f"{freqs[p]:.2f}" for p in peaks),
                       auc_new=auc(s["damage"], s["new"]), auc_same=auc(s["damage"], s["same"]),
                       drift_auc=auc(s["new"], s["cal"]), recall=float((s["damage"] > thr).mean()),
                       fpr_new=float((s["new"] > thr).mean()), fpr_same=float((s["same"] > thr).mean()))
            rows.append(row)
            dstate = meta.loc[damage, "state"].to_numpy()
            states += [dict(held=held, arm=arm, state=d, auc=auc(s["damage"][dstate == d], s["new"]))
                       for d in sorted(set(dstate))]
            print(f"  {held} {arm}: AUC new {row['auc_new']:.3f}, drift {row['drift_auc']:.3f}", flush=True)
    out = cli.out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(states).to_csv(out / "states.csv", index=False)


def report(out):
    t = pd.read_csv(Path(out) / "metrics.csv")
    s = pd.read_csv(Path(out) / "states.csv")
    cols = ["auc_new", "auc_same", "drift_auc", "recall", "fpr_new", "fpr_same"]
    print("===== HellBridge modal features: mean over ten folds =====")
    print(t.groupby("arm")[cols].mean().round(3).to_string())
    print("--- P2_NM_Z folds only ---")
    print(t.loc[t.regime.eq("P2_NM_Z")].groupby("arm")[cols].mean().round(3).to_string())
    print("--- damage AUC against the new session, per held-out recording ---")
    print(t.pivot_table(index="held", columns="arm", values="auc_new").round(3).to_string())
    print("--- reference peaks (Hz), single pool ---")
    print(t.loc[t.arm.eq("single_maha"), ["held", "peaks_hz"]].to_string(index=False))
    print("===== damage AUC by state (mean over folds) =====")
    print(s.pivot_table(index="arm", columns="state", values="auc").round(2).to_string())
    main_arm = t.loc[t.arm.eq(RULE["arm"])]
    a_all = main_arm.auc_new.mean()
    a_p2 = main_arm.loc[main_arm.regime.eq("P2_NM_Z"), "auc_new"].mean()
    ok1, ok2 = a_all >= RULE["auc_new_all"], a_p2 >= RULE["auc_new_p2"]
    print(f"\n===== Decision rule ({RULE['arm']} against {COMPARATOR['model']}) =====")
    print(f"1. mean AUC over ten folds {a_all:.3f} (need >= {RULE['auc_new_all']}): {'PASS' if ok1 else 'FAIL'}")
    print(f"2. mean AUC over P2_NM_Z folds {a_p2:.3f} (need >= {RULE['auc_new_p2']}): {'PASS' if ok2 else 'FAIL'}")
    print("verdict:", "IMPROVEMENT" if ok1 and ok2 else "NO IMPROVEMENT")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/modal_outlier"))
    parser.add_argument("--report-only", action="store_true")
    cli = parser.parse_args(argv)
    if not cli.report_only:
        write_provenance(cli.out, protocol="docs/en/protocol_modal_outlier.md", rule=RULE, comparator=COMPARATOR,
                         fdd=dict(fs=FS, nperseg=NPERSEG, step=STEP, band=BAND, peaks=PEAKS, fmin=FMIN, fmax=FMAX),
                         hell_h5=str(cli.hell_h5))
        run(cli)
    report(cli.out)
    print(f"MODAL_OUTLIER_COMPLETE {cli.out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
