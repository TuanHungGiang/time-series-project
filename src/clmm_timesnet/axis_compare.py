"""40 vertical against 75 two-axis channels for TimesNet and PCA on HellBridge (docs/en/protocol_axis_compare.md).

Channels: AL01-AL40 z (``ch40``), plus AG01-AG18 z and AG01-AG18 y except AG09 (``ch75``).
Folds, groups and calibration of ``multi_session.py``. ``--stage pca`` runs the deterministic
CPU arms, ``--stage timesnet --part k/n`` the GPU arms. Every window score is saved.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .step0_sanity import git_commit, write_provenance

AL = [(f"AL{i:02d}", "z") for i in range(1, 41)]
AGZ = [(f"AG{i:02d}", "z") for i in range(1, 19)]
AGY = [(f"AG{i:02d}", "y") for i in range(1, 19) if i != 9]
CHANNELS = AL + AGZ + AGY  # 75; the first 40 are ch40
VERTICAL, LATERAL = np.arange(58), np.arange(58, 75)
TN_ARMS = {"tn_single_40": ("single", 40), "tn_single_75": ("single", 75),
           "tn_pooled_40": ("multi", 40), "tn_pooled_75": ("multi", 75)}
PCA_ARMS = {"pca_single_40": ("single", 40, "all"), "pca_single_75": ("single", 75, "all"),
            "pca_pooled_40": ("multi", 40, "all"), "pca_pooled_75": ("multi", 75, "all"),
            "pca_axis_75": ("multi", 75, "axis"), "pca_axis_ratio_75": ("multi", 75, "axis_ratio")}
ARMS = list(TN_ARMS) + list(PCA_ARMS)
CONFIG = dict(steps=1000, batch_cap=64, amp=True, preprocessing="bandpass_rms", infer=64, nperseg=256)
REFERENCE_ORDER = ("pca_pooled_75", "pca_single_75", "tn_single_75", "tn_pooled_75")


def load(h5):
    """Same windows and roles as ``multi_session.load_sessions``, on the 75 channels."""
    import h5py
    from scipy.signal import detrend

    from .multi_session import PATTERN, WINDOWS

    rows, windows = [], []
    with h5py.File(h5, "r") as source:
        for name in sorted(source):
            match = PATTERN.match(name)
            if not match:
                continue
            position, state, excitation, axis, _ = match.groups()
            acc = source[name]["acceleration"]
            values = [np.asarray(acc[s][a], np.float32) for s, a in CHANNELS]
            n = min(map(len, values))
            signal = np.stack([v[:n] for v in values])
            if n // 1024 < WINDOWS:
                raise RuntimeError(f"{name}: {n // 1024} windows, need {WINDOWS}")
            for index in range(WINDOWS):
                windows.append(detrend(signal[:, index * 1024:(index + 1) * 1024], axis=1, type="linear").astype(np.float32))
                role = "damage"
                if state == "UDS":
                    role = ("fit",) * 5 + ("ref", "cal", "cal") + ("same",) * 4
                    role = role[index % 12]
                rows.append(dict(record_id=name, state=state, regime=f"{position}_{excitation}_{axis}",
                                 label=int(state != "UDS"), window_index=index, role=role))
            print(f"  load {name}", flush=True)
    return pd.DataFrame(rows), np.stack(windows)


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def recall_at(s, fpr):
    """Recall when the threshold lets floor(fpr * n) new-session windows exceed it."""
    k = int(np.floor(fpr * len(s["new"])))
    thr = np.sort(s["new"])[::-1][k]
    return float((s["damage"] > thr).mean())


def metrics(s, dstate):
    thr = float(np.max(s["cal"]))
    row = dict(auc_new=auc(s["damage"], s["new"]), auc_same=auc(s["damage"], s["same"]),
               drift_auc=auc(s["new"], s["cal"]), recall_thr=float((s["damage"] > thr).mean()),
               fpr_new_thr=float((s["new"] > thr).mean()), fpr_same_thr=float((s["same"] > thr).mean()),
               recall_fpr10=recall_at(s, 0.10), recall_fpr05=recall_at(s, 0.05))
    states = {d: auc(s["damage"][dstate == d], s["new"]) for d in sorted(set(dstate))}
    return row, states


def folds(meta):
    from .multi_session import pools

    role = lambda recs, r: meta.index[meta.record_id.isin(recs) & meta.role.eq(r)].to_numpy()
    for held in sorted(meta.loc[meta.state.eq("UDS"), "record_id"].unique()):
        plan, regime = pools(meta, held)
        groups = dict(cal=role(plan["single"], "cal"), same=role(plan["single"], "same"),
                      new=meta.index[meta.record_id.eq(held)].to_numpy(),
                      damage=meta.index[meta.regime.eq(regime) & meta.label.eq(1)].to_numpy())
        yield held, regime, plan, role, groups


def save(out, held, regime, arm, s, dstate, extra):
    row, states = metrics(s, dstate)
    target = out / held / arm
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / "scores.npz", damage_state=dstate, **s)
    pd.DataFrame([dict(held=held, arm=arm, state=d, auc=a) for d, a in states.items()]).to_csv(target / "states.csv", index=False)
    pd.DataFrame([dict(held=held, regime=regime, arm=arm, **extra, **row)]).to_csv(target / "metrics.csv", index=False)
    print(f"  {held} {arm}: AUC new {row['auc_new']:.3f}, drift {row['drift_auc']:.3f}, "
          f"recall@FPR10 {row['recall_fpr10']:.3f}", flush=True)


def log_power(raw):
    from scipy.signal import welch

    out = []
    for a in range(0, len(raw), 300):
        f, p = welch(raw[a:a + 300], fs=100.0, nperseg=CONFIG["nperseg"], noverlap=CONFIG["nperseg"] // 2,
                     detrend=False, axis=-1)
        keep = (f >= 0.5) & (f <= 30.0)
        out.append(np.log(p[..., keep] + 1e-20).astype(np.float32))
    return np.concatenate(out)  # N, C, F


def features(lp, channels, mode):
    s = lp[:, :channels]
    if mode == "all":
        z = s - s.mean(axis=1, keepdims=True)
    else:
        v, l = s[:, VERTICAL], s[:, LATERAL]
        z = np.concatenate([v - v.mean(axis=1, keepdims=True), l - l.mean(axis=1, keepdims=True)], axis=1)
        if mode == "axis_ratio":
            z = np.concatenate([z, (l.mean(axis=1) - v.mean(axis=1))[:, None]], axis=1)
    return z.reshape(len(z), -1)


def run_pca(cli, meta, raw):
    from sklearn.decomposition import PCA

    lp = log_power(raw)
    print(f"log power {lp.shape}", flush=True)
    for held, regime, plan, role, groups in folds(meta):
        dstate = meta.loc[groups["damage"], "state"].to_numpy()
        for arm in cli.arms:
            if arm not in PCA_ARMS or (cli.out / held / arm / "metrics.csv").is_file():
                continue
            pool, channels, mode = PCA_ARMS[arm]
            f = features(lp, channels, mode)
            fit = role(plan[pool], "fit")
            mu, sd = f[fit].mean(0), np.maximum(f[fit].std(0), 1e-6)
            pca = PCA(n_components=.95, svd_solver="full").fit((f[fit] - mu) / sd)

            def score(idx):
                v = (f[idx] - mu) / sd
                return np.log1p(np.square(v - pca.inverse_transform(pca.transform(v))).mean(1))

            s = {g: score(idx) for g, idx in groups.items()}
            save(cli.out, held, regime, arm, s, dstate, dict(fit_windows=len(fit), dim=f.shape[1], components=pca.n_components_))


def run_timesnet(cli, meta, raw):
    import torch

    from . import session_invariant as si
    from .benchmark_v2 import preprocess
    from .data.hellbridge import Normalizer
    from .timesnet_blocks import mse_scores

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    si.CONFIG.update(steps=cli.steps, batch_cap=CONFIG["batch_cap"], amp=CONFIG["amp"])
    x = {c: preprocess(raw[:, :c], CONFIG["preprocessing"]) for c in (40, 75)}
    k, parts = (int(v) for v in cli.part.split("/"))
    for held, regime, plan, role, groups in list(folds(meta))[k::parts]:
        dstate = meta.loc[groups["damage"], "state"].to_numpy()
        for arm in cli.arms:
            if arm not in TN_ARMS or (cli.out / held / arm / "metrics.csv").is_file():
                continue
            pool, channels = TN_ARMS[arm]
            fit, ref = role(plan[pool], "fit"), role(plan[pool], "ref")
            print(f"=== held={held} arm={arm} fit={len(fit)} ===", flush=True)
            xc = x[channels]
            norm = Normalizer.fit(xc[fit])
            curve = []
            model = si.fit_timesnet(source, norm.transform(xc[fit]), np.zeros(len(fit), dtype=int),
                                    norm.transform(xc[ref]), "single", device, cli.seed, curve)
            s = {g: mse_scores(source, model, norm.transform(xc[idx]), device) for g, idx in groups.items()}
            pd.DataFrame(curve).to_csv(cli.out / f"curve_{held}_{arm}.csv", index=False)
            save(cli.out, held, regime, arm, s, dstate,
                 dict(fit_windows=len(fit), params=sum(p.numel() for p in model.parameters()),
                      final_train_loss=curve[-1]["train_loss"], final_val_loss=curve[-1]["val_loss"]))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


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
    print(f"===== HellBridge 40 vs 75 channels: mean over folds (folds per arm: {t.groupby('arm').size().to_dict()}) =====")
    print(t.groupby("arm")[cols].mean().reindex(arms).round(3).to_string())
    print("--- damage AUC against the new session by regime ---")
    print(t.pivot_table(index="arm", columns="regime", values="auc_new").reindex(arms).round(3).to_string())
    print("--- per held-out recording ---")
    print(t.pivot_table(index="held", columns="arm", values="auc_new")[arms].round(3).to_string())
    print("===== damage AUC by state (mean over folds) =====")
    sp = st.pivot_table(index="arm", columns="state", values="auc").reindex(arms)
    for name, cols_ in (("DS1-2", ["DS1", "DS2"]), ("DS4-7", ["DS4", "DS5", "DS6", "DS7"])):
        sp[name] = sp[[c for c in cols_ if c in sp]].mean(1)
    print(sp.round(2).to_string())
    m, d, r10 = (t.groupby("arm")[c].mean() for c in ("auc_new", "drift_auc", "recall_fpr10"))
    n = t.groupby("arm").size()
    full = lambda a: a in m.index and n[a] == 10
    print(f"\n===== Questions (folds present: {t.held.nunique()} of 10) =====")
    if full("tn_single_40") and full("tn_single_75"):
        ok = m["tn_single_75"] >= m["tn_single_40"] + 0.03
        print(f"1. tn_single_75 {m['tn_single_75']:.3f} vs tn_single_40 {m['tn_single_40']:.3f} (need >= "
              f"{m['tn_single_40'] + 0.03:.3f}): lateral channels {'HELP' if ok else 'DO NOT HELP'} TimesNet")
        if full("tn_pooled_40") and full("tn_pooled_75"):
            print(f"   pooled pair: {m['tn_pooled_75']:.3f} vs {m['tn_pooled_40']:.3f}")
    if all(full(a) for a in REFERENCE_ORDER):
        top = max(m[a] for a in REFERENCE_ORDER)
        ref = next(a for a in REFERENCE_ORDER if m[a] >= top - 0.005)
        print(f"2. HellBridge reference on 75 channels: {ref} ({m[ref]:.3f}; highest {top:.3f}), chosen on these folds, no claim")
    if all(full(a) for a in ("pca_pooled_75", "pca_axis_75", "pca_axis_ratio_75")):
        for a in ("pca_axis_75", "pca_axis_ratio_75"):
            ok = m[a] >= m["pca_pooled_75"] + 0.03 and r10[a] >= r10["pca_pooled_75"]
            print(f"3. {a} {m[a]:.3f} (recall@FPR10 {r10[a]:.3f}) vs pca_pooled_75 {m['pca_pooled_75']:.3f} "
                  f"({r10['pca_pooled_75']:.3f}): {'CANDIDATE (needs Z24)' if ok else 'not a candidate'}")
    if full("pca_pooled_40") and full("pca_pooled_75"):
        flag = d["pca_pooled_75"] >= d["pca_pooled_40"] + 0.05
        print(f"4. drift AUC pca_pooled_75 {d['pca_pooled_75']:.3f} vs pca_pooled_40 {d['pca_pooled_40']:.3f}: "
              f"{'FLAG: lateral gain partly session-related' if flag else 'no flag'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/axis_compare"))
    parser.add_argument("--stage", choices=("pca", "timesnet"), default="pca")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--part", default="0/1", help="k/n: TimesNet folds k, k+n, ...")
    parser.add_argument("--seed", type=int, default=20270905)
    parser.add_argument("--steps", type=int, default=CONFIG["steps"], help="locked at 1000; change only for smoke tests")
    parser.add_argument("--report-only", action="store_true")
    cli = parser.parse_args(argv)
    if not cli.report_only:
        write_provenance(cli.out / f"provenance_{cli.stage}_{cli.part.replace('/', 'of')}",
                         protocol="docs/en/protocol_axis_compare.md", config=CONFIG, arms=cli.arms,
                         steps=cli.steps, seed=cli.seed, channels=[f"{s}/{a}" for s, a in CHANNELS])
        meta, raw = load(cli.hell_h5)
        (run_pca if cli.stage == "pca" else run_timesnet)(cli, meta, raw)
    report(cli.out)
    print(f"AXIS_COMPARE_COMPLETE {cli.out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
