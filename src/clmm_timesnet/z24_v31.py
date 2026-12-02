"""Protocol v3.1 (docs/en/protocol_v3_1.md): Z24 on the five reference channels with held-out healthy records.

Stages: ``spectral`` (pca, ridge_xs, ridge_stab on Z24, CPU), ``timesnet --part k/n`` (tn_single,
tn_pooled on Z24, GPU) and ``hellbridge`` (pca, ridge_xs, ridge_stab with the inputs, folds and
pool of ``spectral_ladder.py``; exploratory). Every window score is saved.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .axis_compare import auc, recall_at
from .spectral_ladder import fit_pca, fit_ridge_errors, pca_score, standardiser
from .step0_sanity import git_commit, write_provenance

REFS = ["R1V", "R2V", "R2L", "R2T", "R3V"]
WINDOWS = 60
ROLES = ("fit",) * 5 + ("ref", "cal", "cal") + ("same",) * 4
SPECTRAL = ("pca", "ridge_xs", "ridge_stab")
TN = {"tn_single": "single", "tn_pooled": "pooled"}
ARMS = SPECTRAL + tuple(TN)
CONFIG = dict(quantile=0.95, steps=1000, batch_cap=64, amp=True, preprocessing="bandpass_rms", seed=20270905,
              margin=0.03, min_wins=22, max_sep_gain=0.05, boot=10000)


# ------------------------------------------------------------------ data

def load_z24(root):
    from scipy.signal import detrend

    from .data.z24 import read_stable_vertical

    manifest = pd.read_csv(root / "metadata" / "records_manifest.csv", dtype={"state": str})
    manifest = manifest.loc[manifest.label.isin([0, 1])].sort_values("record_id").reset_index(drop=True)
    rows, windows = [], []
    for r in manifest.itertuples():
        signal = read_stable_vertical(root / r.relative_path, REFS)
        if signal.shape[1] // 1024 < WINDOWS:
            raise RuntimeError(f"{r.record_id}: too short")
        for i in range(WINDOWS):
            windows.append(detrend(signal[:, i * 1024:(i + 1) * 1024], axis=1, type="linear").astype(np.float32))
            rows.append(dict(record_id=r.record_id, state=r.state, excitation=r.excitation, setup=int(r.setup),
                             label=int(r.label), window_index=i, role=ROLES[i % 12] if r.label == 0 else "damage"))
    print(f"Z24: {len(manifest)} records, {len(windows)} windows, channels {REFS}", flush=True)
    return pd.DataFrame(rows), np.stack(windows)


def z24_folds(meta):
    role = lambda recs, r: meta.index[meta.record_id.isin(recs) & meta.role.eq(r)].to_numpy()
    healthy = meta.loc[meta.label.eq(0)].drop_duplicates("record_id")
    for h in healthy.sort_values("record_id").itertuples():
        same_exc = healthy.loc[healthy.excitation.eq(h.excitation) & ~healthy.record_id.eq(h.record_id)]
        plan = dict(pooled=same_exc.record_id.tolist(),
                    single=same_exc.loc[same_exc.setup.eq(h.setup)].record_id.tolist())
        assert len(plan["pooled"]) == 17 and len(plan["single"]) == 1, (h.record_id, plan)
        damage = meta.index[meta.label.eq(1) & meta.excitation.eq(h.excitation)].to_numpy()
        yield h.record_id, h.excitation, plan, role, damage


# ------------------------------------------------------------------ metrics

def evaluate(s, groups, meta):
    thr = float(np.quantile(s["cal"], CONFIG["quantile"], method="higher"))
    drift = auc(s["new"], s["cal"])
    dmeta = meta.loc[groups["damage"]]
    med = pd.Series(s["damage"]).groupby(dmeta.record_id.to_numpy()).median()
    held_med = float(np.median(s["new"]))
    row = dict(auc_new=auc(s["damage"], s["new"]), auc_same=auc(s["damage"], s["same"]), drift_auc=drift,
               sep2=max(drift, 1 - drift), recall_fpr10=recall_at(s, 0.10), recall_fpr05=recall_at(s, 0.05),
               recall_thr=float((s["damage"] > thr).mean()), fpr_new_thr=float((s["new"] > thr).mean()),
               record_auc=float((med > held_med).mean() + 0.5 * (med == held_med).mean()))
    states = dmeta.state.to_numpy()
    st = {d: auc(s["damage"][states == d], s["new"]) for d in sorted(set(states))}
    return row, st


def save(out, held, extra, arm, s, groups, meta):
    row, st = evaluate(s, groups, meta)
    target = out / held / arm
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / "scores.npz", **s)
    pd.DataFrame([dict(held=held, arm=arm, state=d, auc=a) for d, a in st.items()]).to_csv(target / "states.csv", index=False)
    pd.DataFrame([dict(held=held, arm=arm, **extra, **row)]).to_csv(target / "metrics.csv", index=False)
    print(f"  {held} {arm}: AUC new {row['auc_new']:.3f}, sep2 {row['sep2']:.3f}, recall@FPR10 {row['recall_fpr10']:.3f}, "
          f"record AUC {row['record_auc']:.3f}", flush=True)


# ------------------------------------------------------------------ spectral arms

def stability_weights(err_fit, records):
    """w = W / (W + B) per (channel, bin) from the signed standardised errors on the fit windows."""
    e = err_fit  # n, C, F
    frame = pd.DataFrame({"r": records})
    groups = [np.flatnonzero(frame.r.to_numpy() == r) for r in frame.r.unique()]
    means = np.stack([e[g].mean(0) for g in groups])
    within = np.mean([e[g].var(0) for g in groups], axis=0)
    between = means.var(0)
    return within / np.maximum(within + between, 1e-12)


def spectral_fold(out, held, extra, lp, meta, fit, ref, groups, arms):
    import torch

    need = [a for a in arms if a in SPECTRAL and not (out / held / a / "metrics.csv").is_file()]
    if not need:
        return
    n, n_c, n_f = lp.shape
    if "pca" in need:
        rel = (lp - lp.mean(1, keepdims=True)).reshape(n, -1)
        std = standardiser(rel, fit)
        pca = fit_pca(std(rel[fit]))
        s = {g: pca_score(pca, std(rel[i])) for g, i in groups.items()}
        save(out, held, dict(extra, components=pca.n_components_), "pca", s, groups, meta)
    if {"ridge_xs", "ridge_stab"} & set(need):
        errors, alpha, val = fit_ridge_errors(lp, fit, ref, torch.device("cpu"))
        err = {g: errors(i) for g, i in groups.items()}
        if "ridge_xs" in need:
            s = {g: np.log1p(e.mean((1, 2))) for g, e in err.items()}
            save(out, held, dict(extra, alpha=alpha), "ridge_xs", s, groups, meta)
        if "ridge_stab" in need:
            w = stability_weights(errors(fit, signed=True), meta.loc[fit, "record_id"].to_numpy())
            s = {g: np.log1p((e * w).sum((1, 2)) / w.sum()) for g, e in err.items()}
            save(out, held, dict(extra, alpha=alpha, weight_mean=float(w.mean()), weight_min=float(w.min())),
                 "ridge_stab", s, groups, meta)


def run_spectral(cli):
    from .axis_compare import log_power

    meta, raw = load_z24(cli.z24_root)
    lp = log_power(raw)
    del raw
    for held, exc, plan, role, damage in z24_folds(meta):
        fit, ref = role(plan["pooled"], "fit"), role(plan["pooled"], "ref")
        groups = dict(cal=role(plan["pooled"], "cal"), same=role(plan["pooled"], "same"),
                      new=meta.index[meta.record_id.eq(held)].to_numpy(), damage=damage)
        spectral_fold(cli.out / "z24", held, dict(excitation=exc, pool="pooled", fit_windows=len(fit)),
                      lp, meta, fit, ref, groups, cli.arms)


def run_hellbridge(cli):
    from .axis_compare import folds, load, log_power

    meta, raw = load(cli.hell_h5)
    lp = log_power(raw)
    del raw
    for held, regime, plan, role, groups in folds(meta):
        fit, ref = role(plan["multi"], "fit"), role(plan["multi"], "ref")
        spectral_fold(cli.out / "hellbridge", held, dict(regime=regime, pool="pooled", fit_windows=len(fit)),
                      lp, meta, fit, ref, groups, cli.arms)


# ------------------------------------------------------------------ TimesNet

def run_timesnet(cli):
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
    meta, raw = load_z24(cli.z24_root)
    x = preprocess(raw, CONFIG["preprocessing"])
    del raw
    out = cli.out / "z24"
    k, parts = (int(v) for v in cli.part.split("/"))
    for held, exc, plan, role, damage in list(z24_folds(meta))[k::parts]:
        for arm, pool in TN.items():
            if arm not in cli.arms or (out / held / arm / "metrics.csv").is_file():
                continue
            fit, ref = role(plan[pool], "fit"), role(plan[pool], "ref")
            groups = dict(cal=role(plan[pool], "cal"), same=role(plan[pool], "same"),
                          new=meta.index[meta.record_id.eq(held)].to_numpy(), damage=damage)
            print(f"=== held={held} arm={arm} fit={len(fit)} ===", flush=True)
            norm = Normalizer.fit(x[fit])
            curve = []
            model = si.fit_timesnet(source, norm.transform(x[fit]), np.zeros(len(fit), dtype=int),
                                    norm.transform(x[ref]), "single", device, cli.seed, curve)
            s = {g: mse_scores(source, model, norm.transform(x[i]), device) for g, i in groups.items()}
            save(out, held, dict(excitation=exc, pool=pool, fit_windows=len(fit),
                                 final_train_loss=curve[-1]["train_loss"], final_val_loss=curve[-1]["val_loss"]),
                 arm, s, groups, meta)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ------------------------------------------------------------------ report

def compare(a, r10, sep, arm, base, n_folds, min_wins):
    d = (a[arm] - a[base]).to_numpy()
    rng = np.random.default_rng(CONFIG["seed"])
    boot = d[rng.integers(0, len(d), (CONFIG["boot"], len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    wins = int((d > 0).sum())
    ok = (d.mean() >= CONFIG["margin"] and r10[arm] >= r10[base] and wins >= min_wins
          and sep[arm] <= sep[base] + CONFIG["max_sep_gain"])
    print(f"  {arm} vs {base}: AUC {a[arm].mean():.3f} vs {a[base].mean():.3f} (diff {d.mean():+.3f}, 95% CI "
          f"[{lo:+.3f}, {hi:+.3f}], higher in {wins}/{n_folds}); recall@FPR10 {r10[arm]:.3f} vs {r10[base]:.3f}; "
          f"sep2 {sep[arm]:.3f} vs {sep[base]:.3f}: {'PASS' if ok else 'FAIL'}")


def report_dir(root, by):
    files = sorted(Path(root).glob("*/*/metrics.csv"))
    if not files:
        return None
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    st = pd.concat([pd.read_csv(f.with_name("states.csv")) for f in files], ignore_index=True)
    arms = [a for a in ARMS if a in set(t.arm)]
    cols = ["auc_new", "auc_same", "drift_auc", "sep2", "recall_fpr10", "recall_fpr05", "recall_thr", "fpr_new_thr",
            "record_auc"]
    pd.set_option("display.width", 240)
    print(f"===== {Path(root).name}: mean over folds (folds per arm: {t.groupby('arm').size().to_dict()}) =====")
    print(t.groupby("arm")[cols].mean().reindex(arms).round(3).to_string())
    print(f"--- damage AUC against the new record by {by} ---")
    print(t.pivot_table(index="arm", columns=by, values="auc_new").reindex(arms).round(3).to_string())
    print("--- damage AUC by state ---")
    print(st.pivot_table(index="arm", columns="state", values="auc").reindex(arms).round(2).to_string())
    return t


def report(out):
    t = report_dir(Path(out) / "z24", "excitation")
    if t is not None:
        a = t.pivot_table(index="held", columns="arm", values="auc_new")
        r10, sep = t.groupby("arm").recall_fpr10.mean(), t.groupby("arm").sep2.mean()
        full = lambda arm: arm in a and a[arm].notna().sum() == 36
        print("\n===== Rules (36 folds) =====")
        if full("pca") and full("ridge_xs"):
            print("1. primary:")
            compare(a, r10, sep, "ridge_xs", "pca", 36, CONFIG["min_wins"])
        if full("pca") and full("ridge_stab"):
            print("2. exploratory:")
            compare(a, r10, sep, "ridge_stab", "pca", 36, CONFIG["min_wins"])
            print(f"   ridge_stab vs ridge_xs: {a['ridge_stab'].mean():.3f} vs {a['ridge_xs'].mean():.3f}"
                  if full("ridge_xs") else "")
        if full("pca") and full("tn_single") and full("tn_pooled"):
            best = max(("tn_single", "tn_pooled"), key=lambda k: a[k].mean())
            ok = a["pca"].mean() >= a[best].mean() + CONFIG["margin"]
            print(f"3. repetition: pca {a['pca'].mean():.3f} vs {best} {a[best].mean():.3f}: "
                  f"{'REPEATS the HellBridge ordering' if ok else 'does not repeat'}")
    h = report_dir(Path(out) / "hellbridge", "regime")
    if h is not None:
        print("(HellBridge companion run: exploratory, no rule; pca and ridge_xs should give 0.735 and 0.761)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--z24-root", type=Path, default=Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split"))
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/z24_v31"))
    parser.add_argument("--stage", choices=("spectral", "timesnet", "hellbridge"), default="spectral")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--steps", type=int, default=CONFIG["steps"], help="locked at 1000; change only for smoke tests")
    parser.add_argument("--report-only", action="store_true")
    cli = parser.parse_args(argv)
    if not cli.report_only:
        write_provenance(cli.out / f"provenance_{cli.stage}_{cli.part.replace('/', 'of')}", protocol="docs/en/protocol_v3_1.md",
                         config=CONFIG, arms=cli.arms, steps=cli.steps, seed=cli.seed, channels=REFS)
        dict(spectral=run_spectral, timesnet=run_timesnet, hellbridge=run_hellbridge)[cli.stage](cli)
    report(cli.out)
    print(f"Z24_V31_COMPLETE {cli.out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
