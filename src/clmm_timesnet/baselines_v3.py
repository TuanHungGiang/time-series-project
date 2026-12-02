"""Train the published baselines under evaluation protocol v3 (docs/en/protocol_v3.md).

Models (published code only, vendored at research/mdr_shm_kaggle commit 09d81a4):
PCA-SPE, LSTM-AE, TranAD, TimesNet (THUML), ModernTCN, ScatterAD, Keras CNN-AE.
Preprocessing variants: zscore, bandpass, window_rms, bandpass_rms (benchmark_v2.preprocess).

HellBridge: leave one healthy recording out, two folds per regime, time-blocked
fit/reference/calibration inside the training recording, test on the other healthy
recording and the eight damaged recordings.
Z24: locked record split, per-group models, fixed upper score direction, record median of
reference-scaled window scores, threshold at the 90th percentile of healthy validation records.

Every run writes metrics, AUC per damage state and learning curves, and prints flags that
point to where a model fails (no learning, memorising, energy-only scoring, threshold).
"""

import argparse
import importlib
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .baseline_diagnostics import MODELS, auc, fit_model, flags
from .benchmark_v2 import PREPROCESSING, preprocess
from .step0_sanity import git_commit, write_provenance

REGIMES = ("P2_NM_Z", "P2_SM_Z", "P2_SM_Y", "P1_SM_Z", "P1_SM_Y")
HB = re.compile(r"^MVS_(P\d)_(UDS|DS\d)_(NM|SM)_(Y|Z)_(\d+)$")


# ------------------------------------------------------------------ data

def load_hb_regime(h5, regime):
    import h5py
    from scipy.signal import detrend

    from .data.hellbridge import read_al40

    rows, windows, signals = [], [], {}
    with h5py.File(h5, "r") as source:
        for name in sorted(source):
            match = HB.match(name)
            if not match or f"{match[1]}_{match[3]}_{match[4]}" != regime:
                continue
            signal = read_al40(source[name])
            signals[name] = signal
            count = signal.shape[1] // 1024
            for i in range(count):
                windows.append(detrend(signal[:, i * 1024:(i + 1) * 1024], axis=1, type="linear").astype(np.float32))
                rows.append(dict(record_id=name, state=match[2], label=int(match[2] != "UDS"), index=i, count=count))
    return pd.DataFrame(rows), np.stack(windows), signals


# ------------------------------------------------------------------ input options (A, B, C)

INPUT = dict(train_stride=1024, augment=0, resample=0)  # set from the command line in main()


def variant_tag(kind):
    tag = kind
    if INPUT["train_stride"] != 1024:
        tag += f"_s{INPUT['train_stride']}"
    if INPUT["augment"]:
        tag += f"_aug{INPUT['augment']}"
    if INPUT["resample"]:
        tag += f"_rs{INPUT['resample']}"
    return tag


def finish(x):
    """(C) Resample every window to INPUT['resample'] points after preprocessing (FFT method)."""
    if not INPUT["resample"]:
        return x
    from scipy.signal import resample

    return resample(x, INPUT["resample"], axis=-1).astype(np.float32)


def overlapping(signal, stop, stride):
    """(A) Detrended 1,024-point windows from signal[:, :stop] with the given stride (training only)."""
    from scipy.signal import detrend

    starts = range(0, stop - 1024 + 1, stride)
    return np.stack([detrend(signal[:, s:s + 1024], axis=1, type="linear") for s in starts]).astype(np.float32)


def augment(raw, copies, rng):
    """(B) Session-like copies of healthy training windows, applied before preprocessing.

    Each copy multiplies the spectrum of all sensors by one smooth random gain curve (a different
    excitation spectrum, within about +-3 dB) and adds white noise at 20-40 dB SNR.
    """
    if copies <= 0:
        return raw
    n = raw.shape[-1]
    phase = np.linspace(0, 1, n // 2 + 1)
    out = [raw]
    for _ in range(copies):
        gain = np.zeros_like(phase)
        for j in (1, 2, 3):
            gain += rng.uniform(-0.12, 0.12) * np.cos(2 * np.pi * j * phase + rng.uniform(0, 2 * np.pi))
        spectrum = np.fft.rfft(raw, axis=-1) * np.exp(gain)
        copy = np.fft.irfft(spectrum, n=n, axis=-1)
        rms = np.sqrt(np.mean(np.square(copy), axis=(1, 2), keepdims=True))
        snr = rng.uniform(20, 40, size=(len(raw), 1, 1))
        copy = copy + rng.standard_normal(copy.shape) * rms * 10 ** (-snr / 20)
        out.append(copy.astype(np.float32))
    return np.concatenate(out)


def hb_folds(meta):
    """Leave-one-healthy-recording-out folds with time blocks in the training recording."""
    healthy = sorted(meta.loc[meta.label.eq(0), "record_id"].unique())
    if len(healthy) != 2:
        raise RuntimeError(f"Expected two healthy recordings, found {healthy}")
    for train_rec, held_rec in (healthy, healthy[::-1]):
        part = meta.loc[meta.record_id.eq(train_rec)]
        n = int(part["count"].iloc[0])
        a, b = int(0.6 * n), int(0.7 * n)
        idx = part.index.to_numpy()
        pos = part["index"].to_numpy()
        yield dict(train=train_rec, held=held_rec,
                   fit=idx[pos < a], ref=idx[(pos > a) & (pos < b)], cal=idx[pos > b],
                   healthy_test=meta.index[meta.record_id.eq(held_rec)].to_numpy(),
                   damage=meta.index[meta.label.eq(1)].to_numpy())


# ------------------------------------------------------------------ one model on one split

TRAIN = dict(batch_size=0, tranad_batched=True)  # set from the command line in main()


def train_and_score(name, x_fit, x_ref, groups, steps, source, device, curve):
    from .data.hellbridge import Normalizer

    norm = Normalizer.fit(x_fit)
    fit_n, ref_n = norm.transform(x_fit), norm.transform(x_ref)
    # Batch 0 means the whole fit set (capped at 256) in one optimizer update per epoch.
    batch = TRAIN["batch_size"] or min(len(fit_n), 256)
    per_epoch = len(fit_n) if name == "scatterad" else math.ceil(len(fit_n) / batch)
    epochs = 5 if steps <= 0 else max(1, math.ceil(steps / per_epoch))
    wrapped = fit_model(name, fit_n, ref_n, epochs, source, device, curve, batch=batch,
                        eval_every=max(1, epochs // 50), tranad_batched=TRAIN["tranad_batched"])
    scores = {k: wrapped.score(norm.transform(v)) for k, v in groups.items()}
    scores["ref"] = wrapped.score(ref_n)
    explained = np.nan
    if name != "scatterad" and "healthy_test" in groups:
        z = wrapped.to_model(norm.transform(groups["healthy_test"]))
        mu = wrapped.to_model(fit_n).mean(axis=(0, 2), keepdims=True)
        explained = float(1 - np.square(z - wrapped.reconstruct(z)).mean() / np.square(z - mu).mean())
    return scores, epochs, explained


def summarise_curve(curve, name):
    c = pd.DataFrame([r for r in curve if r["model"] == name])
    if c.empty:
        return {}
    last = c.iloc[-1]
    return dict(final_train_loss=float(last.train_loss), final_val_loss=float(last.val_loss),
                trivial_loss=float(last.trivial_loss),
                best_val_epoch=int(c.loc[c.val_loss.idxmin(), "epoch"]) if c.val_loss.notna().any() else -1)


# ------------------------------------------------------------------ HellBridge

def run_hb(cli, source, device, out):
    rows, states = [], []
    for regime in cli.regimes:
        meta, raw, signals = load_hb_regime(cli.hell_h5, regime)
        print(f"HellBridge {regime}: {meta.record_id.nunique()} recordings, {len(meta)} windows", flush=True)
        for kind in cli.preprocessing:
            vtag = variant_tag(kind)
            x = finish(preprocess(raw, kind))
            for fold in hb_folds(meta):
                for name in cli.models:
                    for seed in cli.seeds:
                        tag = f"{regime}/{vtag}/{name}/train_{fold['train'][-2:]}/seed{seed}"
                        target = out / "hellbridge" / tag
                        if (target / "metrics.csv").is_file():
                            rows += pd.read_csv(target / "metrics.csv").to_dict("records")
                            states += pd.read_csv(target / "states.csv").to_dict("records")
                            continue
                        print(f"=== HB {tag} ===", flush=True)
                        _seed(seed)
                        curve = []
                        groups = {k: x[fold[k]] for k in ("cal", "healthy_test", "damage")}
                        fit_raw = raw[fold["fit"]]
                        if INPUT["train_stride"] != 1024:
                            stop = int(meta.loc[fold["fit"], "index"].max() + 1) * 1024
                            fit_raw = overlapping(signals[fold["train"]], stop, INPUT["train_stride"])
                        fit_raw = augment(fit_raw, INPUT["augment"], np.random.default_rng(seed))
                        x_fit = finish(preprocess(fit_raw, kind))
                        s, epochs, explained = train_and_score(name, x_fit, x[fold["ref"]], groups,
                                                               cli.steps, source, device, curve)
                        threshold = float(np.quantile(s["cal"], 0.95, method="higher"))
                        energy = np.square(raw[np.r_[fold["healthy_test"], fold["damage"]]]).mean(axis=(1, 2))
                        row = dict(dataset="HellBridge", regime=regime, preprocessing=vtag, model=name, seed=seed,
                                   fit_windows=len(x_fit),
                                   train_recording=fold["train"], held_recording=fold["held"], epochs=epochs,
                                   auc=auc(s["damage"], s["healthy_test"]),
                                   recall=float((s["damage"] > threshold).mean()),
                                   fpr_healthy_test=float((s["healthy_test"] > threshold).mean()),
                                   fpr_calibration=float((s["cal"] > threshold).mean()),
                                   healthy_test_vs_calibration_auc=auc(s["healthy_test"], s["cal"]),
                                   spearman_score_energy=float(spearmanr(np.r_[s["healthy_test"], s["damage"]],
                                                                         energy).correlation),
                                   explained_healthy=explained, **summarise_curve(curve, name))
                        row["flags"] = "; ".join(flags(row))
                        dstate = meta.loc[fold["damage"], "state"].to_numpy()
                        st = [dict(row_key=tag, model=name, preprocessing=vtag, regime=regime, state=ds,
                                   auc=auc(s["damage"][dstate == ds], s["healthy_test"])) for ds in sorted(set(dstate))]
                        _save(target, row, st, curve)
                        rows.append(row)
                        states += st
                        _free(device)
    return rows, states


# ------------------------------------------------------------------ Z24

def run_z24(cli, source, device, out):
    from .data.z24 import load_manifest, split_training_windows, stable_sensor_map
    from .timesnet_native_1024 import load_z24, subset

    manifest = load_manifest(cli.z24_root)
    channel_map = stable_sensor_map(manifest)
    rows, states = [], []
    cache = {}
    for kind in cli.preprocessing:
        vtag = variant_tag(kind)
        for name in cli.models:
            for seed in cli.seeds:
                tag = f"{vtag}/{name}/seed{seed}"
                target = out / "z24" / tag
                if (target / "metrics.csv").is_file():
                    rows += pd.read_csv(target / "metrics.csv").to_dict("records")
                    states += pd.read_csv(target / "states.csv").to_dict("records")
                    continue
                print(f"=== Z24 {tag} ===", flush=True)
                record_scores, curve, explained = [], [], []
                for index, ((setup, excitation), channels) in enumerate(channel_map.items()):
                    cohort = manifest.loc[manifest.setup.eq(setup) & manifest.excitation.eq(excitation)]
                    key = (setup, excitation)
                    if key not in cache:
                        cache[key] = {r.record_id: subset(load_z24(Path(r.path), channels), cli.z24_windows)
                                      for r in cohort.itertuples()}
                    windows = {k: finish(preprocess(v, kind)) for k, v in cache[key].items()}
                    train = cohort.loc[cohort.split.eq("train")]
                    fit_raw, ref_raw = split_training_windows([cache[key][r] for r in train.record_id])
                    fit_raw = augment(fit_raw, INPUT["augment"], np.random.default_rng(seed + index))
                    fit, ref = finish(preprocess(fit_raw, kind)), finish(preprocess(ref_raw, kind))
                    # Validation damage records are never scored: labels are not used.
                    evaluation = cohort.loc[cohort.split.eq("test") | (cohort.split.eq("val") & cohort.label.eq(0))]
                    groups = {r.record_id: windows[r.record_id] for r in evaluation.itertuples()}
                    _seed(seed + 1009 * index)
                    group_curve = []
                    s, epochs, _ = train_and_score(name, fit, ref, groups, cli.steps, source, device, group_curve)
                    curve += [dict(c, group=f"{setup:02d}/{excitation}") for c in group_curve]
                    ref_log = np.log1p(np.maximum(s["ref"], 0))
                    center = np.median(ref_log)
                    scale = max(1.4826 * np.median(np.abs(ref_log - center)), 0.25 * ref_log.std(), 1e-4)
                    for r in evaluation.itertuples():
                        value = (np.log1p(np.maximum(s[r.record_id], 0)) - center) / scale
                        record_scores.append(dict(record_id=r.record_id, split=r.split, label=int(r.label),
                                                  state=str(r.state), score=float(np.median(value)),
                                                  group=f"{setup:02d}/{excitation}"))
                    _free(device)
                table = pd.DataFrame(record_scores)
                val_h = table.loc[table.split.eq("val") & table.label.eq(0), "score"].to_numpy()
                test = table.loc[table.split.eq("test")]
                threshold = float(np.quantile(val_h, 0.90, method="higher"))
                h, d = test.loc[test.label.eq(0), "score"].to_numpy(), test.loc[test.label.eq(1), "score"].to_numpy()
                row = dict(dataset="Z24", preprocessing=vtag, model=name, seed=seed, epochs=epochs,
                           auc=auc(d, h), recall=float((d > threshold).mean()),
                           fpr_healthy_test=float((h > threshold).mean()),
                           healthy_test_vs_calibration_auc=auc(h, val_h), spearman_score_energy=np.nan,
                           healthy_test_records=len(h), damage_test_records=len(d))
                cdf = pd.DataFrame(curve)
                if not cdf.empty:
                    last = cdf.sort_values("epoch").groupby("group").tail(1)
                    row.update(final_train_loss=float(last.train_loss.mean()),
                               final_val_loss=float(last.val_loss.mean()), trivial_loss=float(last.trivial_loss.mean()))
                row["flags"] = "; ".join(flags(row))
                tstate = test.loc[test.label.eq(1), "state"].to_numpy()
                st = [dict(row_key=tag, model=name, preprocessing=vtag, regime="Z24", state=s_,
                           auc=auc(d[tstate == s_], h)) for s_ in sorted(set(tstate))]
                table.to_csv(_mkdir(target) / "record_scores.csv", index=False)
                _save(target, row, st, curve)
                rows.append(row)
                states += st
    return rows, states


# ------------------------------------------------------------------ helpers and entry point

def _seed(seed):
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)


def _free(device):
    import torch

    if device.type == "cuda":
        torch.cuda.empty_cache()


def _mkdir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save(target, row, states, curve):
    _mkdir(target)
    pd.DataFrame([row]).to_csv(target / "metrics.csv", index=False)
    pd.DataFrame(states).to_csv(target / "states.csv", index=False)
    pd.DataFrame(curve).to_csv(target / "learning_curve.csv", index=False)


def report(rows, states, out):
    table = pd.DataFrame(rows)
    table.to_csv(out / "baselines_v3_runs.csv", index=False)
    pd.DataFrame(states).to_csv(out / "baselines_v3_states.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 160)
    for dataset, part in table.groupby("dataset"):
        print(f"\n===== {dataset}: AUC (mean over folds and seeds; rows model, columns preprocessing) =====")
        print(part.pivot_table(index="model", columns="preprocessing", values="auc", aggfunc="mean").round(3).to_string())
        print(f"===== {dataset}: AUC spread (min-max over folds and seeds) =====")
        spread = part.groupby(["model", "preprocessing"]).auc.agg(["min", "max", "count"]).round(3)
        print(spread.to_string())
        print(f"===== {dataset}: recall / healthy FPR at the calibration threshold =====")
        print(part.pivot_table(index="model", columns="preprocessing", values=["recall", "fpr_healthy_test"],
                               aggfunc="mean").round(3).to_string())
        print(f"===== {dataset}: diagnostics (mean) =====")
        cols = [c for c in ("explained_healthy", "spearman_score_energy", "healthy_test_vs_calibration_auc",
                            "final_train_loss", "final_val_loss", "trivial_loss") if c in part]
        print(part.groupby(["model", "preprocessing"])[cols].mean().round(3).to_string())
        print(f"===== {dataset}: flags (most frequent per model and preprocessing) =====")
        for (m, k), g in part.groupby(["model", "preprocessing"]):
            print(f"  {m:>10} | {k:<12} | {g['flags'].mode().iloc[0]}")
    st = pd.DataFrame(states)
    if not st.empty:
        print("\n===== AUC by damage state (mean over folds and seeds) =====")
        print(st.pivot_table(index=["regime", "model", "preprocessing"], columns="state", values="auc",
                             aggfunc="mean").round(2).to_string())


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=("HellBridge", "Z24"), default=["HellBridge", "Z24"])
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--z24-root", type=Path,
                        default=Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split"))
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/baselines_v3"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--preprocessing", nargs="+", choices=PREPROCESSING, default=list(PREPROCESSING))
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=["P2_NM_Z"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20270905])
    parser.add_argument("--steps", type=int, default=1000, help="optimizer updates; 0 = five epochs")
    parser.add_argument("--z24-windows", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = whole fit set (capped at 256)")
    parser.add_argument("--tranad-per-sample", action="store_true", help="use the vendored per-window TranAD trainer")
    parser.add_argument("--train-stride", type=int, default=1024,
                        help="(A) stride of HellBridge training windows; test windows never overlap")
    parser.add_argument("--augment", type=int, default=0, help="(B) session-like copies per healthy training window")
    parser.add_argument("--resample", type=int, default=0, help="(C) points per window after preprocessing, e.g. 640")
    cli = parser.parse_args(argv)
    INPUT.update(train_stride=cli.train_stride, augment=cli.augment, resample=cli.resample)
    TRAIN.update(batch_size=cli.batch_size, tranad_batched=not cli.tranad_per_sample)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    out = cli.out
    write_provenance(out, protocol="docs/en/protocol_v3.md", **{k: (str(v) if isinstance(v, Path) else v)
                                                                for k, v in vars(cli).items() if k != "out"},
                     device=str(device))
    rows, states = [], []
    if "HellBridge" in cli.datasets:
        r, s = run_hb(cli, source, device, out)
        rows += r
        states += s
    if "Z24" in cli.datasets:
        r, s = run_z24(cli, source, device, out)
        rows += r
        states += s
    report(rows, states, out)
    print(f"BASELINES_V3_COMPLETE {out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
