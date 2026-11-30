"""HellBridge recording-leakage check for unsupervised detectors.

The paper split (svendsen2022, P2_NM_Z) draws healthy fit, calibration and test windows
from the same two healthy recordings, UDS_01 and UDS_02, while the 640 damaged windows
come from eight other recordings. A detector can then separate damage partly because it
separates a seen recording from an unseen one.

This check trains each detector on one healthy recording only (its 25 fit, 5 reference
and 10 calibration windows of the paper split) and scores three groups:

* same    the 40 healthy test windows of the training recording (paper-style healthy test)
* new     all 80 windows of the other healthy recording (never seen, a new session)
* damage  the 640 damaged test windows

Detector names ``<baseline>@e5`` repeat the matched benchmark's five epochs, and
``<baseline>@steps`` trains for about ``--steps`` optimizer updates. ``energy`` adds the
two training-free signal-energy scores.

``auc_new_vs_same`` uses healthy data only. Near 0.5 means the detector does not react
to a new healthy session; a high value means part of the paper-split AUC can come from
session differences. ``auc_damage_vs_new`` is the recording-held-out damage AUC.
Both folds are run, and the paper protocol (both recordings) is reported for reference.
No detector setting is chosen from these results.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .metrics import threshold_from_healthy
from .step0_sanity import git_commit, hellbridge_development, write_provenance

BANDS = ((1, 4), (4, 8), (8, 16), (16, 22), (22, 30))
DETECTORS = ("pca_spe", "msd_bandpower", "timesnet", "clmm")
RULE = dict(session_effect_if_auc_new_vs_same_ge=0.70, inflation_if_damage_auc_drop_ge=0.05)


# ------------------------------------------------------------------ detectors

def fit_pca(fit, ref, args, device, seed):
    from .pca_sensor_loss_1024 import PCASPE

    det = PCASPE(fit, ref)
    return lambda raw: {"pca_spe": det.orient_neutral(det.explicit_spe(det.normalizer.transform(raw).reshape(len(raw), -1)))}


def band_features(raw):
    from scipy.signal import welch

    frequency, psd = welch(raw, fs=100.0, nperseg=512, noverlap=256, detrend=False, axis=-1)
    step = frequency[1] - frequency[0]
    power = np.stack([psd[..., (frequency >= lo) & (frequency < hi)].sum(-1) * step for lo, hi in BANDS], -1)
    return np.log(power + 1e-20).reshape(len(raw), -1)


def fit_msd(fit, ref, args, device, seed):
    """Mahalanobis squared distance on log band power per sensor, shrunk covariance."""
    from sklearn.covariance import LedoitWolf

    features = band_features(fit)
    center, scale = features.mean(0), np.maximum(features.std(0), 1e-6)
    model = LedoitWolf().fit((features - center) / scale)
    return lambda raw: {"msd_bandpower": model.mahalanobis((band_features(raw) - center) / scale)}


def neural_args(seed):
    return argparse.Namespace(hell_h5=None, seed=seed, epochs=5, adapter_epochs=8, batch_size=8, strength=.50,
                              gain_weight=.25, replicates=(), layer_probe=False, train_log=[], reference_log=[],
                              segment_consensus=True, residual_whitening=True)


def fit_timesnet(fit, ref, args, device, seed):
    from .timesnet_native_1024 import Detector

    det = Detector(fit, ref, seed, neural_args(seed), device)

    def score(raw):
        values = []
        for start in range(0, len(raw), 64):
            native, _ = det.score(det.scaler.transform(raw[start:start + 64]), det.full)
            values.append(native)
        return {"timesnet": np.concatenate(values)}
    return score


def fit_clmm(fit, ref, args, device, seed):
    from .hellbridge_spectral_kaggle import scoring_methods
    from .step0_sanity import WHITENED_HEADS, whitening_classes

    audit_cls, _ = whitening_classes()
    audit = audit_cls(fit, ref, seed, neural_args(seed), device, "P2_NM_Z")
    columns = list(scoring_methods(True, True))
    full = np.ones(fit.shape[1], dtype=bool)

    def score(raw):
        parts = []
        for start in range(0, len(raw), 64):
            (data,) = audit.prepare(raw[start:start + 64])
            parts.append(audit.scores(data, kept=full))
        table = np.concatenate(parts)
        return {"clmm_diagonal": table[:, columns.index(WHITENED_HEADS[0])],
                "clmm_whitened": table[:, columns.index(WHITENED_HEADS[1])]}
    return score


def fit_energy(fit, ref, args, device, seed):
    from .energy_floor import EnergyBlock

    block = EnergyBlock(fit, ref, seed, args, device, "P2_NM_Z")
    full = np.ones(fit.shape[1], dtype=bool)

    def score(raw):
        values = block.scores(*block.prepare(raw), kept=full)
        return {"energy_mean": values[:, 0], "energy_sensor_z": values[:, 1]}
    return score


# Matched baselines with a training budget. "e5" repeats the benchmark's five epochs;
# "steps" trains for about --steps optimizer updates whatever the number of fit windows.
BASELINES = ("lstm_ae", "timesnet_native", "tranad", "moderntcn", "scatterad", "cnn_ae_1d")
BUDGETS = ("e5", "steps")
BATCH = 8
_SOURCE = {}


def baseline_source(directory):
    if "module" not in _SOURCE:
        import importlib
        import sys

        if directory is None:
            raise ValueError("--baseline-dir is required for the matched baselines")
        sys.path.insert(0, str(Path(directory).resolve()))
        _SOURCE["module"] = importlib.import_module("run_hellbridge_source_baselines")
    return _SOURCE["module"]


def steps_per_epoch(model, windows):
    # ScatterAD updates once per window; the others once per batch of eight.
    return windows if model == "scatterad" else -(-windows // BATCH)


def budget_epochs(model, windows, budget, steps):
    return 5 if budget == "e5" else max(1, -(-steps // steps_per_epoch(model, windows)))


def baseline_fitter(model, budget):
    def fit_baseline(fit, ref, args, device, seed):
        from .matched_baselines_kaggle import BaselineBlock

        epochs = budget_epochs(model, len(fit), budget, args.steps)
        options = argparse.Namespace(active_models=(model,), epochs=epochs, batch_size=BATCH, layer_probe=False,
                                     dataset="HellBridge", seed=seed, epoch_losses=[])
        print(f"  {model} budget={budget} epochs={epochs} "
              f"updates={epochs * steps_per_epoch(model, len(fit))}", flush=True)
        block = BaselineBlock(fit, ref, seed, options, device, "P2_NM_Z", baseline_source(args.baseline_dir))
        full = np.ones(fit.shape[1], dtype=bool)

        def score(raw):
            (data,) = block.prepare(raw)
            return {f"{model}@{budget}": block.scores(data, full)[:, 0]}
        score.losses, score.epochs = options.epoch_losses, epochs
        return score
    return fit_baseline


# Spectral representations on log Welch power, 0.5-30 Hz, per sensor.
# psd_abs keeps the excitation level; psd_shape removes the window's overall level;
# transmissibility removes, at each frequency, the log power shared by all sensors, which
# cancels a common excitation spectrum and keeps how sensors respond relative to each other.
REPRESENTATIONS = ("psd_abs", "psd_shape", "transmissibility")


def log_spectra(raw):
    from scipy.signal import welch

    frequency, psd = welch(raw, fs=100.0, nperseg=256, noverlap=128, detrend=False, axis=-1)
    keep = (frequency >= 0.5) & (frequency <= 30.0)
    return np.log(psd[..., keep] + 1e-20)


def represent(raw, kind):
    spectra = log_spectra(raw)
    if kind == "psd_shape":
        spectra = spectra - spectra.mean(axis=(1, 2), keepdims=True)
    elif kind == "transmissibility":
        spectra = spectra - spectra.mean(axis=1, keepdims=True)
    return spectra.reshape(len(spectra), -1)


def representation_fitter(kind):
    def fit_representation(fit, ref, args, device, seed):
        from sklearn.covariance import LedoitWolf
        from sklearn.decomposition import PCA

        features = represent(fit, kind)
        center, scale = features.mean(0), np.maximum(features.std(0), 1e-6)
        standard = (features - center) / scale
        pca = PCA(n_components=.95, svd_solver="full").fit(standard)
        shrunk = LedoitWolf().fit(standard)

        def score(raw):
            x = (represent(raw, kind) - center) / scale
            residual = x - pca.inverse_transform(pca.transform(x))
            return {f"{kind}_pca": np.log1p(np.square(residual).mean(1)),
                    f"{kind}_msd": shrunk.mahalanobis(x)}
        return score
    return fit_representation


FITTERS = {"pca_spe": fit_pca, "msd_bandpower": fit_msd, "timesnet": fit_timesnet, "clmm": fit_clmm,
           "energy": fit_energy}
FITTERS.update({f"{m}@{b}": baseline_fitter(m, b) for m in BASELINES for b in BUDGETS})
FITTERS.update({f"repr_{k}": representation_fitter(k) for k in REPRESENTATIONS})
NEURAL = {"timesnet", "clmm", *(k for k in FITTERS if "@" in k)}


# ------------------------------------------------------------------ protocol

def auc(positive, negative):
    y = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    return float(roc_auc_score(y, np.r_[positive, negative]))


def groups(data):
    """Index sets for both folds and the paper protocol."""
    manifest, _, fit, ref, cal, test = data
    healthy = sorted(manifest.loc[manifest.state.eq("UDS"), "record_id"].unique())
    if len(healthy) != 2:
        raise RuntimeError(f"Expected two healthy recordings, found {healthy}")
    record = manifest.record_id.to_numpy()
    damage = test[manifest.loc[test, "label"].to_numpy() == 1]
    healthy_test = test[manifest.loc[test, "label"].to_numpy() == 0]
    plans = {"paper": dict(fit=fit, ref=ref, cal=cal, same=healthy_test, new=None, damage=damage)}
    for train, held in (healthy, healthy[::-1]):
        on = lambda ids, rec=train: ids[record[ids] == rec]
        plans[f"train_{train[-2:]}"] = dict(
            fit=on(fit), ref=on(ref), cal=on(cal), same=on(healthy_test),
            new=np.flatnonzero(record == held), damage=damage, train=train, held=held)
    for name, plan in plans.items():
        if plan["new"] is not None and (set(plan["new"]) & set(np.r_[plan["fit"], plan["ref"], plan["cal"]])):
            raise RuntimeError(f"{name}: held-out recording overlaps training windows")
    return plans


def evaluate(name, plan, scores, manifest):
    """scores: dict role -> dict method -> array."""
    rows, states = [], []
    for method in scores["damage"]:
        damage, same, cal = (scores[r][method] for r in ("damage", "same", "cal"))
        threshold = threshold_from_healthy(cal, 0.90)
        row = dict(protocol=name, method=method, fit_windows=len(plan["fit"]), cal_windows=len(cal),
                   auc_damage_vs_same=auc(damage, same), fpr_same=float((same >= threshold).mean()),
                   recall=float((damage >= threshold).mean()))
        state = manifest.loc[plan["damage"], "state"].to_numpy()
        for ds in sorted(set(state)):
            entry = dict(protocol=name, method=method, state=ds, auc_vs_same=auc(damage[state == ds], same))
            if plan["new"] is not None:
                entry["auc_vs_new"] = auc(damage[state == ds], scores["new"][method])
            states.append(entry)
        if plan["new"] is not None:
            new = scores["new"][method]
            row.update(auc_damage_vs_new=auc(damage, new), auc_new_vs_same=auc(new, same),
                       fpr_new=float((new >= threshold).mean()))
            row["auc_drop_same_to_new"] = row["auc_damage_vs_same"] - row["auc_damage_vs_new"]
        rows.append(row)
    return rows, states


def regime_development(h5, regime):
    """Recording-level split for the shorter shaker regimes (about 60 windows per recording).

    Each healthy recording is cut into consecutive 1,024-point windows and split in five
    time blocks of 12: 5 fit, 1 reference, 2 calibration and 4 same-session test windows,
    which gives the P2_NM_Z fold budget of 25 fit, 5 reference and 10 calibration windows.
    Every window of the eight damaged recordings is a damage test window.
    """
    import re

    import h5py
    from scipy.signal import detrend

    from .data.hellbridge import read_al40

    position, excitation, axis = regime.split("_")
    pattern = re.compile(rf"^MVS_{position}_(UDS|DS\d)_{excitation}_{axis}_(\d+)$")
    rows, windows = [], []
    with h5py.File(h5, "r") as source:
        for name in sorted(source):
            match = pattern.match(name)
            if not match:
                continue
            signal = read_al40(source[name])
            count = signal.shape[1] // 1024
            for index in range(count):
                values = detrend(signal[:, index * 1024:(index + 1) * 1024], axis=1, type="linear")
                windows.append(values.astype(np.float32))
                rows.append(dict(sample_id=f"{name}__w{index:03d}", record_id=name, state=match.group(1),
                                 label=int(match.group(1) != "UDS"), window_index=index))
    manifest = pd.DataFrame(rows)
    raw = np.stack(windows)
    roles = {"fit": [], "ref": [], "cal": [], "test": []}
    for record, part in manifest.loc[manifest.state.eq("UDS")].groupby("record_id"):
        ids = part.index.to_numpy()[:60]
        if len(ids) < 60:
            raise RuntimeError(f"{record}: need 60 healthy windows, found {len(ids)}")
        for block in ids.reshape(5, 12):
            roles["fit"] += list(block[:5])
            roles["ref"].append(block[5])
            roles["cal"] += list(block[6:8])
            roles["test"] += list(block[8:])
    test = np.r_[np.array(roles["test"]), manifest.index[manifest.label.eq(1)].to_numpy()]
    print(f"{regime}: healthy recordings={manifest.loc[manifest.state.eq('UDS'), 'record_id'].nunique()} "
          f"damage windows={int(manifest.label.sum())}", flush=True)
    return manifest, raw, *(np.array(roles[k]) for k in ("fit", "ref", "cal")), test


def run(cli):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    neural = NEURAL & set(cli.detectors)
    if neural and device.type != "cuda" and not cli.allow_cpu:
        raise RuntimeError("Enable a GPU accelerator, or pass --allow-cpu for a slow run")
    out = cli.out
    write_provenance(out, check="HellBridge recording leakage", detectors=cli.detectors, seed=cli.seed,
                     regime=cli.regime,
                     steps=cli.steps, batch=BATCH, baseline_dir=str(cli.baseline_dir),
                     device=str(device), interpretation_rule=RULE,
                     split="svendsen2022 P2_NM_Z paper split; folds train on one healthy recording only",
                     threshold="Q90 of the healthy calibration windows of the training recording(s)")
    data = (hellbridge_development(cli.hell_h5, out) if cli.regime == "P2_NM_Z"
            else regime_development(cli.hell_h5, cli.regime))
    manifest, raw = data[0], data[1]
    plans = groups(data)
    (out / "plans.json").write_text(json.dumps(
        {k: {r: (manifest.loc[v, "sample_id"].tolist() if isinstance(v, np.ndarray) else v)
             for r, v in p.items()} for k, p in plans.items()}, indent=1), encoding="utf-8")
    rows, states = [], []
    for detector in cli.detectors:
        for name, plan in plans.items():
            target = out / detector.replace("@", "__") / name
            if (target / "summary.csv").is_file():
                print(f"Reusing {target}", flush=True)
                rows += pd.read_csv(target / "summary.csv").to_dict("records")
                states += pd.read_csv(target / "by_state.csv").to_dict("records")
                continue
            print(f"=== {detector} protocol={name} fit={len(plan['fit'])} ref={len(plan['ref'])} "
                  f"cal={len(plan['cal'])} ===", flush=True)
            score = FITTERS[detector](raw[plan["fit"]], raw[plan["ref"]], cli, device, cli.seed)
            scores = {role: score(raw[plan[role]]) for role in ("cal", "same", "damage", "new")
                      if plan[role] is not None}
            new_rows, new_states = evaluate(name, plan, scores, manifest)
            for row in new_rows:
                row["epochs"] = getattr(score, "epochs", np.nan)
            target.mkdir(parents=True, exist_ok=True)
            if getattr(score, "losses", None):
                pd.DataFrame(score.losses).assign(protocol=name).to_csv(target / "epoch_losses.csv", index=False)
            pd.DataFrame(new_rows).to_csv(target / "summary.csv", index=False)
            pd.DataFrame(new_states).to_csv(target / "by_state.csv", index=False)
            rows += new_rows
            states += new_states
            if device.type == "cuda":
                torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    table.to_csv(out / "leakage_summary.csv", index=False)
    pd.DataFrame(states).to_csv(out / "leakage_by_state.csv", index=False)
    report(table)
    print(f"LEAKAGE_CHECK_COMPLETE {out} commit={git_commit()}", flush=True)


def report(table):
    pd.set_option("display.width", 200)
    paper = table.loc[table.protocol.eq("paper"), ["method", "auc_damage_vs_same", "fpr_same", "recall"]]
    print("Paper protocol (train on both healthy recordings):")
    print(paper.rename(columns={"auc_damage_vs_same": "auc", "fpr_same": "fpr_healthy_test"}).round(4).to_string(index=False))
    folds = table.loc[~table.protocol.eq("paper")]
    cols = ["method", "protocol", "auc_damage_vs_same", "auc_damage_vs_new", "auc_drop_same_to_new",
            "auc_new_vs_same", "fpr_same", "fpr_new", "recall"]
    print("One recording for training, by fold:")
    print(folds[cols].round(4).to_string(index=False))
    mean = folds.groupby("method")[cols[2:]].mean().sort_values("auc_damage_vs_new", ascending=False)
    print("Mean over the two folds:")
    print(mean.round(4).to_string())
    for method, row in mean.iterrows():
        flags = []
        if row.auc_new_vs_same >= RULE["session_effect_if_auc_new_vs_same_ge"]:
            flags.append("new healthy session scores as anomalous")
        if row.auc_drop_same_to_new >= RULE["inflation_if_damage_auc_drop_ge"]:
            flags.append("paper-style damage AUC inflated")
        print(f"  {method}: {'; '.join(flags) if flags else 'no material session effect by the fixed rule'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/recording_leakage"))
    parser.add_argument("--detectors", nargs="+", choices=tuple(FITTERS), default=list(DETECTORS))
    parser.add_argument("--baseline-dir", type=Path, default=None,
                        help="research/mdr_shm_kaggle at commit 09d81a4, for the matched baselines")
    parser.add_argument("--steps", type=int, default=1000, help="Optimizer updates for the 'steps' budget")
    parser.add_argument("--seed", type=int, default=20270905)
    parser.add_argument("--regime", default="P2_NM_Z",
                        choices=("P2_NM_Z", "P2_SM_Z", "P2_SM_Y", "P1_SM_Z", "P1_SM_Y"))
    parser.add_argument("--allow-cpu", action="store_true")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
