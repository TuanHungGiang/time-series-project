"""Diagnose where the published baselines fail on HellBridge.

Only published models are used, through the vendored sources of
``research/mdr_shm_kaggle`` (commit 09d81a4): PCA-SPE (scikit-learn), LSTM-AE and TranAD
(Tuli et al., BSD-3), TimesNet (THUML Time-Series-Library, MIT), ModernTCN (MIT),
ScatterAD (MIT) and the Keras time-series CNN autoencoder (``models/cnn_ae_1d``).
No CLMM component is involved.

Split: svendsen2022 P2_NM_Z (50 fit, 10 reference, 20 calibration, 720 test windows of
1,024 points, healthy per-sensor z-score). Each neural model is trained for a fixed number
of optimizer updates and, optionally, for the benchmark's five epochs.

Diagnostics written per model:

* learning curve: training loss and held-out healthy loss (10 reference windows) per epoch,
  against the trivial loss of predicting the per-sensor fit mean;
* explained fraction of healthy test signal (1 - MSE / trivial MSE), overall and per band;
* AUC, recall and healthy FPR at the 5% calibration threshold;
* AUC per damage state and per sensor, and the damage/healthy residual-power ratio per band;
* Spearman correlation between the score and raw window energy (energy-detector check);
* AUC between healthy test and calibration windows (drift between the two healthy sets).
A short list of flags summarises the likely failure for each model.
"""

import argparse
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .step0_sanity import git_commit, hellbridge_development, write_provenance

INFER = 64  # inference chunk; training batch is set per run
MODELS = ("pca_spe", "lstm_ae", "tranad", "timesnet", "moderntcn", "scatterad", "cnn_ae_1d")
BANDS = ((0.5, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 50))
FS, BATCH, ALPHA = 100.0, 8, 0.05


def auc(pos, neg):
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


class Wrapped:
    """Uniform interface: to_model(x) maps z-scored windows to the model's input space and
    reconstruct(x) returns the reconstruction in that space (None for ScatterAD)."""

    def __init__(self, name, source, device):
        self.name, self.source, self.device = name, source, device
        self.state, self.edges, self.minmax = None, None, None

    def to_model(self, x):
        return self.minmax.transform(x) if self.minmax is not None else x

    def reconstruct(self, x):
        import torch

        if self.name == "pca_spe":
            flat = x.reshape(len(x), -1)
            return self.state.inverse_transform(self.state.transform(flat)).reshape(x.shape).astype(np.float32)
        if self.name == "scatterad":
            return None
        out = []
        with torch.no_grad():
            for start in range(0, len(x), INFER):
                batch = torch.from_numpy(x[start:start + INFER]).to(self.device)
                if self.name == "cnn_ae_1d":
                    rec = self.state(batch)
                else:
                    rec = self.source.model_forward(self.name, self.state, batch)
                out.append(rec.cpu().numpy())
        return np.concatenate(out)

    def score(self, x):
        if self.name == "scatterad":
            return self.source.score_scatterad((self.state, self.edges), x, self.device)
        z = self.to_model(x)
        return np.square(z - self.reconstruct(z)).mean(axis=(1, 2))


def fit_tranad_batched(source, fit_m, epochs, batch, device, callback):
    """TranAD on whole mini-batches (the vendored trainer back-propagates one window at a time)."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    model = source.TranAD(*fit_m.shape[1:]).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(fit_m)), batch_size=batch, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for (values,) in loader:
            values = values.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (values - source.model_forward("tranad", model, values)).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(loss.item())
        callback(epoch, float(np.mean(losses)), model)
    return model.eval()


def fit_model(name, fit, ref, epochs, source, device, curve, batch=BATCH, eval_every=1, tranad_batched=False):
    from sklearn.decomposition import PCA

    from .models import cnn_ae_1d

    wrapped = Wrapped(name, source, device)
    if name == "pca_spe":
        wrapped.state = PCA(n_components=0.95, svd_solver="full").fit(fit.reshape(len(fit), -1))
        return wrapped
    if name == "tranad":
        wrapped.minmax = source.FitMinMax(fit)
    fit_m, ref_m = wrapped.to_model(fit), wrapped.to_model(ref)
    trivial = float(np.square(ref_m - fit_m.mean(axis=(0, 2), keepdims=True)).mean())

    def callback(epoch, loss, model, edges=None, transform=None):
        wrapped.state, wrapped.edges = model, edges
        val = np.nan
        if name != "scatterad" and (epoch == 1 or epoch == epochs or epoch % eval_every == 0):
            was = model.training
            model.eval()
            val = float(np.square(ref_m - wrapped.reconstruct(ref_m)).mean())
            model.train(was)
        curve.append(dict(model=name, epoch=epoch, train_loss=float(loss), val_loss=val, trivial_loss=trivial))

    if name == "cnn_ae_1d":
        wrapped.state = cnn_ae_1d.fit(fit_m, epochs, batch, device, epoch_callback=callback)
    elif name == "scatterad":
        wrapped.state, wrapped.edges = source.fit_scatterad(fit_m, epochs, device, epoch_callback=callback)
    elif name == "tranad" and tranad_batched:
        wrapped.state = fit_tranad_batched(source, fit_m, epochs, batch, device, callback)
    elif name == "tranad":
        from .matched_baselines_kaggle import fit_tranad

        scorer = fit_tranad(source, fit, epochs, batch, device,
                            epoch_callback=lambda e, l, m, transform=None: callback(e, l, m))
        wrapped.state = scorer.state if hasattr(scorer, "state") else wrapped.state
    else:
        wrapped.state = source.fit_reconstructor(name, fit_m, epochs, batch, device, epoch_callback=callback)
    if hasattr(wrapped.state, "eval"):
        wrapped.state.eval()
    return wrapped


def band_power(residual):
    spectrum = np.square(np.abs(np.fft.rfft(residual, axis=-1)))
    freq = np.fft.rfftfreq(residual.shape[-1], d=1 / FS)
    return np.stack([spectrum[..., (freq >= lo) & (freq < hi)].mean(-1) for lo, hi in BANDS], -1)  # n, C, bands


def diagnose(name, wrapped, data, curve_rows, raw_test):
    manifest, x, fit, ref, cal, test = data
    label = manifest.loc[test, "label"].to_numpy()
    state = manifest.loc[test, "state"].to_numpy()
    s_test, s_cal = wrapped.score(x[test]), wrapped.score(x[cal])
    threshold = float(np.quantile(s_cal, 1 - ALPHA, method="higher"))
    healthy, damage = s_test[label == 0], s_test[label == 1]
    energy = np.square(raw_test).mean(axis=(1, 2))
    row = dict(model=name, auc=auc(damage, healthy), recall=float((damage > threshold).mean()),
               fpr_healthy_test=float((healthy > threshold).mean()),
               healthy_test_vs_calibration_auc=auc(healthy, s_cal),
               spearman_score_energy=float(spearmanr(s_test, energy).correlation))
    per_state = {f"auc_{ds}": auc(s_test[state == ds], healthy) for ds in sorted(set(state[label == 1]))}
    bands, sensors = {}, {}
    if wrapped.name != "scatterad":
        z = wrapped.to_model(x[test])
        rec = wrapped.reconstruct(z)
        resid = z - rec
        mu = wrapped.to_model(x[fit]).mean(axis=(0, 2), keepdims=True)
        trivial = np.square(z - mu)
        h = label == 0
        row["explained_healthy"] = float(1 - np.square(resid[h]).mean() / trivial[h].mean())
        pr, pt = band_power(resid), band_power(z - mu)
        for i, (lo, hi) in enumerate(BANDS):
            tag = f"{lo:g}-{hi:g}Hz"
            bands[f"explained_{tag}"] = float(1 - pr[h, :, i].mean() / pt[h, :, i].mean())
            bands[f"resid_ratio_{tag}"] = float(pr[~h, :, i].mean() / pr[h, :, i].mean())
        per_sensor = np.square(resid).mean(-1)
        sensor_auc = np.array([auc(per_sensor[~h, c], per_sensor[h, c]) for c in range(per_sensor.shape[1])])
        order = np.argsort(sensor_auc)[::-1]
        sensors = dict(sensor_auc_median=float(np.median(sensor_auc)), sensor_auc_max=float(sensor_auc.max()),
                       best_sensors=" ".join(f"AL{c + 1:02d}" for c in order[:5]),
                       worst_sensors=" ".join(f"AL{c + 1:02d}" for c in order[-5:]))
    curve = pd.DataFrame([r for r in curve_rows if r["model"] == name])
    if len(curve):
        last = curve.iloc[-1]
        best = curve.loc[curve.val_loss.idxmin()] if curve.val_loss.notna().any() else last
        row.update(final_train_loss=float(last.train_loss), final_val_loss=float(last.val_loss),
                   trivial_loss=float(last.trivial_loss), best_val_epoch=int(best.epoch), epochs=int(last.epoch))
    row["flags"] = "; ".join(flags(row))
    return row, per_state, bands, sensors


def flags(r):
    out = []
    if "final_train_loss" in r and r["final_train_loss"] > 0.9 * r["trivial_loss"]:
        out.append("does not learn (training loss near the per-sensor mean predictor)")
    if r.get("final_val_loss", 0) and r.get("final_train_loss") and r["final_val_loss"] > 3 * r["final_train_loss"] \
            and r["final_val_loss"] > 0.5 * r["trivial_loss"]:
        out.append("memorises fit windows (held-out healthy loss far above training loss)")
    if "explained_healthy" in r and r["explained_healthy"] < 0.1:
        out.append("reconstructs <10% of healthy test signal")
    if abs(r["spearman_score_energy"]) > 0.9:
        out.append("score tracks window energy (energy detector)")
    if r["auc"] < 0.6:
        out.append("ranking near chance")
    elif r["recall"] < 0.2:
        out.append("ranking ok but threshold too high (low recall)")
    if r["fpr_healthy_test"] > 2 * ALPHA:
        out.append("false alarms above twice the nominal rate")
    if r["healthy_test_vs_calibration_auc"] > 0.7 or r["healthy_test_vs_calibration_auc"] < 0.3:
        out.append("healthy test and calibration windows score differently (drift)")
    return out or ["no flag"]


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/baseline_diagnostics"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--steps", type=int, default=1000, help="optimizer updates; 0 = five epochs")
    parser.add_argument("--seed", type=int, default=20270905)
    cli = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    out = cli.out
    write_provenance(out, models=cli.models, steps=cli.steps, seed=cli.seed, device=str(device),
                     split="svendsen2022 P2_NM_Z standard split", threshold=f"calibration quantile {1 - ALPHA}")
    data = hellbridge_development(cli.hell_h5, out)
    manifest, raw, fit, ref, cal, test = data
    from .data.hellbridge import Normalizer

    x = Normalizer.fit(raw[fit]).transform(raw)
    data = (manifest, x, fit, ref, cal, test)
    curve, rows, states, bands, sensors = [], [], [], [], []
    for name in cli.models:
        torch.manual_seed(cli.seed)
        np.random.seed(cli.seed)
        per_epoch = len(fit) if name == "scatterad" else math.ceil(len(fit) / BATCH)
        epochs = 5 if cli.steps <= 0 else max(1, math.ceil(cli.steps / per_epoch))
        print(f"=== {name} epochs={epochs} updates~{epochs * per_epoch} ===", flush=True)
        wrapped = fit_model(name, x[fit], x[ref], epochs, source, device, curve)
        row, st, bd, se = diagnose(name, wrapped, data, curve, raw[test])
        rows.append(row)
        states.append(dict(model=name, **st))
        bands.append(dict(model=name, **bd))
        sensors.append(dict(model=name, **se))
        pd.DataFrame(curve).to_csv(out / "learning_curves.csv", index=False)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    main_cols = ["model", "auc", "recall", "fpr_healthy_test", "explained_healthy", "spearman_score_energy",
                 "healthy_test_vs_calibration_auc", "final_train_loss", "final_val_loss", "trivial_loss",
                 "best_val_epoch", "epochs"]
    table = pd.DataFrame(rows)
    for name, frame in (("summary", table), ("auc_by_damage_state", pd.DataFrame(states)),
                        ("by_frequency_band", pd.DataFrame(bands)), ("by_sensor", pd.DataFrame(sensors))):
        frame.to_csv(out / f"{name}.csv", index=False)
    print("\n===== 1. Overall =====")
    print(table[[c for c in main_cols if c in table]].round(3).to_string(index=False))
    print("\n===== 2. AUC by damage state (vs healthy test) =====")
    print(pd.DataFrame(states).round(3).to_string(index=False))
    print("\n===== 3. Explained healthy signal and damage/healthy residual power by band =====")
    print(pd.DataFrame(bands).round(3).to_string(index=False))
    print("\n===== 4. Per-sensor reconstruction-error AUC =====")
    print(pd.DataFrame(sensors).round(3).to_string(index=False))
    print("\n===== 5. Flags =====")
    for r in rows:
        print(f"  {r['model']:>10}: {r['flags']}")
    print(f"BASELINE_DIAGNOSTICS_COMPLETE {out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
