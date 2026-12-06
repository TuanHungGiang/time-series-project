"""Audit native and common healthy-only scores, with optional paired observed-channel reruns."""

import argparse
import gc
import importlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from .qugs_hellbridge_benchmark import (
    ALPHA, CONDITIONS, METRICS, NAMES, Normalizer, calibration_cutoff, evaluate, load_hb,
    load_qugs, publication_metrics, recall_at_fpr, start_model, validate,
)


COHORT = ["split", "sample_id", "label", "record_id", "state", "start", "stop"]
CASES = ["condition", "replicate"]
RERUN = ("pca_spe", "tranad", "moderntcn", "cnn_ae_1d")
BENCHMARK_ROLES = ("val", "test")


def robust_scale(values):
    median = np.median(values)
    return max(1.4826 * np.median(np.abs(values - median)), .25 * values.std(), 1e-8)


def two_tail_p(calibration, scores):
    """Symmetric full-conformal ranks for absolute deviation from a leave-one-out median."""
    scores, calibration = np.asarray(scores), np.asarray(calibration)
    n = len(calibration)
    # Each row is that query plus the same healthy calibration cohort.
    ordered = np.sort(np.column_stack((np.broadcast_to(calibration, (len(scores), n)), scores)), axis=1)
    if n % 2:
        k = n // 2
        left_out = np.broadcast_to(ordered[:, k:k+1], ordered.shape).copy()
        left_out[:, :k+1] = ordered[:, k+1:k+2]
    else:
        k = n // 2
        low, mid, high = ordered[:, k-1:k], ordered[:, k:k+1], ordered[:, k+1:k+2]
        left_out = np.broadcast_to(.5 * (low + mid), ordered.shape).copy()
        left_out[:, :k] = .5 * (mid + high)
        left_out[:, k:k+1] = .5 * (low + high)
    deviations = np.abs(ordered - left_out)
    query_deviation = np.abs(scores - np.median(calibration))
    # Ties count against the alarm so repeated scores stay conservative.
    return np.count_nonzero(deviations >= query_deviation[:, None], axis=1) / (n + 1)


def paired_cases(frame, expected):
    if set(frame.split) != set(BENCHMARK_ROLES) or frame.duplicated([*CASES, "split", "sample_id"]).any():
        raise ValueError("Duplicate windows or invalid evaluation roles in score file")
    names = set(frame.condition)
    if names != set(CONDITIONS):
        raise ValueError(f"Unexpected sensor-loss conditions: {names}")
    keys = set(frame[CASES].itertuples(index=False, name=None))
    if keys != expected:
        raise ValueError(f"Mask schedule differs from saved protocol: {keys}")
    clean = frame.loc[frame.condition.eq("clean"), COHORT].sort_values(["split", "sample_id"]).reset_index(drop=True)
    for (condition, replicate), part in frame.groupby(CASES, sort=False):
        ordered = part.sort_values(["split", "sample_id"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(ordered[COHORT], clean, check_dtype=False)
        cal = ordered.loc[ordered.split.eq("val")]
        test = ordered.loc[ordered.split.eq("test")]
        if not cal.label.eq(0).all() or set(test.label) != {0, 1}:
            raise ValueError("Calibration must be healthy-only and the test must contain both classes")
        yield condition, int(replicate), cal, test


def summarize_scores(frame, dataset, seed, methods, expected, energy=None):
    rows, states, plots = [], [], []
    parsed = list(paired_cases(frame, expected))
    first_mask = min(replicate for condition, replicate in expected if condition == "sensor_0.50")
    for condition, rep, cal, test in parsed:
        y = test.label.to_numpy()
        meta = dict(dataset=dataset, seed=seed, condition=condition, replicate=rep)
        if energy is not None:
            values = energy[(condition, rep)].reindex(test.sample_id).to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Missing energy for {dataset}/{condition}/{rep}")
            energy_auc = roc_auc_score(y, values)
        for name in methods:
            scores, val = test[name].to_numpy(float), cal[name].to_numpy(float)
            if not np.isfinite(scores).all() or not np.isfinite(val).all():
                raise ValueError(f"Nonfinite scores for {dataset}/{name}")
            cutoff = calibration_cutoff(val, ALPHA)
            two_sided = np.abs(scores - np.median(val))
            p = two_tail_p(val, scores)
            alarm = (p <= ALPHA).astype(float)
            stats = publication_metrics(y, scores, cutoff)
            symmetric = publication_metrics(y, alarm, .5)
            symmetric["auc"] = roc_auc_score(y, two_sided)
            symmetric["ap"] = average_precision_score(y, two_sided)
            symmetric["recall_low_fpr"] = recall_at_fpr(y, two_sided, ALPHA)
            stats["recall_low_fpr"] = recall_at_fpr(y, scores, ALPHA)
            row = dict(**meta, method=name, calibration_windows=len(val),
                       healthy_test_median=np.median(scores[y == 0]), damage_test_median=np.median(scores[y == 1]),
                       healthy_calibration_median=np.median(val),
                       healthy_scale=robust_scale(val),
                       lower_tail_auc_diagnostic=1 - stats["auc"],
                       healthy_drift_auc=roc_auc_score(np.r_[np.zeros(len(val)), np.ones((y == 0).sum())],
                                                       np.r_[val, scores[y == 0]]),
                       **{f"native_{k}": stats[k] for k in METRICS}, **{f"two_tail_{k}": symmetric[k] for k in METRICS})
            row["healthy_drift_two_sided"] = max(row["healthy_drift_auc"], 1 - row["healthy_drift_auc"])
            if energy is not None:
                row["zero_reconstruction_auc"] = energy_auc
                for label, group in ((0, "healthy"), (1, "damage")):
                    a, b = scores[y == label], values[y == label]
                    row[f"energy_spearman_{group}"] = spearmanr(a, b).statistic if np.ptp(a) and np.ptp(b) else np.nan
            rows.append(row)
            for state, indices in test.groupby("state").indices.items():
                group = scores[indices]
                states.append(dict(**meta, method=name, state=state, n=len(group), median_score=np.median(group),
                                   median_vs_healthy=(np.median(group) - row["healthy_calibration_median"]) / row["healthy_scale"],
                                   is_damage=int(y[indices[0]])))
            if condition == "clean" or (condition == "sensor_0.50" and rep == first_mask):
                plots.append(pd.DataFrame(dict(**meta, method=name, label=y,
                                              robust_native=(scores - np.median(val)) / robust_scale(val))))
    return rows, states, plots


def datasets_for_audit(config, cli):
    if cli.qugs_a is None or cli.hell_h5 is None:
        raise ValueError("Energy and observed-score checks need --qugs-a and --hell-h5")
    if bool(config.get("qugs_b")) != bool(cli.qugs_b):
        raise ValueError("Match the previous run's QUGS split (A blocks or A to B)")
    datasets = (load_qugs(cli.qugs_a, cli.qugs_b), load_hb(cli.hell_h5, cli.out))
    for data in datasets:
        validate(data)
        saved = pd.read_csv(cli.previous / "figures" / data.name / "window_manifest.csv")
        pd.testing.assert_frame_equal(data.manifest[COHORT].reset_index(drop=True), saved[COHORT], check_dtype=False)
        masks = pd.read_csv(cli.previous / "figures" / data.name / "sensor_masks.csv").fillna("")
        original = {(r.condition, int(r.replicate)):r.dropped_channels for r in masks.itertuples()}
        for condition, replicate, kept in data.masks():
            if "|".join(np.asarray(data.channels)[~kept]) != original[(condition, replicate)]:
                raise ValueError(f"Mask mismatch for {data.name}/{condition}/{replicate}")
    return datasets


def energy_control(dataset):
    fit, test = (dataset.part(role) for role in ("fit", "test"))
    normalizer = Normalizer.fit(dataset.raw[fit])
    normalized = normalizer.transform(dataset.raw[test])
    channel_energy = np.mean(normalized.astype(np.float64) ** 2, axis=2)
    return {(condition, rep):pd.Series(channel_energy[:, mask].mean(axis=1), index=dataset.manifest.loc[test, "sample_id"])
            for condition, rep, mask in dataset.masks()}


def training_control(previous, datasets, out):
    logs = pd.read_csv(previous / "epoch_losses_all.csv")
    logs = logs.sort_values(["val_loss", "epoch"]).drop_duplicates(["dataset", "model", "seed"]).copy()
    zero = {}
    for data in datasets:
        normalizer = Normalizer.fit(data.raw[data.part("fit")])
        ref = normalizer.transform(data.raw[data.part("reference")])
        zero[data.name] = np.mean(ref.astype(np.float64) ** 2)
    compatible = logs.model.isin(["pca_spe", "timesnet_native", "moderntcn", "cnn_ae_1d"])
    logs["reference_zero_predictor_mse"] = logs.dataset.map(zero).where(compatible)
    logs["validation_gain_vs_zero"] = 1 - logs.val_loss / logs.reference_zero_predictor_mse
    logs.to_csv(out / "training_vs_zero_predictor.csv", index=False)


class ObservedResidual:
    """Pair native and observed-only error using one fit and the method's original error."""

    def __init__(self, block, method):
        self.block = block
        self.model = method
        self.columns = (f"{method}_native_rerun", f"{method}_observed")

    def prepare(self, raw):
        return self.block.prepare(raw)

    @torch.inference_mode()
    def scores(self, data, kept):
        scorer, center, scale = self.block.models[self.model]
        masked = data.copy()
        masked[:, ~kept] = 0
        if self.model == "pca_spe":
            flat = masked.reshape(len(data), -1)
            prediction = scorer.state.inverse_transform(scorer.state.transform(flat))
            squared = np.square(flat - prediction)
            native = squared.mean(axis=1)
            observed = squared.reshape(masked.shape)[:, kept].mean(axis=(1, 2))
        else:
            if scorer.scaler is not None:
                low, high = scorer.scaler
                masked = np.clip((masked - low) / np.maximum(high - low, 1e-6), 0, 1).astype(np.float32)
            pieces = []
            for batch in torch.from_numpy(masked).split(scorer.batch):
                batch = batch.to(scorer.device)
                if self.model == "cnn_ae_1d":
                    error = (batch - scorer.state(batch)).abs()
                else:
                    predicted = scorer.source.model_forward(self.model, scorer.state, batch)
                    error = (batch - predicted).square()
                pieces.append(torch.stack((error.mean((1, 2)), error[:, kept].mean((1, 2))), dim=1).cpu().numpy())
            native, observed = np.concatenate(pieces).T
        scores = np.log1p(np.stack((native, native if kept.all() else observed), axis=1).astype(np.float64))
        return (scores - center) / scale


def rerun_observed(cli, config, datasets):
    if not torch.cuda.is_available():
        raise RuntimeError("The optional observed-MSE reruns need a Kaggle GPU")
    if cli.baseline_dir is None:
        raise ValueError("Observed-only reruns need --baseline-dir")
    sys.path.insert(0, str(cli.baseline_dir))
    source = importlib.import_module("run_hellbridge_source_baselines")
    models = [name for name in RERUN if name in config["models"]]
    settings = argparse.Namespace(device="cuda", epochs=config["epochs"], batch_size=config["batch_size"],
                                  patience=config["patience"], clmm=False, local_scan=False)
    for seed in config["seeds"]:
        for data in datasets:
            for name in models:
                if name == "pca_spe" and seed != config["seeds"][0]:
                    continue
                folder = cli.out / "observed_reruns" / f"seed_{seed}" / data.name / name
                folder.mkdir(parents=True, exist_ok=True)
                done = folder / "complete.csv"
                if not done.exists():
                    print(f"OBSERVED-RESIDUAL {data.name} {name} {seed}", flush=True)
                    native = start_model(data, seed, name, settings, source, folder)
                    paired = ObservedResidual(native, name)
                    frame = evaluate(paired, data, seed, folder)
                    pending = done.with_suffix(".tmp")
                    frame.to_csv(pending, index=False)
                    pending.replace(done)
                    del native, paired
                    gc.collect()
                    torch.cuda.empty_cache()
                yield folder / "scores.csv.gz"


def write_outputs(cli, metrics, states, plot_rows):
    audit = pd.DataFrame(metrics)
    audit.to_csv(cli.out / "audit_by_mask.csv", index=False)
    pd.DataFrame(states).to_csv(cli.out / "score_by_damage_state.csv", index=False)
    keys = ["dataset", "method", "condition"]
    number_cols = audit.select_dtypes("number").columns.difference(["seed", "replicate"])
    per_seed = audit.groupby([*keys, "seed"], as_index=False)[list(number_cols)].mean()
    per_seed.to_csv(cli.out / "audit_by_seed.csv", index=False)
    stats = per_seed.set_index(keys).groupby(level=keys)
    summary = stats[list(number_cols)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary]
    summary["seeds"] = stats.seed.size()
    summary.reset_index().to_csv(cli.out / "audit_mean_sd.csv", index=False)
    if plot_rows:
        plots = pd.concat(plot_rows, ignore_index=True)
        methods = [name for name in NAMES if name in plots.method.unique()]
        for dataset, group in plots.groupby("dataset"):
            fig, axes = plt.subplots(len(methods), 2, squeeze=False, sharex="row",
                                     figsize=(10, 2.25 * len(methods)), layout="constrained")
            seed = int(group.seed.min())
            for (left, right), method in zip(axes, methods, strict=True):
                for ax, condition in ((left, "clean"), (right, "sensor_0.50")):
                    selection = group.loc[group.seed.eq(seed) & group.method.eq(method) & group.condition.eq(condition)]
                    for label, color, legend in ((0, "#196b99", "Healthy"), (1, "#c96a2f", "Damage")):
                        values = np.sort(selection.loc[selection.label.eq(label), "robust_native"])
                        ax.step(values, np.arange(1, len(values)+1) / max(1, len(values)), where="post", color=color, label=legend)
                    ax.set(title=f"{NAMES[method]} | {CONDITIONS[condition]}% loss", ylabel="ECDF")
                    ax.axvline(0, color="#586472", lw=.8, ls="--")
            axes[0, 0].legend(frameon=False, fontsize=8)
            for ax in axes[-1]:
                ax.set_xlabel("Native score centered and scaled using matching healthy calibration")
            fig.suptitle(f"{dataset} | first seed and first 50% mask")
            fig.savefig(cli.out / f"{dataset}_score_orientation.png", dpi=145, bbox_inches="tight")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qugs-a", type=Path)
    parser.add_argument("--qugs-b", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--rescore-observed", action="store_true")
    cli = parser.parse_args()
    if not (cli.previous / "impact_all_policies.csv").is_file():
        raise ValueError("Use the complete QUGS–HellBridge benchmark output with the per-window score archives")
    config = json.loads((cli.previous / "protocol.json").read_text(encoding="utf-8"))
    expected = {("clean", 0)} | {(condition, int(rep)) for condition in CONDITIONS if condition != "clean"
                                for rep in config["mask_replicates"]}
    cli.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    datasets = datasets_for_audit(config, cli) if cli.qugs_a or cli.hell_h5 or cli.rescore_observed else ()
    energy = {ds.name:energy_control(ds) for ds in datasets}
    if datasets:
        training_control(cli.previous, datasets, cli.out)
    metrics, states, plots = [], [], []

    def collect(path, original):
        dataset, seed = path.parents[1].name, int(path.parents[2].name.removeprefix("seed_"))
        frame = pd.read_csv(path)
        methods = [name for name in frame if name in NAMES or not original and name.endswith(("_native_rerun", "_observed"))]
        if not methods:
            raise ValueError(f"Missing anomaly scores in {path}")
        a, b, c = summarize_scores(frame, dataset, seed, methods, expected, energy.get(dataset))
        metrics.extend(a)
        states.extend(b)
        if original:
            plots.extend(c)

    all_paths = sorted(cli.previous.glob("seed_*/*/*/scores.csv.gz"))
    expected_jobs = {(name, model, seed) for name in ("QUGS", "HellBridge") for model in config["models"]
                     for seed in config["seeds"] if model not in ("pca_spe", "relative_energy") or seed == config["seeds"][0]}
    actual = {(path.parents[1].name, path.parent.name, int(path.parents[2].name.removeprefix("seed_"))) for path in all_paths}
    if actual != expected_jobs:
        raise ValueError(f"Score archives mismatch: missing {expected_jobs - actual}; unexpected {actual - expected_jobs}")
    for path in all_paths:
        collect(path, original=True)
    write_outputs(cli, metrics, states, plots)
    if cli.rescore_observed:
        for path in rerun_observed(cli, config, datasets):
            collect(path, original=False)
        write_outputs(cli, metrics, states, plots)
    print(f"BASELINE_AUDIT_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
