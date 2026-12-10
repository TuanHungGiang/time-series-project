"""Compare stability-weighted and uniform sensor energy on native Z24 masks."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import audit_z24_lstm_energy as audit

SEED = 20270905
WINDOWS = 8
LOSS = {"sensor_0.30": 30, "sensor_0.50": 50}
REPLICATES = (300, 301, 302, 303, 304)
BASELINE = "energy_zero_filled"
PROPOSED = "energy_sensor_stability"
METHODS = (BASELINE, PROPOSED)
SHRINK = 0.5
JITTER_FLOOR = 0.10
WEIGHT_LIMITS = (0.5, 2.0)


def channel_power(normalizer, windows):
    values = normalizer.transform(audit.subset(windows, WINDOWS)).astype(np.float64)
    return np.square(values).mean(axis=-1)


def sensor_weights(healthy_power):
    # Per-sensor jitter of log energy in healthy fit windows.
    log_power = np.log(healthy_power + 1e-8)
    jitter = 1.4826 * np.median(np.abs(log_power - np.median(log_power, axis=0)), axis=0)
    spread = np.maximum(jitter, JITTER_FLOOR)
    relative = np.clip(np.median(spread) / spread, *WEIGHT_LIMITS)
    weights = (1 - SHRINK) + SHRINK * relative / relative.mean()
    return weights, jitter


def reference_stats(power, weights):
    energy = np.log1p((power * weights).mean(axis=1))
    median = np.median(energy)
    scale = max(1.4826 * np.median(np.abs(energy - median)), 0.25 * energy.std(), 1e-4)
    return median, scale


def record_scores(power, kept, weights, calibration):
    # Keep the original full-channel divisor for both scoring rules.
    original = np.log1p(power[:, kept].sum(axis=1) / power.shape[1])
    weighted = np.log1p((power[:, kept] * weights[kept]).sum(axis=1) / power.shape[1])
    return {method: float(np.median((value - center) / scale))
            for method, value, (center, scale) in zip(METHODS, (original, weighted), calibration, strict=True)}


def collect_scores(manifest):
    rows, weights_rows = [], []
    channels = audit.stable_sensor_map(manifest)
    for (setup, excitation), sensors in channels.items():
        group = manifest.loc[manifest.setup.eq(setup) & manifest.excitation.eq(excitation)]
        train = group.loc[group.split.eq("train")]
        fit, reference = audit.split_training_windows([
            audit.load_z24(Path(row.path), sensors) for row in train.itertuples()
        ])
        scaler = audit.Normalizer.fit(audit.subset(fit, WINDOWS))
        weights, jitter = sensor_weights(channel_power(scaler, fit))
        ref = channel_power(scaler, reference)
        calibration = [reference_stats(ref, w) for w in (np.ones(len(sensors)), weights)]
        weights_rows.extend(dict(setup=setup, excitation=excitation, sensor=sensor, weight=weight, healthy_jitter=j)
                            for sensor, weight, j in zip(sensors, weights, jitter, strict=True))
        for row in group.loc[group.split.isin(("val", "test"))].itertuples():
            power = channel_power(scaler, audit.load_z24(Path(row.path), sensors))
            cases = audit.cases(len(sensors), row.record_id, REPLICATES if row.split == "test" else ())
            for condition, rep, kept in cases:
                if condition not in LOSS and not (row.split == "val" and condition == "clean"):
                    continue
                rows.append(dict(record_id=row.record_id, split=row.split, label=row.label, setup=setup,
                                 excitation=excitation, condition=condition, replicate=rep,
                                 channels=len(kept), kept_indices=" ".join(map(str, np.flatnonzero(kept))),
                                 **record_scores(power, kept, weights, calibration)))
        print(f"Scored Z24 {setup:02d}/{excitation.upper()} ({len(sensors)} sensors)", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(weights_rows)


def signed_scores(frame):
    val = frame.loc[frame.split.eq("val") & frame.condition.eq("clean")]
    signs = {name: (-1 if roc_auc_score(val.label, val[name]) < .5 else 1) for name in METHODS}
    result = frame.copy()
    for name, sign in signs.items():
        result[name] *= sign
    return result, signs


def pair_credit(y, x):
    d = x[y == 1, None] - x[y == 0]
    return np.where(d > 0, 1.0, np.where(d < 0, 0.0, .5))


def export(scored, weights, out):
    test = scored.loc[scored.split.eq("test")]
    counts = test.groupby(["condition", "replicate"]).label.value_counts().unstack(fill_value=0)
    expected = {(loss, seed) for loss in LOSS for seed in REPLICATES}
    if (set(counts.index) != expected or not (counts[0].eq(6) & counts[1].eq(126)).all()
            or test.duplicated(["condition", "replicate", "record_id"]).any()):
        raise ValueError("Unexpected Z24 test records or masks")
    metrics, pairs = [], []
    for (condition, rep), group in test.groupby(["condition", "replicate"]):
        y = group.label.to_numpy()
        for method in METHODS:
            values = group[method].to_numpy()
            metrics.append(dict(loss_percent=LOSS[condition], replicate=rep, method=method,
                                auc=roc_auc_score(y, values), recall_at_fpr_zero=audit.recall_at_fpr(y, values, 0.0)))
        base, new = (pair_credit(y, group[method].to_numpy()) for method in METHODS)
        pairs.append(dict(loss_percent=LOSS[condition], replicate=rep, pair_count=base.size,
                          weighted_correct_uniform_wrong=int(((new == 1) & (base == 0)).sum()),
                          uniform_correct_weighted_wrong=int(((base == 1) & (new == 0)).sum()),
                          auc_gain_pp=float(100 * (new - base).mean())))
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out / "metrics_by_mask.csv", index=False)
    summary = metrics.groupby(["loss_percent", "method"], as_index=False)[["auc", "recall_at_fpr_zero"]].mean()
    summary.to_csv(out / "z24_sensor_energy_30_50.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "ranking_pairs_by_mask.csv", index=False)
    scored.to_csv(out / "paired_record_scores.csv.gz", index=False)
    weights.to_csv(out / "sensor_weights.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    cli = parser.parse_args()
    manifest = audit.load_manifest(cli.z24_root)
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    scores, weights = collect_scores(manifest)
    scored, signs = signed_scores(scores)
    export(scored, weights, out)
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=SEED, points=1024, windows_per_record=WINDOWS,
        mask_ids=list(REPLICATES), candidate="inverse healthy log-energy jitter with shrinkage to uniform",
        healthy_windows="sensor weights and input scaling fitted on healthy fit; score scaling from healthy reference",
        jitter_floor=JITTER_FLOOR, pre_shrinkage_clip=list(WEIGHT_LIMITS), shrinkage=SHRINK,
        fixed_full_array_divisor=True, score_direction_from_clean_labeled_validation=signs,
    ), indent=2), encoding="utf-8")
    print(shutil.make_archive(str(out), "zip", root_dir=out), flush=True)


if __name__ == "__main__":
    main()
