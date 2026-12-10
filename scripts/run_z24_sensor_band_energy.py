"""Compare fixed-band energy with zero-filled broadband energy on native Z24."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_z24_sensor_weighted_energy as native

BASELINE = native.BASELINE
METHOD = "energy_sensor_bands"
BANDS_HZ = (0, 5, 10, 20, 35, 50)
SAMPLE_HZ = 100
POINTS = 1024
LIMIT = 6.0
SCALE_FLOOR = 1e-4
BANDS = tuple(f"energy_{lo}_{hi}_hz" for lo, hi in zip(BANDS_HZ[:-1], BANDS_HZ[1:], strict=True))
FEATURES = (BASELINE, *BANDS)


def channel_powers(scaler, windows):
    values = scaler.transform(native.audit.subset(windows, native.WINDOWS)).astype(np.float64)
    if values.shape[-1] != POINTS:
        raise ValueError(f"Expected {POINTS} points per Z24 window")
    # One-sided periodogram, with the same mean-square units as time-domain power.
    density = np.square(np.abs(np.fft.rfft(values, axis=-1))) / POINTS ** 2
    density[..., 1:-1] *= 2.0
    frequency = np.fft.rfftfreq(POINTS, d=1 / SAMPLE_HZ)
    starts = np.searchsorted(frequency, BANDS_HZ[:-1], side="left")
    bands = np.add.reduceat(density, starts, axis=-1)
    total = np.square(values).mean(axis=-1)
    return np.concatenate([total[..., None], bands], axis=-1)


def feature_values(power, kept):
    # Divide by full array width exactly as in the zero-filled energy reference.
    return np.log1p(power[:, kept, :].sum(axis=1) / power.shape[1])


def reference_stats(power):
    values = feature_values(power, np.ones(power.shape[1], dtype=bool))
    center = np.median(values, axis=0)
    mad = 1.4826 * np.median(np.abs(values - center), axis=0)
    scale = np.maximum(np.maximum(mad, 0.25 * values.std(axis=0)), SCALE_FLOOR)
    return center, scale


def collect_scores(manifest):
    rows = []
    for (setup, excitation), channels in native.audit.stable_sensor_map(manifest).items():
        group = manifest.loc[manifest.setup.eq(setup) & manifest.excitation.eq(excitation)]
        fit, reference = native.audit.split_training_windows([
            native.audit.load_z24(Path(row.path), channels)
            for row in group.loc[group.split.eq("train")].itertuples()
        ])
        scaler = native.audit.Normalizer.fit(native.audit.subset(fit, native.WINDOWS))
        center, scale = reference_stats(channel_powers(scaler, reference))
        for row in group.loc[group.split.isin(("val", "test"))].itertuples():
            power = channel_powers(scaler, native.audit.load_z24(Path(row.path), channels))
            repeats = native.REPLICATES if row.split == "test" else ()
            for condition, rep, kept in native.audit.cases(len(channels), row.record_id, repeats):
                if condition not in native.LOSS and not (row.split == "val" and condition == "clean"):
                    continue
                values = np.median((feature_values(power, kept) - center) / scale, axis=0)
                rows.append(dict(record_id=row.record_id, split=row.split, label=row.label,
                                 setup=setup, excitation=excitation, condition=condition, replicate=rep,
                                 channels=len(kept), kept_indices=" ".join(map(str, np.flatnonzero(kept))),
                                 **dict(zip(FEATURES, values, strict=True))))
        print(f"Scored Z24 {setup:02d}/{excitation.upper()} ({len(channels)} sensors)", flush=True)
    return pd.DataFrame(rows)


def score(frame):
    val = frame.loc[frame.split.eq("val") & frame.condition.eq("clean")]
    if val.label.value_counts().to_dict() != {0: 6, 1: 126}:
        raise ValueError("Unexpected clean validation record counts")
    signs = {name: (-1 if roc_auc_score(val.label, val[name]) < .5 else 1) for name in FEATURES}
    result = frame.copy()
    for name, direction in signs.items():
        result[name] *= direction
    # Equal contributions across oriented bands, capped to limit outlier dominance.
    result[METHOD] = result[list(BANDS)].clip(-LIMIT, LIMIT).mean(axis=1)
    return result, signs


def export(scored, out):
    test = scored.loc[scored.split.eq("test")]
    counts = test.groupby(["condition", "replicate"]).label.value_counts().unstack(fill_value=0)
    expected = {(condition, rep) for condition in native.LOSS for rep in native.REPLICATES}
    if (set(counts.index) != expected or not (counts[0].eq(6) & counts[1].eq(126)).all()
            or test.duplicated(["condition", "replicate", "record_id"]).any()):
        raise ValueError("Unexpected Z24 test records or masks")
    rows, pairs = [], []
    for (condition, replicate), group in test.groupby(["condition", "replicate"]):
        y = group.label.to_numpy()
        for method in (BASELINE, METHOD, *BANDS):
            scores = group[method].to_numpy()
            rows.append(dict(loss_percent=native.LOSS[condition], replicate=replicate, method=method,
                             auc=roc_auc_score(y, scores),
                             recall_at_fpr_zero=native.audit.recall_at_fpr(y, scores, 0.0)))
        base = native.pair_credit(y, group[BASELINE].to_numpy())
        band = native.pair_credit(y, group[METHOD].to_numpy())
        pairs.append(dict(loss_percent=native.LOSS[condition], replicate=replicate, pair_count=base.size,
                          band_correct_broadband_wrong=int(((band == 1) & (base == 0)).sum()),
                          broadband_correct_band_wrong=int(((base == 1) & (band == 0)).sum()),
                          auc_gain_pp=float(100 * (band - base).mean())))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics_by_mask.csv", index=False)
    summary = metrics.groupby(["loss_percent", "method"], as_index=False)[["auc", "recall_at_fpr_zero"]].mean()
    pd.DataFrame(pairs).to_csv(out / "ranking_pairs_by_mask.csv", index=False)
    scored.to_csv(out / "paired_record_scores.csv.gz", index=False)
    main = summary.loc[summary.method.isin((BASELINE, METHOD))]
    main.to_csv(out / "z24_band_energy_30_50.csv", index=False)
    summary.loc[summary.method.isin(BANDS)].to_csv(out / "z24_bands_diagnostic.csv", index=False)
    print(main.round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    cli = parser.parse_args()
    manifest = native.audit.load_manifest(cli.z24_root)
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    scored, signs = score(collect_scores(manifest))
    export(scored, out)
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=native.SEED, points=POINTS, sample_hz=SAMPLE_HZ,
        windows_per_record=native.WINDOWS, mask_ids=list(native.REPLICATES), band_edges_hz=list(BANDS_HZ),
        band_method="one-sided periodogram then sum within fixed bands",
        divisor="full channel count, including zero filled channels",
        band_fusion="equal mean of oriented, healthy standardized band scores, each clipped at +/-6",
        scores_direction_from_clean_labeled_validation=signs,
    ), indent=2), encoding="utf-8")
    print(shutil.make_archive(str(out), "zip", root_dir=out), flush=True)


if __name__ == "__main__":
    main()
