"""Combine the 10–20 Hz energy fraction with stability-weighted Z24 energy."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_z24_sensor_band_energy as spectral

native = spectral.native
RATIO = "ratio_10_20_hz"
METHOD = "weighted_energy_plus_ratio"
BAND = spectral.FEATURES.index("energy_10_20_hz")
BRANCHES = (native.PROPOSED, RATIO)
KEY = ["condition", "replicate"]
WEIGHTS = (0.0, 0.10, 0.25, 0.50, 1.0)
EPS = 1e-8
RATIO_SCALE_FLOOR = 0.02


def energy_fraction(power):
    return power[..., BAND] / (power[..., 0] + EPS)


def ratio_reference(power):
    fractions = energy_fraction(power)
    center = np.median(fractions, axis=0)
    mad = 1.4826 * np.median(np.abs(fractions - center), axis=0)
    return center, np.maximum.reduce((mad, 0.25 * fractions.std(axis=0), np.full_like(mad, RATIO_SCALE_FLOOR)))


def record_ratio(fractions, kept, center, scale):
    deviation = (fractions[:, kept] - center[kept]) / scale[kept]
    return float(np.median(np.clip(deviation, -6, 6).mean(axis=1)))


def collect(manifest):
    rows = []
    audit = native.audit
    for (setup, excitation), sensors in audit.stable_sensor_map(manifest).items():
        group = manifest.loc[manifest.setup.eq(setup) & manifest.excitation.eq(excitation)]
        fit, ref = audit.split_training_windows([
            audit.load_z24(Path(r.path), sensors) for r in group.loc[group.split.eq("train")].itertuples()
        ])
        scaler = audit.Normalizer.fit(audit.subset(fit, native.WINDOWS))
        weights, _ = native.sensor_weights(native.channel_power(scaler, fit))
        reference = spectral.channel_powers(scaler, ref)
        healthy_energy = [native.reference_stats(reference[..., 0], w) for w in (np.ones(len(sensors)), weights)]
        center, scale = ratio_reference(reference)
        for row in group.loc[group.split.isin(("val", "test"))].itertuples():
            powers = spectral.channel_powers(scaler, audit.load_z24(Path(row.path), sensors))
            fractions = energy_fraction(powers)
            for condition, rep, kept in audit.cases(len(sensors), row.record_id, native.REPLICATES):
                if condition not in native.LOSS and not (row.split == "val" and condition == "clean"):
                    continue
                rows.append(dict(record_id=row.record_id, split=row.split, label=row.label,
                                 setup=setup, excitation=excitation, condition=condition, replicate=rep,
                                 kept_indices=" ".join(map(str, np.flatnonzero(kept))),
                                 **native.record_scores(powers[..., 0], kept, weights, healthy_energy),
                                 **{RATIO: record_ratio(fractions, kept, center, scale)}))
        print(f"Scored Z24 {setup:02d}/{excitation.upper()} ({len(sensors)} sensors)", flush=True)
    return pd.DataFrame(rows)


def orient(frame):
    clean = frame.loc[frame.split.eq("val") & frame.condition.eq("clean")]
    if clean.label.value_counts().to_dict() != {0: 6, 1: 126}:
        raise ValueError("Unexpected clean validation record counts")
    result = frame.copy()
    signs = {}
    for name in (native.BASELINE, *BRANCHES):
        signs[name] = -1 if roc_auc_score(clean.label, clean[name]) < .5 else 1
        result[name] *= signs[name]
    return result, signs


def scale_at_mask(validation, scores):
    healthy = validation.loc[validation.label.eq(0)].groupby(KEY)[list(BRANCHES)]
    def robust_scale(values):
        mad = 1.4826 * np.median(np.abs(values - np.median(values)))
        return max(mad, 0.25 * values.std(ddof=0), 0.05)

    reference = healthy.median().add_suffix("_median").join(healthy.agg(robust_scale).add_suffix("_scale"))
    prepared = scores.merge(reference.reset_index(), on=KEY, how="left", validate="many_to_one")
    for name in BRANCHES:
        prepared["z_" + name] = (prepared[name] - prepared[name + "_median"]) / prepared[name + "_scale"]
    if not np.isfinite(prepared[["z_" + name for name in BRANCHES]]).all().all():
        raise ValueError("Missing healthy validation reference for a mask")
    return prepared


def fuse(scores, weight):
    return (1 - weight) * scores["z_" + BRANCHES[0]] + weight * scores["z_" + BRANCHES[1]]


def metrics(y, scores):
    return dict(auc=roc_auc_score(y, scores),
                recall_at_fpr_zero=native.audit.recall_at_fpr(y, scores, 0.0))


def select_weight(validation):
    rows = []
    for (condition, replicate), group in validation.groupby(KEY):
        for weight in WEIGHTS:
            rows.append(dict(loss_percent=native.LOSS[condition], replicate=replicate, weight=weight,
                             **metrics(group.label, fuse(group, weight))))
    details = pd.DataFrame(rows)
    mean = details.groupby(["weight", "loss_percent"])[["auc", "recall_at_fpr_zero"]].mean()
    auc, recall = mean.auc.unstack(), mean.recall_at_fpr_zero.unstack()
    eligibility = auc[50].ge(auc.at[0.0, 50] - 1e-12) & recall.ge(recall.loc[0.0] - 1e-12).all(axis=1)
    ranking = pd.DataFrame(dict(eligible=eligibility, auc_30=auc[30], auc_50=auc[50],
                                recall_30=recall[30], recall_50=recall[50])).reset_index().sort_values(
        ["eligible", "recall_50", "auc_50", "recall_30", "auc_30", "weight"],
        ascending=[False, False, False, False, False, True],
    )
    return float(ranking.iloc[0].weight), ranking, details


def assess(scored, out):
    data = scored.loc[scored.condition.isin(native.LOSS)]
    if data.duplicated(["split", "record_id", *KEY]).any():
        raise ValueError("Duplicated masked scores")
    validation = data.loc[data.split.eq("val")]
    test = data.loc[data.split.eq("test")]
    expected = {(condition, rep) for condition in native.LOSS for rep in native.REPLICATES}
    for part in (validation, test):
        counts = part.groupby(KEY).label.value_counts().unstack(fill_value=0)
        if set(counts.index) != expected or not (counts[0].eq(6) & counts[1].eq(126)).all():
            raise ValueError("Unexpected Z24 record counts or mask IDs")
    alpha, ranking, details = select_weight(scale_at_mask(validation, validation))
    test = scale_at_mask(validation, test)
    test[METHOD] = test[native.PROPOSED] if alpha == 0 else fuse(test, alpha)
    rows, pair_rows = [], []
    for (condition, replicate), group in test.groupby(KEY):
        y = group.label.to_numpy()
        loss = native.LOSS[condition]
        for method in (METHOD, native.PROPOSED, native.BASELINE, RATIO):
            rows.append(dict(loss_percent=loss, replicate=replicate, method=method,
                             **metrics(y, group[method])))
        before = native.pair_credit(y, group[native.PROPOSED].to_numpy())
        after = native.pair_credit(y, group[METHOD].to_numpy())
        pair_rows.append(dict(loss_percent=loss, replicate=replicate, pair_count=before.size,
                              fusion_correct_weighted_wrong=int(((after == 1) & (before == 0)).sum()),
                              weighted_correct_fusion_wrong=int(((before == 1) & (after == 0)).sum()),
                              auc_gain_pp=100 * float((after - before).mean())))
    by_mask = pd.DataFrame(rows)
    summary = by_mask.groupby(["loss_percent", "method"], as_index=False)[["auc", "recall_at_fpr_zero"]].mean()
    summary.to_csv(out / "z24_energy_ratio_30_50.csv", index=False)
    by_mask.to_csv(out / "metrics_by_mask.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out / "ranking_pairs_by_mask.csv", index=False)
    test.to_csv(out / "paired_test_scores.csv.gz", index=False)
    ranking.to_csv(out / "fusion_validation.csv", index=False)
    details.to_csv(out / "fusion_validation_by_mask.csv", index=False)
    print(f"Validation chose ratio weight {alpha:g}", flush=True)
    print(summary.round(4).to_string(index=False), flush=True)
    return alpha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    cli = parser.parse_args()
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "raw_record_scores.csv.gz"
    if cache.is_file():
        raw = pd.read_csv(cache)
        print(f"Reusing {cache}", flush=True)
    else:
        raw = collect(native.audit.load_manifest(cli.z24_root))
        raw.to_csv(cache, index=False)
    scored, signs = orient(raw)
    alpha = assess(scored, out)
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=native.SEED, points=spectral.POINTS, masks=list(native.REPLICATES),
        ratio_band_hz=[10, 20], ratio_weight=alpha, grid=list(WEIGHTS),
        signed_from_clean_labeled_validation=signs,
        fusion_selection="maximize validation recall at FPR=0% at 50% loss, "
                         "subject to AUROC at 50% and recall at 30/50% no worse than weighted energy",
        fusion_scaling="healthy masked validation records for each loss and replicate",
    ), indent=2), encoding="utf-8")
    print(shutil.make_archive(str(out), "zip", root_dir=out), flush=True)


if __name__ == "__main__":
    main()
