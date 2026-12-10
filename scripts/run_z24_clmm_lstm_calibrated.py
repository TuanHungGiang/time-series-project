"""Z24-only validation-selected fusion and healthy threshold calibration."""

import argparse
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

import run_z24_clmm_lstm_ae as lstm_run
from clmm_timesnet import mask_pair_block as protocol
from clmm_timesnet.metrics import recall_at_fpr, threshold_from_healthy

METHOD = "clmm_lstm_calibrated"
KEY = ["condition", "replicate"]
RATES = ("sensor_0.30", "sensor_0.50")
BRANCHES = [lstm_run.CONTROL, lstm_run.LSTM]
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
FIXED = "fixed_window_50_50"
RULES = {"mask_q90": .90, "pooled_q80": .80, "pooled_q90": .90, "pooled_q95": .95}
TARGET_FPR = .05


def healthy_scaling(healthy, frame):
    """Scale each branch using healthy records under the same condition and mask."""
    def scale(values):
        mad = 1.4826 * np.median(np.abs(values - np.median(values)))
        return max(mad, .25 * values.std(ddof=0), .05)

    grouped = healthy.groupby(KEY)[BRANCHES]
    center = grouped.median().add_suffix("_center")
    spread = grouped.agg(scale).add_suffix("_scale")
    out = frame.merge(center.join(spread).reset_index(), on=KEY, validate="many_to_one", how="left")
    for col in BRANCHES:
        out["z_" + col] = (out[col] - out[col + "_center"]) / out[col + "_scale"]
    if not np.isfinite(out[["z_" + col for col in BRANCHES]]).all().all():
        raise ValueError("Missing or invalid healthy reference for a mask")
    return out


def candidate_scores(healthy, frame):
    out = healthy_scaling(healthy, frame)
    for weight in WEIGHTS:
        out[f"weight_{weight:g}"] = ((1 - weight) * out["z_" + BRANCHES[0]]
                                      + weight * out["z_" + BRANCHES[1]])
    return out


def choose_fusion(validation):
    candidates = (FIXED, *(f"weight_{weight:g}" for weight in WEIGHTS))
    trials = []
    for (condition, rep), group in validation.groupby(KEY):
        y = group.label.to_numpy()
        for method in candidates:
            scores = group[method].to_numpy()
            trials.append(dict(condition=condition, replicate=rep, fusion=method,
                               auc=roc_auc_score(y, scores),
                               recall_zero=recall_at_fpr(y, scores, 0.0)))
    mean = pd.DataFrame(trials).groupby(["fusion", "condition"])[["auc", "recall_zero"]].mean()
    auc = mean.auc.unstack().loc[list(candidates), list(RATES)]
    rec = mean.recall_zero.unstack().loc[list(candidates), list(RATES)]
    eligible = rec.ge(rec.loc[FIXED] - 1e-12).all(axis=1)
    ranking = pd.DataFrame(dict(eligible=eligible, auc_30=auc[RATES[0]], auc_50=auc[RATES[1]],
                                recall_30=rec[RATES[0]], recall_50=rec[RATES[1]])).sort_values(
        ["eligible", "auc_50", "recall_50", "auc_30", "recall_30"], ascending=False, kind="stable"
    )
    return ranking.index[0], ranking.reset_index()


def threshold_values(healthy, score, rule):
    group = KEY if rule == "mask_q90" else ["condition"]
    return (healthy.groupby(group)[score].apply(lambda x: threshold_from_healthy(x.to_numpy(), RULES[rule]))
            .rename("threshold").reset_index())


def alarm_table(healthy, frame, score, rule):
    thresholds = threshold_values(healthy, score, rule)
    out = frame.merge(thresholds, on=[col for col in KEY if col in thresholds],
                      validate="many_to_one", how="left")
    if out.threshold.isna().any():
        raise ValueError("Missing threshold")
    return out.assign(alarm=out[score] >= out.threshold)


def select_threshold(validation, fusion):
    healthy = validation.loc[validation.label.eq(0)]
    damage = validation.loc[validation.label.eq(1)]
    trials = []
    for record in healthy.sample_id.unique():
        remaining = healthy.loc[healthy.sample_id.ne(record)]
        held = pd.concat([healthy.loc[healthy.sample_id.eq(record)], damage], ignore_index=True)
        train = candidate_scores(remaining, remaining)
        probe = candidate_scores(remaining, held)
        for rule in RULES:
            alarms = alarm_table(train, probe, fusion, rule)
            for condition, group in alarms.groupby("condition"):
                trials.append(dict(condition=condition, held_healthy=record, rule=rule,
                                   fpr=group.loc[group.label.eq(0), "alarm"].mean(),
                                   recall=group.loc[group.label.eq(1), "alarm"].mean()))
    summary = pd.DataFrame(trials).groupby(["condition", "rule"], as_index=False)[["recall", "fpr"]].mean()
    choices = {}
    for condition, group in summary.groupby("condition"):
        original = group.loc[group.rule.eq("mask_q90"), "recall"].iloc[0]
        eligible = group.loc[group.fpr.le(TARGET_FPR + 1e-12) & group.recall.ge(original - 1e-12)]
        ordered = eligible.sort_values(["recall", "fpr"], ascending=[False, True], kind="stable")
        choices[condition] = ordered.rule.iloc[0] if not ordered.empty else "mask_q90"
    return choices, summary


def measure(healthy, test, score, method, rules):
    rows = []
    for condition, rule in rules.items():
        subset = test.loc[test.condition.eq(condition)]
        calibration = healthy.loc[healthy.condition.eq(condition)]
        for rep, group in alarm_table(calibration, subset, score, rule).groupby("replicate"):
            y, scores = group.label.to_numpy(), group[score].to_numpy()
            rows.append(dict(condition=condition, replicate=rep, method=method, threshold_rule=rule,
                             threshold=group.threshold.iloc[0], auc=roc_auc_score(y, scores),
                             recall_low_fpr=recall_at_fpr(y, scores, 0.0),
                             recall=group.loc[group.label.eq(1), "alarm"].mean(),
                             fpr=group.loc[group.label.eq(0), "alarm"].mean()))
    return rows


def assess(frame, out):
    frame = frame.loc[frame.condition.isin(RATES)].copy()
    if frame.duplicated(["split", "sample_id", *KEY]).any():
        raise ValueError("Duplicate record/mask")
    val = frame.loc[frame.split.eq("val")]
    test = frame.loc[frame.split.eq("test")]
    expected = len(lstm_run.archive.MASKS)
    for part in (val, test):
        counts = part.groupby(KEY).label.value_counts().unstack(fill_value=0)
        if len(counts) != len(RATES) * expected or not (counts[0].eq(6) & counts[1].eq(126)).all():
            raise ValueError("Unexpected Z24 record or mask counts")
    healthy = val.loc[val.label.eq(0)]
    fusion, validation = choose_fusion(candidate_scores(healthy, val))
    rules, threshold_validation = select_threshold(val, fusion)
    healthy_scored = candidate_scores(healthy, healthy)
    test_scored = candidate_scores(healthy, test)
    old_rules = dict.fromkeys(RATES, "mask_q90")
    rows = measure(healthy_scored, test_scored, fusion, METHOD, rules)
    for score, name in ((fusion, "selected_fusion_mask_q90"), (FIXED, FIXED),
                        (BRANCHES[0], BRANCHES[0]), (BRANCHES[1], BRANCHES[1])):
        rows += measure(healthy_scored, test_scored, score, name, old_rules)

    metrics = pd.DataFrame(rows)
    metrics["loss_percent"] = metrics.condition.map(lstm_run.archive.TARGET)
    baseline = pd.read_csv(StringIO(lstm_run.archive.BASELINE_CSV))
    means = metrics.groupby(["loss_percent", "method"], as_index=False)[lstm_run.archive.METRICS].mean()
    comparison = pd.concat([means.loc[means.method.eq(METHOD)], baseline], ignore_index=True)
    comparison = comparison[["loss_percent", "method", *lstm_run.archive.METRICS]].sort_values(
        ["loss_percent", "auc"], ascending=[True, False]
    )
    validation.to_csv(out / "fusion_validation.csv", index=False)
    threshold_validation.to_csv(out / "threshold_validation.csv", index=False)
    metrics.to_csv(out / "z24_metrics_by_mask_30_50.csv", index=False)
    means.to_csv(out / "z24_component_scores_30_50.csv", index=False)
    comparison.to_csv(out / "z24_comparison_30_50.csv", index=False)
    return fusion, rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    cli = parser.parse_args()
    if not (cli.z24_root / "metadata/records_manifest.csv").is_file():
        raise FileNotFoundError(cli.z24_root / "metadata/records_manifest.csv")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable Kaggle GPU.")
    torch.set_num_threads(2)
    archive = lstm_run.archive
    config = argparse.Namespace(
        z24_root=cli.z24_root, seed=archive.SEED, epochs=5, adapter_epochs=8, batch_size=8,
        z24_windows=8, strength=.50, gain_weight=.25, replicates=archive.MASKS,
        layer_probe=False, segment_consensus=False, residual_whitening=True,
        train_log=[], reference_log=[], lstm_log=[],
    )
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    save_cases = protocol.save_cases

    def save_matching_validation_masks(*args, **kwargs):
        kwargs["clean_only"] = False
        return save_cases(*args, **kwargs)

    with patch.object(protocol, "save_cases", save_matching_validation_masks):
        rows, masks, fits = protocol.run_z24(config, torch.device("cuda"), make_block=lstm_run.CLMMLSTM)
    oriented, native, lstm = lstm_run.orient_rows(rows)
    frame = pd.DataFrame(oriented).rename(columns={lstm_run.METHOD: FIXED})
    for name in (*BRANCHES, FIXED):
        frame[name] *= native
    fusion, rules = assess(frame, out)
    frame.to_csv(out / "z24_record_scores.csv.gz", index=False)
    pd.DataFrame(masks).to_csv(out / "masks.csv", index=False)
    pd.DataFrame(config.lstm_log).to_csv(out / "lstm_ae_losses.csv", index=False)
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=archive.SEED, points=archive.POINTS, masks=list(archive.MASKS),
        native_direction=native, lstm_direction=lstm, fusion=fusion, thresholds=rules,
        validation_fpr_cap=TARGET_FPR, baseline="time-sere-45451a (18), seed 20270905",
        fusion_selection="maximize validation AUROC at 50%, with recall at FPR 0% at least fixed "
                         "50/50 fusion separately at 30% and 50%",
        threshold_validation="leave one healthy record out across its masks; default to mask Q90 if needed",
    ), indent=2), encoding="utf-8")
    print(f"Validation fusion: {fusion}; thresholds: {rules}", flush=True)


if __name__ == "__main__":
    main()
