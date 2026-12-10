"""Select a Z24 CLMM + Conv1D score using masked validation records."""

import argparse
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

import run_z24_clmm_sensor_conv as previous
from clmm_timesnet import mask_pair_block as protocol
from clmm_timesnet.metrics import recall_at_fpr

NATIVE = previous.NATIVE
PROPOSED = "clmm_sensor_conv_validated"
CLMM = "clmm_base_control"
FIXED = "clmm_conv_fixed_previous"
VARIANTS = {CLMM: ("absolute", 0.0), FIXED: ("absolute", previous.WEIGHT)}
for tail in ("absolute", "lower", "upper"):
    VARIANTS.update({f"conv_{tail}_{weight:g}": (tail, weight) for weight in (0.25, 0.5, 1.0)})
CONDS = tuple(previous.TARGET)


class SensorConvCandidates(previous.WithSensorConv):
    columns = (NATIVE, *VARIANTS, *(f"{name}_lower_raw" for name in VARIANTS))

    def scores(self, data, kept):
        old = self.audit.scores(data, kept)
        cols = self.audit.columns
        native = old[:, cols.index(NATIVE)]
        upper = old[:, cols.index(previous.CANDIDATE)]
        lower = old[:, cols.index(previous.CANDIDATE + "_lower_raw")]
        levels = self.sensor_log_error(data[:, kept, :])
        standardized = (levels - self.center[kept]) / self.scale[kept]
        signed = np.clip(standardized, -6, 6).mean(axis=1)
        absolute = np.minimum(np.abs(standardized), 6).mean(axis=1)
        features = {"absolute": absolute, "lower": -signed, "upper": signed}
        hi, lo = [], []
        for name, (tail, weight) in VARIANTS.items():
            extra = weight * features[tail]
            base_weight = 1.0 if name == FIXED else 1 - weight
            hi.append(base_weight * upper + extra)
            lo.append(base_weight * lower - extra)
        return np.column_stack((native, *hi, *lo))


def raw_columns(direction):
    return {name: name if direction > 0 else f"{name}_lower_raw" for name in VARIANTS}


def select_on_validation(scores, direction):
    val = scores.loc[scores.split.eq("val") & scores.condition.isin(CONDS)]
    mapping = raw_columns(direction)
    results = []
    for (condition, mask), group in val.groupby(["condition", "replicate"]):
        y = group.label.to_numpy()
        if group.duplicated("sample_id").any() or set(y) != {0, 1}:
            raise ValueError("Expected both healthy and damage validation records under every mask")
        for name, col in mapping.items():
            ranked = direction * group[col].to_numpy()
            results.append(dict(method=name, condition=condition, replicate=mask,
                                auc=roc_auc_score(y, ranked), recall_low_fpr=recall_at_fpr(y, ranked, 0.0)))
    trials = pd.DataFrame(results)
    counts = trials.groupby(["method", "condition"]).size()
    if len(counts) != len(VARIANTS) * len(CONDS) or not counts.eq(len(previous.MASKS)).all():
        raise ValueError("Missing validation masks")
    summary = trials.groupby(["method", "condition"])[["auc", "recall_low_fpr"]].mean().unstack()
    control = summary.loc[CLMM, "recall_low_fpr"]
    eligible = summary["recall_low_fpr"].ge(control - 1e-12).all(axis=1)
    auc = summary["auc"].mean(axis=1)
    recall = summary["recall_low_fpr"].mean(axis=1)
    weights = {name: spec[1] for name, spec in VARIANTS.items()}
    ranking = pd.DataFrame(dict(eligible=eligible, auc=auc, recall_low_fpr=recall,
                                conv_weight=pd.Series(weights))).sort_values(
        ["eligible", "auc", "recall_low_fpr", "conv_weight"], ascending=[False, False, False, True],
        kind="stable",
    )
    return ranking.index[0], ranking.reset_index(), trials


def score_selected(rows, direction, choice):
    mapping = raw_columns(direction)
    # Keep only the selected score and interpretable controls in the test report.
    targets = {PROPOSED: choice, CLMM: CLMM, FIXED: FIXED,
               "conv_absolute_only": "conv_absolute_1",
               "conv_lower_only": "conv_lower_1", "conv_upper_only": "conv_upper_1"}
    metadata = ("sample_id", "record_id", "group", "split", "state", "label", "condition", "replicate")
    oriented = []
    for row in rows:
        reduced = {key: row[key] for key in (*metadata, NATIVE)}
        reduced.update({name: row[mapping[source]] for name, source in targets.items()})
        oriented.append(reduced)
    return oriented, tuple(targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    cli = parser.parse_args()
    manifest = cli.z24_root / "metadata/records_manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable Kaggle GPU.")
    torch.set_num_threads(2)
    config = argparse.Namespace(
        z24_root=cli.z24_root, seed=previous.SEED, epochs=5, adapter_epochs=8, batch_size=8,
        z24_windows=8, strength=.50, gain_weight=.25, replicates=previous.MASKS,
        layer_probe=False, segment_consensus=False, residual_whitening=True,
        train_log=[], reference_log=[], conv_log=[],
    )
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    # The archived protocol originally scores damaged validation records only
    # on clean input; replay the same mask design for them to select fusion.
    save_cases = protocol.save_cases

    def save_validation_masks(*args, **kwargs):
        kwargs["clean_only"] = False
        return save_cases(*args, **kwargs)

    with patch.object(protocol, "save_cases", save_validation_masks):
        rows, masks, fits = protocol.run_z24(config, torch.device("cuda"), make_block=SensorConvCandidates)

    frame = pd.DataFrame(rows)
    direction = protocol.native_score_direction("Z24", frame)
    choice, ranking, validation = select_on_validation(frame, direction)
    ranking.to_csv(out / "fusion_validation_ranking.csv", index=False)
    validation.to_csv(out / "fusion_validation_by_mask.csv", index=False)
    print(f"Validation selected {choice} | Conv1D weight={VARIANTS[choice][1]}", flush=True)
    reduced, methods = score_selected(rows, direction, choice)
    metrics = protocol.evaluate("Z24", reduced, masks, fits, out, methods=methods, share_native_direction=True)
    metrics["seed"] = config.seed
    pd.DataFrame(config.conv_log).to_csv(out / "conv1d_losses.csv", index=False)
    pd.DataFrame(config.train_log).to_csv(out / "adapter_losses.csv", index=False)

    selected = metrics.loc[metrics.method.eq(PROPOSED) & metrics.policy.eq("masked_q90")].copy()
    selected["loss_percent"] = selected.condition.map(previous.TARGET)
    comparison = selected.groupby("loss_percent", as_index=False)[previous.METRICS].mean().assign(method=PROPOSED)
    baseline = pd.read_csv(StringIO(previous.BASELINE_CSV))
    table = pd.concat([comparison, baseline], ignore_index=True)
    table = table[["loss_percent", "method", *previous.METRICS]].sort_values(
        ["loss_percent", "auc"], ascending=[True, False]
    )
    table.to_csv(out / "z24_comparison_30_50.csv", index=False)
    (metrics.loc[metrics.policy.eq("masked_q90") & metrics.condition.isin(CONDS)]
     .groupby(["condition", "method"], as_index=False)[previous.METRICS].mean()
     .to_csv(out / "z24_component_scores_30_50.csv", index=False))
    (out / "protocol.json").write_text(json.dumps(dict(
        seed=config.seed, points=previous.POINTS, mask_ids=list(previous.MASKS),
        choice=choice, conv_weight=VARIANTS[choice][1], native_direction=direction,
        selection="labeled validation masks at 30/50%; maximize mean AUROC subject to recall at FPR=0% "
                  "no lower than CLMM separately at both rates; ties prefer higher recall then lower Conv1D weight",
    ), indent=2), encoding="utf-8")
    print(table.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
