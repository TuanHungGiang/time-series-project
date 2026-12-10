"""Re-rank Z24 records with CLMM whitening only near the healthy energy threshold."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_z24_clmm_energy_fusion as base
from clmm_timesnet.metrics import recall_at_fpr, threshold_from_healthy

ENERGY = "energy_zero_filled"
METHOD = "clmm_energy_gated"
WIDTH = 1.0
Q = 0.90


def healthy_calibration(scores, masks):
    energy = base.energy
    score_rows = scores.loc[
        scores.split.eq("val") & scores.label.eq(0) & scores.condition.isin(energy.RATES),
        energy.KEY + ["group", "label", base.CLMM],
    ]
    mask_rows = masks.loc[
        masks.split.eq("val") & masks.condition.isin(energy.RATES),
        energy.MASK_KEY + ["group", "channels", "kept_indices"],
    ].rename(columns={"mask_key": "record_id", "group": "mask_group"})
    merged = score_rows.merge(mask_rows, on=energy.KEY, validate="one_to_one", how="left")
    counts = merged.groupby(["condition", "replicate"]).size()
    expected = {(condition, mask) for condition in energy.RATES for mask in base.archive.MASKS}
    if set(counts.index) != expected or not counts.eq(6).all() or not merged.group.eq(merged.mask_group).all():
        raise ValueError("Expected six matching healthy validation records for every mask")
    return merged.drop(columns="mask_group")


def robust_scale(scores):
    center = np.median(scores)
    mad = 1.4826 * np.median(np.abs(scores - center))
    return max(mad, 0.25 * scores.std(), 0.05)


def gated_scores(test, healthy):
    e_val, w_val = (healthy[name].to_numpy() for name in (ENERGY, base.CLMM))
    if not np.isfinite(np.r_[e_val, w_val]).all() or len(e_val) != 6:
        raise ValueError("Malformed healthy calibration")
    boundary = threshold_from_healthy(e_val, Q)
    radius = WIDTH * robust_scale(e_val)
    lower, upper = boundary - radius, boundary + radius
    e, w = (test[name].to_numpy() for name in (ENERGY, base.CLMM))
    if not np.isfinite(np.r_[e, w]).all():
        raise ValueError("Non-finite test score")
    inside = (e > lower) & (e < upper)
    replacement = boundary + radius * np.tanh((w[inside] - np.median(w_val)) / robust_scale(w_val))
    proposed = e.copy()
    proposed[inside] = np.clip(replacement, np.nextafter(lower, upper), np.nextafter(upper, lower))
    return test.assign(**{METHOD: proposed}, whitening_used=inside), dict(
        energy_q90=boundary, lower=lower, upper=upper, radius=radius,
        healthy_reference_count=len(e_val),
    )


def report(scored, out):
    decision_rows, metric_rows, pair_rows, outputs = [], [], [], []
    controls = (ENERGY, "energy_observed")
    for (condition, rep), group in scored.groupby(["condition", "replicate"]):
        test = group.loc[group.split.eq("test")].copy()
        healthy = group.loc[group.split.eq("val")]
        result, gate = gated_scores(test, healthy)
        loss = base.archive.TARGET[condition]
        y = result.label.to_numpy()
        gate_rows = result.whitening_used
        decision_rows.append(dict(loss_percent=loss, replicate=rep, **gate, test_records=len(result),
                                  records_reranked=int(gate_rows.sum()), reranked_fraction=gate_rows.mean(),
                                  healthy_reranked=int((gate_rows & result.label.eq(0)).sum()),
                                  damage_reranked=int((gate_rows & result.label.eq(1)).sum())))
        for method in (METHOD, *controls):
            scores = result[method].to_numpy()
            metric_rows.append(dict(loss_percent=loss, replicate=rep, method=method,
                                    auc=roc_auc_score(y, scores), recall_at_fpr_zero=recall_at_fpr(y, scores, 0.0)))
        original = base.pair_credit(y, result[ENERGY].to_numpy())
        new = base.pair_credit(y, result[METHOD].to_numpy())
        pair_rows.append(dict(loss_percent=loss, replicate=rep, pair_count=new.size,
                              gated_correct_energy_wrong=int(((new == 1) & (original == 0)).sum()),
                              energy_correct_gated_wrong=int(((new == 0) & (original == 1)).sum()),
                              auc_gain_pp=float(100 * (new - original).mean())))
        outputs.append(result)
    per_mask = pd.DataFrame(metric_rows)
    comparison = per_mask.groupby(["loss_percent", "method"], as_index=False)[base.METRICS].mean()
    comparison.to_csv(out / "z24_gate_comparison_30_50.csv", index=False)
    per_mask.to_csv(out / "metrics_by_mask.csv", index=False)
    pd.DataFrame(decision_rows).to_csv(out / "gate_by_mask.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out / "energy_ranking_pairs_by_mask.csv", index=False)
    pd.concat(outputs, ignore_index=True).to_csv(out / "gated_record_scores.csv.gz", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    cli = parser.parse_args()
    out = cli.output_dir
    energy = base.energy
    manifest = energy.load_manifest(cli.z24_root).assign(record_id=lambda data: data.record_id.astype(str))
    scores, masks = base.load_or_fit_clmm(cli.z24_root, out)
    paired = pd.concat([base.paired_test(scores, masks), healthy_calibration(scores, masks)], ignore_index=True)
    scored, direction = energy.energy_scores(manifest, paired)
    report(scored, out)
    (out / "gate_protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=base.archive.SEED, points=1024, masks=list(base.archive.MASKS),
        energy_direction=int(direction), gate_center="healthy validation Q90 per loss and mask",
        gate_half_width_multiplier=WIDTH, gate_width_floor=0.05,
        whitening="bounded tanh mapping of healthy standardized whitening score inside the energy interval",
        only_healthy_validation_for_gate=True,
    ), indent=2), encoding="utf-8")
    print(shutil.make_archive(str(out), "zip", root_dir=out), flush=True)


if __name__ == "__main__":
    main()
