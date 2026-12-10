"""Evaluate a bounded CLMM correction to stability-weighted Z24 energy."""

import argparse
from io import StringIO
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_z24_clmm_energy_fusion as clmm
import run_z24_sensor_weighted_energy as energy

METHOD = "clmm_weighted_energy"
LIMIT = 0.15
METHODS = (METHOD, energy.PROPOSED, energy.BASELINE, clmm.CLMM)
JOIN = ["split", "record_id", "condition", "replicate", "label", "group", "channels", "kept_indices"]


def join_scores(clmm_scores, masks, energy_scores):
    aligned = clmm.paired_test(clmm_scores, masks)
    test = energy_scores.loc[energy_scores.split.eq("test") & energy_scores.condition.isin(energy.LOSS)].copy()
    test["group"] = [f"{setup:02d}/{exc.upper()}" for setup, exc in zip(test.setup, test.excitation, strict=True)]
    joined = aligned.merge(test[JOIN + list(energy.METHODS)], on=JOIN, how="outer",
                           validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("CLMM and energy do not have identical records, labels and kept channels")
    if not np.isfinite(joined[[clmm.CLMM, *energy.METHODS]]).all().all():
        raise ValueError("Non-finite CLMM or energy scores")
    return joined.drop(columns="_merge")


def report(paired, out):
    # Both inputs are already oriented and standardized on healthy reference data.
    # A gap larger than 2*LIMIT in the energy score cannot be reordered by this term.
    paired["whitening_correction"] = LIMIT * np.tanh(paired[clmm.CLMM])
    paired[METHOD] = paired[energy.PROPOSED] + paired["whitening_correction"]
    paired.to_csv(out / "paired_record_scores.csv.gz", index=False)
    rows, pairs = [], []
    for (condition, rep), group in paired.groupby(["condition", "replicate"]):
        y = group.label.to_numpy()
        loss = energy.LOSS[condition]
        for method in METHODS:
            values = group[method].to_numpy()
            rows.append(dict(loss_percent=loss, replicate=rep, method=method,
                             auc=roc_auc_score(y, values),
                             recall_at_fpr_zero=energy.audit.recall_at_fpr(y, values, 0.0)))
        corrected = energy.pair_credit(y, group[METHOD].to_numpy())
        original = energy.pair_credit(y, group[energy.PROPOSED].to_numpy())
        pairs.append(dict(loss_percent=loss, replicate=rep, pairs=corrected.size,
                          proposed_correct_energy_wrong=int(((corrected == 1) & (original == 0)).sum()),
                          energy_correct_proposed_wrong=int(((corrected == 0) & (original == 1)).sum()),
                          auc_delta_pp=100 * float((corrected - original).mean())))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics_by_mask.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "ranking_pairs_by_mask.csv", index=False)
    current = metrics.groupby(["loss_percent", "method"], as_index=False)[clmm.METRICS].mean()
    current["origin"] = "this run"
    baseline = pd.read_csv(StringIO(clmm.archive.BASELINE_CSV)).rename(columns={"recall_low_fpr": "recall_at_fpr_zero"})
    baseline["origin"] = "archived seed 20270905"
    combined = pd.concat([current, baseline[["loss_percent", "method", *clmm.METRICS, "origin"]]], ignore_index=True)
    combined = combined.sort_values(["loss_percent", "auc"], ascending=[True, False])
    combined.to_csv(out / "z24_clmm_weighted_energy_30_50.csv", index=False)
    print(combined.round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    cli = parser.parse_args()
    manifest = energy.audit.load_manifest(cli.z24_root)
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    raw, masks = clmm.load_or_fit_clmm(cli.z24_root, out)
    cached = out / "weighted_energy_record_scores.csv.gz"
    if cached.is_file():
        signed = pd.read_csv(cached, dtype={"record_id": str})
        print(f"Reusing weighted energy from {cached}", flush=True)
    else:
        scores, weights = energy.collect_scores(manifest)
        signed, _ = energy.signed_scores(scores)
        signed.to_csv(cached, index=False)
        weights.to_csv(out / "sensor_weights.csv", index=False)
    report(join_scores(raw, masks, signed), out)
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=energy.SEED, points=1024, masks=list(energy.REPLICATES),
        scoring="energy_sensor_stability + limit * tanh(clmm_whitening_control)",
        whitening_limit=LIMIT, level="record", direction="clean labeled validation, legacy protocol",
        baseline_source="time-sere-45451a (18), seed 20270905, mask_matched",
    ), indent=2), encoding="utf-8")
    print(shutil.make_archive(str(out), "zip", root_dir=out), flush=True)


if __name__ == "__main__":
    main()
