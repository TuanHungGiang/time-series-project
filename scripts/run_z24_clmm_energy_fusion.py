"""Evaluate a fixed CLMM plus energy head on the native Z24 protocol."""

import argparse
from io import StringIO
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

import audit_z24_lstm_energy as energy
import run_z24_clmm_sensor_conv as archive
from clmm_timesnet import mask_pair_block as protocol
from clmm_timesnet.metrics import recall_at_fpr
from clmm_timesnet.whitening_two_bridges_kaggle import CANDIDATE, Z24WhiteningAudit, orient_z24

METHOD = "clmm_energy_fusion"
CLMM = "clmm_whitening_control"
ENERGY_WEIGHT = 0.75
METHODS = (METHOD, CLMM, *energy.ENERGY)
METRICS = ["auc", "recall_at_fpr_zero"]


def paired_test(scores, masks):
    selected = scores.loc[scores.split.eq("test") & scores.condition.isin(energy.RATES)].copy()
    selected = selected[energy.KEY + ["group", "label", CLMM]]
    kept = masks.loc[masks.split.eq("test") & masks.condition.isin(energy.RATES),
                     energy.MASK_KEY + ["group", "channels", "kept_indices"]].rename(
                         columns={"mask_key": "record_id", "group": "mask_group"}
                     )
    paired = selected.merge(kept, on=energy.KEY, validate="one_to_one", how="outer", indicator=True)
    if not paired["_merge"].eq("both").all() or not paired.group.eq(paired.mask_group).all():
        raise ValueError("The score and mask tables do not match")
    expected = {(condition, mask) for condition in energy.RATES for mask in archive.MASKS}
    counts = paired.groupby(["condition", "replicate"]).label.value_counts().unstack(fill_value=0)
    if set(counts.index) != expected or not (counts[0].eq(6) & counts[1].eq(126)).all():
        raise ValueError("Expected 6 healthy and 126 damaged records for every mask")
    return paired.drop(columns=["_merge", "mask_group"])


def pair_credit(y, s):
    differences = s[y == 1, None] - s[y == 0]
    return np.where(differences > 0, 1., np.where(differences < 0, 0., .5))


def report(scored, out):
    scored[METHOD] = (1 - ENERGY_WEIGHT) * scored[CLMM] + ENERGY_WEIGHT * scored["energy_zero_filled"]
    scored.to_csv(out / "paired_record_scores.csv.gz", index=False)
    metrics, pairs = [], []
    for (condition, replicate), group in scored.groupby(["condition", "replicate"]):
        y = group.label.to_numpy()
        proposal = group[METHOD].to_numpy()
        fused = pair_credit(y, proposal)
        loss = archive.TARGET[condition]
        for method in METHODS:
            s = group[method].to_numpy()
            metrics.append(dict(loss_percent=loss, replicate=replicate, method=method,
                                auc=roc_auc_score(y, s), recall_at_fpr_zero=recall_at_fpr(y, s, 0.0)))
            if method == METHOD:
                continue
            other = pair_credit(y, s)
            pairs.append(dict(loss_percent=loss, replicate=replicate, comparator=method,
                              pairs=len(fused) * fused.shape[1],
                              fusion_correct_other_wrong=int(((fused == 1) & (other == 0)).sum()),
                              other_correct_fusion_wrong=int(((fused == 0) & (other == 1)).sum()),
                              auc_gain_pp=float(100 * (fused - other).mean())))
    per_mask = pd.DataFrame(metrics)
    per_mask.to_csv(out / "metrics_by_mask.csv", index=False)
    mean = per_mask.groupby(["loss_percent", "method"], as_index=False)[METRICS].mean()
    mean["origin"] = "this run"
    old = pd.read_csv(StringIO(archive.BASELINE_CSV)).rename(columns={"recall_low_fpr": "recall_at_fpr_zero"})
    old["origin"] = "archived seed 20270905"
    summary = pd.concat([mean, old[["loss_percent", "method", *METRICS, "origin"]]], ignore_index=True)
    summary.sort_values(["loss_percent", "auc"], ascending=[True, False]).to_csv(
        out / "z24_comparison_30_50.csv", index=False)
    per_pair = pd.DataFrame(pairs)
    per_pair.to_csv(out / "ranking_pairs_by_mask.csv", index=False)
    (per_pair.drop(columns="replicate").groupby(["loss_percent", "comparator"], as_index=False).mean()
     .to_csv(out / "ranking_pairs_mean.csv", index=False))


def load_or_fit_clmm(z24_root, out):
    out.mkdir(parents=True, exist_ok=True)
    scores_path = out / "clmm_record_scores.csv.gz"
    masks_path = out / "masks.csv"
    if scores_path.is_file() and masks_path.is_file():
        print(f"Reusing scored CLMM and masks from {out}", flush=True)
        scores, masks = (pd.read_csv(scores_path, dtype={"record_id": str}),
                         pd.read_csv(masks_path, dtype={"mask_key": str}))
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Enable Kaggle GPU.")
        torch.set_num_threads(2)
        args = argparse.Namespace(
            z24_root=z24_root, seed=archive.SEED, epochs=5, adapter_epochs=8, batch_size=8,
            z24_windows=8, strength=.50, gain_weight=.25, replicates=archive.MASKS,
            layer_probe=False, segment_consensus=False, residual_whitening=True,
            train_log=[], reference_log=[],
        )
        rows, masks, fits = protocol.run_z24(args, torch.device("cuda"), make_block=Z24WhiteningAudit)
        direction = orient_z24(rows)
        scores = pd.DataFrame(rows).rename(columns={CANDIDATE: CLMM})
        scores[CLMM] *= direction
        scores = scores[energy.KEY + ["group", "label", CLMM]]
        masks = pd.DataFrame(masks)
        scores.to_csv(scores_path, index=False)
        masks.to_csv(masks_path, index=False)
        pd.DataFrame(args.train_log).to_csv(out / "adapter_losses.csv", index=False)
        (out / "fit_groups.json").write_text(json.dumps(fits, indent=2), encoding="utf-8")
    return scores, masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    cli = parser.parse_args()
    manifest = energy.load_manifest(cli.z24_root).assign(record_id=lambda data: data.record_id.astype(str))
    out = cli.output_dir
    scores, masks = load_or_fit_clmm(cli.z24_root, out)
    paired = paired_test(scores, masks)
    scored, sign = energy.energy_scores(manifest, paired)
    if not np.isfinite(scored[[CLMM, *energy.ENERGY]]).all().all():
        raise ValueError("Invalid score")
    report(scored, out)
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=archive.SEED, points=1024, masks=list(archive.MASKS),
        energy_source="healthy-standardized zero-reconstruction energy",
        fusion_level="record", energy_weight=ENERGY_WEIGHT, energy_direction=int(sign),
        baseline_source="time-sere-45451a (18), seed 20270905, mask_matched",
        thresholds="diagnostic ROC recall at FPR=0%; no operational threshold selected",
    ), indent=2), encoding="utf-8")
    print(shutil.make_archive(str(out), "zip", root_dir=out), flush=True)


if __name__ == "__main__":
    main()
