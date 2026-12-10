"""Pair CLMM with observed-channel PCA-SPE on the native Z24 protocol."""

import argparse
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_z24_clmm_sensor_conv as archive
from clmm_timesnet import mask_pair_block as protocol
from clmm_timesnet.whitening_two_bridges_kaggle import CANDIDATE, Z24WhiteningAudit

METHOD = "clmm_pca_spe"
CONTROL = "clmm_whitening_control"
PCA = "pca_spe_observed_control"
NATIVE = archive.NATIVE
LOWER = CANDIDATE + "_lower_raw"
VARIANCE = 0.85
WEIGHT = 0.5
DIRECTIONS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
FUSIONS = {pair: f"fusion_{index}" for index, pair in enumerate(DIRECTIONS)}


class ObservedPCA:
    """Fit healthy sensor covariance and restrict the eigenspace to observed sensors."""

    def __init__(self, fit, reference):
        signals = fit.transpose(0, 2, 1).reshape(-1, fit.shape[1]).astype(np.float64)
        self.center = signals.mean(axis=0)
        centered = signals - self.center
        self.covariance = centered.T @ centered / (len(signals) - 1)
        self.reference = reference
        self.by_mask = {}

    def energy(self, data, kept, discarded):
        observed = data[:, kept, :].transpose(0, 2, 1) - self.center[kept]
        residual_components = observed @ discarded
        return np.log1p(np.square(residual_components).mean(axis=(1, 2)))

    def basis(self, kept):
        covariance = self.covariance[np.ix_(kept, kept)]
        eigenvalues, vectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues[::-1], 0.0)
        rank = np.searchsorted(np.cumsum(eigenvalues), VARIANCE * eigenvalues.sum()) + 1
        # Retain at least one residual direction, including a single observed sensor.
        rank = min(rank, len(eigenvalues) - 1)
        return vectors[:, :len(eigenvalues) - rank]

    def scores(self, data, kept):
        key = tuple(kept)
        if key not in self.by_mask:
            discarded = self.basis(kept)
            healthy = self.energy(self.reference, kept, discarded)
            median = np.median(healthy)
            scale = max(1.4826 * np.median(np.abs(healthy - median)), .25 * healthy.std(), 1e-5)
            self.by_mask[key] = discarded, median, scale
        discarded, median, scale = self.by_mask[key]
        return (self.energy(data, kept, discarded) - median) / scale


class CLMMPCA:
    columns = (NATIVE, CANDIDATE, LOWER, PCA, *FUSIONS.values())

    def __init__(self, fit, reference, seed, args, device, group):
        self.clmm = Z24WhiteningAudit(fit, reference, seed, args, device, group)
        self.pca = ObservedPCA(self.prepare(fit)[0], self.prepare(reference)[0])

    def prepare(self, raw):
        return self.clmm.prepare(raw)

    def scores(self, data, kept):
        old = self.clmm.scores(data, kept)
        cols = self.clmm.columns
        native, upper, lower = (old[:, cols.index(name)] for name in (NATIVE, CANDIDATE, LOWER))
        pca = self.pca.scores(data, kept)
        branches = {1: upper, -1: lower}
        # Candidate columns preserve window-level fusion before the record median.
        fused = [(1 - WEIGHT) * branches[native_sign] + WEIGHT * native_sign * pca_sign * pca
                 for native_sign, pca_sign in DIRECTIONS]
        return np.column_stack((native, upper, lower, pca, *fused))


def orient_rows(rows):
    frame = pd.DataFrame(rows)
    native = protocol.native_score_direction("Z24", frame, NATIVE)
    pca = protocol.native_score_direction("Z24", frame, PCA)
    choice = FUSIONS[native, pca]
    branch = CANDIDATE if native > 0 else LOWER
    output = []
    for row in rows:
        clean = {k: v for k, v in row.items() if k not in (CANDIDATE, LOWER, *FUSIONS.values())}
        # The shared evaluator subsequently multiplies all three raw scores by native.
        clean.update({METHOD: row[choice], CONTROL: row[branch], PCA: native * pca * row[PCA]})
        output.append(clean)
    return output, native, pca


def export_comparison(metrics, out):
    selected = metrics.loc[metrics.policy.eq("masked_q90") & metrics.condition.isin(archive.TARGET)].copy()
    selected["loss_percent"] = selected.condition.map(archive.TARGET)
    counts = selected.groupby(["method", "loss_percent"]).size()
    if len(counts) != 6 or not counts.eq(len(archive.MASKS)).all():
        raise ValueError("Missing paired masks for the proposed score or its two controls")
    means = selected.groupby(["loss_percent", "method"], as_index=False)[archive.METRICS].mean()
    means.to_csv(out / "z24_component_scores_30_50.csv", index=False)
    baseline = pd.read_csv(StringIO(archive.BASELINE_CSV))
    result = means.loc[means.method.eq(METHOD)]
    comparison = pd.concat([result, baseline], ignore_index=True)
    comparison = comparison[["loss_percent", "method", *archive.METRICS]].sort_values(
        ["loss_percent", "auc"], ascending=[True, False],
    )
    comparison.to_csv(out / "z24_comparison_30_50.csv", index=False)
    print(comparison.round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.z24_root / "metadata/records_manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU.")
    torch.set_num_threads(2)
    config = argparse.Namespace(
        z24_root=args.z24_root, seed=archive.SEED, epochs=5, adapter_epochs=8, batch_size=8,
        z24_windows=8, strength=.50, gain_weight=.25, replicates=archive.MASKS,
        layer_probe=False, segment_consensus=False, residual_whitening=True,
        train_log=[], reference_log=[],
    )
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows, masks, fits = protocol.run_z24(config, torch.device("cuda"), make_block=CLMMPCA)
    oriented, native_sign, pca_sign = orient_rows(rows)
    metrics = protocol.evaluate("Z24", oriented, masks, fits, out,
                                methods=(METHOD, CONTROL, PCA), share_native_direction=True)
    export_comparison(metrics, out)
    pd.DataFrame(config.train_log).to_csv(out / "adapter_losses.csv", index=False)
    (out / "protocol.json").write_text(json.dumps(dict(
        dataset="Z24", seed=archive.SEED, points=archive.POINTS, mask_ids=list(archive.MASKS),
        retained_healthy_variance=VARIANCE, pca_weight=WEIGHT, native_sign=native_sign,
        pca_sign=pca_sign, direction_source="labeled clean validation records, separately by score",
        baseline_source="time-sere-45451a (18), seed 20270905, mask_matched",
    ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
