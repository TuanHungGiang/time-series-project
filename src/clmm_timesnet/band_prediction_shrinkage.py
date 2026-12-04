"""Evaluate healthy-fitted spectral reconstruction shrinkage on the two bridges."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .band_baseline_benchmark import CLMM, NATIVE, report, run_job
from .clmm_band_whitening import (
    BANDS, CONDITIONS, DATASETS, MASKS, SEEDS, BandWhiteningBlock, write_table,
)
from .hellbridge_spectral_kaggle import healthy_scale
from .matched_baselines_kaggle import BATCH_SIZE, EPOCHS, Z24_WINDOWS, BaselineBlock
from .whitening_two_bridges_kaggle import INPUT, LENGTH, Z24_INPUT

CANDIDATE = "clmm_shrinkage"
METHODS = (NATIVE, CLMM, CANDIDATE)
# Mean ROC-AUC transcribed from the matched three-seed notebook (60).
TARGETS = {
    "Z24": (("TranAD", .8973), ("TranAD", .8900), ("LSTM-AE", .8648), ("LSTM-AE", .8825)),
    "HellBridge": (("TimesNet", .8193), ("TimesNet", .8151), ("TimesNet", .7974), ("TimesNet", .7491)),
}


def prediction_weight(signal, prediction):
    """Constrained healthy least-squares coefficient, shrunk by positive squared alignment."""
    reduce = (0, 1, 2)
    power_signal = signal.abs().square().mean(reduce)
    power_prediction = prediction.abs().square().mean(reduce)
    alignment = (signal * prediction.conj()).real.mean(reduce).clamp_min(0)
    alpha = (alignment / power_prediction.clamp_min(1e-8)).clamp(max=1)
    reliability = (alignment.square() / (power_signal * power_prediction).clamp_min(1e-16)).clamp(max=1)
    return alpha * reliability


class ShrinkageBandWhitening(BandWhiteningBlock):
    def spectra(self, observed, error, mask):
        signal = self.bands.coefficients(observed[:, mask])
        return signal, [s - e for s, e in zip(signal, error, strict=True)]

    @staticmethod
    def adjusted(signal, prediction, weights):
        return [s - alpha * p for s, p, alpha in zip(signal, prediction, weights, strict=True)]

    def fit_references(self, kept, mask):
        key = tuple(kept)
        if key not in self.references:
            fit_error = self.bands.coefficients(self.residuals(self.fit, mask))
            ref_error = self.bands.coefficients(self.residuals(self.reference, mask))
            old_metric = self.bands.fit_coefficients(fit_error)
            old_energy = self.bands.coefficient_energy(ref_error, old_metric)[:, 1].cpu().numpy()
            old_center, old_scale = healthy_scale(old_energy)
            fit_signal, fit_prediction = self.spectra(self.fit, fit_error, mask)
            weights = [prediction_weight(s, p) for s, p in zip(fit_signal, fit_prediction, strict=True)]
            new_metric = self.bands.fit_coefficients(self.adjusted(fit_signal, fit_prediction, weights))
            ref_adjusted = self.adjusted(*self.spectra(self.reference, ref_error, mask), weights)
            new_energy = self.bands.coefficient_energy(ref_adjusted, new_metric)[:, 1].cpu().numpy()
            self.references[key] = old_metric, old_center, old_scale, weights, new_metric, *healthy_scale(new_energy)
        return self.references[key]

    @torch.no_grad()
    def scores(self, data, kept):
        mask = torch.as_tensor(kept, device=self.device, dtype=torch.bool)
        old_metric, old_center, old_scale, weights, new_metric, new_center, new_scale = self.fit_references(kept, mask)
        values = torch.as_tensor(data, device=self.device)
        residual = self.residuals(values, mask)
        native = np.log1p(residual.square().mean((1, 2)).cpu().numpy().astype(np.float64))
        native = (native - self.detector.reference_center) / self.detector.reference_scale
        error = self.bands.coefficients(residual)
        old = self.bands.coefficient_energy(error, old_metric)[:, 1].cpu().numpy()
        adjusted = self.adjusted(*self.spectra(values, error, mask), weights)
        score = self.bands.coefficient_energy(adjusted, new_metric)[:, 1].cpu().numpy()
        old = (old.astype(np.float64) - old_center) / old_scale
        return np.column_stack((native, old, (score - new_center) / new_scale))


class SharedShrinkageTimesNet(BaselineBlock):
    def __init__(self, fit, ref, seed, args, device, group, source):
        super().__init__(fit, ref, seed, args, device, group, source)
        self.band = ShrinkageBandWhitening(fit, ref, seed, args, device, group, detector=self.detector)
        self.columns = METHODS

    def scores(self, data, kept):
        return self.band.scores(data, kept)


def compare_targets(out):
    summary = pd.read_csv(out / "summary_mean_sd.csv")
    table = summary.pivot(index=["dataset", "condition"], columns="method",
                          values=["auc_mean", "recall_low_fpr_mean", "fpr_mean"])
    table.columns = [f"{metric}__{method}" for metric, method in table.columns]
    targets = pd.DataFrame(
        (dict(dataset=dataset, condition=condition, best_baseline=method, baseline_auc=auc)
         for dataset, values in TARGETS.items()
         for condition, (method, auc) in zip(CONDITIONS, values, strict=True))
    )
    table = targets.merge(table.reset_index(), on=["dataset", "condition"], validate="one_to_one")
    table["delta_vs_baseline"] = table[f"auc_mean__{CANDIDATE}"] - table["baseline_auc"]
    table["delta_vs_old_clmm"] = table[f"auc_mean__{CANDIDATE}"] - table[f"auc_mean__{CLMM}"]
    table["delta_diagnostic_recall_vs_old_clmm"] = (
        table[f"recall_low_fpr_mean__{CANDIDATE}"] - table[f"recall_low_fpr_mean__{CLMM}"])
    table["above_all_auc_refs"] = (
        table.delta_vs_baseline.gt(0) & table.delta_vs_old_clmm.gt(0) &
        table[f"auc_mean__{CANDIDATE}"].gt(table[f"auc_mean__{NATIVE}"]))
    write_table(table, out / "target_comparison.csv")
    per_seed = pd.read_csv(out / "per_seed_metrics.csv")
    paired = per_seed.pivot(index=["dataset", "condition", "seed"], columns="method", values="auc")
    paired["delta_vs_old_clmm"] = paired[CANDIDATE] - paired[CLMM]
    paired["delta_vs_timesnet"] = paired[CANDIDATE] - paired[NATIVE]
    write_table(paired.reset_index(), out / "paired_auc_by_seed.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, default=Z24_INPUT)
    parser.add_argument("--hell-h5", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args()
    for path in (cli.z24_root / "metadata/records_manifest.csv", cli.hell_h5):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU.")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    cli.out.mkdir(parents=True, exist_ok=True)
    config = dict(window=LENGTH, epochs=EPOCHS, batch_size=BATCH_SIZE, z24_windows=Z24_WINDOWS,
                  seeds=SEEDS[:3], bands=BANDS, masks=MASKS, methods=METHODS,
                  z24_root=str(cli.z24_root), hell_h5=str(cli.hell_h5))
    protocol = cli.out / "protocol.json"
    resolved = json.dumps(config, indent=2)
    if protocol.is_file() and protocol.read_text(encoding="utf-8") != resolved:
        raise ValueError(f"Conflicting protocol in {cli.out}")
    protocol.write_text(resolved, encoding="utf-8")
    results, losses = [], []
    for seed in SEEDS[:3]:
        for dataset in DATASETS:
            folder = cli.out / f"seed_{seed}" / dataset
            saved, loss = folder / "complete.csv", folder / "epoch_losses.csv"
            if saved.is_file() and loss.is_file():
                print(f"REUSE {dataset} {seed}", flush=True)
                scores = pd.read_csv(saved)
            else:
                print(f"RUN {dataset} seed={seed}", flush=True)
                folder.mkdir(parents=True, exist_ok=True)
                scores = run_job(cli, dataset, NATIVE, seed, folder, None, device,
                                 timesnet_factory=SharedShrinkageTimesNet, timesnet_methods=METHODS)
                write_table(scores, saved)
            results.append(scores)
            losses.append(pd.read_csv(loss))
            report(results, losses, cli.out)
    compare_targets(cli.out)
    print(f"CLMM_SHRINKAGE_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
