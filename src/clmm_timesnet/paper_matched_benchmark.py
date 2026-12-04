"""Compare the manuscript CLMM-Net with six matched baselines at 1,024 points."""

import argparse
from functools import partial
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from .band_baseline_benchmark import BASELINE_COMMIT, PCA, LossRows, report, run_job
from .clmm_head_split import DATASETS, SEEDS
from .data.masking import sensor_mask, stable_rng
from .hellbridge_spectral_kaggle import SpectralGainAudit
from .mask_pair_block import RATES, native_score_direction
from .matched_baselines_kaggle import BATCH_SIZE, EPOCHS, MODELS, NATIVE, Z24_WINDOWS, BaselineBlock
from .whitening_two_bridges_kaggle import INPUT, LENGTH, MASKS, Z24_INPUT, Z24WhiteningAudit
from .clmm_band_whitening import write_table

PAPER = "clmm_paper"
PAPER_SCORE = "clmm_whitened_residual"
LOWER = f"{PAPER_SCORE}_lower_raw"
ADAPTER_EPOCHS = 8
BASELINES = tuple(model for model in MODELS if model != "lstm_ae")


def adapter_monitor(reference, args, group, device, log):
    values = torch.as_tensor(reference, device=device)
    order = stable_rng(group, "paper-adapter-healthy-validation", 0).permutation(values.shape[1])
    masks = {rate: torch.as_tensor(sensor_mask(values.shape[1], rate, order), device=device)
             for rate in RATES}

    @torch.no_grad()
    def measure(audit, row):
        was_training = audit.adapter.training
        audit.adapter.eval()
        try:
            errors = [audit.error(chunk, masks[row["rate"]], enabled=True)[0]
                      for chunk in values.split(args.batch_size)]
            val = torch.cat(errors).mean().item()
        finally:
            audit.adapter.train(was_training)
        if not np.isfinite(val):
            raise ValueError(f"Invalid adapter reference loss for {args.dataset}/{group}")
        log.append(dict(dataset=args.dataset, group=group, seed=args.seed, model=PAPER,
                        epoch=row["epoch"], loss_rate=row["rate"], train_loss=row["observed_mse"],
                        val_loss=val, reference_windows=len(values), objective="observed-channel MSE"))
    return measure


class PaperTimesNet(BaselineBlock):
    def __init__(self, fit, ref, seed, args, device, group, source, *, adapter_log):
        super().__init__(fit, ref, seed, args, device, group, source)
        config = argparse.Namespace(
            **vars(args), adapter_epochs=ADAPTER_EPOCHS, strength=.50, gain_weight=.25,
            train_log=[], reference_log=[], residual_whitening=True,
            segment_consensus=args.dataset == "HellBridge",
            adapter_epoch_callback=adapter_monitor(self.scaler.transform(ref), args, group, device, adapter_log),
        )
        if args.dataset == "Z24":
            self.audit = Z24WhiteningAudit(fit, ref, seed, config, device, group, detector=self.detector)
            self.columns = (NATIVE, PAPER, LOWER)
            wanted = (NATIVE, PAPER_SCORE, LOWER)
        else:
            self.audit = SpectralGainAudit(fit, ref, seed, config, device, group, detector=self.detector)
            self.columns = (NATIVE, PAPER)
            wanted = (NATIVE, PAPER_SCORE)
        self.indices = [self.audit.columns.index(name) for name in wanted]

    def scores(self, data, kept):
        return self.audit.scores(data, kept)[:, self.indices]


def choose_paper_tail(dataset, rows):
    if dataset == "Z24":
        sign = native_score_direction(dataset, pd.DataFrame(rows), baseline_method=NATIVE)
        # The legacy runner pools the lower-tail variant at window level before
        # flipping the sign. This leaves the error-change bonus positive.
        for row in rows:
            lower = row.pop(LOWER)
            if sign == -1:
                row[PAPER] = lower


def compare(out):
    keys = ["dataset", "condition", "seed"]
    per_seed = pd.read_csv(out / "per_seed_metrics.csv")
    paired = per_seed.loc[per_seed.method.isin((NATIVE, PAPER))]
    paired = paired.pivot(index=keys, columns="method", values="auc")
    paired["delta_vs_timesnet"] = paired[PAPER] - paired[NATIVE]
    write_table(paired.reset_index(), out / "paired_auc_vs_timesnet.csv")
    summary = pd.read_csv(out / "summary_mean_sd.csv")
    group = ["dataset", "condition"]
    best = summary.loc[summary.method.ne(PAPER)].sort_values("auc_mean", ascending=False)
    best = best.drop_duplicates(group)[group + ["method", "auc_mean"]]
    best = best.rename(columns={"method": "best_baseline", "auc_mean": "best_baseline_auc"})
    comparison = summary.loc[summary.method.eq(PAPER)].merge(best, on=group, validate="one_to_one")
    comparison["delta_vs_best_baseline"] = comparison.auc_mean - comparison.best_baseline_auc
    write_table(comparison, out / "best_baseline_comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, default=Z24_INPUT)
    parser.add_argument("--hell-h5", type=Path, default=INPUT)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args()
    for path in (cli.z24_root / "metadata/records_manifest.csv", cli.hell_h5,
                 cli.baseline_dir / "run_hellbridge_source_baselines.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU.")
    torch.set_num_threads(2)
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    device = torch.device("cuda")
    cli.out.mkdir(parents=True, exist_ok=True)
    config = dict(window=LENGTH, batch_size=BATCH_SIZE, epochs=EPOCHS, adapter_epochs=ADAPTER_EPOCHS,
                  z24_windows=Z24_WINDOWS, models=[*BASELINES, PAPER], seeds=SEEDS[:3],
                  pca_seeds=SEEDS[:1], masks=MASKS, z24_root=str(cli.z24_root),
                  hell_h5=str(cli.hell_h5), baseline_commit=BASELINE_COMMIT,
                  calibration="Z24 healthy Q90, HellBridge healthy rank at nominal FPR 5%",
                  z24_direction="per baseline clean labelled validation; CLMM shares native TimesNet sign")
    protocol = cli.out / "protocol.json"
    resolved = json.dumps(config, indent=2)
    if protocol.is_file() and protocol.read_text(encoding="utf-8") != resolved:
        raise ValueError(f"Conflicting protocol in {cli.out}")
    protocol.write_text(resolved, encoding="utf-8")

    metrics, losses, adapter_losses = [], [], []
    for seed in SEEDS[:3]:
        for model in BASELINES:
            if model == PCA and seed != SEEDS[0]:
                continue
            for dataset in DATASETS:
                folder = cli.out / f"seed_{seed}" / dataset / model
                saved, loss = folder / "complete.csv", folder / "epoch_losses.csv"
                adapter_csv = folder / "adapter_losses.csv"
                complete = saved.is_file() and loss.is_file() and (model != NATIVE or adapter_csv.is_file())
                if complete:
                    print(f"REUSE {dataset} {seed} {model}", flush=True)
                    table = pd.read_csv(saved)
                else:
                    print(f"RUN {dataset} {seed} {model}", flush=True)
                    folder.mkdir(parents=True, exist_ok=True)
                    settings = {}
                    if model == NATIVE:
                        settings = dict(timesnet_factory=partial(PaperTimesNet, adapter_log=LossRows(adapter_csv)),
                                        timesnet_methods=(NATIVE, PAPER), orient_rows=choose_paper_tail)
                    table = run_job(cli, dataset, model, seed, folder, source, device, **settings)
                    write_table(table, saved)
                metrics.append(table)
                losses.append(pd.read_csv(loss))
                if model == NATIVE:
                    adapter_losses.append(pd.read_csv(adapter_csv))
                    write_table(pd.concat(adapter_losses, ignore_index=True), cli.out / "adapter_losses_all.csv")
                report(metrics, losses, cli.out)
    compare(cli.out)
    print(f"CLMM_PAPER_MATCHED_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
