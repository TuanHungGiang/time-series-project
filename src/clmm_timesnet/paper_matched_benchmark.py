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
from .early_stop_baselines import BestEpoch, EarlyStopBaselineBlock
from .hellbridge_spectral_kaggle import SpectralGainAudit
from .mask_pair_block import RATES, native_score_direction
from .matched_baselines_kaggle import BATCH_SIZE, EPOCHS, MODELS, NATIVE, Z24_WINDOWS
from .whitening_two_bridges_kaggle import INPUT, LENGTH, MASKS, Z24_INPUT, Z24WhiteningAudit
from .clmm_band_whitening import write_table

PAPER = "clmm_paper"
PAPER_SCORE = "clmm_whitened_residual"
LOWER = f"{PAPER_SCORE}_lower_raw"
ADAPTER_EPOCHS = 8
BASELINES = tuple(model for model in MODELS if model != "lstm_ae")


def adapter_monitor(reference, args, group, device, log, best):
    values = torch.as_tensor(reference, device=device)
    order = stable_rng(group, "paper-adapter-healthy-validation", 0).permutation(values.shape[1])
    masks = {rate: torch.as_tensor(sensor_mask(values.shape[1], rate, order), device=device)
             for rate in RATES}
    training_losses = {}

    @torch.no_grad()
    def measure(audit, row):
        rate = row["rate"]
        training_losses[rate] = row["observed_mse"]
        if best is not None and rate != RATES[-1]:
            return
        # Early stopping compares all reference masks at the same end-of-epoch weights.
        rates = RATES if best is not None else (rate,)
        was_training = audit.adapter.training
        audit.adapter.eval()
        valid = []
        try:
            for loss_rate in rates:
                errors = [audit.error(chunk, masks[loss_rate], enabled=True)[0]
                          for chunk in values.split(args.batch_size)]
                val = torch.cat(errors).mean().item()
                if not np.isfinite(val):
                    raise ValueError(f"Invalid adapter reference loss for {args.dataset}/{group}")
                valid.append(val)
                log.append(dict(dataset=args.dataset, group=group, seed=args.seed, model=PAPER,
                                epoch=row["epoch"], loss_rate=loss_rate, train_loss=training_losses[loss_rate],
                                val_loss=val, reference_windows=len(values), objective="observed-channel MSE"))
        finally:
            audit.adapter.train(was_training)
        return best is not None and best.update(row["epoch"], np.mean(valid), audit.adapter)
    return measure


class RestoreAdapter:
    def fit(self, raw, seed, args, group):
        super().fit(raw, seed, args, group)
        if args.adapter_best is not None:
            args.adapter_best.finish(self.adapter, args.checkpoint_log, args, group, PAPER,
                                     "adapter", args.adapter_epochs)
            self.adapter.requires_grad_(False)


class Z24PaperAudit(RestoreAdapter, Z24WhiteningAudit):
    pass


class HellBridgePaperAudit(RestoreAdapter, SpectralGainAudit):
    pass


class PaperTimesNet(EarlyStopBaselineBlock):
    def __init__(self, fit, ref, seed, args, device, group, source, *, adapter_log,
                 patience=None, adapter_epochs=ADAPTER_EPOCHS, checkpoint_log=None):
        super().__init__(fit, ref, seed, args, device, group, source,
                         patience=patience, checkpoint_log=checkpoint_log)
        best = BestEpoch(patience) if patience is not None else None
        config = argparse.Namespace(
            **vars(args), adapter_epochs=adapter_epochs, strength=.50, gain_weight=.25,
            train_log=[], reference_log=[], residual_whitening=True,
            segment_consensus=args.dataset == "HellBridge", adapter_best=best, checkpoint_log=checkpoint_log,
            adapter_epoch_callback=adapter_monitor(self.scaler.transform(ref), args, group, device, adapter_log, best),
        )
        if args.dataset == "Z24":
            self.audit = Z24PaperAudit(fit, ref, seed, config, device, group, detector=self.detector)
            self.columns = (NATIVE, PAPER, LOWER)
            wanted = (NATIVE, PAPER_SCORE, LOWER)
        else:
            self.audit = HellBridgePaperAudit(fit, ref, seed, config, device, group, detector=self.detector)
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
    parser.add_argument("--max-epochs", type=int, default=EPOCHS)
    parser.add_argument("--adapter-max-epochs", type=int, default=ADAPTER_EPOCHS)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--train-batch-size", type=int, default=BATCH_SIZE)
    cli = parser.parse_args()
    if min(cli.max_epochs, cli.adapter_max_epochs, cli.train_batch_size, cli.patience or 1) < 1 or cli.patience == 0:
        parser.error("Epoch limits, patience and train batch size must be positive.")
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
    config = dict(window=LENGTH, batch_size=BATCH_SIZE, epochs=cli.max_epochs, adapter_epochs=cli.adapter_max_epochs,
                  z24_windows=Z24_WINDOWS, models=[*BASELINES, PAPER], seeds=SEEDS[:3],
                  pca_seeds=SEEDS[:1], masks=MASKS, z24_root=str(cli.z24_root),
                  hell_h5=str(cli.hell_h5), baseline_commit=BASELINE_COMMIT,
                  calibration="Z24 healthy Q90, HellBridge healthy rank at nominal FPR 5%",
                  z24_direction="per baseline clean labelled validation; CLMM shares native TimesNet sign")
    if cli.patience is not None:
        config.update(patience=cli.patience, checkpoint_selection="lowest healthy reference loss",
                      adapter_selection="mean healthy reference observed-channel MSE over the three mask rates")
    if cli.train_batch_size != BATCH_SIZE:
        config.update(train_batch_size=cli.train_batch_size, evaluation_batch_size=BATCH_SIZE,
                      scatterad_train_batch_size=1, tranad_train_microbatch_size=1)
    protocol = cli.out / "protocol.json"
    resolved = json.dumps(config, indent=2)
    if protocol.is_file() and protocol.read_text(encoding="utf-8") != resolved:
        raise ValueError(f"Conflicting protocol in {cli.out}")
    protocol.write_text(resolved, encoding="utf-8")

    metrics, losses, adapter_losses, checkpoints = [], [], [], []
    for seed in SEEDS[:3]:
        for model in BASELINES:
            if model == PCA and seed != SEEDS[0]:
                continue
            for dataset in DATASETS:
                folder = cli.out / f"seed_{seed}" / dataset / model
                saved, loss = folder / "complete.csv", folder / "epoch_losses.csv"
                adapter_csv = folder / "adapter_losses.csv"
                checkpoint_csv = folder / "checkpoints.csv"
                needs_checkpoint = cli.patience is not None and model != PCA
                complete = (
                    saved.is_file() and loss.is_file() and (model != NATIVE or adapter_csv.is_file())
                    and (not needs_checkpoint or checkpoint_csv.is_file())
                )
                if complete:
                    print(f"REUSE {dataset} {seed} {model}", flush=True)
                    table = pd.read_csv(saved)
                else:
                    print(f"RUN {dataset} {seed} {model}", flush=True)
                    folder.mkdir(parents=True, exist_ok=True)
                    best_rows = LossRows(checkpoint_csv) if needs_checkpoint else None
                    options = dict(patience=cli.patience, checkpoint_log=best_rows)
                    settings = dict(baseline_factory=partial(EarlyStopBaselineBlock, **options),
                                    epochs=cli.max_epochs, train_batch_size=cli.train_batch_size)
                    if model == NATIVE:
                        settings.update(timesnet_factory=partial(PaperTimesNet, adapter_log=LossRows(adapter_csv),
                                                                 adapter_epochs=cli.adapter_max_epochs, **options),
                                        timesnet_methods=(NATIVE, PAPER), orient_rows=choose_paper_tail)
                    table = run_job(cli, dataset, model, seed, folder, source, device, **settings)
                    write_table(table, saved)
                metrics.append(table)
                losses.append(pd.read_csv(loss))
                if model == NATIVE:
                    adapter_losses.append(pd.read_csv(adapter_csv))
                    write_table(pd.concat(adapter_losses, ignore_index=True), cli.out / "adapter_losses_all.csv")
                if needs_checkpoint:
                    checkpoints.append(pd.read_csv(checkpoint_csv))
                    write_table(pd.concat(checkpoints, ignore_index=True), cli.out / "checkpoints_all.csv")
                report(metrics, losses, cli.out)
    compare(cli.out)
    print(f"CLMM_PAPER_MATCHED_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
