"""Paired five-epoch and longer-budget comparison under the manuscript protocol."""

import argparse
from copy import deepcopy
from csv import DictWriter
import importlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

from .baseline_validation import log_epoch, validation_callback
from .clmm_band_whitening import BandWhiteningBlock
from .clmm_head_split import CONDITIONS, DATASETS, SEEDS
from .data.hellbridge import Normalizer
from .data.masking import sensor_mask, stable_rng
from .hellbridge_spectral_kaggle import SpectralGainAudit, calibration_report
from .mask_pair_block import RATES, evaluate, native_score_direction, run_hellbridge, run_z24
from .matched_baselines_kaggle import BATCH_SIZE, MODELS, NATIVE, fit_tranad, native_scores
from .models.backbone import fit_timesnet, seed_everything
from .targeted_checkpoints import Scorer, fit_scorer
from .timesnet_native_1024 import Detector
from .whitening_two_bridges_kaggle import INPUT, LENGTH, MASKS, Z24_INPUT

SHORT_EPOCHS, PATIENCE = 5, 10
SHORT, LONG = "epoch_05", "best_05_plus"
BUDGETS = (SHORT, LONG)
PCA = "pca_spe"
PAPER = "clmm_paper"
BAND = "clmm_band_whitened"
TIMESNET_HEADS = (NATIVE, PAPER, BAND)
METRICS = ("auc", "ap", "ba", "recall", "fpr", "precision", "f1", "recall_low_fpr")


class LossTrace(list):
    """Flush each observed loss to a job-local CSV while training runs."""
    def __init__(self, path):
        super().__init__()
        self.path = path
        path.write_text("", encoding="utf-8")

    def append(self, row):
        with self.path.open("a", newline="", encoding="utf-8") as stream:
            writer = DictWriter(stream, fieldnames=list(row))
            if not self:
                writer.writeheader()
            writer.writerow(row)
        super().append(row)


def monitor_adapter(reference, device, args, group, budget, backbone_epoch):
    values = torch.as_tensor(reference, device=device)
    order = stable_rng(group, "epoch-budget-adapter-validation", 0).permutation(values.shape[1])
    masks = {rate: torch.as_tensor(sensor_mask(values.shape[1], rate, order), device=device)
             for rate in RATES}

    @torch.no_grad()
    def measure(audit, row):
        was_training = audit.adapter.training
        audit.adapter.eval()
        try:
            errors = [audit.error(batch, masks[row["rate"]], enabled=True)[0]
                      for batch in values.split(BATCH_SIZE)]
            validation = torch.cat(errors).mean().item()
        finally:
            audit.adapter.train(was_training)
        if not np.isfinite(validation):
            raise ValueError(f"Invalid adapter validation loss for {args.dataset}/{group}")
        args.adapter_losses.append(dict(
            **row, dataset=args.dataset, seed=args.seed, budget=budget, backbone_epoch=backbone_epoch,
            train_loss=row["observed_mse"], val_loss=validation, reference_windows=len(values),
            objective="observed-channel MSE",
        ))
    return measure


class StopForValidation(Exception):
    pass


class Snapshot:
    """Save epoch five and the best subsequent healthy-reference checkpoint."""

    def __init__(self, validate, losses):
        self.validate, self.losses = validate, losses
        self.first = self.best = self.network = self.edges = None
        self.best_loss = float("inf")
        self.best_epoch = self.epochs_run = 0

    def __call__(self, epoch, loss, network, edges=None, transform=None):
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            self.validate(epoch, loss, network, edges=edges, transform=transform)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        self.network, self.edges = network, edges
        self.epochs_run = epoch
        validation = self.losses[-1]["val_loss"]
        if epoch >= SHORT_EPOCHS and validation < self.best_loss:
            self.best = {name: tensor.detach().cpu().clone() for name, tensor in network.state_dict().items()}
            self.best_epoch, self.best_loss = epoch, validation
            if epoch == SHORT_EPOCHS:
                self.first = self.best
        if self.best_epoch and epoch - self.best_epoch >= PATIENCE:
            raise StopForValidation

    def models(self):
        if self.first is None or self.best is None:
            raise RuntimeError("Epoch-five and best snapshots were not recorded.")
        best_model = self.network
        best_model.load_state_dict(self.best)
        best_model.eval()
        if self.best_epoch == SHORT_EPOCHS:
            return best_model, best_model
        first_model = deepcopy(best_model)
        first_model.load_state_dict(self.first)
        return first_model, best_model


def score_name(method, budget):
    return f"{method}__{budget}"


def plan(model):
    if model == PCA:
        return {score_name(PCA, "deterministic"): (PCA, "deterministic")}
    methods = TIMESNET_HEADS if model == NATIVE else (model,)
    return {score_name(method, budget): (method, budget) for budget in BUDGETS for method in methods}


class EpochBlock:
    def __init__(self, fit, ref, group_seed, args, device, group, source):
        self.name = args.model
        self.columns = tuple(plan(self.name))
        self.normalizer = Normalizer.fit(fit)
        xfit, xref = self.normalizer.transform(fit), self.normalizer.transform(ref)
        seed_everything(group_seed)
        if self.name == PCA:
            scorer = fit_scorer(source, PCA, xfit, 1, BATCH_SIZE, device)
            self.scorers = (self.calibrated(scorer, xref),)
            log_epoch(args.losses, args.dataset, group, args.seed, PCA, 0,
                      scorer(xfit).mean(), scorer(xref).mean(), len(xref), "MSE")
            return

        curve = validation_callback(args.losses, args.dataset, group, args.seed, args.model,
                                    xref, BATCH_SIZE, device, source)
        snap = Snapshot(curve, args.losses)
        try:
            if self.name == NATIVE:
                fit_timesnet(xfit, args.max_epochs, BATCH_SIZE, device, epoch_callback=snap)
            elif self.name == "tranad":
                fit_tranad(source, xfit, args.max_epochs, BATCH_SIZE, device, epoch_callback=snap)
            else:
                fit_scorer(source, self.name, xfit, args.max_epochs, BATCH_SIZE, device, epoch_callback=snap)
        except StopForValidation:
            pass
        short, long = snap.models()
        args.checkpoints.append(dict(dataset=args.dataset, group=group, seed=args.seed, model=self.name,
                                     group_seed=group_seed, best_epoch=snap.best_epoch,
                                     epochs_run=snap.epochs_run, best_healthy_loss=snap.best_loss))
        print(f"  checkpoint epoch_05=5 best_05_plus={snap.best_epoch} ran={snap.epochs_run}", flush=True)

        if self.name == NATIVE:
            self.timesnet = []
            for model in (short, long):
                if model is short and self.timesnet:
                    self.timesnet.append(self.timesnet[0])
                    continue
                det = Detector(fit, ref, group_seed, args, device, model=model)
                audit_args = argparse.Namespace(**vars(args))
                audit_args.train_log = []
                budget = LONG if self.timesnet else SHORT
                epoch = snap.best_epoch if budget == LONG else SHORT_EPOCHS
                audit_args.adapter_epoch_callback = monitor_adapter(xref, device, args, group, budget, epoch)
                classic = SpectralGainAudit(fit, ref, group_seed, audit_args, device, group, detector=det)
                band = BandWhiteningBlock(fit, ref, group_seed, args, device, group, detector=det)
                self.timesnet.append((classic, band))
            return

        scaler = None
        if self.name == "tranad":
            minmax = source.FitMinMax(xfit)
            scaler = (minmax.low, minmax.high)
        size = 1 if self.name == "tranad" else BATCH_SIZE
        self.scorers = tuple(self.calibrated(Scorer(source, self.name, model, size, device, scaler, snap.edges), xref)
                             for model in (short, long))

    @staticmethod
    def calibrated(scorer, xref):
        scores = native_scores(scorer, xref)
        center = np.median(scores)
        scale = max(1.4826 * np.median(np.abs(scores - center)), 0.25 * scores.std(), 1e-4)
        return scorer, center, scale

    def prepare(self, raw):
        return (self.normalizer.transform(raw),)

    def scores(self, data, kept):
        if self.name != NATIVE:
            masked = np.where(kept[None, :, None], data, np.float32(0.0))
            return np.column_stack([(native_scores(model, masked) - center) / scale
                                    for model, center, scale in self.scorers])

        output, bonuses = [], []
        reused = {}
        for classic, band in self.timesnet:
            key = id(classic)
            if key not in reused:
                old = classic.scores(data, kept)
                new = band.scores(data, kept)
                idx = tuple(classic.columns).index
                bonus = old[:, idx("clmm_gain_old")] - old[:, idx("adapter_mse")]
                reused[key] = (new[:, 0], old[:, idx("clmm_whitened_residual")], new[:, 3]), bonus
            triple, bonus = reused[key]
            output.extend(triple)
            bonuses.append(bonus)
        return np.column_stack((*output, *bonuses))


class TimesNetEpochBlock(EpochBlock):
    columns_for_bonus = tuple(f"bonus__{budget}" for budget in BUDGETS)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.columns += self.columns_for_bonus


def write_table(table, path):
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(path)


def run_job(cli, dataset, model, seed, out, source, device):
    args = argparse.Namespace(dataset=dataset, seed=seed, model=model, max_epochs=cli.max_epochs,
                              epochs=SHORT_EPOCHS, batch_size=BATCH_SIZE, z24_windows=8, layer_probe=False,
                              adapter_epochs=8, strength=.50, gain_weight=.25, replicates=MASKS,
                              losses=LossTrace(out / "epoch_losses_live.csv"), checkpoints=[],
                              adapter_losses=LossTrace(out / "adapter_losses_live.csv") if model == NATIVE else [],
                              reference_log=[],
                              residual_whitening=True, segment_consensus=dataset == "HellBridge",
                              z24_root=cli.z24_root, hell_h5=cli.hell_h5)
    block = TimesNetEpochBlock if model == NATIVE else EpochBlock

    def make_block(fit, ref, group_seed, opts, accelerator, group):
        return block(fit, ref, group_seed, opts, accelerator, group, source)

    if dataset == "Z24":
        rows, masks, fits = run_z24(args, device, make_block)
    else:
        rows, masks, fits = run_hellbridge(args, device, out, make_block)

    keys = plan(model)
    reference = next(iter(keys))
    sign = native_score_direction(dataset, pd.DataFrame(rows), baseline_method=reference)
    if sign < 0:
        for row in rows:
            for token, (name, budget) in keys.items():
                if token != reference:
                    bonus = 2 * row[f"bonus__{budget}"] if name == PAPER else 0.0
                    row[token] = bonus - row[token]

    scored = evaluate(dataset, rows, masks, fits, out, methods=tuple(keys), baseline_method=reference)
    if dataset == "Z24":
        metrics = scored.loc[scored.policy.eq("masked_q90")]
    else:
        alarms, states = calibration_report(out / "scores.csv.gz", tuple(keys))
        write_table(alarms, out / "alarms_calibration_by_mask.csv")
        write_table(states, out / "alarms_by_state.csv")
        metrics = alarms.loc[alarms.policy.eq("same_mask_calibration") & alarms.alpha.eq(.05)]
        metrics = metrics.rename(columns={"recall_at_fpr_05": "recall_low_fpr"})

    result = metrics.groupby(["condition", "method"], as_index=False)[list(METRICS)].mean()
    result[["method", "budget"]] = result.method.str.rsplit("__", n=1, expand=True)
    for filename, entries in (("epoch_losses.csv", args.losses), ("checkpoints.csv", args.checkpoints),
                               ("adapter_losses.csv", args.adapter_losses)):
        if entries:
            write_table(pd.DataFrame(entries), out / filename)
    return result.assign(dataset=dataset, seed=seed, score_sign=sign)


def report(results, out):
    csv = pd.concat(results, ignore_index=True)
    by = ["dataset", "method", "condition", "budget"]
    if csv.duplicated([*by, "seed"]).any():
        raise ValueError("Duplicate seed results")
    write_table(csv, out / "per_seed.csv")
    grouped = csv.groupby(by)
    summary = grouped[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.join(grouped.seed.nunique().rename("seeds")).reset_index()
    write_table(summary, out / "summary_mean_sd.csv")
    trained = csv.loc[csv.budget.isin(BUDGETS)]
    if not trained.empty:
        pairs = trained.pivot(index=["dataset", "method", "condition", "seed"], columns="budget", values=list(METRICS))
        change = pairs.xs(LONG, level="budget", axis=1) - pairs.xs(SHORT, level="budget", axis=1)
        write_table(change.add_prefix("delta_").reset_index(), out / "paired_long_minus_5.csv")


def collect_losses(out):
    """Write portable loss histories for complete and interrupted Kaggle jobs."""
    sources = {
        "epoch_losses.csv": ("epoch_losses_all.csv", "epoch_losses_live.csv"),
        "adapter_losses.csv": ("adapter_losses_all.csv", "adapter_losses_live.csv"),
        "checkpoints.csv": ("checkpoints_all.csv", None),
    }
    folders = sorted(folder for folder in out.glob("seed_*/*/*") if folder.is_dir())
    tables = {}
    for original, (target, live) in sources.items():
        chunks = []
        for job in folders:
            complete = (job / "complete.csv").is_file()
            names = [original]
            if live is not None:
                names = [original, live] if complete else [live, original]
            paths = (job / name for name in names)
            path = next((p for p in paths if p.is_file() and p.stat().st_size > 0), None)
            if path is not None:
                chunks.append(pd.read_csv(path).assign(job_complete=complete))
        if chunks:
            table = pd.concat(chunks, ignore_index=True)
            if original == "adapter_losses.csv":
                table["train_loss"] = (table["train_loss"].fillna(table["observed_mse"])
                                       if "train_loss" in table else table["observed_mse"])
                if "val_loss" not in table:
                    table["val_loss"] = np.nan
            tables[target] = table
    if not tables:
        raise FileNotFoundError(f"No saved loss or checkpoint files under {out}")
    folder = out / "loss_reports"
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        write_table(table, folder / name)
    return folder


def validate_job(table, dataset, model, seed):
    expected = {(c, m, b) for c in CONDITIONS for m, b in plan(model).values()}
    keys = set(table[["condition", "method", "budget"]].itertuples(index=False, name=None))
    if (keys != expected or len(table) != len(expected) or not table.dataset.eq(dataset).all()
            or not table.seed.eq(seed).all() or not np.isfinite(table[list(METRICS)]).all().all()):
        raise ValueError(f"Incomplete job: {dataset}/{seed}/{model}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, default=Z24_INPUT)
    parser.add_argument("--hell-h5", type=Path, default=INPUT)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--export-losses-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEEDS[0]])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    cli = parser.parse_args()
    if cli.export_losses_only:
        print(f"CLMM_LOSSES_READY {collect_losses(cli.out)}", flush=True)
        return
    if cli.baseline_dir is None:
        parser.error("--baseline-dir is required for training")
    if cli.max_epochs < SHORT_EPOCHS:
        parser.error("--max-epochs must be at least 5")
    if not set(cli.seeds) <= set(SEEDS[:3]) or len(set(cli.seeds)) != len(cli.seeds):
        parser.error(f"Choose unique seeds from {SEEDS[:3]}")
    if len(set(cli.models)) != len(cli.models):
        parser.error("--models must not contain duplicates")
    for path in (cli.z24_root / "metadata/records_manifest.csv", cli.hell_h5,
                 cli.baseline_dir / "run_hellbridge_source_baselines.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU.")
    torch.set_num_threads(2)
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    cli.out.mkdir(parents=True, exist_ok=True)
    provenance = dict(window=LENGTH, batch=BATCH_SIZE, masks=MASKS, max_epochs=cli.max_epochs,
                      short_epoch=SHORT_EPOCHS, patience=PATIENCE, calibration="Z24 Q90, HellBridge rank 5%",
                      z24_sign="each model's epoch-5 clean labeled validation; fixed across budgets",
                      z24_input=str(cli.z24_root), hell_input=str(cli.hell_h5),
                      baseline_source="09d81a4466668aa995d76446ae14c1d8e0c216bd")
    protocol = cli.out / "protocol.json"
    resolved = json.dumps(provenance, indent=2)
    if protocol.is_file() and protocol.read_text(encoding="utf-8") != resolved:
        raise ValueError(f"Conflicting configuration in {cli.out}. Choose a new output directory.")
    protocol.write_text(resolved, encoding="utf-8")
    results = []
    for seed in cli.seeds:
        for model in cli.models:
            if model == PCA and seed != cli.seeds[0]:
                continue
            for dataset in DATASETS:
                target = cli.out / f"seed_{seed}" / dataset / model
                saved = target / "complete.csv"
                if saved.is_file():
                    print(f"REUSE {dataset} {model} {seed}", flush=True)
                    rows = pd.read_csv(saved)
                    validate_job(rows, dataset, model, seed)
                else:
                    target.mkdir(parents=True, exist_ok=True)
                    start = time.perf_counter()
                    print(f"RUN {dataset} {model} seed={seed}", flush=True)
                    rows = run_job(cli, dataset, model, seed, target, source, torch.device("cuda"))
                    validate_job(rows, dataset, model, seed)
                    write_table(rows, saved)
                    print(f"DONE {dataset} {model} seed={seed} seconds={time.perf_counter()-start:.1f}", flush=True)
                results.append(rows)
                report(results, cli.out)
    collect_losses(cli.out)
    print(f"CLMM_EPOCH_COMPARISON_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
