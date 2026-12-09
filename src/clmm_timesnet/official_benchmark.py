"""QUGS A and HellBridge benchmark with baselines run as their official code does (protocol q1370).

Differences from ``qugs_hellbridge_benchmark`` (protocol q1350):

* TimesNet, ModernTCN, TranAD, ScatterAD and CNN-AE use their official input
  length, architecture, optimiser, schedule, epoch budget and checkpoint rule
  (``official_baselines.RECIPES``). Only the training batch size is shared.
* Every damage index is computed on the measured channels only.
* AR(5)-MSD (Svendsen et al. 2022) is added as the classical SHM baseline.
* TimesNet-1024 and CLMM-Net are scored one window at a time (batch 1), so the
  periods TimesNet picks never mix windows.
* QUGS uses Dataset A only (chronological time blocks).
"""

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .band_baseline_benchmark import LossRows
from .official_baselines import FACTORIES, RECIPES, OfficialDeepBaseline
from .paper_matched_benchmark import PaperTimesNet
from .score_views import make_extender
from .qugs_hellbridge_benchmark import (
    ALPHA, CONDITIONS, LENGTH, METRICS, MASK_REPLICATES, LocalScanTimesNet, RelativeEnergy,
    evaluate, load_hb, load_qugs, validate,
)

PROTOCOL = "q1370-official-baselines-v1"
METRICS_ALL = (*METRICS, "pauc")
SEEDS = (20270905, 20270913, 20270929, 20271011, 20271027,
         20271109, 20271123, 20271207, 20271219, 20280103)
DEEP = tuple(RECIPES)
DETERMINISTIC = ("pca_spe", "ar5_msd", "relative_energy")
MODELS = (*DEEP, *DETERMINISTIC, "clmm")
NAMES = {
    "timesnet": "TimesNet (official, L=100)", "moderntcn": "ModernTCN", "tranad": "TranAD",
    "scatterad": "ScatterAD", "cnn_ae_1d": "CNN-AE 1D", "pca_spe": "PCA-SPE", "ar5_msd": "AR(5)-MSD",
    "relative_energy": "Relative energy", "timesnet_native": "TimesNet-1024 (CLMM backbone, no adapter)",
    "clmm_paper": "CLMM-Net", "clmm_local_scan": "CLMM-Net + local scan",
}


def build(model, data, seed, cli, folder):
    device = torch.device(cli.device)
    fit, ref = (data.raw[data.part(role)] for role in ("fit", "reference"))
    if model == "relative_energy":
        return RelativeEnergy(fit, ref)
    if model == "clmm":
        options = argparse.Namespace(
            active_models=("timesnet_native",), dataset=data.name, seed=seed, epochs=cli.clmm_epochs,
            batch_size=1, train_batch_size=cli.batch_size, layer_probe=False,
            epoch_losses=LossRows(folder / "epoch_losses.csv"))
        factory = LocalScanTimesNet if cli.local_scan else PaperTimesNet
        return factory(fit, ref, seed, options, device, data.group, None,
                       adapter_log=LossRows(folder / "adapter_losses.csv"), patience=cli.clmm_patience,
                       adapter_epochs=cli.clmm_epochs, checkpoint_log=LossRows(folder / "checkpoints.csv"))
    log = LossRows(folder / "epoch_losses.csv")
    if model in DEEP:
        return OfficialDeepBaseline(model, fit, ref, seed, device, cli.batch_size, log=log, dataset=data.name,
                                    max_epochs=cli.max_epochs, patience=cli.patience)
    return FACTORIES[model](fit, ref, seed, device, cli.batch_size, log=log, dataset=data.name)


def run(cli, datasets):
    frames, costs = [], []
    for seed in cli.seeds:
        for model in cli.models:
            if model in DETERMINISTIC and seed != cli.seeds[0]:
                continue
            for data in datasets:
                folder = cli.out / f"seed_{seed}" / data.name / model
                folder.mkdir(parents=True, exist_ok=True)
                done = folder / "complete.csv"
                if done.is_file():
                    print(f"REUSE {data.name} {model} {seed}", flush=True)
                    frames.append(pd.read_csv(done))
                    continue
                print(f"RUN {data.name} {model} seed={seed}", flush=True)
                started = time.perf_counter()
                block = build(model, data, seed, cli, folder)
                fitted = time.perf_counter() - started
                extend = None
                if cli.views:
                    extend = make_extender(data.raw[data.part("fit")], data.raw[data.part("val")], data.raw[data.part("test")], seed,
                                           controls=model == "relative_energy")
                frame = evaluate(block, data, seed, folder, extend=extend)
                cost = dict(dataset=data.name, model=model, seed=seed, fit_seconds=fitted,
                            total_seconds=time.perf_counter() - started,
                            parameters=getattr(block, "parameters", np.nan),
                            best_epoch=getattr(block, "best_epoch", np.nan),
                            epochs_run=getattr(block, "epochs_run", np.nan))
                pd.DataFrame([cost]).to_csv(folder / "cost.csv", index=False)
                frame.to_csv(done.with_suffix(".tmp"), index=False)
                done.with_suffix(".tmp").replace(done)
                frames.append(frame)
                del block
                gc.collect()
                if cli.device == "cuda":
                    torch.cuda.empty_cache()
    for path in cli.out.glob("seed_*/*/*/cost.csv"):
        costs.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True), pd.concat(costs, ignore_index=True) if costs else pd.DataFrame()


def display(method):
    base, _, view = method.partition("__")
    label = NAMES.get(base, base.replace("_", " ").title())
    return label + {"": "", "s2": " [S2 energy-adjusted]", "s3": " [S3 two-sided]"}[view]


def summarize(metrics, costs, out):
    metrics.to_csv(out / "per_mask_metrics.csv", index=False)
    keys = ["dataset", "method", "condition", "policy"]
    per_seed = metrics.groupby([*keys, "seed"], as_index=False)[list(METRICS_ALL)].mean()
    per_seed.to_csv(out / "per_seed_metrics.csv", index=False)
    summary = per_seed.groupby(keys)[list(METRICS_ALL)].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary["display"] = summary.method.map(display)
    summary.to_csv(out / "summary.csv", index=False)
    table = summary.loc[summary.policy.eq("same_mask")].pivot_table(
        index=["dataset", "display"], columns="condition", values="auc_mean")
    table = table.reindex(columns=[c for c in CONDITIONS if c in table.columns])
    table.round(4).to_csv(out / "auc_table.csv")
    if not costs.empty:
        costs.to_csv(out / "cost.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qugs-a", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=("QUGS", "HellBridge"), default=["QUGS", "HellBridge"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEEDS[0]])
    parser.add_argument("--batch-size", type=int, default=60)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--max-epochs", type=int, default=50,
                        help="shared epoch cap for the deep baselines; 0 keeps each official epoch budget")
    parser.add_argument("--patience", type=int, default=10,
                        help="epochs without a lower healthy-validation loss before stopping")
    parser.add_argument("--clmm-epochs", type=int, default=50)
    parser.add_argument("--clmm-patience", type=int, default=10)
    parser.add_argument("--local-scan", action="store_true")
    parser.add_argument("--sensor-loss", action="store_true",
                        help="also score random channel loss (10, 30, 50%%); off by default: complete input only")
    parser.add_argument("--views", action=argparse.BooleanOptionalAction, default=False,
                        help="add energy-adjusted (S2), two-sided (S3) views and the energy-only and random controls")
    cli = parser.parse_args()
    if cli.max_epochs == 0:
        cli.max_epochs = cli.patience = None
    elif cli.max_epochs < 0 or cli.patience < 1:
        parser.error("Use a positive epoch cap (or 0) and a positive patience")
    if cli.batch_size < 1 or len(set(cli.seeds)) != len(cli.seeds):
        parser.error("Use a positive batch size and distinct seeds")
    if "QUGS" in cli.datasets and cli.qugs_a is None or "HellBridge" in cli.datasets and cli.hell_h5 is None:
        parser.error("Give --qugs-a and/or --hell-h5 for the chosen datasets")
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU")
    torch.set_num_threads(2)
    cli.out.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        protocol=PROTOCOL, seeds=cli.seeds, models=cli.models, datasets=cli.datasets,
        train_batch_size=cli.batch_size, max_epochs=cli.max_epochs, patience=cli.patience,
        checkpoint="best healthy-validation epoch restored" if cli.max_epochs else "official rule",
        clmm_epochs=cli.clmm_epochs, clmm_patience=cli.clmm_patience,
        local_scan=cli.local_scan, views=cli.views, window=LENGTH, sensor_loss=cli.sensor_loss,
        mask_replicates=MASK_REPLICATES if cli.sensor_loss else (), conditions=CONDITIONS if cli.sensor_loss else {"clean": 0},
        calibration_alpha=ALPHA, damage_index="mean error over measured channels; zero fill after z-score",
        scoring_batch="one 1,024-sample window at a time",
        recipes={k: dict(vars(v)) for k, v in RECIPES.items()},
        qugs_split="Dataset A chronological blocks: fit 0-95, reference 104-143, calibration 152-191, test 200-255",
        hellbridge_split="svendsen2022 P2_NM_Z: fit 50, reference 10, calibration 20, test 80 healthy + 640 damage",
        ar5_msd="Svendsen et al. 2022: AR(5) per channel, MSD, 20 copies at SNR 20, trained on fit + reference",
    )
    rendered = json.dumps(protocol, indent=2, default=str)
    path = cli.out / "protocol.json"
    if path.exists():
        # Processes that share one output folder (one per GPU) may run different model subsets.
        old = json.loads(path.read_text(encoding="utf-8"))
        new = json.loads(rendered)
        if {k: v for k, v in old.items() if k != "models"} != {k: v for k, v in new.items() if k != "models"}:
            raise ValueError(f"{cli.out} holds a different protocol; choose another output folder")
        new["models"] = sorted(set(old["models"]) | set(new["models"]))
        rendered = json.dumps(new, indent=2, default=str)
    path.write_text(rendered, encoding="utf-8")
    datasets = []
    if "QUGS" in cli.datasets:
        datasets.append(load_qugs(cli.qugs_a))
    if "HellBridge" in cli.datasets:
        datasets.append(load_hb(cli.hell_h5, cli.out))
    for data in datasets:
        if not cli.sensor_loss:
            full = data.masks
            data.masks = lambda full=full: [case for case in full() if case[0] == "clean"]
        validate(data)
        print(f"{data.name} | input={data.raw.shape} | {data.fs} Hz", flush=True)
        print(data.manifest.groupby(["split", "label"]).size().to_string(), flush=True)
    metrics, costs = run(cli, datasets)
    table = summarize(metrics, costs, cli.out)
    print("\nROC-AUC, mean over seeds\n" + table.round(4).to_string(), flush=True)
    print(f"OFFICIAL_BASELINES_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
