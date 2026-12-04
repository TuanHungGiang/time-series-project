"""Compare band-whitened CLMM with the seven native 1,024-point baselines."""

import argparse
from csv import DictWriter
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from .clmm_band_whitening import BandWhiteningBlock, CONDITIONS, DATASETS, METRICS, SEEDS, write_table
from .hellbridge_spectral_kaggle import calibration_report
from .mask_pair_block import evaluate, run_hellbridge, run_z24
from .matched_baselines_kaggle import BATCH_SIZE, EPOCHS, MODELS, NATIVE, Z24_WINDOWS, BaselineBlock
from .whitening_two_bridges_kaggle import INPUT, LENGTH, MASKS, Z24_INPUT

PCA = "pca_spe"
CLMM = "clmm_band_whitened"
BASELINE_COMMIT = "09d81a4466668aa995d76446ae14c1d8e0c216bd"


class LossRows(list):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def append(self, row):
        with self.path.open("a" if self else "w", encoding="utf-8", newline="") as stream:
            writer = DictWriter(stream, fieldnames=list(row))
            if not self:
                writer.writeheader()
            writer.writerow(row)
        super().append(row)


class SharedTimesNet(BaselineBlock):
    def __init__(self, fit, ref, seed, args, device, group, source):
        super().__init__(fit, ref, seed, args, device, group, source)
        self.band = BandWhiteningBlock(fit, ref, seed, args, device, group, detector=self.detector)
        self.columns = (NATIVE, CLMM)

    def scores(self, data, kept):
        native = self.band.columns.index(NATIVE)
        proposed = self.band.columns.index("band_whitened")
        return self.band.scores(data, kept)[:, [native, proposed]]


def run_job(cli, dataset, model, seed, out, source, device, *,
            timesnet_factory=SharedTimesNet, timesnet_methods=(NATIVE, CLMM), orient_rows=None,
            baseline_factory=BaselineBlock, epochs=EPOCHS, train_batch_size=BATCH_SIZE):
    args = argparse.Namespace(
        z24_root=cli.z24_root, hell_h5=cli.hell_h5, seed=seed, dataset=dataset,
        epochs=epochs, batch_size=BATCH_SIZE, train_batch_size=train_batch_size, z24_windows=Z24_WINDOWS,
        layer_probe=False, replicates=MASKS, active_models=(model,),
        epoch_losses=LossRows(out / "epoch_losses.csv"),
    )
    factory = timesnet_factory if model == NATIVE else baseline_factory

    def make_block(fit, ref, group_seed, options, accelerator, group):
        return factory(fit, ref, group_seed, options, accelerator, group, source)

    if dataset == "Z24":
        rows, masks, fits = run_z24(args, device, make_block)
    else:
        rows, masks, fits = run_hellbridge(args, device, out, make_block)

    methods = timesnet_methods if model == NATIVE else (model,)
    if orient_rows is not None:
        orient_rows(dataset, rows)
    metrics = evaluate(dataset, rows, masks, fits, out, methods=methods,
                       share_native_direction=True, baseline_method=model)
    if dataset == "Z24":
        matched = metrics.loc[metrics.policy.eq("masked_q90")]
    else:
        alerts, states = calibration_report(out / "scores.csv.gz", methods)
        write_table(alerts, out / "calibration_by_mask.csv")
        write_table(states, out / "alarms_by_damage_state.csv")
        matched = alerts.loc[alerts.policy.eq("same_mask_calibration") & alerts.alpha.eq(.05)]
        matched = matched.rename(columns={"recall_at_fpr_05": "recall_low_fpr"})

    keys = ["method", "condition", "replicate"]
    expected = {(name, condition, rep) for name in methods for condition in CONDITIONS
                for rep in ((0,) if condition == "clean" else MASKS)}
    if (len(matched) != len(expected) or
            set(matched[keys].itertuples(index=False, name=None)) != expected or
            not np.isfinite(matched[list(METRICS)]).all().all()):
        raise ValueError(f"Invalid mask metrics for {dataset}/{model}/{seed}")
    return matched[keys + list(METRICS)].assign(dataset=dataset, seed=seed)


def report(results, losses, out):
    mask_table = pd.concat(results, ignore_index=True)
    group = ["dataset", "method", "condition"]
    keys = [*group, "seed"]
    if mask_table.duplicated([*keys, "replicate"]).any():
        raise ValueError("Duplicate mask metric rows")
    per_seed = mask_table.groupby(keys, as_index=False)[list(METRICS)].mean()
    grouped = per_seed.groupby(group)
    summary = grouped[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary]
    summary["seeds"] = grouped.seed.size()
    write_table(mask_table, out / "per_mask_metrics.csv")
    write_table(per_seed, out / "per_seed_metrics.csv")
    write_table(summary.reset_index(), out / "summary_mean_sd.csv")
    write_table(pd.concat(losses, ignore_index=True), out / "epoch_losses_all.csv")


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
    config = dict(window=LENGTH, batch_size=BATCH_SIZE, epochs=EPOCHS, z24_windows=Z24_WINDOWS,
                  models=[*MODELS, CLMM], seeds=SEEDS[:3], pca_seeds=SEEDS[:1],
                  masks=MASKS, z24_root=str(cli.z24_root), hell_h5=str(cli.hell_h5),
                  baseline_commit=BASELINE_COMMIT,
                  calibration="Z24 healthy Q90, HellBridge healthy rank at nominal FPR 5%",
                  z24_direction="per baseline clean labelled validation; CLMM shares native TimesNet sign")
    cli.out.mkdir(parents=True, exist_ok=True)
    protocol = cli.out / "protocol.json"
    resolved = json.dumps(config, indent=2)
    if protocol.is_file() and protocol.read_text(encoding="utf-8") != resolved:
        raise ValueError(f"Conflicting protocol in {cli.out}")
    protocol.write_text(resolved, encoding="utf-8")

    results, losses = [], []
    device = torch.device("cuda")
    for seed in SEEDS[:3]:
        for model in MODELS:
            if model == PCA and seed != SEEDS[0]:
                continue
            for dataset in DATASETS:
                folder = cli.out / f"seed_{seed}" / dataset / model
                metrics_path = folder / "complete.csv"
                loss_path = folder / "epoch_losses.csv"
                if metrics_path.is_file() and loss_path.is_file():
                    print(f"REUSE {dataset} {seed} {model}", flush=True)
                    table = pd.read_csv(metrics_path)
                else:
                    print(f"RUN {dataset} {seed} {model}", flush=True)
                    folder.mkdir(parents=True, exist_ok=True)
                    table = run_job(cli, dataset, model, seed, folder, source, device)
                    write_table(table, metrics_path)
                results.append(table)
                losses.append(pd.read_csv(loss_path))
                report(results, losses, cli.out)
    print(f"BAND_BASELINE_BENCHMARK_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
