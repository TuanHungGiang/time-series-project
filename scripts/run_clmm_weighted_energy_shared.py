"""Run one shared weighted-energy CLMM on Z24 and HellBridge with batch-60 training."""

import argparse
from functools import partial
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

import run_clmm_shared_early_stop as shared
from clmm_timesnet.mask_pair_block import native_score_direction

FUSED = "clmm_weighted_energy"
WEIGHTED = "energy_sensor_stability"
UNIFORM = "energy_zero_filled"
METHODS = (shared.NATIVE, shared.PAPER, WEIGHTED, UNIFORM, FUSED)
LIMIT = 0.15
TRAIN_BATCH = 60
JITTER_FLOOR = 0.10
SHRINKAGE = 0.50
WEIGHT_LIMITS = (0.5, 2.0)


def stability_weights(fit_power):
    log_power = np.log(fit_power + 1e-8)
    jitter = 1.4826 * np.median(np.abs(log_power - np.median(log_power, axis=0)), axis=0)
    spread = np.maximum(jitter, JITTER_FLOOR)
    relative = np.clip(np.median(spread) / spread, *WEIGHT_LIMITS)
    return (1 - SHRINKAGE) + SHRINKAGE * relative / relative.mean(), jitter


def energy_reference(power, weights):
    values = np.log1p((power * weights).mean(axis=1))
    center = float(np.median(values))
    scale = float(max(1.4826 * np.median(np.abs(values - center)), .25 * values.std(), 1e-4))
    return center, scale


def window_energy(power, kept, weights):
    return np.log1p((power[:, kept] * weights[kept]).sum(axis=1) / power.shape[1])


class WeightedCLMM(shared.SameCLMM):
    """One implementation of both branches for either bridge."""

    def __init__(self, fit, ref, seed, args, device, group, source, *, weight_log, **options):
        super().__init__(fit, ref, seed, args, device, group, source, **options)
        fit_power, ref_power = (
            np.square(self.scaler.transform(x).astype(np.float64)).mean(axis=-1)
            for x in (fit, ref)
        )
        weights, jitter = stability_weights(fit_power)
        self.weights = (weights, np.ones(fit_power.shape[1]))
        self.energy_stats = tuple(energy_reference(ref_power, w) for w in self.weights)
        self.columns = (*self.columns, WEIGHTED, UNIFORM)
        for index, (weight, dispersion) in enumerate(zip(weights, jitter, strict=True)):
            weight_log.append(dict(dataset=args.dataset, group=group, seed=args.seed,
                                   channel_index=index, weight=weight, healthy_log_energy_mad=dispersion))

    def scores(self, data, kept):
        whitened = super().scores(data, kept)
        power = np.square(data.astype(np.float64)).mean(axis=-1)
        scores = [(window_energy(power, kept, weights) - center) / scale
                  for weights, (center, scale) in zip(self.weights, self.energy_stats, strict=True)]
        return np.column_stack((whitened, *scores))


def orient_and_fuse(dataset, rows, out):
    frame = pd.DataFrame(rows)
    native = native_score_direction(dataset, frame, shared.NATIVE)
    signs = {method: native_score_direction(dataset, frame, method) for method in (WEIGHTED, UNIFORM)}
    if dataset == "Z24":
        shared.choose_paper_tail(dataset, rows)
    for row in rows:
        for method, sign in signs.items():
            # The native evaluator later applies the native sign to all methods.
            row[method] *= native * sign
        row[FUSED] = row[WEIGHTED] + LIMIT * np.tanh(row[shared.PAPER])
    (out / "score_directions.json").write_text(json.dumps(dict(timesnet=native, **signs), indent=2),
                                             encoding="utf-8")


def run_dataset(cli, dataset, out, device):
    out.mkdir(parents=True, exist_ok=True)
    completed = out / "completed_metrics.csv"
    if completed.is_file():
        print(f"Reusing completed {dataset} scores", flush=True)
        return pd.read_csv(completed)
    factory = partial(
        WeightedCLMM, patience=cli.patience, adapter_epochs=cli.adapter_epochs,
        backbone_checkpoints=shared.LossRows(out / "backbone_checkpoints.csv"),
        adapter_log=shared.LossRows(out / "adapter_losses.csv"),
        adapter_checkpoints=shared.LossRows(out / "adapter_checkpoints.csv"),
        weight_log=shared.LossRows(out / "sensor_weights.csv"),
    )

    def orient_scored(name, rows):
        orient_and_fuse(name, rows, out)

    result = shared.run_job(
        cli, dataset, shared.NATIVE, cli.seed, out, None, device,
        timesnet_factory=factory, timesnet_methods=METHODS, orient_rows=orient_scored,
        epochs=cli.epochs, train_batch_size=cli.train_batch_size,
    )
    expected_groups = 18 if dataset == "Z24" else 1
    for name in ("backbone_checkpoints.csv", "adapter_checkpoints.csv"):
        if len(pd.read_csv(out / name)) != expected_groups:
            raise ValueError(f"Incomplete checkpoint history: {dataset}/{name}")
    tmp = completed.with_suffix(".tmp")
    result.to_csv(tmp, index=False)
    tmp.replace(completed)
    return result


def summarize(out, tables):
    shared.summarize(out, tables)
    data = pd.concat(tables, ignore_index=True)
    paired = data.pivot(index=["dataset", "condition", "replicate"], columns="method", values=list(shared.METRICS))
    advantage = paired.xs(FUSED, level="method", axis=1) - paired.xs(WEIGHTED, level="method", axis=1)
    advantage.add_prefix("delta_").reset_index().to_csv(out / "clmm_fused_vs_weighted_energy_by_mask.csv", index=False)
    weights = [pd.read_csv(out / dataset / "sensor_weights.csv") for dataset in shared.DATASETS]
    pd.concat(weights, ignore_index=True).to_csv(out / "sensor_weights.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--hell-h5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--adapter-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--train-batch-size", type=int, default=TRAIN_BATCH)
    parser.add_argument("--seed", type=int, default=shared.SEED)
    cli = parser.parse_args()
    if min(cli.epochs, cli.adapter_epochs, cli.patience, cli.train_batch_size) < 1:
        parser.error("Epoch budgets, patience and batch size must be positive.")
    for path in (cli.z24_root / "metadata/records_manifest.csv", cli.hell_h5):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU accelerator.")
    torch.set_num_threads(2)
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        datasets=list(shared.DATASETS), seed=cli.seed, points=1024, backbone_epochs=cli.epochs,
        adapter_epochs=cli.adapter_epochs, patience=cli.patience, train_batch_size=cli.train_batch_size,
        eval_batch_size=shared.BATCH_SIZE, timesblocks=2, d_model=64, adapter_hidden=32,
        datasets_fit_separately=True, masks=list(shared.MASKS), energy_fit="healthy log-energy MAD",
        missing_sensor_energy_denominator="full number of channels",
        fusion="weighted energy + limit * tanh(CLMM whitening)", whitening_limit=LIMIT,
        score_orientation="Z24 clean labeled validation; HellBridge fixed upper tail",
        scoring_unit={"Z24": "record median before fusion", "HellBridge": "window"},
        z24=str(cli.z24_root), hellbridge=str(cli.hell_h5),
    )
    config = out / "protocol.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"Output folder already contains scores from another configuration: {out}")
    config.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    device = torch.device("cuda")
    tables = [run_dataset(cli, dataset, out / dataset, device) for dataset in shared.DATASETS]
    summarize(out, tables)
    print(shutil.make_archive(str(out), "zip", root_dir=out), flush=True)


if __name__ == "__main__":
    main()
