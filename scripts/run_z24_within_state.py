"""q1410 Stage B: Z24 evaluation without label-chosen score signs and with the healthy-state shift made explicit.

Protocol: docs/protocol_z24_fixed_direction.md. Per acquisition group, each healthy training record (63 windows) is cut in
time blocks: windows 1-36 fit, 38-45 reference, 47-52 calibration, 54-63 within-state test (1-based; 37, 46, 53 dropped).
Fit and reference are subsampled evenly to Z24_WINDOWS = 8 windows, as in the shared runner. Evaluation sets:
  H_within  within-state test windows of the training records (no state shift)
  H_cross   the healthy test records of the other healthy state (state shift)
  damage    the damaged test records
Every score keeps its documented upper tail; no label orients any score. Complete input only.
"""

import argparse
from functools import partial
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

import run_clmm_shared_early_stop as shared
import run_clmm_weighted_energy_shared as weighted
from clmm_timesnet.band_baseline_benchmark import LossRows
from clmm_timesnet.data.z24 import load_manifest, stable_sensor_map
from clmm_timesnet.early_stop_baselines import EarlyStopBaselineBlock
from clmm_timesnet.matched_baselines_kaggle import BATCH_SIZE, Z24_WINDOWS
from clmm_timesnet.timesnet_native_1024 import load_z24, subset

SEEDS = tuple(range(20270906, 20270916))
BASELINES = ("pca_spe", "lstm_ae", "tranad", "moderntcn", "scatterad", "cnn_ae_1d")
CLMM_COLUMNS = ("timesnet_native", "clmm_paper", "energy_weighted_two_tail", "energy_zero_filled_two_tail")
BLOCKS = dict(fit=slice(0, 36), ref=slice(37, 45), cal=slice(46, 52), test=slice(53, 63))
WINDOWS = 63


def split_record(windows):
    if len(windows) not in (WINDOWS, WINDOWS + 1):
        raise ValueError(f"Expected {WINDOWS} or {WINDOWS + 1} windows per record, found {len(windows)}")
    windows = windows[:WINDOWS]  # state-08 records of setups 4-9 hold a 64th window; it is dropped, never scored
    return {name: windows[block] for name, block in BLOCKS.items()}


def record_scores(block, raw):
    """Median over windows of every score column of one record or window block."""
    kept = np.ones(raw.shape[1], dtype=bool)
    values = block.scores(*block.prepare(raw), kept=kept)
    return np.median(values, axis=0)


def clmm_row(block, raw):
    values = dict(zip(block.columns, record_scores(block, raw), strict=True))
    return {
        "timesnet_native": values[shared.NATIVE],
        "clmm_paper": values[shared.PAPER],  # upper tail, never flipped
        "energy_weighted_two_tail": abs(values[weighted.WEIGHTED]),
        "energy_zero_filled_two_tail": abs(values[weighted.UNIFORM]),
    }


def evaluate_group(blocks, name, cohort, channels, train_windows, seed, group):
    rows = []

    def add(role, record_id, state, label, values):
        rows.append(dict(seed=seed, group=group, role=role, record_id=record_id, state=state, label=label, **values))

    def score(raw):
        out = {}
        for kind, block in blocks.items():
            if kind == "clmm":
                out.update(clmm_row(block, raw))
            else:
                out[kind] = float(record_scores(block, raw)[0])
        return out

    for record, parts in train_windows:
        add("cal", record.record_id, record.state, 0, score(parts["cal"]))
        add("within", record.record_id, record.state, 0, score(parts["test"]))
    for record in cohort[cohort.split.eq("test")].itertuples():
        raw = load_z24(Path(record.path), channels)
        role = "cross" if record.label == 0 else "damage"
        add(role, record.record_id, record.state, int(record.label), score(raw))
    return rows


def run_seed(cli, seed, manifest, channel_map, device, source, out):
    args = argparse.Namespace(
        z24_root=cli.z24_root, hell_h5=None, seed=seed, dataset="Z24", epochs=cli.epochs,
        batch_size=BATCH_SIZE, train_batch_size=cli.train_batch_size, z24_windows=Z24_WINDOWS,
        layer_probe=False, replicates=shared.MASKS, active_models=(shared.NATIVE,),
        epoch_losses=LossRows(out / f"epoch_losses_{seed}.csv"),
    )
    clmm_factory = partial(
        weighted.WeightedCLMM, patience=cli.patience, adapter_epochs=cli.adapter_epochs,
        backbone_checkpoints=LossRows(out / f"backbone_checkpoints_{seed}.csv"),
        adapter_log=LossRows(out / f"adapter_losses_{seed}.csv"),
        adapter_checkpoints=LossRows(out / f"adapter_checkpoints_{seed}.csv"),
        weight_log=LossRows(out / f"sensor_weights_{seed}.csv"),
    )
    rows = []
    for (setup, excitation), channels in channel_map.items():
        group = f"{setup:02d}/{excitation.upper()}"
        if cli.groups and group not in cli.groups:
            continue
        cohort = manifest.loc[manifest.setup.eq(setup) & manifest.excitation.eq(excitation)]
        train = cohort[cohort.split.eq("train")]
        train_windows = [(r, split_record(load_z24(Path(r.path), channels))) for r in train.itertuples()]
        fit = subset(np.concatenate([p["fit"] for _, p in train_windows]), Z24_WINDOWS)
        ref = subset(np.concatenate([p["ref"] for _, p in train_windows]), Z24_WINDOWS)
        print(f"Z24 {group} seed={seed} fit={fit.shape} ref={ref.shape}", flush=True)
        blocks = {}
        if "clmm" in cli.models:
            blocks["clmm"] = clmm_factory(fit, ref, seed, args, device, group, None)
        for model in cli.models:
            if model in BASELINES and not (model == "pca_spe" and seed != cli.seeds[0]):
                options = argparse.Namespace(**{**vars(args), "active_models": (model,)})
                blocks[model] = EarlyStopBaselineBlock(
                    fit, ref, seed, options, device, group, source, patience=cli.patience,
                    checkpoint_log=LossRows(out / f"baseline_checkpoints_{seed}.csv"))
        rows += evaluate_group(blocks, "", cohort, channels, train_windows, seed, group)
    return pd.DataFrame(rows)


def auc(positive, negative):
    values = np.r_[negative, positive]
    labels = np.r_[np.zeros(len(negative)), np.ones(len(positive))]
    return float(roc_auc_score(labels, values))


def metrics(records, model_columns):
    table, by_state = [], []
    for seed, frame in records.groupby("seed"):
        sets = {role: frame.loc[frame.role.eq(role)] for role in ("cal", "within", "cross", "damage")}
        for column in model_columns:
            if column not in frame or frame[column].isna().all():
                continue
            damage, within, cross, cal = (sets[r][column].to_numpy() for r in ("damage", "within", "cross", "cal"))
            threshold = float(np.quantile(cal, 0.9, method="higher"))
            table.append(dict(
                seed=seed, method=column, auc_within=auc(damage, within), auc_cross=auc(damage, cross),
                healthy_state_separation=auc(cross, within), recall=float((damage > threshold).mean()),
                fpr_within=float((within > threshold).mean()), fpr_cross=float((cross > threshold).mean()),
                n_damage=len(damage), n_within=len(within), n_cross=len(cross)))
            for state, part in sets["damage"].groupby("state"):
                by_state.append(dict(seed=seed, method=column, state=state, n=len(part),
                                     auc_within=auc(part[column].to_numpy(), within)))
    table = pd.DataFrame(table)
    table["state_shift_cost"] = table.auc_within - table.auc_cross
    return table, pd.DataFrame(by_state)


def paired_rule(table, reference="clmm_paper"):
    """Rule of the protocol: positive in >= 8 of 10 seeds and mean difference > 0.02 (only with 10 seeds)."""
    rows = []
    wide = table.pivot(index="seed", columns="method", values="auc_within")
    if reference not in wide:
        return pd.DataFrame()
    for method in wide.columns.drop(reference):
        both = wide[[reference, method]].dropna()
        diff = both[reference] - both[method]
        rows.append(dict(method=method, seeds=len(both), mean_diff=float(diff.mean()),
                         seeds_reference_higher=int((diff > 0).sum()),
                         rule_met=bool(len(both) >= 10 and (diff > 0).sum() >= 8 and diff.mean() > 0.02)
                         if len(both) >= 10 else "pilot: not testable"))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--models", default="clmm," + ",".join(BASELINES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--adapter-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--train-batch-size", type=int, default=60)
    parser.add_argument("--groups", default="", help="comma-separated groups such as 03/AVT (smoke tests only)")
    parser.add_argument("--device", default="cuda")
    cli = parser.parse_args()
    cli.models = [m for m in cli.models.split(",") if m]
    cli.groups = [g for g in cli.groups.split(",") if g]
    cli.seeds = tuple(cli.seeds)
    unknown = set(cli.models) - {"clmm", *BASELINES}
    if unknown:
        parser.error(f"Unknown models: {sorted(unknown)}")
    if set(cli.models) & set(BASELINES) and cli.baseline_dir is None:
        parser.error("Baselines need --baseline-dir (the baselines package with run_hellbridge_source_baselines.py)")
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU accelerator.")
    torch.set_num_threads(2)
    source = None
    if cli.baseline_dir is not None:
        sys.path.insert(0, str(cli.baseline_dir.resolve()))
        source = importlib.import_module("run_hellbridge_source_baselines")
    out = cli.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(protocol="q1410-z24-fixed-direction-v1 stage B", seeds=list(cli.seeds), models=cli.models,
                    epochs=cli.epochs, adapter_epochs=cli.adapter_epochs, patience=cli.patience,
                    train_batch_size=cli.train_batch_size, windows=WINDOWS, blocks={k: [v.start, v.stop] for k, v in BLOCKS.items()},
                    z24_windows=Z24_WINDOWS, groups=cli.groups, score_direction="fixed upper tail, no label")
    config = out / "protocol.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"Output folder already holds another configuration: {out}")
    config.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    manifest = load_manifest(cli.z24_root)
    channel_map = stable_sensor_map(manifest)
    device = torch.device(cli.device)
    all_records = []
    for seed in cli.seeds:
        path = out / f"records_{seed}.csv"
        if path.is_file():
            print(f"Reusing seed {seed}", flush=True)
            all_records.append(pd.read_csv(path))
            continue
        records = run_seed(cli, seed, manifest, channel_map, device, source, out)
        records.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        all_records.append(records)
    records = pd.concat(all_records, ignore_index=True)
    records.to_csv(out / "records_all.csv", index=False)
    columns = [c for c in records.columns if c not in {"seed", "group", "role", "record_id", "state", "label"}]
    table, by_state = metrics(records, columns)
    table.to_csv(out / "metrics_by_seed.csv", index=False)
    by_state.to_csv(out / "auc_by_damage_state.csv", index=False)
    summary = table.drop(columns="seed").groupby("method").agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    paired_rule(table).to_csv(out / "paired_vs_clmm_paper.csv", index=False)
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
