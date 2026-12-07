"""Evaluate the loss of each individual sensor on matched TimesNet and CLMM models."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .qugs_hellbridge_benchmark import (
    ALPHA, LENGTH, METRICS, NAMES, SEEDS, Dataset, Normalizer, evaluate, load_hb,
    load_qugs, plt, recall_at_fpr, save_figure, start_model, validate,
)
from .qugs_hellbridge_paper_exports import export_inputs


BASELINE = "timesnet_native"
METHODS = (BASELINE, "clmm_paper", "clmm_local_scan")
CASES = ["condition", "replicate"]
MASK_FIELDS = ["removed_sensor", "channels_observed", "actual_loss_percent"]
DIAGNOSTICS = ["correct_to_wrong", "correct_to_tie", "wrong_to_correct"]


class SingleSensorDataset(Dataset):
    def masks(self):
        full = np.ones(len(self.channels), dtype=bool)
        yield "clean", 0, full
        for index in range(len(self.channels)):
            kept = full.copy()
            kept[index] = False
            yield "drop_one", index + 1, kept


class MatchedSingleSensorScore:
    """Supply a healthy-only gain center for each previously unseen one-loss mask."""

    def __init__(self, block):
        self.block = block
        self.columns = block.columns
        self.centers = {}

    def prepare(self, data):
        return self.block.prepare(data)

    @torch.no_grad()
    def scores(self, data, kept):
        missing = np.flatnonzero(~kept)
        if len(missing) == 0:
            return self.block.scores(data, kept)
        if len(missing) != 1:
            raise ValueError("The single-sensor runner expects exactly one dropped channel")
        index = int(missing[0])
        audit = self.block.audit
        if index not in self.centers:
            mask = torch.as_tensor(kept, device=audit.detector.device)
            gains = np.concatenate([
                audit.batch_signals(chunk, mask)[2] for chunk in audit.healthy.split(audit.detector.batch_size)
            ])
            center = np.zeros(len(kept), dtype=np.float64)
            center[kept] = np.median(gains, axis=0)
            self.centers[index] = center
        if 1 in audit.centers:
            raise RuntimeError("Unexpected one-loss entry in the original head's reference")
        audit.centers[1] = self.centers[index]
        try:
            return self.block.scores(data, kept)
        finally:
            del audit.centers[1]


def mask_table(data):
    return pd.DataFrame([
        dict(condition=condition, replicate=number,
             removed_sensor="none" if number == 0 else data.channels[number - 1],
             channels_observed=int(kept.sum()), actual_loss_percent=100 * float((~kept).mean()))
        for condition, number, kept in data.masks()
    ])


def save_inputs(data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    data.manifest.to_csv(folder / "window_manifest.csv", index=False)
    masks = mask_table(data)
    masks.to_csv(folder / "sensor_masks.csv", index=False)
    healthy = data.raw[data.part("fit")]
    export_inputs(data, folder, Normalizer.fit(healthy))
    samples = healthy.transpose(0, 2, 1).reshape(-1, len(data.channels))
    corr = pd.DataFrame(np.corrcoef(samples, rowvar=False), index=data.channels, columns=data.channels)
    corr.rename_axis("sensor").to_csv(folder / "healthy_fit_channel_correlations.csv")
    return masks


def damage_metrics(score_path, dataset, seed):
    table = pd.read_csv(score_path, float_precision="round_trip")
    test = table.loc[table.split.eq("test")]
    rows = []
    for (condition, number), frame in test.groupby(CASES, sort=False):
        healthy = frame.loc[frame.label.eq(0)]
        for state, damage in frame.loc[frame.label.eq(1)].groupby("state", sort=True):
            y = np.repeat([0, 1], [len(healthy), len(damage)])
            columns = pd.concat([healthy[list(METHODS)], damage[list(METHODS)]], ignore_index=True)
            for method in METHODS:
                rows.append(dict(dataset=dataset, seed=seed, condition=condition, replicate=number, method=method,
                                 damage_state=state, n_healthy=len(healthy), n_damage=len(damage),
                                 auc=roc_auc_score(y, columns[method]),
                                 recall_low_fpr=recall_at_fpr(y, columns[method], ALPHA)))
    return pd.DataFrame(rows)


def add_clean_drop(table, metric_names, group_keys):
    clean = table.loc[table.condition.eq("clean"), [*group_keys, *metric_names]]
    combined = table.merge(clean, on=group_keys, validate="many_to_one", suffixes=("", "_clean"))
    if len(combined) != len(table):
        raise ValueError("Every masked evaluation must have a matching clean evaluation")
    for metric in metric_names:
        combined[f"{metric}_drop"] = combined[f"{metric}_clean"] - combined[metric]
    return combined


def summarize(table, keys, metrics):
    grouped = table.groupby(keys, sort=False)
    stats = grouped[list(metrics)].agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    stats["seeds"] = grouped.seed.nunique()
    return stats.reset_index()


def make_figures(dataset, summary, states, folder):
    subset = summary.loc[summary.dataset.eq(dataset) & summary.condition.eq("drop_one")
                         & summary.policy.eq("same_mask")]
    order = subset.loc[subset.method.eq(BASELINE)].sort_values("auc_drop_mean", ascending=False).removed_sensor
    fig, ax = plt.subplots(figsize=(9.5, max(8, .29 * len(order))), layout="constrained")
    positions = np.arange(len(order))
    for index, method in enumerate(METHODS):
        values = subset.loc[subset.method.eq(method)].set_index("removed_sensor").reindex(order)
        ax.errorbar(values.auc_drop_mean, positions + (index - 1) * .20,
                    xerr=values.auc_drop_std.fillna(0), fmt="o", ms=3, capsize=2, label=NAMES[method])
    ax.axvline(0, color=".35", linewidth=.9)
    ax.set(yticks=positions, yticklabels=order, xlabel="ROC-AUC drop from complete input (mean ± SD)",
           title=dataset)
    ax.invert_yaxis()
    ax.legend(frameon=False)
    save_figure(fig, folder / "01_sensor_auc_drop.png")

    subset = states.loc[states.dataset.eq(dataset) & states.condition.eq("drop_one")]
    extent = max(float(subset.auc_drop_mean.abs().max()), 1e-9)
    matrices = [subset.loc[subset.method.eq(method)].pivot(index="removed_sensor", columns="damage_state", values="auc_drop_mean")
                .reindex(order) for method in METHODS]
    fig, panels = plt.subplots(1, len(METHODS), figsize=(max(15, .73 * len(matrices[0].columns)), max(8, .26 * len(order))),
                               sharey=True, layout="constrained")
    for ax, method, matrix in zip(panels, METHODS, matrices, strict=True):
        image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-extent, vmax=extent)
        ax.set(title=NAMES[method], xticks=np.arange(len(matrix.columns)), yticks=positions)
        ax.set_xticklabels(matrix.columns, rotation=90, fontsize=7)
    panels[0].set_yticklabels(order)
    fig.colorbar(image, ax=panels, label="ROC-AUC drop from complete input")
    fig.suptitle(f"{dataset} | sensor loss by damage state")
    save_figure(fig, folder / "02_sensor_damage_heatmap.png")


def save_summary(root, metrics, states):
    keys = ["dataset", "method", "seed"]
    metrics = add_clean_drop(metrics, ["auc", "recall_low_fpr"], [*keys, "policy"])
    states = add_clean_drop(states, ["auc", "recall_low_fpr"], [*keys, "damage_state"])
    metrics.to_csv(root / "metrics_by_sensor_seed.csv", index=False)
    states.to_csv(root / "damage_metrics_by_sensor_seed.csv", index=False)
    case = ["dataset", "method", *CASES, *MASK_FIELDS]
    summary = summarize(metrics, [*case, "policy"], [*METRICS, *DIAGNOSTICS, "auc_drop", "recall_low_fpr_drop"])
    damage = summarize(states, [*case, "damage_state"], ["auc", "auc_drop", "recall_low_fpr", "recall_low_fpr_drop"])
    summary.to_csv(root / "sensor_summary_mean_sd.csv", index=False)
    damage.to_csv(root / "damage_sensor_summary_mean_sd.csv", index=False)

    paired_keys = ["dataset", "seed", *CASES, *MASK_FIELDS, "policy"]
    paired_metrics = ["auc", "auc_drop", "recall_low_fpr", "fpr", "correct_to_wrong"]
    native = metrics.loc[metrics.method.eq(BASELINE), [*paired_keys, *paired_metrics]]
    paired = metrics.loc[metrics.method.ne(BASELINE), [*paired_keys, "method", *paired_metrics]].merge(
        native, on=paired_keys, validate="many_to_one", suffixes=("", "_timesnet"))
    for metric in paired_metrics:
        paired[f"{metric}_vs_timesnet"] = paired[metric] - paired[f"{metric}_timesnet"]
    # A positive value means the model preserved more AUC from its own clean reference.
    paired["auc_loss_avoided"] = -paired["auc_drop_vs_timesnet"]
    delta = [f"{metric}_vs_timesnet" for metric in paired_metrics] + ["auc_loss_avoided"]
    paired[[*paired_keys, "method", *delta]].to_csv(root / "paired_vs_timesnet_by_sensor_seed.csv", index=False)
    summarize(paired, [key for key in paired_keys if key != "seed"] + ["method"], delta).to_csv(
        root / "paired_vs_timesnet_mean_sd.csv", index=False)
    for dataset in summary.dataset.unique():
        make_figures(dataset, summary, damage, root / "figures" / dataset)


def run_job(cli, data, seed, folder):
    start = perf_counter()
    print(f"RUN {data.name} seed={seed} masks={len(data.channels) + 1}", flush=True)
    block = start_model(data, seed, BASELINE, cli, None, folder)
    if block.columns != METHODS:
        raise ValueError(f"Unexpected score methods {block.columns}")
    state = dict(backbone={k: v.detach().cpu() for k, v in block.detector.model.state_dict().items()},
                 adapter={k: v.detach().cpu() for k, v in block.audit.adapter.state_dict().items()},
                 channels=list(data.channels), seed=seed, dataset=data.name,
                 timesnet_config=vars(block.detector.model.configs), adapter_strength=float(block.audit.adapter.strength))
    temporary = folder / "weights.tmp"
    torch.save(state, temporary)
    temporary.replace(folder / "weights.pt")
    scorer = MatchedSingleSensorScore(block)
    frame = evaluate(scorer, data, seed, folder)
    states = damage_metrics(folder / "scores.csv.gz", data.name, seed)
    states.to_csv(folder / "damage_metrics.csv", index=False)
    pd.DataFrame([
        dict(removed_sensor=data.channels[drop], observed_sensor=data.channels[index], gain_reference_median=center[index])
        for drop, center in scorer.centers.items() for index in range(len(center)) if index != drop
    ]).to_csv(folder / "healthy_gain_centers.csv", index=False)
    frame.to_csv(folder / "complete.tmp", index=False)
    (folder / "complete.tmp").replace(folder / "complete.csv")
    print(f"DONE {data.name} seed={seed} seconds={perf_counter() - start:.1f}", flush=True)
    return frame, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qugs-a", type=Path, required=True)
    parser.add_argument("--hell-h5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli = parser.parse_args()
    if len(cli.seeds) != len(set(cli.seeds)):
        parser.error("Use distinct seeds")
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    cli.epochs, cli.patience, cli.batch_size = 50, 10, 48
    cli.clmm, cli.local_scan = True, True
    torch.set_num_threads(2)
    cli.out.mkdir(parents=True, exist_ok=True)
    config = dict(protocol="q1350-single-sensor-v1", training_protocol="q1350-v1",
                  qugs_a=str(cli.qugs_a), hell_h5=str(cli.hell_h5), device=cli.device,
                  window=LENGTH, qugs_split="A non-overlapping time blocks", hellbridge_split="P2_NM_Z paper allocation",
                  epochs=cli.epochs, patience=cli.patience, train_batch=cli.batch_size, eval_batch=8,
                  seeds=cli.seeds, methods=METHODS, alpha=ALPHA, score_direction="upper",
                  mask="one channel absent throughout each calibration and test window",
                  one_loss_gain_center="exact mask median from healthy reference only; original gain scale retained")
    protocol = cli.out / "protocol.json"
    serialized = json.dumps(config, indent=2, sort_keys=True)
    if protocol.exists() and protocol.read_text(encoding="utf-8") != serialized:
        raise ValueError(f"Different settings already exist in {cli.out}; choose a distinct output directory")
    protocol.write_text(serialized, encoding="utf-8")

    metrics, states = [], []
    # Keep one raw dataset at a time in memory. All sensor masks use the same fitted model for each seed.
    for raw in (lambda: load_qugs(cli.qugs_a), lambda: load_hb(cli.hell_h5, cli.out)):
        data = SingleSensorDataset(**vars(raw()))
        validate(data)
        masks = save_inputs(data, cli.out / "figures" / data.name)
        print(f"{data.name} | shape={data.raw.shape} | sample_rate_hz={data.fs}", flush=True)
        for seed in cli.seeds:
            folder = cli.out / f"seed_{seed}" / data.name
            folder.mkdir(parents=True, exist_ok=True)
            files = [folder / filename for filename in ("complete.csv", "damage_metrics.csv", "scores.csv.gz", "weights.pt",
                                                       "epoch_losses.csv", "adapter_losses.csv", "checkpoints.csv", "healthy_gain_centers.csv")]
            if all(path.is_file() for path in files):
                print(f"REUSE {data.name} seed={seed}", flush=True)
                frame, damage = (pd.read_csv(path, float_precision="round_trip") for path in files[:2])
            else:
                # Remove a stale completion marker before overwriting any job output.
                files[0].unlink(missing_ok=True)
                frame, damage = run_job(cli, data, seed, folder)
            expected = len(masks) * len(METHODS) * 2
            if len(frame) != expected or frame.duplicated([*CASES, "method", "policy"]).any():
                raise ValueError(f"Incomplete or duplicate sensor evaluation in {folder}")
            for collection, t in ((metrics, frame), (states, damage)):
                merged = t.merge(masks, on=CASES, validate="many_to_one")
                if len(merged) != len(t):
                    raise ValueError(f"Unknown mask in {folder}")
                collection.append(merged)
            gc.collect()
            if cli.device == "cuda":
                torch.cuda.empty_cache()

    save_summary(cli.out, pd.concat(metrics, ignore_index=True), pd.concat(states, ignore_index=True))
    for filename in ("epoch_losses.csv", "adapter_losses.csv", "checkpoints.csv"):
        saved = [pd.read_csv(path) for path in sorted(cli.out.glob(f"seed_*/*/{filename}"))]
        pd.concat(saved, ignore_index=True).to_csv(cli.out / filename.replace(".csv", "_all.csv"), index=False)
    print(f"SINGLE_SENSOR_SWEEP_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
