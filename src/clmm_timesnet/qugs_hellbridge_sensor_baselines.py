"""Compare CLMM with local scan and all matched baselines under individual sensor loss."""

import argparse
import gc
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .qugs_hellbridge_baseline_audit import two_tail_p
from .qugs_hellbridge_benchmark import (
    ALPHA, BASELINES, LENGTH, METRICS, NAMES, SEEDS, evaluate, load_hb, load_qugs,
    plt, publication_metrics, recall_at_fpr, save_figure, start_model, validate,
)
from .qugs_hellbridge_single_sensor import (
    BASELINE, CASES, DIAGNOSTICS, MASK_FIELDS, MatchedSingleSensorScore, SingleSensorDataset,
    add_clean_drop, save_inputs, summarize,
)


PROPOSED = "clmm_local_scan"
DETERMINISTIC = ("pca_spe", "relative_energy")
TRAINERS = (*BASELINES, "relative_energy")
METHODS = (*TRAINERS, PROPOSED)
SOURCE = "09d81a4466668aa995d76446ae14c1d8e0c216bd"


class TimesNetLocalScan(MatchedSingleSensorScore):
    def __init__(self, block):
        super().__init__(block)
        self.columns = (BASELINE, PROPOSED)
        self.indices = [block.columns.index(method) for method in self.columns]

    def scores(self, data, kept):
        return super().scores(data, kept)[:, self.indices]


def score_reports(path, dataset, seed, methods):
    """Use the same test cohort and healthy calibration for native and two-tail scores."""
    frame = pd.read_csv(path, float_precision="round_trip")
    audit, states = [], []
    id_columns = ["split", "sample_id", "label", "state"]
    clean = frame.loc[frame.condition.eq("clean"), id_columns].reset_index(drop=True)
    for (condition, number), part in frame.groupby(CASES, sort=False):
        pd.testing.assert_frame_equal(part[id_columns].reset_index(drop=True), clean)
        cal, test = (part.loc[part.split.eq(role)].reset_index(drop=True) for role in ("val", "test"))
        if not cal.label.eq(0).all() or set(test.label) != {0, 1}:
            raise ValueError("Expected healthy-only calibration and two test classes")
        y = test.label.to_numpy()
        healthy = y == 0
        groups = test.loc[~healthy, "state"].unique()
        for method in methods:
            raw = test[method].to_numpy()
            reference = cal[method].to_numpy()
            symmetric = np.abs(raw - np.median(reference))
            alarm = (two_tail_p(reference, raw) <= ALPHA).astype(float)
            metrics = publication_metrics(y, alarm, .5)
            metrics.update(auc=roc_auc_score(y, symmetric), ap=average_precision_score(y, symmetric),
                           recall_low_fpr=recall_at_fpr(y, symmetric, ALPHA))
            key = dict(dataset=dataset, seed=seed, method=method, condition=condition, replicate=number)
            audit.append(dict(**key, policy="two_tail", **{metric: metrics[metric] for metric in METRICS}))
            for state in groups:
                damage = test.state.eq(state).to_numpy() & ~healthy
                selected = healthy | damage
                for polarity, values in (("native", raw), ("two_tail", symmetric)):
                    states.append(dict(**key, score=polarity, damage_state=state,
                                       n_healthy=int(healthy.sum()), n_damage=int(damage.sum()),
                                       auc=roc_auc_score(y[selected], values[selected]),
                                       recall_low_fpr=recall_at_fpr(y[selected], values[selected], ALPHA)))
    return pd.DataFrame(audit), pd.DataFrame(states)


def compare_proposal(metrics):
    match = ["dataset", *CASES, *MASK_FIELDS, "policy"]
    quantities = ["auc", "auc_drop", "recall_low_fpr", "fpr"]
    metrics = metrics[[*match, "method", "seed", *quantities]]
    proposal = metrics.loc[metrics.method.eq(PROPOSED)].drop(columns="method")
    comparisons = []
    for model in TRAINERS:
        baseline = metrics.loc[metrics.method.eq(model)].drop(columns="method")
        if model in DETERMINISTIC:
            joined = proposal.merge(baseline.rename(columns={"seed": "baseline_seed"}), on=match,
                                    validate="many_to_one", suffixes=("", "_baseline"))
        else:
            joined = proposal.merge(baseline, on=[*match, "seed"], validate="one_to_one", suffixes=("", "_baseline"))
            joined["baseline_seed"] = joined.seed
        if len(joined) != len(proposal):
            raise ValueError(f"Missing matched CLMM comparison for {model}")
        differences = {f"{metric}_gain": joined[metric] - joined[f"{metric}_baseline"] for metric in quantities}
        joined = joined[[*match, "seed", "baseline_seed"]].assign(baseline=model, **differences)
        joined["auc_loss_avoided"] = -joined.pop("auc_drop_gain")
        comparisons.append(joined)
    return pd.concat(comparisons, ignore_index=True)


def plot_comparison(summary, states, root):
    for dataset, subset in summary.loc[summary.condition.eq("drop_one") & summary.policy.eq("same_mask")].groupby("dataset"):
        order = subset.loc[subset.method.eq(BASELINE)].sort_values("auc_drop_mean", ascending=False).removed_sensor
        positions = np.arange(len(order))
        fig, ax = plt.subplots(figsize=(11, max(8, .31 * len(order))), layout="constrained")
        for index, method in enumerate(METHODS):
            values = subset.loc[subset.method.eq(method)].set_index("removed_sensor").reindex(order)
            ax.errorbar(values.auc_drop_mean, positions + (index - 3.5) * .115,
                        xerr=values.auc_drop_std.fillna(0), fmt="o", ms=3, capsize=1.6, label=NAMES[method])
        ax.axvline(0, color=".35", lw=.9)
        ax.set(yticks=positions, yticklabels=order, xlabel="ROC-AUC drop from clean (mean ± SD)", title=dataset)
        ax.invert_yaxis()
        ax.legend(frameon=False, ncol=2, fontsize=8)
        folder = root / "figures" / dataset
        save_figure(fig, folder / "01_sensor_auc_drop_all_models.png")

        show = states.loc[states.dataset.eq(dataset) & states.condition.eq("drop_one") & states.score.eq("native")
                          & states.method.isin((BASELINE, PROPOSED))]
        limit = max(float(show.auc_drop_mean.abs().max()), 1e-9)
        fig, panels = plt.subplots(1, 2, figsize=(13, max(8, .27 * len(order))), sharey=True, layout="constrained")
        for ax, method in zip(panels, (BASELINE, PROPOSED), strict=True):
            matrix = show.loc[show.method.eq(method)].pivot(index="removed_sensor", columns="damage_state",
                                                            values="auc_drop_mean").reindex(order)
            image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set(title=NAMES[method], yticks=positions, xticks=np.arange(len(matrix.columns)))
            ax.set_xticklabels(matrix.columns, rotation=90, fontsize=7)
        panels[0].set_yticklabels(order)
        fig.colorbar(image, ax=panels, label="ROC-AUC drop from clean")
        fig.suptitle(f"{dataset} | impact by removed sensor and damage state")
        save_figure(fig, folder / "02_sensor_damage_heatmap.png")


def write_tables(root, metrics, states):
    keys = ["dataset", "seed", "method"]
    metrics = add_clean_drop(metrics, ["auc", "recall_low_fpr"], [*keys, "policy"])
    states = add_clean_drop(states, ["auc", "recall_low_fpr"], [*keys, "score", "damage_state"])
    metrics.to_csv(root / "metrics_by_sensor_seed.csv", index=False)
    states.to_csv(root / "damage_metrics_by_sensor_seed.csv", index=False)
    case = ["dataset", "method", *CASES, *MASK_FIELDS]
    summary = summarize(metrics, [*case, "policy"], [*METRICS, *DIAGNOSTICS, "auc_drop", "recall_low_fpr_drop"])
    damage = summarize(states, [*case, "score", "damage_state"], ["auc", "auc_drop", "recall_low_fpr", "recall_low_fpr_drop"])
    summary.to_csv(root / "sensor_summary_mean_sd.csv", index=False)
    damage.to_csv(root / "damage_sensor_summary_mean_sd.csv", index=False)
    pairs = compare_proposal(metrics)
    pairs.to_csv(root / "clmm_vs_baselines_by_sensor_seed.csv", index=False)
    summarize(pairs, ["dataset", *CASES, *MASK_FIELDS, "policy", "baseline"],
              ["auc_gain", "auc_loss_avoided", "recall_low_fpr_gain", "fpr_gain"]).to_csv(
                  root / "clmm_vs_baselines_mean_sd.csv", index=False)
    masked = summary.loc[summary.condition.eq("drop_one")].sort_values("auc_drop_mean", ascending=False)
    masked.drop_duplicates(["dataset", "policy", "method"]).to_csv(root / "worst_sensor_by_method.csv", index=False)
    plot_comparison(summary, damage, root)


def run_job(cli, data, seed, model, source, folder):
    start = perf_counter()
    print(f"RUN {data.name} {model} seed={seed} masks={len(data.channels) + 1}", flush=True)
    block = start_model(data, seed, model, cli, source, folder)
    if model == BASELINE:
        scorer = TimesNetLocalScan(block)
        weights = dict(backbone={k: v.detach().cpu() for k, v in block.detector.model.state_dict().items()},
                       adapter={k: v.detach().cpu() for k, v in block.audit.adapter.state_dict().items()},
                       dataset=data.name, seed=seed, channels=list(data.channels),
                       timesnet_config=vars(block.detector.model.configs), adapter_strength=float(block.audit.adapter.strength))
        torch.save(weights, folder / "weights.tmp")
        (folder / "weights.tmp").replace(folder / "weights.pt")
    else:
        scorer = block
    native = evaluate(scorer, data, seed, folder)
    two_tail, states = score_reports(folder / "scores.csv.gz", data.name, seed, scorer.columns)
    frame = pd.concat([native, two_tail], ignore_index=True)
    states.to_csv(folder / "damage_metrics.csv", index=False)
    frame.to_csv(folder / "complete.tmp", index=False)
    (folder / "complete.tmp").replace(folder / "complete.csv")
    print(f"DONE {data.name} {model} seed={seed} seconds={perf_counter()-start:.1f}", flush=True)
    return frame, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qugs-a", "hell-h5", "out", "baseline-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--datasets", nargs="+", choices=("QUGS", "HellBridge"), default=["QUGS", "HellBridge"])
    cli = parser.parse_args()
    if len(cli.seeds) != len(set(cli.seeds)) or len(cli.datasets) != len(set(cli.datasets)):
        parser.error("Use distinct seeds and dataset names")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    cli.device, cli.epochs, cli.patience, cli.batch_size = "cuda", 50, 10, 48
    cli.clmm, cli.local_scan = True, True
    torch.set_num_threads(2)
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    cli.out.mkdir(parents=True, exist_ok=True)
    config = dict(protocol="q1350-single-sensor-baselines-v1", source_commit=SOURCE,
                  qugs_a=str(cli.qugs_a), hell_h5=str(cli.hell_h5), window=LENGTH, seeds=cli.seeds, methods=METHODS,
                  datasets=cli.datasets,
                  epochs=cli.epochs, patience=cli.patience, train_batch=cli.batch_size, eval_batch=8, alpha=ALPHA,
                  splits="QUGS A time blocks; HellBridge P2_NM_Z paper allocation",
                  score_policies=("same_mask", "clean_frozen", "two_tail"),
                  mask="one whole channel removed across all calibration and test windows",
                  one_loss_gain_center="same-mask healthy reference median, original scales")
    protocol = cli.out / "protocol.json"
    serialized = json.dumps(config, indent=2, sort_keys=True)
    if protocol.exists() and protocol.read_text(encoding="utf-8") != serialized:
        raise ValueError(f"Different settings already exist in {cli.out}")
    protocol.write_text(serialized, encoding="utf-8")
    metrics, states = [], []
    loaders = {"QUGS": lambda: load_qugs(cli.qugs_a), "HellBridge": lambda: load_hb(cli.hell_h5, cli.out)}
    for dataset in cli.datasets:
        data = SingleSensorDataset(**vars(loaders[dataset]()))
        validate(data)
        masks = save_inputs(data, cli.out / "figures" / data.name)
        print(f"{data.name} input={data.raw.shape} Hz={data.fs}", flush=True)
        for seed in cli.seeds:
            for model in TRAINERS:
                if model in DETERMINISTIC and seed != cli.seeds[0]:
                    continue
                folder = cli.out / f"seed_{seed}" / data.name / model
                folder.mkdir(parents=True, exist_ok=True)
                artifacts = [folder / name for name in ("complete.csv", "damage_metrics.csv", "scores.csv.gz", "alarms_by_state.csv")]
                if model == BASELINE:
                    artifacts += [folder / name for name in ("weights.pt", "epoch_losses.csv", "adapter_losses.csv", "checkpoints.csv")]
                elif model not in DETERMINISTIC:
                    artifacts += [folder / name for name in ("epoch_losses.csv", "checkpoints.csv")]
                if all(path.is_file() for path in artifacts):
                    print(f"REUSE {data.name} {model} seed={seed}", flush=True)
                    frame, damage = (pd.read_csv(path, float_precision="round_trip") for path in artifacts[:2])
                else:
                    artifacts[0].unlink(missing_ok=True)
                    frame, damage = run_job(cli, data, seed, model, source, folder)
                expected = {BASELINE, PROPOSED} if model == BASELINE else {model}
                if (set(frame.method) != expected or len(frame) != len(masks) * len(expected) * 3
                        or frame.duplicated([*CASES, "method", "policy"]).any()):
                    raise ValueError(f"Incomplete or duplicate evaluation in {folder}")
                for collection, table in ((metrics, frame), (states, damage)):
                    collection.append(table.merge(masks, on=CASES, how="left", validate="many_to_one"))
                gc.collect()
                torch.cuda.empty_cache()
    write_tables(cli.out, pd.concat(metrics, ignore_index=True), pd.concat(states, ignore_index=True))
    for filename in ("epoch_losses.csv", "adapter_losses.csv", "checkpoints.csv"):
        logs = [pd.read_csv(path) for path in sorted(cli.out.glob(f"seed_*/*/*/{filename}"))]
        pd.concat(logs, ignore_index=True).to_csv(cli.out / filename.replace(".csv", "_all.csv"), index=False)
    print(f"SENSOR_BASELINES_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
