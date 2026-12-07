"""Matched observed-channel scoring and sensor importance on QUGS A and HellBridge."""

import argparse
from dataclasses import dataclass
import gc
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .data.masking import sensor_mask
from .qugs_hellbridge_benchmark import (
    ALPHA, CONDITIONS, LENGTH, METRICS, NAMES, SEEDS, Dataset, Normalizer, evaluate,
    load_hb, load_qugs, plt, save_figure, start_model, validate,
)
from .qugs_hellbridge_paper_exports import export_inputs
from .qugs_hellbridge_sensor_baselines import (
    DETERMINISTIC, METHODS, PROPOSED, SOURCE, TRAINERS, TimesNetLocalScan, compare_proposal,
    plot_comparison, score_reports,
)
from .qugs_hellbridge_single_sensor import BASELINE, CASES, DIAGNOSTICS, MASK_FIELDS, add_clean_drop, summarize
from .targeted_checkpoints import architecture


RECONSTRUCTION = ("pca_spe", "tranad", "moderntcn", "cnn_ae_1d")
LEGACY = "__all_slots"
COMMON = "__standardized_mse"


@dataclass
class StudyDataset(Dataset):
    plan: list

    def masks(self):
        return iter(self.plan)


def design(data, grouped):
    fit = data.raw[data.part("fit")]
    c = len(data.channels)
    x = fit.transpose(0, 2, 1).reshape(-1, c)
    correlation = np.nan_to_num(np.corrcoef(x, rowvar=False))
    np.fill_diagonal(correlation, 1.)
    shrinkage = .05
    unique = 1 / np.diag(np.linalg.inv((1 - shrinkage) * correlation + shrinkage * np.eye(c)))
    order = np.argsort(-unique, kind="stable")
    rank = np.empty(c, dtype=int)
    rank[order] = np.arange(1, c + 1)
    proxy = pd.DataFrame(dict(sensor=data.channels, healthy_conditional_variance=unique, healthy_priority_rank=rank,
                              healthy_fit_windows=len(fit), correlation_shrinkage=shrinkage))

    plan = [("clean", 0, np.ones(c, dtype=bool))]
    plan.extend(("drop_one", index + 1, sensor_mask(c, 1 / c, [index])) for index in range(c))
    if grouped:
        plan.extend(case for case in data.masks() if case[0] != "clean")
        for number in (10, 30, 50):
            for family, ranking in (("healthy_high", order), ("healthy_low", order[::-1])):
                plan.append((f"{family}_{number/100:.2f}", 0, sensor_mask(c, number / 100, ranking)))

    rows = []
    for condition, index, kept in plan:
        dropped = np.asarray(data.channels)[~kept].tolist()
        family = (condition if condition in ("clean", "drop_one") else
                  "random" if condition.startswith("sensor_") else condition.rsplit("_", 1)[0])
        actual = 100 * float((~kept).mean())
        nominal = CONDITIONS.get(condition, actual)
        if family in ("healthy_high", "healthy_low"):
            nominal = int(round(100 * float(condition.rsplit("_", 1)[1])))
        rows.append(dict(condition=condition, replicate=index, mask_family=family, nominal_loss_percent=nominal,
                         removed_sensor=dropped[0] if len(dropped) == 1 else "multiple" if dropped else "none",
                         channels_observed=int(kept.sum()), actual_loss_percent=actual,
                         dropped_channels="|".join(dropped), healthy_proxy_removed_sum=float(unique[~kept].sum())))
    return StudyDataset(**vars(data), plan=plan), pd.DataFrame(rows), proxy, correlation


class StudyTimesNet(TimesNetLocalScan):
    def scores(self, data, kept):
        if np.count_nonzero(~kept) == 1:
            return super().scores(data, kept)
        return self.block.scores(data, kept)[:, self.indices]


class PairedReconstruction:
    """Run a reconstruction once, then reduce native error over two channel supports."""

    def __init__(self, block, method):
        self.block = block
        self.method = method
        self.scorer, self.center, self.scale = block.models[method]
        self.common_extra = method in ("tranad", "cnn_ae_1d")
        self.columns = (method, f"{method}{LEGACY}")
        if self.common_extra:
            self.columns += (f"{method}{COMMON}",)

    def prepare(self, data):
        return self.block.prepare(data)

    @torch.inference_mode()
    def scores(self, data, kept):
        masked = data.copy()
        masked[:, ~kept, :] = 0
        scorer = self.scorer
        if self.method == "pca_spe":
            flat = masked.reshape(len(data), -1)
            prediction = scorer.state.inverse_transform(scorer.state.transform(flat)).reshape(masked.shape)
            error = np.square(masked - prediction)
            paired = np.column_stack((error[:, kept].mean((1, 2)), error.mean((1, 2))))
            return (np.log1p(paired.astype(np.float64)) - self.center) / self.scale

        network_input = masked
        inverse = None
        if scorer.scaler is not None:
            low, high = scorer.scaler
            spread = np.maximum(high - low, 1e-6)
            network_input = np.clip((masked - low) / spread, 0, 1).astype(np.float32)
            inverse = tuple(torch.as_tensor(v, device=scorer.device) for v in (low, spread))
        visible = torch.as_tensor(kept, device=scorer.device)
        chunks = []
        for start in range(0, len(data), scorer.batch):
            stop = start + scorer.batch
            batch = torch.as_tensor(network_input[start:stop], device=scorer.device)
            if self.method == "cnn_ae_1d":
                prediction = scorer.state(batch)
                error = (batch - prediction).abs()
            else:
                prediction = scorer.source.model_forward(self.method, scorer.state, batch)
                error = (batch - prediction).square()
            columns = [error[:, visible].mean((1, 2)), error.mean((1, 2))]
            if self.common_extra:
                standardized_prediction = prediction
                if inverse is not None:
                    low_tensor, spread_tensor = inverse
                    standardized_prediction = prediction * spread_tensor + low_tensor
                original = torch.as_tensor(masked[start:stop], device=scorer.device)
                columns.append((original[:, visible] - standardized_prediction[:, visible]).square().mean((1, 2)))
            chunks.append(torch.stack(columns, dim=1).cpu().numpy().astype(np.float64))
        transformed = np.log1p(np.concatenate(chunks))
        transformed[:, :2] = (transformed[:, :2] - self.center) / self.scale
        return transformed


def check_clean(data, block, scorer):
    if not isinstance(scorer, PairedReconstruction):
        return
    fit = data.part("reference")
    values = scorer.prepare(data.raw[fit])
    kept = np.ones(len(data.channels), dtype=bool)
    old = block.scores(*values, kept=kept)[:, 0]
    new = scorer.scores(*values, kept=kept)
    np.testing.assert_allclose(new[:, 0], new[:, 1], atol=5e-5, rtol=5e-5)
    np.testing.assert_allclose(new[:, 0], old, atol=5e-4, rtol=5e-4)


def save_weights(block, model, data, seed, folder):
    meta = dict(dataset=data.name, seed=seed, channels=list(data.channels), points=LENGTH, method=model)
    if model == "relative_energy":
        return
    if model == BASELINE:
        meta.update(backbone={k: v.detach().cpu() for k, v in block.detector.model.state_dict().items()},
                    adapter={k: v.detach().cpu() for k, v in block.audit.adapter.state_dict().items()},
                    config=vars(block.detector.model.configs), adapter_strength=float(block.audit.adapter.strength))
    else:
        scorer, center, scale = block.models[model]
        state = scorer.state
        meta.update(score_center=float(center), score_scale=float(scale),
                    config=architecture(scorer.source, model, len(data.channels), LENGTH))
        if model == "pca_spe":
            meta["pca"] = {name: torch.as_tensor(getattr(state, name))
                           for name in ("components_", "explained_variance_", "mean_")}
        else:
            meta["backbone"] = {k: v.detach().cpu() for k, v in state.state_dict().items()}
        if scorer.scaler is not None:
            meta["scaler"] = [torch.as_tensor(x) for x in scorer.scaler]
        if scorer.edges is not None:
            meta["edges"] = scorer.edges.detach().cpu()
    torch.save(meta, folder / "weights.tmp")
    (folder / "weights.tmp").replace(folder / "weights.pt")


def run_job(cli, data, seed, model, source, folder):
    start = perf_counter()
    print(f"RUN {data.name} {model} seed={seed} masks={len(data.plan)}", flush=True)
    block = start_model(data, seed, model, cli, source, folder)
    if model == BASELINE:
        scorer = StudyTimesNet(block)
    elif model in RECONSTRUCTION:
        scorer = PairedReconstruction(block, model)
    else:
        scorer = block
    check_clean(data, block, scorer)
    save_weights(block, model, data, seed, folder)
    original = evaluate(scorer, data, seed, folder)
    audit, states = score_reports(folder / "scores.csv.gz", data.name, seed, scorer.columns)
    frame = pd.concat([original, audit], ignore_index=True)
    states.to_csv(folder / "damage_metrics.csv", index=False)
    frame.to_csv(folder / "complete.tmp", index=False)
    (folder / "complete.tmp").replace(folder / "complete.csv")
    print(f"DONE {data.name} {model} seed={seed} seconds={perf_counter()-start:.1f}", flush=True)
    return frame, states


def method_columns(model):
    if model == BASELINE:
        return {BASELINE, PROPOSED}
    if model not in RECONSTRUCTION:
        return {model}
    names = {model, model + LEGACY}
    if model in ("tranad", "cnn_ae_1d"):
        names.add(model + COMMON)
    return names


def score_views(metrics):
    primary = metrics.loc[metrics.method.isin(METHODS)].copy()
    select = ["pca_spe", "moderntcn", BASELINE, "tranad" + COMMON, "cnn_ae_1d" + COMMON]
    common = metrics.loc[metrics.method.isin(select)].copy()
    common["method"] = common.method.str.removesuffix(COMMON)
    legacy = metrics.loc[metrics.method.str.endswith(LEGACY)].copy()
    legacy["method"] = legacy.method.str.removesuffix(LEGACY)
    return primary, common, legacy


def group_scores(primary, root):
    subset = primary.loc[primary.mask_family.ne("drop_one")]
    per_seed_keys = ["dataset", "method", "policy", "mask_family", "nominal_loss_percent", "seed"]
    quantities = [*METRICS, "auc_drop", "recall_low_fpr_drop", "correct_to_wrong"]
    seeds = subset.groupby(per_seed_keys, as_index=False)[quantities].mean()
    seeds.to_csv(root / "group_loss_by_seed.csv", index=False)
    stats = summarize(seeds, per_seed_keys[:-1], quantities)
    stats.to_csv(root / "group_loss_mean_sd.csv", index=False)
    for dataset, block in stats.loc[stats.policy.eq("same_mask")].groupby("dataset"):
        families = [name for name in ("random", "healthy_high", "healthy_low") if name in block.mask_family.values]
        if not families:
            continue
        fig, axes = plt.subplots(1, len(families), figsize=(12, 4), sharey=True, layout="constrained", squeeze=False)
        for ax, family in zip(axes[0], families, strict=True):
            view = block.loc[block.mask_family.isin(("clean", family))]
            for model in (BASELINE, PROPOSED, "relative_energy"):
                row = view.loc[view.method.eq(model)].sort_values("nominal_loss_percent")
                ax.errorbar(row.nominal_loss_percent, row.auc_mean, yerr=row.auc_std.fillna(0),
                            marker="o", label=NAMES[model], capsize=2)
            ax.set(title=family.replace("_", " "), xlabel="Channels removed (%)", xticks=[0, 10, 30, 50])
        axes[0, 0].set_ylabel("ROC-AUC")
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(dataset)
        save_figure(fig, root / "figures" / dataset / "03_group_loss_auc.png")


def write_study(root, metrics, states):
    names = ["dataset", "seed", "method"]
    metrics = add_clean_drop(metrics, ["auc", "recall_low_fpr"], [*names, "policy"])
    states = add_clean_drop(states, ["auc", "recall_low_fpr"], [*names, "score", "damage_state"])
    metrics.to_csv(root / "metrics_by_mask_seed.csv", index=False)
    states.to_csv(root / "damage_metrics_by_mask_seed.csv", index=False)
    primary, common, legacy = score_views(metrics)
    mask_keys = ["dataset", "method", *CASES, *MASK_FIELDS, "mask_family", "nominal_loss_percent", "dropped_channels"]
    metrics_list = [*METRICS, *DIAGNOSTICS, "auc_drop", "recall_low_fpr_drop"]
    summary = summarize(primary, [*mask_keys, "policy"], metrics_list)
    summary.to_csv(root / "sensor_summary_mean_sd.csv", index=False)
    primary_states = states.loc[states.method.isin(METHODS)]
    damage = summarize(primary_states, [*mask_keys, "score", "damage_state"], ["auc", "auc_drop", "recall_low_fpr"])
    damage.to_csv(root / "damage_sensor_summary_mean_sd.csv", index=False)
    summarize(common, [*mask_keys, "policy"], metrics_list).to_csv(root / "common_observed_mse_mean_sd.csv", index=False)

    pairs = compare_proposal(primary)
    pairs.to_csv(root / "clmm_vs_baselines_by_mask_seed.csv", index=False)
    pair_quantities = ["auc_gain", "auc_loss_avoided", "recall_low_fpr_gain", "fpr_gain"]
    summarize(pairs, ["dataset", *CASES, *MASK_FIELDS, "policy", "baseline"], pair_quantities).to_csv(
                  root / "clmm_vs_baselines_mean_sd.csv", index=False)
    labels = primary[["dataset", *CASES, "mask_family", "nominal_loss_percent"]].drop_duplicates()
    group_pairs = pairs.merge(labels, on=["dataset", *CASES], validate="many_to_one")
    grouped = ["dataset", "baseline", "policy", "mask_family", "nominal_loss_percent"]
    group_pairs = group_pairs.loc[group_pairs.mask_family.ne("drop_one")].groupby(
        [*grouped, "seed"], as_index=False)[pair_quantities].mean()
    summarize(group_pairs, grouped, pair_quantities).to_csv(root / "clmm_vs_baselines_group_mean_sd.csv", index=False)

    match = [*mask_keys, "seed", "policy"]
    control_metrics = ["auc", "recall_low_fpr", "fpr"]
    control = primary.loc[primary.method.isin(RECONSTRUCTION), [*match, *control_metrics]].merge(
        legacy[[*match, *control_metrics]], on=match, validate="one_to_one", suffixes=("_observed", "_all_slots"))
    if len(control) != len(legacy):
        raise ValueError("Paired pooling control has missing cases")
    delta = [f"{metric}_change" for metric in control_metrics]
    for metric, column in zip(control_metrics, delta, strict=True):
        control[column] = control[f"{metric}_observed"] - control[f"{metric}_all_slots"]
    control.to_csv(root / "observed_vs_all_slots_by_seed.csv", index=False)
    summarize(control, [*mask_keys, "policy"], delta).to_csv(root / "observed_vs_all_slots_mean_sd.csv", index=False)

    singles = summary.loc[summary.mask_family.eq("drop_one")].sort_values("auc_drop_mean", ascending=False)
    singles.drop_duplicates(["dataset", "method", "policy"]).to_csv(root / "worst_sensor_by_method.csv", index=False)
    proxy_comparison = []
    for dataset, table in singles.groupby("dataset"):
        features = pd.read_csv(root / "figures" / dataset / "healthy_sensor_priority.csv")
        table = table.merge(features, left_on="removed_sensor", right_on="sensor", validate="many_to_one")
        for (method, policy), group in table.groupby(["method", "policy"]):
            ranks = group[["healthy_conditional_variance", "auc_drop_mean"]].rank()
            proxy_comparison.append(dict(dataset=dataset, method=method, policy=policy, sensors=len(group),
                                         spearman_healthy_priority_vs_auc_drop=ranks.corr().iloc[0, 1]))
    pd.DataFrame(proxy_comparison).to_csv(root / "healthy_priority_vs_auc_drop.csv", index=False)
    group_scores(primary, root)
    plot_comparison(summary, damage, root)


def write_design(root, data, masks, proxy, corr):
    folder = root / "figures" / data.name
    folder.mkdir(parents=True, exist_ok=True)
    data.manifest.to_csv(folder / "window_manifest.csv", index=False)
    masks.to_csv(folder / "sensor_masks.csv", index=False)
    proxy.sort_values("healthy_priority_rank").to_csv(folder / "healthy_sensor_priority.csv", index=False)
    pd.DataFrame(corr, index=data.channels, columns=data.channels).rename_axis("sensor").to_csv(
        folder / "healthy_fit_channel_correlations.csv")
    export_inputs(data, folder, Normalizer.fit(data.raw[data.part("fit")]))
    e = pd.read_csv(folder / "energy_by_window_and_channel.csv.gz")
    energy = e.pivot(index=["sample_id", "record_id", "state", "label"], columns="channel", values="standardized_mean_square")
    total = energy.sum(axis=1).clip(lower=1e-12)
    frames = []
    for condition, index, kept in data.plan:
        retained = energy.loc[:, np.asarray(data.channels)[kept]].sum(axis=1)
        chunk = (retained / total).rename("retained_energy_fraction").reset_index()
        frames.append(chunk.assign(condition=condition, replicate=index, observed_mean_square=retained.to_numpy() / kept.sum()))
    pd.concat(frames, ignore_index=True).to_csv(folder / "energy_by_mask_window.csv.gz", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qugs-a", "hell-h5", "out", "baseline-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--datasets", nargs="+", choices=("QUGS", "HellBridge"), default=["QUGS", "HellBridge"])
    parser.add_argument("--singles-only", action="store_true")
    cli = parser.parse_args()
    if len(cli.seeds) != len(set(cli.seeds)) or len(cli.datasets) != len(set(cli.datasets)):
        parser.error("Use distinct seeds and datasets")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    cli.device, cli.epochs, cli.patience, cli.batch_size = "cuda", 50, 10, 48
    cli.clmm, cli.local_scan = True, True
    torch.set_num_threads(2)
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    cli.out.mkdir(parents=True, exist_ok=True)
    config = dict(protocol="q1350-observed-sensors-v1", source_commit=SOURCE, seeds=cli.seeds, datasets=cli.datasets,
                  methods=METHODS, window=LENGTH, qugs_a=str(cli.qugs_a), hell_h5=str(cli.hell_h5),
                  splits="QUGS A time blocks and HellBridge P2_NM_Z paper allocation", alpha=ALPHA,
                  train_batch=cli.batch_size, inference_batch=8, epochs=cli.epochs, patience=cli.patience,
                  grouped_masks=not cli.singles_only, priority="healthy fit conditional variance, correlation shrinkage=0.05",
                  scoring="observed-channel original residual; ScatterAD native latent score; Relative Energy observed",
                  policies=("same_mask", "clean_frozen", "two_tail"))
    path = cli.out / "protocol.json"
    serialized = json.dumps(config, indent=2, sort_keys=True)
    if path.exists() and path.read_text(encoding="utf-8") != serialized:
        raise ValueError(f"Different settings already exist in {cli.out}")
    path.write_text(serialized, encoding="utf-8")
    loaders = {"QUGS": lambda: load_qugs(cli.qugs_a), "HellBridge": lambda: load_hb(cli.hell_h5, cli.out)}
    metrics, states = [], []
    for dataset in cli.datasets:
        raw = loaders[dataset]()
        validate(raw)
        data, masks, proxy, corr = design(raw, grouped=not cli.singles_only)
        write_design(cli.out, data, masks, proxy, corr)
        print(f"{dataset} {data.raw.shape=} Hz={data.fs} masks={len(masks)}", flush=True)
        for seed in cli.seeds:
            for model in TRAINERS:
                if model in DETERMINISTIC and seed != cli.seeds[0]:
                    continue
                folder = cli.out / f"seed_{seed}" / dataset / model
                folder.mkdir(parents=True, exist_ok=True)
                saved = [folder / name for name in ("complete.csv", "damage_metrics.csv", "scores.csv.gz", "alarms_by_state.csv")]
                if model != "relative_energy":
                    saved.append(folder / "weights.pt")
                if model not in DETERMINISTIC:
                    saved.extend(folder / name for name in ("epoch_losses.csv", "checkpoints.csv"))
                if model == BASELINE:
                    saved.append(folder / "adapter_losses.csv")
                if all(path.is_file() for path in saved):
                    print(f"REUSE {dataset} {model} {seed}", flush=True)
                    frame, damage = (pd.read_csv(path, float_precision="round_trip") for path in saved[:2])
                else:
                    saved[0].unlink(missing_ok=True)
                    frame, damage = run_job(cli, data, seed, model, source, folder)
                expected = method_columns(model)
                if (set(frame.method) != expected or len(frame) != len(masks) * len(expected) * 3
                        or frame.duplicated([*CASES, "method", "policy"]).any()):
                    raise ValueError(f"Incomplete or duplicate results in {folder}")
                for collection, table in ((metrics, frame), (states, damage)):
                    combined = table.merge(masks, on=CASES, validate="many_to_one")
                    if len(combined) != len(table):
                        raise ValueError(f"Unknown cases in {folder}")
                    collection.append(combined)
                gc.collect()
                torch.cuda.empty_cache()
    write_study(cli.out, pd.concat(metrics, ignore_index=True), pd.concat(states, ignore_index=True))
    for filename in ("epoch_losses.csv", "adapter_losses.csv", "checkpoints.csv"):
        logs = [pd.read_csv(path) for path in sorted(cli.out.glob(f"seed_*/*/*/{filename}"))]
        pd.concat(logs, ignore_index=True).to_csv(cli.out / filename.replace(".csv", "_all.csv"), index=False)
    print(f"OBSERVED_SENSOR_STUDY_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
