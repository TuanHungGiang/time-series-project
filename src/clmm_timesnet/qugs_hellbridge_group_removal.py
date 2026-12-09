"""Whole-group sensor removal on QUGS A and HellBridge (protocol q1360-group-removal-v1).

Each fixed sensor group, and each pre-registered pair of groups, is removed entirely at test time and
compared with size-matched random masks. Training, scoring and calibration reuse the q1350 observed-sensor
runner unchanged. See docs/protocol_qugs_hellbridge_group_removal.md.
"""

import argparse
import gc
import hashlib
import importlib
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from .qugs_hellbridge_benchmark import ALPHA, LENGTH, METRICS, SEEDS, load_hb, load_qugs, plt, save_figure, validate
from . import qugs_hellbridge_observed_sensors as observed
from .qugs_hellbridge_observed_sensors import StudyDataset, StudyTimesNet, method_columns, run_job
from .qugs_hellbridge_sensor_baselines import DETERMINISTIC, PROPOSED, SOURCE, TRAINERS
from .qugs_hellbridge_single_sensor import BASELINE, CASES, add_clean_drop, summarize

PROTOCOL = "q1360-group-removal-v1"
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "experiments" / "sensor_groups_q1360.json"
MODELS = TRAINERS  # includes the training-free Relative Energy control
PRIMARY = "two_tail"
CONTROLS = 20
BOOTSTRAP = 1000
SIGNIFICANCE = .05
MIN_POSITIVE_SEEDS = 8
REGION_PAIRS = {"HellBridge": ("section", "adjacent"), "QUGS": ("cluster", "all")}
EXPECTED_TOP = {("QUGS", "cluster"): {"C5", "C6"}, ("HellBridge", "section"): {"S8", "S3", "S2"}}


# ---------------------------------------------------------------- design

def control_rng(dataset, size):
    token = f"q1360-group-control/{dataset}/{size}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], "little"))


def random_controls(dataset, channels, size, forbidden, count=CONTROLS):
    """Cut each fresh permutation into blocks of `size`, so channels are removed (nearly) equally often."""
    rng = control_rng(dataset, size)
    chosen, seen = [], set(forbidden)
    while len(chosen) < count:
        order = rng.permutation(channels)
        for start in range(0, channels - size + 1, size):
            key = frozenset(order[start:start + size].tolist())
            if key in seen:
                continue
            seen.add(key)
            chosen.append(sorted(key))
            if len(chosen) == count:
                break
    return chosen


def progressive_removals(dataset, channels, config, groupings, unique):
    """Nested masks: remove whole groups one after another, up to a fixed loss, in pre-stated orders."""
    setting = config.get("progressive", {}).get(dataset)
    if not setting:
        return []
    index = {name: i for i, name in enumerate(channels)}
    groups = groupings[setting["grouping"]]
    names = list(groups)
    orders = {"span_forward": names}
    if unique is not None:
        level = {g: float(np.mean([unique[index[s]] for s in groups[g]])) for g in names}
        orders["redundant_first"] = sorted(names, key=lambda g: (level[g], names.index(g)))
    rng = control_rng(dataset, 10_000)
    permutations = [(f"random", i, [names[j] for j in rng.permutation(len(names))])
                    for i in range(1, config["progressive"]["random_orders"] + 1)]
    plan = [(name, 0, order) for name, order in orders.items()] + permutations
    removals = []
    for name, replicate, order in plan:
        members = []
        for step, group in enumerate(order, start=1):
            members = members + groups[group]
            if 100 * len(members) / len(channels) > setting["max_loss_percent"] + 1e-9:
                break
            removals.append((f"prog|{name}|k{step}", replicate, "progressive", name, f"k{step}", list(members)))
    return removals


def healthy_conditional_variance(data, shrinkage=.05):
    """Unique variance of each channel given the others, from healthy fit windows only."""
    c = len(data.channels)
    x = data.raw[data.part("fit")].transpose(0, 2, 1).reshape(-1, c)
    correlation = np.nan_to_num(np.corrcoef(x, rowvar=False))
    np.fill_diagonal(correlation, 1.)
    return 1 / np.diag(np.linalg.inv((1 - shrinkage) * correlation + shrinkage * np.eye(c)))


def group_plan(dataset, channels, config, unique=None):
    """Return [(condition, replicate, kept)] and a mask table with group labels."""
    index = {name: i for i, name in enumerate(channels)}
    groupings = config["groups"][dataset]
    removals = []  # (condition, replicate, family, grouping, label, members)
    for grouping, groups in groupings.items():
        for label, members in groups.items():
            missing = set(members) - set(index)
            if missing:
                raise ValueError(f"{dataset}/{grouping}/{label}: unknown channels {sorted(missing)}")
            removals.append((f"group|{grouping}|{label}", 0, "group", grouping, label, members))
    grouping, rule = REGION_PAIRS[dataset]
    names = list(groupings[grouping])
    pairs = zip(names, names[1:]) if rule == "adjacent" else combinations(names, 2)
    for a, b in pairs:
        members = groupings[grouping][a] + groupings[grouping][b]
        removals.append((f"pair|{grouping}|{a}+{b}", 0, "pair", grouping, f"{a}+{b}", members))

    structured = {frozenset(index[s] for s in members) for *_, members in removals}
    sizes = sorted({len(members) for *_, members in removals})
    for size in sizes:
        for replicate, picked in enumerate(random_controls(dataset, len(channels), size, structured), start=1):
            removals.append((f"random|n{size}", replicate, "random", "control", f"n{size}",
                             [channels[i] for i in picked]))

    removals.extend(progressive_removals(dataset, channels, config, groupings, unique))

    plan = [("clean", 0, np.ones(len(channels), dtype=bool))]
    rows = [dict(condition="clean", replicate=0, mask_family="clean", grouping="none", group="none",
                 removed_count=0, channels_observed=len(channels), actual_loss_percent=0.,
                 dropped_channels="")]
    for condition, replicate, family, grouping, label, members in removals:
        kept = np.ones(len(channels), dtype=bool)
        kept[[index[s] for s in members]] = False
        if kept.sum() < 1:
            raise ValueError(f"{condition} removes every channel")
        plan.append((condition, replicate, kept))
        rows.append(dict(condition=condition, replicate=replicate, mask_family=family, grouping=grouping,
                         group=label, removed_count=int((~kept).sum()), channels_observed=int(kept.sum()),
                         actual_loss_percent=100 * float((~kept).mean()),
                         dropped_channels="|".join(np.asarray(channels)[~kept])))
    masks = pd.DataFrame(rows)
    if masks.duplicated(CASES).any():
        raise ValueError("Duplicate mask identifiers")
    return plan, masks


class GroupTimesNet(StudyTimesNet):
    """Local Scan head with a healthy-only gain centre fitted for every distinct group mask.

    The q1350 head stored centres only for the 10/30/50% loss counts. Group masks have other sizes, and masks
    of equal size remove different channels, so each mask gets its own centre from healthy reference windows.
    """

    @torch.no_grad()
    def scores(self, data, kept):
        missing = int((~kept).sum())
        if missing < 2:
            return super().scores(data, kept)
        audit = self.block.audit
        key = kept.tobytes()
        cache = self.__dict__.setdefault("group_centers", {})
        if key not in cache:
            mask = torch.as_tensor(kept, device=audit.detector.device)
            gains = np.concatenate([audit.batch_signals(chunk, mask)[2]
                                    for chunk in audit.healthy.split(audit.detector.batch_size)])
            cache[key] = np.median(gains, axis=0)
        previous = audit.centers.get(missing)
        audit.centers[missing] = np.zeros(len(kept))
        audit.centers[missing][kept] = cache[key]
        try:
            return self.block.scores(data, kept)[:, self.indices]
        finally:
            if previous is None:
                del audit.centers[missing]
            else:
                audit.centers[missing] = previous


# ---------------------------------------------------------------- diagnostics

def score_shift(scores_path, columns):
    """Median change of the two-tail score from complete input, for healthy and damaged test windows."""
    frame = pd.read_csv(scores_path, float_precision="round_trip")
    rows = []
    clean_test = None
    for (condition, replicate), part in frame.groupby(CASES, sort=False):
        cal = part.loc[part.split.eq("val")]
        test = part.loc[part.split.eq("test")].set_index("sample_id")
        two_tail = pd.DataFrame({m: (test[m] - cal[m].median()).abs() for m in columns})
        if condition == "clean":
            clean_test = two_tail
        change = two_tail - clean_test.loc[two_tail.index]
        for method in columns:
            for label, name in ((0, "healthy"), (1, "damaged")):
                chosen = test.label.eq(label)
                rows.append(dict(condition=condition, replicate=replicate, method=method, windows=name,
                                 median_score_change=float(change.loc[chosen, method].median()),
                                 median_score=float(two_tail.loc[chosen, method].median())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- endpoints

SIGNS = np.array(list(product((1., -1.), repeat=10)))


def sign_flip_p(values):
    values = np.asarray(values, float)
    if len(values) < 2 or np.allclose(values, 0):
        return np.nan
    if len(values) <= 10:
        signs = SIGNS[:, :len(values)] if len(values) == 10 else np.array(list(product((1., -1.), repeat=len(values))))
        null = np.abs((signs * values).mean(axis=1))
        return float((null >= abs(values.mean()) - 1e-12).mean())
    rng = np.random.default_rng(0)
    null = np.abs((rng.choice((1., -1.), (20000, len(values))) * values).mean(axis=1))
    return float((null >= abs(values.mean()) - 1e-12).mean())


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if len(ok):
        order = ok[np.argsort(p[ok])]
        ranked = p[order] * len(ok) / np.arange(1, len(ok) + 1)
        q[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return q


def excess_drops(metrics):
    """E1 per seed: AUC drop of a group or pair minus the mean drop of size-matched random masks."""
    control = (metrics.loc[metrics.mask_family.eq("random")]
               .groupby(["dataset", "method", "policy", "seed", "removed_count"], as_index=False)
               .agg(control_auc_drop=("auc_drop", "mean"), control_masks=("auc_drop", "size")))
    structured = metrics.loc[metrics.mask_family.isin(("group", "pair"))]
    table = structured.merge(control, on=["dataset", "method", "policy", "seed", "removed_count"],
                             validate="many_to_one")
    if len(table) != len(structured):
        raise ValueError("A group size has no random controls")
    table["excess_auc_drop"] = table.auc_drop - table.control_auc_drop
    return table


def endpoint_e1(excess):
    keys = ["dataset", "method", "policy", "mask_family", "grouping", "group", "removed_count"]
    rows = []
    for key, part in excess.groupby(keys, sort=False):
        values = part.excess_auc_drop.to_numpy()
        rows.append(dict(zip(keys, key), seeds=len(values), auc_mean=part.auc.mean(),
                         auc_drop_mean=part.auc_drop.mean(), control_auc_drop_mean=part.control_auc_drop.mean(),
                         excess_mean=values.mean(), excess_sd=values.std(ddof=1) if len(values) > 1 else np.nan,
                         positive_seeds=int((values > 0).sum()), p_sign_flip=sign_flip_p(values)))
    table = pd.DataFrame(rows)
    table["q_bh"] = table.groupby(["dataset", "method", "policy", "mask_family", "grouping"]).p_sign_flip.transform(bh)
    table["matters"] = (table.q_bh < SIGNIFICANCE) & (table.excess_mean > 0) & (table.positive_seeds >= MIN_POSITIVE_SEEDS)
    return table


def endpoint_e2(excess, rng):
    rows = []
    single = excess.loc[excess.mask_family.eq("group")]
    for (dataset, method, policy, grouping), part in single.groupby(["dataset", "method", "policy", "grouping"]):
        wide = part.pivot(index="seed", columns="group", values="excess_auc_drop")
        top = wide.mean().idxmax()
        if len(wide) > 1:
            draws = rng.integers(0, len(wide), (BOOTSTRAP, len(wide)))
            winners = pd.Series([wide.iloc[d].mean().idxmax() for d in draws]).value_counts(normalize=True)
        else:
            winners = pd.Series({top: np.nan})
        rows.append(dict(dataset=dataset, method=method, policy=policy, grouping=grouping, top_group=top,
                         top_excess_mean=wide.mean().max(), bootstrap_probability=winners.get(top, 0.),
                         runner_up=wide.mean().drop(top).idxmax() if wide.shape[1] > 1 else None))
    return pd.DataFrame(rows)


def endpoint_e3(metrics):
    single = metrics.loc[metrics.mask_family.eq("group")].copy()
    single["retention"] = (single.auc - .5) / (single.auc_clean - .5)
    worst = (single.groupby(["dataset", "method", "policy", "grouping", "seed"], as_index=False)
             .agg(worst_retention=("retention", "min"), worst_auc=("auc", "min")))
    summary = summarize(worst, ["dataset", "method", "policy", "grouping"], ["worst_retention", "worst_auc"])
    ours = worst.loc[worst.method.eq(PROPOSED)]
    paired = ours.merge(worst.loc[worst.method.eq(BASELINE)], on=["dataset", "policy", "grouping", "seed"],
                        suffixes=("", "_timesnet"), validate="one_to_one")
    paired["retention_gain"] = paired.worst_retention - paired.worst_retention_timesnet
    rows = []
    for key, part in paired.groupby(["dataset", "policy", "grouping"]):
        rows.append(dict(zip(["dataset", "policy", "grouping"], key), seeds=len(part),
                         retention_gain_mean=part.retention_gain.mean(), retention_gain_sd=part.retention_gain.std(ddof=1),
                         positive_seeds=int((part.retention_gain > 0).sum()),
                         p_sign_flip=sign_flip_p(part.retention_gain.to_numpy())))
    return summary, pd.DataFrame(rows)


def endpoint_e4(excess):
    single = excess.loc[excess.mask_family.eq("group"), ["dataset", "method", "policy", "grouping", "group", "seed",
                                                          "excess_auc_drop"]]
    pairs = excess.loc[excess.mask_family.eq("pair")].copy()
    parts = pairs.group.str.split("+", expand=True).rename(columns={0: "group_a", 1: "group_b"})
    pairs = pairs.join(parts)
    keys = ["dataset", "method", "policy", "grouping", "seed"]
    for side in ("a", "b"):
        pairs = pairs.merge(single.rename(columns={"group": f"group_{side}", "excess_auc_drop": f"excess_{side}"}),
                            on=[*keys, f"group_{side}"], validate="many_to_one")
    pairs["interaction"] = pairs.excess_auc_drop - pairs.excess_a - pairs.excess_b
    rows = []
    for key, part in pairs.groupby(["dataset", "method", "policy", "grouping", "group"], sort=False):
        rows.append(dict(zip(["dataset", "method", "policy", "grouping", "pair"], key), seeds=len(part),
                         excess_mean=part.excess_auc_drop.mean(), interaction_mean=part.interaction.mean(),
                         interaction_sd=part.interaction.std(ddof=1) if len(part) > 1 else np.nan,
                         p_interaction=sign_flip_p(part.interaction.to_numpy())))
    return pd.DataFrame(rows)


def endpoint_e5(e1, e2):
    agreement = []
    single = e1.loc[e1.mask_family.eq("group")]
    for (dataset, policy, grouping), part in single.groupby(["dataset", "policy", "grouping"]):
        wide = part.pivot(index="group", columns="method", values="excess_mean")
        corr = wide.rank().corr()
        for a, b in combinations(wide.columns, 2):
            agreement.append(dict(dataset=dataset, policy=policy, grouping=grouping, method_a=a, method_b=b,
                                  spearman=corr.loc[a, b], groups=len(wide)))
    checks = []
    primary = e2.loc[e2.policy.eq(PRIMARY)]
    for (dataset, grouping), expected in EXPECTED_TOP.items():
        row = primary.loc[primary.dataset.eq(dataset) & primary.grouping.eq(grouping) & primary.method.eq(BASELINE)]
        if len(row):
            top = row.top_group.iloc[0]
            checks.append(dict(dataset=dataset, grouping=grouping, method=BASELINE, expectation=f"top in {sorted(expected)}",
                               observed=top, holds=top in expected))
    ours = e1.loc[e1.policy.eq(PRIMARY) & e1.method.eq(PROPOSED) & e1.mask_family.eq("group")]
    for dataset, part in ours.groupby("dataset"):
        hits = part.loc[(part.q_bh < SIGNIFICANCE) & (part.excess_mean > 0)]
        checks.append(dict(dataset=dataset, grouping="all", method=PROPOSED, expectation="no group with q<0.05",
                           observed="|".join(hits.grouping + ":" + hits.group) or "none", holds=hits.empty))
    return pd.DataFrame(agreement), pd.DataFrame(checks)


# ---------------------------------------------------------------- figures

DIVERGING = ["#1b64be", "#84b9f3", "#efefef", "#f39a9a", "#c4282a"]
ORDER = [PROPOSED, BASELINE, "tranad", "moderntcn", "cnn_ae_1d", "scatterad", "pca_spe"]
LABELS = {PROPOSED: "CLMM+LS", BASELINE: "TimesNet", "tranad": "TranAD", "moderntcn": "ModernTCN",
          "cnn_ae_1d": "CNN-AE 1D", "scatterad": "ScatterAD", "pca_spe": "PCA-SPE"}


def plot_heatmap(e1, dataset, family, grouping, folder):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    part = e1.loc[e1.dataset.eq(dataset) & e1.policy.eq(PRIMARY) & e1.mask_family.eq(family) & e1.grouping.eq(grouping)]
    if part.empty:
        return
    groups = list(dict.fromkeys(part.group))
    models = [m for m in ORDER if m in set(part.method)]
    value = part.pivot(index="method", columns="group", values="excess_mean").loc[models, groups] * 100
    flag = part.pivot(index="method", columns="group", values="matters").loc[models, groups]
    lim = max(float(np.nanmax(np.abs(value.values))), .5)
    fig, ax = plt.subplots(figsize=(.62 * len(groups) + 2.2, .42 * len(models) + 1.7))
    image = ax.imshow(value.values, cmap=LinearSegmentedColormap.from_list("d", DIVERGING),
                      norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for r in range(len(models)):
        best = int(np.nanargmax(value.values[r]))
        ax.add_patch(plt.Rectangle((best - .5, r - .5), 1, 1, fill=False, ec="#1f1f1f", lw=1.4))
        for c in range(len(groups)):
            v = value.iat[r, c]
            ax.text(c, r, f"{v:.1f}{'*' if flag.iat[r, c] else ''}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > .6 * lim else "#1f1f1f")
    ax.set_xticks(range(len(groups)), groups, rotation=45 if family == "pair" else 0, ha="right" if family == "pair" else "center")
    ax.set_yticks(range(len(models)), [LABELS[m] for m in models])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{dataset} {grouping} {family}: AUC drop beyond size-matched random loss (x100)\n"
                 "red = worse than random loss; * = q<0.05 and >=8/10 seeds; box = largest per model",
                 fontsize=9, loc="left")
    bar = fig.colorbar(image, ax=ax, fraction=.035, pad=.02)
    bar.set_label("excess ΔAUC x100")
    bar.outline.set_visible(False)
    save_figure(fig, folder / f"{dataset}_{grouping}_{family}_excess_heatmap.png")


def plot_bars(excess, dataset, grouping, folder):
    part = excess.loc[excess.dataset.eq(dataset) & excess.policy.eq(PRIMARY) & excess.mask_family.eq("group")
                      & excess.grouping.eq(grouping) & excess.method.isin((PROPOSED, BASELINE))]
    if part.empty:
        return
    groups = list(dict.fromkeys(part.group))
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(.55 * len(groups) + 2.6, 3.0))
    ax.axhline(0, color="#6b6b6b", lw=.8)
    for j, (method, color) in enumerate(((PROPOSED, "#257de0"), (BASELINE, "#f47230"))):
        stats = part.loc[part.method.eq(method)].groupby("group").excess_auc_drop.agg(["mean", "std"]).loc[groups] * 100
        position = x + (j - .5) * .4
        ax.bar(position, stats["mean"], .38, color=color, label=LABELS[method], edgecolor="white", lw=1)
        ax.errorbar(position, stats["mean"], yerr=stats["std"], fmt="none", ecolor="#1f1f1f", elinewidth=.9, capsize=2)
    ax.set_xticks(x, groups)
    ax.set_ylabel("excess ΔAUC x100 (mean ± SD over seeds)")
    ax.yaxis.grid(True, color="#e6e6e6", lw=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    ax.set_title(f"{dataset} {grouping}: whole-group removal beyond random loss", fontsize=9, loc="left")
    save_figure(fig, folder / f"{dataset}_{grouping}_group_bars.png")


def plot_shift(shift, dataset, folder):
    part = shift.loc[shift.dataset.eq(dataset) & shift.method.isin((PROPOSED, BASELINE)) & shift.condition.ne("clean")]
    if part.empty:
        return
    part = part.assign(size=part.removed_count)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, method in zip(axes, (PROPOSED, BASELINE)):
        view = part.loc[part.method.eq(method)].groupby(["size", "windows"]).median_score_change.median().unstack()
        for column, color in (("healthy", "#00b894"), ("damaged", "#ec4647")):
            if column in view:
                ax.plot(view.index, view[column], marker="o", color=color, lw=2, label=f"{column} test windows")
        ax.axhline(0, color="#6b6b6b", lw=.8)
        ax.set(title=LABELS[method], xlabel="channels removed")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("median two-tail score change")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{dataset}: why AUC moves after sensor loss (median over masks and seeds)", fontsize=9)
    save_figure(fig, folder / f"{dataset}_score_shift.png")


# ---------------------------------------------------------------- study tables

def write_study(root, metrics, shift, config):
    names = ["dataset", "seed", "method", "policy"]
    metrics = add_clean_drop(metrics, ["auc", "recall_low_fpr", "fpr"], names)
    metrics.to_csv(root / "metrics_by_mask_seed.csv", index=False)
    summarize(metrics, ["dataset", "method", "policy", *CASES, "mask_family", "grouping", "group", "removed_count"],
              [*METRICS, "auc_drop", "fpr_drop"]).to_csv(root / "mask_summary_mean_sd.csv", index=False)
    rng = np.random.default_rng(20261208)
    excess = excess_drops(metrics)
    excess.to_csv(root / "excess_drop_by_seed.csv", index=False)
    e1 = endpoint_e1(excess)
    e2 = endpoint_e2(excess, rng)
    e3_summary, e3_paired = endpoint_e3(metrics)
    e4 = endpoint_e4(excess)
    e5_agreement, e5_checks = endpoint_e5(e1, e2)
    for name, table in (("E1_excess_drop", e1), ("E2_top_group", e2), ("E3_worst_group_retention", e3_summary),
                        ("E3_retention_clmm_vs_timesnet", e3_paired), ("E4_region_pairs", e4),
                        ("E5_model_agreement", e5_agreement), ("E5_prestated_checks", e5_checks)):
        table.to_csv(root / f"{name}.csv", index=False)
    shift.to_csv(root / "score_shift_by_mask_seed.csv", index=False)
    absolute = metrics.loc[metrics.mask_family.isin(("group", "pair", "random", "progressive", "clean"))]
    absolute.groupby(["dataset", "method", "policy", "mask_family", "grouping", "group", "removed_count", "seed"],
                     as_index=False)[["auc", "recall_low_fpr", "fpr"]].mean().groupby(
        ["dataset", "method", "policy", "mask_family", "grouping", "group", "removed_count"], as_index=False)[
        ["auc", "recall_low_fpr", "fpr"]].agg(["mean", "std"]).pipe(
        lambda t: t.set_axis(["_".join(c).strip("_") for c in t.columns], axis=1)).to_csv(
        root / "absolute_metrics_by_mask_family.csv", index=False)
    folder = root / "figures"
    for dataset, groupings in config["groups"].items():
        if dataset not in set(metrics.dataset):
            continue
        for grouping in groupings:
            plot_heatmap(e1, dataset, "group", grouping, folder)
            plot_bars(excess, dataset, grouping, folder)
        plot_heatmap(e1, dataset, "pair", REGION_PAIRS[dataset][0], folder)
        plot_shift(shift, dataset, folder)
    print(e5_checks.to_string(index=False), flush=True)


# ---------------------------------------------------------------- main

def expected_files(folder, model):
    saved = [folder / name for name in ("complete.csv", "damage_metrics.csv", "scores.csv.gz", "alarms_by_state.csv",
                                        "weights.pt", "score_shift.csv")]
    if model not in DETERMINISTIC:
        saved.extend(folder / name for name in ("epoch_losses.csv", "checkpoints.csv"))
    if model == BASELINE:
        saved.append(folder / "adapter_losses.csv")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qugs-a", "hell-h5", "out", "baseline-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--groups", type=Path, default=CONFIG)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--datasets", nargs="+", choices=("QUGS", "HellBridge"), default=["QUGS", "HellBridge"])
    cli = parser.parse_args()
    if len(cli.seeds) != len(set(cli.seeds)) or len(cli.datasets) != len(set(cli.datasets)):
        parser.error("Use distinct seeds and datasets")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    config = json.loads(cli.groups.read_text(encoding="utf-8"))
    if config["protocol"] != PROTOCOL:
        raise ValueError(f"Group file is for {config['protocol']}, not {PROTOCOL}")
    cli.device, cli.epochs, cli.patience, cli.batch_size = "cuda", 50, 10, 48
    cli.clmm, cli.local_scan = True, True
    observed.StudyTimesNet = GroupTimesNet
    torch.set_num_threads(2)
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    cli.out.mkdir(parents=True, exist_ok=True)
    settings = dict(protocol=PROTOCOL, source_commit=SOURCE, seeds=cli.seeds, datasets=cli.datasets, methods=MODELS,
                    proposed=PROPOSED, window=LENGTH, alpha=ALPHA, train_batch=cli.batch_size, inference_batch=8,
                    epochs=cli.epochs, patience=cli.patience, primary_policy=PRIMARY, controls_per_size=CONTROLS,
                    groups=config["groups"], region_pairs=REGION_PAIRS, qugs_a=str(cli.qugs_a), hell_h5=str(cli.hell_h5),
                    training="retrained with the q1350 seeds and settings; masks act only at test time")
    path = cli.out / "protocol.json"
    serialized = json.dumps(settings, indent=2, sort_keys=True)
    if path.exists() and path.read_text(encoding="utf-8") != serialized:
        raise ValueError(f"Different settings already exist in {cli.out}")
    path.write_text(serialized, encoding="utf-8")

    loaders = {"QUGS": lambda: load_qugs(cli.qugs_a), "HellBridge": lambda: load_hb(cli.hell_h5, cli.out)}
    metrics, shifts = [], []
    for dataset in cli.datasets:
        raw = loaders[dataset]()
        validate(raw)
        unique = healthy_conditional_variance(StudyDataset(**vars(raw), plan=[]))
        plan, masks = group_plan(dataset, list(raw.channels), config, unique)
        data = StudyDataset(**vars(raw), plan=plan)
        design = cli.out / "figures" / dataset
        design.mkdir(parents=True, exist_ok=True)
        masks.to_csv(design / "group_masks.csv", index=False)
        data.manifest.to_csv(design / "window_manifest.csv", index=False)
        print(f"{dataset} {data.raw.shape=} masks={len(masks)} "
              f"{masks.mask_family.value_counts().to_dict()}", flush=True)
        for seed in cli.seeds:
            for model in MODELS:
                if model in DETERMINISTIC and seed != cli.seeds[0]:
                    continue
                folder = cli.out / f"seed_{seed}" / dataset / model
                folder.mkdir(parents=True, exist_ok=True)
                saved = expected_files(folder, model)
                expected = method_columns(model)
                if all(p.is_file() for p in saved):
                    print(f"REUSE {dataset} {model} {seed}", flush=True)
                    frame = pd.read_csv(saved[0], float_precision="round_trip")
                else:
                    saved[0].unlink(missing_ok=True)
                    frame, _ = run_job(cli, data, seed, model, source, folder)
                    score_shift(folder / "scores.csv.gz", sorted(expected)).to_csv(folder / "score_shift.csv", index=False)
                if (set(frame.method) != expected or len(frame) != len(masks) * len(expected) * 3
                        or frame.duplicated([*CASES, "method", "policy"]).any()):
                    raise ValueError(f"Incomplete or duplicate results in {folder}")
                labels = masks.drop(columns="dropped_channels")
                metrics.append(frame.merge(labels, on=CASES, validate="many_to_one"))
                shift = pd.read_csv(folder / "score_shift.csv").merge(labels, on=CASES, validate="many_to_one")
                shifts.append(shift.assign(dataset=dataset, seed=seed))
                gc.collect()
                torch.cuda.empty_cache()
    keep = pd.concat(metrics, ignore_index=True)
    keep = keep.loc[keep.method.isin((*MODELS, PROPOSED))]
    write_study(cli.out, keep, pd.concat(shifts, ignore_index=True), config)
    print(f"GROUP_REMOVAL_STUDY_COMPLETE {cli.out}", flush=True)


if __name__ == "__main__":
    main()
