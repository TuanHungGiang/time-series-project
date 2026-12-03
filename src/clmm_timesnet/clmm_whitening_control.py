"""Negative controls for residual whitening and figure outputs (docs/en/protocol_clmm_whitening_control.md).

The scores of ``clmm_head_split`` are kept unchanged; two base-reconstruction scores are added:
``e_diag`` (per-sensor standardisation only) and ``e_perm`` (healthy correlation with permuted sensor order).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import clmm_head_split as hs

CONTROL = ("e_diag", "e_perm")
HEADS = (*hs.HEADS, *CONTROL)
PERM_SEED = 20271201
R3 = {"R3a_correlation": ("e_native", "e_diag"),
      "R3b_correct_structure": ("e_native", "e_perm"),
      "R3c_scaling": ("e_diag", "timesnet_native")}
FIXED_HEADS = ("timesnet_native", "adapter_mse", "e_adapter", "e_native", "e_diag", "e_perm")
FIG_HEADS = ("timesnet_native", "e_native", "paper_clmm")
FIG_LABELS = {"timesnet_native": "TimesNet (pooled MSE)", "e_native": "Whitened residual E",
              "paper_clmm": "CLMM-Net (paper protocol)"}
FIG_CONDITIONS = ("clean", "sensor_0.50")
COND_LABELS = {"clean": "complete input", "sensor_0.50": "50% sensor loss"}
BOOT_PAIRS = (("e_native", "timesnet_native"), ("paper_clmm", "timesnet_native"))
COLORS = ("#257de0", "#f47230", "#00b894")  # dataviz categorical slots 1-3, validated (light)
GRID = np.round(np.arange(-3.0, 8.0001, 0.05), 2)


def derangement(kept):
    """Fixed sensor permutation without fixed points for one availability mask."""
    idx = np.flatnonzero(kept)
    n = len(idx)
    if n < 2:
        return np.arange(n)
    rng = np.random.default_rng([PERM_SEED, *idx.tolist()])
    while True:
        perm = rng.permutation(n)
        if not (perm == np.arange(n)).any():
            return perm


def control_classes():
    import torch

    from .hellbridge_spectral_kaggle import healthy_scale, residual_energies

    head_split, _ = hs.head_split_classes()

    class Control(head_split):
        def reference_audit(self, reference, group, args):
            super().reference_audit(reference, group, args)
            self.columns = (*self.columns, *CONTROL)
            self.control_references = {}

        def control_reference(self, kept, mask):
            key = tuple(bool(k) for k in kept)
            if key not in self.control_references:
                center, deviation, factor = self.native_reference(kept, mask)[0]
                corr = factor @ factor.T
                perm = torch.as_tensor(derangement(kept), device=corr.device)
                metrics = {
                    "e_diag": (center, deviation, torch.eye(len(center), device=corr.device, dtype=corr.dtype)),
                    "e_perm": (center, deviation, torch.linalg.cholesky(corr[perm][:, perm])),
                }
                size = self.detector.batch_size
                refs = {}
                for name, whitening in metrics.items():
                    energies = torch.cat([residual_energies(self.base_residual(c, mask), whitening)
                                          for c in self.healthy.split(size)]).cpu().numpy()[:, 1]
                    refs[name] = (whitening, *healthy_scale(energies))
                self.control_references[key] = refs
            return self.control_references[key]

        @torch.no_grad()
        def scores(self, data, kept):
            kept = np.asarray(kept, dtype=bool)
            base = super().scores(data, kept)
            device = self.detector.device
            mask = torch.as_tensor(kept, device=device)
            refs = self.control_reference(kept, mask)
            residuals = [self.base_residual(c, mask)
                         for c in torch.as_tensor(data, device=device).split(self.detector.batch_size)]
            extra = []
            for name in CONTROL:
                whitening, center, scale = refs[name]
                energies = torch.cat([residual_energies(r, whitening) for r in residuals]).cpu().numpy()[:, 1]
                extra.append((energies - center) / scale)
            return np.column_stack((base, *extra))

    class Z24Control(Control):
        def reference_audit(self, reference, group, args):
            super().reference_audit(reference, group, args)
            self.pick = [self.columns.index(m) for m in HEADS]
            self.columns = (*HEADS, *(f"{m}_lower_raw" for m in hs.GAIN_HEADS))

        def scores(self, data, kept):
            upper = super().scores(data, kept)[:, self.pick]
            bonus = upper[:, HEADS.index("clmm_gain_old")] - upper[:, HEADS.index("adapter_mse")]
            lower = upper[:, [HEADS.index(m) for m in hs.GAIN_HEADS]] - 2 * bonus[:, None]
            return np.column_stack((upper, lower))

    return Control, Z24Control


def run_dataset(dataset, cli, seed, out, device):
    from .mask_pair_block import evaluate, run_hellbridge, run_z24

    hb_cls, z24_cls = control_classes()
    common = dict(seed=seed, epochs=5, adapter_epochs=8, batch_size=8, strength=.50, gain_weight=.25,
                  replicates=tuple(range(300, 305)), layer_probe=False, train_log=[], reference_log=[],
                  residual_whitening=True)
    if dataset == "HellBridge":
        args = argparse.Namespace(hell_h5=cli.hell_h5, segment_consensus=True, **common)
        rows, masks, fits = run_hellbridge(args, device, out, make_block=hb_cls)
        metrics = evaluate("HellBridge", rows, masks, fits, out, methods=HEADS)
        from .hellbridge_spectral_kaggle import calibration_report
        alerts, _ = calibration_report(out / "scores.csv.gz", HEADS)
        alerts.to_csv(out / "calibration_by_mask.csv", index=False)
    else:
        args = argparse.Namespace(z24_root=cli.z24_root, z24_windows=8, segment_consensus=False, **common)
        rows, masks, fits = run_z24(args, device, make_block=z24_cls)
        sign = hs.orient_z24(rows)
        metrics = evaluate("Z24", rows, masks, fits, out, methods=HEADS, share_native_direction=True)
        (out / "score_tail.txt").write_text("upper\n" if sign == 1 else "lower\n", encoding="utf-8")
    return metrics


# ---------------------------------------------------------------- R3 (seed-level contrasts)

def analyse_r3(per_seed):
    rng = np.random.default_rng(20270905)
    auc = per_seed.pivot_table(index=["dataset", "seed", "condition"], columns="method", values="auc")
    rows = []
    for dataset in sorted(per_seed.dataset.unique()):
        a = auc.xs(dataset, level="dataset")
        for cond in hs.CONDITIONS:
            if cond not in a.index.get_level_values("condition"):
                continue
            sub = a.xs(cond, level="condition")
            for name, (left, right) in R3.items():
                if left not in sub or right not in sub:
                    continue
                diff = (sub[left] - sub[right]).dropna()
                lo, hi = hs.boot(diff, rng)
                rows.append(dict(dataset=dataset, condition=cond, contrast=name, left=left, right=right,
                                 mean=diff.mean(), lo=lo, hi=hi, seeds=len(diff),
                                 verdict=hs.classify(diff.mean(), lo, hi)))
    r3 = pd.DataFrame(rows)
    reading = []
    for dataset, part in r3.groupby("dataset") if len(r3) else []:
        v = part.loc[part.condition.eq("sensor_0.50")].set_index("contrast").verdict
        if v.get("R3a_correlation") == "contributes" and v.get("R3b_correct_structure") == "contributes":
            text = "healthy_cross_sensor_correlation"
        elif v.get("R3c_scaling") == "contributes" and v.get("R3a_correlation") != "contributes":
            text = "per_sensor_standardisation"
        else:
            text = "as_found"
        reading.append(dict(dataset=dataset, reading=text))
    return r3, pd.DataFrame(reading)


def report(out):
    hs.report(out)
    path = out / "per_seed.csv"
    if not path.is_file():
        return
    r3, reading = analyse_r3(pd.read_csv(path))
    r3.to_csv(out / "r3_whitening_controls.csv", index=False)
    reading.to_csv(out / "r3_reading.csv", index=False)
    if len(r3):
        print(r3.drop(columns=["left", "right"]).round(4).to_string(index=False), flush=True)
        for row in reading.itertuples():
            print(f"R3 {row.dataset} {row.reading}", flush=True)


# ---------------------------------------------------------------- per-window outputs (descriptive)

def load_scores(out):
    frames = []
    for path in sorted(out.glob("seed_*/*/scores.csv.gz")):
        dataset = path.parent.name
        seed = int(path.parent.parent.name.split("_")[1])
        tail = path.parent / "score_tail.txt"
        sign = -1 if tail.is_file() and tail.read_text().strip() == "lower" else 1
        frame = pd.read_csv(path).assign(dataset=dataset, seed=seed, sign=sign)
        frame["order"] = pd.factorize(frame.sample_id)[0]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fast_auc(y, s):
    """ROC-AUC per row of s (ties counted half)."""
    from scipy.stats import rankdata

    s = np.atleast_2d(s)
    ranks = rankdata(s, axis=1)
    pos = y.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return (ranks[:, pos].sum(1) - n1 * (n1 + 1) / 2) / (n0 * n1)


def fixed_direction(scores):
    rows = []
    for (dataset, seed, cond, rep), part in scores.loc[scores.split.eq("test")].groupby(
            ["dataset", "seed", "condition", "replicate"]):
        y = part.label.to_numpy()
        for head in FIXED_HEADS:
            oriented = part[head].to_numpy()
            rows.append(dict(dataset=dataset, seed=seed, condition=cond, replicate=rep, method=head,
                             auc_reported=fast_auc(y, oriented)[0],
                             auc_upper_tail=fast_auc(y, oriented * part.sign.iloc[0])[0]))
    table = pd.DataFrame(rows).groupby(["dataset", "seed", "condition", "method"])[
        ["auc_reported", "auc_upper_tail"]].mean().reset_index()
    summary = table.groupby(["dataset", "condition", "method"])[["auc_reported", "auc_upper_tail"]].agg(
        ["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return table, summary.reset_index()


def window_bootstrap(scores, n_boot=hs.N_BOOT):
    rng = np.random.default_rng(20270905)
    rows = []
    test = scores.loc[scores.split.eq("test")]
    for dataset, part in test.groupby("dataset"):
        for cond in FIG_CONDITIONS:
            sub = part.loc[part.condition.eq(cond)]
            if sub.empty:
                continue
            ids = sub.loc[(sub.seed == sub.seed.iloc[0]) & (sub.replicate == sub.replicate.iloc[0])]
            ids = ids.sort_values("order")
            sample_ids, y = ids.sample_id.to_numpy(), ids.label.to_numpy()
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            draws = [np.concatenate((rng.choice(neg, len(neg)), rng.choice(pos, len(pos)))) for _ in range(n_boot)]
            for left, right in BOOT_PAIRS:
                mats = {}
                for head in (left, right):
                    wide = sub.pivot_table(index=["seed", "replicate"], columns="sample_id", values=head)
                    mats[head] = wide[sample_ids].to_numpy()
                point = (fast_auc(y, mats[left]) - fast_auc(y, mats[right])).mean()
                stats = np.empty(n_boot)
                for b, idx in enumerate(draws):
                    yb = y[idx]
                    stats[b] = (fast_auc(yb, mats[left][:, idx]) - fast_auc(yb, mats[right][:, idx])).mean()
                lo, hi = np.quantile(stats, [.025, .975])
                rows.append(dict(dataset=dataset, condition=cond, left=left, right=right, auc_difference=point,
                                 lo=lo, hi=hi, seeds=sub.seed.nunique(), masks=sub.replicate.nunique(),
                                 healthy=len(neg), damaged=len(pos)))
    return pd.DataFrame(rows)


def margins(scores, heads=FIG_HEADS):
    """z = (s - tau) / d per test window, with tau and d from healthy validation under the same mask."""
    from .hellbridge_spectral_kaggle import healthy_scale
    from .metrics import threshold_from_healthy

    out = []
    for (dataset, seed, cond, rep), part in scores.groupby(["dataset", "seed", "condition", "replicate"]):
        cal = part.loc[part.split.eq("val") & part.label.eq(0)]
        test = part.loc[part.split.eq("test")]
        if cal.empty or test.empty:
            continue
        keep = test[["dataset", "seed", "condition", "replicate", "sample_id", "order", "state", "label"]].copy()
        for head in heads:
            values = cal[head].to_numpy()
            tau = threshold_from_healthy(values, 0.90)
            keep[head] = (test[head].to_numpy() - tau) / healthy_scale(values)[1]
        out.append(keep)
    return pd.concat(out, ignore_index=True)


def state_key(state):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(state))]


def per_state(z, heads=FIG_HEADS):
    long = z.melt(id_vars=["dataset", "seed", "condition", "replicate", "state", "label"], value_vars=list(heads),
                  var_name="method", value_name="z")
    long["alarm"] = long.z >= 0
    by_seed = long.groupby(["dataset", "method", "condition", "state", "label", "seed"]).alarm.mean().reset_index()
    table = by_seed.groupby(["dataset", "method", "condition", "state", "label"]).alarm.agg(
        ["mean", "std", "count"]).reset_index().rename(columns={"mean": "alarm_rate", "std": "alarm_rate_sd",
                                                                "count": "seeds"})
    sizes = z.loc[(z.seed == z.seed.iloc[0])].groupby(["dataset", "condition", "replicate", "state"]).size()
    sizes = sizes.groupby(["dataset", "condition", "state"]).first().rename("windows").reset_index()
    return table.merge(sizes, on=["dataset", "condition", "state"], how="left")


def timeline(z, heads=FIG_HEADS):
    long = z.melt(id_vars=["dataset", "condition", "sample_id", "order", "state", "label"], value_vars=list(heads),
                  var_name="method", value_name="z")
    g = long.groupby(["dataset", "condition", "method", "order", "sample_id", "state", "label"]).z
    return g.quantile([.25, .5, .75]).unstack().rename(columns={.25: "q25", .5: "median", .75: "q75"}).reset_index()


def exceedance(z, heads=FIG_HEADS):
    rows = []
    damaged = z.loc[z.label.eq(1)]
    for (dataset, cond), part in damaged.groupby(["dataset", "condition"]):
        for head in heads:
            per_run = [(g[head].to_numpy()[:, None] >= GRID[None]).mean(0)
                       for _, g in part.groupby(["seed", "replicate"])]
            share = np.mean(per_run, axis=0)
            rows += [dict(dataset=dataset, condition=cond, method=head, x=x, share=s) for x, s in zip(GRID, share)]
    return pd.DataFrame(rows)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors="#555555", labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=.6)
    ax.set_axisbelow(True)


def plot_figures(fig_dir, tl, states, exc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    color = dict(zip(FIG_HEADS, COLORS))
    for dataset in sorted(tl.dataset.unique()):
        # 1. threshold-normalised score per test window
        part = tl.loc[tl.dataset.eq(dataset)]
        fig, axes = plt.subplots(len(FIG_CONDITIONS), 1, figsize=(10, 5.6), sharex=True, sharey=True)
        for ax, cond in zip(np.atleast_1d(axes), FIG_CONDITIONS):
            sub = part.loc[part.condition.eq(cond)]
            states_order = sorted(sub.state.unique(), key=lambda s: (sub.loc[sub.state.eq(s), "label"].iloc[0],
                                                                       state_key(s)))
            rank = {s: i for i, s in enumerate(states_order)}
            for head in ("timesnet_native", "e_native"):
                h = sub.loc[sub.method.eq(head)].copy()
                h = h.assign(k=h.state.map(rank)).sort_values(["k", "order"]).reset_index(drop=True)
                x = np.arange(len(h))
                ax.fill_between(x, h.q25, h.q75, color=color[head], alpha=.18, linewidth=0)
                ax.plot(x, h["median"], color=color[head], linewidth=1.2, label=FIG_LABELS[head])
            ref = sub.loc[sub.method.eq("e_native")].assign(k=lambda f: f.state.map(rank)).sort_values(["k", "order"])
            bounds = np.flatnonzero(np.diff(ref.k.to_numpy())) + 0.5
            for b in bounds:
                ax.axvline(b, color="#bdbdbd", linewidth=.6, linestyle=":")
            starts = np.concatenate(([0], np.ceil(bounds).astype(int)))
            ends = np.concatenate((np.ceil(bounds).astype(int), [len(ref)]))
            for st, s, e in zip(states_order, starts, ends):
                ax.text((s + e) / 2, 1.0, str(st), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=6.5, color="#555555")
            ax.axhline(0, color="#333333", linewidth=.9, linestyle="--")
            ax.set_ylabel(f"z, {COND_LABELS[cond]}", fontsize=8)
            _style(ax)
        np.atleast_1d(axes)[-1].set_xlabel("test windows, grouped by state (healthy first)", fontsize=8)
        np.atleast_1d(axes)[0].legend(fontsize=7.5, frameon=False, loc="upper left", ncols=2,
                                      bbox_to_anchor=(0, 1.22))
        fig.tight_layout()
        fig.savefig(fig_dir / f"{dataset}_score_timeline.png", dpi=200)
        plt.close(fig)

        # 2. alarm rate per state
        part = states.loc[states.dataset.eq(dataset)]
        order = sorted(part.state.unique(), key=lambda s: (part.loc[part.state.eq(s), "label"].iloc[0], state_key(s)))
        fig, axes = plt.subplots(len(FIG_CONDITIONS), 1, figsize=(10, 5.2), sharex=True, sharey=True)
        width = .8 / len(FIG_HEADS)
        for ax, cond in zip(np.atleast_1d(axes), FIG_CONDITIONS):
            sub = part.loc[part.condition.eq(cond)]
            for i, head in enumerate(FIG_HEADS):
                h = sub.loc[sub.method.eq(head)].set_index("state").reindex(order)
                x = np.arange(len(order)) + (i - (len(FIG_HEADS) - 1) / 2) * width
                ax.bar(x, 100 * h.alarm_rate, width=width * .92, color=color[head], label=FIG_LABELS[head],
                       yerr=100 * h.alarm_rate_sd.fillna(0), error_kw=dict(elinewidth=.6, ecolor="#555555"))
            ax.set_ylabel(f"alarm rate %, {COND_LABELS[cond]}", fontsize=8)
            ax.set_ylim(0, 105)
            _style(ax)
        ax.set_xticks(np.arange(len(order)), [str(s) for s in order], rotation=45, ha="right", fontsize=7)
        np.atleast_1d(axes)[0].legend(fontsize=7.5, frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, 1.2))
        fig.tight_layout()
        fig.savefig(fig_dir / f"{dataset}_alarm_rate_by_state.png", dpi=200)
        plt.close(fig)

        # 3. exceedance curves
        part = exc.loc[exc.dataset.eq(dataset)]
        fig, axes = plt.subplots(1, len(FIG_CONDITIONS), figsize=(9, 3.4), sharey=True)
        for ax, cond in zip(np.atleast_1d(axes), FIG_CONDITIONS):
            sub = part.loc[part.condition.eq(cond)]
            for head in FIG_HEADS:
                h = sub.loc[sub.method.eq(head)]
                ax.plot(h.x, 100 * h.share, color=color[head], linewidth=1.4, label=FIG_LABELS[head])
                at0 = h.loc[h.x.eq(0), "share"]
                if len(at0):
                    ax.plot([0], [100 * at0.iloc[0]], "o", color=color[head], markersize=4.5,
                            markeredgecolor="white", markeredgewidth=1)
            ax.axvline(0, color="#333333", linewidth=.9, linestyle="--")
            ax.set_title(COND_LABELS[cond], fontsize=9)
            ax.set_xlabel("threshold-normalised score z", fontsize=8)
            _style(ax)
        np.atleast_1d(axes)[0].set_ylabel("damaged windows with z ≥ x (%)", fontsize=8)
        np.atleast_1d(axes)[0].legend(fontsize=7.5, frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{dataset}_exceedance.png", dpi=200)
        plt.close(fig)


def outputs(out):
    scores = load_scores(out)
    if scores.empty:
        return
    target = out / "outputs"
    target.mkdir(exist_ok=True)
    if "Z24" in set(scores.dataset):
        by_seed, summary = fixed_direction(scores.loc[scores.dataset.eq("Z24")])
        by_seed.to_csv(target / "z24_fixed_direction_by_seed.csv", index=False)
        summary.to_csv(target / "z24_fixed_direction.csv", index=False)
        print(summary.round(4).to_string(index=False), flush=True)
    boot = window_bootstrap(scores)
    boot.to_csv(target / "window_bootstrap.csv", index=False)
    print(boot.round(4).to_string(index=False), flush=True)
    z = margins(scores)
    states = per_state(z)
    states.to_csv(target / "alarm_rate_by_state.csv", index=False)
    tl = timeline(z)
    tl.to_csv(target / "score_timeline.csv.gz", index=False)
    exc = exceedance(z)
    exc.to_csv(target / "exceedance.csv", index=False)
    plot_figures(target / "figures", tl, states, exc)
    print(f"OUTPUTS_DONE {target}", flush=True)


# ---------------------------------------------------------------- smoke and CLI

def synthetic_scores(tmp):
    """Fake run folders with the score layout of ``evaluate`` (for the analysis smoke test)."""
    rng = np.random.default_rng(1)
    heads = HEADS
    for dataset, (n_val, n0, n1, states) in {"HellBridge": (20, 80, 640, ["DS1", "DS2", "DS10"]),
                                             "Z24": (6, 6, 126, ["03", "04", "17"])}.items():
        for seed in hs.SEEDS[:2]:
            rows = []
            for cond in hs.CONDITIONS:
                reps = [0] if cond == "clean" else list(range(300, 305))
                for rep in reps:
                    for split, n, label in (("val", n_val, 0), ("test", n0, 0), ("test", n1, 1)):
                        for i in range(n):
                            state = "healthy" if label == 0 else states[i % len(states)]
                            sid = f"{split}{label}_{i}"
                            vals = {h: rng.normal(1.0 * label * (1.5 if h.startswith("e_") else 1), 1) for h in heads}
                            rows.append(dict(sample_id=sid, record_id=sid, group="g", split=split, state=state,
                                             label=label, condition=cond, replicate=rep, **vals))
            target = Path(tmp) / f"seed_{seed}" / dataset
            target.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(target / "scores.csv.gz", index=False)
            if dataset == "Z24":
                (target / "score_tail.txt").write_text("lower\n")


def smoke(tmp):
    tmp = Path(tmp)
    perm = derangement(np.array([1, 0, 1, 1, 1, 0, 1], bool))
    assert sorted(perm) == list(range(5)) and not (perm == np.arange(5)).any()
    assert (derangement(np.array([1, 0, 1, 1, 1, 0, 1], bool)) == perm).all(), "permutation must be fixed per mask"
    analysis = tmp / "control_analysis_smoke"
    synthetic_scores(analysis)
    scores = load_scores(analysis)
    _, summary = fixed_direction(scores.loc[scores.dataset.eq("Z24")])
    s = summary.set_index(["condition", "method"])
    assert abs(s.loc[("clean", "e_native"), "auc_reported_mean"] + s.loc[("clean", "e_native"),
                                                                          "auc_upper_tail_mean"] - 1) < 1e-9
    boot = window_bootstrap(scores, n_boot=50)
    assert len(boot) == 2 * len(FIG_CONDITIONS) * len(BOOT_PAIRS) and (boot.lo <= boot.hi).all()
    z = margins(scores)
    states = per_state(z)
    assert set(states.loc[states.label.eq(0), "state"]) == {"healthy"}
    exc = exceedance(z)
    assert (exc.groupby(["dataset", "condition", "method"]).share.apply(lambda v: v.is_monotonic_decreasing)).all()
    plot_figures(analysis / "figures", timeline(z), states, exc)
    assert len(list((analysis / "figures").glob("*.png"))) == 6
    per_seed = []
    for dataset in hs.DATASETS:
        for k, seed in enumerate(hs.SEEDS):
            for cond in hs.CONDITIONS:
                vals = dict(timesnet_native=.70, e_diag=.72 + .001 * k, e_perm=.70, e_native=.76 + .001 * k)
                per_seed += [dict(dataset=dataset, seed=seed, condition=cond, method=m, auc=v)
                             for m, v in vals.items()]
    r3, reading = analyse_r3(pd.DataFrame(per_seed))
    v = r3.loc[r3.condition.eq("sensor_0.50")].set_index(["dataset", "contrast"]).verdict
    assert v[("Z24", "R3a_correlation")] == "contributes" and v[("Z24", "R3b_correct_structure")] == "contributes"
    assert set(reading.reading) == {"healthy_cross_sensor_correlation"}
    print("CONTROL_ANALYSIS_SMOKE_PASS", flush=True)
    if not getattr(smoke, "analysis_only", False):
        model_smoke()


def model_smoke():
    """Synthetic end-to-end check of the new score columns (tiny training budget)."""
    import torch

    rng = np.random.default_rng(0)
    t = np.arange(1024) / 100.0
    base = np.stack([np.sin(2 * np.pi * (3 + c) * t) for c in range(6)])
    fit = (base[None] + 0.3 * rng.standard_normal((24, 6, 1024))).astype(np.float32)
    ref = (base[None] + 0.3 * rng.standard_normal((8, 6, 1024))).astype(np.float32)
    test = (base[None] * 1.5 + 0.3 * rng.standard_normal((5, 6, 1024))).astype(np.float32)
    args = argparse.Namespace(seed=1, epochs=1, adapter_epochs=1, batch_size=8, strength=.5, gain_weight=.25,
                              replicates=(300,), layer_probe=False, train_log=[], reference_log=[],
                              residual_whitening=True, segment_consensus=True)
    hb_cls, z24_cls = control_classes()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block = hb_cls(fit, ref, 1, args, device, "smoke")
    assert block.columns[-2:] == CONTROL and set(HEADS) <= set(block.columns)
    (x,) = block.prepare(test)
    col = list(block.columns).index
    for kept in (np.ones(6, bool), np.array([1, 0, 1, 1, 0, 1], bool)):
        s = block.scores(x, kept=kept)
        assert np.isfinite(s).all()
        assert not np.allclose(s[:, col("e_diag")], s[:, col("e_native")])
        assert not np.allclose(s[:, col("e_perm")], s[:, col("e_native")])
    args.segment_consensus = False
    zblock = z24_cls(fit, ref, 1, args, device, "smoke")
    z = zblock.scores(x, kept=np.array([1, 0, 1, 1, 0, 1], bool))
    assert z.shape[1] == len(HEADS) + len(hs.GAIN_HEADS) and np.isfinite(z).all()
    print("CLMM_WHITENING_CONTROL_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(hs.SEEDS))
    parser.add_argument("--datasets", nargs="+", choices=hs.DATASETS, default=list(hs.DATASETS))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-test", type=Path, metavar="TMPDIR")
    parser.add_argument("--analysis-only", action="store_true", help="with --smoke-test: skip the model check")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke.analysis_only = cli.analysis_only
        smoke(cli.smoke_test)
        return
    if cli.out is None:
        parser.error("--out is required")
    if not cli.report_only:
        import torch

        if any(s not in hs.SEEDS for s in cli.seeds):
            parser.error(f"seeds must come from {hs.SEEDS}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise RuntimeError("Enable a GPU accelerator")
        torch.set_num_threads(2)
        cli.out.mkdir(parents=True, exist_ok=True)
        (cli.out / "protocol.json").write_text(json.dumps(dict(
            protocol="docs/en/protocol_clmm_whitening_control.md", seeds=cli.seeds, datasets=cli.datasets,
            masks=list(range(300, 305)), heads=list(HEADS), perm_seed=PERM_SEED), indent=2), encoding="utf-8")
        for seed in cli.seeds:
            for dataset in cli.datasets:
                target = cli.out / f"seed_{seed}" / dataset
                if (target / "seed_table.csv").is_file():
                    print(f"Reusing {target}", flush=True)
                    continue
                target.mkdir(parents=True, exist_ok=True)
                print(f"=== {dataset} seed {seed} ===", flush=True)
                metrics = run_dataset(dataset, cli, seed, target, device)
                hs.seed_table(metrics, dataset, seed).to_csv(target / "seed_table.csv", index=False)
                report(cli.out)
                print(f"SEED_DONE {dataset} {seed}", flush=True)
    report(cli.out)
    outputs(cli.out)


if __name__ == "__main__":
    main()
