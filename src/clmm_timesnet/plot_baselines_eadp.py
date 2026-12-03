"""Figures and figure tables for the EADP baseline run (output of baselines_eadp.py).

Every figure is written as PNG together with a CSV of the numbers it shows, under <out>/figures/.
F1 partition timeline, F2 preprocessing example and spectra, F3 learning curves, F4 AUROC/BA/pAUC bars,
F5 ROC curves, F6 score distributions relative to the threshold, F7 score sequence of the best baseline,
F8 alarm rate per damage state, F9 runtime and size.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ("pca_spe", "cnn_ae_1d", "lstm_ae", "tranad", "timesnet", "moderntcn", "scatterad")
LABEL = dict(pca_spe="PCA-SPE", cnn_ae_1d="CNN-AE 1D", lstm_ae="LSTM-AE", tranad="TranAD",
             timesnet="TimesNet", moderntcn="ModernTCN", scatterad="ScatterAD")
BRIDGE = dict(z24="Z24", hellbridge="HellBridge")
ROLE_COLOR = dict(fit="#4C72B0", ref="#8172B2", cal="#CCB974", test="#55A868", damage="#C44E52", state08="#937860")
GROUPS = ("ref", "cal", "test", "damage", "state08")


def models_in(runs, bridge=None):
    present = set(runs.model if bridge is None else runs.loc[runs.bridge.eq(bridge), "model"])
    return [m for m in ORDER if m in present]


def load_scores(out, bridge, model, seed):
    path = out / bridge / model / str(seed) / "scores.npz"
    return dict(np.load(path)) if path.is_file() else None


def save(fig, table, figs, name):
    fig.savefig(figs / f"{name}.png", dpi=200, bbox_inches="tight")
    if table is not None:
        table.to_csv(figs / f"{name}.csv", index=False)
    import matplotlib.pyplot as plt
    plt.close(fig)


def f1_partition(out, bridges, figs):
    import matplotlib.pyplot as plt

    rows = []
    fig, axes = plt.subplots(len(bridges), 1, figsize=(9, 3.2 * len(bridges)), squeeze=False)
    for ax, bridge in zip(axes[:, 0], bridges):
        part = pd.read_csv(out / bridge / "partition.csv")
        if bridge == "z24":
            part = part.assign(acq=part.record_id.str.replace("z24_", "").str.replace("_avt", ""))
            keep = part.state.astype(int).isin([1, 8]) | part.record_id.str.contains("setup01")
            part = part[keep]
        else:
            part = part.assign(acq=part.record_id.str.replace("MVS_P2_", "").str.replace("_NM_Z", ""))
        acqs = list(dict.fromkeys(part.acq))
        for i, acq in enumerate(acqs):
            p = part[part.acq.eq(acq)]
            for role, q in p.groupby("role"):
                ax.scatter(q.window_index, np.full(len(q), i), s=6, marker="s", color=ROLE_COLOR[role],
                           label=role if i == 0 or role not in ax.get_legend_handles_labels()[1] else None)
        ax.set_yticks(range(len(acqs)), acqs, fontsize=6)
        ax.set_xlabel("window index in acquisition")
        ax.set_title(f"{BRIDGE[bridge]}: data partition" + (" (damage states: setup 1 shown)" if bridge == "z24" else ""))
        handles, labels = ax.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax.legend(uniq.values(), uniq.keys(), fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
        rows.append(part.groupby("role").size().rename("windows").reset_index().assign(bridge=bridge))
    save(fig, pd.concat(rows), figs, "F1_partition")


def f2_preprocessing(out, bridges, figs):
    import matplotlib.pyplot as plt

    rows = []
    fig, axes = plt.subplots(len(bridges), 3, figsize=(13, 3.2 * len(bridges)), squeeze=False)
    for (a0, a1, a2), bridge in zip(axes, bridges):
        d = np.load(out / bridge / "figure_data.npz")
        t = np.arange(d["raw_healthy"].shape[-1]) / 100.0
        a0.plot(t, d["raw_healthy"][0], lw=0.6, label="healthy test")
        a0.plot(t, d["raw_damage"][0], lw=0.6, alpha=0.8, label="damage")
        a0.set_title(f"{BRIDGE[bridge]} channel 1, raw")
        a1.plot(t, d["pre_healthy"][0], lw=0.6)
        a1.plot(t, d["pre_damage"][0], lw=0.6, alpha=0.8)
        a1.set_title("after band-pass, window RMS, z-score")
        for a in (a0, a1):
            a.set_xlabel("time (s)")
        a0.legend(fontsize=7)
        f = d["freq"]
        for role, color in (("fit", ROLE_COLOR["fit"]), ("test", ROLE_COLOR["test"]), ("damage", ROLE_COLOR["damage"])):
            a2.plot(f, d[f"psd_raw_{role}"].mean(0), color=color, ls="--", lw=0.8)
            a2.plot(f, d[f"psd_pre_{role}"].mean(0), color=color, lw=1.0, label=role)
            rows.append(pd.DataFrame(dict(bridge=bridge, role=role, freq=f, log_psd_raw=d[f"psd_raw_{role}"].mean(0),
                                          log_psd_pre=d[f"psd_pre_{role}"].mean(0))))
        a2.set_xlim(0, 40)
        a2.set_xlabel("frequency (Hz)")
        a2.set_title("mean log PSD (dashed raw, solid preprocessed)")
        a2.legend(fontsize=7)
    save(fig, pd.concat(rows), figs, "F2_preprocessing")


def f3_curves(out, runs, bridges, figs):
    import matplotlib.pyplot as plt

    models = [m for m in models_in(runs) if m != "pca_spe"]
    if not models:
        return
    rows = []
    fig, axes = plt.subplots(len(bridges), len(models), figsize=(2.6 * len(models), 2.6 * len(bridges)),
                             squeeze=False)
    for i, bridge in enumerate(bridges):
        for j, model in enumerate(models):
            ax = axes[i, j]
            for seed in sorted(runs.seed.unique()):
                path = out / bridge / model / str(seed) / "curve.csv"
                if not path.is_file():
                    continue
                c = pd.read_csv(path)
                rows.append(c.assign(bridge=bridge))
                ax.plot(c.epoch, c.train_loss, color="#4C72B0", lw=0.8, alpha=0.7)
                ax.plot(c.epoch, c.val_loss, color="#C44E52", lw=0.8, alpha=0.7)
                ax.axvline(c.loc[c.val_loss.idxmin(), "epoch"], color="grey", lw=0.5, ls=":")
            ax.set_yscale("log")
            ax.set_title(f"{BRIDGE[bridge]} {LABEL[model]}", fontsize=8)
            ax.tick_params(labelsize=6)
    axes[0, 0].plot([], [], color="#4C72B0", label="train")
    axes[0, 0].plot([], [], color="#C44E52", label="checkpoint")
    axes[0, 0].legend(fontsize=6)
    save(fig, pd.concat(rows) if rows else None, figs, "F3_learning_curves")


def f4_bars(runs, bridges, figs):
    import matplotlib.pyplot as plt

    metrics = (("auroc", "AUROC"), ("pauc05", "pAUC (FPR ≤ 0.05)"), ("ba", "balanced accuracy"))
    agg = runs.groupby(["bridge", "model"])[[m for m, _ in metrics]].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).strip("_") for c in agg.columns]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 3.6))
    models = models_in(runs)
    width = 0.8 / len(bridges)
    for ax, (m, title) in zip(axes, metrics):
        for k, bridge in enumerate(bridges):
            sub = agg[agg.bridge.eq(bridge)].set_index("model").reindex(models)
            ax.bar(np.arange(len(models)) + k * width, sub[f"{m}_mean"], width, yerr=sub[f"{m}_std"],
                   capsize=2, label=BRIDGE[bridge])
        ax.set_xticks(np.arange(len(models)) + width * (len(bridges) - 1) / 2, [LABEL[x] for x in models],
                      rotation=40, ha="right", fontsize=8)
        ax.set_ylim(0.4 if m != "ba" else 0.3, 1.0)
        ax.axhline(0.5, color="grey", lw=0.5, ls=":")
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    save(fig, agg, figs, "F4_metrics_by_model")


def f5_roc(out, runs, bridges, figs):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    seed = sorted(runs.seed.unique())[0]
    rows = []
    fig, axes = plt.subplots(1, len(bridges), figsize=(5 * len(bridges), 4.2), squeeze=False)
    for ax, bridge in zip(axes[0], bridges):
        for model in models_in(runs, bridge):
            s = load_scores(out, bridge, model, seed)
            if s is None:
                continue
            y = np.r_[np.zeros(len(s["test"])), np.ones(len(s["damage"]))]
            fpr, tpr, _ = roc_curve(y, np.r_[s["test"], s["damage"]])
            ax.plot(fpr, tpr, lw=1, label=LABEL[model])
            rows.append(pd.DataFrame(dict(bridge=bridge, model=model, seed=seed, fpr=fpr, tpr=tpr)))
        ax.plot([0, 1], [0, 1], color="grey", lw=0.5, ls=":")
        ax.axvline(0.05, color="grey", lw=0.5, ls="--")
        ax.set_xlabel("healthy false-alarm rate")
        ax.set_ylabel("damage recall")
        ax.set_title(f"{BRIDGE[bridge]} ROC (seed {seed})")
        ax.legend(fontsize=7)
    save(fig, pd.concat(rows) if rows else None, figs, "F5_roc")


def f6_distributions(out, runs, bridges, figs):
    import matplotlib.pyplot as plt

    seed = sorted(runs.seed.unique())[0]
    rows = []
    fig, axes = plt.subplots(len(bridges), 1, figsize=(11, 3.4 * len(bridges)), squeeze=False)
    for ax, bridge in zip(axes[:, 0], bridges):
        models = models_in(runs, bridge)
        data, pos, colors = [], [], []
        for i, model in enumerate(models):
            s = load_scores(out, bridge, model, seed)
            if s is None:
                continue
            tau = float(np.quantile(s["cal"], 0.95, method="higher"))
            for k, g in enumerate(("test", "damage")):
                v = np.maximum(s[g] / tau, 1e-6)
                data.append(v)
                pos.append(i * 3 + k)
                colors.append(ROLE_COLOR[g])
                q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
                rows.append(dict(bridge=bridge, model=model, group=g, q05=q[0], q25=q[1], median=q[2], q75=q[3], q95=q[4]))
        parts = ax.boxplot(data, positions=pos, widths=0.8, showfliers=False, patch_artist=True)
        for patch, c in zip(parts["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
        ax.axhline(1, color="black", lw=0.7, ls="--")
        ax.set_yscale("log")
        ax.set_xticks([i * 3 + 0.5 for i in range(len(models))], [LABEL[m] for m in models], fontsize=8)
        ax.set_ylabel("score / threshold")
        ax.set_title(f"{BRIDGE[bridge]}: healthy test (green) and damage (red) scores, seed {seed}")
    save(fig, pd.DataFrame(rows), figs, "F6_score_distributions")


def best_model(out, runs):
    path = out / "ranking.csv"
    if path.is_file():
        return pd.read_csv(path).iloc[0, 0]
    return runs.groupby("model").auroc.mean().idxmax()


def f7_sequence(out, runs, bridges, figs, model):
    import matplotlib.pyplot as plt

    seed = sorted(runs.seed.unique())[0]
    rows = []
    fig, axes = plt.subplots(len(bridges), 1, figsize=(12, 3.2 * len(bridges)), squeeze=False)
    for ax, bridge in zip(axes[:, 0], bridges):
        s = load_scores(out, bridge, model, seed)
        if s is None:
            continue
        part = pd.read_csv(out / bridge / "partition.csv")
        tau = float(np.quantile(s["cal"], 0.95, method="higher"))
        frames = []
        for g in ("test", "state08", "damage"):
            if g not in s:
                continue
            ids = part.index[part.role.eq(g)].to_numpy()
            frames.append(part.loc[ids].assign(score=s[g] / tau, group=g))
        seq = pd.concat(frames)
        seq["state_key"] = seq.state.astype(str).str.extract(r"(\d+)").astype(float).fillna(0)
        seq = seq.sort_values(["state_key", "record_id", "window_index"]).reset_index(drop=True)
        ax.scatter(seq.index, seq.score, s=2, c=[ROLE_COLOR[g] for g in seq.group])
        ax.axhline(1, color="black", lw=0.7, ls="--")
        ax.set_yscale("log")
        edges = seq.groupby("state", sort=False).apply(lambda q: (q.index.min(), q.index.max()))
        for st, (a, b) in edges.items():
            ax.axvline(a, color="grey", lw=0.3)
            ax.text((a + b) / 2, ax.get_ylim()[1], str(st), fontsize=6, ha="center", va="bottom")
        ax.set_ylabel("score / threshold")
        ax.set_title(f"{BRIDGE[bridge]}: {LABEL.get(model, model)} window scores by state (seed {seed})", pad=12)
        rows.append(seq[["record_id", "state", "window_index", "group", "score"]].assign(bridge=bridge, model=model))
    save(fig, pd.concat(rows) if rows else None, figs, "F7_score_sequence_best")


def f8_states(out, runs, bridges, figs):
    import matplotlib.pyplot as plt

    rows = []
    for bridge in bridges:
        part = pd.read_csv(out / bridge / "partition.csv")
        dstate = part.loc[part.role.eq("damage"), "state"].astype(str).to_numpy()
        for (model, seed), _ in runs[runs.bridge.eq(bridge)].groupby(["model", "seed"]):
            s = load_scores(out, bridge, model, seed)
            if s is None:
                continue
            tau = float(np.quantile(s["cal"], 0.95, method="higher"))
            rows.append(dict(bridge=bridge, model=model, seed=seed, state="healthy test", alarm=float((s["test"] > tau).mean())))
            if "state08" in s:
                rows.append(dict(bridge=bridge, model=model, seed=seed, state="08 (apart)", alarm=float((s["state08"] > tau).mean())))
            for st in sorted(set(dstate), key=lambda v: (len(v), v)):
                rows.append(dict(bridge=bridge, model=model, seed=seed, state=st,
                                 alarm=float((s["damage"][dstate == st] > tau).mean())))
    table = pd.DataFrame(rows)
    if table.empty:
        return
    fig, axes = plt.subplots(len(bridges), 1, figsize=(12, 2.8 * len(bridges)), squeeze=False)
    for ax, bridge in zip(axes[:, 0], bridges):
        sub = table[table.bridge.eq(bridge)].groupby(["model", "state"], sort=False).alarm.mean().unstack()
        sub = sub.reindex([m for m in ORDER if m in sub.index])
        sub = sub[list(dict.fromkeys(table.loc[table.bridge.eq(bridge), "state"]))]
        im = ax.imshow(sub.to_numpy(), vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_yticks(range(len(sub)), [LABEL[m] for m in sub.index], fontsize=7)
        ax.set_xticks(range(sub.shape[1]), sub.columns, fontsize=7, rotation=45, ha="right")
        for (i, j), v in np.ndenumerate(sub.to_numpy()):
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if v < 0.5 else "black")
        ax.set_title(f"{BRIDGE[bridge]}: alarm rate at the calibrated threshold (%; mean of seeds)")
        fig.colorbar(im, ax=ax, fraction=0.02)
    save(fig, table, figs, "F8_alarm_rate_by_state")


def f9_cost(runs, figs):
    import matplotlib.pyplot as plt

    agg = runs.groupby(["bridge", "model"]).agg(seconds=("seconds", "mean"), params=("params", "first"),
                                                 best_epoch=("best_epoch", "mean"), auroc=("auroc", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for bridge, marker in (("z24", "o"), ("hellbridge", "s")):
        sub = agg[agg.bridge.eq(bridge)]
        ax.scatter(sub.seconds, sub.auroc, marker=marker, label=BRIDGE[bridge])
        for r in sub.itertuples():
            ax.annotate(LABEL[r.model], (r.seconds, r.auroc), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("training + scoring time per run (s)")
    ax.set_ylabel("AUROC (mean of seeds)")
    ax.legend(fontsize=7)
    save(fig, agg, figs, "F9_cost_vs_auroc")


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["figure.constrained_layout.use"] = True

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    cli = parser.parse_args(argv)
    out = cli.out
    runs = pd.read_csv(out / "runs.csv")
    bridges = [b for b in ("z24", "hellbridge") if (out / b / "partition.csv").is_file()]
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    f1_partition(out, bridges, figs)
    f2_preprocessing(out, bridges, figs)
    f3_curves(out, runs, bridges, figs)
    f4_bars(runs, bridges, figs)
    f5_roc(out, runs, bridges, figs)
    f6_distributions(out, runs, bridges, figs)
    model = best_model(out, runs)
    f7_sequence(out, runs, bridges, figs, model)
    f8_states(out, runs, bridges, figs)
    f9_cost(runs, figs)
    print("FIGURES", sorted(p.name for p in figs.glob("*.png")), flush=True)


if __name__ == "__main__":
    main()
