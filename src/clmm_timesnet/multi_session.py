"""Leave-one-healthy-recording-out training on HellBridge: one session or many.

The file holds five shaker regimes, each with two healthy recordings and eight damaged
ones, all read on the same 40 vertical AL channels. Each healthy recording is one session.
Every recording uses its first 60 consecutive 1,024-point windows, split in five time
blocks of 12 for healthy recordings: 5 fit, 1 reference, 2 calibration, 4 same-session test.

For each held-out healthy recording H (ten folds) three training pools are compared:

* single       the other healthy recording of H's regime (the earlier fold protocol)
* multi        all nine other healthy recordings, including H's sibling
* cross_only   the eight healthy recordings of the other four regimes

Test groups: all 60 windows of H (new session), the same-session test windows of the
training recordings, and every window of the eight damaged recordings of H's regime.
Thresholds are the Q90 of the training pool's calibration windows. Damage labels are only
used to compute the final metrics.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import threshold_from_healthy
from .recording_leakage import FITTERS, auc
from .step0_sanity import git_commit, write_provenance

WINDOWS = 60
POOLS = ("single", "multi", "cross_only")
PATTERN = re.compile(r"^MVS_(P\d)_(UDS|DS\d)_(NM|SM)_(Y|Z)_(\d+)$")
# Fixed before the run: multi-session training "helps" when, pooled over the ten folds,
# damage AUC against the new session rises by at least 0.03 and new-session FPR falls.
RULE = dict(min_auc_gain=0.03, fpr_must_fall=True, compare="multi vs single")


def load_sessions(h5):
    import h5py
    from scipy.signal import detrend

    from .data.hellbridge import read_al40

    rows, windows = [], []
    with h5py.File(h5, "r") as source:
        for name in sorted(source):
            match = PATTERN.match(name)
            if not match:
                continue
            position, state, excitation, axis, _ = match.groups()
            signal = read_al40(source[name])
            count = signal.shape[1] // 1024
            if count < WINDOWS:
                raise RuntimeError(f"{name}: {count} windows, need {WINDOWS}")
            for index in range(WINDOWS):
                window = detrend(signal[:, index * 1024:(index + 1) * 1024], axis=1, type="linear")
                windows.append(window.astype(np.float32))
                role = "damage"
                if state == "UDS":
                    role = ("fit", "fit", "fit", "fit", "fit", "ref", "cal", "cal",
                            "same", "same", "same", "same")[index % 12]
                rows.append(dict(sample_id=f"{name}__w{index:03d}", record_id=name, state=state,
                                 regime=f"{position}_{excitation}_{axis}", label=int(state != "UDS"),
                                 window_index=index, role=role))
            print(f"  load {name}", flush=True)
    return pd.DataFrame(rows), np.stack(windows)


def pools(meta, held):
    healthy = meta.loc[meta.state.eq("UDS")]
    regime = healthy.loc[healthy.record_id.eq(held), "regime"].iloc[0]
    others = healthy.loc[~healthy.record_id.eq(held)]
    return {"single": sorted(others.loc[others.regime.eq(regime), "record_id"].unique()),
            "multi": sorted(others.record_id.unique()),
            "cross_only": sorted(others.loc[~others.regime.eq(regime), "record_id"].unique())}, regime


def run(cli):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = cli.out
    write_provenance(out, check="HellBridge multi-session training", detectors=cli.detectors, seed=cli.seed,
                     pools=POOLS, windows_per_recording=WINDOWS, steps=cli.steps, device=str(device),
                     decision_rule=RULE, threshold="Q90 of the training pool's calibration windows")
    meta, raw = load_sessions(cli.hell_h5)
    held_out = sorted(meta.loc[meta.state.eq("UDS"), "record_id"].unique())
    rows = []
    for detector in cli.detectors:
        for held in held_out:
            plan, regime = pools(meta, held)
            for pool in POOLS:
                target = out / detector.replace("@", "__") / held / pool
                if (target / "summary.csv").is_file():
                    rows += pd.read_csv(target / "summary.csv").to_dict("records")
                    continue
                train = meta.record_id.isin(plan[pool])
                pick = lambda role: meta.index[train & meta.role.eq(role)].to_numpy()
                fit, ref, cal, same = pick("fit"), pick("ref"), pick("cal"), pick("same")
                new = meta.index[meta.record_id.eq(held)].to_numpy()
                damage = meta.index[meta.regime.eq(regime) & meta.label.eq(1)].to_numpy()
                print(f"=== {detector} held={held} pool={pool} sessions={len(plan[pool])} fit={len(fit)} ===",
                      flush=True)
                score = FITTERS[detector](raw[fit], raw[ref], cli, device, cli.seed)
                groups = {k: score(raw[v]) for k, v in
                          (("cal", cal), ("same", same), ("new", new), ("damage", damage))}
                result = []
                for method in groups["damage"]:
                    s = {k: v[method] for k, v in groups.items()}
                    threshold = threshold_from_healthy(s["cal"], 0.90)
                    result.append(dict(
                        detector=detector, method=method, held_out=held, regime=regime, pool=pool,
                        sessions=len(plan[pool]), fit_windows=len(fit),
                        auc_damage_vs_new=auc(s["damage"], s["new"]),
                        auc_damage_vs_same=auc(s["damage"], s["same"]),
                        auc_new_vs_same=auc(s["new"], s["same"]),
                        fpr_new=float((s["new"] >= threshold).mean()),
                        fpr_same=float((s["same"] >= threshold).mean()),
                        recall=float((s["damage"] >= threshold).mean())))
                target.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(result).to_csv(target / "summary.csv", index=False)
                rows += result
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    table.to_csv(out / "multi_session_by_fold.csv", index=False)
    report(table)
    print(f"MULTI_SESSION_COMPLETE {out} commit={git_commit()}", flush=True)


def report(table):
    pd.set_option("display.width", 220)
    cols = ["auc_damage_vs_new", "auc_new_vs_same", "fpr_new", "auc_damage_vs_same", "recall"]
    mean = table.groupby(["method", "pool"])[cols].mean()
    mean["worst_fold_vs_new"] = table.groupby(["method", "pool"]).auc_damage_vs_new.min()
    mean["folds"] = table.groupby(["method", "pool"]).size()
    print("Pooled over held-out healthy recordings:")
    print(mean.round(3).to_string())
    print("\nDamage AUC against the new session, by regime (mean of its two folds):")
    print(table.pivot_table(index=["method", "pool"], columns="regime", values="auc_damage_vs_new").round(3).to_string())
    print("\nDecision rule (multi vs single):")
    for method, part in mean.groupby(level="method"):
        part = part.droplevel("method")
        if not {"single", "multi"} <= set(part.index):
            continue
        gain = part.loc["multi", "auc_damage_vs_new"] - part.loc["single", "auc_damage_vs_new"]
        fpr_down = part.loc["multi", "fpr_new"] < part.loc["single", "fpr_new"]
        verdict = "helps" if gain >= RULE["min_auc_gain"] and fpr_down else "does not help by the fixed rule"
        print(f"  {method}: AUC gain {gain:+.3f}, new-session FPR "
              f"{part.loc['single', 'fpr_new']:.3f} -> {part.loc['multi', 'fpr_new']:.3f}: {verdict}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/multi_session"))
    parser.add_argument("--detectors", nargs="+", choices=tuple(FITTERS),
                        default=["energy", "msd_bandpower", "pca_spe", "repr_psd_abs", "repr_transmissibility"])
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20270905)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
