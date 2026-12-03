"""TimesNet improvement on the EADP partition, judged on Z24 (docs/en/protocol_timesnet_eadp.md)."""

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines_eadp as be
from . import eadp_split as ep

ARMS = ("base", "long", "whiten", "long_whiten")
BUDGET = {"base": 50, "long": 200}
SEEDS = be.SEEDS


def channel_errors(det, x):
    """Per-window, per-channel mean squared reconstruction error, shape (N, C)."""
    import torch

    out = []
    with torch.no_grad():
        for start in range(0, len(x), be.INFER):
            batch = torch.from_numpy(x[start:start + be.INFER]).to(det.device)
            rec = det.source.model_forward(det.name, det.model, batch)
            out.append((batch - rec).square().mean(2).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


class Whitener:
    """Squared Mahalanobis distance of log per-channel errors; mean and Ledoit-Wolf covariance from checkpoint windows."""

    def __init__(self, err_ref):
        from sklearn.covariance import LedoitWolf

        z = np.log(err_ref + 1e-12)
        self.lw = LedoitWolf().fit(z)

    def __call__(self, err):
        return self.lw.mahalanobis(np.log(err + 1e-12))


def train_timesnet(x, groups, seed, budget, source, device, curve):
    old = be.MAX_EPOCHS
    be.MAX_EPOCHS = budget
    try:
        return be.train("timesnet", x[groups["fit"]], x[groups["ref"]], seed, source, device, curve)
    finally:
        be.MAX_EPOCHS = old


def write(target, row, s, states, curve):
    target.mkdir(parents=True, exist_ok=True)
    per_state = [dict(bridge=row["bridge"], arm=row["arm"], seed=row["seed"], state=st,
                      auroc=ep.rank_auc(s["test"], s["damage"][states == st])) for st in sorted(set(states))]
    np.savez_compressed(target / "scores.npz", **s)
    if curve is not None:
        pd.DataFrame(curve).to_csv(target / "curve.csv", index=False)
    pd.DataFrame(per_state).to_csv(target / "states.csv", index=False)
    pd.DataFrame([row]).to_csv(target / "metrics.csv", index=False)
    print(f"   {row['bridge']} {row['arm']} seed {row['seed']}: AUROC {row['auroc']:.4f} BA {row['ba']:.4f}", flush=True)


def run_bridge(cli, bridge, source, device):
    import torch

    meta, x, groups = be.load_bridge(cli, bridge)
    states = meta.state.to_numpy()[groups["damage"]]
    scored = {g: ids for g, ids in groups.items() if g != "fit"}
    for seed in cli.seeds:
        for trained, whitened in (("base", "whiten"), ("long", "long_whiten")):
            todo = [a for a in (trained, whitened) if a in cli.arms
                    and not (cli.out / bridge / a / str(seed) / "metrics.csv").is_file()]
            if not todo:
                continue
            print(f"== {bridge} {trained} seed {seed}", flush=True)
            curve, start = [], time.time()
            det, stats = train_timesnet(x, groups, seed, BUDGET[trained], source, device, curve)
            seconds = round(time.time() - start, 1)
            err = {g: channel_errors(det, x[ids]) for g, ids in scored.items()}
            common = dict(bridge=bridge, seed=seed, seconds=seconds, max_epochs=BUDGET[trained], **stats)
            if trained in todo:
                s = {g: e.mean(1) for g, e in err.items()}
                write(cli.out / bridge / trained / str(seed), dict(arm=trained, **common, **ep.metrics(s)),
                      s, states, curve)
            if whitened in todo:
                w = Whitener(err["ref"])
                s = {g: w(e) for g, e in err.items()}
                write(cli.out / bridge / whitened / str(seed), dict(arm=whitened, **common, **ep.metrics(s)),
                      s, states, None)
            del det
            if device.type == "cuda":
                torch.cuda.empty_cache()


def report(out):
    paths = sorted(out.glob("*/*/*/metrics.csv"))
    if not paths:
        return
    runs = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    runs.to_csv(out / "runs.csv", index=False)
    cols = ["auroc", "pauc05", "recall_fpr10", "recall_fpr05", "recall_thr", "fpr_thr", "ba", "best_epoch"]
    if "state08_alarm" in runs:
        cols.append("state08_alarm")
    agg = runs.groupby(["bridge", "arm"])[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index().assign(seeds=runs.groupby(["bridge", "arm"]).size().to_numpy())
    agg.to_csv(out / "summary.csv", index=False)
    show = ["bridge", "arm", "seeds", "auroc_mean", "auroc_std", "pauc05_mean", "recall_fpr10_mean",
            "fpr_thr_mean", "ba_mean", "best_epoch_mean"]
    print(agg[show].round(4).to_string(index=False), flush=True)
    st = pd.concat([pd.read_csv(p.with_name("states.csv")) for p in paths], ignore_index=True)
    st.groupby(["bridge", "arm", "state"]).auroc.mean().unstack().round(4).to_csv(out / "auroc_by_state.csv")
    verdicts = rule(runs)
    if verdicts is not None:
        verdicts.to_csv(out / "rule.csv", index=False)
        print(verdicts.round(4).to_string(index=False), flush=True)


def rule(runs):
    """Locked rule of the protocol; returns one row per candidate arm, or None if base is incomplete."""
    z = runs[runs.bridge == "z24"].pivot(index="seed", columns="arm", values="auroc")
    zba = runs[runs.bridge == "z24"].groupby("arm").ba.mean()
    hb = runs[runs.bridge == "hellbridge"].groupby("arm").auroc.mean()
    if "base" not in z or z["base"].isna().any() or "base" not in hb:
        return None
    rows = []
    for arm in ("whiten", "long", "long_whiten"):
        if arm not in z or z[arm].isna().any() or arm not in hb or len(z) != len(SEEDS):
            continue
        diff = z[arm] - z["base"]
        checks = dict(z24_mean_gain=diff.mean() >= 0.03, z24_every_seed=bool((diff > 0).all()),
                      hb_not_lower=hb[arm] >= hb["base"] - 0.01, z24_ba_not_lower=zba[arm] >= zba["base"] - 0.01)
        rows.append(dict(arm=arm, z24_delta=diff.mean(), z24_min_seed_delta=diff.min(),
                         hb_delta=hb[arm] - hb["base"], z24_ba_delta=zba[arm] - zba["base"],
                         **checks, passes=all(checks.values())))
    if not rows:
        return None
    table = pd.DataFrame(rows)
    passed = table[table.passes]
    if passed.empty:
        print("IMPROVED_TIMESNET none", flush=True)
    else:
        top = passed.z24_delta.max()
        close = passed[passed.z24_delta >= top - 0.005]
        order = {"whiten": 0, "long": 1, "long_whiten": 2}
        print(f"IMPROVED_TIMESNET {min(close.arm, key=order.get)}", flush=True)
    return table


def smoke(tmp, source_dir):
    import torch

    sys.path.insert(0, str(Path(source_dir).resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    rng = np.random.default_rng(0)
    raw = rng.standard_normal((60, 5, 1024)).astype(np.float32)
    raw[40:, 2] *= 2.0
    groups = dict(fit=np.arange(20), ref=np.arange(20, 28), cal=np.arange(28, 34), test=np.arange(34, 40),
                  damage=np.arange(40, 60))
    x = be.preprocess(raw, groups["fit"])[:, :, :128].copy()
    be.PATIENCE = 2
    det, stats = train_timesnet(x, groups, 1, 3, source, torch.device("cpu"), [])
    assert stats["epochs_run"] <= 3
    err = {g: channel_errors(det, x[ids]) for g, ids in groups.items()}
    assert err["test"].shape == (6, 5)
    mean = det.score(x[groups["test"]])
    assert np.allclose(err["test"].mean(1), mean, rtol=1e-4), "per-channel errors must average to the base score"
    w = Whitener(err["ref"])
    s = w(err["damage"])
    assert s.shape == (20,) and np.isfinite(s).all() and (w(err["ref"]) >= 0).all()
    runs = []
    for arm, shift in (("base", 0.0), ("whiten", 0.05), ("long", 0.01), ("long_whiten", 0.04)):
        for k, seed in enumerate(SEEDS):
            for bridge in ("z24", "hellbridge"):
                runs.append(dict(bridge=bridge, arm=arm, seed=seed, auroc=0.7 + shift + 0.001 * k, ba=0.5))
    table = rule(pd.DataFrame(runs))
    assert table.set_index("arm").passes.to_dict() == {"whiten": True, "long": False, "long_whiten": True}
    print("TIMESNET_EADP_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bridges", nargs="+", choices=("z24", "hellbridge"), default=("z24", "hellbridge"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-test", type=Path, metavar="TMPDIR")
    cli = parser.parse_args()
    if cli.smoke_test:
        if cli.baseline_dir is None:
            parser.error("--baseline-dir is required")
        smoke(cli.smoke_test, cli.baseline_dir)
        return
    if cli.out is None:
        parser.error("--out is required")
    if not cli.report_only:
        import torch
        if cli.baseline_dir is None:
            parser.error("--baseline-dir is required")
        sys.path.insert(0, str(cli.baseline_dir.resolve()))
        source = importlib.import_module("run_hellbridge_source_baselines")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device {device}, arms {cli.arms}, seeds {cli.seeds}", flush=True)
        for bridge in cli.bridges:
            run_bridge(cli, bridge, source, device)
    report(cli.out)


if __name__ == "__main__":
    main()
