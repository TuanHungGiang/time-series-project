"""Spectral-shape scoring head for TimesNet on the EADP partition (docs/en/protocol_timesnet_spectral_head.md)."""

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines_eadp as be
from . import eadp_split as ep
from .timesnet_eadp import train_timesnet

HEADS = ("mse", "spectral")
SEED = 20270905
NPERSEG, NOVERLAP, BAND = 256, 128, (0.5, 30.0)


def shape(x):
    """Welch spectra per channel in 0.5-30 Hz, each normalised to unit sum; x (N, C, T) -> (N, C, F)."""
    from scipy.signal import welch

    f, p = welch(x, fs=be.FS, nperseg=NPERSEG, noverlap=NOVERLAP, window="hann", axis=-1)
    keep = (f >= BAND[0]) & (f <= BAND[1])
    p = p[..., keep]
    return p / np.maximum(p.sum(-1, keepdims=True), 1e-20)


def hellinger2(p, q):
    """Squared Hellinger distance between unit-sum spectra, mean over channels; (N, C, F) -> (N,)."""
    return np.clip(1.0 - np.sqrt(p * q).sum(-1), 0.0, None).mean(-1)


def heads(det, x):
    import torch

    mse, spec = [], []
    with torch.no_grad():
        for start in range(0, len(x), be.INFER):
            batch = torch.from_numpy(x[start:start + be.INFER]).to(det.device)
            rec = det.source.model_forward(det.name, det.model, batch)
            mse.append((batch - rec).square().mean((1, 2)).cpu().numpy())
            xb, rb = batch.cpu().numpy().astype(np.float64), rec.cpu().numpy().astype(np.float64)
            spec.append(hellinger2(shape(xb), shape(rb)))
    return {"mse": np.concatenate(mse), "spectral": np.concatenate(spec)}


def within_setup(meta, groups, s):
    setup = meta.setup.to_numpy()
    out = {}
    for k in (8, 9):
        h = s["test"][setup[groups["test"]] == k]
        d = s["damage"][setup[groups["damage"]] == k]
        out[f"within_setup{k}"] = ep.rank_auc(h, d) if len(h) and len(d) else np.nan
    out["within_setup_mean"] = float(np.nanmean(list(out.values())))
    return out


def run_bridge(cli, bridge, source, device):
    import torch

    target = cli.out / bridge
    if all((target / h / "metrics.csv").is_file() for h in HEADS):
        return
    meta, x, groups = be.load_bridge(cli, bridge)
    states = meta.state.to_numpy()[groups["damage"]]
    print(f"== {bridge} timesnet seed {SEED}", flush=True)
    curve, start = [], time.time()
    det, stats = train_timesnet(x, groups, SEED, 50, source, device, curve)
    seconds = round(time.time() - start, 1)
    torch.save(det.model.state_dict(), target / "timesnet_state.pt")
    pd.DataFrame(curve).to_csv(target / "curve.csv", index=False)
    per = {g: heads(det, x[ids]) for g, ids in groups.items() if g != "fit"}
    for head in HEADS:
        s = {g: v[head] for g, v in per.items()}
        row = dict(bridge=bridge, head=head, seed=SEED, seconds=seconds, **stats, **ep.metrics(s))
        if bridge == "z24":
            row.update(within_setup(meta, groups, s))
        per_state = [dict(bridge=bridge, head=head, state=st, auroc=ep.rank_auc(s["test"], s["damage"][states == st]))
                     for st in sorted(set(states))]
        (target / head).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target / head / "scores.npz", **s)
        pd.DataFrame(per_state).to_csv(target / head / "states.csv", index=False)
        pd.DataFrame([row]).to_csv(target / head / "metrics.csv", index=False)
        print(f"   {bridge} {head}: AUROC {row['auroc']:.4f} recall@5% {row['recall_fpr05']:.4f} "
              f"recall@10% {row['recall_fpr10']:.4f} BA {row['ba']:.4f}", flush=True)
    del det
    if device.type == "cuda":
        torch.cuda.empty_cache()


def rule(runs):
    r = runs.set_index(["bridge", "head"])
    if not {("z24", "mse"), ("z24", "spectral"), ("hellbridge", "mse"), ("hellbridge", "spectral")} <= set(r.index):
        return None
    z, zm = r.loc[("z24", "spectral")], r.loc[("z24", "mse")]
    hb, hbm = r.loc[("hellbridge", "spectral")], r.loc[("hellbridge", "mse")]
    checks = dict(z24_auroc_gain=z.auroc - zm.auroc >= 0.03,
                  z24_recall_fpr05_higher=z.recall_fpr05 > zm.recall_fpr05,
                  z24_recall_fpr10_higher=z.recall_fpr10 > zm.recall_fpr10,
                  z24_within_setup_higher=z.within_setup_mean > zm.within_setup_mean,
                  hb_not_lower=hb.auroc >= hbm.auroc - 0.01)
    row = dict(z24_auroc_delta=z.auroc - zm.auroc, z24_recall05_delta=z.recall_fpr05 - zm.recall_fpr05,
               z24_recall10_delta=z.recall_fpr10 - zm.recall_fpr10,
               z24_within_setup_delta=z.within_setup_mean - zm.within_setup_mean, hb_auroc_delta=hb.auroc - hbm.auroc,
               **checks, go_three_seeds=all(checks.values()))
    return pd.DataFrame([row])


def report(out):
    paths = sorted(out.glob("*/*/metrics.csv"))
    if not paths:
        return
    runs = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    runs.to_csv(out / "runs.csv", index=False)
    show = [c for c in ["bridge", "head", "auroc", "pauc05", "recall_fpr10", "recall_fpr05", "recall_thr", "fpr_thr",
                        "ba", "within_setup8", "within_setup9", "within_setup_mean", "state08_alarm", "best_epoch"]
            if c in runs]
    print(runs[show].round(4).to_string(index=False), flush=True)
    st = pd.concat([pd.read_csv(p.with_name("states.csv")) for p in paths], ignore_index=True)
    st.pivot_table(index=["bridge", "head"], columns="state", values="auroc").round(4).to_csv(out / "auroc_by_state.csv")
    verdict = rule(runs)
    if verdict is not None:
        verdict.to_csv(out / "rule.csv", index=False)
        print(verdict.round(4).T.to_string(), flush=True)
        print(f"SPECTRAL_HEAD_GO {bool(verdict.go_three_seeds.iloc[0])}", flush=True)


def smoke(tmp, source_dir):
    import torch

    sys.path.insert(0, str(Path(source_dir).resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    rng = np.random.default_rng(0)
    t = np.arange(1024) / be.FS
    a = np.sin(2 * np.pi * 5 * t)[None, None]
    assert hellinger2(shape(a), shape(a))[0] < 1e-12
    shifted = np.sin(2 * np.pi * 5 * t + 1.3)[None, None]
    assert hellinger2(shape(a), shape(shifted))[0] < 0.02, "phase shift must barely change the spectral score"
    assert np.square(a - shifted).mean() > 0.5, "while it changes the waveform MSE"
    other = np.sin(2 * np.pi * 12 * t)[None, None]
    assert hellinger2(shape(a), shape(other))[0] > 0.5
    assert np.allclose(hellinger2(shape(a), shape(3 * a)), 0, atol=1e-12), "level must not matter"
    raw = rng.standard_normal((60, 5, 1024)).astype(np.float32)
    groups = dict(fit=np.arange(20), ref=np.arange(20, 28), cal=np.arange(28, 34), test=np.arange(34, 40),
                  damage=np.arange(40, 60))
    x = be.preprocess(raw, groups["fit"])[:, :, :512].copy()
    be.PATIENCE = 2
    det, _ = train_timesnet(x, groups, 1, 2, source, torch.device("cpu"), [])
    h = heads(det, x[groups["damage"]])
    assert np.allclose(h["mse"], det.score(x[groups["damage"]]), rtol=1e-4)
    assert h["spectral"].shape == (20,) and np.isfinite(h["spectral"]).all()
    meta = pd.DataFrame(dict(setup=np.r_[np.zeros(34, int), np.repeat([8, 9], 3), np.tile([8, 9], 10)]))
    s = dict(test=np.zeros(6), damage=np.ones(20))
    assert within_setup(meta, groups, s)["within_setup_mean"] == 1.0
    runs = pd.DataFrame([dict(bridge="z24", head="mse", auroc=0.70, recall_fpr05=0.1, recall_fpr10=0.2, within_setup_mean=0.7),
                         dict(bridge="z24", head="spectral", auroc=0.74, recall_fpr05=0.2, recall_fpr10=0.3,
                              within_setup_mean=0.75),
                         dict(bridge="hellbridge", head="mse", auroc=0.93),
                         dict(bridge="hellbridge", head="spectral", auroc=0.925)])
    assert bool(rule(runs).go_three_seeds.iloc[0])
    runs.loc[3, "auroc"] = 0.90
    assert not bool(rule(runs).go_three_seeds.iloc[0])
    print("TIMESNET_SPECTRAL_HEAD_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bridges", nargs="+", choices=("z24", "hellbridge"), default=("z24", "hellbridge"))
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
        print(f"Device {device}, seed {SEED}", flush=True)
        for bridge in cli.bridges:
            run_bridge(cli, bridge, source, device)
    report(cli.out)


if __name__ == "__main__":
    main()
