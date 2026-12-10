"""q1390 Amendment 2: CLMM-Net with the R2 input against CLMM-Net with the time-domain input (R0) on Z24.

Both arms use the CLMM-Net of ``official_benchmark`` (frozen TimesNet, mask-conditioned adapter, whitened residual,
Local Scan block), the same fit, checkpoint and calibration windows, the same seeds, complete input and the
95th-percentile threshold of the calibration scores. Only the input array differs. The sequence length of the
backbone follows the input (1,024 samples for R0, the number of Welch bins for R2).

The development part is scored by default. ``--confirm`` adds the confirmation part and is used only for the
final comparison after this file is committed (docs/protocol_z24_diagnosis.md, Amendment 2).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import eadp_split as ep
from . import z24_diagnosis as zd

ARMS = {"R0": "time-domain input (unchanged CLMM-Net)", "R2": "centred log-Welch + VMD input (changed CLMM-Net)"}
SCORES = ("timesnet_native", "clmm_paper", "clmm_local_scan")    # CLMM-Net is the last one (Local Scan block on)
MAIN = "clmm_local_scan"
RULE = dict(auroc=0.03, ba=0.03, seeds_higher=8)


def disable_spectral_gain():
    """Replace the 512-sample Welch statistic of the spectral gain block by zeros (Amendment 3).

    With complete input the three reported scores (native, paper, Local Scan) do not use that statistic, so this
    changes no reported score; ``smoke`` checks it. It is needed because R2 is itself a spectrum of about 85 bins.
    """
    import torch

    from . import hellbridge_spectral_kaggle as hsk

    def stub(observed, predicted, hann, in_band, segment_consensus):
        zeros = torch.zeros(observed.shape[0], device=observed.device, dtype=observed.dtype)
        psd = torch.zeros(observed.shape[0], observed.shape[1], in_band.shape[1], device=observed.device,
                          dtype=observed.dtype)
        return zeros, psd, (zeros if segment_consensus else None)

    original = hsk.spectrum_statistics
    hsk.spectrum_statistics = stub
    return original


def load(cli):
    from .z24_v31 import load_z24

    meta, raw = load_z24(cli.z24_root)
    groups = zd.parts(meta, cli.confirm)
    use = np.sort(np.concatenate(list(groups.values())))
    remap = {old: new for new, old in enumerate(use)}
    groups = {k: np.array([remap[i] for i in v]) for k, v in groups.items()}
    return meta.iloc[use].reset_index(drop=True), raw[use], groups


def build_block(x, groups, seed, cli, folder, device):
    import argparse as ap

    from .band_baseline_benchmark import LossRows
    from .qugs_hellbridge_benchmark import LocalScanTimesNet

    options = ap.Namespace(active_models=("timesnet_native",), dataset="Z24EADP", seed=seed, epochs=cli.max_epochs,
                           batch_size=1, train_batch_size=cli.batch, layer_probe=False,
                           epoch_losses=LossRows(folder / "epoch_losses.csv"))
    return LocalScanTimesNet(x[groups["fit"]], x[groups["ref"]], seed, options, device, "z24-eadp", None,
                             adapter_log=LossRows(folder / "adapter_losses.csv"), patience=cli.patience,
                             adapter_epochs=cli.max_epochs, checkpoint_log=LossRows(folder / "checkpoints.csv"))


def score_groups(block, x, groups):
    full = np.ones(x.shape[1], dtype=bool)
    out = {}
    for name, ids in groups.items():
        if name in ("fit", "ref"):
            continue
        out[name] = block.scores(*block.prepare(x[ids]), kept=full)
    return out


def run(cli):
    import torch

    disable_spectral_gain()
    meta, raw, groups = load(cli)
    states = meta.state.astype(int).to_numpy()
    which = ["dev"] + (["conf"] if cli.confirm else [])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, state_rows = [], []
    for arm in cli.arms:
        x = zd.represent(arm, raw, meta, groups["fit"])
        print(f"{arm}: input {x.shape}", flush=True)
        for seed in cli.seeds:
            folder = cli.out / arm / str(seed)
            if (folder / "metrics.csv").is_file():
                rows.append(pd.read_csv(folder / "metrics.csv"))
                continue
            folder.mkdir(parents=True, exist_ok=True)
            start = time.time()
            try:
                block = build_block(x, groups, seed, cli, folder, device)
                scored = score_groups(block, x, groups)
            except Exception as error:           # reported as a failed run, as the protocol requires
                print(f"  FAILED {arm} seed={seed}: {error!r}", flush=True)
                frame = pd.DataFrame([dict(arm=arm, seed=seed, part="-", failed=repr(error))])
                frame.to_csv(folder / "metrics.csv", index=False)
                rows.append(frame)
                continue
            columns = list(block.columns)
            assert columns[-1] == MAIN, columns
            result = []
            for part in which:
                for k, name in enumerate(columns):
                    s = dict(cal=scored["cal"][:, k], test=scored[f"{part}_test"][:, k],
                             damage=scored[f"{part}_damage"][:, k])
                    result.append(dict(arm=arm, seed=seed, part=part, score=name, seconds=round(time.time() - start, 1),
                                       **ep.metrics(s)))
                    if name == MAIN:
                        st = states[groups[f"{part}_damage"]]
                        for state in sorted(set(st)):
                            state_rows.append(dict(arm=arm, seed=seed, part=part, state=state,
                                                   auroc=ep.rank_auc(s["test"], s["damage"][st == state])))
            frame = pd.DataFrame(result)
            frame.to_csv(folder / "metrics.csv", index=False)
            np.savez_compressed(folder / "scores.npz", **{f"{g}_{c}": v[:, k] for g, v in scored.items()
                                                          for k, c in enumerate(columns)})
            rows.append(frame)
            main = frame[(frame.score == MAIN) & (frame.part == which[-1])].iloc[0]
            print(f"  {arm} seed={seed}: AUROC {main.auroc:.4f} BA {main.ba:.4f} ({main.seconds}s)", flush=True)
            del block
            if device.type == "cuda":
                torch.cuda.empty_cache()
    cli.out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(cli.out / "transfer_metrics.csv", index=False)
    if state_rows:
        pd.DataFrame(state_rows).to_csv(cli.out / "transfer_auroc_by_state.csv", index=False)
    decide(cli.out)


def decide(out, part=None):
    """Apply the acceptance rule of the protocol to the stored per-seed metrics."""
    runs = pd.read_csv(out / "transfer_metrics.csv")
    runs = runs[runs.part.ne("-")] if "part" in runs else runs
    part = part or ("conf" if (runs.part == "conf").any() else "dev")
    main = runs[(runs.score == MAIN) & (runs.part == part)]
    wide = main.pivot(index="seed", columns="arm", values=["auroc", "ba"]).dropna()
    if not {"R0", "R2"} <= set(wide["auroc"].columns):
        print("Only one arm available; no paired comparison.", flush=True)
        return
    d_auc = wide["auroc"]["R2"] - wide["auroc"]["R0"]
    d_ba = wide["ba"]["R2"] - wide["ba"]["R0"]
    summary = dict(part=part, seeds=len(wide), auroc_R0=wide["auroc"]["R0"].mean(), auroc_R2=wide["auroc"]["R2"].mean(),
                   ba_R0=wide["ba"]["R0"].mean(), ba_R2=wide["ba"]["R2"].mean(), delta_auroc=d_auc.mean(),
                   delta_ba=d_ba.mean(), seeds_auroc_higher=int((d_auc > 0).sum()))
    summary["adopted"] = bool(summary["seeds"] == 10 and summary["delta_auroc"] >= RULE["auroc"]
                              and summary["delta_ba"] >= RULE["ba"] and summary["seeds_auroc_higher"] >= RULE["seeds_higher"])
    pd.DataFrame([summary]).to_csv(out / "transfer_decision.csv", index=False)
    note = "" if part == "conf" else " (development part: informative only, the rule applies to the confirmation part)"
    print(pd.DataFrame([summary]).round(4).to_string(index=False) + note, flush=True)


def smoke():
    import tempfile

    import torch

    from . import hellbridge_spectral_kaggle as hsk

    rng = np.random.default_rng(0)
    cli = argparse.Namespace(max_epochs=2, patience=1, batch=4)

    def make(length):
        x = rng.standard_normal((30, 5, length)).astype(np.float32)
        return x, dict(fit=np.arange(0, 12), ref=np.arange(12, 18), cal=np.arange(18, 24),
                       dev_test=np.arange(24, 27), dev_damage=np.arange(27, 30))

    # 1. at 1,024 samples the stub must not change the three reported scores
    x, groups = make(1024)
    with tempfile.TemporaryDirectory() as tmp:
        block = build_block(x, groups, 1, cli, Path(tmp), torch.device("cpu"))
        full = score_groups(block, x, groups)
        original = disable_spectral_gain()
        try:
            stubbed = score_groups(block, x, groups)
        finally:
            hsk.spectrum_statistics = original
    cols = list(block.columns)
    keep = [cols.index(name) for name in SCORES]
    for name in full:
        assert np.allclose(full[name][:, keep], stubbed[name][:, keep], atol=1e-6), name
    # 2. complete input: the paper score equals the native score (adapter and gain head are inactive)
    native, paper = cols.index("timesnet_native"), cols.index("clmm_paper")
    assert np.allclose(full["cal"][:, native], full["cal"][:, paper]), "paper score differs from native"
    print("  complete input: clmm_paper == timesnet_native; Local Scan adds", 
          float(np.abs(full["cal"][:, cols.index(MAIN)] - full["cal"][:, native]).mean()), flush=True)
    # 3. R2-sized input runs with the stub
    disable_spectral_gain()
    x, groups = make(96)
    with tempfile.TemporaryDirectory() as tmp:
        block = build_block(x, groups, 1, cli, Path(tmp), torch.device("cpu"))
        scored = score_groups(block, x, groups)
        for name, value in scored.items():
            assert value.shape == (len(groups[name]), len(block.columns)) and np.isfinite(value[:, keep]).all(), name
    print("Z24_TRANSFER_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(zd.SEEDS))
    parser.add_argument("--batch", type=int, default=60)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--confirm", action="store_true",
                        help="also score the confirmation part; use only for the final comparison")
    parser.add_argument("--decide-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke()
        return
    if cli.out is None:
        parser.error("--out is required")
    if cli.decide_only:
        decide(cli.out)
        return
    if cli.z24_root is None:
        parser.error("--z24-root is required")
    run(cli)


if __name__ == "__main__":
    main()
