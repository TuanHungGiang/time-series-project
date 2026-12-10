"""Z24 diagnosis of spectral inputs (docs/protocol_z24_diagnosis.md, q1390).

Rungs R0-R3 give every detector the same data, split, seed and threshold rule; only the input changes.

* R0: time-domain input of ``baselines_eadp.preprocess``.
* R1: uncentred log-Welch spectra, within-record VMD, per-coordinate z-score on the fit windows.
* R2: R1 with each channel's log spectrum centred across frequency.
* R3: R2 plus the square-root power shares of the five reference bands (EADP itself; diagnostic only).

Development windows are scored by default. The confirmation windows are not loaded unless ``--confirm``.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch
from scipy.stats import spearmanr

from . import eadp_split as ep

FS, NPERSEG, BAND, HALF_WIDTH = 100.0, 256, (2.0, 35.0), 0.3
DEV_STATES = (3, 5, 7, 9, 11, 13, 15, 17)
CONF_STATES = (4, 6, 10, 12, 14, 16)
DEV_SETUP, CONF_SETUP = 8, 9
RUNGS = ("R0", "R1", "R2", "R3")
SEEDS = (20270905, 20270913, 20270929, 20271011, 20271027, 20271109, 20271123, 20271207, 20271219, 20280103)


# ------------------------------------------------------------------ VMD

def vmd_low(f, alpha=150.0, modes=2, iterations=300, tol=1e-7):
    """First (zero-frequency) mode of a two-mode variational mode decomposition, batched over rows of ``f``.

    Same algorithm as Dragomiretskiy and Zosso (2014) with the first centre frequency pinned at zero,
    no dual ascent (tau = 0) and a mirrored extension of the signal.
    """
    f = np.asarray(f, np.float64)
    batch, n = f.shape
    mirrored = np.concatenate([f[:, : n // 2][:, ::-1], f, f[:, n // 2:][:, ::-1]], axis=1)
    m = mirrored.shape[1]
    freqs = (np.arange(1, m + 1) / m) - 0.5 - 1.0 / m
    f_hat = np.fft.fftshift(np.fft.fft(mirrored, axis=1), axes=1)
    f_plus = f_hat.copy()
    f_plus[:, : m // 2] = 0
    omega = np.array([0.5 / modes * k for k in range(modes)])
    omega[0] = 0.0
    u = np.zeros((modes, batch, m), complex)
    for _ in range(iterations):
        previous = u.copy()
        total = u.sum(0) - u[0]
        for k in range(modes):
            others = u.sum(0) - u[k]
            u[k] = (f_plus - others) / (1.0 + alpha * (freqs - omega[k]) ** 2)
            if k:
                power = np.abs(u[k][:, m // 2:]) ** 2
                omega[k] = float((freqs[m // 2:] * power).sum() / max(power.sum(), 1e-30))
        del total
        if np.sum(np.abs(u - previous) ** 2) / m < tol * m:
            break
    half = np.zeros((batch, m), complex)
    half[:, m // 2:] = u[0][:, m // 2:]
    half[:, m // 2:0:-1] = np.conj(u[0][:, m // 2:])
    half[:, 0] = np.conj(half[:, -1])
    mode = np.real(np.fft.ifft(np.fft.ifftshift(half, axes=1), axis=1))
    return mode[:, m // 4: m // 4 + n]


# ------------------------------------------------------------------ representations

def welch_bins(raw):
    f, power = welch(raw, fs=FS, nperseg=NPERSEG, noverlap=NPERSEG // 2, axis=-1)
    keep = (f >= BAND[0]) & (f <= BAND[1])
    return f[keep], power[..., keep]


def smooth_records(x, meta):
    """Replace every coordinate by the low-frequency VMD mode along the windows of its own record."""
    out = np.empty_like(x)
    for _, idx in meta.groupby("record_id").indices.items():
        order = idx[np.argsort(meta.window_index.to_numpy()[idx])]
        series = x[order].reshape(len(order), -1).T
        out[order] = vmd_low(series).T.reshape(len(order), *x.shape[1:])
    return out


def reference_bands(freqs, fit_power):
    """Five most prominent peaks of the healthy mean log spectrum and the bins within +-0.3 Hz (at least one)."""
    mean = np.log10(fit_power.mean(axis=(0, 1)) + 1e-20)
    peaks, props = find_peaks(mean, prominence=0)
    top = np.sort(peaks[np.argsort(-props["prominences"])[:5]])
    bands = []
    for p in top:
        bins = np.flatnonzero(np.abs(freqs - freqs[p]) <= HALF_WIDTH)
        bands.append(bins if len(bins) else np.array([p]))
    return bands


def share_insertion(y, power, fit, bands):
    """EADP power-share insertion (Eq. 5-6 of the preprint) on standardised spectra ``y`` of shape (n, C, K)."""
    share = np.stack([np.sqrt(power[:, :, b].sum(-1) / np.maximum(power[:, :, b].sum(-1).sum(1, keepdims=True), 1e-30))
                      for b in bands], axis=-1)                                   # (n, C, B)
    mean = share[fit].mean(0, keepdims=True)
    direction = mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
    cosine = np.clip((share[fit] * direction).sum(1), -1, 1)
    scale = np.maximum(np.median(np.sqrt(1 - cosine ** 2), axis=0), 1e-6)             # (B,)
    z = (share - mean) / scale
    unit = [np.ones(len(b)) / np.sqrt(len(b)) for b in bands]
    removed, inserted = y.copy(), np.zeros_like(y)
    for j, (b, e) in enumerate(zip(bands, unit)):
        removed[:, :, b] -= (y[:, :, b] @ e)[..., None] * e
        inserted[:, :, b] += z[:, :, j, None] * e
    kappa = np.sqrt(np.mean(removed[fit] ** 2) / max(np.mean(inserted[fit] ** 2), 1e-12))
    mixed = removed + kappa * inserted
    gamma = np.sqrt(np.mean(y[fit] ** 2) / max(np.mean(mixed[fit] ** 2), 1e-12))
    return (gamma * mixed).astype(np.float32)


def represent(rung, raw, meta, fit):
    """Return the input array (n, C, L) of a rung. ``fit`` indexes the healthy fit windows."""
    if rung == "R0":
        from .baselines_eadp import preprocess
        return preprocess(raw, fit)
    freqs, power = welch_bins(raw.astype(np.float64))
    log = np.log10(power + 1e-20)
    if rung != "R1":
        log = log - log.mean(-1, keepdims=True)
    smooth = smooth_records(log.astype(np.float64), meta)
    mean = smooth[fit].mean(0, keepdims=True)
    std = np.maximum(smooth[fit].std(0, keepdims=True), 1e-6)
    y = ((smooth - mean) / std).astype(np.float32)
    if rung == "R3":
        y = share_insertion(y, power, fit, reference_bands(freqs, power[fit]))
    return y


# ------------------------------------------------------------------ partition

def parts(meta, confirm):
    role = ep.z24_partition(meta)
    state = meta.state.astype(int).to_numpy()
    setup = meta.setup.astype(int).to_numpy()
    names = {"fit": role == "fit", "ref": role == "ref", "cal": role == "cal"}
    names["dev_test"] = (role == "test") & (setup == DEV_SETUP)
    names["dev_damage"] = (role == "damage") & np.isin(state, DEV_STATES)
    if confirm:
        names["conf_test"] = (role == "test") & (setup == CONF_SETUP)
        names["conf_damage"] = (role == "damage") & np.isin(state, CONF_STATES)
    return {k: np.flatnonzero(v) for k, v in names.items()}


def evaluate(scores, which):
    s = {"cal": scores["cal"], "test": scores[f"{which}_test"], "damage": scores[f"{which}_damage"]}
    return ep.metrics(s)


def run(cli):
    from .z24_v31 import load_z24

    meta, raw = load_z24(cli.z24_root)
    groups = parts(meta, cli.confirm)
    use = np.sort(np.concatenate(list(groups.values())))
    remap = {old: new for new, old in enumerate(use)}
    groups = {k: np.array([remap[i] for i in v]) for k, v in groups.items()}
    meta, raw = meta.iloc[use].reset_index(drop=True), raw[use]
    print({k: len(v) for k, v in groups.items()}, flush=True)
    which = ["dev"] + (["conf"] if cli.confirm else [])
    rows, state_rows, diag_rows = [], [], []
    source, device = None, None
    deep = [m for m in cli.models if m != "pca_spe"]
    if deep:
        import importlib
        import sys

        import torch
        sys.path.insert(0, str(cli.baseline_dir.resolve()))
        source = importlib.import_module("run_hellbridge_source_baselines")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from . import baselines_eadp as be

    be.BATCH = cli.batch
    be.MAX_EPOCHS, be.PATIENCE = cli.max_epochs, cli.patience
    for rung in cli.rungs:
        x = represent(rung, raw, meta, groups["fit"])
        print(f"{rung}: input {x.shape}", flush=True)
        for model in cli.models:
            for seed in (cli.seeds if model != "pca_spe" else cli.seeds[:1]):
                try:
                    det, stats = be.train(model, x[groups["fit"]], x[groups["ref"]], seed, source, device, [])
                    scores = {g: det.score(x[i]) for g, i in groups.items() if g != "fit"}
                except Exception as error:  # a detector that cannot take this input shape is reported, not hidden
                    print(f"  FAILED {rung} {model} seed={seed}: {error!r}", flush=True)
                    rows.append(dict(rung=rung, model=model, seed=seed, part="-", failed=repr(error)))
                    continue
                for part in which:
                    row = dict(rung=rung, model=model, seed=seed, part=part, **stats, **evaluate(scores, part))
                    rows.append(row)
                    states = meta.state.astype(int).to_numpy()[groups[f"{part}_damage"]]
                    for st in sorted(set(states)):
                        state_rows.append(dict(rung=rung, model=model, seed=seed, part=part, state=st,
                                               auroc=ep.rank_auc(scores[f"{part}_test"],
                                                                 scores[f"{part}_damage"][states == st])))
                    evaluated = np.r_[groups[f"{part}_test"], groups[f"{part}_damage"]]
                    value = np.r_[scores[f"{part}_test"], scores[f"{part}_damage"]]
                    energy = np.log(np.square(raw[evaluated]).mean(axis=(1, 2)) + 1e-12)
                    diag_rows.append(dict(rung=rung, model=model, seed=seed, part=part,
                                          healthy_separation_auc=ep.rank_auc(scores["cal"], scores[f"{part}_test"]),
                                          spearman_log_energy=float(spearmanr(value, energy)[0])))
                print(f"  {rung} {model} seed={seed}: AUROC {rows[-1].get('auroc', float('nan')):.4f}", flush=True)
    cli.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cli.out / "d1_metrics.csv", index=False)
    pd.DataFrame(state_rows).to_csv(cli.out / "d2_auroc_by_state.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(cli.out / "d3_d4_separation_energy.csv", index=False)
    if not cli.skip_d5:
        d5(cli, raw, meta, groups)
    summarize(cli.out)


def d5(cli, raw, meta, groups):
    """Leave-one-channel-out and leave-one-band-out PCA-SPE AUROC change on the development part."""
    from sklearn.decomposition import PCA

    def pca_auc(x):
        flat = lambda a: a.reshape(len(a), -1)
        model = PCA(n_components=0.95, svd_solver="full").fit(flat(x[groups["fit"]]))
        sc = lambda i: np.square(flat(x[i]) - model.inverse_transform(model.transform(flat(x[i])))).mean(1)
        return ep.rank_auc(sc(groups["dev_test"]), sc(groups["dev_damage"]))

    rows = []
    freqs, power = welch_bins(raw.astype(np.float64))
    bands = reference_bands(freqs, power[groups["fit"]])
    for rung in cli.rungs:
        x = represent(rung, raw, meta, groups["fit"])
        base = pca_auc(x)
        for c in range(x.shape[1]):
            rows.append(dict(rung=rung, kind="channel", item=c, auroc=pca_auc(np.delete(x, c, axis=1)), base=base))
        if rung != "R0":
            for j, b in enumerate(bands):
                rows.append(dict(rung=rung, kind="band", item=f"{freqs[b[0]]:.2f} Hz", base=base,
                                 auroc=pca_auc(np.delete(x, b, axis=2))))
    out = pd.DataFrame(rows)
    out["delta"] = out.auroc - out.base
    out.to_csv(cli.out / "d5_leave_one_out_pca.csv", index=False)


def summarize(out):
    runs = pd.read_csv(out / "d1_metrics.csv")
    ok = runs.loc[runs.part.ne("-")]
    cols = ["auroc", "pauc05", "recall_fpr05", "recall_thr", "fpr_thr", "ba"]
    table = ok.groupby(["part", "rung", "model"])[cols].agg(["mean", "std"])
    table.columns = [f"{a}_{b}" for a, b in table.columns]
    table.reset_index().to_csv(out / "summary.csv", index=False)
    print(table.round(4).to_string(), flush=True)


# ------------------------------------------------------------------ smoke test

def smoke():
    rng = np.random.default_rng(0)
    t = np.arange(240)
    low = np.sin(2 * np.pi * t / 120)[None]
    mix = low + 0.3 * np.sin(2 * np.pi * t / 6)[None]
    mode = vmd_low(mix)
    assert np.corrcoef(mode[0], low[0])[0, 1] > 0.95, "VMD mode 1 should recover the slow component"
    n = 60
    raw = rng.standard_normal((n, 5, 1024)).astype(np.float32)
    raw[:, 2] += 3 * np.sin(2 * np.pi * 5.13 * np.arange(1024) / FS)
    meta = pd.DataFrame(dict(record_id=np.repeat([0, 1, 2], 20), window_index=np.tile(np.arange(20), 3)))
    fit = np.arange(40)
    out = {r: represent(r, raw, meta, fit) for r in RUNGS}
    assert out["R1"].shape == out["R2"].shape == out["R3"].shape and np.isfinite(out["R3"]).all()
    gain = raw.copy()
    gain[40:, 1] *= 5.0                      # a level change on one channel after the fit windows
    r2 = represent("R2", gain, meta, fit)
    assert np.allclose(r2[:, 1], out["R2"][:, 1], atol=1e-3), "R2 must be invariant to a gain on one channel"
    r1 = represent("R1", gain, meta, fit)
    assert not np.allclose(r1[40:, 1], out["R1"][40:, 1], atol=1e-3), "R1 keeps the channel level"
    print("Z24_DIAGNOSIS_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rungs", nargs="+", choices=RUNGS, default=list(RUNGS))
    parser.add_argument("--models", nargs="+", default=list(("pca_spe", "lstm_ae", "tranad", "timesnet",
                                                              "moderntcn", "scatterad", "cnn_ae_1d")))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--batch", type=int, default=60)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--skip-d5", action="store_true", help="leave D5 to another process")
    parser.add_argument("--confirm", action="store_true",
                        help="also score the confirmation part; use only after the transfer change is committed")
    parser.add_argument("--smoke-test", action="store_true")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke()
        return
    if cli.z24_root is None or cli.out is None:
        parser.error("--z24-root and --out are required")
    if any(m != "pca_spe" for m in cli.models) and cli.baseline_dir is None:
        parser.error("--baseline-dir is required for the deep detectors")
    run(cli)


if __name__ == "__main__":
    main()
