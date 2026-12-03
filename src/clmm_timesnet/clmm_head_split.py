"""Clean-input whitening control and scoring-head decomposition for CLMM-Net (docs/en/protocol_clmm_head_split.md)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (20270905, 20270913, 20270929, 20271011, 20271027,
         20271109, 20271123, 20271207, 20271219, 20280103)
DATASETS = ("HellBridge", "Z24")
HEADS = ("timesnet_native", "adapter_mse", "clmm_gain_old", "paper_clmm",
         "clmm_whitened_residual", "e_adapter", "e_native")
# Heads that add the error-change term; on Z24 it is added as anomaly evidence in either tail.
GAIN_HEADS = ("clmm_gain_old", "paper_clmm", "clmm_whitened_residual")
EXTRA = ("e_adapter", "e_native", "paper_clmm")
CONDITIONS = ("clean", "sensor_0.10", "sensor_0.30", "sensor_0.50")
CONTRASTS = {
    "whitening_with_adapter": ("e_adapter", "adapter_mse"),
    "whitening_without_adapter": ("e_native", "timesnet_native"),
    "error_change_with_whitening": ("clmm_whitened_residual", "e_adapter"),
    "error_change_with_mse": ("clmm_gain_old", "adapter_mse"),
    "adapter_with_whitening": ("e_adapter", "e_native"),
    "adapter_with_mse": ("adapter_mse", "timesnet_native"),
}
PAPER_50 = {"HellBridge": dict(paper_clmm=0.7758, adapter_mse=0.7309, timesnet_native=0.7305),
            "Z24": dict(paper_clmm=0.8273, adapter_mse=0.8191, timesnet_native=0.8183)}
N_BOOT = 5000


def head_split_classes():
    """Audit classes built lazily (torch import)."""
    import torch

    from .hellbridge_spectral_kaggle import fit_residual_whitening, healthy_scale, residual_energies
    from .step0_sanity import whitening_classes

    full_mask, _ = whitening_classes()

    class HeadSplit(full_mask):
        def reference_audit(self, reference, group, args):
            super().reference_audit(reference, group, args)
            self.base_columns = tuple(self.columns)
            self.columns = (*self.base_columns, *EXTRA)
            self.native_references = {}

        def base_residual(self, chunk, mask):
            predicted, _ = self.predict_observed(chunk, mask, enabled=False)
            return chunk[:, mask] - predicted

        def native_reference(self, kept, mask):
            key = tuple(bool(k) for k in kept)
            if key not in self.native_references:
                size = self.detector.batch_size
                whitening = fit_residual_whitening(torch.cat([self.base_residual(c, mask)
                                                              for c in self.healthy_fit.split(size)]))
                energies = torch.cat([residual_energies(self.base_residual(c, mask), whitening)
                                      for c in self.healthy.split(size)]).cpu().numpy()[:, 1]
                self.native_references[key] = (whitening, *healthy_scale(energies))
            return self.native_references[key]

        @torch.no_grad()
        def scores(self, data, kept):
            kept = np.asarray(kept, dtype=bool)
            base = super().scores(data, kept)
            col = list(self.base_columns).index
            whitened, legacy, on = (base[:, col(m)] for m in ("clmm_whitened_residual", "clmm_gain_old", "adapter_mse"))
            e_adapter = whitened - (legacy - on)
            device = self.detector.device
            mask = torch.as_tensor(kept, device=device)
            whitening, center, scale = self.native_reference(kept, mask)
            energies = torch.cat([residual_energies(self.base_residual(c, mask), whitening)
                                  for c in torch.as_tensor(data, device=device).split(self.detector.batch_size)])
            e_native = (energies.cpu().numpy()[:, 1] - center) / scale
            paper = whitened if not kept.all() else legacy
            return np.column_stack((base, e_adapter, e_native, paper))

    class Z24HeadSplit(HeadSplit):
        def reference_audit(self, reference, group, args):
            super().reference_audit(reference, group, args)
            self.pick = [self.columns.index(m) for m in HEADS]
            self.columns = (*HEADS, *(f"{m}_lower_raw" for m in GAIN_HEADS))

        def scores(self, data, kept):
            upper = super().scores(data, kept)[:, self.pick]
            bonus = upper[:, HEADS.index("clmm_gain_old")] - upper[:, HEADS.index("adapter_mse")]
            lower = upper[:, [HEADS.index(m) for m in GAIN_HEADS]] - 2 * bonus[:, None]
            return np.column_stack((upper, lower))

    return HeadSplit, Z24HeadSplit


def orient_z24(rows):
    from .mask_pair_block import native_score_direction

    sign = native_score_direction("Z24", pd.DataFrame(rows))
    for row in rows:
        for method in GAIN_HEADS:
            lower = row.pop(f"{method}_lower_raw")
            if sign == -1:
                row[method] = lower
    return sign


def run_dataset(dataset, cli, seed, out, device):
    from .mask_pair_block import evaluate, run_hellbridge, run_z24

    hb_cls, z24_cls = head_split_classes()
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
        sign = orient_z24(rows)
        metrics = evaluate("Z24", rows, masks, fits, out, methods=HEADS, share_native_direction=True)
        (out / "score_tail.txt").write_text("upper\n" if sign == 1 else "lower\n", encoding="utf-8")
    return metrics


def seed_table(metrics, dataset, seed):
    part = metrics.loc[metrics.policy.eq("masked_q90")]
    cols = ["auc", "recall_low_fpr", "recall", "fpr", "ba"]
    table = part.groupby(["condition", "method"])[cols].mean().reset_index()
    return table.assign(dataset=dataset, seed=seed)


def boot(values, rng):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.nan, np.nan
    means = values[rng.integers(len(values), size=(N_BOOT, len(values)))].mean(1)
    return tuple(np.quantile(means, [.025, .975]))


def classify(mean, lo, hi):
    if np.isnan(lo):
        return "too_few_seeds"
    if mean >= 0.01 and lo > 0:
        return "contributes"
    if lo > -0.01 and hi < 0.01:
        return "no_measurable_effect"
    if hi < 0:
        return "harmful"
    return "inconclusive"


def analyse(per_seed):
    """R1 and R2 of the protocol from per-seed AUC (mean over masks)."""
    rng = np.random.default_rng(20270905)
    auc = per_seed.pivot_table(index=["dataset", "seed", "condition"], columns="method", values="auc")
    r1, r2 = [], []
    for dataset in sorted(per_seed.dataset.unique()):
        a = auc.xs(dataset, level="dataset")
        gain = (a["clmm_whitened_residual"] - a["timesnet_native"]).unstack("condition")
        if not {"clean", "sensor_0.50"} <= set(gain.columns):
            continue
        row = dict(dataset=dataset, seeds=len(gain))
        for cond in CONDITIONS:
            if cond in gain:
                lo, hi = boot(gain[cond], rng)
                row.update({f"gain_{cond}": gain[cond].mean(), f"gain_{cond}_lo": lo, f"gain_{cond}_hi": hi})
        specific = gain["sensor_0.50"] - gain["clean"]
        lo, hi = boot(specific, rng)
        row.update(specific=specific.mean(), specific_lo=lo, specific_hi=hi)
        if row["specific"] >= 0.01 and lo > 0:
            row["verdict"] = "sensor_loss_specific"
        elif row["gain_clean_lo"] > 0:
            row["verdict"] = "general_scoring_gain"
        else:
            row["verdict"] = "inconclusive"
        r1.append(row)
        for cond in CONDITIONS[1:]:
            sub = a.xs(cond, level="condition")
            for name, (left, right) in CONTRASTS.items():
                diff = sub[left] - sub[right]
                lo, hi = boot(diff, rng)
                r2.append(dict(dataset=dataset, condition=cond, contrast=name, left=left, right=right,
                               mean=diff.mean(), lo=lo, hi=hi, seeds=len(diff),
                               verdict=classify(diff.mean(), lo, hi)))
    return pd.DataFrame(r1), pd.DataFrame(r2)


def reproduction(per_seed):
    rows = []
    at50 = per_seed.loc[per_seed.condition.eq("sensor_0.50")].groupby(["dataset", "method"]).auc.mean()
    for dataset, ref in PAPER_50.items():
        for method, value in ref.items():
            if (dataset, method) in at50:
                got = at50[(dataset, method)]
                rows.append(dict(dataset=dataset, method=method, manuscript=value, rerun=got,
                                 difference=got - value, within_0005=abs(got - value) <= 0.005))
    return pd.DataFrame(rows)


def report(out):
    paths = sorted(out.glob("seed_*/*/seed_table.csv"))
    if not paths:
        return
    per_seed = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    per_seed.to_csv(out / "per_seed.csv", index=False)
    summary = per_seed.groupby(["dataset", "condition", "method"])[["auc", "recall_low_fpr", "ba"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    wide = summary.pivot_table(index=["dataset", "method"], columns="condition", values="auc_mean").reindex(
        columns=list(CONDITIONS))
    print(wide.round(4).to_string(), flush=True)
    rep = reproduction(per_seed)
    rep.to_csv(out / "reproduction.csv", index=False)
    if len(rep):
        print(rep.round(4).to_string(index=False), flush=True)
    r1, r2 = analyse(per_seed)
    r1.to_csv(out / "r1_loss_specificity.csv", index=False)
    r2.to_csv(out / "r2_components.csv", index=False)
    if len(r1):
        show = ["dataset", "seeds", "gain_clean", "gain_clean_lo", "gain_sensor_0.50", "specific", "specific_lo",
                "specific_hi", "verdict"]
        print(r1[[c for c in show if c in r1]].round(4).to_string(index=False), flush=True)
        for row in r1.itertuples():
            print(f"R1 {row.dataset} {row.verdict}", flush=True)
    if len(r2):
        print(r2.loc[r2.condition.eq("sensor_0.50")].drop(columns=["left", "right"]).round(4).to_string(index=False),
              flush=True)


def smoke(tmp):
    """Synthetic end-to-end check of the score columns on CPU (tiny training budget)."""
    import torch

    from .hellbridge_spectral_kaggle import scoring_methods

    rng = np.random.default_rng(0)
    t = np.arange(1024) / 100.0
    base = np.stack([np.sin(2 * np.pi * (3 + c) * t) for c in range(6)])
    fit = (base[None] + 0.3 * rng.standard_normal((24, 6, 1024))).astype(np.float32)
    ref = (base[None] + 0.3 * rng.standard_normal((8, 6, 1024))).astype(np.float32)
    test = (base[None] * 1.5 + 0.3 * rng.standard_normal((5, 6, 1024))).astype(np.float32)
    args = argparse.Namespace(seed=1, epochs=1, adapter_epochs=1, batch_size=8, strength=.5, gain_weight=.25,
                              replicates=(300,), layer_probe=False, train_log=[], reference_log=[],
                              residual_whitening=True, segment_consensus=True)
    hb_cls, z24_cls = head_split_classes()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block = hb_cls(fit, ref, 1, args, device, "smoke")
    assert block.columns[-3:] == EXTRA and set(HEADS) <= set(block.columns)
    (x,) = block.prepare(test)
    col = list(block.columns).index
    clean = block.scores(x, kept=np.ones(6, bool))
    assert np.isfinite(clean).all()
    assert np.allclose(clean[:, col("e_adapter")], clean[:, col("clmm_whitened_residual")]), "G must be 0 on clean"
    assert np.allclose(clean[:, col("e_native")], clean[:, col("e_adapter")], atol=1e-6), "adapter is identity on clean"
    assert np.allclose(clean[:, col("paper_clmm")], clean[:, col("timesnet_native")]), "paper head is off on clean"
    kept = np.array([1, 0, 1, 1, 0, 1], bool)
    masked = block.scores(x, kept=kept)
    assert np.isfinite(masked).all()
    assert np.allclose(masked[:, col("paper_clmm")], masked[:, col("clmm_whitened_residual")])
    bonus = masked[:, col("clmm_gain_old")] - masked[:, col("adapter_mse")]
    assert np.allclose(masked[:, col("clmm_whitened_residual")] - masked[:, col("e_adapter")], bonus)
    args.segment_consensus = False
    zblock = z24_cls(fit, ref, 1, args, device, "smoke")
    z = zblock.scores(x, kept=kept)
    assert z.shape[1] == len(HEADS) + len(GAIN_HEADS) and np.isfinite(z).all()
    assert len(scoring_methods(True, True)) + len(EXTRA) == len(block.columns)
    per_seed = []
    for dataset in DATASETS:
        for k, seed in enumerate(SEEDS):
            for cond in CONDITIONS:
                lossy = cond != "clean"
                vals = dict(timesnet_native=.70, adapter_mse=.70, clmm_gain_old=.70 + .002 * lossy,
                            paper_clmm=.70 + (.05 if lossy else 0), clmm_whitened_residual=.75 + .001 * k,
                            e_adapter=.748 + .001 * k, e_native=.748 + .001 * k)
                per_seed += [dict(dataset=dataset, seed=seed, condition=cond, method=m, auc=v) for m, v in vals.items()]
    r1, r2 = analyse(pd.DataFrame(per_seed))
    assert set(r1.verdict) == {"general_scoring_gain"}, r1.verdict
    v = r2.loc[r2.condition.eq("sensor_0.50")].set_index(["dataset", "contrast"]).verdict
    assert v[("Z24", "whitening_with_adapter")] == "contributes"
    assert v[("Z24", "adapter_with_whitening")] == "no_measurable_effect"
    print("CLMM_HEAD_SPLIT_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-test", type=Path, metavar="TMPDIR")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke(cli.smoke_test)
        return
    if cli.out is None:
        parser.error("--out is required")
    if not cli.report_only:
        import torch

        if any(s not in SEEDS for s in cli.seeds):
            parser.error(f"seeds must come from {SEEDS}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise RuntimeError("Enable a GPU accelerator")
        torch.set_num_threads(2)
        cli.out.mkdir(parents=True, exist_ok=True)
        (cli.out / "protocol.json").write_text(json.dumps(dict(
            protocol="docs/en/protocol_clmm_head_split.md", seeds=cli.seeds, datasets=cli.datasets,
            masks=list(range(300, 305)), heads=list(HEADS)), indent=2), encoding="utf-8")
        for seed in cli.seeds:
            for dataset in cli.datasets:
                target = cli.out / f"seed_{seed}" / dataset
                if (target / "seed_table.csv").is_file():
                    print(f"Reusing {target}", flush=True)
                    continue
                target.mkdir(parents=True, exist_ok=True)
                print(f"=== {dataset} seed {seed} ===", flush=True)
                metrics = run_dataset(dataset, cli, seed, target, device)
                seed_table(metrics, dataset, seed).to_csv(target / "seed_table.csv", index=False)
                report(cli.out)
                print(f"SEED_DONE {dataset} {seed}", flush=True)
    report(cli.out)


if __name__ == "__main__":
    main()
