"""Residual band attention against the retained PCA controls on both bridges."""

import argparse
from pathlib import Path

import numpy as np

from . import cross_spectral as cs
from .spectral_ladder import fit_pca, pca_score
from .z24_v31 import save

ARMS = ("pca_relative", "pca_relative_complex", "residual_band_attention")
SEED, EPOCHS, BATCH, CAP = 20270905, 20, 32, 0.35


def learn_residual(features, reconstruction, fit, ref, device, epochs=EPOCHS):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    x = torch.as_tensor(np.ascontiguousarray(features), device=device)
    initial = torch.as_tensor(np.ascontiguousarray(reconstruction), device=device)
    limit = CAP * (x[fit] - initial[fit]).square().mean(dim=(0, 2), keepdim=True).sqrt()

    class ResidualAttention(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.embed = nn.Linear(dim, 32)
            self.position = nn.Parameter(torch.zeros(cs.BANDS, 32))
            self.attention = nn.TransformerEncoderLayer(
                32, nhead=4, dim_feedforward=64, dropout=0.05, activation="gelu",
                batch_first=True, norm_first=True)
            self.correction = nn.Linear(32, dim)
            nn.init.zeros_(self.correction.weight)
            nn.init.zeros_(self.correction.bias)

        def forward(self, projected):
            h = self.attention(self.embed(projected) + self.position)
            return projected + limit * torch.tanh(self.correction(h))

    model = ResidualAttention(features.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)

    @torch.no_grad()
    def mse(ids):
        model.eval()
        parts = []
        for start in range(0, len(ids), 128):
            rows = ids[start:start + 128]
            pred = model(initial[rows])
            parts.append((x[rows] - pred).square().mean((1, 2)).cpu().numpy())
        return np.concatenate(parts)

    def snapshot():
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    best, best_epoch, weights = float(mse(ref).mean()), 0, snapshot()
    start_ref_loss = best
    curve = [dict(epoch=0, train_loss=float(mse(fit).mean()), ref_loss=best)]
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for ids in np.array_split(rng.permutation(fit), int(np.ceil(len(fit) / BATCH))):
            loss = (model(initial[ids]) - x[ids]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        value = float(mse(ref).mean())
        if not np.isfinite(value):
            raise RuntimeError("Non-finite healthy reference loss")
        curve.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), ref_loss=value))
        if value < best:
            best, best_epoch, weights = value, epoch, snapshot()
    model.load_state_dict(weights)
    stats = dict(best_epoch=best_epoch, init_ref_mse=start_ref_loss, best_ref_mse=best,
                 params=sum(parameter.numel() for parameter in model.parameters()))
    return mse, stats, curve


def run_bridge(cli, dataset, device):
    import pandas as pd

    if dataset == "z24":
        from .z24_v31 import load_z24
        meta, signal = load_z24(cli.z24_root)
        pairs = cs.channel_pairs(None)
    else:
        from .axis_compare import CHANNELS, load
        meta, signal = load(cli.hell_h5)
        pairs = cs.channel_pairs(CHANNELS)
    power, _, complex_features = cs.extract(signal, pairs)
    del signal
    out = cli.out / dataset
    for held, scope, fit, ref, groups in cs.fold_inputs(dataset, meta):
        need = {arm for arm in ARMS if not (out / held / arm / "metrics.csv").is_file()}
        if not need:
            continue
        if len(np.intersect1d(np.r_[fit, ref], np.r_[groups["new"], groups["damage"]])):
            raise RuntimeError(f"Train/reference overlaps test at {held}")
        p = cs.scale_block(power, fit)
        tag = dict(scope, fit_windows=len(fit), pair_count=len(pairs))
        if "pca_relative" in need:
            plain = p.reshape(len(p), -1)
            model = fit_pca(plain[fit])
            scores = {group: pca_score(model, plain[ids]) for group, ids in groups.items()}
            save(out, held, dict(tag, components=model.n_components_), "pca_relative",
                 scores, groups, meta)
        if need & {"pca_relative_complex", "residual_band_attention"}:
            joint = cs.join_blocks(p, cs.scale_block(complex_features, fit))
            flat = joint.reshape(len(joint), -1)
            basis = fit_pca(flat[fit])
            if "pca_relative_complex" in need:
                scores = {group: pca_score(basis, flat[ids]) for group, ids in groups.items()}
                save(out, held, dict(tag, components=basis.n_components_),
                     "pca_relative_complex", scores, groups, meta)
            if "residual_band_attention" in need:
                recon = basis.inverse_transform(basis.transform(flat)).reshape(joint.shape)
                mse, stats, curve = learn_residual(joint, recon, fit, ref, device)
                scores = {group: np.log1p(mse(ids)) for group, ids in groups.items()}
                target = out / held / "residual_band_attention"
                target.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(curve).to_csv(target / "curve.csv", index=False)
                save(out, held, dict(tag, components=basis.n_components_, **stats),
                     "residual_band_attention", scores, groups, meta)


def report(out):
    import pandas as pd

    metrics = ["auc_new", "record_auc", "recall_fpr10", "recall_fpr05", "sep2",
               "recall_thr", "fpr_new_thr"]
    rows, paired = [], []
    for dataset in ("z24", "hellbridge"):
        folder = out / dataset
        files = sorted(folder.glob("*/*/metrics.csv"))
        if not files:
            continue
        frame = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        frame.to_csv(folder / "metrics_by_fold.csv", index=False)
        state = pd.concat([pd.read_csv(p.with_name("states.csv")) for p in files], ignore_index=True)
        state.to_csv(folder / "auc_by_state_and_fold.csv", index=False)
        group_key = "excitation" if dataset == "z24" else "regime"
        frame.groupby([group_key, "arm"])[metrics].mean().to_csv(folder / "summary_by_group.csv")
        scopes = {"all": frame}
        if dataset == "z24":
            scopes.update({s: frame[frame.excitation.eq(s)] for s in ("avt", "fvt")})
        for scope, subset in scopes.items():
            for arm, group in subset.groupby("arm"):
                selected = None
                if arm == "residual_band_attention":
                    selected = int(group.best_epoch.gt(0).sum())
                rows.append(dict(dataset=dataset, scope=scope, arm=arm, folds=len(group),
                                 learned_folds=selected, **group[metrics].mean().to_dict()))
            if scope != ("avt" if dataset == "z24" else "all"):
                continue
            for bas in ARMS[:2]:
                a = subset[subset.arm.eq(ARMS[-1])].set_index("held")[metrics]
                b = subset[subset.arm.eq(bas)].set_index("held")[metrics]
                d = a.subtract(b).dropna()
                if len(d) != (18 if dataset == "z24" else 10):
                    continue
                paired.append(dict(dataset=dataset, scope=scope, baseline=bas, folds=len(d),
                                   wins=int((d.auc_new > 0).sum()),
                                   **{f"delta_{k}": d[k].mean() for k in metrics}))
    if rows:
        tab = pd.DataFrame(rows)
        tab.to_csv(out / "summary.csv", index=False)
        print(tab.round(4).to_string(index=False), flush=True)
    if paired:
        tab = pd.DataFrame(paired)
        tab.to_csv(out / "paired_comparisons.csv", index=False)
        print(tab.round(4).to_string(index=False), flush=True)
        primary = tab[tab.baseline.eq("pca_relative")]
        if len(primary) == 2:
            print("BOTH_BRIDGES_ABOVE_PCA", bool(primary["delta_auc_new"].gt(0).all()), flush=True)


def smoke():
    import torch

    torch.set_num_threads(1)
    g = np.random.default_rng(SEED)
    initial = g.normal(size=(48, cs.BANDS, 10)).astype(np.float32)
    x = initial + 0.08 * np.sin(initial)
    fit, ref = np.arange(32), np.arange(32, 40)
    device = torch.device("cpu")
    mse, stats, _ = learn_residual(x, initial, fit, ref, device, epochs=0)
    np.testing.assert_allclose(mse(ref), np.square(x[ref] - initial[ref]).mean((1, 2)), rtol=1e-6)
    assert stats["best_epoch"] == 0
    mse, stats, curve = learn_residual(x, initial, fit, ref, device, epochs=2)
    assert len(curve) == 3 and np.isfinite(mse(np.arange(40, 48))).all()
    assert stats["best_ref_mse"] <= stats["init_ref_mse"]
    print("RESIDUAL_BAND_ATTENTION_SMOKE_PASS", stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    cli = parser.parse_args()
    if cli.smoke_test:
        smoke()
        return
    if cli.out is None:
        parser.error("--out is required")
    if not cli.report_only:
        if cli.z24_root is None or not (cli.z24_root / "metadata" / "records_manifest.csv").is_file():
            parser.error("--z24-root must contain metadata/records_manifest.csv")
        if cli.hell_h5 is None or not cli.hell_h5.is_file():
            parser.error("--hell-h5 must be an existing HDF5 file")
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device {device}, output {cli.out}", flush=True)
        for dataset in ("z24", "hellbridge"):
            run_bridge(cli, dataset, device)
    report(cli.out)


if __name__ == "__main__":
    main()
