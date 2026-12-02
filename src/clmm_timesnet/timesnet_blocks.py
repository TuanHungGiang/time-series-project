"""TimesNet with re-injected sensor levels and sensor attention (docs/en/protocol_timesnet_blocks.md).

Block 1 (destat): relative log level of each sensor, removed by TimesNet's per-window
normalisation, conditions every TimesBlock output by FiLM (idea of the Non-stationary
Transformer's de-stationary factors). Block 2 (itrans): one iTransformer layer with each sensor's
normalised series as a token, added to the input as a residual. Both start as the identity.
Training reuses ``session_invariant.fit_timesnet``; layout and folds of ``multi_session.py``.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline_diagnostics import auc
from .benchmark_v2 import preprocess
from .step0_sanity import git_commit, write_provenance

ARMS = {"base": (False, False, "single"), "destat": (True, False, "single"), "itrans": (False, True, "single"),
        "both": (True, True, "single"), "both_pooled": (True, True, "multi")}
CONFIG = dict(steps=1000, batch_cap=64, amp=True, preprocessing="bandpass_rms", quantile=0.95, infer=64,
              film_hidden=64, token=64, heads=4, ff=128, dropout=0.1)
RULE = dict(arm="both", comparator="base", margin=0.03, auc_new_p2=0.718)


def build(base, channels, length, destat, itrans):
    import torch
    from torch import nn

    class TimesNetBlocks(nn.Module):
        def __init__(self):
            super().__init__()
            self.base, self.destat, self.itrans = base, destat, itrans
            self.layer_norm, self.model = base.layer_norm, base.model  # same names as TimesNet
            d, layers = base.layer_norm.normalized_shape[0], base.layer
            if destat:
                self.film = nn.Sequential(nn.Linear(channels, CONFIG["film_hidden"]), nn.GELU(),
                                          nn.Linear(CONFIG["film_hidden"], 2 * d * layers))
                nn.init.zeros_(self.film[-1].weight)
                nn.init.zeros_(self.film[-1].bias)
            if itrans:
                k = CONFIG["token"]
                self.tok_in = nn.Linear(length, k)
                self.mixer = nn.TransformerEncoderLayer(k, CONFIG["heads"], CONFIG["ff"], CONFIG["dropout"],
                                                        batch_first=True, norm_first=True)
                self.tok_out = nn.Linear(k, length)
                nn.init.zeros_(self.tok_out.weight)
                nn.init.zeros_(self.tok_out.bias)

        def forward(self, x, *unused):  # x: B, T, C
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            sigma = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            xn = x / sigma
            if self.itrans:
                tokens = self.mixer(self.tok_in(xn.transpose(1, 2)))  # B, C, k
                xn = xn + self.tok_out(tokens).transpose(1, 2)
            h = self.base.enc_embedding(xn, None)
            film = None
            if self.destat:
                logs = torch.log(sigma[:, 0, :])
                film = self.film(logs - logs.mean(dim=1, keepdim=True)).view(len(x), self.base.layer, 2, 1, -1)
            for i in range(self.base.layer):
                h = self.base.layer_norm(self.base.model[i](h))
                if film is not None:
                    h = h * (1 + film[:, i, 0]) + film[:, i, 1]
            y = self.base.projection(h)
            return y * sigma + means

    return TimesNetBlocks()


class Source:
    """Wraps the vendored module so that ``session_invariant.fit_timesnet`` builds the extended model."""

    def __init__(self, source, destat, itrans):
        self.source, self.destat, self.itrans = source, destat, itrans
        self.timesnet_config = source.timesnet_config
        self.model_forward = source.model_forward

    def TimesNet(self, cfg):  # noqa: N802 (same name as the vendored class)
        return build(self.source.TimesNet(cfg), cfg.enc_in, cfg.seq_len, self.destat, self.itrans)


def mse_scores(source, model, x, device):
    import torch

    out = []
    with torch.no_grad():
        for a in range(0, len(x), CONFIG["infer"]):
            b = torch.from_numpy(x[a:a + CONFIG["infer"]]).to(device)
            out.append((b - source.model_forward("timesnet", model, b)).float().square().mean(dim=(1, 2)).cpu().numpy())
    return np.concatenate(out)


def run(cli, source, device):
    from . import session_invariant as si
    from .data.hellbridge import Normalizer
    from .multi_session import load_sessions, pools

    si.CONFIG.update(steps=cli.steps, batch_cap=CONFIG["batch_cap"], amp=CONFIG["amp"])
    meta, raw = load_sessions(cli.hell_h5)
    x = preprocess(raw, CONFIG["preprocessing"])
    held_all = sorted(meta.loc[meta.state.eq("UDS"), "record_id"].unique())
    k, parts = (int(v) for v in cli.part.split("/"))
    for held in held_all[k::parts]:
        plan, regime = pools(meta, held)
        role = lambda recs, r: meta.index[meta.record_id.isin(recs) & meta.role.eq(r)].to_numpy()
        groups = dict(cal=role(plan["single"], "cal"), same=role(plan["single"], "same"),
                      new=meta.index[meta.record_id.eq(held)].to_numpy(),
                      damage=meta.index[meta.regime.eq(regime) & meta.label.eq(1)].to_numpy())
        dstate = meta.loc[groups["damage"], "state"].to_numpy()
        for arm in cli.arms:
            target = cli.out / held / arm
            if (target / "metrics.csv").is_file():
                continue
            destat, itrans, pool = ARMS[arm]
            fit, ref = role(plan[pool], "fit"), role(plan[pool], "ref")
            print(f"=== held={held} arm={arm} pool={pool} fit={len(fit)} ===", flush=True)
            norm = Normalizer.fit(x[fit])
            wrapped = Source(source, destat, itrans)
            curve = []
            model = si.fit_timesnet(wrapped, norm.transform(x[fit]), np.zeros(len(fit), dtype=int),
                                    norm.transform(x[ref]), "single", device, cli.seed, curve)
            s = {g: mse_scores(wrapped, model, norm.transform(x[idx]), device) for g, idx in groups.items()}
            thr = float(np.quantile(s["cal"], CONFIG["quantile"], method="higher"))
            row = dict(held=held, regime=regime, arm=arm, fit_windows=len(fit),
                       params=sum(p.numel() for p in model.parameters()),
                       auc_new=auc(s["damage"], s["new"]), auc_same=auc(s["damage"], s["same"]),
                       drift_auc=auc(s["new"], s["cal"]), recall=float((s["damage"] > thr).mean()),
                       fpr_new=float((s["new"] > thr).mean()), fpr_same=float((s["same"] > thr).mean()),
                       final_train_loss=curve[-1]["train_loss"], final_val_loss=curve[-1]["val_loss"])
            st = [dict(held=held, arm=arm, state=d, auc=auc(s["damage"][dstate == d], s["new"])) for d in sorted(set(dstate))]
            target.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(st).to_csv(target / "states.csv", index=False)
            pd.DataFrame(curve).to_csv(target / "learning_curve.csv", index=False)
            pd.DataFrame([row]).to_csv(target / "metrics.csv", index=False)
            print(f"  {arm}: AUC new {row['auc_new']:.3f}, drift {row['drift_auc']:.3f}, FPR new {row['fpr_new']:.3f}, "
                  f"params {row['params']}", flush=True)
            del model
            if device.type == "cuda":
                import torch

                torch.cuda.empty_cache()


def report(out):
    files = sorted(Path(out).glob("*/*/metrics.csv"))
    if not files:
        print("no results yet")
        return
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    s = pd.concat([pd.read_csv(f.with_name("states.csv")) for f in files], ignore_index=True)
    arms = [a for a in ARMS if a in set(t.arm)]
    cols = ["auc_new", "auc_same", "drift_auc", "recall", "fpr_new", "fpr_same", "final_train_loss", "final_val_loss"]
    pd.set_option("display.width", 220)
    print(f"===== HellBridge TimesNet blocks: mean over folds (folds per arm: {t.groupby('arm').size().to_dict()}) =====")
    print(t.groupby("arm")[cols].mean().reindex(arms).round(3).to_string())
    print("--- P2_NM_Z folds only ---")
    print(t.loc[t.regime.eq("P2_NM_Z")].groupby("arm")[cols[:6]].mean().reindex(arms).round(3).to_string())
    print("--- damage AUC against the new session, per held-out recording ---")
    print(t.pivot_table(index="held", columns="arm", values="auc_new")[arms].round(3).to_string())
    print("===== damage AUC by state (mean over folds) =====")
    print(s.pivot_table(index="arm", columns="state", values="auc").reindex(arms).round(2).to_string())
    m = t.groupby("arm").auc_new.mean()
    p2 = t.loc[t.regime.eq("P2_NM_Z")].groupby("arm").auc_new.mean()
    if {RULE["arm"], RULE["comparator"]} <= set(m.index):
        ok1 = m[RULE["arm"]] >= m[RULE["comparator"]] + RULE["margin"]
        ok2 = p2.get(RULE["arm"], np.nan) >= RULE["auc_new_p2"]
        print(f"\n===== Decision rule (folds present: {t.held.nunique()} of 10) =====")
        print(f"1. both {m['both']:.3f} vs base {m['base']:.3f} (need >= {m['base'] + RULE['margin']:.3f}): "
              f"{'PASS' if ok1 else 'FAIL'}")
        print(f"2. both on P2_NM_Z {p2.get('both', np.nan):.3f} (need >= {RULE['auc_new_p2']}): {'PASS' if ok2 else 'FAIL'}")
        print("verdict:", "IMPROVEMENT (provisional, needs Z24)" if ok1 and ok2 else "NO IMPROVEMENT")


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/timesnet_blocks"))
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument("--part", default="0/1", help="k/n: run every n-th held-out recording from k")
    parser.add_argument("--seed", type=int, default=20270905)
    parser.add_argument("--steps", type=int, default=CONFIG["steps"], help="locked at 1000; change only for smoke tests")
    parser.add_argument("--report-only", action="store_true")
    cli = parser.parse_args(argv)
    if not cli.report_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.benchmark = True
        sys.path.insert(0, str(cli.baseline_dir.resolve()))
        source = importlib.import_module("run_hellbridge_source_baselines")
        write_provenance(cli.out / f"provenance_{cli.part.replace('/', 'of')}", protocol="docs/en/protocol_timesnet_blocks.md",
                         config=CONFIG, rule=RULE, arms=cli.arms, steps=cli.steps, seed=cli.seed, device=str(device))
        run(cli, source, device)
    report(cli.out)
    print(f"TIMESNET_BLOCKS_COMPLETE {cli.out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
