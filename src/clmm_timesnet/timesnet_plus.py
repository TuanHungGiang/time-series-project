"""TimesNet with nearest-neighbour scoring and score fusion on HellBridge.

Protocol: docs/en/protocol_timesnet_plus.md. Training reuses ``session_invariant.fit_timesnet``
(arms single and pooled, no session terms) with the settings of that run's amendment 1.
Layout and folds: ``multi_session.py``.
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

ARMS = ("single_mse", "single_knn", "pooled_knn", "trans_pca", "fusion")
CONFIG = dict(steps=1000, batch_cap=64, amp=True, preprocessing="bandpass_rms", quantile=0.95, infer=64)
RULE = dict(arm="fusion", margin=0.03, components=("single_mse", "trans_pca"), auc_new_p2=0.718)


def timesnet_outputs(source, model, x, device):
    """Reconstruction MSE (n,) and unit-length embedding (n, 2d) from the final layer norm."""
    import torch

    last = {}
    hook = model.layer_norm.register_forward_hook(lambda m, i, o: last.__setitem__("f", o))
    mse, emb = [], []
    try:
        with torch.no_grad():
            for a in range(0, len(x), CONFIG["infer"]):
                batch = torch.from_numpy(x[a:a + CONFIG["infer"]]).to(device)
                rec = source.model_forward("timesnet", model, batch)
                mse.append((batch - rec).float().square().mean(dim=(1, 2)).cpu().numpy())
                f = last["f"].float()
                emb.append(torch.cat([f.mean(dim=1), f.std(dim=1)], dim=1).cpu().numpy())
    finally:
        hook.remove()
    emb = np.concatenate(emb)
    return np.concatenate(mse), emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def knn(test, ref):
    return 1 - (test @ ref.T).max(axis=1)


def train(source, si, x, fit, ref_idx, device, seed):
    from .data.hellbridge import Normalizer

    norm = Normalizer.fit(x[fit])
    model = si.fit_timesnet(source, norm.transform(x[fit]), np.zeros(len(fit), dtype=int),
                            norm.transform(x[ref_idx]), "single", device, seed, [])
    return lambda idx: timesnet_outputs(source, model, norm.transform(x[idx]), device)


def run(cli, source, device):
    from . import session_invariant as si
    from .multi_session import load_sessions, pools
    from .recording_leakage import representation_fitter

    si.CONFIG.update(steps=cli.steps, batch_cap=CONFIG["batch_cap"], amp=CONFIG["amp"])
    meta, raw = load_sessions(cli.hell_h5)
    x = preprocess(raw, CONFIG["preprocessing"])
    held_all = sorted(meta.loc[meta.state.eq("UDS"), "record_id"].unique())
    k, parts = (int(v) for v in cli.part.split("/"))
    for held in held_all[k::parts]:
        target = cli.out / held
        if (target / "metrics.csv").is_file():
            continue
        plan, regime = pools(meta, held)
        role = lambda recs, r: meta.index[meta.record_id.isin(recs) & meta.role.eq(r)].to_numpy()
        sib_fit, sib_ref, cal, same = (role(plan["single"], r) for r in ("fit", "ref", "cal", "same"))
        pool_fit, pool_ref = role(plan["multi"], "fit"), role(plan["multi"], "ref")
        new = meta.index[meta.record_id.eq(held)].to_numpy()
        damage = meta.index[meta.regime.eq(regime) & meta.label.eq(1)].to_numpy()
        groups = dict(cal=cal, same=same, new=new, damage=damage)
        print(f"=== held={held} regime={regime} sibling fit={len(sib_fit)} pooled fit={len(pool_fit)} ===", flush=True)

        scores = {a: {} for a in ARMS}
        single = train(source, si, x, sib_fit, sib_ref, device, cli.seed)
        ref_emb = single(sib_fit)[1]
        for g, idx in groups.items():
            mse, emb = single(idx)
            scores["single_mse"][g], scores["single_knn"][g] = mse, knn(emb, ref_emb)
        print(f"  single done", flush=True)
        pooled = train(source, si, x, pool_fit, pool_ref, device, cli.seed)
        ref_emb = pooled(sib_fit)[1]
        for g, idx in groups.items():
            scores["pooled_knn"][g] = knn(pooled(idx)[1], ref_emb)
        print(f"  pooled done", flush=True)
        trans = representation_fitter("transmissibility")(raw[pool_fit], raw[pool_ref], None, None, cli.seed)
        for g, idx in groups.items():
            scores["trans_pca"][g] = trans(raw[idx])["transmissibility_pca"]
        z = {}
        for a in RULE["components"]:
            mu, sd = scores[a]["cal"].mean(), max(scores[a]["cal"].std(), 1e-12)
            z[a] = {g: (v - mu) / sd for g, v in scores[a].items()}
        scores["fusion"] = {g: np.mean([z[a][g] for a in RULE["components"]], axis=0) for g in groups}

        rows, states = [], []
        dstate = meta.loc[damage, "state"].to_numpy()
        for arm in ARMS:
            s = scores[arm]
            thr = float(np.quantile(s["cal"], CONFIG["quantile"], method="higher"))
            rows.append(dict(held=held, regime=regime, arm=arm,
                             auc_new=auc(s["damage"], s["new"]), auc_same=auc(s["damage"], s["same"]),
                             drift_auc=auc(s["new"], s["cal"]), recall=float((s["damage"] > thr).mean()),
                             fpr_new=float((s["new"] > thr).mean()), fpr_same=float((s["same"] > thr).mean())))
            states += [dict(held=held, arm=arm, state=d, auc=auc(s["damage"][dstate == d], s["new"]))
                       for d in sorted(set(dstate))]
            print(f"  {arm}: AUC new {rows[-1]['auc_new']:.3f}, drift {rows[-1]['drift_auc']:.3f}, "
                  f"FPR new {rows[-1]['fpr_new']:.3f}", flush=True)
        target.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(states).to_csv(target / "states.csv", index=False)
        pd.DataFrame(rows).to_csv(target / "metrics.csv", index=False)
        if device.type == "cuda":
            import torch

            torch.cuda.empty_cache()


def report(out):
    files = sorted(Path(out).glob("*/metrics.csv"))
    if not files:
        print("no results yet")
        return
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    s = pd.concat([pd.read_csv(f.with_name("states.csv")) for f in files], ignore_index=True)
    cols = ["auc_new", "auc_same", "drift_auc", "recall", "fpr_new", "fpr_same"]
    pd.set_option("display.width", 200)
    print(f"===== HellBridge TimesNet+: mean over folds (folds: {t.held.nunique()}) =====")
    print(t.groupby("arm")[cols].mean().reindex(ARMS).round(3).to_string())
    print("--- P2_NM_Z folds only ---")
    print(t.loc[t.regime.eq("P2_NM_Z")].groupby("arm")[cols].mean().reindex(ARMS).round(3).to_string())
    print("--- damage AUC against the new session, per held-out recording ---")
    print(t.pivot_table(index="held", columns="arm", values="auc_new")[list(ARMS)].round(3).to_string())
    print("===== damage AUC by state (mean over folds) =====")
    print(s.pivot_table(index="arm", columns="state", values="auc").reindex(ARMS).round(2).to_string())
    m = t.groupby("arm").auc_new.mean()
    p2 = t.loc[t.regime.eq("P2_NM_Z")].groupby("arm").auc_new.mean()
    best = max(m[a] for a in RULE["components"])
    ok1 = m["fusion"] >= best + RULE["margin"]
    ok2 = p2.get("fusion", np.nan) >= RULE["auc_new_p2"]
    print(f"\n===== Decision rule (folds present: {t.held.nunique()} of 10) =====")
    print(f"1. fusion {m['fusion']:.3f} vs better component {best:.3f} (need >= {best + RULE['margin']:.3f}): "
          f"{'PASS' if ok1 else 'FAIL'}")
    print(f"2. fusion on P2_NM_Z {p2.get('fusion', np.nan):.3f} (need >= {RULE['auc_new_p2']}): {'PASS' if ok2 else 'FAIL'}")
    print("verdict:", "IMPROVEMENT (provisional, needs Z24)" if ok1 and ok2 else "NO IMPROVEMENT")
    for a in ("single_knn", "pooled_knn"):
        print(f"secondary {a} vs single_mse: {m[a]:.3f} vs {m['single_mse']:.3f} "
              f"({'gain >= 0.03' if m[a] >= m['single_mse'] + 0.03 else 'no gain'})")


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/timesnet_plus"))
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
        write_provenance(cli.out / f"provenance_{cli.part.replace('/', 'of')}", protocol="docs/en/protocol_timesnet_plus.md",
                         config=CONFIG, rule=RULE, steps=cli.steps, seed=cli.seed, device=str(device),
                         hell_h5=str(cli.hell_h5))
        run(cli, source, device)
    report(cli.out)
    print(f"TIMESNET_PLUS_COMPLETE {cli.out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
