"""Session-invariant TimesNet training (protocol: docs/en/protocol_session_invariant.md).

Arms: ``single`` (one healthy session), ``pooled`` (nine healthy sessions) and ``invariant``
(nine sessions plus a gradient-reversal session classifier and cross-session MixStyle).
TimesNet is the vendored THUML source; only training terms are added, through hooks.

HellBridge: ten folds, each holding out one healthy recording (layout of multi_session.py).
Z24: locked record split of protocol v3, arms pooled and invariant.
"""

import argparse
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline_diagnostics import Wrapped, auc
from .benchmark_v2 import preprocess
from .step0_sanity import git_commit, write_provenance

ARMS = ("single", "pooled", "invariant")
CONFIG = dict(steps=1000, batch_cap=256, amp=False, lr=1e-3, lam=0.05, mix_p=0.5, mix_alpha=0.1,
              preprocessing="bandpass_rms", hb_quantile=0.95, z24_quantile=0.90)
RULE = dict(primary="drift AUC invariant <= pooled - 0.10",
            secondary="damage AUC invariant >= pooled + 0.03 and new-session FPR lower")


# ------------------------------------------------------------------ training

def _reverse():
    import torch

    class Reverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            return -ctx.lam * grad, None

    return Reverse


def fit_timesnet(source, fit, sessions, ref, arm, device, seed, curve):
    """Train TimesNet for CONFIG['steps'] updates; ``invariant`` adds the two session terms."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    channels, length = fit.shape[1:]
    model = source.TimesNet(source.timesnet_config(channels, length)).to(device)
    n_sess = int(sessions.max()) + 1
    invariant = arm == "invariant" and n_sess > 1
    params = list(model.parameters())
    state = dict(capture=False, feats=None, sess=None)
    if invariant:
        d = model.layer_norm.normalized_shape[0]
        head = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, n_sess)).to(device)
        params += list(head.parameters())
        reverse = _reverse()

        def keep(module, inputs, output):
            if state["capture"]:
                state["feats"] = output

        def mixstyle(module, inputs, output):
            if not (module.training and state["capture"]) or rng.random() >= CONFIG["mix_p"]:
                return None
            sess = state["sess"]
            n = len(sess)
            partner = np.empty(n, dtype=int)
            for i in range(n):
                other = np.flatnonzero(sess != sess[i])
                partner[i] = rng.choice(other) if len(other) else rng.integers(n)
            partner = torch.as_tensor(partner, device=output.device)
            mu = output.mean(dim=1, keepdim=True)
            sig = (output.var(dim=1, keepdim=True) + 1e-6).sqrt()
            normed = (output - mu) / sig
            w = torch.distributions.Beta(CONFIG["mix_alpha"], CONFIG["mix_alpha"]).sample((n, 1, 1)).to(output.device)
            return normed * (w * sig + (1 - w) * sig[partner].detach()) + (w * mu + (1 - w) * mu[partner].detach())

        model.layer_norm.register_forward_hook(keep)
        for block in model.model:
            block.register_forward_hook(mixstyle)

    optimizer = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=1e-5)
    x_all = torch.from_numpy(fit).to(device)
    s_all = torch.as_tensor(sessions, device=device, dtype=torch.long)
    ref_t = torch.from_numpy(ref).to(device)
    batch = min(len(fit), CONFIG["batch_cap"])
    steps = CONFIG["steps"]
    every = max(1, steps // 50)
    amp = bool(CONFIG["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def train_step(step, use_amp):
        idx = rng.choice(len(fit), size=batch, replace=False) if batch < len(fit) else np.arange(len(fit))
        values = x_all[idx]
        state.update(capture=invariant, sess=sessions[idx])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            recon = (values - source.model_forward("timesnet", model, values)).float().square().mean()
            loss, adv, acc = recon, np.nan, np.nan
            if invariant:
                feats = state["feats"].float()
                pooled = torch.cat([feats.mean(dim=1), feats.std(dim=1)], dim=1)
                lam = CONFIG["lam"] * (2 / (1 + math.exp(-10 * step / steps)) - 1)
                logits = head(reverse.apply(pooled, lam)).float()
                target = s_all[torch.as_tensor(idx, device=device)]
                adv_t = nn.functional.cross_entropy(logits, target)
                loss = recon + adv_t
                adv = float(adv_t.detach())
                acc = float((logits.argmax(1) == target).float().mean())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(params, 5.0)
        scaler.step(optimizer)
        scaler.update()
        state.update(capture=False, feats=None)
        return recon, adv, acc

    for step in range(1, steps + 1):
        model.train()
        if step == 1 and amp:
            try:
                recon, adv, acc = train_step(step, True)
            except RuntimeError as error:  # e.g. half-precision FFT not supported for this length
                print(f"  AMP failed ({str(error).splitlines()[0][:120]}); continuing in fp32", flush=True)
                amp = False
                scaler = torch.amp.GradScaler("cuda", enabled=False)
                recon, adv, acc = train_step(step, False)
        else:
            recon, adv, acc = train_step(step, amp)
        if step == 1 or step == steps or step % every == 0:
            model.eval()
            with torch.no_grad():
                val = float((ref_t - source.model_forward("timesnet", model, ref_t)).square().mean())
            curve.append(dict(step=step, train_loss=float(recon.detach()), val_loss=val,
                              session_ce=adv, session_acc=acc, chance=1 / n_sess))
    return model.eval()


def train_and_score(source, x_fit, sessions, x_ref, groups, arm, device, seed, curve):
    from .data.hellbridge import Normalizer

    norm = Normalizer.fit(x_fit)
    model = fit_timesnet(source, norm.transform(x_fit), sessions, norm.transform(x_ref), arm, device, seed, curve)
    wrapped = Wrapped("timesnet", source, device)
    wrapped.state = model
    return {k: wrapped.score(norm.transform(v)) for k, v in groups.items()}


# ------------------------------------------------------------------ HellBridge

def run_hb(cli, source, device):
    from .multi_session import load_sessions, pools

    meta, raw = load_sessions(cli.hell_h5)
    x = preprocess(raw, CONFIG["preprocessing"])
    held_all = sorted(meta.loc[meta.state.eq("UDS"), "record_id"].unique())
    part, parts = (int(v) for v in cli.part.split("/"))
    rows, states = [], []
    for held in held_all[part::parts]:
        plan, regime = pools(meta, held)
        plan["pooled"], plan["invariant"] = plan["multi"], plan["multi"]
        for arm in cli.arms:
            target = cli.out / "hellbridge" / held / arm
            if (target / "metrics.csv").is_file():
                rows += pd.read_csv(target / "metrics.csv").to_dict("records")
                states += pd.read_csv(target / "states.csv").to_dict("records")
                continue
            train = meta.record_id.isin(plan[arm])
            pick = lambda role: meta.index[train & meta.role.eq(role)].to_numpy()
            fit, ref, cal, same = pick("fit"), pick("ref"), pick("cal"), pick("same")
            new = meta.index[meta.record_id.eq(held)].to_numpy()
            damage = meta.index[meta.regime.eq(regime) & meta.label.eq(1)].to_numpy()
            codes = {r: i for i, r in enumerate(plan[arm])}
            sessions = meta.loc[fit, "record_id"].map(codes).to_numpy()
            print(f"=== HB held={held} arm={arm} sessions={len(plan[arm])} fit={len(fit)} ===", flush=True)
            curve = []
            groups = {k: x[v] for k, v in (("cal", cal), ("same", same), ("new", new), ("damage", damage))}
            s = train_and_score(source, x[fit], sessions, x[ref], groups, arm, device, cli.seed, curve)
            thr = float(np.quantile(s["cal"], CONFIG["hb_quantile"], method="higher"))
            row = dict(dataset="HellBridge", held=held, regime=regime, arm=arm, seed=cli.seed,
                       sessions=len(plan[arm]), fit_windows=len(fit),
                       auc_new=auc(s["damage"], s["new"]), auc_same=auc(s["damage"], s["same"]),
                       drift_auc=auc(s["new"], s["cal"]), recall=float((s["damage"] > thr).mean()),
                       fpr_new=float((s["new"] > thr).mean()), fpr_same=float((s["same"] > thr).mean()),
                       **_curve_summary(curve))
            dstate = meta.loc[damage, "state"].to_numpy()
            st = [dict(dataset="HellBridge", held=held, arm=arm, state=d, auc=auc(s["damage"][dstate == d], s["new"]))
                  for d in sorted(set(dstate))]
            _save(target, row, st, curve)
            rows.append(row)
            states += st
            _free(device)
    return rows, states


# ------------------------------------------------------------------ Z24

def run_z24(cli, source, device):
    from .data.z24 import load_manifest, stable_sensor_map
    from .timesnet_native_1024 import load_z24, subset

    manifest = load_manifest(cli.z24_root)
    channel_map = stable_sensor_map(manifest)
    rows, states = [], []
    for arm in [a for a in cli.arms if a != "single"]:
        target = cli.out / "z24" / arm
        if (target / "metrics.csv").is_file():
            rows += pd.read_csv(target / "metrics.csv").to_dict("records")
            states += pd.read_csv(target / "states.csv").to_dict("records")
            continue
        print(f"=== Z24 arm={arm} ===", flush=True)
        records, curve = [], []
        for index, ((setup, excitation), channels) in enumerate(channel_map.items()):
            cohort = manifest.loc[manifest.setup.eq(setup) & manifest.excitation.eq(excitation)]
            data = {r.record_id: preprocess(subset(load_z24(Path(r.path), channels), cli.z24_windows),
                                            CONFIG["preprocessing"]) for r in cohort.itertuples()}
            fit, ref, sess = [], [], []
            for code, rid in enumerate(cohort.loc[cohort.split.eq("train"), "record_id"]):
                w = data[rid]
                boundary = int(np.floor(0.75 * len(w)))
                fit.append(w[:max(1, boundary - 1)])
                ref.append(w[boundary:])
                sess += [code] * len(fit[-1])
            evaluation = cohort.loc[cohort.split.eq("test") | (cohort.split.eq("val") & cohort.label.eq(0))]
            groups = {r.record_id: data[r.record_id] for r in evaluation.itertuples()}
            ref = np.concatenate(ref)
            groups["__ref"] = ref
            group_curve = []
            s = train_and_score(source, np.concatenate(fit), np.asarray(sess), ref, groups, arm, device,
                                cli.seed + 1009 * index, group_curve)
            curve += [dict(c, group=f"{setup:02d}/{excitation}") for c in group_curve]
            ref_log = np.log1p(np.maximum(s["__ref"], 0))
            center = np.median(ref_log)
            scale = max(1.4826 * np.median(np.abs(ref_log - center)), 0.25 * ref_log.std(), 1e-4)
            for r in evaluation.itertuples():
                value = (np.log1p(np.maximum(s[r.record_id], 0)) - center) / scale
                records.append(dict(record_id=r.record_id, split=r.split, label=int(r.label), state=str(r.state),
                                    score=float(np.median(value)), group=f"{setup:02d}/{excitation}"))
            print(f"  group {setup:02d}/{excitation} done", flush=True)
            _free(device)
        table = pd.DataFrame(records)
        val_h = table.loc[table.split.eq("val") & table.label.eq(0), "score"].to_numpy()
        test = table.loc[table.split.eq("test")]
        thr = float(np.quantile(val_h, CONFIG["z24_quantile"], method="higher"))
        h, d = test.loc[test.label.eq(0), "score"].to_numpy(), test.loc[test.label.eq(1), "score"].to_numpy()
        cdf = pd.DataFrame(curve)
        last = cdf.sort_values("step").groupby("group").tail(1)
        row = dict(dataset="Z24", held="locked_split", regime="Z24", arm=arm, seed=cli.seed,
                   auc_new=auc(d, h), drift_auc=auc(h, val_h), recall=float((d > thr).mean()),
                   fpr_new=float((h > thr).mean()), final_train_loss=float(last.train_loss.mean()),
                   final_val_loss=float(last.val_loss.mean()), session_acc=float(last.session_acc.mean()))
        tstate = test.loc[test.label.eq(1), "state"].to_numpy()
        st = [dict(dataset="Z24", held="locked_split", arm=arm, state=v, auc=auc(d[tstate == v], h))
              for v in sorted(set(tstate))]
        table.to_csv(_mkdir(target) / "record_scores.csv", index=False)
        _save(target, row, st, curve)
        rows.append(row)
        states += st
    return rows, states


# ------------------------------------------------------------------ helpers, report, entry point

def _curve_summary(curve):
    c = pd.DataFrame(curve)
    last = c.iloc[-1]
    return dict(final_train_loss=float(last.train_loss), final_val_loss=float(last.val_loss),
                session_acc=float(c.session_acc.tail(5).mean()), session_chance=float(last.chance))


def _free(device):
    import torch

    if device.type == "cuda":
        torch.cuda.empty_cache()


def _mkdir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save(target, row, states, curve):
    _mkdir(target)
    pd.DataFrame([row]).to_csv(target / "metrics.csv", index=False)
    pd.DataFrame(states).to_csv(target / "states.csv", index=False)
    pd.DataFrame(curve).to_csv(target / "learning_curve.csv", index=False)


def report(out):
    """Read every saved fold (all parts and processes) and apply the decision rule."""
    files = sorted(Path(out).glob("**/metrics.csv"))
    if not files:
        print("no results yet")
        return
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cols = ["auc_new", "auc_same", "drift_auc", "recall", "fpr_new", "fpr_same",
            "final_train_loss", "final_val_loss", "session_acc"]
    for ds, part in t.groupby("dataset"):
        n = part.groupby("arm").size().to_dict()
        print(f"\n===== {ds}: mean over folds (folds per arm: {n}) =====")
        print(part.groupby("arm")[[c for c in cols if c in part]].mean().round(3).to_string())
        if ds == "HellBridge":
            print("--- P2_NM_Z folds only ---")
            p2 = part.loc[part.regime.eq("P2_NM_Z")]
            print(p2.groupby("arm")[["auc_new", "drift_auc", "fpr_new", "recall"]].mean().round(3).to_string())
            print("--- damage AUC against the new session, per held-out recording ---")
            print(part.pivot_table(index="held", columns="arm", values="auc_new").round(3).to_string())
    hb = t.loc[t.dataset.eq("HellBridge")].groupby("arm").mean(numeric_only=True)
    if {"pooled", "invariant"} <= set(hb.index):
        p, i = hb.loc["pooled"], hb.loc["invariant"]
        primary = i.drift_auc <= p.drift_auc - 0.10
        secondary = (i.auc_new >= p.auc_new + 0.03) and (i.fpr_new < p.fpr_new)
        print("\n===== Decision rule (HellBridge, all folds present in this output) =====")
        print(f"primary   drift {p.drift_auc:.3f} -> {i.drift_auc:.3f} (need <= {p.drift_auc - 0.10:.3f}): "
              f"{'PASS' if primary else 'FAIL'}")
        print(f"secondary damage AUC {p.auc_new:.3f} -> {i.auc_new:.3f} (need >= {p.auc_new + 0.03:.3f}), "
              f"FPR {p.fpr_new:.3f} -> {i.fpr_new:.3f}: {'PASS' if secondary else 'FAIL'}")
        print("verdict:", "IMPROVEMENT" if primary and secondary else "NO IMPROVEMENT")
    sfiles = sorted(Path(out).glob("**/states.csv"))
    s = pd.concat([pd.read_csv(f) for f in sfiles], ignore_index=True)
    print("\n===== damage AUC by state (mean over folds) =====")
    print(s.pivot_table(index=["dataset", "arm"], columns="state", values="auc").round(2).to_string())


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("HellBridge", "Z24"), default="HellBridge")
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--z24-root", type=Path,
                        default=Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split"))
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/session_invariant"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--part", default="0/1", help="HellBridge folds k/n: this process runs folds k, k+n, ...")
    parser.add_argument("--seed", type=int, default=20270905)
    parser.add_argument("--z24-windows", type=int, default=8)
    parser.add_argument("--steps", type=int, default=CONFIG["steps"], help="locked at 1000; change only for smoke tests")
    parser.add_argument("--batch-cap", type=int, default=CONFIG["batch_cap"],
                        help="windows per update (amendment 1 of the protocol: 64)")
    parser.add_argument("--amp", action="store_true", help="fp16 autocast on CUDA (amendment 1); falls back to fp32")
    parser.add_argument("--report-only", action="store_true")
    cli = parser.parse_args(argv)
    if cli.report_only:
        report(cli.out)
        return
    CONFIG.update(steps=cli.steps, batch_cap=cli.batch_cap, amp=cli.amp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    sys.path.insert(0, str(cli.baseline_dir.resolve()))
    source = importlib.import_module("run_hellbridge_source_baselines")
    write_provenance(cli.out / f"{cli.dataset}_{'_'.join(cli.arms)}_{cli.part.replace('/', 'of')}",
                     protocol="docs/en/protocol_session_invariant.md", config=CONFIG, rule=RULE,
                     **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cli).items() if k != "out"},
                     device=str(device))
    if cli.dataset == "HellBridge":
        run_hb(cli, source, device)
    else:
        run_z24(cli, source, device)
    report(cli.out)
    print(f"SESSION_INVARIANT_COMPLETE {cli.out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
