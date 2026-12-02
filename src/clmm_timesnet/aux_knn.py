"""Auxiliary sensor classification with nearest-neighbour scoring on HellBridge.

Protocol: docs/en/protocol_aux_knn.md. Transfers the anomalous-sound-detection recipe (classify
meta-labels of normal data with an angular-margin head, score by cosine kNN to normal
references) to bridge vibration, with (regime, sensor) as the meta-label of a single-channel
spectrum. Layout and folds: ``multi_session.py``. Deterministic on CPU; CUDA allowed by amendment 1.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .step0_sanity import git_commit, write_provenance

FS, NPERSEG, FMIN, FMAX = 100.0, 512, 0.5, 30.0
CONFIG = dict(embed=128, lr=1e-3, weight_decay=1e-4, batch=256, epochs=30, seed=20270905, quantile=0.95)
ARMS = ("aux_knn", "aux_center", "aux_knn_single", "spec_knn")
COMPARATOR = dict(model="TimesNet single, commit 751853d", auc_new_all=0.567, auc_new_p2=0.718)
RULE = dict(auc_new_all=0.617, auc_new_p2=0.718, arm="aux_knn")


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def spectra(raw):
    """(n, C, 1024) windows -> (n, C, F) log10 Welch power minus its mean over bins."""
    from scipy.signal import welch

    freqs, power = welch(raw, fs=FS, window="hann", nperseg=NPERSEG, noverlap=NPERSEG // 2, axis=-1)
    keep = (freqs >= FMIN) & (freqs <= FMAX)
    x = np.log10(power[..., keep] + 1e-20)
    return (x - x.mean(-1, keepdims=True)).astype(np.float32)


class Encoder:
    """Built lazily so that importing this module does not need torch."""

    @staticmethod
    def build(bins, embed):
        import torch.nn as nn

        layers, width, length = [], 1, bins
        for out in (32, 64, 128):
            layers += [nn.Conv1d(width, out, 5, padding=2), nn.BatchNorm1d(out), nn.ReLU(), nn.MaxPool1d(2)]
            width, length = out, length // 2
        return nn.Sequential(*layers, nn.Flatten(), nn.Linear(width * length, embed))


def train(x, y, classes, seed, device="cpu"):
    """x (N, F) spectra, y (N,) class index. Returns (encoder, normalised class weights)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=device != "cpu")
    encoder = Encoder.build(x.shape[1], CONFIG["embed"]).to(device)
    weight = torch.nn.Parameter((torch.randn(classes, CONFIG["embed"]) * 0.01).to(device))
    scale = math.sqrt(2) * math.log(max(classes - 1, 2))  # fixed AdaCos
    params = list(encoder.parameters()) + [weight]
    opt = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    xt, yt = torch.from_numpy(x)[:, None].to(device), torch.from_numpy(y).long().to(device)
    gen = torch.Generator().manual_seed(seed)
    encoder.train()
    for epoch in range(CONFIG["epochs"]):
        order, total = torch.randperm(len(xt), generator=gen), 0.0
        for a in range(0, len(xt), CONFIG["batch"]):
            idx = order[a:a + CONFIG["batch"]].to(device)
            if len(idx) < 2:
                continue
            logits = scale * F.normalize(encoder(xt[idx]), dim=1) @ F.normalize(weight, dim=1).T
            loss = F.cross_entropy(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        if epoch in (0, CONFIG["epochs"] - 1):
            print(f"    epoch {epoch + 1}: loss {total / len(xt):.3f}", flush=True)
    encoder.eval()
    return encoder, F.normalize(weight.detach(), dim=1).cpu().numpy()


def embed(encoder, x, chunk=4096, device="cpu"):
    import torch
    import torch.nn.functional as F

    out = []
    with torch.no_grad():
        for a in range(0, len(x), chunk):
            out.append(F.normalize(encoder(torch.from_numpy(x[a:a + chunk])[:, None].to(device)), dim=1).cpu().numpy())
    return np.concatenate(out)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def knn_scores(test, refs):
    """test (n, C, D), refs list of C arrays (r, D), all unit norm -> (n,) mean over channels of 1 - max cos."""
    per = np.stack([1 - (test[:, c] @ refs[c].T).max(1) for c in range(test.shape[1])], axis=1)
    return per.mean(1)


# ------------------------------------------------------------------ run

def run(cli):
    from .multi_session import load_sessions, pools

    meta, raw = load_sessions(cli.hell_h5)
    spec = spectra(raw)  # n, C, F
    n, channels, bins = spec.shape
    print(f"spectra {spec.shape}", flush=True)
    held_all = sorted(meta.loc[meta.state.eq("UDS"), "record_id"].unique())
    k, parts = (int(v) for v in cli.part.split("/"))
    held_all = held_all[k::parts]
    rows, states = [], []
    for held in held_all:
        plan, regime = pools(meta, held)
        sibling = plan["single"]
        new = meta.index[meta.record_id.eq(held)].to_numpy()
        damage = meta.index[meta.regime.eq(regime) & meta.label.eq(1)].to_numpy()
        sib = meta.record_id.isin(sibling)
        pick = lambda role: meta.index[sib & meta.role.eq(role)].to_numpy()
        ref, cal, same = pick("fit"), pick("cal"), pick("same")
        groups = dict(cal=cal, same=same, new=new, damage=damage)
        scored = {}

        # spec_knn: no training
        refs = [unit(spec[ref, c]) for c in range(channels)]
        scored["spec_knn"] = ({k: knn_scores(unit(spec[v]), refs) for k, v in groups.items()}, None)

        for name, pool in (("aux", plan["multi"]), ("aux_single", sibling)):
            fit = meta.index[meta.record_id.isin(pool) & meta.role.eq("fit")].to_numpy()
            fit_regimes = meta.loc[fit, "regime"].to_numpy()
            keys = sorted(set(fit_regimes)) if name == "aux" else [regime]
            classes = {(r, c): i for i, (r, c) in enumerate((r, c) for r in keys for c in range(channels))}
            if name == "aux":
                y = np.stack([[classes[(r, c)] for c in range(channels)] for r in fit_regimes])
            else:
                y = np.tile(np.arange(channels), (len(fit), 1))
            print(f"  {held} {name}: {len(pool)} recordings, {len(fit) * channels} samples, {len(classes)} classes",
                  flush=True)
            encoder, weight = train(spec[fit].reshape(-1, bins), y.reshape(-1), len(classes), CONFIG["seed"], cli.device)
            emb = {k: embed(encoder, spec[v].reshape(-1, bins), device=cli.device).reshape(len(v), channels, -1)
                   for k, v in dict(ref=ref, **groups).items()}
            refs = [emb["ref"][:, c] for c in range(channels)]
            cls = np.array([classes[(regime, c)] if name == "aux" else c for c in range(channels)])
            acc = {k: float((np.einsum("ncd,kd->nck", emb[k], weight).argmax(-1) == cls).mean())
                   for k in ("cal", "new")}
            knn = {k: knn_scores(emb[k], refs) for k in groups}
            if name == "aux":
                center = {k: (1 - np.einsum("ncd,cd->nc", emb[k], weight[cls])).mean(1) for k in groups}
                scored["aux_knn"], scored["aux_center"] = (knn, acc), (center, acc)
            else:
                scored["aux_knn_single"] = (knn, acc)

        for arm in ARMS:
            s, acc = scored[arm]
            thr = float(np.quantile(s["cal"], CONFIG["quantile"], method="higher"))
            row = dict(held=held, regime=regime, arm=arm,
                       auc_new=auc(s["damage"], s["new"]), auc_same=auc(s["damage"], s["same"]),
                       drift_auc=auc(s["new"], s["cal"]), recall=float((s["damage"] > thr).mean()),
                       fpr_new=float((s["new"] > thr).mean()), fpr_same=float((s["same"] > thr).mean()),
                       sensor_acc_cal=acc["cal"] if acc else np.nan, sensor_acc_new=acc["new"] if acc else np.nan)
            rows.append(row)
            dstate = meta.loc[damage, "state"].to_numpy()
            states += [dict(held=held, arm=arm, state=d, auc=auc(s["damage"][dstate == d], s["new"]))
                       for d in sorted(set(dstate))]
            print(f"  {held} {arm}: AUC new {row['auc_new']:.3f}, drift {row['drift_auc']:.3f}, "
                  f"FPR new {row['fpr_new']:.3f}", flush=True)
    out = cli.out
    out.mkdir(parents=True, exist_ok=True)
    tag = cli.part.replace("/", "of")
    pd.DataFrame(rows).to_csv(out / f"metrics_{tag}.csv", index=False)
    pd.DataFrame(states).to_csv(out / f"states_{tag}.csv", index=False)


def report(out):
    t = pd.concat([pd.read_csv(f) for f in sorted(Path(out).glob("metrics_*.csv"))], ignore_index=True)
    s = pd.concat([pd.read_csv(f) for f in sorted(Path(out).glob("states_*.csv"))], ignore_index=True)
    print(f"folds per arm: {t.groupby('arm').size().to_dict()}")
    cols = ["auc_new", "auc_same", "drift_auc", "recall", "fpr_new", "fpr_same", "sensor_acc_cal", "sensor_acc_new"]
    print("===== HellBridge auxiliary sensor classification + kNN: mean over ten folds =====")
    print(t.groupby("arm")[cols].mean().round(3).to_string())
    print("--- P2_NM_Z folds only ---")
    print(t.loc[t.regime.eq("P2_NM_Z")].groupby("arm")[cols].mean().round(3).to_string())
    print("--- damage AUC against the new session, per held-out recording ---")
    print(t.pivot_table(index="held", columns="arm", values="auc_new").round(3).to_string())
    print("===== damage AUC by state (mean over folds) =====")
    print(s.pivot_table(index="arm", columns="state", values="auc").round(2).to_string())
    main_arm = t.loc[t.arm.eq(RULE["arm"])]
    a_all = main_arm.auc_new.mean()
    a_p2 = main_arm.loc[main_arm.regime.eq("P2_NM_Z"), "auc_new"].mean()
    ok1, ok2 = a_all >= RULE["auc_new_all"], a_p2 >= RULE["auc_new_p2"]
    print(f"\n===== Decision rule ({RULE['arm']} against {COMPARATOR['model']}) =====")
    print(f"1. mean AUC over ten folds {a_all:.3f} (need >= {RULE['auc_new_all']}): {'PASS' if ok1 else 'FAIL'}")
    print(f"2. mean AUC over P2_NM_Z folds {a_p2:.3f} (need >= {RULE['auc_new_p2']}): {'PASS' if ok2 else 'FAIL'}")
    print("verdict:", "IMPROVEMENT" if ok1 and ok2 else "NO IMPROVEMENT")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hell-h5", type=Path,
                        default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/aux_knn"))
    parser.add_argument("--part", default="0/1", help="k/n: run every n-th held-out recording from k")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = all cores)")
    parser.add_argument("--device", default="cpu", help="cpu or cuda (protocol amendment 1)")
    parser.add_argument("--report-only", action="store_true")
    cli = parser.parse_args(argv)
    if not cli.report_only:
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        torch.set_num_threads(cli.threads or max(1, (__import__("os").cpu_count() or 1)))
        write_provenance(cli.out, protocol="docs/en/protocol_aux_knn.md", rule=RULE, comparator=COMPARATOR,
                         config=CONFIG, device=cli.device, spectrum=dict(fs=FS, nperseg=NPERSEG, fmin=FMIN, fmax=FMAX),
                         hell_h5=str(cli.hell_h5))
        run(cli)
    report(cli.out)
    print(f"AUX_KNN_COMPLETE {cli.out} commit={git_commit()}", flush=True)


if __name__ == "__main__":
    main()
