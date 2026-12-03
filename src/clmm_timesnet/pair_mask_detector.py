"""Learn healthy spectral relations and score only pairs still observed."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import cross_spectral as cs
from .axis_compare import log_power
from .spectral_ladder import fit_pca, pca_score
from .z24_v31 import REFS, evaluate

ARMS = ("pca_relative", "pca_pairs_observed", "pair_shrinkage")
SEED, HB_MASKS = 20270905, 10
RIDGE, MIN_SCALE, SCORE_CLIP = 1e-4, 0.10, 8.0


def pairs_for(dataset, channels):
    phase = np.asarray(cs.channel_pairs(None if dataset == "z24" else channels))
    if dataset == "z24":
        power = phase
    else:
        n = len(channels)
        near = {tuple(sorted((i, (i + offset) % n)))
                for i in range(n) for offset in (1, 2)}
        power = np.asarray(sorted(near | {tuple(sorted(edge)) for edge in phase}))
    return power, phase


def mask_set(dataset, n):
    yield "clean", 0, ()
    if dataset == "z24":
        for count in (1, 2, 3):
            for j, missing in enumerate(combinations(range(n), count)):
                yield f"z{count}_{j:02d}", round(100 * count / n), missing
    else:
        rng = np.random.default_rng(SEED)
        orders = [rng.permutation(n) for _ in range(HB_MASKS)]
        for loss in (30, 50):
            count = int(n * loss / 100 + .5)
            for j, order in enumerate(orders):
                yield f"h{loss}_{j:02d}", loss, tuple(sorted(order[:count].tolist()))


def relative(values):
    return values - values.mean(axis=1, keepdims=True)


def standardize(values, fit):
    train = values[fit]
    mu = train.mean(axis=0)
    sd = np.maximum(train.std(axis=0), 1e-6)
    return (values - mu) / sd, mu, sd


def restricted_spe(centered, basis):
    """PCA residual from regularized projection onto the available coordinates."""
    from scipy.linalg import cho_factor, cho_solve

    gram = basis @ basis.T
    gram.flat[::len(gram) + 1] += RIDGE
    rhs = centered @ basis.T
    coeff = cho_solve(cho_factor(gram, lower=True), rhs.T).T
    sse = np.square(centered).sum(axis=1) - (coeff * rhs).sum(axis=1)
    sse -= RIDGE * np.square(coeff).sum(axis=1)
    return np.log1p(np.maximum(sse, 0) / centered.shape[1])


def relative_scores(lp, fit):
    z, mu, sd = standardize(relative(lp), fit)
    flat = z.reshape(len(lp), -1)
    model = fit_pca(flat[fit])
    mu = mu + sd * model.mean_.reshape(mu.shape)
    loadings = model.components_.reshape(-1, *mu.shape) * sd

    def score(idx, visible):
        if visible.all():
            return pca_score(model, flat[idx])
        scale = sd[visible]
        y = relative(lp[idx][:, visible] - mu[visible]) / scale
        basis = relative(loadings[:, visible]) / scale
        return restricted_spe(y.reshape(len(y), -1), basis.reshape(len(basis), -1))
    return score


def pair_pca_scores(power, phase, fit):
    normalized = []
    for block in (power, phase):
        z, _, _ = standardize(block, fit)
        normalized.append(z / np.float32(np.sqrt(np.prod(z.shape[1:]))))
    joined = np.concatenate([z.reshape(len(z), -1) for z in normalized], axis=1)
    model = fit_pca(joined[fit])

    def score(idx, keep_power, keep_phase):
        keep = np.r_[np.repeat(keep_power, power.shape[-1]),
                     np.repeat(keep_phase, phase.shape[-1])]
        if keep.all():
            return pca_score(model, joined[idx])
        y = joined[np.ix_(idx, keep)] - model.mean_[keep]
        return restricted_spe(y, model.components_[:, keep])
    return score


def healthy_edge_scores(features, fit, ref):
    from sklearn.covariance import LedoitWolf

    z, _, _ = standardize(features, fit)
    scores = np.empty(z.shape[:2], np.float32)
    for edge in range(z.shape[1]):
        v = z[:, edge].astype(np.float64)
        detector = LedoitWolf().fit(v[fit])
        distance = np.log1p(np.maximum(detector.mahalanobis(v), 0) / v.shape[1])
        median = np.median(distance[ref])
        mad = 1.4826 * np.median(np.abs(distance[ref] - median))
        scores[:, edge] = np.clip((distance - median) / max(mad, MIN_SCALE),
                                  -SCORE_CLIP, SCORE_CLIP)
    return scores


def pair_score(idx, power_scores, phase_scores, keep_power, keep_phase):
    if not keep_power.any() and not keep_phase.any():
        raise RuntimeError("No observable pair in this mask")
    blocks = []
    if keep_power.any():
        blocks.append(power_scores[np.ix_(idx, keep_power)].mean(1))
    if keep_phase.any():
        blocks.append(phase_scores[np.ix_(idx, keep_phase)].mean(1))
    return np.mean(blocks, axis=0)


def make_features(raw, ep, ec):
    lp = log_power(raw)
    power = lp[:, ep[:, 0]] - lp[:, ep[:, 1]]
    power = power.reshape(len(raw), len(ep), cs.BANDS, cs.BINS_PER_BAND).mean(-1)
    c = cs.band_coherency(raw, lp, ec).transpose(0, 2, 1)
    phase = np.concatenate([c.real, c.imag], axis=2)
    return lp, power, phase


def run_bridge(cli, dataset):
    import pandas as pd

    if dataset == "z24":
        from .z24_v31 import load_z24
        channels = list(REFS)
        meta, raw = load_z24(cli.z24_root)
    else:
        from .axis_compare import CHANNELS, load
        channels = [f"{s}/{a}" for s, a in CHANNELS]
        meta, raw = load(cli.hell_h5)
    ep, ec = pairs_for(dataset, None if dataset == "z24" else CHANNELS)
    lp, power, phase = make_features(raw, ep, ec)
    del raw
    n = len(channels)
    masks = list(mask_set(dataset, n))
    out = cli.out / dataset
    out.mkdir(parents=True, exist_ok=True)
    graph = [dict(block=kind, left=channels[i], right=channels[j])
             for kind, edges in (("power", ep), ("phase", ec)) for i, j in edges]
    pd.DataFrame(graph).to_csv(out / "pairs.csv", index=False)
    manifest = []
    for name, nominal, missing in masks:
        visible = np.ones(n, bool)
        visible[list(missing)] = False
        kp, kc = visible[ep].all(1), visible[ec].all(1)
        entry = dict(mask=name, loss_nominal=nominal, loss_realized=100 * len(missing) / n,
                     dropped="|".join(channels[i] for i in missing), n_missing=len(missing),
                     power_pairs=int(kp.sum()), phase_pairs=int(kc.sum()),
                     r2_outage=bool(dataset == "z24" and missing == (1, 2, 3)))
        manifest.append((entry, visible, kp, kc))
    pd.DataFrame([item[0] for item in manifest]).to_csv(out / "mask_manifest.csv", index=False)
    print(f"{dataset}: {len(meta)} windows, {len(masks)} masks, {len(ep)} power pairs, "
          f"{len(ec)} phase pairs", flush=True)
    for held, tags, fit, ref, groups in cs.fold_inputs(dataset, meta):
        target = out / held
        target.mkdir(exist_ok=True)
        if (target / "metrics.csv").is_file():
            continue
        idx = np.concatenate(list(groups.values()))
        splits = np.cumsum([len(v) for v in groups.values()])[:-1]
        test = np.r_[groups["new"], groups["damage"]]
        if np.intersect1d(np.r_[fit, ref, groups["cal"]], test).size:
            raise RuntimeError(f"Development and test overlap at {held}")
        rel = relative_scores(lp, fit)
        pca = pair_pca_scores(power, phase, fit)
        es_power = healthy_edge_scores(power, fit, ref)
        es_phase = healthy_edge_scores(phase, fit, ref)
        rows, states, clean_threshold = [], [], {}
        for info, visible, kp, kc in manifest:
            vectors = (rel(idx, visible), pca(idx, kp, kc),
                       pair_score(idx, es_power, es_phase, kp, kc))
            for arm, vector in zip(ARMS, vectors):
                scores = dict(zip(groups, np.split(vector, splits)))
                if info["mask"] == "clean":
                    clean_threshold[arm] = float(np.quantile(scores["cal"], .95, method="higher"))
                fixed = clean_threshold[arm]
                values, state = evaluate(scores, groups, meta)
                common = dict(held=held, arm=arm, **tags, **info)
                rows.append(dict(common, **values, recall_clean_thr=float((scores["damage"] > fixed).mean()),
                                 fpr_new_clean_thr=float((scores["new"] > fixed).mean())))
                states.extend(dict(common, state=k, auc=v) for k, v in state.items())
        pd.DataFrame(states).to_csv(target / "states.csv", index=False)
        temp = target / "metrics.tmp"
        pd.DataFrame(rows).to_csv(temp, index=False)
        temp.replace(target / "metrics.csv")
        avg = pd.DataFrame(rows).query("loss_nominal > 0").groupby("arm").auc_new.mean()
        print(f"  {dataset} {held}: {len(rows)} results, mean masked AUC "
              + ", ".join(f"{k}={v:.3f}" for k, v in avg.items()), flush=True)


def report(out):
    import pandas as pd
    metrics = ["auc_new", "record_auc", "recall_fpr10", "fpr_new_thr", "recall_thr", "sep2",
               "recall_clean_thr", "fpr_new_clean_thr"]
    summaries, comparisons = [], []
    for dataset in ("z24", "hellbridge"):
        folder = out / dataset
        files = sorted(folder.glob("*/metrics.csv"))
        if not files:
            continue
        table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        states = pd.concat([pd.read_csv(f.with_name("states.csv")) for f in files], ignore_index=True)
        table.to_csv(folder / "metrics_by_mask_and_fold.csv", index=False)
        states.to_csv(folder / "state_auc_by_mask_and_fold.csv", index=False)
        scope_key = "excitation" if dataset == "z24" else "regime"
        table.groupby([scope_key, "mask", "arm"])[metrics].mean().to_csv(folder / "summary_by_mask.csv")
        scopes = {"all": table}
        if dataset == "z24":
            scopes.update({k: table[table.excitation.eq(k)] for k in ("avt", "fvt")})
            table[table.r2_outage].groupby(["excitation", "arm"])[metrics].mean().to_csv(
                folder / "r2_three_axes_outage.csv")
        for scope, part in scopes.items():
            for loss, level in part.groupby("loss_nominal"):
                for arm, block in level.groupby("arm"):
                    per_fold = block.groupby("held")[metrics].mean()
                    summaries.append(dict(dataset=dataset, scope=scope, loss_nominal=loss, arm=arm,
                                          folds=len(per_fold), masks=block["mask"].nunique(),
                                          loss_realized=block.loss_realized.mean(),
                                          power_pairs=block.power_pairs.mean(),
                                          phase_pairs=block.phase_pairs.mean(), **per_fold.mean().to_dict()))
                for base in ARMS[:2]:
                    candidate = level[level.arm.eq(ARMS[-1])].set_index(["held", "mask"])[metrics]
                    control = level[level.arm.eq(base)].set_index(["held", "mask"])[metrics]
                    delta = candidate.subtract(control).dropna().groupby("held").mean()
                    if len(delta):
                        comparisons.append(dict(dataset=dataset, scope=scope, loss_nominal=loss,
                                                baseline=base, folds=len(delta),
                                                wins=int((delta.auc_new > 0).sum()),
                                                **{f"delta_{k}": v for k, v in delta.mean().items()}))
    if summaries:
        df = pd.DataFrame(summaries)
        df.to_csv(out / "summary.csv", index=False)
        pd.DataFrame(comparisons).to_csv(out / "paired_comparisons.csv", index=False)
        print(df.round(4).to_string(index=False), flush=True)


def smoke():
    g = np.random.default_rng(SEED)
    x = g.normal(size=(40, 5, 75)).astype(np.float32)
    fit, ref, test = np.arange(25), np.arange(25, 30), np.arange(30, 40)
    visible = np.array([True, False, True, True, False])
    f = relative_scores(x.copy(), fit)
    changed = x.copy()
    changed[np.ix_(test, ~visible)] = 100
    h = relative_scores(changed, fit)
    np.testing.assert_allclose(f(test, visible), h(test, visible), rtol=1e-6)
    edges = np.asarray(list(combinations(range(5), 2)))
    values = x[:, edges[:, 0], :15] - x[:, edges[:, 1], :15]
    phase = g.normal(size=(len(x), len(edges), 30)).astype(np.float32)
    scores = pair_pca_scores(values, phase, fit)
    ep, ec = healthy_edge_scores(values, fit, ref), healthy_edge_scores(phase, fit, ref)
    active = visible[edges].all(1)
    assert np.isfinite(scores(test, active, active)).all()
    assert np.isfinite(pair_score(test, ep, ec, active, np.zeros_like(active))).all()
    assert len(list(mask_set("z24", 5))) == 26 and len(list(mask_set("hellbridge", 75))) == 21
    print("PAIR_MASK_SMOKE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24-root", type=Path)
    parser.add_argument("--hell-h5", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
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
            parser.error("--hell-h5 must point to an existing HDF5 file")
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            for dataset in ("z24", "hellbridge"):
                run_bridge(cli, dataset)
    report(cli.out)


if __name__ == "__main__":
    main()
