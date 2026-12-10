"""Run seven detectors with log-Welch on Z24 and HellBridge, using two GPUs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from threading import Thread
from time import perf_counter


URL = "https://github.com/TuanHungGiang/time-series-project.git"
RUNNER_COMMIT = "8c30a16cccb072b22ec523089d0e52dfe4870c9a"
BASELINE_COMMIT = "09d81a4466668aa995d76446ae14c1d8e0c216bd"
RESUME_COMPATIBLE_HASHES = {
    "3d51e460c94327992af6fc81216083fdd05c2c49cdfea2b65e5479e47030e954",
    "bebb80c88cd468fc4c65cdc1a5de70855ef1d2dfd35918b34325611dda081344",
    "1d75299bda19512f404b7f6a31b1f265d9b4cdf530c2515aa1dcf6cb969f98e8",
    "c32b015e2c0eaa9f045ab5185c30992c6743af9a57ecfbb9a4aabceaf864f83b",
    "b0933e32de4f85d2253bcbd40b44662bfca199abe77b5682395d6912026a2f4d",
    "048e90eab0aecfbf15771293e9967642229a87248a30354d94186edcc1ea8cf4",
    "599a8b41b7770da0874d2d74ad8c1fb0837dd08f3313d6cd35fa30c8a6798a29",
    "e7494f7fa7bf71db8c0ddb328dd847d8177f31fa247bec7ff1dd3460bedc6512",
    "180a701642b00a226f6e10732419ab75b274cfef9e62fdec7f912fcf9e16c96e",
}
SEEDS = (20270905, 20270913, 20270929, 20271011, 20271027,
         20271109, 20271123, 20271207, 20271219, 20280103)
DATASETS = ("Z24", "HellBridge")
HB_GROUP = "P2_NM_Z"
Z24_REFERENCE_QUANTILE = 0.90
MODELS = {
    "pca_spe": "PCA-SPE",
    "timesnet_native": "TimesNet",
    "clmm_local_scan": "CLMM-Net + Local Scan",
    "tranad": "TranAD (adapted)",
    "moderntcn": "ModernTCN",
    "scatterad": "ScatterAD (adapted)",
    "cnn_ae_1d": "CNN-AE 1D",
    "clmm_band_scan": "CLMM-Net + Band Local Scan",
    "signed_peak_shift": "Signed peak shift (no network)",
    "clmm_band_shift": "CLMM-Net + Band Local Scan and shift",
    "clmm_fused": "CLMM-Net + bounded band and shift",
    "clmm_fused_stable": "CLMM-Net fused + stability and consensus",
}
NATIVE, CLMM = "timesnet_native", "clmm_local_scan"
PROPOSED = "clmm_fused_stable"
NEW_HEADS = ("clmm_band_scan", "signed_peak_shift", "clmm_band_shift", "clmm_fused", "clmm_fused_stable")
GPU_TRAINERS = ("scatterad", NATIVE, "tranad", "moderntcn", "cnn_ae_1d")
WELCH_LENGTH, OVERLAP, PSD_POINTS, FLOOR = 256, 128, 128, 1e-15
SPECTRA = ("log_welch", "centered", "contrast", "modal")
SMOOTH_BINS, BACKGROUND_FRACTION, LEVEL_FRACTION, WEIGHT_FLOOR = 9, 0.50, 0.25, 0.50
MODAL_BAND = (2.0, 35.0)
MODAL_PEAKS, MODAL_WIDTH_HZ, MODAL_FLOOR, BIN_SHRINKAGE = 4, 1.0, 0.20, 0.25
ALPHA, BATCH, TIMESNET_EVAL_BATCH = 0.05, 48, 8
RATES = {"clean": 0, "sensor_0.10": 10, "sensor_0.30": 30, "sensor_0.50": 50}
METRICS = ("auc", "ap", "ba", "precision", "recall", "f1", "recall_low_fpr", "fpr", "pauc")


def checkout(work, commit):
    path = work / f"tsp_{commit[:12]}"
    if not (path / ".git").is_dir():
        subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    git = ["git", "-C", str(path)]
    test = [*git, "cat-file", "-e", f"{commit}^{{commit}}"]
    if subprocess.run(test, capture_output=True).returncode:
        subprocess.run([*git, "fetch", "--no-tags", "--depth", "1", URL, commit], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], text=True, capture_output=True)
    if head.returncode or head.stdout.strip() != commit:
        subprocess.run([*git, "switch", "--quiet", "--detach", commit], check=True)
    return path


def setup_imports(repo, baseline):
    sys.path[:0] = [str(repo / "src"), str(baseline)]


def install_pyg():
    command = [sys.executable, "-c", "from torch_geometric.nn import GATConv"]
    if subprocess.run(command, capture_output=True).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "torch-geometric==2.7.0"], check=True)
        subprocess.run(command, check=True)


def log_welch(raw, fs):
    import numpy as np
    from scipy.signal import welch

    out = np.empty((*raw.shape[:-1], PSD_POINTS), dtype=np.float32)
    for start in range(0, len(raw), 32):
        stop = start + 32
        _, power = welch(raw[start:stop], fs=fs, window="hann", nperseg=WELCH_LENGTH,
                         noverlap=OVERLAP, detrend="constant", scaling="density", axis=-1)
        out[start:stop] = np.log(np.maximum(power[..., 1:], FLOOR))
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite Welch input")
    return out


def input_folder(out, name, group):
    return out / "inputs" / name / group


def modal_features(log_power, fit, fs):
    """Healthy peak neighborhoods with frequency-specific centering and shrinkage."""
    import numpy as np
    from scipy.signal import find_peaks

    freqs = np.fft.rfftfreq(WELCH_LENGTH, d=1 / fs)[1:]
    in_band = (freqs >= MODAL_BAND[0]) & (freqs <= MODAL_BAND[1])
    indices = np.flatnonzero(in_band)
    if len(fit) < 2 or len(indices) < 3:
        raise ValueError("Modal features require a healthy fit cohort and frequencies in 2–35 Hz")
    shape = log_power - log_power[..., in_band].mean(axis=-1, keepdims=True)
    healthy = shape[fit]
    mean_curve = np.median(healthy, axis=(0, 1))[in_band]
    spacing = max(1, int(np.ceil(MODAL_WIDTH_HZ / (fs / WELCH_LENGTH))))
    peaks, props = find_peaks(mean_curve, prominence=0, distance=spacing)
    top = peaks[np.argsort(-props["prominences"], kind="stable")[:MODAL_PEAKS]]
    anchors = freqs[indices[top]]
    weight = np.full_like(freqs, MODAL_FLOOR)
    if len(anchors):
        dist = np.min(np.abs(freqs[:, None] - anchors[None, :]), axis=1)
        weight[in_band] += (1.0 - MODAL_FLOOR) * np.exp(-0.5 * (dist[in_band] / MODAL_WIDTH_HZ) ** 2)
    else:
        weight[in_band] = 1.0

    center = np.median(healthy, axis=0)
    spread = (1.4826 * np.median(np.abs(healthy - center), axis=0)).clip(min=1e-5)
    floor = np.median(spread[:, in_band], axis=-1, keepdims=True)
    scale = np.sqrt((1.0 - BIN_SHRINKAGE) * spread ** 2 + BIN_SHRINKAGE * floor ** 2)
    result = (shape - center) / scale * weight
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite modal features")
    return result.astype(np.float32), dict(weight=weight, peak_hz=anchors, healthy_center=center, healthy_scale=scale)


def spectral_features(log_power, fit, spectrum, fs=100):
    """Operate independently on each sensor; learn all reference statistics on healthy fit."""
    import numpy as np

    if spectrum == "log_welch":
        return log_power, {}
    if spectrum == "modal":
        return modal_features(log_power, fit, fs)
    level = log_power.mean(axis=-1, keepdims=True)
    shape = log_power - level
    if spectrum == "centered":
        return shape, {}
    if spectrum != "contrast" or len(fit) < 2:
        raise ValueError("Spectral contrast requires at least two healthy fitting windows")

    from scipy.ndimage import uniform_filter1d

    background = uniform_filter1d(shape, size=SMOOTH_BINS, axis=-1, mode="reflect")
    contrast = shape - BACKGROUND_FRACTION * background
    healthy = contrast[fit]
    center = np.median(healthy, axis=0)
    spread = 1.4826 * np.median(np.abs(healthy - center), axis=0)
    channel_scale = np.maximum(np.median(spread, axis=-1, keepdims=True), 1e-6)
    weight = WEIGHT_FLOOR + (1 - WEIGHT_FLOOR) * channel_scale / (channel_scale + spread)
    fit_level = np.median(level[fit], axis=0)
    result = weight * contrast + LEVEL_FRACTION * (level - fit_level)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite spectral contrast")
    return result.astype(np.float32), dict(weight=weight, healthy_level=fit_level, healthy_spread=spread)


def cache_input(folder, data, spectrum="log_welch", keep_log_power=False):
    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    fit = data.part("fit")
    if not data.manifest.iloc[fit].label.eq(0).all():
        raise ValueError("Feature fitting must use healthy windows only")
    log_power = log_welch(data.raw, data.fs)
    x, stats = spectral_features(log_power, fit, spectrum, data.fs)
    feature_file = "log_welch.npy" if spectrum == "log_welch" else "features.npy"
    np.save(folder / feature_file, x, allow_pickle=False)
    if keep_log_power and feature_file != "log_welch.npy":
        np.save(folder / "log_welch.npy", log_power, allow_pickle=False)
    if stats:
        np.savez(folder / "spectrum_fit_stats.npz", **stats)
    data.manifest.to_csv(folder / "window_manifest.csv", index=False)
    write_json(folder / "dataset.json", dict(group=data.group, fs=data.fs, channels=data.channels,
                                             shape=list(x.shape), spectrum=spectrum, feature_file=feature_file))
    print(f"READY {data.name}/{data.group}: {tuple(x.shape)} {spectrum}", flush=True)


def cached_input(folder, keep_log_power=False):
    if not (folder / "dataset.json").exists():
        return False
    info = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    files = {info.get("feature_file", "log_welch.npy"), "window_manifest.csv"}
    if keep_log_power:
        files.add("log_welch.npy")
    if not all((folder / file).is_file() for file in files):
        raise RuntimeError(f"Incomplete input cache in {folder}")
    return True


def z24_group(part, channels, group, cap):
    import numpy as np
    import pandas as pd
    from clmm_timesnet.qugs_hellbridge_benchmark import Dataset
    from clmm_timesnet.timesnet_native_1024 import LENGTH, load_z24

    rows, values = [], []

    def register(record, split, windows, indices):
        for index in indices:
            rows.append(dict(sample_id=f"{record.record_id}:{index}", record_id=record.record_id, split=split,
                             state=f"state{record.state:02d}", label=record.label,
                             start=int(index) * LENGTH, stop=(int(index) + 1) * LENGTH))
            values.append(windows[index])

    for record in part.itertuples(index=False):
        windows = load_z24(Path(record.path), channels)
        count = len(windows)
        if record.split == "train":
            boundary = int(np.floor(0.75 * count))
            register(record, "fit", windows, range(boundary - 1))
            register(record, "reference", windows, range(boundary, count))
        else:
            indices = np.linspace(0, count - 1, min(cap, count), dtype=int)
            register(record, record.split, windows, indices)
    manifest = pd.DataFrame(rows)
    if not manifest.sample_id.is_unique or not manifest.loc[manifest.split.ne("test"), "label"].eq(0).all():
        raise ValueError(f"Invalid Z24 development windows in {group}")
    fit = manifest.index[manifest.split.eq("fit")].to_numpy()
    ref = manifest.index[manifest.split.eq("reference")].to_numpy()
    if len(fit) < 2 or len(ref) < 2 or not manifest.split.eq("test").any():
        raise ValueError(f"Z24 group {group} needs fit, reference and test windows")
    selected = np.concatenate((fit[np.linspace(0, len(fit) - 1, min(cap, len(fit)), dtype=int)],
                               ref[np.linspace(0, len(ref) - 1, min(cap, len(ref)), dtype=int)],
                               manifest.index[manifest.split.isin(("val", "test"))].to_numpy()))
    data = np.stack([values[i] for i in selected])
    return Dataset("Z24", group, 100, channels, data, manifest.iloc[selected].reset_index(drop=True))


def prepare_cache(args, out):
    from clmm_timesnet.data.z24 import load_manifest, stable_sensor_map
    from clmm_timesnet.qugs_hellbridge_benchmark import load_hb, validate

    frame = load_manifest(args.z24)
    stable = stable_sensor_map(frame)
    frame = frame.loc[~(frame.split.eq("val") & frame.label.ne(0))].copy()
    cohorts = [("HellBridge", HB_GROUP)]
    for (setup, excitation), channels in sorted(stable.items()):
        if args.z24_excitation != "both" and excitation != args.z24_excitation:
            continue
        group = f"{setup:02d}_{excitation.upper()}"
        folder = input_folder(out, "Z24", group)
        if not cached_input(folder, args.band_head):
            part = frame.loc[frame.setup.eq(setup) & frame.excitation.eq(excitation)]
            cache_input(folder, z24_group(part, channels, group, args.z24_windows), args.spectrum, args.band_head)
        cohorts.append(("Z24", group))
    folder = input_folder(out, "HellBridge", HB_GROUP)
    if not cached_input(folder, args.band_head):
        data = load_hb(args.hell, out / "inputs")
        validate(data)
        test = data.manifest.loc[data.manifest.split.eq("test")]
        damage = test.loc[test.label.eq(1)]
        expected = (50, 10, 20, 80, 640, 8)
        observed = (*[len(data.part(role)) for role in ("fit", "reference", "val")],
                    int(test.label.eq(0).sum()), len(damage), damage.state.nunique())
        if observed != expected:
            raise ValueError(f"HellBridge expected q1350 windows/states {expected}; found {observed}")
        cache_input(folder, data, args.spectrum, args.band_head)
    return cohorts


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def open_inputs(out, name, group, masks_per_level):
    import numpy as np
    import pandas as pd
    from clmm_timesnet.mask_pair_block import cases
    from clmm_timesnet.qugs_hellbridge_observed_sensors import StudyDataset

    folder = input_folder(out, name, group)
    info = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    chan = info["channels"]
    plan = list(cases(len(chan), info["group"], tuple(range(300, 300 + masks_per_level))))
    values = np.load(folder / info.get("feature_file", "log_welch.npy"), mmap_mode="r", allow_pickle=False)
    meta = pd.read_csv(folder / "window_manifest.csv")
    return StudyDataset(name, info["group"], info["fs"], chan, values, meta, plan)


def skip_unused_waveform_spectrum(observed, predicted, hann, in_band, segment_consensus):
    # The q1350 native, whitened-residual and Local Scan columns do not use
    # the auxiliary second FFT intended for 512-sample waveform segments.
    zeros = observed.new_zeros(len(observed))
    bands = in_band.shape[1]
    psd = observed.new_full((*observed.shape[:2], bands), 1.0 / bands)
    return zeros, psd, zeros if segment_consensus else None


def evaluation_input(scorer, data, indices, log_power):
    inputs = (data.raw[indices],)
    if log_power is not None:
        inputs += (log_power[indices],)
    return scorer.prepare(*inputs)


def evaluate(scorer, data, seed, folder, log_power=None, *, proposed_only=False):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from clmm_timesnet.hellbridge_spectral_kaggle import calibration_cutoff
    from clmm_timesnet.metrics import publication_metrics, recall_at_fpr

    val, test = (data.manifest.iloc[data.part(part)] for part in ("val", "test"))
    val_args = evaluation_input(scorer, data, data.part("val"), log_power)
    test_args = evaluation_input(scorer, data, data.part("test"), log_power)
    labels = test.label.to_numpy()
    states = [(name, np.asarray(idx)) for name, idx in test.groupby("state").indices.items()]
    rows, state_rows, scores = [], [], []
    columns = list(scorer.columns)
    methods = [(i, name) for i, name in enumerate(columns) if name in MODELS and (not proposed_only or name == PROPOSED)]
    for condition, replicate, keep in data.masks():
        calibration = scorer.scores(*val_args, kept=keep)
        measured = scorer.scores(*test_args, kept=keep)
        if not np.isfinite(calibration).all() or not np.isfinite(measured).all():
            raise ValueError(f"Nonfinite scores for {data.name}/{columns}/{condition}/{replicate}")
        metadata = dict(dataset=data.name, seed=seed, loss_percent=RATES[condition], condition=condition,
                        replicate=replicate, channels_observed=int(keep.sum()))
        for index, name in methods:
            a, b = calibration[:, index], measured[:, index]
            threshold = calibration_cutoff(a, ALPHA)
            common = dict(**metadata, method=name, threshold=threshold)
            rows.append(dict(**common, **publication_metrics(labels, b, threshold),
                             recall_low_fpr=recall_at_fpr(labels, b, ALPHA),
                             pauc=float(roc_auc_score(labels, b, max_fpr=ALPHA))))
            state_rows.extend(dict(**common, state=state, windows=len(idx), alarms=int((b[idx] >= threshold).sum()),
                                   alarm_rate=float((b[idx] >= threshold).mean())) for state, idx in states)
        for frame, arr in ((val, calibration), (test, measured)):
            scored = frame.copy()
            for i, name in methods:
                scored[name] = arr[:, i]
            scores.append(scored.assign(condition=condition, replicate=replicate, loss_percent=RATES[condition]))
    pd.concat(scores, ignore_index=True).to_csv(folder / "scores.csv.gz", index=False)
    pd.DataFrame(state_rows).to_csv(folder / "alarms_by_state.csv", index=False)
    frame = pd.DataFrame(rows)
    expected = len(data.plan) * len(methods)
    if len(frame) != expected or frame.duplicated(["method", "condition", "replicate"]).any():
        raise ValueError(f"Unexpected result count in {folder}")
    frame.to_csv(folder / "metrics.tmp", index=False)
    (folder / "metrics.tmp").replace(folder / "metrics.csv")


def score_z24(scorer, data, folder, log_power=None, *, proposed_only=False):
    import numpy as np
    import pandas as pd

    methods = [(i, name) for i, name in enumerate(scorer.columns) if name in MODELS and (not proposed_only or name == PROPOSED)]
    scores = []
    for role in ("val", "test"):
        indices = data.part(role)
        if not len(indices):
            continue
        inputs = evaluation_input(scorer, data, indices, log_power)
        for condition, replicate, keep in data.masks():
            measured = scorer.scores(*inputs, kept=keep)
            if not np.isfinite(measured).all():
                raise ValueError(f"Nonfinite {data.group} scores in {folder}")
            frame = data.manifest.iloc[indices].copy()
            for i, name in methods:
                frame[name] = measured[:, i]
            scores.append(frame.assign(group=data.group, condition=condition, replicate=replicate,
                                       loss_percent=RATES[condition]))
    pd.concat(scores, ignore_index=True).to_csv(folder / "scores.csv.gz", index=False)


def job_folder(out, job):
    name, group, seed, model = job
    return out / "jobs" / name / group / str(seed) / model


def run_job(args, out, data, seed, model, source, device):
    from clmm_timesnet import qugs_hellbridge_observed_sensors as obs

    folder = job_folder(out, (data.name, data.group, seed, model))
    folder.mkdir(parents=True, exist_ok=True)
    cli = argparse.Namespace(device=device, epochs=args.epochs, patience=args.patience,
                             batch_size=BATCH, local_scan=True, clmm=True)
    start = perf_counter()
    print(f"RUN {device} {data.name}/{data.group} {model} seed={seed}", flush=True)
    block = obs.start_model(data, seed, model, cli, source, folder)
    log_power = None
    if model == NATIVE:
        scorer = obs.StudyTimesNet(block)
        if args.band_head:
            import numpy as np
            from clmm_modal_band_head import CONSENSUS_MIN_SHIFT, FUSION_GATE, FUSION_LIMIT, ModalBandScorer

            path = input_folder(out, data.name, data.group) / "log_welch.npy"
            log_power = np.load(path, mmap_mode="r", allow_pickle=False)
            if log_power.shape != data.raw.shape:
                raise ValueError(f"Inconsistent Welch cache in {path.parent}")
            fit, ref = (data.part(role) for role in ("fit", "reference"))
            scorer = ModalBandScorer(scorer, log_power[fit], data.raw[ref], log_power[ref],
                                     data.fs, WELCH_LENGTH)
            write_json(folder / "bands.json", dict(anchors_hz=scorer.anchors.tolist(),
                                                  bin_indices=[band.tolist() for band in scorer.bands],
                                                  fusion_gate=FUSION_GATE, fusion_limit=FUSION_LIMIT,
                                                  consensus_min_shift=CONSENSUS_MIN_SHIFT,
                                                  stability_by_mask=[
                                                      dict(condition=condition, replicate=replicate,
                                                           stability=scorer.matched_reference(keep)[-2].tolist())
                                                      for condition, replicate, keep in data.plan
                                                  ]))
    elif model in obs.RECONSTRUCTION:
        scorer = obs.PairedReconstruction(block, model)
        scorer.scorer.batch = args.eval_batch
    else:
        scorer = block  # ScatterAD retains its latent score and graph-batch size.
    obs.check_clean(data, block, scorer)
    if args.save_weights:
        old_length = obs.LENGTH
        try:
            obs.LENGTH = data.raw.shape[-1]
            obs.save_weights(block, model, data, seed, folder)
        finally:
            obs.LENGTH = old_length
    proposed_only = args.trainer_set == "proposed"
    if data.name == "Z24":
        score_z24(scorer, data, folder, log_power, proposed_only=proposed_only)
    else:
        evaluate(scorer, data, seed, folder, log_power, proposed_only=proposed_only)
    write_json(folder / "complete.json", dict(dataset=data.name, group=data.group, seed=seed, trainer=model))
    print(f"DONE {device} {data.name}/{data.group} {model} seed={seed} seconds={perf_counter() - start:.1f}", flush=True)


def unfinished(out, jobs):
    return [job for job in jobs if not (job_folder(out, job) / "complete.json").is_file()]


def run_task(path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    args = argparse.Namespace(**spec["args"])
    for name in ("z24", "hell", "repo", "baseline_dir"):
        setattr(args, name, Path(getattr(args, name)))
    out = Path(spec["out"])
    setup_imports(args.repo, args.baseline_dir)
    if spec["phase"] == "prepare":
        write_json(out / "cohorts.json", prepare_cache(args, out))
        return
    if spec["phase"] == "collect":
        collect(args, out, spec["cohorts"], spec["jobs"])
        return

    import torch
    from clmm_timesnet import hellbridge_spectral_kaggle as spectral
    import run_hellbridge_source_baselines as source

    torch.set_num_threads(1)
    device = spec["device"]
    if device == "cuda:0":
        torch.cuda.set_device(0)
        print(f"CUDA ready: {torch.cuda.get_device_name(0)}", flush=True)
    spectral.spectrum_statistics = skip_unused_waveform_spectrum
    data = {}
    for name, group, seed, model in unfinished(out, spec["jobs"]):
        if (name, group) not in data:
            data[name, group] = open_inputs(out, name, group, args.masks_per_level)
        run_job(args, out, data[name, group], seed, model, source, device)


def stream_log(pipe, path, label):
    with pipe, path.open("w", encoding="utf-8", buffering=1) as log:
        for line in pipe:
            log.write(line)
            print(f"[{label}] {line}", end="", flush=True)


def launch_tasks(args, out, logs, tasks):
    """Each task has its own process, CUDA visibility and persistent log."""
    statuses, live = {}, []
    options = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    try:
        for label, gpu, payload in tasks:
            manifest, log = (logs / f"{label}.{suffix}" for suffix in ("json", "log"))
            write_json(manifest, dict(args=options, out=str(out), device="cpu" if gpu is None else "cuda:0", **payload))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else gpu)
            process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--task", str(manifest)],
                                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", bufsize=1)
            thread = Thread(target=stream_log, args=(process.stdout, log, label), daemon=True)
            thread.start()
            live.append((label, process, thread, log))
        for label, process, thread, log in live:
            status = process.wait()
            thread.join()
            statuses[label] = status
            if status:
                detail = f"signal {-status}" if status < 0 else f"exit code {status}"
                print(f"[{label}] FAILED ({detail}). Full log: {log}", flush=True)
    finally:
        for _, process, thread, _ in live:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            thread.join()
    return statuses


def run_pending(args, out, jobs, gpu_ids, logs):
    pending = unfinished(out, jobs)
    print(f"{len(jobs) - len(pending)} jobs reused, {len(pending)} pending", flush=True)
    pca = [job for job in pending if job[3] == "pca_spe"]
    if pca:
        statuses = launch_tasks(args, out, logs, [("pca-cpu", None, dict(phase="fit", jobs=pca))])
        if any(statuses.values()) or unfinished(out, pca):
            raise RuntimeError(f"PCA-SPE worker did not finish. See {logs / 'pca-cpu.log'}")

    gpu_jobs = [job for job in pending if job[3] != "pca_spe"]
    if not gpu_jobs:
        return
    devices = gpu_ids[:len(gpu_jobs)]
    tasks = [(f"gpu-{i}", gpu, dict(phase="fit", jobs=gpu_jobs[i::len(devices)]))
             for i, gpu in enumerate(devices)]
    statuses = launch_tasks(args, out, logs, tasks)
    remaining = unfinished(out, gpu_jobs)
    if remaining and len(devices) > 1:
        device = next((gpu for label, gpu, _ in tasks if statuses[label] == 0), devices[0])
        print(f"Retrying {len(remaining)} unfinished jobs on one GPU.", flush=True)
        launch_tasks(args, out, logs, [("gpu-retry", device, dict(phase="fit", jobs=remaining))])
    remaining = unfinished(out, gpu_jobs)
    if remaining:
        raise RuntimeError(f"{len(remaining)} jobs remain; first is {remaining[0]}. See worker logs in {logs}.")


def methods_for_trainer(trainer, band_head, proposed_only=False):
    if proposed_only:
        return [PROPOSED]
    if trainer != NATIVE:
        return [trainer]
    return [NATIVE, CLMM, *NEW_HEADS] if band_head else [NATIVE, CLMM]


def collect_z24(out, jobs, band_head=False, proposed_only=False):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from clmm_timesnet.metrics import publication_metrics, recall_at_fpr, threshold_from_healthy

    meta_cols = ["record_id", "split", "state", "label", "group", "condition", "replicate", "loss_percent"]
    record_tables = []
    for name, group, seed, model in jobs:
        if name != "Z24":
            continue
        file = job_folder(out, (name, group, seed, model)) / "scores.csv.gz"
        frame = pd.read_csv(file)
        names = methods_for_trainer(model, band_head, proposed_only)
        if frame.duplicated(["sample_id", "condition", "replicate"]).any():
            raise ValueError(f"Duplicate window scores in {file}")
        records = frame.groupby(meta_cols, as_index=False)[names].median()
        record_tables.append(records.melt(id_vars=meta_cols, value_vars=names, var_name="method",
                                          value_name="score").assign(seed=seed))
    scores = pd.concat(record_tables, ignore_index=True)
    scores.to_csv(out / "z24_record_scores_by_mask.csv.gz", index=False)
    groups = sorted(set(job[1] for job in jobs if job[0] == "Z24"))
    manifests = pd.concat([pd.read_csv(input_folder(out, "Z24", group) / "window_manifest.csv")
                           for group in groups], ignore_index=True)
    expected = tuple(frozenset(manifests.loc[manifests.split.eq(role), "record_id"]) for role in ("val", "test"))
    result, alarms = [], []
    keys = ["seed", "method", "condition", "replicate", "loss_percent"]
    for key, part in scores.groupby(keys):
        if part.record_id.duplicated().any():
            raise ValueError(f"Duplicate Z24 record scores for {key}")
        cal, test = (part.loc[part.split.eq(split)] for split in ("val", "test"))
        cohort = (frozenset(cal.record_id), frozenset(test.record_id))
        if cohort != expected or len(cal) < 2 or cal.label.ne(0).any() or set(test.label) != {0, 1}:
            raise ValueError(f"Inconsistent record cohort or insufficient calibration for {key}")
        y, v = test.label.to_numpy(), test.score.to_numpy()
        threshold = threshold_from_healthy(cal.score.to_numpy(), Z24_REFERENCE_QUANTILE)
        common = dict(dataset="Z24", **dict(zip(keys, key)), threshold=threshold,
                      healthy_calibration_records=len(cal), healthy_test_records=int((y == 0).sum()),
                      damage_test_records=int((y == 1).sum()))
        result.append(dict(**common, **publication_metrics(y, v, threshold),
                           recall_low_fpr=recall_at_fpr(y, v, ALPHA),
                           pauc=float(roc_auc_score(y, v, max_fpr=ALPHA))))
        for state, subset in test.groupby("state"):
            above = subset.score.ge(threshold)
            alarms.append(dict(**common, state=state, records=len(subset), alarms=int(above.sum()),
                               alarm_rate=float(above.mean())))
    pd.DataFrame(alarms).to_csv(out / "z24_alarms_by_state.csv", index=False)
    return pd.DataFrame(result)


def export_head_deltas(out, by_mask):
    import pandas as pd

    index = ["dataset", "loss_percent", "seed", "replicate"]
    all_scores = by_mask.set_index([*index, "method"])[list(METRICS)]
    baseline = all_scores.xs(CLMM, level="method")
    differences = pd.concat([
        all_scores.xs(name, level="method").subtract(baseline).add_prefix("delta_").assign(method=name).reset_index()
        for name in NEW_HEADS
    ], ignore_index=True)
    differences.to_csv(out / "head_deltas_by_mask.csv", index=False)
    cols = [f"delta_{m}" for m in METRICS]
    per_seed = differences.groupby(["dataset", "loss_percent", "method", "seed"], as_index=False)[cols].mean()
    per_seed.to_csv(out / "head_deltas_by_seed.csv", index=False)


def collect(args, out, cohorts, jobs):
    import pandas as pd

    folders = [job_folder(out, job) for job in jobs]
    hb = [pd.read_csv(job_folder(out, job) / "metrics.csv") for job in jobs if job[0] == "HellBridge"]
    proposed_only = args.trainer_set == "proposed"
    by_mask = pd.concat([collect_z24(out, jobs, args.band_head, proposed_only), *hb], ignore_index=True)
    keys = ["dataset", "method", "loss_percent"]
    if by_mask.duplicated(keys + ["seed", "replicate"]).any():
        raise ValueError("Duplicate mask results")
    counts = by_mask.groupby(keys + ["seed"]).size().reset_index(name="masks")
    if not counts.masks.eq(counts.loss_percent.map(lambda x: 1 if x == 0 else args.masks_per_level)).all():
        raise ValueError("Missing mask results")
    by_seed = by_mask.groupby(keys + ["seed"], as_index=False)[list(METRICS)].mean()
    summary = by_seed.groupby(keys)[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary["seeds"] = by_seed.groupby(keys).size()
    summary = summary.reset_index()
    expected = summary.method.map({"pca_spe": 1}).fillna(args.seeds)
    methods = {name for *_, trainer in jobs for name in methods_for_trainer(trainer, args.band_head, proposed_only)}
    expected_cells = {(dataset, method, loss) for dataset in DATASETS for method in methods for loss in RATES.values()}
    actual_cells = set(summary[keys].itertuples(index=False, name=None))
    if actual_cells != expected_cells or not summary.seeds.eq(expected).all():
        raise ValueError("Missing model, seed, or sensor-loss results")
    by_mask.to_csv(out / "metrics_by_mask_seed.csv", index=False)
    by_seed.to_csv(out / "metrics_by_seed.csv", index=False)
    summary.to_csv(out / "summary_mean_sd.csv", index=False)
    if args.band_head and not proposed_only:
        export_head_deltas(out, by_mask)
    for file in ("epoch_losses.csv", "adapter_losses.csv", "checkpoints.csv", "alarms_by_state.csv"):
        paths = [path / file for path in folders if (path / file).exists()]
        if paths:
            pd.concat([pd.read_csv(path) for path in paths], ignore_index=True).to_csv(out / file, index=False)
    masks = []
    for name, group in cohorts:
        data = open_inputs(out, name, group, args.masks_per_level)
        masks.extend(dict(dataset=name, group=group, condition=condition, loss_percent=RATES[condition], replicate=seed,
                          channels_observed=int(keep.sum()), channels_total=len(keep),
                          removed="|".join(channel for i, channel in enumerate(data.channels) if not keep[i]))
                     for condition, seed, keep in data.plan)
    pd.DataFrame(masks).to_csv(out / "sensor_masks.csv", index=False)
    show = summary.copy()
    show["method"] = show.method.map(MODELS)
    for metric in METRICS:
        show[metric] = [f"{m:.4f} ± {s:.4f}" if pd.notna(s) else f"{m:.4f}"
                        for m, s in zip(show[metric + "_mean"], show[metric + "_std"])]
    show[["dataset", "method", "loss_percent", "seeds", *METRICS]].to_csv(out / "display_mean_sd.csv", index=False)
    print(show.pivot(index=["dataset", "method"], columns="loss_percent", values="auc").to_string())
    print(f"RESULTS {out}", flush=True)


def register_protocol(out, config):
    protocol = out / "protocol.json"
    if protocol.exists():
        previous = json.loads(protocol.read_text(encoding="utf-8"))
        if previous == config:
            return
        previous_hash = previous.get("code_sha256")
        previous_settings = {k: v for k, v in previous.items() if k != "code_sha256"}
        current_settings = {k: v for k, v in config.items() if k != "code_sha256"}
        if previous_hash not in RESUME_COMPATIBLE_HASHES or previous_settings != current_settings:
            raise ValueError(f"Existing results use a different configuration: {out}")
        write_json(out / "protocol_before_worker_fix.json", previous)
        print("Resuming with cached inputs and all completed jobs from the earlier runner.", flush=True)
    write_json(protocol, config)


def available_gpus(limit):
    probe = ("import json, torch; "
             "print(json.dumps([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))")
    names = json.loads(subprocess.check_output([sys.executable, "-c", probe], text=True))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    slots = [s.strip() for s in visible.split(",")] if visible is not None else list(map(str, range(len(names))))
    count = min(limit, len(names))
    return slots[:count], names[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z24", type=Path, default=Path("/kaggle/input/datasets/giangtunhng/z24-v2/kaggle_z24_split"))
    parser.add_argument("--hell", type=Path, default=Path("/kaggle/input/datasets/giangtuanhung/hell-bridge-dataset/data_100Hz.h5"))
    parser.add_argument("--z24-excitation", choices=("both", "avt", "fvt"), default="both")
    parser.add_argument("--z24-windows", type=int, default=8)
    parser.add_argument("--spectrum", choices=SPECTRA, default="log_welch")
    parser.add_argument("--band-head", action="store_true", help="Compare bandwise CLMM heads on the shared backbone")
    parser.add_argument("--trainer-set", choices=("all", "core", "proposed"), default="all",
                        help="proposed runs only CLMM with stability and consensus")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--masks-per-level", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--save-weights", action="store_true")
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    if args.trainer_set == "proposed":
        args.band_head = True
    for name in ("epochs", "patience", "eval_batch", "z24_windows"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.z24_windows < 2:
        parser.error("--z24-windows must be at least 2")
    for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[env] = "1"
    gpu_ids, gpu_names = available_gpus(args.gpus)
    if not gpu_ids:
        parser.error("Enable Kaggle GPU T4 x2")
    for path in (args.z24 / "metadata/records_manifest.csv", args.hell):
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    work = Path("/kaggle/working")
    args.repo = checkout(work, RUNNER_COMMIT)
    args.baseline_dir = checkout(work, BASELINE_COMMIT) / "research/mdr_shm_kaggle"
    if args.trainer_set == "all":
        install_pyg()
    selected = SEEDS[:args.seeds]
    config = dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  runner_commit=RUNNER_COMMIT, baseline_commit=BASELINE_COMMIT, z24=str(args.z24),
                  z24_excitation=args.z24_excitation, z24_windows=args.z24_windows,
                  z24_scoring_unit="record median", z24_threshold_quantile=Z24_REFERENCE_QUANTILE,
                  hell=str(args.hell), seeds=selected, masks_per_level=args.masks_per_level,
                  epochs=args.epochs, patience=args.patience, alpha=ALPHA, train_batch=BATCH,
                  eval_batch=args.eval_batch, timesnet_eval_batch=TIMESNET_EVAL_BATCH, save_weights=args.save_weights,
                  welch=dict(window="hann", source_samples=1024, nperseg=WELCH_LENGTH, noverlap=OVERLAP,
                             log_floor=FLOOR, remove_dc=True, bins=PSD_POINTS))
    if args.spectrum != "log_welch":
        config["spectrum"] = args.spectrum
    if args.spectrum == "contrast":
        config["contrast"] = dict(smooth_bins=SMOOTH_BINS, background_fraction=BACKGROUND_FRACTION,
                                  level_fraction=LEVEL_FRACTION, weight_floor=WEIGHT_FLOOR)
    if args.spectrum == "modal":
        config["modal"] = dict(band_hz=MODAL_BAND, peaks=MODAL_PEAKS, width_hz=MODAL_WIDTH_HZ,
                              weight_floor=MODAL_FLOOR, bin_shrinkage=BIN_SHRINKAGE)
    if args.band_head:
        config["clmm_score"] = "band_local_scan_and_signed_shift_fusion_stable_v3"
    if args.trainer_set != "all":
        config["trainer_set"] = args.trainer_set
    config = json.loads(json.dumps(config))
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    out = args.out or work / f"{args.spectrum}_z24_hellbridge_{args.seeds}seed_{key}"
    out.mkdir(parents=True, exist_ok=True)
    register_protocol(out, config)
    log_root = out / "worker_logs"
    log_root.mkdir(exist_ok=True)
    logs = Path(mkdtemp(prefix="run-", dir=log_root))
    print("GPU:", ", ".join(gpu_names), "\nOutput:", out, "\nLogs:", logs, flush=True)
    statuses = launch_tasks(args, out, logs, [("prepare", None, dict(phase="prepare"))])
    if any(statuses.values()):
        raise RuntimeError(f"Input preparation failed. See {logs / 'prepare.log'}")
    cohorts = json.loads((out / "cohorts.json").read_text(encoding="utf-8"))
    trainers = GPU_TRAINERS if args.trainer_set == "all" else (NATIVE,)
    jobs = [(name, group, seed, model)
            for model in trainers for seed in selected for name, group in cohorts]
    if args.trainer_set != "proposed":
        jobs += [(name, group, selected[0], "pca_spe") for name, group in cohorts]
    run_pending(args, out, jobs, gpu_ids, logs)
    statuses = launch_tasks(args, out, logs, [("collect", None, dict(phase="collect", cohorts=cohorts, jobs=jobs))])
    if any(statuses.values()):
        raise RuntimeError(f"Report collection failed. See {logs / 'collect.log'}")
    if args.zip:
        print(f"ZIP {shutil.make_archive(str(out), 'zip', out)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--task":
        run_task(Path(sys.argv[2]))
    else:
        main()
