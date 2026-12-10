"""Frequency-band Local Scan for the existing CLMM-Net, with a peak-shift control."""

import numpy as np
from scipy.signal import find_peaks
import torch


BAND_SCAN = "clmm_band_scan"
PEAK_SHIFT = "signed_peak_shift"
BAND_SHIFT = "clmm_band_shift"
FUSED = "clmm_fused"
FUSED_STABLE = "clmm_fused_stable"
HEAD_COLUMNS = (BAND_SCAN, PEAK_SHIFT, BAND_SHIFT, FUSED, FUSED_STABLE)
SEARCH_HZ = (2.0, 35.0)
PEAKS = 4
HALF_WIDTH_HZ = 1.5
TOP_FRACTION = 0.25
FUSION_LIMIT = 0.25
FUSION_GATE = 1.0
CONSENSUS_MIN_SHIFT = 0.5


def location_scale(values, floor):
    center = np.median(values, axis=0)
    mad = 1.4826 * np.median(np.abs(values - center), axis=0)
    spread = np.maximum(mad, np.maximum(0.25 * values.std(axis=0), floor))
    return center, spread


def find_bands(fit_log_power, frequencies):
    """Find spectral peaks on healthy fit only, and retain a fixed neighborhood of each."""
    selected = np.flatnonzero((frequencies >= SEARCH_HZ[0]) & (frequencies <= SEARCH_HZ[1]))
    if len(selected) < 3 or len(fit_log_power) < 2:
        raise ValueError("Need healthy fit windows and at least three frequency bins")
    # Subtract per-channel broadband level before pooling to avoid favoring loud sensors.
    curve = fit_log_power[..., selected]
    shape = curve - np.mean(curve, axis=-1, keepdims=True)
    median = np.median(shape, axis=(0, 1))
    spacing = frequencies[1] - frequencies[0]
    peaks, props = find_peaks(median, prominence=0, distance=max(1, int(np.ceil(2 * HALF_WIDTH_HZ / spacing))))
    order = np.argsort(-props["prominences"], kind="stable")
    anchors = frequencies[selected[peaks[order[:PEAKS]]]]
    if not len(anchors):
        # Healthy spectra with no local maximum still get a reproducible broad-band anchor.
        anchors = np.array([frequencies[selected[np.argmax(median)]]])
    bands = [np.flatnonzero(np.abs(frequencies - anchor) <= HALF_WIDTH_HZ) for anchor in np.sort(anchors)]
    return bands, np.sort(anchors)


def mean_top(values):
    flat = values.reshape(len(values), -1)
    k = max(1, int(np.ceil(flat.shape[1] * TOP_FRACTION)))
    highest = np.partition(flat, flat.shape[1] - k, axis=1)[:, -k:]
    return highest.mean(axis=1)


class ModalBandScorer:
    """Replace the scalar Local Scan with a patch-by-neighborhood score from one CLMM-Net."""

    def __init__(self, old_scorer, fit_log_power, reference_features, reference_log_power, fs, nfft):
        self.old = old_scorer
        self.block = old_scorer.block
        self.columns = (*old_scorer.columns, *HEAD_COLUMNS)
        self.old_index = old_scorer.columns.index("clmm_local_scan")
        self.frequencies = np.fft.rfftfreq(nfft, 1 / fs)[1:]
        self.bands, self.anchors = find_bands(fit_log_power, self.frequencies)
        self.ref_x, = self.old.prepare(reference_features)
        self.ref_power = reference_log_power
        self.ref_by_mask = {}

    def prepare(self, data, log_power):
        return (*self.old.prepare(data), log_power)

    def group_weights(self, kept):
        visible = {sensor: index for index, sensor in enumerate(np.flatnonzero(kept))}
        groups = {tuple(sorted(visible[c] for c in group if c in visible)) for group in self.block.neighborhoods}
        groups = sorted(group for group in groups if len(group) >= 2)
        if not groups:
            groups = [tuple(visible.values())]
        weights = np.zeros((len(groups), len(visible)), dtype=np.float64)
        for i, group in enumerate(groups):
            weights[i, group] = 1 / len(group)
        return weights

    @torch.inference_mode()
    def residual_levels(self, data, kept):
        detector = self.block.detector
        mask = torch.as_tensor(kept, device=detector.device)
        bands = [torch.as_tensor(band, device=detector.device) for band in self.bands]
        levels = []
        for values in torch.as_tensor(data, device=detector.device).split(detector.batch_size):
            prediction, _ = self.block.audit.predict_observed(values, mask, enabled=not kept.all())
            residual = (values[:, mask] - prediction).square()
            powers = torch.stack([residual.index_select(-1, bins).mean(-1) for bins in bands], -1)
            levels.append(powers.add(1e-8).log().cpu().numpy().astype(np.float64))
        matrix = np.concatenate(levels)
        return matrix - np.median(matrix, axis=(1, 2), keepdims=True)

    def centroids(self, log_power, kept):
        observed = log_power[:, kept, :]
        results = []
        for band in self.bands:
            local = observed[..., band]
            weights = np.exp(local - local.max(axis=-1, keepdims=True))
            results.append((weights @ self.frequencies[band]) / weights.sum(axis=-1))
        return np.stack(results, axis=-1)

    @staticmethod
    def group_features(residual, centroid, weights, stats):
        res_center, res_scale, frequency_center, frequency_scale = stats
        residual = np.einsum("ncb,gc->ngb", (residual - res_center) / res_scale, weights)
        # Positive means movement toward lower frequency. Average signed movements
        # within a neighborhood before taking the positive part.
        movement = np.einsum("ncb,gc->ngb", (frequency_center - centroid) / frequency_scale, weights)
        return residual, movement

    @staticmethod
    def standardized_patches(residual, movement, patch_center, patch_scale, shift_center, shift_scale):
        patch = np.abs((residual - patch_center) / patch_scale)
        shift = np.maximum((movement - shift_center) / shift_scale, 0)
        return patch, shift

    @classmethod
    def scan_features(cls, residual, movement, *group_stats):
        patch, shift = cls.standardized_patches(residual, movement, *group_stats)
        return np.column_stack((mean_top(patch), mean_top(shift), mean_top(np.hypot(patch, shift) / np.sqrt(2.0))))

    @classmethod
    def stable_scan(cls, residual, movement, frequency, weights, stats, group_stats, stability):
        patch, shift = cls.standardized_patches(residual, movement, *group_stats)
        _, _, frequency_center, frequency_scale = stats
        vote = (frequency_center - frequency) / frequency_scale >= CONSENSUS_MIN_SHIFT
        consensus = np.einsum("ncb,gc->ngb", vote.astype(np.float64), weights)
        weighted_shift = shift * stability * consensus
        return mean_top(np.hypot(patch, weighted_shift) / np.sqrt(2.0))

    def matched_reference(self, kept):
        key = tuple(kept)
        if key not in self.ref_by_mask:
            weights = self.group_weights(kept)
            residual = self.residual_levels(self.ref_x, kept)
            frequency = self.centroids(self.ref_power, kept)
            half_bin = (self.frequencies[1] - self.frequencies[0]) / 2
            stats = (*location_scale(residual, 0.05), *location_scale(frequency, half_bin))
            ref_patch, ref_shift = self.group_features(residual, frequency, weights, stats)
            group_stats = (*location_scale(ref_patch, 0.5), *location_scale(ref_shift, 0.5))
            reference = self.scan_features(ref_patch, ref_shift, *group_stats)
            jitter = 1.4826 * np.median(np.abs(frequency - stats[2]), axis=0)
            stability = half_bin / (half_bin + np.median(jitter, axis=0))
            stable_reference = self.stable_scan(ref_patch, ref_shift, frequency, weights, stats, group_stats, stability)
            old_reference = self.old.scores(self.ref_x, kept)[:, self.old_index]
            _, old_scale = location_scale(old_reference, 0.1)
            self.ref_by_mask[key] = (weights, stats, group_stats, location_scale(reference, 0.1), old_scale,
                                     stability, location_scale(stable_reference, 0.1))
        return self.ref_by_mask[key]

    def scores(self, data, log_power, kept):
        reference = self.old.scores(data, kept)
        weights, stats, group_stats, (center, scale), old_scale, stability, (stable_center, stable_scale) = (
            self.matched_reference(kept)
        )
        residual = self.residual_levels(data, kept)
        frequency = self.centroids(log_power, kept)
        residual, movement = self.group_features(residual, frequency, weights, stats)
        scores = (self.scan_features(residual, movement, *group_stats) - center) / scale
        stable = self.stable_scan(residual, movement, frequency, weights, stats, group_stats, stability)
        normalized = np.column_stack((scores[:, HEAD_COLUMNS.index(BAND_SHIFT)], (stable - stable_center) / stable_scale))
        evidence = np.maximum(normalized - FUSION_GATE, 0.0)
        fused = reference[:, self.old_index, None] + FUSION_LIMIT * old_scale * np.tanh(evidence)
        return np.column_stack((reference, scores, fused))
