"""Shared 16th-note acoustic, HPSS, Demucs-stem & metric feature extractor (22 / 30 channels)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.ndimage
import scipy.signal

FEATURE_DIM = 22
STEM_FEATURE_DIM = 30
MEL_BINS = 24
CHROMA_BINS = 12
FLOW_EXTRA_DIM = MEL_BINS + CHROMA_BINS
FLOW_FEATURE_DIM = STEM_FEATURE_DIM + FLOW_EXTRA_DIM
TARGET_SR = 16000

_MEL_FB_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}
_CHROMA_FB_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)


def _get_mel_bank(sr: int, n_fft: int, n_mels: int = MEL_BINS) -> np.ndarray:
    key = (sr, n_fft, n_mels)
    if key in _MEL_FB_CACHE:
        return _MEL_FB_CACHE[key]
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr).astype(np.float32)
    f_min = 75.0
    f_max = min(7600.0, sr * 0.48)
    mel_pts = np.linspace(float(_hz_to_mel(np.array(f_min))), float(_hz_to_mel(np.array(f_max))), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts).astype(np.float32)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
        area = float(np.sum(fb[m]))
        if area > 1e-6:
            fb[m] /= area
    _MEL_FB_CACHE[key] = fb
    return fb


def _get_chroma_bank(sr: int, n_fft: int) -> np.ndarray:
    key = (sr, n_fft)
    if key in _CHROMA_FB_CACHE:
        return _CHROMA_FB_CACHE[key]
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr).astype(np.float32)
    cb = np.zeros((CHROMA_BINS, len(freqs)), dtype=np.float32)
    valid = (freqs >= 65.0) & (freqs <= min(3200.0, sr * 0.48))
    midi = 69.0 + 12.0 * np.log2(np.maximum(freqs, 1.0) / 440.0)
    # Soft cosine weighting around each integer semitone folded modulo 12
    for c in range(CHROMA_BINS):
        diff = ((midi - c) % 12.0 + 6.0) % 12.0 - 6.0
        w = np.exp(-0.5 * (diff / 0.45) ** 2) * valid.astype(np.float32)
        if float(np.sum(w)) > 1e-6:
            cb[c] = w
    for j in range(len(freqs)):
        col_s = float(np.sum(cb[:, j]))
        if col_s > 1e-6:
            cb[:, j] /= col_s
    _CHROMA_FB_CACHE[key] = cb
    return cb


def beat_to_time_map(
    beats: np.ndarray,
    base_bpm: float,
    bpm_changes: Optional[List[Tuple[float, float]]] = None,
    offset_sec: float = 0.0,
) -> np.ndarray:
    """Convert beat array to audio time in seconds, supporting optional BPM change events."""
    beats_arr = np.asarray(beats, dtype=np.float64)
    if not bpm_changes:
        return beats_arr * (60.0 / base_bpm) + offset_sec

    changes = sorted(bpm_changes, key=lambda x: x[0])
    segs: List[Tuple[float, float, float]] = []
    cur_b = 0.0
    cur_t = 0.0
    cur_bpm = base_bpm
    for cb, nbpm in changes:
        if cb > cur_b:
            cur_t += (cb - cur_b) * (60.0 / cur_bpm)
            cur_b = cb
        cur_bpm = max(20.0, float(nbpm))
        segs.append((cur_b, cur_t, cur_bpm))
    if not segs or segs[0][0] > 0.0:
        segs.insert(0, (0.0, 0.0, base_bpm))

    times = np.empty_like(beats_arr, dtype=np.float64)
    seg_idx = 0
    for i, b in enumerate(beats_arr):
        while seg_idx + 1 < len(segs) and b >= segs[seg_idx + 1][0]:
            seg_idx += 1
        sb, st, sbpm = segs[seg_idx]
        times[i] = st + (b - sb) * (60.0 / sbpm) + offset_sec
    return times


def _norm_percentile(arr: np.ndarray, p: float = 98.5) -> np.ndarray:
    if len(arr) == 0:
        return arr
    hi = float(np.percentile(arr, p))
    denom = max(hi, float(np.max(arr)) * 0.45, 1e-6)
    return np.clip(arr / denom, 0.0, 1.0).astype(np.float32)


def extract_grid_features(
    y_mono: np.ndarray,
    sr: int,
    base_bpm: float,
    total_beats: float,
    bpm_changes: Optional[List[Tuple[float, float]]] = None,
    offset_sec: float = 0.0,
) -> np.ndarray:
    """Extract (N_slots, FEATURE_DIM=19) features aligned to every 1/4-beat (16th note)."""
    n_slots = max(1, int(np.floor(total_beats / 0.25)))
    grid_beats = np.arange(n_slots, dtype=np.float64) * 0.25
    grid_times = beat_to_time_map(grid_beats, base_bpm, bpm_changes, offset_sec)

    n_fft = 1024 if sr >= 20000 else 768
    hop = 256 if sr >= 20000 else 192
    fps = sr / float(hop)

    freqs, _, Zxx = scipy.signal.stft(
        y_mono, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, padded=True, boundary="zeros"
    )
    S = np.abs(Zxx).astype(np.float32)
    log_S = np.log1p(S * 4.0)

    low_mask = (freqs >= 25.0) & (freqs < 165.0)
    mid_mask = (freqs >= 165.0) & (freqs < 2200.0)
    high_mask = (freqs >= 2200.0) & (freqs <= min(9000.0, sr * 0.48))
    full_mask = (freqs >= 25.0) & (freqs <= min(9000.0, sr * 0.48))

    def band_flux(mask: np.ndarray) -> np.ndarray:
        sub = log_S[mask]
        if sub.shape[0] == 0:
            return np.zeros(S.shape[1], dtype=np.float32)
        diff = np.maximum(0.0, np.diff(sub, axis=1, prepend=sub[:, :1]))
        return _norm_percentile(np.mean(diff, axis=0))

    def band_rms(mask: np.ndarray) -> np.ndarray:
        sub = S[mask]
        if sub.shape[0] == 0:
            return np.zeros(S.shape[1], dtype=np.float32)
        val = np.sqrt(np.mean(sub ** 2, axis=0))
        return _norm_percentile(val, 97.5)

    low_f = band_flux(low_mask)
    mid_f = band_flux(mid_mask)
    high_f = band_flux(high_mask)
    full_f = band_flux(full_mask)

    low_r = band_rms(low_mask)
    mid_r = band_rms(mid_mask)
    high_r = band_rms(high_mask)
    full_r = band_rms(full_mask)

    # Fast vectorized centroid and spectral flatness directly from S
    S_sum = np.sum(S, axis=0) + 1e-8
    cent = np.sum(freqs[:, None].astype(np.float32) * S, axis=0) / S_sum
    log_c = np.log2(np.maximum(cent, 100.0))
    cent_n = np.clip((log_c - np.log2(180.0)) / (np.log2(4500.0) - np.log2(180.0)), 0.0, 1.0).astype(np.float32)

    S_safe = S + 1e-7
    geo_mean = np.exp(np.mean(np.log(S_safe), axis=0))
    ari_mean = np.mean(S_safe, axis=0)
    flat = np.clip((geo_mean / ari_mean) * 3.0, 0.0, 1.0).astype(np.float32)

    # Fast 24-band HPSS (harmonic vs percussive decomposition via median filtering)
    valid_bins = np.where((freqs >= 30.0) & (freqs <= min(8000.0, sr * 0.48)))[0]
    if len(valid_bins) >= 24 and S.shape[1] >= 3:
        splits = np.array_split(valid_bins, 24)
        S_24 = np.stack([np.mean(S[idx], axis=0) for idx in splits], axis=0).astype(np.float32)
        H_24 = scipy.ndimage.median_filter(S_24, size=(1, 15), mode="nearest")
        P_24 = scipy.ndimage.median_filter(S_24, size=(5, 1), mode="nearest")
        hp_den = H_24 * H_24 + P_24 * P_24 + 1e-8
        P_soft = S_24 * ((P_24 * P_24) / hp_den)
        H_soft = S_24 * ((H_24 * H_24) / hp_den)
        log_P = np.log1p(P_soft * 4.0)
        perc_f = _norm_percentile(np.mean(np.maximum(0.0, np.diff(log_P, axis=1, prepend=log_P[:, :1])), axis=0))
        harm_r = _norm_percentile(np.sqrt(np.mean(H_soft * H_soft, axis=0)), 97.5)
        p_tot = np.sum(P_soft, axis=0)
        h_tot = np.sum(H_soft, axis=0)
        perc_ratio = np.clip(p_tot / (p_tot + h_tot + 1e-7), 0.0, 1.0).astype(np.float32)
    else:
        perc_f = np.zeros(S.shape[1], dtype=np.float32)
        harm_r = np.zeros(S.shape[1], dtype=np.float32)
        perc_ratio = np.full(S.shape[1], 0.5, dtype=np.float32)

    beat_dur = 60.0 / max(40.0, base_bpm)
    win_r = max(1, int(round(min(0.04, beat_dur * 0.11) * fps)))
    n_frames = S.shape[1]
    centers = np.round(grid_times * fps).astype(int)

    def sample_max(curve: np.ndarray) -> np.ndarray:
        if n_frames == 0:
            return np.zeros(n_slots, dtype=np.float32)
        dilated = scipy.ndimage.maximum_filter1d(curve, size=2 * win_r + 1, mode="nearest")
        valid = (centers >= 0) & (centers < n_frames)
        out = np.zeros(n_slots, dtype=np.float32)
        out[valid] = dilated[centers[valid]]
        return out

    def sample_mean(curve: np.ndarray) -> np.ndarray:
        if n_frames == 0:
            return np.zeros(n_slots, dtype=np.float32)
        smoothed = scipy.ndimage.uniform_filter1d(curve, size=2 * win_r + 1, mode="nearest")
        valid = (centers >= 0) & (centers < n_frames)
        out = np.zeros(n_slots, dtype=np.float32)
        out[valid] = smoothed[centers[valid]]
        return out

    g_low_f = sample_max(low_f)
    g_mid_f = sample_max(mid_f)
    g_high_f = sample_max(high_f)
    g_full_f = sample_max(full_f)
    g_low_r = sample_mean(low_r)
    g_mid_r = sample_mean(mid_r)
    g_high_r = sample_mean(high_r)
    g_full_r = sample_mean(full_r)
    g_cent = sample_mean(cent_n)
    g_flat = sample_mean(flat)
    g_perc_f = sample_max(perc_f)
    g_harm_r = sample_mean(harm_r)
    g_perc_ratio = sample_mean(perc_ratio)

    local_med = scipy.ndimage.median_filter(g_full_f, size=17, mode="nearest")
    g_contrast = np.clip(g_full_f - local_med * 0.6, 0.0, 1.0).astype(np.float32)
    bar_energy = scipy.ndimage.uniform_filter1d(g_full_r, size=16, mode="nearest").astype(np.float32)
    prev_bar_e = np.roll(bar_energy, 16)
    prev_bar_e[:16] = bar_energy[:16]
    energy_delta = np.clip((bar_energy - prev_bar_e) * 2.5 + 0.5, 0.0, 1.0).astype(np.float32)

    phase_bar = (grid_beats % 4.0) / 4.0
    sin_bar = np.sin(2.0 * np.pi * phase_bar).astype(np.float32)
    cos_bar = np.cos(2.0 * np.pi * phase_bar).astype(np.float32)
    phase_beat = grid_beats % 1.0
    sin_beat = np.sin(2.0 * np.pi * phase_beat).astype(np.float32)
    subdiv_on = ((np.arange(n_slots) % 4) == 0).astype(np.float32)
    subdiv_half = ((np.arange(n_slots) % 4) == 2).astype(np.float32)
    bpm_feat = np.full(n_slots, np.clip(base_bpm / 200.0, 0.3, 1.2), dtype=np.float32)

    feats = np.stack(
        [
            g_low_f,
            g_mid_f,
            g_high_f,
            g_full_f,
            g_contrast,
            g_low_r,
            g_mid_r,
            g_high_r,
            bar_energy,
            energy_delta,
            g_cent,
            g_flat,
            sin_bar,
            cos_bar,
            sin_beat,
            subdiv_on,
            subdiv_half,
            bpm_feat,
            np.clip(g_full_r - bar_energy + 0.5, 0.0, 1.0).astype(np.float32),
            g_perc_f,
            g_harm_r,
            g_perc_ratio,
        ],
        axis=1,
    )
    return feats.astype(np.float32)


def _stft_mag(y_mono: np.ndarray, sr: int, n_fft: int, hop: int) -> Tuple[np.ndarray, np.ndarray]:
    freqs, _, Zxx = scipy.signal.stft(
        y_mono, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, padded=True, boundary="zeros"
    )
    return freqs, np.abs(Zxx).astype(np.float32)


def _sample_grid_max(curve: np.ndarray, centers: np.ndarray, win_r: int, n_slots: int) -> np.ndarray:
    n_frames = len(curve)
    if n_frames == 0:
        return np.zeros(n_slots, dtype=np.float32)
    dilated = scipy.ndimage.maximum_filter1d(curve, size=2 * win_r + 1, mode="nearest")
    valid = (centers >= 0) & (centers < n_frames)
    out = np.zeros(n_slots, dtype=np.float32)
    out[valid] = dilated[centers[valid]]
    return out


def _sample_grid_mean(curve: np.ndarray, centers: np.ndarray, win_r: int, n_slots: int) -> np.ndarray:
    n_frames = len(curve)
    if n_frames == 0:
        return np.zeros(n_slots, dtype=np.float32)
    smoothed = scipy.ndimage.uniform_filter1d(curve, size=2 * win_r + 1, mode="nearest")
    valid = (centers >= 0) & (centers < n_frames)
    out = np.zeros(n_slots, dtype=np.float32)
    out[valid] = smoothed[centers[valid]]
    return out


def extract_stem_grid_features(
    stems_mono: Dict[str, np.ndarray],
    sr: int,
    base_bpm: float,
    total_beats: float,
    bpm_changes: Optional[List[Tuple[float, float]]] = None,
    offset_sec: float = 0.0,
    full_mono: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract (N_slots, STEM_FEATURE_DIM=30): 22 full-mix HPSS features + 8 separated Demucs stem features."""
    drums = stems_mono["drums"]
    bass = stems_mono["bass"]
    vocals = stems_mono["vocals"]
    other = stems_mono["other"]
    if full_mono is None:
        full_mono = (drums + bass + vocals + other).astype(np.float32)

    base_feats = extract_grid_features(full_mono, sr, base_bpm, total_beats, bpm_changes, offset_sec)
    n_slots = base_feats.shape[0]
    grid_beats = np.arange(n_slots, dtype=np.float64) * 0.25
    grid_times = beat_to_time_map(grid_beats, base_bpm, bpm_changes, offset_sec)

    n_fft = 1024 if sr >= 20000 else 768
    hop = 256 if sr >= 20000 else 192
    fps = sr / float(hop)
    beat_dur = 60.0 / max(40.0, base_bpm)
    win_r = max(1, int(round(min(0.04, beat_dur * 0.11) * fps)))
    sustain_r = max(2, int(round(beat_dur * 0.22 * fps)))
    centers = np.round(grid_times * fps).astype(int)

    freqs, S_d = _stft_mag(drums, sr, n_fft, hop)
    _, S_b = _stft_mag(bass, sr, n_fft, hop)
    _, S_v = _stft_mag(vocals, sr, n_fft, hop)
    _, S_o = _stft_mag(other, sr, n_fft, hop)

    def _flux(S_mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
        sub = np.log1p(S_mat[mask] * 4.0)
        if sub.shape[0] == 0:
            return np.zeros(S_mat.shape[1], dtype=np.float32)
        diff = np.maximum(0.0, np.diff(sub, axis=1, prepend=sub[:, :1]))
        return _norm_percentile(np.mean(diff, axis=0))

    def _rms(S_mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
        sub = S_mat[mask]
        if sub.shape[0] == 0:
            return np.zeros(S_mat.shape[1], dtype=np.float32)
        return _norm_percentile(np.sqrt(np.mean(sub * sub, axis=0)), 97.5)

    hi_lim = min(7600.0, sr * 0.48)
    m_kick = (freqs >= 25.0) & (freqs < 155.0)
    m_snare = (freqs >= 175.0) & (freqs <= min(6000.0, sr * 0.48))
    m_drums = (freqs >= 25.0) & (freqs <= hi_lim)
    m_bass = (freqs >= 25.0) & (freqs <= 450.0)
    m_voc = (freqs >= 120.0) & (freqs <= min(5500.0, sr * 0.48))
    m_oth = (freqs >= 90.0) & (freqs <= hi_lim)
    m_mel = (freqs >= 90.0) & (freqs <= 2800.0)

    g_kick = _sample_grid_max(_flux(S_d, m_kick), centers, win_r, n_slots)
    g_snare = _sample_grid_max(_flux(S_d, m_snare), centers, win_r, n_slots)
    g_drums_r = _sample_grid_mean(_rms(S_d, m_drums), centers, win_r, n_slots)
    g_bass_r = _sample_grid_mean(_rms(S_b, m_bass), centers, win_r, n_slots)
    g_voc_f = _sample_grid_max(_flux(S_v, m_voc), centers, win_r, n_slots)
    g_voc_sus = _sample_grid_mean(_rms(S_v, m_voc), centers, sustain_r, n_slots)
    g_oth_f = _sample_grid_max(_flux(S_o, m_oth), centers, win_r, n_slots)

    # Tonal harmonic pitch contour weighted by (0.6*vocals + 0.4*other)^1.5
    S_mel = (0.6 * S_v[m_mel] + 0.4 * S_o[m_mel]).astype(np.float32)
    W_mel = np.power(S_mel, 1.5)
    f_mel = freqs[m_mel][:, None].astype(np.float32)
    mel_c = np.sum(f_mel * W_mel, axis=0) / (np.sum(W_mel, axis=0) + 1e-8)
    mel_pitch = np.clip(
        (np.log2(np.maximum(mel_c, 90.0)) - np.log2(130.0)) / (np.log2(2400.0) - np.log2(130.0)),
        0.0,
        1.0,
    ).astype(np.float32)
    g_mel_p = _sample_grid_mean(mel_pitch, centers, sustain_r, n_slots)

    stem_block = np.stack(
        [g_kick, g_snare, g_drums_r, g_bass_r, g_voc_f, g_voc_sus, g_oth_f, g_mel_p],
        axis=1,
    )
    return np.concatenate([base_feats, stem_block], axis=1).astype(np.float32)


def extract_flow_mel_chroma(
    stems_mono: Dict[str, np.ndarray],
    sr: int,
    base_bpm: float,
    total_beats: float,
    bpm_changes: Optional[List[Tuple[float, float]]] = None,
    offset_sec: float = 0.0,
) -> np.ndarray:
    """Extract (N_slots, 36): 24 log-Mel melody/harmony bands + 12 pitch-class Chroma bins."""
    n_slots = max(1, int(np.floor(total_beats / 0.25)))
    grid_beats = np.arange(n_slots, dtype=np.float64) * 0.25
    grid_times = beat_to_time_map(grid_beats, base_bpm, bpm_changes, offset_sec)

    vocals = stems_mono["vocals"]
    other = stems_mono["other"]
    bass = stems_mono["bass"]

    mel_sig = (0.58 * vocals + 0.42 * other).astype(np.float32)
    harm_sig = (0.50 * vocals + 0.40 * other + 0.25 * bass).astype(np.float32)

    n_fft = 1024 if sr >= 20000 else 768
    hop = 256 if sr >= 20000 else 192
    fps = sr / float(hop)
    beat_dur = 60.0 / max(40.0, base_bpm)
    win_r = max(1, int(round(min(0.045, beat_dur * 0.14) * fps)))
    centers = np.round(grid_times * fps).astype(int)

    _, S_mel = _stft_mag(mel_sig, sr, n_fft, hop)
    _, S_harm = _stft_mag(harm_sig, sr, n_fft, hop)

    mel_fb = _get_mel_bank(sr, n_fft, MEL_BINS)
    chroma_fb = _get_chroma_bank(sr, n_fft)

    M = np.log1p((mel_fb @ S_mel) * 5.0).astype(np.float32)
    hi_m = float(np.percentile(M, 99.0)) if M.size else 1.0
    M = np.clip(M / max(hi_m, 1e-5), 0.0, 1.0)

    C = (chroma_fb @ (S_harm * S_harm)).astype(np.float32)
    C_max = np.max(C, axis=0, keepdims=True)
    C = np.clip(C / np.maximum(C_max, 1e-6), 0.0, 1.0)

    out = np.zeros((n_slots, FLOW_EXTRA_DIM), dtype=np.float32)
    n_frames = M.shape[1]
    if n_frames == 0:
        return out
    valid = (centers >= 0) & (centers < n_frames)
    c_valid = centers[valid]

    k_size = 2 * win_r + 1
    M_smooth = scipy.ndimage.uniform_filter1d(M, size=k_size, axis=1, mode="nearest")
    C_smooth = scipy.ndimage.uniform_filter1d(C, size=k_size, axis=1, mode="nearest")
    out[valid, :MEL_BINS] = M_smooth[:, c_valid].T
    out[valid, MEL_BINS:] = C_smooth[:, c_valid].T
    return out
