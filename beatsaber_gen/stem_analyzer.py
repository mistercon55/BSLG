"""Offline Demucs stem separation and musical beat/onset/section analysis."""

from __future__ import annotations

import os
import sys
import threading
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import librosa
import numpy as np
import scipy.ndimage
import scipy.signal
import scipy.signal.windows

# Compatibility shim: librosa 0.10.x calls scipy.signal.hann removed in scipy 1.13+
if not hasattr(scipy.signal, "hann"):
    scipy.signal.hann = scipy.signal.windows.hann  # type: ignore[attr-defined]

from .audio_io import APP_ROOT
from .features import TARGET_SR, beat_to_time_map, extract_flow_mel_chroma, extract_stem_grid_features
from .i18n import tr

ProgressCallback = Optional[Callable[[float, str], None]]


def _ensure_openunmix_stub() -> None:
    """Stub openunmix.filtering when torchaudio DLLs fail to load on CPU-only torch."""
    try:
        import openunmix.filtering  # noqa: F401
    except Exception:
        openunmix_mod = types.ModuleType("openunmix")
        filtering_mod = types.ModuleType("openunmix.filtering")
        filtering_mod.wiener = lambda *args, **kwargs: None
        openunmix_mod.filtering = filtering_mod
        sys.modules["openunmix"] = openunmix_mod
        sys.modules["openunmix.filtering"] = filtering_mod


@dataclass
class BeatGridSlot:
    beat: float
    kick: float          # 0..1
    snare: float         # 0..1
    drums: float         # 0..1
    bass: float          # 0..1
    vocals: float        # 0..1
    vocal_sustain: float # 0..1
    vocal_pitch: float   # 0..1 normalized brightness/height
    other: float         # 0..1
    other_sustain: float # 0..1
    other_pitch: float   # 0..1
    energy: float        # 0..1 overall energy at this moment
    is_accent: bool
    drum_burst: float = 0.0  # high-res 2ms time-domain transient crest for fast drum rolls & fills


@dataclass
class BarProfile:
    bar_idx: int
    start_beat: float
    end_beat: float
    energy: float
    drum_energy: float
    vocal_energy: float
    section: str  # "intro", "quiet", "verse", "buildup", "drop"
    lead_stem: str = "balanced"  # "vocals", "melody", "drums", "balanced"
    motif_group_id: Optional[int] = None
    has_fill: bool = False
    melody_contour: Tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)
    triplet_vec: Optional[Tuple[float, ...]] = None
    pre_drop_pause: bool = False
    chroma_novelty: float = 0.0


@dataclass
class AnalysisResult:
    bpm: float
    pad_start_sec: float
    duration_sec: float
    total_beats: float
    slots: List[BeatGridSlot]         # 1/4-beat (16th note) grid
    triplet_hits: Dict[int, List[float]]  # bar_idx -> list of triplet beats (b + 0.333 / 0.667) with strong energy
    bars: List[BarProfile]
    preview_start_sec: float
    grid_features: Optional[np.ndarray] = None
    bpm_events: Optional[List[Dict]] = None
    flow_features: Optional[np.ndarray] = None
    six_triplet_hits: Dict[int, List[float]] = field(default_factory=dict)
    burst32_hits: Dict[int, List[Tuple[float, int]]] = field(default_factory=dict)


def _load_local_htdemucs(device: str = "cpu"):
    _ensure_openunmix_stub()
    import torch
    from demucs.pretrained import get_model

    if device == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    repo_dir = APP_ROOT / "models"
    if not (repo_dir / "htdemucs.yaml").is_file():
        raise FileNotFoundError(f"Demucs model files not found in {repo_dir}")
    model = get_model("htdemucs", repo=repo_dir)
    model.eval()
    model.to(device)
    return model


def separate_stems_offline(
    stereo: np.ndarray,
    sample_rate: int = 44100,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, np.ndarray]:
    """Separate stereo (2, N) audio into stems using local htdemucs weights (GPU if available)."""
    _ensure_openunmix_stub()
    import torch
    from demucs.apply import apply_model

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dev_label = f"GPU ({torch.cuda.get_device_name(0)})" if use_cuda else "CPU"

    if progress_cb:
        progress_cb(0.05, tr(f"Loading Demucs model ({dev_label}): 0%", f"Загрузка модели Demucs ({dev_label}): 0%"))

    model = _load_local_htdemucs(device=device)
    source_names = list(model.sources)  # ['drums', 'bass', 'other', 'vocals']

    n_samples = stereo.shape[1]
    mix = torch.from_numpy(stereo).float()
    ref_mean = mix.mean(dim=0, keepdim=True)
    mean_val = float(ref_mean.mean())
    std_val = float(ref_mean.std()) + 1e-8

    # Larger chunks on GPU for high throughput; smaller chunks on CPU for responsive progress
    chunk_len = (45 if use_cuda else 24) * sample_rate
    overlap_len = 2 * sample_rate
    step_len = chunk_len - overlap_len

    if n_samples <= chunk_len:
        starts = [0]
    else:
        starts = list(range(0, n_samples, step_len))
        if len(starts) > 1 and (n_samples - starts[-1]) < overlap_len:
            starts.pop()

    out_stems = np.zeros((len(source_names), 2, n_samples), dtype=np.float32)
    weight_sum = np.zeros(n_samples, dtype=np.float32)

    total_chunks = len(starts)
    for idx, start in enumerate(starts):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError(tr("Generation cancelled by user.", "Генерация отменена пользователем."))

        end = min(n_samples, start + chunk_len)
        if idx == total_chunks - 1:
            end = n_samples

        chunk = mix[:, start:end]
        pad_tail = 0
        if chunk.shape[1] < sample_rate * 2:
            pad_tail = sample_rate * 2 - chunk.shape[1]
            chunk = torch.nn.functional.pad(chunk, (0, pad_tail))

        chunk_norm = (chunk - mean_val) / std_val
        try:
            with torch.no_grad():
                separated = apply_model(
                    model,
                    chunk_norm.unsqueeze(0).to(device),
                    shifts=0,
                    split=True,
                    overlap=0.25,
                    progress=False,
                    device=device,
                )[0]
        except RuntimeError as exc:
            if use_cuda and "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                device = "cpu"
                use_cuda = False
                model.to("cpu")
                with torch.no_grad():
                    separated = apply_model(
                        model,
                        chunk_norm.unsqueeze(0),
                        shifts=0,
                        split=True,
                        overlap=0.25,
                        progress=False,
                        device="cpu",
                    )[0]
            else:
                raise

        separated = separated.cpu() * std_val + mean_val
        if pad_tail > 0:
            separated = separated[:, :, :-pad_tail]

        seg_np = separated.numpy().astype(np.float32)
        seg_len = seg_np.shape[2]

        win = np.ones(seg_len, dtype=np.float32)
        if idx > 0:
            fade_in = min(overlap_len, seg_len)
            win[:fade_in] = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if idx < total_chunks - 1:
            fade_out = min(overlap_len, seg_len)
            win[-fade_out:] = np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

        out_stems[:, :, start:end] += seg_np * win[None, None, :]
        weight_sum[start:end] += win

        if progress_cb:
            frac = (idx + 1) / total_chunks
            dev_short = "GPU" if use_cuda else "CPU"
            pct = int(frac * 100)
            progress_cb(
                0.06 + 0.40 * frac,
                tr(f"Demucs stem separation ({dev_short}): {pct}%", f"Разделение стемов Demucs ({dev_short}): {pct}%"),
            )

    if use_cuda:
        del model
        torch.cuda.empty_cache()

    weight_sum = np.maximum(weight_sum, 1e-6)
    out_stems /= weight_sum[None, None, :]

    return {name: out_stems[i] for i, name in enumerate(source_names)}


def _bandpass_mono(mono: np.ndarray, sr: int, low: float, high: float) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(10.0 / nyq, low / nyq)
    hi = min(0.98, high / nyq)
    if hi <= lo:
        return mono
    sos = scipy.signal.butter(4, [lo, hi], btype="bandpass", output="sos")
    return scipy.signal.sosfiltfilt(sos, mono).astype(np.float32)


def _align_phase_for_bpm(rhythm_mono: np.ndarray, sr: int, bpm: float) -> float:
    """Find tight onset-aligned Beat-0 phase for a given BPM."""
    hop = 512
    onset_env = librosa.onset.onset_strength(y=rhythm_mono, sr=sr, hop_length=hop, aggregate=np.median)
    if np.max(onset_env) < 1e-6:
        return 0.0
    onset_env = onset_env / (np.max(onset_env) + 1e-8)
    total_dur = len(onset_env) * (hop / float(sr))
    fps = sr / float(hop)
    env_smooth = scipy.ndimage.gaussian_filter1d(onset_env, sigma=max(0.55, 0.018 * fps))
    beat_dur = 60.0 / max(30.0, bpm)
    n_beats = int(total_dur / beat_dur)
    if n_beats < 4:
        return 0.0
    beat_indices = np.arange(n_beats)
    best_sc = -1.0
    best_ph = 0.0
    for ph in np.linspace(0.0, beat_dur, 72, endpoint=False):
        bt = ph + beat_indices * beat_dur
        idx = np.clip(np.round(bt * fps).astype(int), 0, len(env_smooth) - 1)
        ht = ph + (beat_indices + 0.5) * beat_dur
        hidx = np.clip(np.round(ht * fps).astype(int), 0, len(env_smooth) - 1)
        sc = float(np.mean(env_smooth[idx])) + 0.25 * float(np.mean(env_smooth[hidx]))
        if sc > best_sc:
            best_sc = sc
            best_ph = float(ph)
    return best_ph


def _estimate_bpm_and_phase(
    rhythm_mono: np.ndarray,
    sr: int,
    bpm_override: Optional[float] = None,
    bpm_mode: str = "auto",
) -> Tuple[float, float]:
    """Estimate sub-0.05-BPM tempo (avoiding half-time traps) and tight onset-aligned beat phase."""
    if bpm_override is not None and bpm_override >= 30.0:
        b_fixed = max(40.0, min(300.0, float(bpm_override)))
        return b_fixed, _align_phase_for_bpm(rhythm_mono, sr, b_fixed)

    hop = 512
    onset_env = librosa.onset.onset_strength(y=rhythm_mono, sr=sr, hop_length=hop, aggregate=np.median)
    if np.max(onset_env) < 1e-6:
        return 128.0, 0.0

    onset_env = onset_env / (np.max(onset_env) + 1e-8)

    tempo_est = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop)
    raw_bpm = float(np.atleast_1d(tempo_est)[0])
    if raw_bpm <= 10.0 or np.isnan(raw_bpm):
        raw_bpm = 128.0

    while raw_bpm < 95.0:
        raw_bpm *= 2.0
    while raw_bpm > 195.0:
        raw_bpm /= 2.0

    times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop)
    total_dur = float(times[-1]) if len(times) else 0.0

    seed_entries: List[Tuple[float, float]] = []
    for mult, m_prior in ((1.0, 1.0), (2.0, 1.0), (0.5, 0.97), (1.5, 0.94), (2.0 / 3.0, 0.93)):
        cand = raw_bpm * mult
        if 88.0 <= cand <= 205.0:
            seed_entries.append((cand, m_prior))
    if not seed_entries:
        seed_entries = [(min(205.0, max(88.0, raw_bpm)), 1.0)]

    cand_map: Dict[float, float] = {}
    for sb, mp in seed_entries:
        bi = int(round(sb))
        for k in range(max(85, bi - 2), min(208, bi + 3)):
            fk = float(k)
            cand_map[fk] = max(cand_map.get(fk, 0.0), mp)
        rsb = round(sb, 2)
        cand_map[rsb] = max(cand_map.get(rsb, 0.0), mp)
    candidates = sorted(cand_map.keys())

    fps = sr / hop
    sigma_frames = max(0.55, 0.018 * fps)
    env_smooth = scipy.ndimage.gaussian_filter1d(onset_env, sigma=sigma_frames)

    def _eval_bpm(cand_bpm: float, n_phases: int = 48, mult_prior: float = 1.0) -> Tuple[float, float, float, float]:
        beat_dur = 60.0 / cand_bpm
        n_beats = int(total_dur / beat_dur)
        if n_beats < 8:
            return -1.0, 0.0, 0.0, 0.0
        phases = np.linspace(0.0, beat_dur, n_phases, endpoint=False)
        beat_indices = np.arange(n_beats)
        b_best = -1.0
        b_ph = 0.0
        b_on = 0.0
        b_half = 0.0
        for ph in phases:
            beat_t = ph + beat_indices * beat_dur
            frame_idx = np.clip(np.round(beat_t * fps).astype(int), 0, len(env_smooth) - 1)
            half_t = ph + (beat_indices + 0.5) * beat_dur
            half_idx = np.clip(np.round(half_t * fps).astype(int), 0, len(env_smooth) - 1)
            on_score = float(np.mean(env_smooth[frame_idx]))
            half_score = float(np.mean(env_smooth[half_idx]))
            bpm_prior = 1.03 if (96.0 <= cand_bpm <= 178.0) else (0.94 if cand_bpm >= 182.0 else 0.99)
            score = (on_score + 0.25 * half_score) * bpm_prior * mult_prior
            if abs(cand_bpm - round(cand_bpm)) < 1e-3:
                score *= 1.012
            if score > b_best:
                b_best = score
                b_ph = float(ph)
                b_on = on_score
                b_half = half_score
        return b_best, b_ph, b_on, b_half

    best_score = -1.0
    best_bpm = float(int(round(raw_bpm)))
    best_phase = 0.0
    best_on = 0.0
    best_half = 0.0
    best_mp = 1.0

    for cand_bpm in candidates:
        mp = cand_map[cand_bpm]
        sc, ph, on_sc, half_sc = _eval_bpm(cand_bpm, 48, mp)
        if sc > best_score:
            best_score = sc
            best_bpm = cand_bpm
            best_phase = ph
            best_on = on_sc
            best_half = half_sc
            best_mp = mp

    # Rescue true half-time grooves (e.g. 88 BPM metal -> 176 BPM DnB/metal) ONLY when double-tempo beats match strongly
    if best_bpm < 95.0 and (best_bpm * 2.0) <= 188.0:
        dbl_bpm = best_bpm * 2.0
        d_sc, d_ph, d_on, _ = _eval_bpm(dbl_bpm, 48, 1.0)
        if d_on >= best_on * 0.80 and d_sc >= best_score * 0.90:
            best_bpm = dbl_bpm
            best_phase = d_ph
            best_mp = 1.0

    # Fine 0.05-BPM & high-res phase polish so long tracks stay phase-locked to the millisecond
    fine_lo = max(80.0, best_bpm - 0.35)
    fine_hi = min(215.0, best_bpm + 0.35)
    coarse_int = round(best_bpm)
    for step_i in range(int(round((fine_hi - fine_lo) / 0.05)) + 1):
        cb = round(fine_lo + step_i * 0.05, 2)
        sc, ph, _, _ = _eval_bpm(cb, 72, best_mp)
        if abs(cb - coarse_int) < 1e-3:
            sc *= 1.008
        if sc > best_score:
            best_score = sc
            best_bpm = cb
            best_phase = ph

    mode_clean = (bpm_mode or "auto").strip().lower()
    if mode_clean == "x2" and best_bpm * 2.0 <= 260.0:
        best_bpm = round(best_bpm * 2.0, 2)
        best_phase = _align_phase_for_bpm(rhythm_mono, sr, best_bpm)
    elif mode_clean in ("/2", "x0.5", "half") and best_bpm * 0.5 >= 55.0:
        best_bpm = round(best_bpm * 0.5, 2)
        best_phase = _align_phase_for_bpm(rhythm_mono, sr, best_bpm)

    return best_bpm, best_phase


def _drum_transient_curve(sig: np.ndarray, sr: int, step_sec: float = 0.002) -> Tuple[np.ndarray, float]:
    """Compute high-resolution (~2ms) time-domain drum attack curve separating individual roll hits."""
    block = max(1, int(round(step_sec * sr)))
    fps = sr / float(block)
    n_blocks = len(sig) // block
    if n_blocks < 16 or np.max(np.abs(sig)) < 1e-5:
        return np.zeros(max(1, n_blocks), dtype=np.float32), fps
    frames = np.abs(sig[: n_blocks * block]).reshape(n_blocks, block)
    env = np.sqrt(np.mean(frames * frames, axis=1)).astype(np.float32)
    fast = scipy.ndimage.gaussian_filter1d(env, sigma=1.4, mode="nearest")  # ~5.5 ms
    slow = scipy.ndimage.gaussian_filter1d(env, sigma=16.0, mode="nearest") # ~64 ms
    prev_fast = np.roll(fast, 6)  # 12 ms prior baseline
    prev_fast[:6] = fast[:6]
    atk = np.maximum(0.0, fast - 0.80 * prev_fast)
    crest = np.maximum(0.0, fast - 0.88 * slow)
    combined = 0.65 * atk + 0.35 * crest
    p99 = float(np.percentile(combined, 99.4)) if len(combined) else 1.0
    denom = max(p99, float(np.max(combined)) * 0.45, 1e-6)
    return np.clip(combined / denom, 0.0, 1.0).astype(np.float32), fps


def _onset_curve(mono: np.ndarray, sr: int, hop: int = 512) -> np.ndarray:
    if np.max(np.abs(mono)) < 1e-5:
        n_frames = max(1, len(mono) // hop + 1)
        return np.zeros(n_frames, dtype=np.float32)
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop, aggregate=np.mean)
    p99 = float(np.percentile(env, 99.2)) if len(env) > 0 else 1.0
    denom = max(p99, float(np.max(env)) * 0.5, 1e-6)
    return np.clip(env / denom, 0.0, 1.0).astype(np.float32)


def _rms_and_centroid(mono: np.ndarray, sr: int, hop: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    if np.max(np.abs(mono)) < 1e-5:
        n_frames = max(1, len(mono) // hop + 1)
        return np.zeros(n_frames, dtype=np.float32), np.full(n_frames, 0.5, dtype=np.float32)
    rms = librosa.feature.rms(y=mono, hop_length=hop)[0]
    p95 = float(np.percentile(rms, 97)) if len(rms) > 0 else 1.0
    rms_n = np.clip(rms / max(p95, 1e-6), 0.0, 1.0).astype(np.float32)

    cent = librosa.feature.spectral_centroid(y=mono, sr=sr, hop_length=hop)[0]
    # Normalize log-centroid roughly between 150 Hz and 4500 Hz -> 0..1
    log_c = np.log2(np.maximum(cent, 80.0))
    c_norm = np.clip((log_c - np.log2(180.0)) / (np.log2(4200.0) - np.log2(180.0)), 0.0, 1.0)
    return rms_n, c_norm.astype(np.float32)


def _sample_window_max(curve: np.ndarray, t_sec: float, win_sec: float, fps: float) -> float:
    c = int(round(t_sec * fps))
    r = max(1, int(round(win_sec * fps)))
    lo = max(0, c - r)
    hi = min(len(curve), c + r + 1)
    if lo >= hi:
        return 0.0
    return float(np.max(curve[lo:hi]))


def _sample_window_mean(curve: np.ndarray, t_sec: float, win_sec: float, fps: float) -> float:
    c = int(round(t_sec * fps))
    r = max(1, int(round(win_sec * fps)))
    lo = max(0, c - r)
    hi = min(len(curve), c + r + 1)
    if lo >= hi:
        return 0.0
    return float(np.mean(curve[lo:hi]))


def _sample_range_min(curve: np.ndarray, t0_sec: float, t1_sec: float, fps: float) -> float:
    if t1_sec <= t0_sec:
        return _sample_window_mean(curve, t0_sec, 0.002, fps)
    lo = max(0, int(round(t0_sec * fps)))
    hi = min(len(curve), int(round(t1_sec * fps)) + 1)
    if lo >= hi:
        return 0.0
    return float(np.min(curve[lo:hi]))


def _detect_burst32_hits(
    drums_on: np.ndarray,
    drum_burst_curve: np.ndarray,
    bar_i: int,
    bar_slots: List[BeatGridSlot],
    bar_sec: str,
    bar_energy: float,
    bar_drum_energy: float,
    has_fill: bool,
    pre_drop_pause: bool,
    bpm: float,
    bpm_changes: Optional[List[Tuple[float, float]]],
    pad_start_sec: float,
    duration_sec: float,
    fps: float,
    burst_fps: float,
    blocked_quarters: set[int],
    inst_on: Optional[np.ndarray] = None,
    inst_burst_curve: Optional[np.ndarray] = None,
) -> List[Tuple[float, int]]:
    """Detect at most one verified 1/32-note (0.125-beat) burst fill per bar across drums or any instrument."""
    if bar_sec not in ("drop", "buildup", "verse") or pre_drop_pause or len(bar_slots) < 16:
        return []
    if not (has_fill or bar_drum_energy >= 0.34 or bar_energy >= 0.50):
        return []

    beat_dur = 60.0 / max(40.0, bpm)
    step32_sec = beat_dur * 0.125
    # Cap playable 1/32 bursts: step >= 52ms (<= ~144 BPM)
    if step32_sec < 0.052:
        return []

    # Match real human Ex+ fill lengths (up to a full 1-beat 9-note roll at <= 112 BPM)
    if step32_sec >= 0.067:
        max_len = 9
    elif step32_sec >= 0.0595:
        max_len = 7
    elif step32_sec >= 0.055:
        max_len = 5
    else:
        max_len = 4
    win32 = min(0.006, step32_sec * 0.14)

    sub32_b = np.array([bar_i * 4.0 + j * 0.125 for j in range(32)], dtype=np.float64)
    sub32_t = beat_to_time_map(sub32_b, bpm, bpm_changes, 0.0) - pad_start_sec

    def _scan_curve(on_c: np.ndarray, burst_c: np.ndarray, min_odd_v: float, min_odd_b: float, fill_bonus: float) -> Tuple[float, Optional[Tuple[float, int]]]:
        val32 = np.zeros(32, dtype=np.float32)
        burst32 = np.zeros(32, dtype=np.float32)
        valid_t = np.zeros(32, dtype=bool)
        for j in range(32):
            t_s = float(sub32_t[j])
            if 0.0 <= t_s < duration_sec - 0.15:
                valid_t[j] = True
                bv = _sample_window_max(burst_c, t_s, win32, burst_fps)
                dv = _sample_window_max(on_c, t_s, win32, fps)
                burst32[j] = bv
                val32[j] = max(bv, 0.90 * dv)

        if not np.any(valid_t):
            return -1.0, None

        # Check every odd 1/32 position for an independent attack spike rising from troughs on both sides
        odd_ok_interior = np.zeros(32, dtype=bool)
        odd_ok_edge = np.zeros(32, dtype=bool)
        for j in range(1, 32, 2):
            if not valid_t[j] or not valid_t[j - 1]:
                continue
            t_cur = float(sub32_t[j])
            t_prev = float(sub32_t[j - 1])
            b_odd = float(burst32[j])
            v_odd = float(val32[j])
            if v_odd < min_odd_v or b_odd < min_odd_b:
                continue
            dip_l = _sample_range_min(burst_c, t_prev + 0.26 * step32_sec, t_cur - 0.26 * step32_sec, burst_fps)
            if b_odd < dip_l + 0.10 or v_odd < 0.55 * float(val32[j - 1]):
                continue
            if j + 1 < 32 and valid_t[j + 1]:
                t_next = float(sub32_t[j + 1])
                dip_r = _sample_range_min(burst_c, t_cur + 0.26 * step32_sec, t_next - 0.26 * step32_sec, burst_fps)
                if b_odd >= dip_r + 0.10:
                    odd_ok_edge[j] = True
                    if v_odd >= 0.55 * float(val32[j + 1]):
                        odd_ok_interior[j] = True
            else:
                odd_ok_edge[j] = True

        loc_best_sc = -1.0
        loc_best: Optional[Tuple[float, int]] = None
        for j0 in range(0, 30, 2):  # start on 1/16 grid
            if bar_slots[j0 // 2].energy < 0.08:
                continue
            for length in range(max_len, 2, -1):
                j1 = j0 + length
                if j1 > 32:
                    continue
                qs = {int((bar_i * 4.0 + k * 0.125) // 1.0) - bar_i * 4 for k in range(j0, j1)}
                if qs & blocked_quarters:
                    continue
                ok = True
                for k in range(j0, j1):
                    if not valid_t[k]:
                        ok = False
                        break
                    if (k % 2) == 0:
                        if float(val32[k]) < 0.34:
                            ok = False
                            break
                    else:
                        if k == j1 - 1:
                            if not odd_ok_edge[k]:
                                ok = False
                                break
                        elif not odd_ok_interior[k]:
                            ok = False
                            break
                if not ok:
                    continue
                sc = float(np.mean(val32[j0:j1])) + 0.055 * length
                if fill_bonus > 0.0 and j0 >= 16:
                    sc += fill_bonus
                if (j0 % 8) == 0:
                    sc += 0.05
                if sc > loc_best_sc:
                    loc_best_sc = sc
                    loc_best = (round(bar_i * 4.0 + j0 * 0.125, 3), length)
                break  # longest valid burst from this j0 wins
        return loc_best_sc, loc_best

    best_sc, best_cand = _scan_curve(drums_on, drum_burst_curve, 0.44, 0.34, 0.10 if has_fill else 0.0)
    if inst_on is not None and inst_burst_curve is not None:
        i_sc, i_cand = _scan_curve(inst_on, inst_burst_curve, 0.48, 0.38, 0.05 if has_fill else 0.0)
        if i_cand is not None and i_sc > best_sc + 0.02:
            best_cand = i_cand

    return [best_cand] if best_cand is not None else []


def _compute_cqt_chroma_and_pitch(melody_mono: np.ndarray, sample_rate: int, hop: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 12-bin CQT Chroma and harmonic pitch height curve (0..1) aligned at sample_rate/hop fps."""
    if np.max(np.abs(melody_mono)) < 1e-5:
        n_frames = max(1, len(melody_mono) // hop + 1)
        return np.zeros((12, n_frames), dtype=np.float32), np.full(n_frames, 0.5, dtype=np.float32)

    sub_sr = max(11025, sample_rate // 2)
    step = max(1, sample_rate // sub_sr)
    mel_sub = melody_mono[::step]
    hop_sub = max(64, hop // step)

    C = np.abs(
        librosa.cqt(
            y=mel_sub,
            sr=sub_sr,
            hop_length=hop_sub,
            n_bins=48,
            bins_per_octave=12,
            fmin=librosa.note_to_hz("C2"),
        )
    ).astype(np.float32)
    chroma = librosa.feature.chroma_cqt(
        C=C, sr=sub_sr, hop_length=hop_sub, n_chroma=12, bins_per_octave=12
    ).astype(np.float32)

    W = np.power(C, 1.5)
    bins = np.linspace(0.0, 1.0, C.shape[0], dtype=np.float32)[:, None]
    pitch = np.sum(bins * W, axis=0) / (np.sum(W, axis=0) + 1e-7)
    return chroma, np.clip(pitch, 0.0, 1.0).astype(np.float32)


def _detect_downbeat_shift(
    bpm: float,
    first_beat_sec: float,
    kick_on: np.ndarray,
    bass_rms: np.ndarray,
    full_rms: np.ndarray,
    chroma: np.ndarray,
    fps: float,
    duration_sec: float,
) -> int:
    """Pick Beat-1 shift in {0, 1, 2, 3} maximizing harmonic novelty, energy jumps, and downbeat punch."""
    beat_dur = 60.0 / bpm
    n_c = chroma.shape[1]
    n_r = len(full_rms)
    bf = max(2, int(round(beat_dur * fps)))

    best_shift = 0
    best_score = -1e9
    for shift in range(4):
        sc_sum = 0.0
        cnt = 0
        t = first_beat_sec + shift * beat_dur
        while t < duration_sec - beat_dur * 2.0:
            idx = int(round(t * fps))
            if bf <= idx < min(n_c, n_r, len(kick_on), len(bass_rms)) - bf * 2:
                c_prev = np.mean(chroma[:, idx - bf : idx], axis=1)
                c_next = np.mean(chroma[:, idx : idx + bf], axis=1)
                harm_nov = float(np.linalg.norm(c_next - c_prev))

                r_prev = float(np.mean(full_rms[idx - bf : idx]))
                r_next = float(np.mean(full_rms[idx : idx + 2 * bf]))
                e_step = max(0.0, r_next - r_prev) * 1.4 + abs(r_next - r_prev) * 0.6

                lo = max(0, idx - max(1, bf // 8))
                hi = min(len(kick_on), idx + max(1, bf // 8) + 1)
                down_punch = float(np.max(kick_on[lo:hi])) + 0.35 * float(bass_rms[idx])

                sc_sum += 0.9 * harm_nov + 0.8 * e_step + 0.6 * down_punch
                cnt += 1
            t += 4.0 * beat_dur

        avg_sc = sc_sum / max(1, cnt)
        if avg_sc > best_score:
            best_score = avg_sc
            best_shift = shift

    return best_shift


def _track_tempo_drift(
    drums_on: np.ndarray,
    bass_on: np.ndarray,
    base_bpm: float,
    pad_start_sec: float,
    total_beats: float,
    duration_sec: float,
    fps: float,
) -> Optional[List[Tuple[float, float]]]:
    """Track sustained local tempo shifts using cumulative phase propagation across 16-beat windows."""
    beat_dur = 60.0 / base_bpm
    rhythm_on = 0.78 * drums_on[: len(bass_on)] + 0.22 * bass_on[: len(drums_on)]
    env = scipy.ndimage.gaussian_filter1d(rhythm_on, sigma=max(0.55, 0.015 * fps))
    win_beats = 16
    hop_beats = 8
    if total_beats < win_beats * 3.0:
        return None

    k_grid = np.arange(win_beats, dtype=np.float64)[None, :]  # (1, 16)
    bpm_cands = np.linspace(max(40.0, base_bpm * 0.86), min(260.0, base_bpm * 1.14), 29)
    # Include exact base_bpm so constant-tempo tracks score cleanly without quantization bias
    bpm_cands = np.unique(np.append(bpm_cands, base_bpm))
    durs = (60.0 / bpm_cands)[:, None]  # (B, 1)
    phase_tweaks = np.linspace(-0.045, 0.045, 9)

    win_starts: List[float] = []
    est_bpms: List[float] = []
    est_confs: List[float] = []

    anchor_b = 0.0
    anchor_t = -pad_start_sec
    cur_bpm = base_bpm
    b0 = 4.0

    nz_env = env[env > 0.02]
    active_floor = max(0.08, float(np.percentile(nz_env, 35))) if len(nz_env) >= 16 else 0.12

    while b0 + win_beats <= total_beats - 4.0:
        t_start_est = anchor_t + (b0 - anchor_b) * (60.0 / cur_bpm)
        if t_start_est < 0.0 or t_start_est + win_beats * (60.0 / base_bpm) >= duration_sec - 0.35:
            anchor_t += (b0 - anchor_b) * (60.0 / cur_bpm)
            anchor_b = b0
            b0 += hop_beats
            continue

        # Evaluate nominal baseline (cur_bpm, zero tweak)
        nom_times = t_start_est + np.arange(win_beats, dtype=np.float64) * (60.0 / cur_bpm)
        nom_idx = np.clip(np.round(nom_times * fps).astype(int), 0, len(env) - 1)
        nom_val = float(np.mean(env[nom_idx]))

        # Skip quiet / ambient / sparse fill sections so noise never triggers fake intro/transition bpmEvents
        win_f0 = max(0, int(round(nom_times[0] * fps)))
        win_f1 = min(len(env), int(round(nom_times[-1] * fps)) + 1)
        win_env = env[win_f0:win_f1]
        win_activity = float(np.mean(win_env)) if len(win_env) > 0 else 0.0
        active_bins = 0
        if len(win_env) >= win_beats:
            bin_thresh = max(0.18, active_floor)
            for b_k in range(win_beats):
                s_i = (b_k * len(win_env)) // win_beats
                e_i = ((b_k + 1) * len(win_env)) // win_beats
                if e_i > s_i and float(np.max(win_env[s_i:e_i])) >= bin_thresh:
                    active_bins += 1
        if (nom_val < active_floor and win_activity < active_floor * 0.85 and active_bins < 9) or active_bins < 7:
            win_starts.append(b0)
            est_bpms.append(cur_bpm)
            est_confs.append(nom_val)
            anchor_b = b0
            anchor_t = t_start_est
            b0 += hop_beats
            continue

        best_val = nom_val
        best_bpm = cur_bpm
        best_t0 = t_start_est

        # Widen phase search when cur_bpm clearly lost sync inside an active drum window
        cur_bd = 60.0 / cur_bpm
        loc_tweaks = (
            np.linspace(-0.22 * cur_bd, 0.22 * cur_bd, 15)
            if (nom_val < active_floor * 0.90 and active_bins >= 8)
            else phase_tweaks
        )
        for ph in loc_tweaks:
            cand_t = (t_start_est + ph) + durs * k_grid  # (B, 16)
            valid_mask = cand_t[:, -1] < duration_sec - 0.1
            if not np.any(valid_mask):
                continue
            cand_idx = np.clip(np.round(cand_t[valid_mask] * fps).astype(int), 0, len(env) - 1)
            scores = np.mean(env[cand_idx], axis=1)
            # Mild prior preferring current BPM unless a shifted tempo gives a genuine improvement
            vb = bpm_cands[valid_mask]
            priors = np.where(np.abs(vb - cur_bpm) < 0.3, 1.0, 0.90)
            adj_scores = scores * priors
            top_i = int(np.argmax(adj_scores))
            sc_raw = float(scores[top_i])
            if float(adj_scores[top_i]) > best_val * (1.0 if abs(float(vb[top_i]) - cur_bpm) < 0.3 else 1.0):
                if float(adj_scores[top_i]) > best_val:
                    best_val = float(adj_scores[top_i])
                    best_bpm = float(vb[top_i])
                    best_t0 = t_start_est + ph

        # Require clear onset superiority (> +12%) over baseline to leave current BPM
        gain = (best_val - nom_val) / max(0.05, nom_val)
        chosen_bpm = best_bpm if (abs(best_bpm - cur_bpm) >= 0.70 and gain >= 0.12) else cur_bpm

        win_starts.append(b0)
        est_bpms.append(chosen_bpm)
        est_confs.append(best_val)

        # Propagate cumulative phase forward into next overlapping window
        anchor_b = b0
        anchor_t = best_t0 if chosen_bpm != cur_bpm else t_start_est
        cur_bpm = chosen_bpm
        b0 += hop_beats

    if len(est_bpms) < 3:
        return None

    smooth_b = scipy.ndimage.median_filter(np.array(est_bpms, dtype=np.float64), size=min(3, len(est_bpms)), mode="nearest")
    changes: List[Tuple[float, float]] = [(0.0, round(base_bpm, 3))]
    active_bpm = base_bpm
    for i, nb in enumerate(smooth_b):
        nb_f = float(nb)
        if abs(nb_f - active_bpm) >= 0.65:
            changes.append((round(win_starts[i], 3), round(nb_f, 3)))
            active_bpm = nb_f

    # Suppress brief transient round-trip detours (e.g. a tom fill <48 beats that returns to base_bpm)
    if len(changes) > 1:
        cleaned: List[Tuple[float, float]] = [changes[0]]
        i = 1
        while i < len(changes):
            b_seg, m_seg = changes[i]
            if abs(m_seg - base_bpm) >= 0.65:
                j = i + 1
                while j < len(changes) and abs(changes[j][1] - base_bpm) >= 0.65:
                    j += 1
                end_b = changes[j][0] if j < len(changes) else total_beats
                if j < len(changes) and (end_b - b_seg) < 48.0:
                    i = j + 1
                    continue
                cleaned.extend(changes[i:j])
                i = j
            else:
                if abs(m_seg - cleaned[-1][1]) >= 0.65:
                    cleaned.append((b_seg, m_seg))
                i += 1
        changes = cleaned

    if len(changes) <= 1:
        return None

    # Snap each tempo-change boundary beat so Beat Saber's continuous bpmEvents phase locks onto downstream beats
    for ci in range(1, len(changes)):
        b_raw, m_new = changes[ci]
        prev_b = changes[ci - 1][0]
        next_b = changes[ci + 1][0] if ci + 1 < len(changes) else total_beats
        lo_k = max(prev_b + 4.0, b_raw - 12.0)
        hi_k = min(next_b - 4.0, b_raw + 8.0)
        if hi_k > lo_k + 0.5:
            eval_end = min(total_beats - 2.0, next_b, b_raw + 44.0)
            best_bk = b_raw
            best_k_sc = -1.0
            n_steps = int(round((hi_k - lo_k) / 0.5)) + 1
            for s_k in range(n_steps):
                bk = round(lo_k + s_k * 0.5, 3)
                probe_arr = np.arange(max(bk + 2.0, prev_b + 4.0), eval_end, 1.0, dtype=np.float64)
                if len(probe_arr) < 6:
                    continue
                trial_chg = list(changes)
                trial_chg[ci] = (bk, m_new)
                pt = beat_to_time_map(probe_arr, base_bpm, trial_chg, 0.0) - pad_start_sec
                vm = (pt >= 0.0) & (pt < duration_sec - 0.1)
                if int(np.sum(vm)) < 6:
                    continue
                p_idx = np.clip(np.round(pt[vm] * fps).astype(int), 0, len(env) - 1)
                sc_k = float(np.mean(env[p_idx]))
                if sc_k > best_k_sc:
                    best_k_sc = sc_k
                    best_bk = bk
            changes[ci] = (best_bk, m_new)

    # Final global check: piecewise bpmEvents must measurably outperform constant base_bpm on active beats
    max_b_eval = max(16, int(min(total_beats, (duration_sec + pad_start_sec) / beat_dur) - 2))
    eval_beats = np.arange(0, max_b_eval, dtype=np.float64)
    const_t = eval_beats * beat_dur - pad_start_sec
    chg_t = beat_to_time_map(eval_beats, base_bpm, changes, 0.0) - pad_start_sec
    valid_eval = (const_t >= 0.0) & (const_t < duration_sec - 0.15) & (chg_t >= 0.0) & (chg_t < duration_sec - 0.15)
    if int(np.sum(valid_eval)) < 16:
        return None
    c_idx = np.clip(np.round(const_t[valid_eval] * fps).astype(int), 0, len(env) - 1)
    g_idx = np.clip(np.round(chg_t[valid_eval] * fps).astype(int), 0, len(env) - 1)
    env_tol = scipy.ndimage.maximum_filter1d(env, size=max(1, int(round(0.025 * fps))))
    c_vals = env_tol[c_idx]
    g_vals = env_tol[g_idx]
    act_mask = (c_vals >= active_floor * 0.65) | (g_vals >= active_floor * 0.65)
    if int(np.sum(act_mask)) < 12:
        return None
    const_mean = float(np.mean(c_vals[act_mask]))
    chg_mean = float(np.mean(g_vals[act_mask]))
    if chg_mean < const_mean * 1.05 or chg_mean < active_floor * 0.85:
        return None

    return changes


def analyze_track(
    stereo: np.ndarray,
    sample_rate: int = 44100,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
    bpm_override: Optional[float] = None,
    bpm_mode: str = "auto",
) -> AnalysisResult:
    """Full offline analysis: Demucs stems -> Downbeat/Drift -> CQT Chroma & SSM -> 30-ch stem features."""
    stems = separate_stems_offline(
        stereo,
        sample_rate=sample_rate,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )

    if cancel_event and cancel_event.is_set():
        raise InterruptedError(tr("Generation cancelled by user.", "Генерация отменена пользователем."))

    if progress_cb:
        progress_cb(0.47, tr("Analyzing tempo (BPM) and beat phase: 5%", "Анализ темпа (BPM) и базовой фазы: 5%"))

    drums_mono = np.mean(stems["drums"], axis=0).astype(np.float32)
    bass_mono = np.mean(stems["bass"], axis=0).astype(np.float32)
    vocals_mono = np.mean(stems["vocals"], axis=0).astype(np.float32)
    other_mono = np.mean(stems["other"], axis=0).astype(np.float32)
    full_mono = np.mean(stereo, axis=0).astype(np.float32)

    drums_rms_scalar = float(np.sqrt(np.mean(drums_mono ** 2)))
    rhythm_sig = (0.78 * drums_mono + 0.22 * bass_mono).astype(np.float32) if drums_rms_scalar > 0.005 else full_mono

    bpm, first_beat_sec = _estimate_bpm_and_phase(
        rhythm_sig, sample_rate, bpm_override=bpm_override, bpm_mode=bpm_mode
    )
    beat_dur = 60.0 / bpm
    duration_sec = stereo.shape[1] / float(sample_rate)

    if progress_cb:
        progress_cb(
            0.50,
            tr(f"Tempo {bpm:.1f} BPM — computing transients & envelopes: 20%", f"Темп {bpm:.1f} BPM — расчёт транзиентов и огибающих: 20%"),
        )

    hop = 512
    fps = sample_rate / float(hop)

    kick_sig = _bandpass_mono(drums_mono, sample_rate, 25.0, 155.0)
    snare_sig = _bandpass_mono(drums_mono, sample_rate, 175.0, 6000.0)

    kick_on = _onset_curve(kick_sig, sample_rate, hop)
    snare_on = _onset_curve(snare_sig, sample_rate, hop)
    drums_on = _onset_curve(drums_mono, sample_rate, hop)
    bass_on = _onset_curve(bass_mono, sample_rate, hop)
    vocals_on = _onset_curve(vocals_mono, sample_rate, hop)
    other_on = _onset_curve(other_mono, sample_rate, hop)

    kick_burst, burst_fps = _drum_transient_curve(kick_sig, sample_rate)
    snare_burst, _ = _drum_transient_curve(snare_sig, sample_rate)
    drum_burst_curve = np.maximum(0.88 * kick_burst, snare_burst).astype(np.float32)

    # High-res 2ms transient curve for melodic/harmonic stems (guitar shreds, synth arps, bass/vocal bursts)
    inst_sig = _bandpass_mono((other_mono + 0.65 * vocals_mono + 0.55 * bass_mono).astype(np.float32), sample_rate, 160.0, 6500.0)
    inst_burst_curve, _ = _drum_transient_curve(inst_sig, sample_rate)
    inst_on = np.maximum(other_on, np.maximum(0.90 * vocals_on, 0.90 * bass_on)).astype(np.float32)

    drums_rms, _ = _rms_and_centroid(drums_mono, sample_rate, hop)
    bass_rms, _ = _rms_and_centroid(bass_mono, sample_rate, hop)
    vocals_rms, _ = _rms_and_centroid(vocals_mono, sample_rate, hop)
    other_rms, _ = _rms_and_centroid(other_mono, sample_rate, hop)
    full_rms, _ = _rms_and_centroid(full_mono, sample_rate, hop)

    if progress_cb:
        progress_cb(0.53, tr("Spectral CQT harmony & melody analysis: 40%", "Спектральный CQT-анализ гармонии и мелодии: 40%"))

    melody_mono = (0.60 * vocals_mono + 0.40 * other_mono).astype(np.float32)
    chroma_mel, cqt_mel_pitch = _compute_cqt_chroma_and_pitch(melody_mono, sample_rate, hop)
    _, cqt_voc_pitch = _compute_cqt_chroma_and_pitch(vocals_mono, sample_rate, hop)

    if progress_cb:
        progress_cb(0.56, tr("Detecting downbeat & tempo drift: 55%", "Поиск Downbeat и сдвигов темпа: 55%"))

    # Align Beat 0 and every 4-beat bar boundary cleanly to true musical Beat 1 (Downbeat)
    downbeat_shift = _detect_downbeat_shift(
        bpm, first_beat_sec, kick_on, bass_rms, full_rms, chroma_mel, fps, duration_sec
    )
    aligned_first_sec = first_beat_sec + downbeat_shift * beat_dur
    bar_dur = 4.0 * beat_dur
    pad_start_sec = float((bar_dur - (aligned_first_sec % bar_dur)) % bar_dur)
    if pad_start_sec > bar_dur * 0.98:
        pad_start_sec = 0.0

    shifted_duration_sec = duration_sec + pad_start_sec
    total_beats_est = shifted_duration_sec / beat_dur

    # Track local tempo drift (>45ms) and build Beat Saber v3 bpmEvents if tempo breathes
    bpm_changes = _track_tempo_drift(drums_on, bass_on, bpm, pad_start_sec, total_beats_est, duration_sec, fps)
    if bpm_changes:
        bpm_events_out: Optional[List[Dict]] = [{"b": float(b_pos), "m": float(m_val)} for b_pos, m_val in bpm_changes]
        # Compute accurate total_beats accounting for bpm_changes
        probe_b = np.arange(0, int(total_beats_est * 1.25) + 16, dtype=np.float64)
        probe_t = beat_to_time_map(probe_b, bpm, bpm_changes, 0.0)
        valid_b = probe_b[probe_t <= shifted_duration_sec]
        total_beats = float(valid_b[-1]) if len(valid_b) else total_beats_est
    else:
        bpm_events_out = None
        total_beats = total_beats_est

    if progress_cb:
        drift_en = f" (+{len(bpm_changes)} shifts)" if bpm_changes else ""
        drift_ru = f" (+{len(bpm_changes)} сдвигов)" if bpm_changes else ""
        progress_cb(
            0.58,
            tr(
                f"Grid {bpm:.1f} BPM{drift_en} — bars, triplets & SSM structure: 65%",
                f"Сетка {bpm:.1f} BPM{drift_ru} — такты, триоли и SSM-структура: 65%",
            ),
        )

    win_sec = min(0.032, beat_dur * 0.095)
    burst_win_sec = min(0.022, beat_dur * 0.082)
    n_slots = int(np.floor(total_beats / 0.25))
    slot_beats = np.arange(n_slots, dtype=np.float64) * 0.25
    slot_times_padded = beat_to_time_map(slot_beats, bpm, bpm_changes, 0.0)
    slots: List[BeatGridSlot] = []

    for idx in range(n_slots):
        b = float(slot_beats[idx])
        t_orig = float(slot_times_padded[idx]) - pad_start_sec
        if t_orig < 0.0 or t_orig >= duration_sec - 0.15:
            slots.append(
                BeatGridSlot(
                    beat=b, kick=0.0, snare=0.0, drums=0.0, bass=0.0,
                    vocals=0.0, vocal_sustain=0.0, vocal_pitch=0.5,
                    other=0.0, other_sustain=0.0, other_pitch=0.5,
                    energy=0.0, is_accent=False, drum_burst=0.0,
                )
            )
            continue

        k = _sample_window_max(kick_on, t_orig, win_sec, fps)
        s = _sample_window_max(snare_on, t_orig, win_sec, fps)
        d = _sample_window_max(drums_on, t_orig, win_sec, fps)
        db = _sample_window_max(drum_burst_curve, t_orig, burst_win_sec, burst_fps)
        ba = _sample_window_max(bass_on, t_orig, win_sec, fps)
        vo = _sample_window_max(vocals_on, t_orig, win_sec, fps)
        vs = _sample_window_mean(vocals_rms, t_orig, beat_dur * 0.25, fps)
        vp = _sample_window_mean(cqt_voc_pitch, t_orig, beat_dur * 0.2, fps)
        ot = _sample_window_max(other_on, t_orig, win_sec, fps)
        os_ = _sample_window_mean(other_rms, t_orig, beat_dur * 0.25, fps)
        op = _sample_window_mean(cqt_mel_pitch, t_orig, beat_dur * 0.2, fps)
        en = _sample_window_mean(full_rms, t_orig, beat_dur * 0.2, fps)
        dr_lvl = _sample_window_mean(drums_rms, t_orig, beat_dur * 0.25, fps)

        # Attenuate log-dB onset ghost spikes in near-silent fade-ins / fade-outs and stem bleed
        fade_amp = float(np.clip((en - 0.015) / 0.055, 0.0, 1.0)) if en < 0.070 else 1.0
        drum_amp = min(fade_amp, float(np.clip((dr_lvl - 0.004) / 0.024, 0.0, 1.0))) if dr_lvl < 0.028 else fade_amp
        k *= drum_amp
        s *= drum_amp
        d *= drum_amp
        db *= drum_amp
        ba *= fade_amp
        vo *= fade_amp
        ot *= fade_amp

        is_acc = (en >= 0.085) and ((k > 0.55 and s > 0.45) or (d > 0.68) or (en > 0.72 and (k > 0.48 or ot > 0.55)))
        slots.append(
            BeatGridSlot(
                beat=round(b, 4),
                kick=k, snare=s, drums=d, bass=ba,
                vocals=vo, vocal_sustain=vs, vocal_pitch=vp,
                other=ot, other_sustain=os_, other_pitch=op,
                energy=en, is_accent=is_acc, drum_burst=db,
            )
        )

    # Bar-level profiles + CQT Chroma + Self-Similarity Matrix (SSM) segmentation & motif grouping
    n_bars = max(1, int(np.ceil(total_beats / 4.0)))
    bar_boundaries_b = np.arange(n_bars + 1, dtype=np.float64) * 4.0
    bar_times_padded = beat_to_time_map(bar_boundaries_b, bpm, bpm_changes, 0.0)

    bar_energies = np.zeros(n_bars, dtype=np.float32)
    bar_drum_e = np.zeros(n_bars, dtype=np.float32)
    bar_bass_e = np.zeros(n_bars, dtype=np.float32)
    bar_vocal_e = np.zeros(n_bars, dtype=np.float32)
    bar_other_e = np.zeros(n_bars, dtype=np.float32)
    bar_vecs = np.zeros((n_bars, 16), dtype=np.float32)

    for bar_i in range(n_bars):
        t0 = max(0.0, float(bar_times_padded[bar_i]) - pad_start_sec)
        t1 = min(duration_sec, float(bar_times_padded[bar_i + 1]) - pad_start_sec)
        if t1 <= t0:
            continue
        f0 = max(0, int(t0 * fps))
        f1 = min(len(full_rms), int(t1 * fps))
        if f1 > f0:
            bar_energies[bar_i] = float(np.mean(full_rms[f0:f1]))
            bar_drum_e[bar_i] = float(np.mean(drums_rms[f0:f1]))
            bar_bass_e[bar_i] = float(np.mean(bass_rms[f0:f1]))
            bar_vocal_e[bar_i] = float(np.mean(vocals_rms[f0:f1]))
            bar_other_e[bar_i] = float(np.mean(other_rms[f0:f1]))
        cf0 = max(0, int(t0 * fps))
        cf1 = min(chroma_mel.shape[1], int(t1 * fps))
        if cf1 > cf0:
            cm = np.mean(chroma_mel[:, cf0:cf1], axis=1)
            cm_norm = cm / (float(np.linalg.norm(cm)) + 1e-6)
            bar_vecs[bar_i, :12] = cm_norm
        bar_vecs[bar_i, 12] = bar_drum_e[bar_i]
        bar_vecs[bar_i, 13] = bar_bass_e[bar_i]
        bar_vecs[bar_i, 14] = bar_vocal_e[bar_i]
        bar_vecs[bar_i, 15] = bar_other_e[bar_i]

    # Mean-center chroma & stem channels across active bars so cosine SSM distinguishes true theme matches
    active_rows = bar_energies > 0.05
    if np.any(active_rows):
        mean_vec = np.mean(bar_vecs[active_rows], axis=0, keepdims=True)
        bar_vecs = bar_vecs - mean_vec
    norms = np.linalg.norm(bar_vecs, axis=1, keepdims=True)
    bar_vecs = bar_vecs / np.maximum(norms, 1e-6)

    # Self-Similarity Matrix + Checkerboard structural novelty smoothing
    ssm = bar_vecs @ bar_vecs.T
    novelty = np.zeros(n_bars, dtype=np.float32)
    k_win = 4
    for i in range(k_win, n_bars - k_win):
        within = float(np.mean(ssm[i - k_win : i, i - k_win : i]) + np.mean(ssm[i : i + k_win, i : i + k_win])) * 0.5
        across = float(np.mean(ssm[i - k_win : i, i : i + k_win]))
        novelty[i] = max(0.0, within - across)

    # Smooth bar energy slightly inside structurally coherent spans so drops don't flicker mid-phrase
    smooth_e = bar_energies.copy()
    for i in range(1, n_bars - 1):
        if novelty[i] < 0.08:
            smooth_e[i] = 0.25 * bar_energies[i - 1] + 0.50 * bar_energies[i] + 0.25 * bar_energies[i + 1]

    nonzero_e = smooth_e[smooth_e > 0.03]
    med_e = float(np.median(nonzero_e)) if len(nonzero_e) else 0.3
    high_e = float(np.percentile(nonzero_e, 72)) if len(nonzero_e) else 0.55
    low_e = float(np.percentile(nonzero_e, 28)) if len(nonzero_e) else 0.15

    # Cluster repeating choruses/motifs (separation >= 8 bars, >=2-bar match on prominent sections)
    motif_groups: List[Optional[int]] = [None] * n_bars
    next_gid = 0
    for i in range(1, n_bars - 9):
        if smooth_e[i] < med_e * 0.85 or motif_groups[i] is not None:
            continue
        best_js: List[int] = []
        for j in range(i + 8, n_bars - 1):
            pair_sim = 0.5 * (float(ssm[i, j]) + float(ssm[i + 1, j + 1]))
            e_close = abs(float(smooth_e[i] - smooth_e[j])) <= 0.11
            if pair_sim >= 0.72 and e_close and smooth_e[j] >= med_e * 0.85:
                best_js.append(j)
        if best_js:
            motif_groups[i] = next_gid
            for j in best_js[:4]:
                if motif_groups[j] is None:
                    motif_groups[j] = next_gid
            next_gid += 1

    bars: List[BarProfile] = []
    triplet_hits: Dict[int, List[float]] = {}
    six_triplet_hits: Dict[int, List[float]] = {}
    burst32_hits: Dict[int, List[Tuple[float, int]]] = {}

    for bar_i in range(n_bars):
        e = float(smooth_e[bar_i])
        de = float(bar_drum_e[bar_i])
        be = float(bar_bass_e[bar_i])
        ve = float(bar_vocal_e[bar_i])
        oe = float(bar_other_e[bar_i])
        next_e = float(smooth_e[bar_i + 1]) if bar_i + 1 < n_bars else e

        if (bar_i == 0 and de < 0.38) or (bar_i == 1 and e < high_e and de < 0.34):
            sec = "intro"
        elif e <= min(0.32, max(low_e, med_e * 0.62)) and de < 0.34:
            sec = "quiet"
        elif next_e > high_e and e < high_e * 0.92 and de > 0.15:
            sec = "buildup"
        elif e >= high_e or (de >= np.percentile(bar_drum_e, 75) and e >= med_e * 0.92):
            sec = "drop"
        else:
            sec = "verse"

        if ve > max(oe, de) * 1.12 and ve > 0.24:
            lead = "vocals"
        elif oe > de * 1.12 and oe > 0.24:
            lead = "melody"
        elif de >= 0.42 and (de + be) > (ve + oe) * 1.08:
            lead = "drums"
        else:
            lead = "balanced"

        s0 = bar_i * 16
        s1 = min(len(slots), (bar_i + 1) * 16)
        bar_slots = slots[s0:s1]
        if bar_slots:
            q_vals = []
            for q in range(4):
                sl = bar_slots[q * 4 : (q + 1) * 4]
                if sl:
                    q_vals.append(round(float(np.mean([0.6 * x.vocal_pitch + 0.4 * x.other_pitch for x in sl])), 3))
                else:
                    q_vals.append(0.5)
            mel_contour = (q_vals[0], q_vals[1], q_vals[2], q_vals[3])
            front_snare = float(np.mean([max(x.snare, x.drum_burst * 0.85) for x in bar_slots[0:8]])) if len(bar_slots) >= 8 else 0.0
            back_slice = bar_slots[8:16]
            back_snare = float(np.mean([max(x.snare, x.drum_burst * 0.85) for x in back_slice])) if back_slice else 0.0
            back_burst_cnt = sum(1 for x in back_slice if max(x.drum_burst, x.snare) >= 0.44)
            is_turnaround = (bar_i % 4 == 3) or (next_e > high_e and sec in ("buildup", "verse")) or (novelty[bar_i] > 0.08)
            has_fill = bool(
                sec in ("buildup", "verse", "drop")
                and len(bar_slots) >= 16
                and (
                    (back_burst_cnt >= 3 and (back_snare > front_snare * 1.18 + 0.04 or (is_turnaround and back_snare >= 0.36)))
                    or (back_snare > front_snare * 1.32 + 0.06)
                )
            )
            tail_drop = (
                len(bar_slots) >= 16
                and next_e >= max(high_e, e * 1.25)
                and (
                    float(np.mean([x.drums for x in bar_slots[12:16]])) < 0.28
                    or (float(np.mean([x.energy for x in bar_slots[12:16]])) < float(np.mean([x.energy for x in bar_slots[0:10]])) * 0.72)
                )
            )
            pre_drop_pause = bool(sec in ("buildup", "verse", "quiet") and tail_drop)
        else:
            mel_contour = (0.5, 0.5, 0.5, 0.5)
            has_fill = False
            pre_drop_pause = False

        # Compute 12-slot triplet energy (1/3 beat) with tight 9-12ms window so 0.25/0.75 4/4 syncopation never bleeds into 0.333/0.667
        tri_beats: List[float] = []
        tri_vec_raw = np.zeros(12, dtype=np.float32)
        tri_scores: List[float] = []
        six_scores: List[float] = []
        half_scores: List[float] = []
        tri_win = min(0.012, beat_dur * 0.042)
        tri_sub_beats = np.array([bar_i * 4.0 + k / 3.0 for k in range(12)], dtype=np.float64)
        tri_sub_times = beat_to_time_map(tri_sub_beats, bpm, bpm_changes, 0.0) - pad_start_sec
        for k_idx in range(12):
            t_orig = float(tri_sub_times[k_idx])
            if 0.0 <= t_orig < duration_sec - 0.15:
                sc_d = max(
                    _sample_window_max(drums_on, t_orig, tri_win, fps),
                    _sample_window_max(drum_burst_curve, t_orig, tri_win, burst_fps),
                )
                sc = sc_d + 0.35 * _sample_window_max(other_on, t_orig, tri_win, fps)
                tri_vec_raw[k_idx] = sc
                if (k_idx % 3) != 0:
                    tri_scores.append(sc)
                    if sc > 0.56:
                        tri_beats.append(round(float(tri_sub_beats[k_idx]), 3))

        tn = float(np.linalg.norm(tri_vec_raw))
        tri_vec_norm = tuple(round(float(v / tn), 4) for v in tri_vec_raw) if tn > 1e-6 else None

        if sec in ("drop", "buildup", "verse") and len(bar_slots) >= 16:
            for k_idx in range(16):
                d_val = max(bar_slots[k_idx].drums, bar_slots[k_idx].drum_burst) + 0.35 * bar_slots[k_idx].other
                if (k_idx % 4) in (1, 3):
                    six_scores.append(d_val)
                elif (k_idx % 4) == 2:
                    half_scores.append(d_val)
            chosen_tri: List[float] = []
            if (
                tri_scores and six_scores and half_scores
                and len(tri_beats) >= 4
                and float(np.mean(tri_scores)) > float(np.mean(six_scores)) * 1.30
                and float(np.mean(tri_scores)) > float(np.mean(half_scores)) * 1.15
            ):
                chosen_tri = list(tri_beats)
            else:
                # Genuine triplet roll beat (e.g. ta-ka-ta fill) must clearly beat BOTH 16th corners and the 8th midpoint
                for q in range(4):
                    q_tri_1 = float(tri_vec_raw[q * 3 + 1])
                    q_tri_2 = float(tri_vec_raw[q * 3 + 2])
                    q_six_max = max(
                        float(six_scores[q * 2]) if q * 2 < len(six_scores) else 0.0,
                        float(six_scores[q * 2 + 1]) if q * 2 + 1 < len(six_scores) else 0.0,
                    )
                    q_half = float(half_scores[q]) if q < len(half_scores) else 0.0
                    if q_tri_1 >= 0.58 and q_tri_2 >= 0.58 and min(q_tri_1, q_tri_2) > max(q_six_max, q_half) * 1.24:
                        chosen_tri.append(round(float(tri_sub_beats[q * 3 + 1]), 3))
                        chosen_tri.append(round(float(tri_sub_beats[q * 3 + 2]), 3))
            if chosen_tri:
                triplet_hits[bar_i] = sorted(set(chosen_tri))

            # Detect verified fast 1/6-beat triplet drum fills (k/6) inside turnaround fills when step >= 68ms
            if has_fill and (beat_dur / 6.0) >= 0.068:
                six_qs: List[float] = []
                six_win = min(0.008, beat_dur * 0.025)
                for q in (2, 3):
                    q_b = bar_i * 4.0 + float(q)
                    sub6_b = np.array([q_b + sk / 6.0 for sk in range(6)], dtype=np.float64)
                    sub6_t = beat_to_time_map(sub6_b, bpm, bpm_changes, 0.0) - pad_start_sec
                    sub6_sc: List[float] = []
                    for t_s in sub6_t:
                        if 0.0 <= float(t_s) < duration_sec - 0.15:
                            val6 = max(
                                _sample_window_max(drums_on, float(t_s), six_win, fps),
                                _sample_window_max(drum_burst_curve, float(t_s), six_win, burst_fps),
                            )
                            sub6_sc.append(val6)
                    if len(sub6_sc) == 6:
                        off6_min = min(sub6_sc[1], sub6_sc[2], sub6_sc[4], sub6_sc[5])
                        off6_mean = float(np.mean([sub6_sc[1], sub6_sc[2], sub6_sc[4], sub6_sc[5]]))
                        q_six_max = max(
                            float(six_scores[q * 2]) if q * 2 < len(six_scores) else 0.0,
                            float(six_scores[q * 2 + 1]) if q * 2 + 1 < len(six_scores) else 0.0,
                        )
                        if off6_min >= 0.44 and off6_mean >= 0.56 and off6_mean > q_six_max * 1.18:
                            six_qs.append(round(q_b, 3))
                if six_qs:
                    six_triplet_hits[bar_i] = six_qs

            # Detect short verified 1/32-note (0.125-beat) drum transient burst spikes on unblocked quarters
            blocked_qs: set[int] = set()
            for tb in triplet_hits.get(bar_i, []):
                q_t = int((tb - bar_i * 4.0) // 1.0)
                if 0 <= q_t < 4:
                    blocked_qs.add(q_t)
            for sb in six_triplet_hits.get(bar_i, []):
                q_s = int(round(sb - bar_i * 4.0))
                if 0 <= q_s < 4:
                    blocked_qs.add(q_s)
            b32_list = _detect_burst32_hits(
                drums_on=drums_on,
                drum_burst_curve=drum_burst_curve,
                bar_i=bar_i,
                bar_slots=bar_slots,
                bar_sec=sec,
                bar_energy=e,
                bar_drum_energy=de,
                has_fill=has_fill,
                pre_drop_pause=pre_drop_pause,
                bpm=bpm,
                bpm_changes=bpm_changes,
                pad_start_sec=pad_start_sec,
                duration_sec=duration_sec,
                fps=fps,
                burst_fps=burst_fps,
                blocked_quarters=blocked_qs,
                inst_on=inst_on,
                inst_burst_curve=inst_burst_curve,
            )
            if b32_list:
                burst32_hits[bar_i] = b32_list

        bar_chroma_nov = round(float(max(0.0, 1.0 - ssm[bar_i, bar_i - 1])), 4) if bar_i > 0 else 0.0
        bars.append(
            BarProfile(
                bar_idx=bar_i,
                start_beat=bar_i * 4.0,
                end_beat=(bar_i + 1) * 4.0,
                energy=e,
                drum_energy=de,
                vocal_energy=ve,
                section=sec,
                lead_stem=lead,
                motif_group_id=motif_groups[bar_i],
                has_fill=has_fill,
                melody_contour=mel_contour,  # type: ignore[arg-type]
                triplet_vec=tri_vec_norm,
                pre_drop_pause=pre_drop_pause,
                chroma_novelty=bar_chroma_nov,
            )
        )

    best_bar = max(bars, key=lambda br: br.energy)
    preview_start_sec = max(0.0, float(beat_to_time_map(np.array([best_bar.start_beat]), bpm, bpm_changes, 0.0)[0]))
    if preview_start_sec + 12.0 > shifted_duration_sec:
        preview_start_sec = max(0.0, shifted_duration_sec * 0.25)

    # Extract TARGET_SR shifted 30-channel stem+acoustic features matching the updated RhythmTransformerGRU
    pad_samples = int(round(pad_start_sec * sample_rate))
    def _prep_16k(sig: np.ndarray) -> np.ndarray:
        padded = np.pad(sig, (pad_samples, 0)) if pad_samples > 0 else sig
        return scipy.signal.resample_poly(padded, TARGET_SR // 100, sample_rate // 100).astype(np.float32)

    if progress_cb:
        progress_cb(0.61, tr("Resampling stems & rhythm features: 80%", "Ресемплинг стемов и признаки ритма: 80%"))

    stems_16k = {
        "drums": _prep_16k(drums_mono),
        "bass": _prep_16k(bass_mono),
        "vocals": _prep_16k(vocals_mono),
        "other": _prep_16k(other_mono),
    }
    full_16k = _prep_16k(full_mono)
    grid_features = extract_stem_grid_features(
        stems_16k, TARGET_SR, bpm, total_beats, bpm_changes, 0.0, full_mono=full_16k
    )
    if progress_cb:
        progress_cb(0.64, tr("Extracting melody & chroma features: 92%", "Извлечение мелодии и хромы для нейросети: 92%"))
    flow_extra = extract_flow_mel_chroma(
        stems_16k, TARGET_SR, bpm, total_beats, bpm_changes, 0.0
    )
    flow_features = np.concatenate([grid_features, flow_extra], axis=1).astype(np.float32)

    if progress_cb:
        progress_cb(0.66, tr("Audio analysis complete: 100%", "Анализ аудио завершён: 100%"))

    return AnalysisResult(
        bpm=round(bpm, 3),
        pad_start_sec=round(pad_start_sec, 4),
        duration_sec=shifted_duration_sec,
        total_beats=total_beats,
        slots=slots,
        triplet_hits=triplet_hits,
        bars=bars,
        preview_start_sec=round(preview_start_sec, 2),
        grid_features=grid_features,
        bpm_events=bpm_events_out,
        flow_features=flow_features,
        six_triplet_hits=six_triplet_hits,
        burst32_hits=burst32_hits,
    )
