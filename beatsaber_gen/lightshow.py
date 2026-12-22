"""Dynamic Beat Saber v3 lightshow synchronized to Demucs stems, harmonic Chroma shifts, and drum fills."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .features import MEL_BINS, STEM_FEATURE_DIM
from .stem_analyzer import AnalysisResult, BarProfile

# Beat Saber basicBeatmapEvents types (et):
# 0 = Back Lasers, 1 = Ring Lights, 2 = Left Rotating Lasers, 3 = Right Rotating Lasers, 4 = Center Lights
# 8 = Ring Spin, 9 = Ring Zoom, 12 = Left Laser Speed, 13 = Right Laser Speed
# Values (i):
# 0 = Off
# 1 = Blue On, 2 = Blue Flash, 3 = Blue Fade
# 5 = Red On,  6 = Red Flash,  7 = Red Fade


def _ev(beat: float, et: int, val: int, f: float = 1.0) -> Dict:
    return {"b": round(float(beat), 3), "et": int(et), "i": int(val), "f": round(float(f), 3)}


def _compute_bar_chroma_shifts(analysis: AnalysisResult) -> List[float]:
    """Compute per-bar harmonic cosine novelty from 12-bin Chroma features (0..1)."""
    n_bars = len(analysis.bars)
    shifts = [0.0] * n_bars
    ff = getattr(analysis, "flow_features", None)
    if ff is None or ff.shape[1] < STEM_FEATURE_DIM + MEL_BINS + 12:
        return shifts
    c0 = STEM_FEATURE_DIM + MEL_BINS
    chroma = ff[:, c0 : c0 + 12]
    prev_vec: Optional[np.ndarray] = None
    for bi in range(n_bars):
        s0 = bi * 16
        s1 = min(chroma.shape[0], s0 + 16)
        if s1 <= s0:
            continue
        vec = np.mean(chroma[s0:s1], axis=0).astype(np.float32)
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-6:
            vec /= nrm
            if prev_vec is not None:
                sim = float(np.dot(prev_vec, vec))
                shifts[bi] = max(0.0, 1.0 - sim)
            prev_vec = vec
    return shifts


def generate_lightshow(analysis: AnalysisResult) -> List[Dict]:
    """Generate musical basicBeatmapEvents driven by stems, Chroma harmony transitions, and fills."""
    events: List[Dict] = []

    for et in (0, 1, 2, 3, 4):
        events.append(_ev(0.0, et, 0))
    events.append(_ev(0.0, 12, 1))
    events.append(_ev(0.0, 13, 1))

    chroma_shifts = _compute_bar_chroma_shifts(analysis)
    prev_section = None
    prev_motif = None
    color_toggle = 0  # 0 -> Blue (1/2/3), 1 -> Red (5/6/7)

    # Bar-level atmosphere, harmonic palette changes, pre-drop blackouts & ring/laser motion
    for bar in analysis.bars:
        if bar.start_beat >= analysis.total_beats - 1.0:
            continue
        b = bar.start_beat
        sec = bar.section
        mgid = getattr(bar, "motif_group_id", None)
        ch_shift = chroma_shifts[bar.bar_idx] if bar.bar_idx < len(chroma_shifts) else 0.0

        is_harmonic_change = (ch_shift >= 0.14) or (mgid is not None and mgid != prev_motif)
        if sec != prev_section:
            color_toggle = 1 - color_toggle
            if sec == "drop":
                val_flash = 6 if color_toggle else 2
                val_fade = 7 if color_toggle else 3
                for et in (0, 1, 2, 3, 4):
                    events.append(_ev(b, et, val_flash))
                    events.append(_ev(b + 0.375, et, val_fade, 0.85))
                events.append(_ev(b, 8, 1))   # Ring spin
                events.append(_ev(b, 9, 1))   # Ring zoom
                events.append(_ev(b, 12, 6))  # Left laser speed
                events.append(_ev(b, 13, 6))  # Right laser speed
            elif sec == "buildup":
                events.append(_ev(b, 8, 1))
                events.append(_ev(b, 12, 4))
                events.append(_ev(b, 13, 4))
            elif sec in ("quiet", "intro"):
                for et in (0, 2, 3):
                    events.append(_ev(b, et, 0))
                events.append(_ev(b, 4, 3 if not color_toggle else 7, 0.7))
                events.append(_ev(b, 12, 1))
                events.append(_ev(b, 13, 1))
            else:  # verse
                events.append(_ev(b, 8, 1))
                events.append(_ev(b, 12, 2))
                events.append(_ev(b, 13, 2))
            prev_section = sec
        else:
            # Harmonic modulation or chorus shift inside active sections -> fresh palette & ring motion
            if is_harmonic_change and sec in ("drop", "verse"):
                color_toggle = 1 - color_toggle
                fade_c = 7 if color_toggle else 3
                events.append(_ev(b, 1, fade_c, 0.85))
                events.append(_ev(b, 9, 1))
            elif sec in ("drop", "verse") and bar.bar_idx % 2 == 0:
                events.append(_ev(b, 8, 1))
            if sec == "drop" and bar.bar_idx % 4 == 0:
                events.append(_ev(b, 9, 1))

        # Dramatic pre-drop blackout in final 1.25 beats before Drop impact
        if getattr(bar, "pre_drop_pause", False):
            black_b = round(b + 2.75, 3)
            if black_b < analysis.total_beats - 1.5:
                for et in (0, 1, 2, 3, 4):
                    events.append(_ev(black_b, et, 0))
                events.append(_ev(black_b, 12, 0))
                events.append(_ev(black_b, 13, 0))

        # Turnaround snare fill ramps laser speed cleanly
        if getattr(bar, "has_fill", False) and sec in ("buildup", "verse", "drop"):
            fill_b = round(b + 2.0, 3)
            events.append(_ev(fill_b, 12, 5))
            events.append(_ev(fill_b, 13, 5))

        prev_motif = mgid

    # Beat/16th-level reactive pulses from stems & 2ms drum bursts
    last_center_b = -10.0
    last_side_b = -10.0
    last_ring_b = -10.0
    last_roll_b = -10.0

    for idx, slot in enumerate(analysis.slots):
        b = slot.beat
        if b < 1.0 or b > analysis.total_beats - 1.5:
            continue
        bar_idx = min(len(analysis.bars) - 1, int(b // 4.0))
        bar = analysis.bars[bar_idx]
        sec = bar.section
        frac = round(b - int(b), 3)

        # Suppress pulses during pre-drop blackout tail so drop slam contrasts dramatically
        if getattr(bar, "pre_drop_pause", False) and (b - bar.start_beat) >= 2.75:
            continue

        # Calm quiet/intro glow reactive to vocals/melody pitch & brightness
        if sec in ("intro", "quiet"):
            if frac in (0.0, 0.5) and (slot.vocals > 0.38 or slot.other > 0.42 or slot.vocal_sustain > 0.45) and (b - last_center_b >= 1.0):
                val = 3 if (int(b) % 4 < 2) else 7
                bright = min(0.95, max(0.45, 0.45 + 0.50 * max(slot.vocal_pitch, slot.vocals, slot.other)))
                events.append(_ev(b, 4, val, bright))
                events.append(_ev(b, 1, val, bright * 0.85))
                last_center_b = b
            continue

        # Kick hits -> Ring lights (et=1) + Back lasers (et=0)
        if slot.kick > 0.46 and (b - last_ring_b >= 0.48):
            use_red = ((int(b // 4) % 2) == 1) ^ bool(chroma_shifts[bar_idx] >= 0.22)
            fade_val = 7 if use_red else 3
            val = 6 if (sec == "drop" and slot.kick > 0.70) else fade_val
            if not use_red and sec == "drop" and slot.kick > 0.70:
                val = 2
            events.append(_ev(b, 1, val, min(1.0, 0.70 + 0.30 * slot.kick)))
            if val in (2, 6):
                events.append(_ev(b + 0.25, 1, fade_val, 0.75))
            if sec == "drop" or slot.is_accent:
                events.append(_ev(b, 0, val, 0.9))
            last_ring_b = b

        # Snare / strong synth hits -> Center lights (et=4) + alternating Left/Right lasers (et=2, et=3)
        if (slot.snare > 0.45 or (sec == "drop" and slot.other > 0.58)) and (b - last_center_b >= 0.48):
            val_flash = 6 if (int(b * 2) % 2 == 0) else 2
            val_fade = 7 if val_flash == 6 else 3
            events.append(_ev(b, 4, val_flash if sec == "drop" else val_fade, 1.0))
            if sec == "drop":
                events.append(_ev(b + 0.25, 4, val_fade, 0.75))
            last_center_b = b

            if b - last_side_b >= 0.48:
                side_et = 2 if (idx % 2 == 0) else 3
                other_et = 3 if side_et == 2 else 2
                events.append(_ev(b, side_et, val_flash, 1.0))
                events.append(_ev(b + 0.25, side_et, val_fade, 0.65))
                if sec == "drop":
                    events.append(_ev(b, other_et, 0))
                last_side_b = b

        # Crisp turnaround drum fills / buildup strobes (including 1/16 drum_burst hits)
        db = getattr(slot, "drum_burst", 0.0)
        in_fill_zone = (sec == "buildup") or (getattr(bar, "has_fill", False) and (b - bar.start_beat) >= 2.0)
        if in_fill_zone and max(slot.drums, db) > 0.42 and (b - last_roll_b >= 0.23):
            val = 2 if (int(round(b * 4)) % 2 == 0) else 6
            fade = 3 if val == 2 else 7
            events.append(_ev(b, 0, val, 0.85))
            events.append(_ev(b + 0.125, 0, fade, 0.50))
            last_roll_b = b

    # Clean fade-out at song end
    end_b = round(max(4.0, analysis.total_beats - 1.0), 3)
    for et in (0, 1, 2, 3, 4):
        events.append(_ev(end_b, et, 0))

    events.sort(key=lambda e: (e["b"], e["et"]))
    return events
