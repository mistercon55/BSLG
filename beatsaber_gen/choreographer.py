"""Beat Saber v3 audio-locked choreographer: stem/neural beat scheduling + beam search hand flow + section directing."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .features import beat_to_time_map
from .i18n import tr
from .flow_rules import (
    BACKHAND,
    DIFFICULTY_PRESETS,
    FOREHAND,
    DifficultyConfig,
    HandState,
    PlaystyleSettings,
    dir_parity_for_hand,
    is_safe_pair,
    opposite_angle_deviation,
    valid_dirs_for_hand_parity,
)
from .next_note_model import (
    CELL_MASK,
    CELL_REST,
    DIR_MASK,
    DIR_REST,
    MultiHandFlowTransformer,
    load_flow_model,
    predict_flow_sequence,
)
from .phrase_bank import IndexedPhraseBank, load_phrase_bank
from .rhythm_model import RhythmModel, load_rhythm_model, predict_rhythm_probs
from .stem_analyzer import AnalysisResult, BarProfile, BeatGridSlot

_CACHED_RHYTHM_MODEL: Optional[RhythmModel] = None
_RHYTHM_MODEL_TRIED = False
_CACHED_FLOW_MODEL: Optional[MultiHandFlowTransformer] = None
_FLOW_MODEL_TRIED = False
_CACHED_PHRASE_BANK: Optional[IndexedPhraseBank] = None
_PHRASE_BANK_TRIED = False

_DIAGONAL_DIRS = (4, 5, 6, 7)
_HORIZONTAL_DIRS = (2, 3)
_MIRROR_DIR: Dict[int, int] = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}


def _get_rhythm_model() -> Optional[RhythmModel]:
    global _CACHED_RHYTHM_MODEL, _RHYTHM_MODEL_TRIED
    if not _RHYTHM_MODEL_TRIED:
        _CACHED_RHYTHM_MODEL = load_rhythm_model()
        _RHYTHM_MODEL_TRIED = True
    return _CACHED_RHYTHM_MODEL


def _get_flow_model() -> Optional[MultiHandFlowTransformer]:
    global _CACHED_FLOW_MODEL, _FLOW_MODEL_TRIED
    if not _FLOW_MODEL_TRIED:
        _CACHED_FLOW_MODEL = load_flow_model()
        _FLOW_MODEL_TRIED = True
    return _CACHED_FLOW_MODEL


def _get_phrase_bank() -> Optional[IndexedPhraseBank]:
    global _CACHED_PHRASE_BANK, _PHRASE_BANK_TRIED
    if not _PHRASE_BANK_TRIED:
        _CACHED_PHRASE_BANK = load_phrase_bank()
        _PHRASE_BANK_TRIED = True
    return _CACHED_PHRASE_BANK


def _round_beat(b: float) -> float:
    return round(float(b), 3)


def _bar_for_beat(bars: List[BarProfile], beat: float) -> BarProfile:
    idx = min(len(bars) - 1, max(0, int(beat // 4.0)))
    return bars[idx]


def _stem_salience_curve(analysis: AnalysisResult) -> np.ndarray:
    """Compute per-slot transient salience dynamically weighted by bar lead stem."""
    n = len(analysis.slots)
    out = np.zeros(n, dtype=np.float32)
    bars = analysis.bars
    n_bars = len(bars)
    for i, slot in enumerate(analysis.slots):
        lead = bars[min(n_bars - 1, int(slot.beat // 4.0))].lead_stem if n_bars else "balanced"
        if lead == "vocals":
            out[i] = 0.28 * slot.kick + 0.25 * slot.snare + 0.52 * slot.vocals + 0.22 * slot.other + 0.10 * slot.bass
        elif lead == "melody":
            out[i] = 0.28 * slot.kick + 0.28 * slot.snare + 0.20 * slot.vocals + 0.50 * slot.other + 0.12 * slot.bass
        elif lead == "drums":
            out[i] = 0.48 * slot.kick + 0.48 * slot.snare + 0.14 * slot.vocals + 0.18 * slot.other + 0.18 * slot.bass
        else:
            out[i] = 0.42 * slot.kick + 0.42 * slot.snare + 0.26 * slot.vocals + 0.26 * slot.other + 0.12 * slot.bass
    mx = float(np.max(out)) if n > 0 else 1.0
    if mx > 1e-6:
        out = np.clip(out / max(mx * 0.72, 1e-4), 0.0, 1.0)
    return out


@dataclass
class _MusicalEvent:
    beat: float
    slot_idx: int
    score: float
    audio_peak: float
    is_double: bool
    p_same_hand: float
    p_high: float
    p_outer: float
    pitch_target: float
    pitch_delta: float
    role: str           # DOUBLE_IMPACT, DRUM_KICK, DRUM_SNARE, VOCAL_MELODY, SYNTH_RIFF, QUIET_ACCENT
    section: str        # intro, quiet, verse, buildup, drop
    lead_stem: str      # vocals, melody, drums, balanced
    bar_idx: int
    motif_group_id: Optional[int]
    dt_next: float = 1.0
    in_triplet: bool = False
    is_drop_start: bool = False
    is_accent: bool = False
    time_sec: float = 0.0
    chroma_novelty: float = 0.0
    crossover_active: bool = False
    in_burst32: bool = False


def _classify_slot_role(
    slot: BeatGridSlot,
    bar: BarProfile,
    is_double: bool,
) -> str:
    if is_double:
        return "DOUBLE_IMPACT"
    if bar.section in ("intro", "quiet") and slot.drums < 0.35:
        return "QUIET_ACCENT"
    mel_peak = max(slot.vocals, slot.other)
    if mel_peak >= max(slot.kick, slot.snare) * 0.96 and mel_peak >= 0.30:
        return "VOCAL_MELODY" if slot.vocals >= slot.other * 0.95 else "SYNTH_RIFF"
    if slot.snare >= max(slot.kick, slot.vocals, slot.other) and slot.snare >= 0.32:
        return "DRUM_SNARE"
    if slot.kick >= max(slot.snare, slot.vocals, slot.other) and slot.kick >= 0.34:
        return "DRUM_KICK"
    if slot.vocals >= max(slot.other, slot.drums * 0.85) and slot.vocals >= 0.28:
        return "VOCAL_MELODY"
    if slot.other >= max(slot.vocals, slot.kick) and slot.other >= 0.28:
        return "SYNTH_RIFF"
    if bar.lead_stem == "vocals":
        return "VOCAL_MELODY"
    if bar.lead_stem == "melody":
        return "SYNTH_RIFF"
    return "DRUM_KICK" if slot.kick >= slot.snare else "DRUM_SNARE"


def _extract_musical_events(
    analysis: AnalysisResult,
    cfg: DifficultyConfig,
    rhythm_model: Optional[RhythmModel],
    style: Optional[PlaystyleSettings] = None,
) -> Tuple[List[_MusicalEvent], np.ndarray, np.ndarray, np.ndarray]:
    """Build exact audio- & ML-locked rhythmic hit schedule with zero phantom notes."""
    n_slots = len(analysis.slots)
    stem_sal = _stem_salience_curve(analysis)

    p_hit = stem_sal.copy()
    p_double = stem_sal * cfg.double_prob
    p_same = np.full(n_slots, 0.20, dtype=np.float32)
    p_arc = np.zeros(n_slots, dtype=np.float32)
    p_chain = np.zeros(n_slots, dtype=np.float32)
    p_bomb = np.zeros(n_slots, dtype=np.float32)
    p_high = np.full(n_slots, 0.28, dtype=np.float32)
    p_outer = np.full(n_slots, 0.45, dtype=np.float32)

    if rhythm_model is not None and analysis.grid_features is not None:
        probs = predict_rhythm_probs(rhythm_model, analysis.grid_features, cfg.name)
        m = min(probs.shape[0], n_slots)
        p_hit[:m] = 0.62 * probs[:m, 0] + 0.38 * stem_sal[:m]
        p_double[:m] = probs[:m, 1]
        p_same[:m] = probs[:m, 2]
        p_arc[:m] = probs[:m, 3]
        p_chain[:m] = probs[:m, 4]
        p_bomb[:m] = probs[:m, 5]
        if probs[:, 6].max() > 0.01:
            p_high[:m] = probs[:m, 6]
            p_outer[:m] = probs[:m, 7]

    # Precompute raw audio transient peaks + crisp on-slot attack crest (subtracting sustain pads)
    audio_peak_arr = np.zeros(n_slots, dtype=np.float32)
    drum_burst_arr = np.zeros(n_slots, dtype=np.float32)
    self_trans_arr = np.zeros(n_slots, dtype=np.float32)
    sustain_hold_arr = np.zeros(n_slots, dtype=bool)
    pitch_arr = np.full(n_slots, 0.5, dtype=np.float32)
    for i, sl in enumerate(analysis.slots):
        db = getattr(sl, "drum_burst", 0.0)
        drum_burst_arr[i] = max(db, 0.85 * max(sl.kick, sl.snare))
        pk = max(sl.kick, sl.snare, sl.drums * 0.88, db, sl.vocals, sl.other)
        audio_peak_arr[i] = pk
        sus = max(sl.vocal_sustain, sl.other_sustain)
        sharp_melody = max(0.0, max(sl.other, 0.85 * sl.vocals) - sus * 0.55)
        self_trans_arr[i] = max(drum_burst_arr[i], 0.82 * sl.kick, 0.88 * sl.snare, sharp_melody)
        # Sustained hold with weak transient attack: breathe / prepare an arc instead of chopping
        if sus >= 0.40 and pk < 0.25 and sl.drums < 0.24 and db < 0.30:
            sustain_hold_arr[i] = True
        if sl.vocal_sustain >= sl.other_sustain * 1.1:
            pitch_arr[i] = 0.70 * sl.vocal_pitch + 0.30 * sl.other_pitch
        else:
            pitch_arr[i] = 0.35 * sl.vocal_pitch + 0.65 * sl.other_pitch

    beat_dur = 60.0 / max(40.0, analysis.bpm)
    slot_sec = beat_dur * 0.25  # duration of 1/16 beat in seconds
    ultra_fast_16th = slot_sec < 0.088  # > ~170 BPM where 1/16ths exceed 11.3 NPS

    # Identify consecutive drum-roll clusters AND verified 16th-note stream zones
    roll_active = drum_burst_arr >= (0.38 if ultra_fast_16th else 0.36)
    drum_roll_mask = np.zeros(n_slots, dtype=bool)
    req_roll_odd = 1
    for i in range(n_slots):
        if roll_active[i] and (i % 2 == 1 or i + 1 < n_slots and roll_active[i + 1]):
            lo = max(0, i - 2)
            hi = min(n_slots, i + 3)
            odd_rolls = sum(1 for j in range(lo, hi) if (j % 2) == 1 and drum_burst_arr[j] >= (0.36 if ultra_fast_16th else 0.34))
            if int(np.sum(roll_active[lo:hi])) >= 3 and odd_rolls >= req_roll_odd:
                drum_roll_mask[i] = True

    st = style.normalized() if style is not None else PlaystyleSettings()
    dens = st.density
    strm = st.streams
    d_delta = dens - 1.0
    s_delta = strm - 1.0
    is_default_pacing = abs(d_delta) < 1e-6 and abs(s_delta) < 1e-6

    stream_zone_mask = np.zeros(n_slots, dtype=bool)
    allow_stream_here = cfg.allow_sixteenths and strm > 0.52 and (not ultra_fast_16th or cfg.name == "ExpertPlus" or strm >= 1.15)
    if allow_stream_here:
        drive_arr = np.array(
            [
                max(sl.drums, getattr(sl, "drum_burst", 0.0), 0.78 * sl.kick, 0.85 * sl.snare, self_trans_arr[idx] * 0.85)
                for idx, sl in enumerate(analysis.slots)
            ],
            dtype=np.float32,
        )
        comb_stream = 0.45 * p_hit + 0.55 * drive_arr
        req_win_drive = (0.42 if not ultra_fast_16th else 0.44) - 0.07 * s_delta
        odd_thresh = (0.31 if not ultra_fast_16th else 0.33) - 0.05 * s_delta
        req_odd_hot = 2 if strm >= 0.90 else 3
        req_roll = 4 if strm >= 0.90 else 5
        raw_stream = np.zeros(n_slots, dtype=bool)
        for i in range(n_slots):
            bar_i = _bar_for_beat(analysis.bars, analysis.slots[i].beat)
            verse_riff = (
                bar_i.section == "verse"
                and bar_i.lead_stem in ("drums", "melody")
                and (bar_i.drum_energy >= 0.45 or bar_i.energy >= 0.62)
            )
            if (bar_i.section not in ("drop", "buildup") and not verse_riff) or sustain_hold_arr[i]:
                continue
            lo = max(0, i - 3)
            hi = min(n_slots, i + 4)
            win_drive = float(np.mean(comb_stream[lo:hi]))
            odd_vals = [float(self_trans_arr[j]) for j in range(lo, hi) if (j % 2) == 1]
            even_vals = [float(audio_peak_arr[j]) for j in range(lo, hi) if (j % 2) == 0]
            odd_hot = sum(1 for v in odd_vals if v >= odd_thresh)
            odd_mean = float(np.mean(odd_vals)) if odd_vals else 0.0
            even_mean = float(np.mean(even_vals)) if even_vals else 0.0
            req_odd_ratio = max(0.27 - 0.04 * s_delta, even_mean * 0.48)
            odd_really_active = (odd_hot >= req_odd_hot) and (odd_mean >= req_odd_ratio)

            if odd_really_active and (
                (win_drive >= req_win_drive and (bar_i.drum_energy >= 0.40 or bar_i.energy >= 0.65))
                or int(np.sum(roll_active[lo:hi])) >= req_roll
            ):
                raw_stream[i] = True

        # Require coherent run >= 3 slots so isolated single-beat accents don't trigger stream spam
        for i in range(n_slots):
            if raw_stream[i]:
                lo_c = max(0, i - 2)
                hi_c = min(n_slots, i + 3)
                if int(np.sum(raw_stream[lo_c:hi_c])) >= 3:
                    stream_zone_mask[i] = True
    min_lead_beat = 0.90 / beat_dur
    start_bar = 0
    end_bar = max(start_bar + 1, int((analysis.total_beats - 1.5) // 4.0))

    # Calibrate hit thresholds around section character & difficulty preset
    base_thresh = (0.38 if cfg.name == "Hard" else (0.35 if cfg.name == "Expert" else 0.30)) - 0.14 * d_delta
    sec_thresh_adj = {
        "intro": +0.12,
        "quiet": +0.10,
        "verse": +0.02,
        "buildup": +0.00,
        "drop": -0.06,
    }
    diff_scale = 0.96 if cfg.name == "Hard" else (1.0 if cfg.name == "Expert" else 1.10)
    # Slow-tempo tracks (<105 BPM) allow 1/16 subdivisions cleanly on Expert/Ex+, while Hard keeps 1/8 groove (1/16 only on big fills)
    eff_allow_16 = cfg.allow_sixteenths or (slot_sec >= 0.145)
    hard_slow_fills_only = (cfg.name == "Hard") and (not cfg.allow_sixteenths) and (slot_sec >= 0.145)
    eff_min_gap = (0.25 if slot_sec >= 0.145 else cfg.min_gap_beats) - 1e-3
    eff_same_hand_gap = (min(cfg.min_same_hand_gap, 0.25) if (slot_sec >= 0.145 and cfg.name != "Hard") else cfg.min_same_hand_gap)
    base_stream_cap = cfg.max_nps if cfg.name == "Hard" else (8.4 if cfg.name == "Expert" else 14.5)
    if is_default_pacing:
        max_bar_notes = max(4, min(28, int(round(cfg.max_nps * 4.0 * beat_dur))))
        max_stream_bar_notes = max(max_bar_notes, min(16 if eff_allow_16 else 8, int(round(base_stream_cap * 4.0 * beat_dur))))
    else:
        eff_max_nps = cfg.max_nps * dens
        max_bar_notes = max(2, min(32, int(round(eff_max_nps * 4.0 * beat_dur))))
        eff_stream_cap = base_stream_cap * strm * (1.0 + 0.35 * d_delta)
        stream_ceil = min(22, int(round(16 * max(1.0, strm)))) if eff_allow_16 else min(12, int(round(8 * max(1.0, strm))))
        raw_stream_bar = max(2, min(stream_ceil, int(round(eff_stream_cap * 4.0 * beat_dur))))
        max_stream_bar_notes = max(max_bar_notes, raw_stream_bar) if strm >= 1.0 else raw_stream_bar

    step32_sec = beat_dur * 0.125
    allow_burst32 = (
        cfg.allow_sixteenths
        and step32_sec >= 0.052
        and (
            (cfg.name == "ExpertPlus" and strm >= 0.70)
            or (
                cfg.name == "Expert"
                and ((strm >= 1.15 and step32_sec >= 0.062) or (strm >= 0.90 and step32_sec >= 0.067))
            )
        )
    )
    burst32_min_gap_b = (5.0 if cfg.name == "ExpertPlus" else 7.5) / max(0.75, min(1.5, strm))
    burst32_min_gap_s = (2.0 if cfg.name == "ExpertPlus" else 3.5) / max(0.75, min(1.5, strm))
    last_burst32_end_b = -100.0

    raw_candidates: List[Tuple[float, int, float, float, bool, bool, bool]] = []
    # Tuple: (beat, slot_idx, score, audio_peak, in_triplet, is_drop_start, in_burst32)

    for bi in range(start_bar, end_bar):
        b_start = bi * 4.0
        bar = _bar_for_beat(analysis.bars, b_start)
        prev_bar = analysis.bars[bi - 1] if bi > 0 else bar
        is_drop_entry = bar.section == "drop" and prev_bar.section != "drop"

        tri_list = analysis.triplet_hits.get(bi, []) if cfg.allow_triplets else []
        tri_set = set(round(t, 3) for t in tri_list)
        six_list = (
            getattr(analysis, "six_triplet_hits", {}).get(bi, [])
            if (cfg.allow_triplets and (beat_dur / 6.0) >= 0.068 and (cfg.name == "ExpertPlus" or (cfg.name == "Expert" and strm >= 1.15)))
            else []
        )
        sec_adj = sec_thresh_adj.get(bar.section, 0.0)
        if bar.section in ("intro", "quiet") and bar.drum_energy >= 0.36:
            sec_adj = min(sec_adj, 0.02)
        thresh = base_thresh + sec_adj
        bar_cands: List[Tuple[float, int, float, float, bool, bool, bool]] = []

        # Beat-by-beat hybrid scheduling: mix crisp 1/3 and fast 1/6 triplet fills inside 1/16 4/4 bars
        s0 = bi * 16
        for q in range(4):
            q_start = b_start + q
            q_has_six_tri = any(abs(q_start - sb) < 0.05 for sb in six_list)
            q_has_tri = any(q_start <= tb < q_start + 1.0 for tb in tri_list)
            if q_has_six_tri:
                for sk in range(6):
                    b = _round_beat(q_start + sk / 6.0)
                    if b < min_lead_beat or b >= analysis.total_beats - 1.5:
                        continue
                    si = min(n_slots - 1, max(0, int(round(b * 4.0))))
                    local_pk = max(0.38, float(np.max(audio_peak_arr[max(0, si - 1) : min(n_slots, si + 2)])))
                    sc = max(thresh + 0.12, float(p_hit[si]) + 0.18 * float(drum_burst_arr[si]) + 0.14)
                    bar_cands.append((b, si, sc, local_pk, sk != 0, is_drop_entry and q == 0 and sk == 0, False))
            elif q_has_tri:
                for k in range(3):
                    b = _round_beat(q_start + k / 3.0)
                    if b < min_lead_beat or b >= analysis.total_beats - 1.5:
                        continue
                    si = min(n_slots - 1, max(0, int(round(b * 4.0))))
                    local_pk = float(np.max(audio_peak_arr[max(0, si - 1) : min(n_slots, si + 2)]))
                    on_tri_peak = (b in tri_set) or (k == 0)
                    sc = float(p_hit[si]) + 0.12 * float(drum_burst_arr[si]) + (0.12 if k == 0 else (0.14 if b in tri_set else -0.05))
                    if not on_tri_peak and sc < thresh + 0.12:
                        continue
                    if local_pk < 0.20 or sustain_hold_arr[si]:
                        continue
                    if sc >= thresh - 0.04 or b in tri_set:
                        bar_cands.append((b, si, sc, local_pk, k != 0, is_drop_entry and q == 0 and k == 0, False))
            else:
                for sub_q in range(4):
                    si = s0 + q * 4 + sub_q
                    if si >= n_slots:
                        break
                    slot = analysis.slots[si]
                    b = _round_beat(slot.beat)
                    if b < min_lead_beat or b >= analysis.total_beats - 1.5:
                        continue
                    sub = si - s0
                    is_16th = (sub % 2) == 1
                    is_onbeat = (sub % 4) == 0
                    is_offbeat = (sub % 4) == 2

                    if is_16th and (not eff_allow_16 or (hard_slow_fills_only and drum_burst_arr[si] < 0.56)):
                        continue

                    # Pre-drop breath: leave crisp silence in last 1.25 beats unless genuine turnaround snare fill
                    if getattr(bar, "pre_drop_pause", False) and (b - b_start) >= 2.75:
                        if not (abs(b - b_start - 3.5) < 0.05 and max(slot.snare, getattr(slot, "drum_burst", 0.0)) > 0.72):
                            continue

                    # Drop beat-0 entry always lands unless audio is silent
                    if is_drop_entry and sub == 0 and audio_peak_arr[si] >= 0.16:
                        bar_cands.append((b, si, max(0.95, float(p_hit[si])), float(audio_peak_arr[si]), False, True, False))
                        continue

                    is_stream_slot = bool(stream_zone_mask[si])
                    is_roll_slot = bool(is_stream_slot or drum_roll_mask[si] or (bar.has_fill and sub >= 8 and self_trans_arr[si] >= 0.36))
                    local_pk = float(np.max(audio_peak_arr[max(0, si - 1) : min(n_slots, si + 2)]))
                    self_tr = float(self_trans_arr[si])
                    # Odd 16ths must pass direct on-slot attack checks rather than borrowing neighbor 8th-note peaks
                    if is_16th:
                        nbr_tr = max(
                            float(self_trans_arr[si - 1]) if si > 0 else 0.0,
                            float(self_trans_arr[si + 1]) if si + 1 < n_slots else 0.0,
                        )
                        cont_stream = is_stream_slot and (si > 0 and stream_zone_mask[si - 1]) and (si + 1 < n_slots and stream_zone_mask[si + 1])
                        base_16_min = 0.17 if (cont_stream and ultra_fast_16th) else (0.18 if cont_stream else (0.22 if ultra_fast_16th else 0.24))
                        min_self_16 = base_16_min if is_stream_slot else ((0.24 if ultra_fast_16th else 0.25) if is_roll_slot else 0.29)
                        if self_tr < min_self_16 or sustain_hold_arr[si]:
                            continue
                        if not is_stream_slot and not is_roll_slot and slot_sec < 0.145:
                            if self_tr < max(0.30, 0.68 * nbr_tr):
                                continue
                    else:
                        min_req_pk = 0.18 if is_stream_slot else (0.19 if (bar.section == "drop" or is_roll_slot) else 0.22)
                        if local_pk < min_req_pk or sustain_hold_arr[si]:
                            continue

                    strict_fast_16th = is_16th and (slot_sec < 0.145) and not is_roll_slot

                    # Buildup tension shaping: steadier first half unless active drum roll, snappier fill in back half
                    if bar.section == "buildup" and sub < 8 and strict_fast_16th:
                        continue

                    metric_bonus = 0.08 if is_onbeat else (0.04 if is_offbeat else (-0.06 if strict_fast_16th else 0.04))
                    roll_bonus = (0.14 * strm * self_tr) if is_roll_slot else 0.0
                    stream_bonus = (0.12 * strm) if (is_stream_slot and slot.energy >= 0.50) else 0.0
                    fill_bonus = 0.10 if (bar.has_fill and sub >= 8 and max(slot.snare, drum_burst_arr[si]) > 0.42) else 0.0
                    sc = float(p_hit[si]) * diff_scale + metric_bonus + roll_bonus + stream_bonus + fill_bonus

                    # Sharper prominence check on isolated non-roll, non-stream 16ths
                    if strict_fast_16th:
                        nbr_hi = max(
                            float(p_hit[si - 1]) if si > 0 else 0.0,
                            float(p_hit[si + 1]) if si + 1 < n_slots else 0.0,
                        )
                        if sc < thresh + 0.12 or nbr_hi > sc + 0.10:
                            continue

                    # Fade-out / deep-silence gate: skip weak ghost transients when overall RMS is near zero
                    if slot.energy < 0.048 and not (is_drop_entry and sub == 0):
                        continue
                    if bar.section in ("intro", "quiet") and bar.drum_energy < 0.16 and slot.energy < 0.085:
                        continue

                    eff_thresh = thresh - ((0.09 + 0.08 * s_delta) if is_stream_slot else ((0.05 + 0.05 * s_delta) if is_roll_slot else 0.0))
                    if sc >= eff_thresh or slot.is_accent or (is_roll_slot and self_tr >= 0.45):
                        bar_cands.append((b, si, sc, max(self_tr, local_pk) if not is_16th else self_tr, False, False, False))

        # Overlay short verified 1/32-note (0.125-beat) burst spikes with cooldown so they hit like punchy jumps
        bar_burst32_extra = 0
        b32_list = getattr(analysis, "burst32_hits", {}).get(bi, []) if allow_burst32 else []
        if b32_list:
            for b0_32, raw_len32 in b32_list:
                len32 = raw_len32 if cfg.name == "ExpertPlus" else min(raw_len32, 5)
                b1_32 = _round_beat(b0_32 + (len32 - 1) * 0.125)
                if b0_32 < min_lead_beat or b1_32 >= analysis.total_beats - 1.5:
                    continue
                gap_b = b0_32 - last_burst32_end_b
                if gap_b < burst32_min_gap_b or (gap_b * beat_dur) < burst32_min_gap_s:
                    continue
                # Avoid overwriting a drop beat-0 anchor if it isn't part of the burst
                bar_cands = [
                    it for it in bar_cands
                    if not (b0_32 - 0.10 <= it[0] <= b1_32 + 0.10 and not it[5])
                ]
                for bk_i in range(len32):
                    bk = _round_beat(b0_32 + bk_i * 0.125)
                    if bk < min_lead_beat or bk >= analysis.total_beats - 1.5:
                        continue
                    si_b = min(n_slots - 1, max(0, int(round(bk * 4.0))))
                    local_pk = max(0.42, float(np.max(audio_peak_arr[max(0, si_b - 1) : min(n_slots, si_b + 2)])))
                    sc_b = max(thresh + 0.16, float(p_hit[si_b]) + 0.22 * float(drum_burst_arr[si_b]) + 0.16)
                    is_drp = is_drop_entry and bk_i == 0 and abs(b0_32 - b_start) < 0.02
                    bar_cands.append((bk, si_b, sc_b, local_pk, False, is_drp, True))
                bar_cands.sort(key=lambda t: t[0])
                bar_burst32_extra = max(bar_burst32_extra, len32 - 1)
                last_burst32_end_b = b1_32
                break

        # Calm quiet breath fallback ONLY when bar truly lacks drum/melody transients
        quiet_cap = (2 if (bar.drum_energy < 0.16 and bar.energy < 0.22) else 3) if dens < 1.25 else 4
        active_trans = sum(1 for t in bar_cands if t[3] >= 0.42)
        if bar.section in ("intro", "quiet") and len(bar_cands) > quiet_cap and (active_trans <= quiet_cap or bar.drum_energy < 0.18):
            bar_cands.sort(key=lambda t: t[2], reverse=True)
            bar_cands = sorted(bar_cands[:quiet_cap], key=lambda t: t[0])

        # Prevent long dead gaps in active sections AND audible mid-song quiet guitar/vocal bridges
        if bar.section in ("verse", "buildup", "drop") and bar.energy >= 0.30:
            min_active = 3 if bar.energy >= 0.45 else 2
            if len(bar_cands) < min_active:
                existing_b = {round(t[0], 2) for t in bar_cands}
                q_backs: List[Tuple[float, int, float, float, bool, bool, bool]] = []
                for q in range(4):
                    si_q = s0 + q * 4
                    if si_q >= n_slots:
                        continue
                    sl_q = analysis.slots[si_q]
                    bq = _round_beat(sl_q.beat)
                    if bq < min_lead_beat or bq >= analysis.total_beats - 1.5 or round(bq, 2) in existing_b:
                        continue
                    if getattr(bar, "pre_drop_pause", False) and (bq - b_start) >= 2.75:
                        continue
                    pk_q = max(float(audio_peak_arr[si_q]), sl_q.energy * 0.55)
                    if pk_q >= 0.14:
                        q_backs.append((bq, si_q, float(p_hit[si_q]) + 0.1 * pk_q, pk_q, False, False, False))
                q_backs.sort(key=lambda t: t[2], reverse=True)
                need_n = min_active - len(bar_cands)
                bar_cands.extend(q_backs[:need_n])
                bar_cands.sort(key=lambda t: t[0])
        elif bar.section == "quiet" and bar.energy >= 0.18 and b_start >= min_lead_beat + 12.0 and bi < end_bar - 2:
            min_q_active = 2 if bar.energy >= 0.22 else 1
            if len(bar_cands) < min_q_active:
                existing_b = {round(t[0], 2) for t in bar_cands}
                q_backs = []
                for q in range(4):
                    si_q = s0 + q * 4
                    if si_q >= n_slots:
                        continue
                    sl_q = analysis.slots[si_q]
                    bq = _round_beat(sl_q.beat)
                    if bq < min_lead_beat or bq >= analysis.total_beats - 1.5 or round(bq, 2) in existing_b:
                        continue
                    pk_q = max(float(audio_peak_arr[si_q]), sl_q.energy * 0.55)
                    if sl_q.energy >= 0.14 and pk_q >= 0.12:
                        q_backs.append((bq, si_q, float(p_hit[si_q]) + 0.1 * pk_q + (0.08 if q in (0, 2) else 0.0), pk_q, False, False, False))
                q_backs.sort(key=lambda t: t[2], reverse=True)
                need_n = min_q_active - len(bar_cands)
                bar_cands.extend(q_backs[:need_n])
                bar_cands.sort(key=lambda t: t[0])

        # Enforce per-bar ceiling allowing full 16th-note runs inside verified sustained streams and intact 1/32 spikes
        has_stream = (
            (bar.section in ("drop", "buildup"))
            or (bar.section == "verse" and bar.lead_stem in ("drums", "melody") and bar.drum_energy >= 0.45 and bar.energy >= 0.62)
        ) and (bar.drum_energy >= 0.40 or bar.energy >= 0.65 or bar.has_fill)
        bar_cap = (max_stream_bar_notes if has_stream else (max_bar_notes + (2 if (bar.has_fill and cfg.name != "Hard") else 0))) + bar_burst32_extra
        if len(bar_cands) > bar_cap:
            bar_cands.sort(key=lambda t: (t[5], t[6], abs(t[0] - round(t[0])) < 1e-3, t[2]), reverse=True)
            bar_cands = sorted(bar_cands[:bar_cap], key=lambda t: t[0])

        raw_candidates.extend(bar_cands)

    # Enforce global min_gap resolving collisions in favor of stronger transient/score
    raw_candidates.sort(key=lambda t: t[0])
    filtered: List[Tuple[float, int, float, float, bool, bool, bool]] = []
    min_gap = eff_min_gap
    for cand in raw_candidates:
        if not filtered:
            filtered.append(cand)
            continue
        prev = filtered[-1]
        dt_c = cand[0] - prev[0]
        allow_burst32_step = (cand[6] and prev[6]) and dt_c >= 0.120 and (dt_c * beat_dur) >= 0.050
        allow_six_tri_step = (cand[4] or prev[4]) and dt_c >= 0.155 and (dt_c * beat_dur) >= 0.064
        eff_gap_cur = 0.120 if allow_burst32_step else (0.155 if allow_six_tri_step else min_gap)
        if dt_c < eff_gap_cur:
            # Keep whichever is on stronger beat/transient (protect intact 1/32 burst spikes)
            cand_prio = cand[2] + (0.15 if abs(cand[0] - round(cand[0])) < 1e-3 else 0.0) + (0.4 if cand[5] else 0.0) + (0.35 if cand[6] else 0.0)
            prev_prio = prev[2] + (0.15 if abs(prev[0] - round(prev[0])) < 1e-3 else 0.0) + (0.4 if prev[5] else 0.0) + (0.35 if prev[6] else 0.0)
            if cand_prio > prev_prio:
                filtered[-1] = cand
        else:
            filtered.append(cand)

    # Rolling 4-beat NPS guard (respects stream ceiling, verified 1/6-triplet rolls, and intact 1/32 spikes)
    rolling_ok: List[Tuple[float, int, float, float, bool, bool, bool]] = []
    for cand in filtered:
        bar_c = _bar_for_beat(analysis.bars, cand[0])
        is_stream_bar = (
            (bar_c.section in ("drop", "buildup"))
            or (bar_c.section == "verse" and bar_c.lead_stem in ("drums", "melody") and bar_c.drum_energy >= 0.45 and bar_c.energy >= 0.62)
        ) and (bar_c.drum_energy >= 0.40 or bar_c.energy >= 0.65 or bar_c.has_fill)
        win_cap = (max_stream_bar_notes if is_stream_bar else max_bar_notes) + (2 if cand[4] else 0) + (7 if cand[6] else 0)
        recent_4 = [it for it in rolling_ok if cand[0] - it[0] < 3.95]
        if len(recent_4) >= win_cap:
            # Replace weakest non-accent, non-burst inside window only if new candidate is clearly stronger
            weak_idx = min(range(len(rolling_ok) - len(recent_4), len(rolling_ok)), key=lambda idx: rolling_ok[idx][2])
            if cand[2] > rolling_ok[weak_idx][2] + 0.18 and not rolling_ok[weak_idx][5] and not rolling_ok[weak_idx][6]:
                rolling_ok.pop(weak_idx)
                rolling_ok.append(cand)
        else:
            rolling_ok.append(cand)

    # Drop orphan isolated 1/32 notes if a burst ever got clipped down to <2 adjacent 0.125-step notes
    cleaned_ok: List[Tuple[float, int, float, float, bool, bool, bool]] = []
    n_rk = len(rolling_ok)
    for idx_r, it in enumerate(rolling_ok):
        if it[6]:
            has_prev_32 = idx_r > 0 and rolling_ok[idx_r - 1][6] and (it[0] - rolling_ok[idx_r - 1][0]) <= 0.14
            has_next_32 = (idx_r + 1 < n_rk) and rolling_ok[idx_r + 1][6] and (rolling_ok[idx_r + 1][0] - it[0]) <= 0.14
            if not (has_prev_32 or has_next_32):
                continue
        cleaned_ok.append(it)
    rolling_ok = cleaned_ok

    # Convert to _MusicalEvent objects with double classification & instantaneous pitch contour
    events: List[_MusicalEvent] = []
    last_double_beat = -10.0
    consec_double_run = 0
    max_double_run = 2 if cfg.name == "Hard" else 3
    dbl_mult = max(0.55, min(1.60, 0.70 * dens + 0.30 * strm))
    base_cooldown = 1.15 if cfg.name == "Hard" else (0.78 if cfg.name == "Expert" else 0.52)
    base_double_thresh = 0.52 if cfg.name == "Hard" else (0.42 if cfg.name == "Expert" else 0.31)
    double_cooldown = base_cooldown if is_default_pacing else (base_cooldown / dbl_mult)
    double_thresh = base_double_thresh if is_default_pacing else (base_double_thresh - 0.10 * (dbl_mult - 1.0))

    n_filt = len(rolling_ok)
    bpm_changes = (
        [(float(bc["b"]), float(bc["m"])) for bc in analysis.bpm_events]
        if getattr(analysis, "bpm_events", None)
        else None
    )
    rolling_times = (
        beat_to_time_map(np.array([it[0] for it in rolling_ok], dtype=np.float64), analysis.bpm, bpm_changes, 0.0)
        if n_filt
        else np.empty(0, dtype=np.float64)
    )
    prev_pitch = float(pitch_arr[rolling_ok[0][1]]) if n_filt else 0.5
    for idx, (b, si, sc, pk, in_tri, is_drop_st, in_b32) in enumerate(rolling_ok):
        t_cur_s = float(rolling_times[idx])
        slot = analysis.slots[si]
        bar = _bar_for_beat(analysis.bars, b)
        dt_next = (rolling_ok[idx + 1][0] - b) if idx + 1 < n_filt else 2.0
        dt_prev_ev = (b - rolling_ok[idx - 1][0]) if idx > 0 else 2.0

        pitch_now = float(pitch_arr[si])
        p_delta = pitch_now - prev_pitch
        prev_pitch = 0.65 * pitch_now + 0.35 * prev_pitch

        # Do not puncture an active fast 16th stream or 1/32 burst spike with doubles
        near_b32 = (
            in_b32
            or (bool(events and events[-1].in_burst32 and (b - events[-1].beat) < 0.35))
            or (idx + 1 < n_filt and rolling_ok[idx + 1][6] and (rolling_ok[idx + 1][0] - b) < 0.35)
        )
        mid_fast_stream = near_b32 or ((dt_prev_ev <= 0.28) and (dt_next <= 0.28))

        # Double check: synchronized crash/kick OR rhythmic L+R chord chains (0.5-1.0 beat accents in drops/fills)
        strong_crash = (slot.kick > 0.50 and (slot.snare > 0.42 or slot.other > 0.48)) or slot.is_accent
        prev_was_double = bool(events and events[-1].is_double)
        dt_since_dbl_b = b - last_double_beat
        in_chord_burst = (
            prev_was_double
            and consec_double_run < max_double_run
            and dt_since_dbl_b <= 1.05
            and (bar.section in ("drop", "buildup") or getattr(bar, "has_fill", False))
            and (dt_since_dbl_b >= (0.95 if cfg.name == "Hard" else 0.48))
        )
        eff_dbl_cd = (double_cooldown * 1.35) if (consec_double_run >= max_double_run) else double_cooldown
        accent_hit = (
            is_drop_st
            or strong_crash
            or (bar.section == "drop" and (abs(b - round(b)) < 1e-3 or abs((b * 2.0) - round(b * 2.0)) < 1e-3) and pk >= 0.45)
        )

        want_double = False
        double_energy_ok = (slot.energy >= 0.14) and not (bar.section in ("intro", "quiet") and (slot.energy < 0.28 or bar.drum_energy < 0.18))
        if not mid_fast_stream and (double_energy_ok or is_drop_st):
            if in_chord_burst and accent_hit and (float(p_double[si]) >= double_thresh * 0.85 or slot.kick >= 0.52 or slot.snare >= 0.50 or is_drop_st):
                want_double = True
            elif dt_since_dbl_b >= eff_dbl_cd:
                if is_drop_st:
                    want_double = True
                elif float(p_double[si]) >= double_thresh and (strong_crash or bar.section == "drop"):
                    want_double = True
                elif bar.section == "drop" and abs(b - round(b)) < 1e-3 and slot.kick > 0.66 and slot.snare > 0.56:
                    want_double = True

        # Allow punchy rhythmic L+R -> L+R doubles (>=220ms) while avoiding jerky <240ms collisions around single-to-double turns
        if want_double and events:
            dt_prev_b = b - events[-1].beat
            dt_prev_s = t_cur_s - events[-1].time_sec if events[-1].time_sec >= 0.0 else dt_prev_b * beat_dur
            dt_next_s = (float(rolling_times[idx + 1]) - t_cur_s) if idx + 1 < n_filt else (dt_next * beat_dur)
            if prev_was_double:
                min_b_lead = 0.95 if cfg.name == "Hard" else 0.48
                min_s_lead = 0.28 if cfg.name == "Hard" else 0.22
                min_s_tail = 0.22 if cfg.name == "Hard" else 0.20
            else:
                min_b_lead = 0.24 if is_drop_st else 0.45
                min_s_lead = 0.22 if is_drop_st else 0.27
                min_s_tail = 0.20 if is_drop_st else 0.24
            if dt_prev_b < min_b_lead or dt_prev_s < min_s_lead or dt_next_s < min_s_tail:
                want_double = False

        if want_double:
            consec_double_run = (consec_double_run + 1) if prev_was_double else 1
            last_double_beat = b
        else:
            consec_double_run = 0

        role = _classify_slot_role(slot, bar, want_double)
        events.append(
            _MusicalEvent(
                beat=b,
                slot_idx=si,
                score=sc,
                audio_peak=pk,
                is_double=want_double,
                p_same_hand=float(p_same[si]),
                p_high=float(p_high[si]),
                p_outer=float(p_outer[si]),
                pitch_target=pitch_now,
                pitch_delta=p_delta,
                role=role,
                section=bar.section,
                lead_stem=bar.lead_stem,
                bar_idx=bar.bar_idx,
                motif_group_id=getattr(bar, "motif_group_id", None),
                dt_next=dt_next,
                in_triplet=in_tri,
                is_drop_start=is_drop_st,
                is_accent=slot.is_accent,
                time_sec=t_cur_s,
                chroma_novelty=float(getattr(bar, "chroma_novelty", 0.0)),
                in_burst32=in_b32,
            )
        )

    # Tag expressive phrase-level crossover windows ("side-swap weaves") on Expert / ExpertPlus
    if cfg.name in ("Expert", "ExpertPlus") and st.mobility >= 0.45 and events:
        ev_by_bar: Dict[int, List[_MusicalEvent]] = {}
        for ev in events:
            ev_by_bar.setdefault(ev.bar_idx, []).append(ev)
        for bi, b_evs in ev_by_bar.items():
            bar_p = _bar_for_beat(analysis.bars, bi * 4.0)
            if bar_p.section not in ("verse", "drop", "buildup") or len(b_evs) < 3:
                continue
            if not (bi % 4 == 2 or float(getattr(bar_p, "chroma_novelty", 0.0)) >= 0.16):
                continue
            if any(it.is_drop_start for it in b_evs):
                continue
            # Clean weave phrases across whole bar (avoid doubles, triplets, and 1/32 spikes)
            win_evs = [
                it for it in b_evs
                if 0.45 <= (it.beat - bi * 4.0) <= 3.55 and not it.is_double and not it.in_triplet and not it.in_burst32
            ]
            if len(win_evs) < 3 or len(win_evs) > 10:
                continue
            dts = [win_evs[j + 1].beat - win_evs[j].beat for j in range(len(win_evs) - 1)]
            if dts and min(dts) >= 0.30 and (min(dts) * beat_dur) >= 0.14:
                for it in win_evs:
                    it.crossover_active = True

    return events, p_arc, p_chain, p_bomb


@dataclass
class _BeamState:
    score: float
    left: HandState
    right: HandState
    last_hand: int  # 0 or 1 or -1
    same_hand_streak: int
    recent_L: Tuple[Tuple[int, int, int], ...]  # (x, y, d)
    recent_R: Tuple[Tuple[int, int, int], ...]  # (x, y, d)
    recent_hand_seq: Tuple[int, ...]
    notes: Tuple[Tuple[float, int, int, int, int], ...]
    last_quick_dbl_sec: float = -10.0


def _cand_cells_for_hand(
    color: int,
    allow_cross: bool,
    allow_mid_center: bool,
    allow_far_cross: bool = False,
) -> List[Tuple[int, int]]:
    """Return candidate (x, y) cells for given hand."""
    if allow_far_cross:
        xs = [0, 1, 2, 3]
    elif allow_cross:
        xs = [0, 1, 2] if color == 0 else [1, 2, 3]
    else:
        xs = [0, 1] if color == 0 else [2, 3]
    out: List[Tuple[int, int]] = []
    for x in xs:
        for y in (0, 1, 2):
            if not allow_mid_center and (x, y) in ((1, 1), (2, 1)):
                continue
            out.append((x, y))
    return out


def _score_single_placement(
    ev: _MusicalEvent,
    color: int,
    x: int,
    y: int,
    d: int,
    par: str,
    hand: HandState,
    other: HandState,
    recent_self: Tuple[Tuple[int, int, int], ...],
    last_hand: int,
    same_hand_streak: int,
    recent_hand_seq: Tuple[int, ...],
    motif_hint: Optional[Tuple[int, int, int, int]],  # (c, x, y, d)
    cfg: DifficultyConfig,
    flow_hand_prob: Optional[float] = None,
    flow_cell_log: Optional[np.ndarray] = None,
    flow_dir_log: Optional[np.ndarray] = None,
    style: Optional[PlaystyleSettings] = None,
    pb_hand_p: Optional[float] = None,
    pb_cell_p: Optional[float] = None,
    pb_dir_p: Optional[float] = None,
    next_ev: Optional[_MusicalEvent] = None,
) -> float:
    """Evaluate musical alignment, melodic pitch tracking, and human ergonomic flow."""
    mob = style.mobility if style is not None else 1.0
    m_delta = mob - 1.0
    dt_same = ev.beat - hand.last_beat
    dt_same_sec = ev.time_sec - hand.last_sec
    dt_other = ev.beat - other.last_beat
    sc = 0.0

    # 1. Hand alternation vs rhythmic same-hand drum accents (lock strict L-R-L-R inside rapid streams & 1/32 bursts)
    in_rapid_alt_stream = ev.in_burst32 or (abs(dt_other) <= 0.30 and ev.dt_next <= 0.30)
    if in_rapid_alt_stream and color == last_hand and dt_same < 0.34:
        return -1e6

    if last_hand == -1:
        sc += 0.12 if color == 1 else 0.08
    elif color != last_hand:
        sc += 0.85 if in_rapid_alt_stream else 0.72
        if same_hand_streak >= 2:
            sc += 0.45
    else:
        # Repeat same hand only when cooldown >= 4s and audio strongly invites it
        if same_hand_streak >= 3:
            sc -= 4.0
        elif dt_same_sec < 0.48:
            sc -= 2.25 + 0.9 * same_hand_streak
        elif ev.p_same_hand >= 0.48 and ev.role in ("DRUM_SNARE", "DRUM_KICK", "SYNTH_RIFF"):
            sc += 0.15 - 0.55 * same_hand_streak
        elif ev.section in ("intro", "quiet") and dt_same >= 0.90:
            sc += 0.05
        else:
            sc -= 1.45 + 0.7 * same_hand_streak

    # Keep overall left/right balance fair across both local window & whole map
    diff_hits = hand.hit_count - other.hit_count
    if diff_hits > 3:
        sc -= 0.16 * min(12, diff_hits - 3)
    if recent_hand_seq:
        share = sum(1 for hc in recent_hand_seq if hc == color) / float(len(recent_hand_seq))
        if share > 0.62:
            sc -= 1.35 * (share - 0.50)

    # 2. Wrist angular smoothness & kinetic flow
    if (dt_same < 0.70 or dt_same_sec < 0.70) and hand.last_dir != 8 and d != 8:
        dev = opposite_angle_deviation(hand.last_dir, d)
        if dev > 95.0:
            return -1e6
        sc += 0.45 * (1.0 - dev / 95.0)
    elif hand.last_dir != 8 and d != 8:
        dev = opposite_angle_deviation(hand.last_dir, d)
        sc += 0.25 * (1.0 - min(dev, 140.0) / 140.0)

    # Distance penalty on fast swings
    dist_sq = (x - hand.last_x) ** 2 + (y - hand.last_y) ** 2
    if dt_same < 0.35 and dist_sq > 4:
        return -1e6
    if dt_same < 0.55:
        fast_dist_pen = 0.18 if abs(m_delta) < 1e-6 else max(0.06, 0.18 * (1.0 - 0.45 * m_delta))
        sc -= fast_dist_pen * max(0, dist_sq - 1)
    else:
        # Reward expressive movement on slower melodic/phrase cuts instead of staying frozen
        if 1 <= dist_sq <= 4:
            sc += 0.35 if abs(m_delta) < 1e-6 else 0.35 * (0.45 + 0.55 * mob)
    if m_delta > 0.05 and dist_sq == 0:
        sc -= 0.24 * m_delta

    # Natural lane comfort vs tasteful crossovers & phrase-level side-swap weaves
    is_ex_plus = (cfg.name == "ExpertPlus")
    is_home = (color == 0 and x <= 1) or (color == 1 and x >= 2)
    if not ev.is_double and abs(dt_other) < 0.28 and x == other.last_x:
        return -1e6
    if ev.in_burst32:
        if not is_home:
            return -1e6
        if dist_sq > 2:
            sc -= 1.25 * (dist_sq - 1)
        elif dist_sq <= 1:
            sc += 0.30
    phrase_cross = bool(getattr(ev, "crossover_active", False)) and mob >= 0.45 and not ev.is_double and not ev.in_burst32
    if phrase_cross and is_home:
        base_home = (-0.18 if is_ex_plus else -0.14) * min(1.4, mob) if (x in (0, 3)) else 0.0
        sc += base_home
    elif is_home:
        # Calibrated to real CustomLevels: natural lane flow without gluing Red to 0/1 or Blue to 2/3
        base_home = 0.08 if is_ex_plus else (0.22 if cfg.name == "Expert" else 0.24)
        if abs(m_delta) >= 1e-6:
            base_home += 0.45 * max(0.0, -m_delta) - (0.12 if not is_ex_plus else 0.06) * max(0.0, m_delta)
        # Gentle anti-camping nudge if hand lingered on outer home edge twice in a row
        if not ev.in_burst32 and len(recent_self) >= 2:
            edge_x = 0 if color == 0 else 3
            if recent_self[-1][0] == edge_x and recent_self[-2][0] == edge_x and x == edge_x:
                base_home -= 0.22
        sc += base_home
    else:
        cross_dist = (x - 1) if color == 0 else (2 - x)  # 1 = inner cross lane, 2 = far opposite edge
        allow_hard_cross = (mob >= 0.55 and cross_dist == 1 and abs(dt_other) >= 0.68 and ev.dt_next >= 0.45)
        if ev.section in ("intro", "quiet") and ev.role == "QUIET_ACCENT" and mob < 1.35:
            return -1e6
        if cfg.name == "Hard" and not allow_hard_cross:
            return -1e6
        if cfg.name == "Hard":
            sc += (0.02 + 0.14 * max(0.0, m_delta))
        elif not is_ex_plus:
            # Expert (~18-22% cross-lane, ~1-3% far-cross matching real CustomLevels)
            if cross_dist == 1:
                min_o = 0.28 if phrase_cross else 0.38
                min_n = 0.20 if phrase_cross else 0.24
                if abs(dt_other) < min_o or ev.dt_next < min_n:
                    return -1e6
                if abs(dt_other) < 0.30 and x == other.last_x:
                    return -1e6
                if abs(dt_other) < 0.42 and (x, y) == (other.last_x, other.last_y):
                    return -1e6
                c_mul = 1.0 if abs(m_delta) < 1e-6 else max(0.35, mob)
                if phrase_cross:
                    sc += 0.36 * min(1.4, c_mul)
                else:
                    base_cross = 0.02 if ev.role in ("VOCAL_MELODY", "SYNTH_RIFF", "DRUM_SNARE") else -0.18
                    sc += base_cross * c_mul
            else:
                if mob < 0.60 or dt_same < 0.90 or abs(dt_other) < 0.85 or ev.dt_next < 0.60:
                    return -1e6
                if abs(dt_other) < 0.95 and other.last_x == x:
                    return -1e6
                sc += -0.08 + 0.18 * max(0.0, m_delta)
        else:
            # ExpertPlus (~24-28% cross-lane including 1/16 center swaps, ~4-8% far-cross matching real CustomLevels)
            if cross_dist == 1:
                min_o = 0.22
                min_n = 0.18
                if abs(dt_other) < min_o or ev.dt_next < min_n:
                    return -1e6
                if abs(dt_other) < 0.30 and x == other.last_x:
                    return -1e6
                if abs(dt_other) < 0.34 and (x, y) == (other.last_x, other.last_y):
                    return -1e6
                c_mul = 1.0 if abs(m_delta) < 1e-6 else mob
                if abs(dt_other) < 0.30:
                    # Fast 1/16 stream: natural occasional center-swap weave (~22% like humans)
                    sc += (-0.08 if phrase_cross else -0.18) * (1.0 if abs(m_delta) < 1e-6 else max(0.35, 2.0 - mob if mob < 1.0 else mob))
                else:
                    sc += ((0.38 if phrase_cross else (0.10 if ev.role in ("VOCAL_MELODY", "SYNTH_RIFF", "DRUM_SNARE", "QUIET_ACCENT") else -0.04)) * c_mul)
                if (color == 0 and hand.last_x == 1) or (color == 1 and hand.last_x == 2):
                    sc += 0.12 * c_mul
                dx_in = x - hand.last_x
                if (color == 0 and dx_in > 0 and d in (3, 5, 7)) or (color == 1 and dx_in < 0 and d in (2, 4, 6)):
                    sc += 0.14 * c_mul
            else:
                # Far-side reach (x=3 for Red, x=0 for Blue): expressive wide swings matching humans
                min_s = 0.42 if phrase_cross else 0.48
                min_o = 0.38 if phrase_cross else 0.46
                min_n = 0.28 if phrase_cross else 0.32
                if dt_same < min_s or abs(dt_other) < min_o or ev.dt_next < min_n:
                    return -1e6
                if abs(dt_other) < 0.62 and other.last_x == x:
                    return -1e6
                c_mul = 1.0 if abs(m_delta) < 1e-6 else max(0.35, mob)
                if phrase_cross:
                    sc += 0.26 * min(1.4, c_mul)
                elif abs(dt_other) >= 0.72:
                    sc += 0.18 * min(1.4, c_mul)
                else:
                    sc += -0.22 * (1.0 if abs(m_delta) < 1e-6 else max(0.35, 1.0 - 0.4 * m_delta))

    # Parity height ergonomics (reward reaching top row y=2 on backhands so arms use full vertical space)
    if par == FOREHAND:
        sc += 0.32 if y == 0 else (0.16 if y == 1 else -0.60)
    else:
        sc += 0.48 if y == 2 else (0.20 if y == 1 else -0.55)
        if y == 2 and hand.last_y < 2 and dt_same >= 0.40:
            sc += 0.24

    # 3. Direct Music-to-Geometry Alignment (Pitch height, Contour, Stems, Outer accent)
    is_melodic = ev.role in ("VOCAL_MELODY", "SYNTH_RIFF") or ev.lead_stem in ("vocals", "melody")
    ideal_y_cont = 0.70 * ev.pitch_target + 0.30 * ev.p_high
    if ev.role == "DRUM_KICK":
        kick_y2 = 0.0 if par == BACKHAND else -0.25
        sc += 0.45 if y == 0 else (0.18 if y == 1 else kick_y2)
        if d in (1, 6, 7):
            sc += 0.22
    elif ev.role == "DRUM_SNARE":
        if d in _DIAGONAL_DIRS or d in _HORIZONTAL_DIRS:
            sc += 0.46
        if ev.p_outer > 0.45 and x in (0, 3):
            sc += 0.38
    elif is_melodic:
        if ideal_y_cont >= 0.56:
            sc += 0.95 if y == 2 else (0.35 if y == 1 else -0.45)
        elif ideal_y_cont <= 0.36:
            sc += 0.85 if y == 0 else (0.28 if y == 1 else -0.35)
        else:
            # Midrange phrases follow natural hand parity across rows (y=2 on up-swings, y=0/1 on down-swings)
            if par == BACKHAND:
                sc += 0.58 if y == 2 else (0.42 if y == 1 else -0.15)
            else:
                sc += 0.55 if y == 0 else (0.36 if y == 1 else -0.20)

        # Pitch direction change -> move vertically & swing accordingly!
        if ev.pitch_delta > 0.06:
            if y > hand.last_y:
                sc += 0.65
            if d in (0, 4, 5):
                sc += 0.35
        elif ev.pitch_delta < -0.06:
            if y < hand.last_y:
                sc += 0.65
            if d in (1, 6, 7):
                sc += 0.35

    # Outer lane shaping vs wave-sculpted rapid-roll stream ergonomics
    is_rapid_roll = (dt_same < 0.36 or ev.dt_next < 0.28)
    if is_rapid_roll:
        if x in (1, 2) and mob <= 1.15:
            sc += 0.22
        if dist_sq <= 2:
            sc += 0.20 if abs(m_delta) < 1e-6 else 0.20 * max(0.35, 1.0 - 0.55 * max(0.0, m_delta))
        # Sinusoidal wave across center-inclusive columns (0<->1<->2 for Red, 3<->2<->1 for Blue) inside streams
        wave_s = math.sin(ev.beat * math.pi * 0.5 + (0.0 if color == 0 else 0.75))
        if abs(x - hand.last_x) == 1 and dist_sq in (1, 2):
            sc += 0.26
        if color == 0:
            if (wave_s >= 0.45 and x == 2 and is_ex_plus) or (-0.35 <= wave_s < 0.45 and x == 1) or (wave_s < -0.35 and x == 0):
                sc += 0.16
        else:
            if (wave_s >= 0.45 and x == 1 and is_ex_plus) or (-0.35 <= wave_s < 0.45 and x == 2) or (wave_s < -0.35 and x == 3):
                sc += 0.16
        if len(recent_self) >= 1 and (x, y) != (recent_self[-1][0], recent_self[-1][1]):
            sc += 0.14
    elif ev.section == "drop" or ev.is_accent or ev.p_outer >= 0.52:
        if x in (0, 3):
            sc += 0.35 * (0.5 + ev.p_outer)

    # Balanced mix: classic Up/Down (0,1) ~45%, motion-matched diagonals (4..7) ~42%, side flicks (2,3) ~10-13%
    dx = x - hand.last_x
    dy = y - hand.last_y
    if d in (0, 1):
        sc += 0.12 + (0.06 if abs(dy) >= 1 else 0.0)
        if m_delta < -0.05:
            sc += 0.25 * (-m_delta)
        if not is_rapid_roll and len(recent_self) >= 1 and recent_self[-1][2] in (0, 1):
            sc -= 0.20 if x == hand.last_x else 0.12
    elif d in _DIAGONAL_DIRS:
        sc += 0.24 + max(0.0, 0.18 * m_delta)
        # Reward natural wrist slant matching lateral travel
        if (dx < 0 and d in (4, 6)) or (dx > 0 and d in (5, 7)):
            sc += 0.22 * (1.0 if abs(m_delta) < 1e-6 else max(0.4, mob))
    elif d in _HORIZONTAL_DIRS and not is_rapid_roll:
        side_bonus = 0.52 if abs(dx) >= 1 else 0.38
        if hand.last_dir in _HORIZONTAL_DIRS:
            side_bonus -= 0.28  # prevent awkward side-to-side spam while welcoming crisp side accents
        sc += side_bonus + max(0.0, 0.16 * m_delta)

    # 4. Anti-Mechanical Conveyor Penalties (stops x=0 / x=3 camping while letting rapid streams flow smoothly!)
    if abs(m_delta) < 1e-6:
        div_mult = 0.25 if (dt_same < 0.55 and ev.dt_next <= 0.32) else (0.45 if is_rapid_roll else 1.0)
    else:
        rep_scale = max(0.45, 1.0 + 0.75 * m_delta)
        if dt_same < 0.55 and ev.dt_next <= 0.32:
            div_mult = min(1.20, max(0.15, 0.25 + 0.55 * max(0.0, m_delta))) * rep_scale
        elif is_rapid_roll:
            div_mult = min(1.25, max(0.25, 0.45 + 0.40 * max(0.0, m_delta))) * rep_scale
        else:
            div_mult = 1.0 * rep_scale
    if recent_self:
        if (x, y) == (recent_self[-1][0], recent_self[-1][1]):
            sc -= 1.35 * div_mult
        if len(recent_self) >= 2 and recent_self[-1][0] == x and recent_self[-2][0] == x:
            sc -= 1.65 * div_mult  # 3 in a row on same column
        if len(recent_self) >= 3 and sum(1 for rx, _, _ in recent_self[-3:] if rx == x) == 3:
            sc -= 2.10 * div_mult
        # Penalize repeating identical (x, y, d) cycle from 2 steps ago
        if len(recent_self) >= 2 and (x, y, d) == recent_self[-2]:
            sc -= 1.10 * div_mult

    # Light outer mid-row (0, 1) / (3, 1) breathing option while keeping center (1, 1) / (2, 1) off limits
    if (x, y) in ((0, 1), (3, 1)) and dt_same >= 0.45:
        sc += 0.06

    # 5. Returning chorus SSM leitmotif consistency + harmonic chord inflection
    if motif_hint is not None:
        hc, hx, hy, hd = motif_hint
        if hc == color:
            sc += 0.35
            if (hx, hy) == (x, y):
                sc += 0.65
            if hd == d:
                sc += 0.55

    if ev.chroma_novelty >= 0.16 and hand.hit_count > 0:
        if (x, y) != (hand.last_x, hand.last_y):
            sc += 0.20 * min(1.5, ev.chroma_novelty / 0.20)
        elif d != hand.last_dir:
            sc += 0.08

    # 1-step future double lookahead: prefer poised home/forehand alignment right before big double impacts
    if next_ev is not None and next_ev.is_double and ev.dt_next <= 0.60 and not ev.is_double:
        is_home_cell = (color == 0 and x <= 1) or (color == 1 and x >= 2)
        if is_home_cell:
            sc += 0.16
        if par == BACKHAND:
            sc += 0.14  # ready for natural FOREHAND downswing on upcoming double

    # 6. Human 4-beat Phrase Bank soft prior (patterns from Expert/Ex+ mappers, filtered safe)
    if pb_cell_p is not None and pb_dir_p is not None:
        if pb_cell_p > 0.01 or pb_dir_p > 0.01:
            sc += 0.58 * float(pb_cell_p) + 0.48 * float(pb_dir_p)
        if pb_hand_p is not None and not ev.is_double:
            sc += 0.32 * (float(pb_hand_p) - 0.5)

    # 7. Bidirectional MaskGIT Multi-Hand neural prior (ergonomics-masked & anchor-conditioned)
    if flow_cell_log is not None and flow_dir_log is not None:
        c_idx = x * 3 + y
        c_rel = max(-3.5, float(flow_cell_log[c_idx]) - float(np.max(flow_cell_log)))
        d_rel = max(-3.5, float(flow_dir_log[d]) - float(np.max(flow_dir_log)))
        sc += 0.58 * c_rel + 0.48 * d_rel
        if flow_hand_prob is not None and not ev.is_double:
            sc += 0.65 * (flow_hand_prob - 0.5)

    return sc


def _build_phrase_priors(
    analysis: AnalysisResult,
    events: List[_MusicalEvent],
    cfg: DifficultyConfig,
    mob: float,
    phrase_bank: Optional[IndexedPhraseBank],
) -> List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Build per-event human phrase priors from IndexedPhraseBank (with chorus motif caching)."""
    n_ev = len(events)
    out: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [None] * n_ev
    if phrase_bank is None or not events:
        return out

    allow_cross = (cfg.name in ("Expert", "ExpertPlus") and mob >= 0.30) or (mob >= 1.45)
    by_bar: Dict[int, List[int]] = {}
    for idx, ev in enumerate(events):
        by_bar.setdefault(ev.bar_idx, []).append(idx)

    motif_cache: Dict[int, Dict[str, np.ndarray]] = {}
    bar_lookup = {b.bar_idx: b for b in analysis.bars}

    for bi, ev_idxs in by_bar.items():
        bar = bar_lookup.get(bi)
        if bar is None:
            continue
        mgid = getattr(bar, "motif_group_id", None)
        res: Optional[Dict[str, np.ndarray]] = motif_cache.get(mgid) if mgid is not None else None
        if res is None:
            r_vec = np.zeros(16, dtype=np.float32)
            t_vec = np.zeros(12, dtype=np.float32)
            dbl_cnt = 0
            tri_cnt = 0
            for idx in ev_idxs:
                ev = events[idx]
                rel_b = ev.beat - bi * 4.0
                s_idx = min(15, max(0, int(round(rel_b * 4.0))))
                t_idx = min(11, max(0, int(round(rel_b * 3.0))))
                w = 1.25 if ev.is_double else 0.75
                r_vec[s_idx] = min(1.5, r_vec[s_idx] + w)
                t_vec[t_idx] = min(1.5, t_vec[t_idx] + w)
                if ev.is_double:
                    dbl_cnt += 1
                if ev.in_triplet:
                    tri_cnt += 1
            dbl_frac = dbl_cnt / float(max(1, len(ev_idxs)))
            res = phrase_bank.query_bar_priors(
                difficulty=cfg.name,
                rhythm_vec=r_vec,
                energy=bar.energy,
                double_frac=dbl_frac,
                pitch_contour=bar.melody_contour,
                is_triplet=(tri_cnt >= 2),
                triplet_vec=t_vec if tri_cnt >= 2 else None,
                allow_cross=allow_cross,
                top_k=8,
            )
            if res is not None and mgid is not None:
                motif_cache[mgid] = res
        if res is None:
            continue

        for idx in ev_idxs:
            ev = events[idx]
            s_idx = min(15, max(0, int(round((ev.beat - bi * 4.0) * 4.0))))
            out[idx] = (
                res["hand"][s_idx],
                res["l_cell"][s_idx],
                res["l_dir"][s_idx],
                res["r_cell"][s_idx],
                res["r_dir"][s_idx],
            )
    return out


def _evaluate_chart_quality(
    events: List[_MusicalEvent],
    color_notes: List[Dict],
) -> float:
    """Compute holistic chart quality score across multiple candidate seeds."""
    if not color_notes:
        return -1e9
    n = len(color_notes)
    l_cnt = sum(1 for item in color_notes if item["c"] == 0)
    r_cnt = n - l_cnt
    hand_bal = 1.0 - abs(l_cnt - r_cnt) / float(max(1, n))

    # Cut direction diversity (entropy across 0..7) + anti-dominance guard
    dir_counts = np.zeros(8, dtype=np.float32)
    cell_set = set()
    for item in color_notes:
        d = int(item["d"])
        if 0 <= d < 8:
            dir_counts[d] += 1.0
        cell_set.add((int(item["x"]), int(item["y"]), int(item["c"])))

    d_sum = float(np.sum(dir_counts))
    if d_sum > 0:
        dp = dir_counts / d_sum
        nz = dp[dp > 0]
        dir_ent = float(-np.sum(nz * np.log(nz))) / math.log(8.0)
        max_dir_share = float(np.max(dp))
    else:
        dir_ent = 0.0
        max_dir_share = 1.0

    # Penalize consecutive identical (x, y, d) within the same hand
    last_by_hand: Dict[int, Tuple[int, int, int, float]] = {}
    repeat_cell_pen = 0
    for item in color_notes:
        c = int(item["c"])
        cur = (int(item["x"]), int(item["y"]), int(item["d"]))
        if c in last_by_hand:
            px, py, pd, _ = last_by_hand[c]
            if (px, py) == (cur[0], cur[1]):
                repeat_cell_pen += 1
        last_by_hand[c] = (cur[0], cur[1], cur[2], float(item["b"]))

    by_b: Dict[float, List[Dict]] = {}
    for item in color_notes:
        by_b.setdefault(float(item["b"]), []).append(item)
    placed_doubles = sum(1 for lst in by_b.values() if len(lst) >= 2)
    req_doubles = max(1, sum(1 for ev in events if ev.is_double))
    dbl_ratio = min(1.0, placed_doubles / float(req_doubles))

    spatial_cov = min(1.0, len(cell_set) / 16.0)
    top_row_frac = sum(1 for item in color_notes if int(item["y"]) == 2) / float(max(1, n))
    top_row_score = min(1.0, top_row_frac / 0.22)
    vert_share = (dir_counts[0] + dir_counts[1]) / float(max(1.0, d_sum))
    vert_dom_pen = max(0.0, vert_share - 0.54)
    rep_ratio = repeat_cell_pen / float(max(1, n))

    return (
        2.1 * dir_ent
        + 1.3 * spatial_cov
        + 1.1 * top_row_score
        + 1.4 * hand_bal
        + 1.2 * dbl_ratio
        - 1.8 * max(0.0, max_dir_share - 0.46)
        - 1.6 * vert_dom_pen
        - 1.6 * rep_ratio
    )


def _decode_choreography_beam(
    events: List[_MusicalEvent],
    cfg: DifficultyConfig,
    bpm: float,
    rng: random.Random,
    flow_preds: Optional[Dict[str, np.ndarray]] = None,
    style: Optional[PlaystyleSettings] = None,
    phrase_priors: Optional[List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = None,
    beam_width: int = 14,
    jitter_scale: float = 0.04,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Tuple[List[Dict], Dict[int, List[Dict]], Dict[float, List[Tuple[int, int, int]]], float]:
    """Run beam-search choreography over audio-locked events guaranteeing flow, diversity & musicality."""
    if not events:
        return [], {0: [], 1: []}, {}, 0.0

    st_cfg = style.normalized() if style is not None else PlaystyleSettings()
    mob = st_cfg.mobility
    n_events = len(events)
    max_angle = 88.0 if cfg.name == "Hard" else 95.0
    allow_cross = (cfg.name in ("Expert", "ExpertPlus") and mob >= 0.30) or (mob >= 1.45)
    eff_same_gap = min(cfg.min_same_hand_gap, 0.25) if (15.0 / max(40.0, bpm)) >= 0.145 else cfg.min_same_hand_gap

    init_left = HandState(color=0, parity=FOREHAND, last_beat=-100.0, last_x=1, last_y=0, prev_x=0, prev_y=1, last_dir=1, last_sec=-10.0)
    init_right = HandState(color=1, parity=FOREHAND, last_beat=-100.0, last_x=2, last_y=0, prev_x=3, prev_y=1, last_dir=1, last_sec=-10.0)
    beams: List[_BeamState] = [
        _BeamState(
            score=0.0,
            left=init_left,
            right=init_right,
            last_hand=-1,
            same_hand_streak=0,
            recent_L=(),
            recent_R=(),
            recent_hand_seq=(),
            notes=(),
        )
    ]

    # Motif choreography signature recorder: motif_group_id -> ordered list of placed tuples inside first bar occurrence
    motif_signatures: Dict[int, List[Tuple[int, int, int, int]]] = {}
    motif_cursor: Dict[int, int] = {}
    active_motif_bar: Dict[int, int] = {}

    prog_step = max(1, n_events // 10)
    for ev_idx, ev in enumerate(events):
        if progress_cb is not None and (ev_idx % prog_step == 0 or ev_idx + 1 == n_events):
            progress_cb(float(ev_idx + 1) / float(n_events))
        # Strictly forbid eye-level vision-blocking center cells (1,1) and (2,1)
        vision_clear = False
        mgid = ev.motif_group_id
        motif_hint: Optional[Tuple[int, int, int, int]] = None
        recording_motif = False

        if mgid is not None:
            if mgid not in active_motif_bar:
                active_motif_bar[mgid] = ev.bar_idx
                motif_signatures[mgid] = []
                recording_motif = True
            elif active_motif_bar[mgid] == ev.bar_idx:
                recording_motif = True
            else:
                # Replaying a returning chorus/verse motif separated in time
                sig_list = motif_signatures.get(mgid, [])
                if sig_list:
                    pos = motif_cursor.get(mgid, 0) % len(sig_list)
                    motif_hint = sig_list[pos]
                    motif_cursor[mgid] = motif_cursor.get(mgid, 0) + 1

        next_beams: List[_BeamState] = []
        next_ev = events[ev_idx + 1] if (ev_idx + 1) < n_events else None
        pb_ev = phrase_priors[ev_idx] if (phrase_priors is not None and ev_idx < len(phrase_priors)) else None
        pb_hand = pb_ev[0] if pb_ev is not None else None
        pb_lc = pb_ev[1] if pb_ev is not None else None
        pb_ld = pb_ev[2] if pb_ev is not None else None
        pb_rc = pb_ev[3] if pb_ev is not None else None
        pb_rd = pb_ev[4] if pb_ev is not None else None

        for st in beams:
            dt_l_sec = ev.time_sec - st.left.last_sec
            dt_r_sec = ev.time_sec - st.right.last_sec
            min_dbl_sec = min(dt_l_sec, dt_r_sec)
            dt_next_s = ev.dt_next * (60.0 / max(40.0, bpm))
            if ev.is_double:
                dt_l = ev.beat - st.left.last_beat
                dt_r = ev.beat - st.right.last_beat
                req_s = 0.20 if ev.is_drop_start else 0.24
                req_tail_s = 0.18 if ev.is_drop_start else 0.22
                if dt_l < eff_same_gap - 0.03 or dt_r < eff_same_gap - 0.03 or min_dbl_sec < req_s or dt_next_s < req_tail_s:
                    # Fallback gracefully to single hand if either arm just struck too fast
                    can_double = False
                else:
                    can_double = True
            else:
                can_double = False

            if can_double:
                l_par = st.left.next_parity(ev.beat, ev.time_sec, bpm)
                r_par = st.right.next_parity(ev.beat, ev.time_sec, bpm)
                l_dirs = list(valid_dirs_for_hand_parity(0, l_par))
                r_dirs = list(valid_dirs_for_hand_parity(1, r_par))
                # ExpertPlus allows shifted half-grid / stacked non-crossing doubles during spacious sections
                dbl_cross = (cfg.name == "ExpertPlus") and (not ev.is_drop_start) and (ev.dt_next >= 0.55)
                l_cells = _cand_cells_for_hand(0, allow_cross=dbl_cross, allow_mid_center=vision_clear)
                r_cells = _cand_cells_for_hand(1, allow_cross=dbl_cross, allow_mid_center=vision_clear)

                f_lc = flow_preds["l_cell_log"][ev_idx] if flow_preds is not None else None
                f_ld = flow_preds["l_dir_log"][ev_idx] if flow_preds is not None else None
                f_rc = flow_preds["r_cell_log"][ev_idx] if flow_preds is not None else None
                f_rd = flow_preds["r_dir_log"][ev_idx] if flow_preds is not None else None

                dt_l_sec = ev.time_sec - st.left.last_sec
                dt_r_sec = ev.time_sec - st.right.last_sec
                l_top: List[Tuple[float, int, int, int]] = []
                for x, y in l_cells:
                    for d in l_dirs:
                        if ((ev.beat - st.left.last_beat) < 0.70 or dt_l_sec < 0.70) and st.left.last_dir != 8 and opposite_angle_deviation(st.left.last_dir, d) > max_angle:
                            continue
                        s = _score_single_placement(
                            ev, 0, x, y, d, l_par, st.left, st.right,
                            st.recent_L, -1, 0, st.recent_hand_seq, None, cfg,
                            None, f_lc, f_ld, st_cfg,
                            pb_hand_p=None,
                            pb_cell_p=(float(pb_lc[x * 3 + y]) if pb_lc is not None else None),
                            pb_dir_p=(float(pb_ld[d]) if pb_ld is not None else None),
                            next_ev=next_ev,
                        )
                        if s > -1e5:
                            l_top.append((s, x, y, d))
                r_top: List[Tuple[float, int, int, int]] = []
                for x, y in r_cells:
                    for d in r_dirs:
                        if ((ev.beat - st.right.last_beat) < 0.70 or dt_r_sec < 0.70) and st.right.last_dir != 8 and opposite_angle_deviation(st.right.last_dir, d) > max_angle:
                            continue
                        s = _score_single_placement(
                            ev, 1, x, y, d, r_par, st.right, st.left,
                            st.recent_R, -1, 0, st.recent_hand_seq, None, cfg,
                            None, f_rc, f_rd, st_cfg,
                            pb_hand_p=None,
                            pb_cell_p=(float(pb_rc[x * 3 + y]) if pb_rc is not None else None),
                            pb_dir_p=(float(pb_rd[d]) if pb_rd is not None else None),
                            next_ev=next_ev,
                        )
                        if s > -1e5:
                            r_top.append((s, x, y, d))

                l_top.sort(key=lambda t: t[0], reverse=True)
                r_top.sort(key=lambda t: t[0], reverse=True)

                pair_added = 0
                for sl, lx, ly, ld in l_top[:6]:
                    for sr, rx, ry, rd in r_top[:6]:
                        if not is_safe_pair(lx, ly, ld, rx, ry, rd, allow_mid_center=vision_clear):
                            continue
                        sym_bonus = 0.20 if ly == ry else 0.0
                        if lx == 3 - rx and ly == ry and _MIRROR_DIR.get(ld) == rd:
                            sym_bonus += 0.65
                        drop_bonus = 0.55 if (ev.is_drop_start and lx in (0, 1) and rx in (2, 3)) else 0.0
                        jit = rng.uniform(-jitter_scale, jitter_scale)
                        tot_sc = st.score + 0.5 * (sl + sr) + sym_bonus + drop_bonus + jit

                        nl = HandState(0, l_par, ev.beat, lx, ly, st.left.last_x, st.left.last_y, ld, st.left.hit_count + 1, ev.time_sec)
                        nr = HandState(1, r_par, ev.beat, rx, ry, st.right.last_x, st.right.last_y, rd, st.right.hit_count + 1, ev.time_sec)
                        next_beams.append(
                            _BeamState(
                                score=tot_sc,
                                left=nl,
                                right=nr,
                                last_hand=-1,
                                same_hand_streak=0,
                                recent_L=(st.recent_L + ((lx, ly, ld),))[-5:],
                                recent_R=(st.recent_R + ((rx, ry, rd),))[-5:],
                                recent_hand_seq=(st.recent_hand_seq + (0, 1))[-8:],
                                notes=st.notes + ((ev.beat, lx, ly, 0, ld), (ev.beat, rx, ry, 1, rd)),
                                last_quick_dbl_sec=st.last_quick_dbl_sec,
                            )
                        )
                        pair_added += 1
                if pair_added > 0:
                    continue

            # Single-note choice across Left (0) and Right (1)
            single_candidates_for_st: List[_BeamState] = []
            for allow_relaxed_double in (False, True):
                if allow_relaxed_double and single_candidates_for_st:
                    break
                for c in (0, 1):
                    hand = st.left if c == 0 else st.right
                    other = st.right if c == 0 else st.left
                    dt_same = ev.beat - hand.last_beat
                    dt_same_sec = ev.time_sec - hand.last_sec
                    eff_same_gap_ev = min(eff_same_gap, 0.25) if ev.in_burst32 else eff_same_gap
                    if dt_same < eff_same_gap_ev - 0.03:
                        continue

                    # Keep strict 4s cooldown + <0.18s ban strictly for quick one-handed doubles (c == st.last_hand),
                    # while forbidding sub-200ms snap right out of a two-handed L+R chord without blocking normal follow-ups
                    is_quick_one_hand_double = (c == st.last_hand and dt_same_sec < 0.46)
                    if st.last_hand == -1 and dt_same_sec < 0.20 and not allow_relaxed_double:
                        continue
                    if is_quick_one_hand_double:
                        if dt_same_sec < 0.18:
                            continue
                        if not allow_relaxed_double and (st.same_hand_streak >= 2 or (ev.time_sec - st.last_quick_dbl_sec) < 4.0):
                            continue

                    req_par = hand.next_parity(ev.beat, ev.time_sec, bpm)
                    dirs = list(valid_dirs_for_hand_parity(c, req_par))
                    if ev.section in ("intro", "quiet") and dt_same_sec >= 2.0:
                        dirs.append(8)

                    # Guard cross-beat safety and forbid near-simultaneous vertical stacking in the same column
                    other_close = abs(ev.beat - other.last_beat) < 0.18 or abs(ev.time_sec - other.last_sec) < 0.12
                    is_ex_plus = (cfg.name == "ExpertPlus")
                    phrase_cross = bool(getattr(ev, "crossover_active", False)) and (mob >= 0.45)
                    if is_ex_plus:
                        min_cross_other = 0.22
                        min_cross_next = 0.18
                        far_min_same = 0.42 if phrase_cross else 0.48
                        far_min_other = 0.38 if phrase_cross else 0.46
                        far_min_next = 0.28 if phrase_cross else 0.32
                        can_far_cross = (not ev.in_burst32) and (mob >= 0.45) and (dt_same >= far_min_same) and ((ev.beat - other.last_beat) >= far_min_other) and (ev.dt_next >= far_min_next)
                    elif cfg.name == "Expert":
                        min_cross_other = 0.28 if phrase_cross else 0.38
                        min_cross_next = 0.20 if phrase_cross else 0.24
                        can_far_cross = (not ev.in_burst32) and (mob >= 0.60) and (dt_same >= 0.90) and ((ev.beat - other.last_beat) >= 0.85) and (ev.dt_next >= 0.60)
                    else:
                        min_cross_other = 0.72
                        min_cross_next = 0.48
                        can_far_cross = False
                    allow_hard_in = (cfg.name == "Hard" and mob >= 0.55 and (ev.beat - other.last_beat) >= 0.68 and ev.dt_next >= 0.45)
                    can_inner_cross = (not ev.in_burst32) and (allow_cross or phrase_cross or allow_hard_in) and not other_close and (ev.beat - other.last_beat) >= min_cross_other and ev.dt_next >= min_cross_next
                    cells = _cand_cells_for_hand(
                        c,
                        allow_cross=can_inner_cross,
                        allow_mid_center=False,
                        allow_far_cross=can_far_cross,
                    )

                    recent_self = st.recent_L if c == 0 else st.recent_R
                    new_streak = (st.same_hand_streak + 1) if c == st.last_hand else 1
                    next_quick_sec = ev.time_sec if is_quick_one_hand_double else st.last_quick_dbl_sec

                    f_hp = float(flow_preds["hand_probs"][ev_idx, c]) if flow_preds is not None else None
                    f_cl = flow_preds["l_cell_log" if c == 0 else "r_cell_log"][ev_idx] if flow_preds is not None else None
                    f_dl = flow_preds["l_dir_log" if c == 0 else "r_dir_log"][ev_idx] if flow_preds is not None else None
                    pb_hp = float(pb_hand[c]) if pb_hand is not None else None
                    pb_cl = pb_lc if c == 0 else pb_rc
                    pb_dl = pb_ld if c == 0 else pb_rd

                    local_opts: List[Tuple[float, int, int, int]] = []
                    for x, y in cells:
                        if other_close and x == other.last_x:
                            continue
                        for d in dirs:
                            if (dt_same < 0.70 or dt_same_sec < 0.70) and hand.last_dir != 8 and d != 8 and opposite_angle_deviation(hand.last_dir, d) > max_angle:
                                continue
                            sc_step = _score_single_placement(
                                ev, c, x, y, d, req_par, hand, other,
                                recent_self, st.last_hand, new_streak,
                                st.recent_hand_seq, motif_hint, cfg,
                                f_hp, f_cl, f_dl, st_cfg,
                                pb_hand_p=pb_hp,
                                pb_cell_p=(float(pb_cl[x * 3 + y]) if pb_cl is not None else None),
                                pb_dir_p=(float(pb_dl[d]) if pb_dl is not None else None),
                                next_ev=next_ev,
                            )
                            if sc_step > -1e5:
                                local_opts.append((sc_step, x, y, d))

                    local_opts.sort(key=lambda t: t[0], reverse=True)
                    for sc_step, x, y, d in local_opts[:6]:
                        jit = rng.uniform(-jitter_scale, jitter_scale)
                        par_used = req_par if d == 8 else (dir_parity_for_hand(c, d) or req_par)
                        nh = HandState(c, par_used, ev.beat, x, y, hand.last_x, hand.last_y, d, hand.hit_count + 1, ev.time_sec)
                        if c == 0:
                            nl, nr = nh, st.right
                            rL, rR = (st.recent_L + ((x, y, d),))[-5:], st.recent_R
                        else:
                            nl, nr = st.left, nh
                            rL, rR = st.recent_L, (st.recent_R + ((x, y, d),))[-5:]
                        single_candidates_for_st.append(
                            _BeamState(
                                score=st.score + sc_step + jit,
                                left=nl,
                                right=nr,
                                last_hand=c,
                                same_hand_streak=new_streak,
                                recent_L=rL,
                                recent_R=rR,
                                recent_hand_seq=(st.recent_hand_seq + (c,))[-8:],
                                notes=st.notes + ((ev.beat, x, y, c, d),),
                                last_quick_dbl_sec=next_quick_sec,
                            )
                        )
            next_beams.extend(single_candidates_for_st)

        if next_beams:
            # Prune beam keeping diverse top geometry states
            next_beams.sort(key=lambda b: b.score, reverse=True)
            kept: List[_BeamState] = []
            seen_states = set()
            for nb in next_beams:
                sig = (nb.last_hand, nb.left.last_x, nb.left.last_y, nb.left.parity, nb.right.last_x, nb.right.last_y, nb.right.parity)
                if sig in seen_states and len(kept) >= 3:
                    continue
                seen_states.add(sig)
                kept.append(nb)
                if len(kept) >= beam_width:
                    break
            beams = kept

            if recording_motif and mgid is not None and beams[0].notes:
                last_placed = beams[0].notes[-1]
                motif_signatures[mgid].append((last_placed[3], last_placed[1], last_placed[2], last_placed[4]))

    best = max(beams, key=lambda b: b.score)
    color_notes: List[Dict] = []
    notes_by_hand: Dict[int, List[Dict]] = {0: [], 1: []}
    occupied_beats: Dict[float, List[Tuple[int, int, int]]] = {}

    for b, x, y, c, d in best.notes:
        b_r = _round_beat(b)
        note = {"b": b_r, "x": int(x), "y": int(y), "a": 0, "c": int(c), "d": int(d)}
        color_notes.append(note)
        notes_by_hand[int(c)].append(note)
        occupied_beats.setdefault(b_r, []).append((int(x), int(y), int(c)))

    return color_notes, notes_by_hand, occupied_beats, float(best.score)


_AXIS_VEC: Dict[int, Tuple[int, int]] = {
    0: (0, 1),    # Up
    1: (0, -1),   # Down
    2: (-1, 0),   # Left
    3: (1, 0),    # Right
    4: (-1, 1),   # UpLeft
    5: (1, 1),    # UpRight
    6: (-1, -1),  # DownLeft
    7: (1, -1),   # DownRight
}


def _apply_same_color_stacks(
    color_notes: List[Dict],
    notes_by_hand: Dict[int, List[Dict]],
    occupied_beats: Dict[float, List[Tuple[int, int, int]]],
    events: List[_MusicalEvent],
    analysis: AnalysisResult,
    cfg: DifficultyConfig,
    st_cfg: PlaystyleSettings,
    rng: random.Random,
) -> set[Tuple[float, int]]:
    """Expand selected accented hits into same-color inline doubles, triples, and 1-gap windows."""
    stacked_keys: set[Tuple[float, int]] = set()
    if not color_notes or not events:
        return stacked_keys

    dens = st_cfg.density
    mob = st_cfg.mobility
    beat_dur = 60.0 / max(40.0, analysis.bpm)
    ev_by_b = {_round_beat(ev.beat): ev for ev in events}
    slot_lookup = {round(s.beat * 4): s for s in analysis.slots}

    notes_by_b: Dict[float, List[Dict]] = {}
    for n in color_notes:
        notes_by_b.setdefault(n["b"], []).append(n)

    # Precompute next beat for each hand so single-swing stacks stay cleanly separated per hand
    next_same_hand_b: Dict[Tuple[float, int], float] = {}
    for hc in (0, 1):
        hl = notes_by_hand[hc]
        for idx_h, hn in enumerate(hl):
            nb = hl[idx_h + 1]["b"] if (idx_h + 1) < len(hl) else hn["b"] + 4.0
            next_same_hand_b[(hn["b"], hc)] = nb

    sorted_beats = sorted(notes_by_b.keys())
    min_stack_sec = 2.8 if cfg.name == "Hard" else (1.85 if cfg.name == "Expert" else 1.35)
    min_stack_b = 4.0 if cfg.name == "Hard" else (2.75 if cfg.name == "Expert" else 2.0)
    stack_cd = max(min_stack_b, min_stack_sec / beat_dur) / max(0.65, min(1.35, dens))
    base_prob = (0.20 if cfg.name == "Hard" else (0.28 if cfg.name == "Expert" else 0.36)) * (0.55 + 0.45 * dens) * (0.65 + 0.35 * min(1.4, mob))
    allow_window = cfg.name in ("Expert", "ExpertPlus")

    last_stack_b = -10.0
    added_notes: List[Dict] = []

    def _cell_safe_for_stack(
        nx: int,
        ny: int,
        b_cur: float,
        c_cur: int,
        pending_cells: List[Tuple[int, int]],
        ignore_base: Optional[Dict] = None,
    ) -> bool:
        if not (0 <= nx <= 3 and 0 <= ny <= 2):
            return False
        if (nx, ny) in ((1, 1), (2, 1)):
            return False
        if (nx, ny) in pending_cells:
            return False
        if mob < 1.25:
            if c_cur == 0 and nx == 3:
                return False
            if c_cur == 1 and nx == 0:
                return False
        for ob_n in notes_by_b.get(b_cur, []):
            if ob_n is ignore_base:
                continue
            if (ob_n["x"], ob_n["y"]) == (nx, ny):
                return False
            if ob_n["c"] != c_cur:
                if c_cur == 0 and nx >= ob_n["x"]:
                    return False
                if c_cur == 1 and nx <= ob_n["x"]:
                    return False
        for prev_n in added_notes:
            if abs(prev_n["b"] - b_cur) < 0.01 and prev_n["c"] != c_cur:
                if c_cur == 0 and nx >= prev_n["x"]:
                    return False
                if c_cur == 1 and nx <= prev_n["x"]:
                    return False
        for n_chk in color_notes:
            if n_chk is ignore_base:
                continue
            dt_c = abs(n_chk["b"] - b_cur)
            if dt_c < 0.01:
                continue
            if dt_c < 0.35 and (n_chk["x"], n_chk["y"]) == (nx, ny):
                return False
            if dt_c < 0.24 and n_chk["c"] != c_cur:
                if (c_cur == 0 and nx >= n_chk["x"]) or (c_cur == 1 and nx <= n_chk["x"]):
                    return False
        return True

    def _pick_extensions(base_n: Dict, mode: str) -> Tuple[Optional[Tuple[int, int]], List[Tuple[int, int]]]:
        """Return (optional_repositioned_anchor_xy, added_cells_xy) for desired stack mode."""
        ax, ay, ac, ad, ab = int(base_n["x"]), int(base_n["y"]), int(base_n["c"]), int(base_n["d"]), base_n["b"]
        vec = _AXIS_VEC.get(ad)
        if vec is None:
            return None, []
        sx, sy = vec

        def _try_from(ox: int, oy: int, reloc: bool) -> Optional[List[Tuple[int, int]]]:
            cands: List[List[Tuple[int, int]]] = []
            if mode == "double":
                for ds in (1, -1):
                    cands.append([(ox + ds * sx, oy + ds * sy)])
            elif mode == "window":
                for ds in (1, -1):
                    mid = (ox + ds * sx, oy + ds * sy)
                    far = (ox + 2 * ds * sx, oy + 2 * ds * sy)
                    # Keep 1-gap window stacks on the hand's home side so slashes stay crisp and readable
                    if (ac == 0 and far[0] > 1) or (ac == 1 and far[0] < 2):
                        continue
                    mid_busy = any((it is not base_n) and (it["x"], it["y"]) == mid for it in notes_by_b.get(ab, [])) or any(
                        abs(an["b"] - ab) < 0.01 and (an["x"], an["y"]) == mid for an in added_notes
                    )
                    if not mid_busy:
                        cands.append([far])

            for pts in cands:
                ok_pts: List[Tuple[int, int]] = []
                if reloc:
                    if not _cell_safe_for_stack(ox, oy, ab, ac, [], ignore_base=base_n):
                        continue
                ok_pts.append((ox, oy))
                valid = True
                for px, py in pts:
                    if not _cell_safe_for_stack(px, py, ab, ac, ok_pts, ignore_base=(base_n if reloc else None)):
                        valid = False
                        break
                    ok_pts.append((px, py))
                if valid:
                    return pts
            return None

        direct = _try_from(ax, ay, False)
        if direct:
            return None, direct

        # If vertical stack on center lane hits forbidden (1,1)/(2,1), shift cleanly onto same-side outer column;
        # if horizontal stack on y=1 hits (1,1)/(2,1), shift onto clean bottom/top row
        relocs: List[Tuple[int, int]] = []
        if ad in (0, 1) and ax in (1, 2):
            out_x = 0 if ac == 0 else 3
            relocs.append((out_x, ay))
        elif ad in (2, 3) and ay == 1:
            relocs.extend([(ax, 0), (ax, 2)])
        elif ad in (4, 5, 6, 7):
            out_x = 0 if ac == 0 else 3
            relocs.append((out_x, ay))

        for rx, ry in relocs:
            pts = _try_from(rx, ry, True)
            if pts:
                return (rx, ry), pts
        return None, []

    for idx_b, b_cur in enumerate(sorted_beats):
        if b_cur - last_stack_b < stack_cd:
            continue
        prev_b = sorted_beats[idx_b - 1] if idx_b > 0 else -10.0
        next_b = sorted_beats[idx_b + 1] if idx_b + 1 < len(sorted_beats) else b_cur + 4.0
        dt_prev_b = b_cur - prev_b
        dt_next_b = next_b - b_cur
        # Skip mid-stream 1/16th blur and 1/32 burst spikes; allow clean beat/half-beat impacts
        if (dt_prev_b <= 0.28 and dt_next_b <= 0.28) or dt_prev_b < 0.18 or dt_next_b < 0.24 or (dt_next_b * beat_dur) < 0.14:
            continue

        ev = ev_by_b.get(b_cur)
        if ev is not None and ev.in_burst32:
            continue
        bar = _bar_for_beat(analysis.bars, b_cur)
        if bar.section in ("intro", "quiet"):
            continue
        slot = slot_lookup.get(round(b_cur * 4))
        is_drop_impact = bool(ev and ev.is_drop_start)
        strong_accent = bool(
            is_drop_impact
            or (slot and (slot.is_accent or slot.snare >= 0.48 or (bar.section == "drop" and slot.kick >= 0.54)))
            or (bar.section == "drop" and abs(b_cur - round(b_cur)) < 1e-3 and ev is not None and ev.audio_peak >= 0.48)
        )
        if not strong_accent:
            continue

        prob = base_prob * (1.55 if is_drop_impact else (1.15 if bar.section == "drop" else 0.78))
        if rng.random() >= prob:
            continue

        here = notes_by_b[b_cur]
        # Only stack single-hand events so max simultaneous cubes is 2 (never 3-4 cube clusters)
        if len(here) != 1:
            continue

        roll_m = rng.random()
        if allow_window and roll_m < 0.45:
            mode_order = ("window", "double")
        else:
            mode_order = ("double",)

        targets = here
        did_stack = False
        for base_n in targets:
            hc = int(base_n["c"])
            dt_same_next = next_same_hand_b.get((b_cur, hc), b_cur + 4.0) - b_cur
            if dt_same_next < 0.46 or (dt_same_next * beat_dur) < 0.22:
                continue
            reloc_xy: Optional[Tuple[int, int]] = None
            exts: List[Tuple[int, int]] = []
            for m in mode_order:
                reloc_xy, exts = _pick_extensions(base_n, m)
                if exts:
                    break
            if not exts:
                continue
            if reloc_xy is not None:
                old_tup = (int(base_n["x"]), int(base_n["y"]), hc)
                occ_list = occupied_beats.get(b_cur, [])
                if old_tup in occ_list:
                    occ_list.remove(old_tup)
                base_n["x"], base_n["y"] = int(reloc_xy[0]), int(reloc_xy[1])
                occ_list.append((int(reloc_xy[0]), int(reloc_xy[1]), hc))
            for px, py in exts:
                new_n = {
                    "b": b_cur,
                    "x": int(px),
                    "y": int(py),
                    "a": int(base_n.get("a", 0)),
                    "c": hc,
                    "d": int(base_n["d"]),
                }
                added_notes.append(new_n)
                occupied_beats.setdefault(b_cur, []).append((int(px), int(py), hc))
            stacked_keys.add((b_cur, hc))
            did_stack = True

        if did_stack:
            last_stack_b = b_cur

    if added_notes:
        color_notes.extend(added_notes)
        color_notes.sort(key=lambda item: (item["b"], item["c"], item["x"], item["y"]))
        notes_by_hand[0] = sorted([n for n in color_notes if n["c"] == 0], key=lambda it: (it["b"], it["x"], it["y"]))
        notes_by_hand[1] = sorted([n for n in color_notes if n["c"] == 1], key=lambda it: (it["b"], it["x"], it["y"]))

    return stacked_keys


_BS_DIR_DEG: Dict[int, float] = {
    0: 180.0,
    1: 0.0,
    2: -90.0,
    3: 90.0,
    4: -135.0,
    5: 135.0,
    6: -45.0,
    7: 45.0,
}


def _apply_v3_angle_offsets(
    color_notes: List[Dict],
    notes_by_hand: Dict[int, List[Dict]],
    cfg: DifficultyConfig,
) -> None:
    """Apply tasteful Beat Saber v3 angle offsets ('a' in multiples of 15 deg) on wide/crossover sweeps."""
    if not color_notes:
        return
    max_off = 15 if cfg.name == "Hard" else (30 if cfg.name == "Expert" else 45)

    for hc in (0, 1):
        h_notes = notes_by_hand.get(hc, [])
        for i in range(1, len(h_notes)):
            cur = h_notes[i]
            prev = h_notes[i - 1]
            d = int(cur["d"])
            if d not in _BS_DIR_DEG:
                continue
            dt_prev = float(cur["b"]) - float(prev["b"])
            dt_next = (float(h_notes[i + 1]["b"]) - float(cur["b"])) if i + 1 < len(h_notes) else 2.0
            if dt_prev < 0.34 or dt_prev > 1.25 or dt_next < 0.30:
                continue
            dx = int(cur["x"]) - int(prev["x"])
            dy = int(cur["y"]) - int(prev["y"])
            is_cross = (hc == 0 and int(cur["x"]) >= 2) or (hc == 1 and int(cur["x"]) <= 1)
            # Keep standard 1-step Hard/straight arrows crisp; tilt on wide swings, crossovers, or diagonal flow
            if cfg.name == "Hard" and abs(dx) < 2:
                continue
            if not is_cross and abs(dx) < 2 and (d in (0, 1) or abs(dy) == 0):
                continue
            # Desired travel vector in native Beat Saber angle coords (0=Down, +90=Right, 180=Up, -90=Left)
            desired_deg = math.degrees(math.atan2(float(dx), float(-dy)))
            raw_diff = ((desired_deg - _BS_DIR_DEG[d] + 180.0) % 360.0) - 180.0
            if abs(raw_diff) < 16.0 or abs(raw_diff) > 54.0:
                continue
            lim = max_off if (cfg.name == "ExpertPlus" and (abs(dx) >= 2 or is_cross) and dt_prev >= 0.45) else min(30, max_off)
            snap = int(round(raw_diff / 15.0)) * 15
            snap = max(-lim, min(lim, snap))
            if snap != 0:
                cur["a"] = snap

    # Keep simultaneous symmetric pairs cleanly mirrored (and reset asymmetrical doubles to crisp 0)
    by_b: Dict[float, List[Dict]] = {}
    for n in color_notes:
        by_b.setdefault(float(n["b"]), []).append(n)
    for lst in by_b.values():
        if len(lst) == 2 and lst[0]["c"] != lst[1]["c"]:
            ln = lst[0] if lst[0]["c"] == 0 else lst[1]
            rn = lst[1] if lst[0]["c"] == 0 else lst[0]
            if _MIRROR_DIR.get(int(ln["d"])) == int(rn["d"]) and int(ln["x"]) == 3 - int(rn["x"]) and int(ln["y"]) == int(rn["y"]):
                if int(ln.get("a", 0)) != 0:
                    rn["a"] = -int(ln["a"])
                elif int(rn.get("a", 0)) != 0:
                    ln["a"] = -int(rn["a"])
            else:
                ln["a"] = 0
                rn["a"] = 0


def generate_difficulty_map(
    analysis: AnalysisResult,
    difficulty: str,
    seed_key: str = "beatsaber",
    style: Optional[PlaystyleSettings] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict:
    """Generate a Beat Saber v3.0.0 beatmap using Audio-Locked Event Scheduling + 2-Pass MaskGIT + Multi-Seed Beam."""
    cfg = DIFFICULTY_PRESETS[difficulty]
    st_cfg = style.normalized() if style is not None else PlaystyleSettings()
    base_seed = int(hashlib.sha256(f"{seed_key}:{difficulty}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(base_seed)

    def _emit(frac: float, stage_txt: str) -> None:
        if progress_cb is not None:
            pct = int(max(0.0, min(1.0, frac)) * 100)
            progress_cb(max(0.0, min(1.0, frac)), f"{cfg.name}: {stage_txt} ({pct}%)")

    _emit(0.04, tr("event selection (Rhythm GRU)", "отбор событий (Rhythm GRU)"))
    rhythm_model = _get_rhythm_model()
    flow_model = _get_flow_model()
    phrase_bank = _get_phrase_bank()
    events, p_arc, p_chain, p_bomb = _extract_musical_events(analysis, cfg, rhythm_model, st_cfg)
    _emit(0.12, tr("searching phrase bank", "поиск фраз в базе"))
    phrase_priors = _build_phrase_priors(analysis, events, cfg, st_cfg.mobility, phrase_bank)

    flow_preds: Optional[Dict[str, np.ndarray]] = None
    flow_feats = analysis.flow_features if analysis.flow_features is not None else analysis.grid_features
    if flow_model is not None and flow_feats is not None and events:
        ev_slots = np.array([ev.slot_idx for ev in events], dtype=np.int64)
        ev_doubles = np.array([1 if ev.is_double else 0 for ev in events], dtype=np.int64)
        _emit(0.18, tr("MaskGIT (pass 1)", "MaskGIT (1-й проход)"))
        flow_preds = predict_flow_sequence(flow_model, ev_slots, ev_doubles, flow_feats, cfg.name)

        # Stage 2: Extract high-confidence anchor events (doubles, drop starts, strong downbeat accents)
        # from a fast coarse pass and re-run MaskGIT conditioned on actual placed anchors.
        anchor_notes, _, anchor_occ, _ = _decode_choreography_beam(
            events,
            cfg,
            analysis.bpm,
            random.Random(base_seed),
            flow_preds,
            st_cfg,
            phrase_priors=phrase_priors,
            beam_width=10,
            jitter_scale=0.02,
            progress_cb=(
                lambda bp: _emit(
                    0.22 + 0.18 * bp,
                    tr(f"draft pass {int(bp * 100)}%", f"черновой проход {int(bp * 100)}%"),
                )
            ) if progress_cb else None,
        )
        n_ev = len(events)
        a_lc = np.full(n_ev, CELL_MASK, dtype=np.int64)
        a_ld = np.full(n_ev, DIR_MASK, dtype=np.int64)
        a_rc = np.full(n_ev, CELL_MASK, dtype=np.int64)
        a_rd = np.full(n_ev, DIR_MASK, dtype=np.int64)
        note_dir_map: Dict[Tuple[float, int], Tuple[int, int]] = {
            (_round_beat(n["b"]), int(n["c"])): (int(n["x"]) * 3 + int(n["y"]), int(n["d"]))
            for n in anchor_notes
        }
        has_any_anchor = False
        for ei, ev in enumerate(events):
            is_key_anchor = ev.is_double or ev.is_drop_start or (ev.is_accent and abs(ev.beat - round(ev.beat)) < 1e-3)
            if not is_key_anchor:
                continue
            br = _round_beat(ev.beat)
            lp = note_dir_map.get((br, 0))
            rp = note_dir_map.get((br, 1))
            if lp is not None and rp is not None:
                a_lc[ei], a_ld[ei] = lp
                a_rc[ei], a_rd[ei] = rp
                has_any_anchor = True
            elif lp is not None:
                a_lc[ei], a_ld[ei] = lp
                a_rc[ei], a_rd[ei] = CELL_REST, DIR_REST
                has_any_anchor = True
            elif rp is not None:
                a_lc[ei], a_ld[ei] = CELL_REST, DIR_REST
                a_rc[ei], a_rd[ei] = rp
                has_any_anchor = True
        if has_any_anchor:
            _emit(0.44, tr("MaskGIT (pass 2 with anchors)", "MaskGIT (2-й проход по якорям)"))
            flow_preds = predict_flow_sequence(
                flow_model,
                ev_slots,
                ev_doubles,
                flow_feats,
                cfg.name,
                n_iters=3,
                anchor_l_cell=a_lc,
                anchor_l_dir=a_ld,
                anchor_r_cell=a_rc,
                anchor_r_dir=a_rd,
            )

    # Multi-seed candidate exploration & automatic holistic quality re-ranking
    best_pack: Optional[Tuple[List[Dict], Dict[int, List[Dict]], Dict[float, List[Tuple[int, int, int]]]]] = None
    best_total_metric = -1e9
    n_cands = 3 if events else 1
    for ci in range(n_cands):
        jit_s = 0.04 if ci == 0 else (0.075 if ci == 1 else 0.11)
        cand_rng = random.Random(base_seed + ci * 104729)
        c_lo = 0.48 + 0.44 * (ci / float(n_cands))
        c_hi = 0.48 + 0.44 * ((ci + 1) / float(n_cands))
        c_notes, c_by_hand, c_occ, beam_sc = _decode_choreography_beam(
            events,
            cfg,
            analysis.bpm,
            cand_rng,
            flow_preds,
            st_cfg,
            phrase_priors=phrase_priors,
            beam_width=12,
            jitter_scale=jit_s,
            progress_cb=(
                lambda bp, lo=c_lo, hi=c_hi, idx_c=ci: _emit(
                    lo + (hi - lo) * bp,
                    tr(f"choreography {idx_c + 1}/{n_cands}", f"хореография {idx_c + 1}/{n_cands}"),
                )
            ) if progress_cb else None,
        )
        qual = _evaluate_chart_quality(events, c_notes)
        combined_rank = qual + (beam_sc / max(1.0, float(len(events)))) * 0.65
        if combined_rank > best_total_metric:
            best_total_metric = combined_rank
            best_pack = (c_notes, c_by_hand, c_occ)

    _emit(0.95, tr("stacks, arcs, chains & walls", "стаки, арки, цепи и стены"))

    if best_pack is not None:
        color_notes, notes_by_hand, occupied_beats = best_pack
    else:
        color_notes, notes_by_hand, occupied_beats = [], {0: [], 1: []}, {}

    _apply_v3_angle_offsets(color_notes, notes_by_hand, cfg)

    stacked_keys = _apply_same_color_stacks(
        color_notes, notes_by_hand, occupied_beats, events, analysis, cfg, st_cfg, rng
    )

    sliders: List[Dict] = []
    burst_sliders: List[Dict] = []
    bomb_notes: List[Dict] = []
    obstacles: List[Dict] = []

    slot_lookup = {round(s.beat * 4): s for s in analysis.slots}
    all_note_beats = sorted(n["b"] for n in color_notes)

    # Intentional musical v3 Arcs (sliders) during clear vocal or synth sustains with contour-shaped curves
    for hand_c in (0, 1):
        h_notes = notes_by_hand[hand_c]
        last_arc_end = -10.0
        for i in range(len(h_notes) - 1):
            n1 = h_notes[i]
            n2 = h_notes[i + 1]
            dt = n2["b"] - n1["b"]
            if (n1["b"], hand_c) in stacked_keys or (n2["b"], hand_c) in stacked_keys or dt < 0.10:
                continue
            if n1["b"] < last_arc_end + (3.75 if cfg.name == "Hard" else 2.75):
                continue
            bar = _bar_for_beat(analysis.bars, n1["b"])
            min_dt = 1.25 if bar.section in ("intro", "quiet", "verse") else 1.75
            if not (min_dt <= dt <= 2.75):
                continue
            other_in_between = sum(1 for nb in all_note_beats if n1["b"] + 0.05 < nb < n2["b"] - 0.05)
            max_other = 1 if (cfg.name == "Hard" or bar.section == "drop") else 3
            if other_in_between > max_other:
                continue

            mid_slot = slot_lookup.get(round(((n1["b"] + n2["b"]) * 0.5) * 4))
            v_sus = mid_slot.vocal_sustain if mid_slot else 0.0
            o_sus = mid_slot.other_sustain if mid_slot else 0.0
            sustain = max(v_sus, o_sus)
            si1 = min(len(p_arc) - 1, max(0, round(n1["b"] * 4)))
            arc_boost = 0.75 + 1.5 * float(p_arc[si1]) if len(p_arc) else 1.0
            if getattr(bar, "lead_stem", "balanced") in ("vocals", "melody"):
                arc_boost *= 1.35
            pitch_span = abs(n2["y"] - n1["y"]) * 0.12 + abs(n2["x"] - n1["x"]) * 0.05
            min_sus = 0.38 if cfg.name == "Hard" else 0.30
            if sustain >= min_sus and n1["d"] != 8 and n2["d"] != 8 and st_cfg.arcs_chains > 0.0 and rng.random() < (cfg.arc_prob * st_cfg.arcs_chains) * arc_boost:
                if abs(n2["x"] - n1["x"]) >= 1 and n1["y"] != n2["y"] and rng.random() < 0.35:
                    mu_val = 0.0
                    tmu_val = round(min(1.30, max(0.95, 1.05 + pitch_span * 0.5)), 2)
                else:
                    mu_val = round(min(1.35, max(0.80, 0.92 + pitch_span)), 2)
                    tmu_val = round(min(1.30, max(0.75, 1.02 - 0.15 * pitch_span)), 2)
                if n1["x"] == n2["x"] and n1["x"] in (0, 3):
                    mid_mode = 2 if (hand_c == 0 and n1["x"] == 0) or (hand_c == 1 and n1["x"] == 3 and n1["y"] > n2["y"]) else 1
                else:
                    mid_mode = 0
                sliders.append(
                    {
                        "b": n1["b"],
                        "c": hand_c,
                        "x": n1["x"],
                        "y": n1["y"],
                        "d": n1["d"],
                        "mu": mu_val,
                        "tb": n2["b"],
                        "tx": n2["x"],
                        "ty": n2["y"],
                        "tc": n2["d"],
                        "tmu": tmu_val,
                        "m": mid_mode,
                    }
                )
                last_arc_end = n2["b"]

    # Expressive v3 Chains (burstSliders) on strong climax downbeats or genuine buildup snare fills
    arc_starts = {(round(s["b"], 3), int(s["c"])) for s in sliders}
    eff_chain_prob = cfg.chain_prob * st_cfg.arcs_chains
    if eff_chain_prob > 0.0:
        for hand_c in (0, 1):
            h_notes = notes_by_hand[hand_c]
            last_chain_b = -10.0
            for i, n in enumerate(h_notes):
                if (n["b"], hand_c) in stacked_keys or (round(n["b"], 3), hand_c) in arc_starts:
                    continue
                if n["b"] - last_chain_b < 3.0:
                    continue
                bar = _bar_for_beat(analysis.bars, n["b"])
                if bar.section != "drop" and not getattr(bar, "has_fill", False):
                    continue
                next_same = h_notes[i + 1]["b"] if i + 1 < len(h_notes) else n["b"] + 2.0
                min_chain_gap = 0.72 if getattr(bar, "has_fill", False) else 0.85
                if next_same - n["b"] < min_chain_gap or n["d"] not in (0, 1, 2, 3, 4, 5, 6, 7):
                    continue
                slot = slot_lookup.get(round(n["b"] * 4))
                si_c = min(len(p_chain) - 1, max(0, round(n["b"] * 4)))
                chain_boost = 0.75 + 2.0 * float(p_chain[si_c]) if len(p_chain) else 1.0
                if not (slot and (slot.is_accent or slot.snare > 0.56)):
                    continue
                if rng.random() >= eff_chain_prob * 0.55 * chain_boost:
                    continue

                dx_dir, dy_dir = _AXIS_VEC.get(int(n["d"]), (0, 0))
                chain_end: Optional[Tuple[int, int]] = None
                for span in ((2, 1) if cfg.name == "ExpertPlus" else (1,)):
                    cand_tx = max(0, min(3, int(n["x"]) + dx_dir * span))
                    cand_ty = max(0, min(2, int(n["y"]) + dy_dir * span))
                    if dy_dir == 0 and abs(cand_tx - int(n["x"])) < 1:
                        continue
                    if (cand_tx, cand_ty) != (n["x"], n["y"]) and (cand_tx, cand_ty) not in ((1, 1), (2, 1)):
                        cell_busy = any(
                            on is not n and abs(on["b"] - n["b"]) < 0.28 and (on["x"], on["y"]) == (cand_tx, cand_ty)
                            for on in color_notes
                        )
                        if not cell_busy:
                            chain_end = (cand_tx, cand_ty)
                            break
                if chain_end is not None:
                    tx, ty = chain_end
                    span_dist = abs(tx - int(n["x"])) + abs(ty - int(n["y"]))
                    chain_dur = 0.19 if (next_same - n["b"]) >= 1.20 else 0.135
                    seg_cnt = 7 if span_dist >= 3 else (6 if chain_dur >= 0.17 else 5)
                    n["a"] = 0
                    burst_sliders.append(
                        {
                            "b": n["b"],
                            "c": hand_c,
                            "x": n["x"],
                            "y": n["y"],
                            "d": n["d"],
                            "tb": _round_beat(n["b"] + chain_dur),
                            "tx": tx,
                            "ty": ty,
                            "sc": seg_cnt,
                            "s": 0.9 if seg_cnt >= 7 else 1.0,
                        }
                    )
                    last_chain_b = n["b"]

    # Coordinated side dodge walls, quiet/buildup lean walls (x=1/2), and rhythmic side flash walls (0.06b)
    eff_wall_density = cfg.wall_density * st_cfg.walls_bombs
    if eff_wall_density > 0.0:
        last_side_lane = 0
        last_wall_end = -10.0
        for bar in analysis.bars:
            if bar.start_beat < 8.0 or bar.end_beat > analysis.total_beats - 4.0:
                continue
            if bar.section not in ("buildup", "drop", "verse", "quiet"):
                continue
            bar_notes = [n for n in color_notes if bar.start_beat - 1.25 <= n["b"] < bar.end_beat + 1.15]

            placed_wall = False
            if bar.section != "quiet" and rng.random() < 0.42 * eff_wall_density:
                # Alternate dodge sides coherently across consecutive phrases
                pref_lane = 3 - last_side_lane
                for offset_b in (0.0, 2.0):
                    wall_b = _round_beat(bar.start_beat + offset_b)
                    if wall_b < last_wall_end + 0.85:
                        continue
                    wall_d = 0.75 if bar.section == "drop" else 1.25
                    for lane_x in (pref_lane, 3 - pref_lane):
                        conflict = any(
                            n["x"] == lane_x and wall_b - 0.40 <= n["b"] <= wall_b + wall_d + 0.35
                            for n in bar_notes
                        )
                        if not conflict:
                            obstacles.append({"b": wall_b, "x": lane_x, "y": 0, "d": wall_d, "w": 1, "h": 5})
                            last_side_lane = lane_x
                            last_wall_end = wall_b + wall_d
                            placed_wall = True
                            break
                    if placed_wall:
                        break

            # Feature 9: Slim middle-lane lean walls (x=1 or x=2) during calm phrases / buildups
            if (
                not placed_wall
                and bar.section in ("quiet", "verse", "buildup")
                and not getattr(bar, "pre_drop_pause", False)
                and rng.random() < 0.34 * eff_wall_density
            ):
                for offset_b in (0.0, 2.0):
                    wall_b = _round_beat(bar.start_beat + offset_b)
                    if wall_b < last_wall_end + 1.25:
                        continue
                    wall_d = 1.25
                    mid_notes = [n for n in bar_notes if wall_b - 0.60 <= n["b"] <= wall_b + wall_d + 0.60]
                    for lean_x in ((1, 2) if (bar.bar_idx % 2 == 0) else (2, 1)):
                        if lean_x == 1:
                            blocked = any(n["x"] <= 1 for n in mid_notes)
                            opp_active = any(n["x"] >= 2 for n in mid_notes)
                        else:
                            blocked = any(n["x"] >= 2 for n in mid_notes)
                            opp_active = any(n["x"] <= 1 for n in mid_notes)
                        if not blocked and opp_active:
                            obstacles.append({"b": wall_b, "x": lean_x, "y": 0, "d": wall_d, "w": 1, "h": 5})
                            last_wall_end = wall_b + wall_d
                            placed_wall = True
                            break
                    if placed_wall:
                        break

        # Feature 1: Crisp 0.06-beat outer rhythmic flash walls (x=0, x=3) synced to strong accents
        last_flash_b = -10.0
        flash_prob = min(0.85, 0.55 * eff_wall_density)
        for ev in events:
            if ev.beat < 8.0 or ev.beat > analysis.total_beats - 4.0:
                continue
            if ev.section not in ("drop", "buildup"):
                continue
            bar_f = _bar_for_beat(analysis.bars, ev.beat)
            if getattr(bar_f, "pre_drop_pause", False) and (ev.beat - bar_f.start_beat) >= 2.5:
                continue
            if ev.beat - last_flash_b < 2.0:
                continue
            slot = slot_lookup.get(round(ev.beat * 4))
            strong_kick = ev.is_drop_start or (slot and slot.is_accent and abs(ev.beat - round(ev.beat)) < 1e-3)
            if not strong_kick:
                continue
            if not ev.is_drop_start and rng.random() >= flash_prob:
                continue
            fb = _round_beat(ev.beat)
            near_reg_wall = any(
                (o["b"] - 0.65) <= fb <= (o["b"] + o["d"] + 0.65)
                for o in obstacles
            )
            if near_reg_wall:
                continue
            placed_flash = False
            for fx in (0, 3):
                lane_busy = any(n["x"] == fx and abs(n["b"] - fb) < 0.52 for n in color_notes)
                if not lane_busy:
                    obstacles.append({"b": fb, "x": fx, "y": 0, "d": 0.08, "w": 1, "h": 5})
                    placed_flash = True
            if placed_flash:
                last_flash_b = ev.beat

    # Safe bombs on resting lanes far from nearby notes
    eff_bomb_prob = cfg.bomb_prob * st_cfg.walls_bombs
    if eff_bomb_prob > 0.0:
        note_times = [(n["b"], n["x"], n["y"], n["c"]) for n in color_notes]
        for b_r, here in sorted(occupied_beats.items()):
            if len(here) != 1:
                continue
            bar = _bar_for_beat(analysis.bars, b_r)
            if bar.section not in ("drop", "buildup"):
                continue
            slot = slot_lookup.get(round(b_r * 4))
            si_b = min(len(p_bomb) - 1, max(0, round(b_r * 4)))
            bomb_boost = 0.7 + 2.0 * float(p_bomb[si_b]) if len(p_bomb) else 1.0
            if not (slot and (slot.is_accent or abs(b_r - round(b_r)) < 1e-3)):
                continue
            if rng.random() >= eff_bomb_prob * 0.55 * bomb_boost:
                continue
            _, _, active_c = here[0]
            bx = 3 if active_c == 0 else 0
            by = 0 if rng.random() < 0.65 else 1
            near_note = any(
                abs(nb - b_r) < 0.45 and nx == bx
                for nb, nx, _, _ in note_times
            )
            near_wall = any(
                o["b"] - 0.5 <= b_r <= o["b"] + o["d"] + 0.5 and o["x"] <= bx < o["x"] + o["w"]
                for o in obstacles
            )
            if not near_note and not near_wall:
                bomb_notes.append({"b": b_r, "x": bx, "y": by})

    color_notes.sort(key=lambda item: (item["b"], item["c"], item["x"], item["y"]))
    sliders.sort(key=lambda item: (item["b"], item["c"]))
    burst_sliders.sort(key=lambda item: (item["b"], item["c"]))
    bomb_notes.sort(key=lambda item: (item["b"], item["x"], item["y"]))
    obstacles.sort(key=lambda item: (item["b"], item["x"]))

    return {
        "version": "3.0.0",
        "bpmEvents": list(analysis.bpm_events) if analysis.bpm_events else [],
        "rotationEvents": [],
        "colorNotes": color_notes,
        "bombNotes": bomb_notes,
        "obstacles": obstacles,
        "sliders": sliders,
        "burstSliders": burst_sliders,
        "waypoints": [],
        "basicBeatmapEvents": [],
        "colorBoostBeatmapEvents": [],
        "lightColorEventBoxGroups": [],
        "lightRotationEventBoxGroups": [],
        "basicEventTypesWithKeywords": {},
        "useNormalEventsAsCompatibleEvents": False,
        "customData": {},
    }
