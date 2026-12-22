"""Scalable bitpacked dataset extractor & GPU AMP trainer for RhythmTransformerGRU + NextNoteFlowTransformer."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import pickle
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import scipy.signal
import torch
from torch import nn

from .audio_io import decode_audio_stereo, get_ffmpeg_exe
from .features import (
    FEATURE_DIM,
    FLOW_FEATURE_DIM,
    STEM_FEATURE_DIM,
    TARGET_SR,
    extract_flow_mel_chroma,
    extract_grid_features,
    extract_stem_grid_features,
)
from .flow_rules import dir_parity_for_hand, is_safe_pair
from .next_note_model import (
    CELL_MASK,
    CELL_REST,
    DIR_MASK,
    DIR_REST,
    NEXT_NOTE_MODEL_PATH,
    NUM_CELLS,
    NUM_DIRS,
    MultiHandFlowTransformer,
    quantize_dt_slots,
)
from .phrase_bank import PHRASE_BANK_PATH, PhraseEntry, save_phrase_bank, validate_and_build_phrase
from .rhythm_model import (
    DIFF_INDEX,
    MODEL_PATH,
    TARGET_DIM,
    RhythmBiGRU,
    RhythmTransformerGRU,
    get_device,
)
from .stem_analyzer import _ensure_openunmix_stub, _load_local_htdemucs

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_BITS = np.arange(8, dtype=np.uint8)


def _decode_mono_fast(audio_path: Path, sr: int = TARGET_SR) -> Optional[np.ndarray]:
    cmd = [
        get_ffmpeg_exe(),
        "-v", "error",
        "-i", str(audio_path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "1",
        "-ar", str(sr),
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS, check=False
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    return arr if len(arr) > sr * 5 else None


def _parse_chart_elements(bm: dict):
    """Extract notes, bombs, arc_starts, chains, bpm_changes, and is_v3 flag from v2 or v3 beatmap."""
    bpm_changes: List[Tuple[float, float]] = []
    if "bpmEvents" in bm and bm["bpmEvents"]:
        for ev in bm["bpmEvents"]:
            if "b" in ev and "m" in ev:
                bpm_changes.append((float(ev["b"]), float(ev["m"])))
    elif "_customData" in bm and isinstance(bm["_customData"], dict) and bm["_customData"].get("_BPMChanges"):
        for ev in bm["_customData"]["_BPMChanges"]:
            if "_time" in ev and "_BPM" in ev:
                bpm_changes.append((float(ev["_time"]), float(ev["_BPM"])))

    is_v3 = "colorNotes" in bm
    notes: List[Tuple[float, int, int, int, int]] = []
    bombs: List[float] = []
    arc_starts: List[float] = []
    chains: List[float] = []

    if is_v3:
        for n in bm.get("colorNotes", []):
            if "b" in n and "x" in n and "y" in n and "c" in n and "d" in n:
                notes.append((float(n["b"]), int(n["x"]), int(n["y"]), int(n["c"]), int(n["d"])))
        for bmb in bm.get("bombNotes", []):
            if "b" in bmb:
                bombs.append(float(bmb["b"]))
        for sl in bm.get("sliders", []):
            if "b" in sl:
                arc_starts.append(float(sl["b"]))
        for ch in bm.get("burstSliders", []):
            if "b" in ch:
                chains.append(float(ch["b"]))
    else:
        for n in bm.get("_notes", []):
            t = int(n.get("_type", 0))
            if t == 3 and "_time" in n:
                bombs.append(float(n["_time"]))
            elif t in (0, 1) and "_time" in n and "_lineIndex" in n and "_lineLayer" in n and "_cutDirection" in n:
                notes.append(
                    (float(n["_time"]), int(n["_lineIndex"]), int(n["_lineLayer"]), t, int(n["_cutDirection"]))
                )

    notes.sort(key=lambda t: (t[0], t[3], t[1], t[2]))
    return notes, bombs, arc_starts, chains, bpm_changes, is_v3


def _pack_clean_note_sequence(
    notes: List[Tuple[float, int, int, int, int]],
    n_slots: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Filter chart for clean modern flow and bitpack notes -> (slots_u16, packed_u16)."""
    if len(notes) < 80:
        return None

    clean_tuples: List[Tuple[int, int, int, int, int]] = []
    dot_cnt = 0
    vb_cnt = 0
    par_err = 0
    last_par: Dict[int, Optional[str]] = {0: None, 1: None}
    last_b: Dict[int, float] = {0: -10.0, 1: -10.0}
    slot_items: Dict[int, List[Tuple[int, int, int, int]]] = {}

    for b, x, y, c, d in notes:
        if b < 0.0 or not (0 <= x <= 3 and 0 <= y <= 2 and c in (0, 1) and 0 <= d <= 8):
            continue
        si = int(round(b * 4.0))
        if not (0 <= si < n_slots) or si > 65534:
            continue
        if (x, y) in ((1, 1), (2, 1)):
            vb_cnt += 1
        if d == 8:
            dot_cnt += 1

        par = dir_parity_for_hand(c, d)
        dt = b - last_b[c]
        if abs(dt) > 0.04 and dt < 1.65 and par is not None and last_par[c] is not None and par == last_par[c]:
            par_err += 1
        if par is not None:
            last_par[c] = par
        last_b[c] = b

        clean_tuples.append((si, x, y, c, d))
        slot_items.setdefault(si, []).append((x, y, c, d))

    n_valid = len(clean_tuples)
    if n_valid < 80:
        return None
    if dot_cnt / n_valid > 0.25 or vb_cnt / n_valid > 0.24 or par_err / n_valid > 0.025:
        return None

    # Reject charts with frequent cross-hand inward claps or overlapping chords
    bad_pairs = 0
    for items in slot_items.values():
        if len(items) < 2:
            continue
        lefts = [it for it in items if it[2] == 0]
        rights = [it for it in items if it[2] == 1]
        for lx, ly, _, ld in lefts:
            for rx, ry, _, rd in rights:
                if not is_safe_pair(lx, ly, ld, rx, ry, rd):
                    bad_pairs += 1
    if bad_pairs > max(4, int(0.015 * n_valid)):
        return None

    slots_u16 = np.array([t[0] for t in clean_tuples], dtype=np.uint16)
    packed_u16 = np.array(
        [((t[3] & 1) << 9) | ((t[1] & 3) << 7) | ((t[2] & 3) << 5) | (t[4] & 15) for t in clean_tuples],
        dtype=np.uint16,
    )
    return slots_u16, packed_u16


def _process_single_song(song_dir: Path):
    """Extract 22-ch HPSS features, bitpacked 8-bit masks, clean note tokens, and ergonomic phrases."""
    song_feats_list: List[np.ndarray] = []
    chart_records: List[Tuple[int, int, int, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]] = []
    phrases: Dict[str, List[PhraseEntry]] = {"Hard": [], "Expert": [], "ExpertPlus": []}

    info_p = song_dir / "Info.dat"
    if not info_p.is_file():
        info_p = song_dir / "info.dat"
    if not info_p.is_file():
        return song_feats_list, chart_records, phrases

    try:
        info = json.loads(info_p.read_text(encoding="utf-8-sig"))
    except Exception:
        return song_feats_list, chart_records, phrases

    base_bpm = float(info.get("_beatsPerMinute", 0.0))
    if base_bpm <= 20.0:
        return song_feats_list, chart_records, phrases

    song_fn = info.get("_songFilename")
    if not song_fn:
        return song_feats_list, chart_records, phrases
    audio_path = song_dir / song_fn
    if not audio_path.is_file():
        return song_feats_list, chart_records, phrases

    offset_sec = float(info.get("_songTimeOffset", 0.0))

    charts: List[Tuple[str, dict]] = []
    for s in info.get("_difficultyBeatmapSets", []):
        if s.get("_beatmapCharacteristicName") != "Standard":
            continue
        for x in s.get("_difficultyBeatmaps", []):
            diff = x.get("_difficulty")
            if diff not in ("Hard", "Expert", "ExpertPlus"):
                continue
            reqs = x.get("_customData", {}).get("_requirements", [])
            if any(r in ("Noodle Extensions", "Mapping Extensions") for r in reqs):
                continue
            bm_p = song_dir / x.get("_beatmapFilename", "")
            if not bm_p.is_file():
                continue
            try:
                bm = json.loads(bm_p.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            charts.append((diff, bm))

    if not charts:
        return song_feats_list, chart_records, phrases

    y_mono = _decode_mono_fast(audio_path, sr=TARGET_SR)
    if y_mono is None:
        return song_feats_list, chart_records, phrases

    dur_sec = len(y_mono) / float(TARGET_SR)
    approx_beats = dur_sec * (base_bpm / 60.0)
    if approx_beats < 16.0 or approx_beats > 2400.0:
        return song_feats_list, chart_records, phrases

    base_feat_idx: Optional[int] = None
    max_beats_no_bpm = approx_beats

    for diff, bm in charts:
        notes, bombs, arc_starts, chains, bpm_changes, is_v3 = _parse_chart_elements(bm)
        if len(notes) < 50:
            continue
        max_note_b = notes[-1][0]
        total_beats = min(max_note_b + 4.0, approx_beats * 1.35)
        if total_beats < 16.0:
            continue

        if bpm_changes:
            feats = extract_grid_features(y_mono, TARGET_SR, base_bpm, total_beats, bpm_changes, offset_sec)
            feat_idx = len(song_feats_list)
            song_feats_list.append(feats.astype(np.float16))
        else:
            if base_feat_idx is None:
                max_b = max(max_beats_no_bpm, total_beats)
                feats = extract_grid_features(y_mono, TARGET_SR, base_bpm, max_b, None, offset_sec)
                base_feat_idx = len(song_feats_list)
                song_feats_list.append(feats.astype(np.float16))
            elif int(np.floor(total_beats / 0.25)) > song_feats_list[base_feat_idx].shape[0]:
                feats = extract_grid_features(y_mono, TARGET_SR, base_bpm, total_beats, None, offset_sec)
                song_feats_list[base_feat_idx] = feats.astype(np.float16)
            feat_idx = base_feat_idx
            feats = song_feats_list[feat_idx]

        n_slots = min(feats.shape[0], max(1, int(np.floor(total_beats / 0.25))))
        targets = np.zeros((n_slots, TARGET_DIM), dtype=np.uint8)

        by_slot: Dict[int, List[Tuple[int, int, int, int]]] = {}
        for b, x, y, c, d in notes:
            if b < 0.0:
                continue
            si = int(round(b * 4.0))
            if 0 <= si < n_slots:
                by_slot.setdefault(si, []).append((x, y, c, d))

        prev_hands: Optional[set] = None
        for si in sorted(by_slot.keys()):
            items = by_slot[si]
            hands = {it[2] for it in items}
            targets[si, 0] = 1
            if len(hands) >= 2:
                targets[si, 1] = 1
            elif prev_hands is not None and len(prev_hands) == 1 and hands == prev_hands:
                targets[si, 2] = 1
            if any(it[1] == 2 for it in items):
                targets[si, 6] = 1
            if any(it[0] in (0, 3) for it in items):
                targets[si, 7] = 1
            prev_hands = hands

        for ab in arc_starts:
            si = int(round(ab * 4.0))
            if 0 <= si < n_slots:
                targets[si, 3] = 1
        for cb in chains:
            si = int(round(cb * 4.0))
            if 0 <= si < n_slots:
                targets[si, 4] = 1
        for bb in bombs:
            si = int(round(bb * 4.0))
            if 0 <= si < n_slots:
                targets[si, 5] = 1

        masks = np.sum(targets * (1 << _BITS), axis=1).astype(np.uint8)
        clean_seq = _pack_clean_note_sequence(notes, n_slots)
        chart_records.append((feat_idx, DIFF_INDEX[diff], 1 if is_v3 else 0, masks, clean_seq))

        # Phrase extraction with modern ergonomic filter & v3 flag
        n_bars = int(total_beats // 4.0)
        bar_notes_map: Dict[int, List[Tuple[float, int, int, int, int]]] = {}
        for b, x, y, c, d in notes:
            if b < 4.0:
                continue
            bi = int(b // 4.0)
            bar_notes_map.setdefault(bi, []).append((b - bi * 4.0, x, y, c, d))

        for bi in range(1, n_bars - 1):
            b_notes = bar_notes_map.get(bi)
            if not b_notes:
                continue
            s0, s1 = bi * 16, min(n_slots, (bi + 1) * 16)
            if s1 <= s0:
                continue
            e_mean = float(np.mean(feats[s0:s1, 8]))
            c_mean = float(np.mean(feats[s0:s1, 10]))
            pe = validate_and_build_phrase(diff, b_notes, e_mean, c_mean, is_v3=is_v3)
            if pe is not None:
                phrases[diff].append(pe)

    return song_feats_list, chart_records, phrases


def _cap_phrases_stratified(phrases: List[PhraseEntry], max_count: int) -> List[PhraseEntry]:
    """Keep diverse clean phrases stratified across energy, density, and double-hit tiers, preferring v3."""
    if len(phrases) <= max_count:
        return phrases
    buckets: Dict[Tuple[int, int, int], List[PhraseEntry]] = {}
    for p in phrases:
        e_bin = min(4, int(p.energy_mean * 5))
        n_bin = min(5, len(p.notes) // 3)
        d_bin = 1 if p.double_frac > 0.2 else 0
        buckets.setdefault((e_bin, n_bin, d_bin), []).append(p)
    rng = random.Random(42)
    per_bucket = max(1, max_count // max(1, len(buckets)))
    kept: List[PhraseEntry] = []
    leftovers: List[PhraseEntry] = []
    for blist in buckets.values():
        v3_list = [p for p in blist if getattr(p, "is_v3", False)]
        v2_list = [p for p in blist if not getattr(p, "is_v3", False)]
        rng.shuffle(v3_list)
        rng.shuffle(v2_list)
        ordered = v3_list + v2_list
        kept.extend(ordered[:per_bucket])
        leftovers.extend(ordered[per_bucket:])
    if len(kept) < max_count and leftovers:
        rng.shuffle(leftovers)
        kept.extend(leftovers[: max_count - len(kept)])
    return kept[:max_count]


def extract_sharded_dataset(
    levels_dir: Path,
    cache_dir: Path,
    workers: int = 16,
    songs_per_shard: int = 300,
    max_phrases: int = 40000,
    resume: bool = True,
) -> None:
    """Stream level folders into compact bitpacked shards (22-ch HPSS + clean note tokens)."""
    t0 = time.time()
    shards_dir = cache_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    processed_log = cache_dir / "processed.txt"
    partial_phrases_p = cache_dir / "phrases_partial.pkl.gz"

    processed: Set[str] = set()
    if resume and processed_log.is_file():
        processed = {line.strip() for line in processed_log.read_text(encoding="utf-8").splitlines() if line.strip()}

    phrases_map: Dict[str, Dict[tuple, PhraseEntry]] = {"Hard": {}, "Expert": {}, "ExpertPlus": {}}
    if resume and partial_phrases_p.is_file():
        with gzip.open(partial_phrases_p, "rb") as f:
            loaded = pickle.load(f)
        for d, plist in loaded.items():
            for p in plist:
                phrases_map[d][p.notes] = p

    all_dirs = sorted(p for p in levels_dir.iterdir() if p.is_dir())
    todo_dirs = [p for p in all_dirs if p.name not in processed]
    print(f"Levels total: {len(all_dirs)} | Processed: {len(processed)} | Remaining: {len(todo_dirs)}", flush=True)

    existing_shards = sorted(shards_dir.glob("shard_*.npz"))
    shard_idx = len(existing_shards)

    for batch_start in range(0, len(todo_dirs), songs_per_shard):
        batch = todo_dirs[batch_start : batch_start + songs_per_shard]
        shard_feats: List[np.ndarray] = []
        feat_bounds: List[int] = [0]
        chart_feat_idx: List[int] = []
        chart_diff: List[int] = []
        chart_is_v3: List[int] = []
        chart_masks: List[np.ndarray] = []
        chart_bounds: List[int] = [0]

        clean_feat_idx: List[int] = []
        clean_diff: List[int] = []
        clean_is_v3: List[int] = []
        clean_slots: List[np.ndarray] = []
        clean_packed: List[np.ndarray] = []
        clean_bounds: List[int] = [0]

        done_names: List[str] = []

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_process_single_song, sd): sd for sd in batch}
            for fut in as_completed(futs):
                sd = futs[fut]
                done_names.append(sd.name)
                try:
                    s_feats, c_recs, phr = fut.result()
                    if not c_recs:
                        continue
                    base_f = len(shard_feats)
                    for fa in s_feats:
                        shard_feats.append(fa)
                        feat_bounds.append(feat_bounds[-1] + fa.shape[0])
                    for lf_idx, d_idx, is_v3, masks, c_seq in c_recs:
                        f_abs = base_f + lf_idx
                        chart_feat_idx.append(f_abs)
                        chart_diff.append(d_idx)
                        chart_is_v3.append(is_v3)
                        chart_masks.append(masks)
                        chart_bounds.append(chart_bounds[-1] + len(masks))
                        if c_seq is not None:
                            s_arr, p_arr = c_seq
                            clean_feat_idx.append(f_abs)
                            clean_diff.append(d_idx)
                            clean_is_v3.append(is_v3)
                            clean_slots.append(s_arr)
                            clean_packed.append(p_arr)
                            clean_bounds.append(clean_bounds[-1] + len(s_arr))
                    for d, plist in phr.items():
                        pm = phrases_map[d]
                        for p in plist:
                            if len(pm) < max_phrases * 2 and p.notes not in pm:
                                pm[p.notes] = p
                            elif getattr(p, "is_v3", False) and p.notes in pm and not getattr(pm[p.notes], "is_v3", False):
                                pm[p.notes] = p
                except Exception as exc:
                    print(f"  Warn {sd.name}: {exc}", flush=True)

        if chart_masks:
            shard_path = shards_dir / f"shard_{shard_idx:05d}.npz"
            c_slots_cat = np.concatenate(clean_slots, axis=0) if clean_slots else np.empty((0,), dtype=np.uint16)
            c_pack_cat = np.concatenate(clean_packed, axis=0) if clean_packed else np.empty((0,), dtype=np.uint16)
            np.savez(
                shard_path,
                feats=np.concatenate(shard_feats, axis=0),
                feat_bounds=np.array(feat_bounds, dtype=np.int64),
                chart_feat_idx=np.array(chart_feat_idx, dtype=np.int32),
                chart_diff=np.array(chart_diff, dtype=np.uint8),
                chart_is_v3=np.array(chart_is_v3, dtype=np.uint8),
                chart_masks=np.concatenate(chart_masks, axis=0),
                chart_bounds=np.array(chart_bounds, dtype=np.int64),
                clean_feat_idx=np.array(clean_feat_idx, dtype=np.int32),
                clean_diff=np.array(clean_diff, dtype=np.uint8),
                clean_is_v3=np.array(clean_is_v3, dtype=np.uint8),
                clean_slots=c_slots_cat,
                clean_packed=c_pack_cat,
                clean_bounds=np.array(clean_bounds, dtype=np.int64),
            )
            shard_idx += 1

        with open(processed_log, "a", encoding="utf-8") as f:
            for nm in done_names:
                f.write(nm + "\n")

        done_total = len(processed) + batch_start + len(batch)
        elapsed = time.time() - t0
        rate = (batch_start + len(batch)) / max(1e-3, elapsed)
        eta_min = (len(todo_dirs) - (batch_start + len(batch))) / max(0.1, rate) / 60.0
        print(
            f"  Batch {done_total}/{len(all_dirs)} | Shards: {shard_idx} | {rate:.2f} songs/s | ETA: {eta_min:.1f} min",
            flush=True,
        )

        if shard_idx % 5 == 0 or (batch_start + songs_per_shard) >= len(todo_dirs):
            capped = {d: _cap_phrases_stratified(list(pm.values()), max_phrases) for d, pm in phrases_map.items()}
            with gzip.open(partial_phrases_p, "wb") as f:
                pickle.dump(capped, f, protocol=pickle.HIGHEST_PROTOCOL)
            phrases_map = {d: {p.notes: p for p in plist} for d, plist in capped.items()}

        del shard_feats, chart_masks, clean_slots, clean_packed
        gc.collect()

    final_phrases = {d: _cap_phrases_stratified(list(pm.values()), max_phrases) for d, pm in phrases_map.items()}
    save_phrase_bank(final_phrases, PHRASE_BANK_PATH)
    for d, plist in final_phrases.items():
        v3_n = sum(1 for p in plist if getattr(p, "is_v3", False))
        print(f"  Final PhraseBank [{d}]: {len(plist)} (v3={v3_n})", flush=True)
    print(f"Saved phrase bank: {PHRASE_BANK_PATH} ({PHRASE_BANK_PATH.stat().st_size / (1024*1024):.2f} MB)", flush=True)


def _sample_shard_windows(
    shard_path: Path,
    win: int = 128,
    rng: Optional[random.Random] = None,
    oversample_v3: bool = True,
    max_feat_cols: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample long 32-beat windows (win=128) with v3 oversampling for arc/chain supervision."""
    data = np.load(shard_path)
    feats = data["feats"]
    if max_feat_cols is not None and feats.shape[1] > max_feat_cols:
        feats = feats[:, :max_feat_cols]
    feat_bounds = data["feat_bounds"]
    c_fidx = data["chart_feat_idx"]
    c_diff = data["chart_diff"]
    c_v3 = data["chart_is_v3"]
    c_masks = data["chart_masks"]
    c_bounds = data["chart_bounds"]

    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    v3_list: List[int] = []

    r = rng or random.Random()
    diff_eye = np.eye(3, dtype=np.float32)

    for ci in range(len(c_fidx)):
        fi = int(c_fidx[ci])
        f0, f1 = int(feat_bounds[fi]), int(feat_bounds[fi + 1])
        m0, m1 = int(c_bounds[ci]), int(c_bounds[ci + 1])
        length = min(f1 - f0, m1 - m0)
        if length < win:
            continue
        f_song = feats[f0 : f0 + length].astype(np.float32)
        m_chart = c_masks[m0 : m0 + length]
        d_oh = np.broadcast_to(diff_eye[int(c_diff[ci])], (length, 3))
        is_v3 = int(c_v3[ci])

        base_win = max(2, min(16, length // 96))
        n_win = min(64, base_win * 5) if (oversample_v3 and is_v3 == 1) else base_win
        for _ in range(n_win):
            s = r.randint(0, length - win)
            mw = m_chart[s : s + win]
            hits = (mw & 1).sum()
            if hits < 5:
                continue
            xw = np.concatenate([f_song[s : s + win], d_oh[s : s + win]], axis=1)
            yw = ((mw[:, None] >> _BITS) & 1).astype(np.float32)
            x_list.append(xw)
            y_list.append(yw)
            v3_list.append(is_v3)

    if not x_list:
        return (
            np.empty((0, win, int(feats.shape[1]) + 3), dtype=np.float32),
            np.empty((0, win, TARGET_DIM), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    X = np.stack(x_list, axis=0)
    Y = np.stack(y_list, axis=0)
    V3 = np.array(v3_list, dtype=np.float32)
    perm = np.random.permutation(len(X))
    return X[perm], Y[perm], V3[perm]


def _lr_warmup_cosine(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if total_steps <= 1:
        return 1.0
    if step < warmup_steps:
        return max(0.05, float(step + 1) / float(max(1, warmup_steps)))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _score_demucs_candidate(song_dir: Path) -> Optional[Tuple[float, str]]:
    """Ultra-fast metadata & header check to rank v3 & rich modern Standard songs for Demucs training."""
    info_p = song_dir / "Info.dat"
    if not info_p.is_file():
        info_p = song_dir / "info.dat"
    if not info_p.is_file():
        return None
    try:
        info = json.loads(info_p.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    base_bpm = float(info.get("_beatsPerMinute", 0.0))
    if base_bpm <= 20.0:
        return None
    song_fn = info.get("_songFilename")
    if not song_fn:
        return None
    audio_p = song_dir / song_fn
    if not audio_p.is_file() or audio_p.stat().st_size < 500_000:
        return None

    valid_diffs = 0
    has_v3 = False
    clean_bonus = 0.0
    for s in info.get("_difficultyBeatmapSets", []):
        if s.get("_beatmapCharacteristicName") != "Standard":
            continue
        for x in s.get("_difficultyBeatmaps", []):
            diff = x.get("_difficulty")
            if diff not in ("Hard", "Expert", "ExpertPlus"):
                continue
            reqs = x.get("_customData", {}).get("_requirements", [])
            if any(r in ("Noodle Extensions", "Mapping Extensions") for r in reqs):
                continue
            bm_p = song_dir / x.get("_beatmapFilename", "")
            if not bm_p.is_file() or bm_p.stat().st_size < 12_000:
                continue
            valid_diffs += 1
            try:
                with open(bm_p, "r", encoding="utf-8-sig", errors="ignore") as bf:
                    head = bf.read(400)
                if "colorNotes" in head or '"version":"3' in head or '"version": "3' in head:
                    has_v3 = True
                    if '"sliders"' in head or '"burstSliders"' in head:
                        clean_bonus += 10.0
            except Exception:
                pass

    if valid_diffs == 0:
        return None
    # Higher BeatSaver hex folder keys indicate newer, cleaner modern mapping standards
    prefix = song_dir.name.split(" ", 1)[0]
    recency = 0.0
    if len(prefix) <= 6 and all(ch in "0123456789abcdefABCDEF" for ch in prefix):
        recency = min(18.0, int(prefix, 16) / 20000.0)
    score = (120.0 if has_v3 else 0.0) + valid_diffs * 6.0 + clean_bonus + recency
    return score, song_dir.name


def _folder_recency_key(song_dir: Path) -> Tuple[int, str]:
    prefix = song_dir.name.split(" ", 1)[0]
    if len(prefix) <= 6 and all(ch in "0123456789abcdefABCDEF" for ch in prefix):
        return (int(prefix, 16), song_dir.name)
    return (-1, song_dir.name)


def _select_demucs_candidates(levels_dir: Path, max_songs: int = 3000, workers: int = 16) -> List[Path]:
    """Rank newest BeatSaver folders first in RAM, then verify headers cleanly without HDD seek thrash."""
    all_dirs = [Path(e.path) for e in os.scandir(levels_dir) if e.is_dir()]
    all_dirs.sort(key=_folder_recency_key, reverse=True)
    probe_limit = min(len(all_dirs), max(max_songs * 5, 240))
    probe_dirs = all_dirs[:probe_limit]
    scan_workers = min(4, max(1, workers))
    print(
        f"Scanning top {len(probe_dirs)}/{len(all_dirs)} folders (newest first, workers={scan_workers}) "
        f"to select {max_songs} songs for Demucs...",
        flush=True,
    )
    scored: List[Tuple[float, str]] = []
    seen_cnt = 0
    with ThreadPoolExecutor(max_workers=scan_workers) as ex:
        for res in ex.map(_score_demucs_candidate, probe_dirs, chunksize=32):
            seen_cnt += 1
            if res is not None:
                scored.append(res)
            if seen_cnt % 3000 == 0:
                print(f"  Scan progress: {seen_cnt}/{len(probe_dirs)} ({len(scored)} valid)...", flush=True)
    scored.sort(key=lambda t: (-t[0], t[1]))
    chosen = [levels_dir / name for _, name in scored[:max_songs]]
    v3_est = sum(1 for sc, _ in scored[:max_songs] if sc >= 100.0)
    print(f"Selected {len(chosen)} songs (v3 priority={v3_est}, clean v2={len(chosen) - v3_est})", flush=True)
    return chosen


def _separate_song_gpu_16k(
    model, source_names: List[str], stereo: np.ndarray, device: str = "cuda"
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Run local htdemucs GPU AMP stem separation + GPU 16kHz downsample -> (stems_16k, full_16k)."""
    import torch.nn.functional as F
    from demucs.apply import apply_model

    n_samples = stereo.shape[1]
    mix = torch.from_numpy(stereo).float()
    ref_mean = mix.mean(dim=0, keepdim=True)
    mean_val = float(ref_mean.mean())
    std_val = float(ref_mean.std()) + 1e-8
    use_cuda = device == "cuda"

    def _to_16k_gpu(t_2d: torch.Tensor) -> np.ndarray:
        t16 = max(1, int(round(t_2d.shape[-1] * TARGET_SR / 44100.0)))
        blur = F.avg_pool1d(t_2d.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
        return F.interpolate(blur.unsqueeze(0), size=t16, mode="linear", align_corners=False)[0].cpu().numpy()

    chunk_len = 180 * 44100
    overlap_len = 2 * 44100
    step_len = chunk_len - overlap_len
    if n_samples <= chunk_len:
        starts = [0]
    else:
        starts = list(range(0, n_samples, step_len))
        if len(starts) > 1 and (n_samples - starts[-1]) < overlap_len:
            starts.pop()

    target_total_16k = max(1, int(round(n_samples * TARGET_SR / 44100.0)))
    if len(starts) == 1:
        chunk = mix
        pad_tail = 0
        if chunk.shape[1] < 44100 * 2:
            pad_tail = 44100 * 2 - chunk.shape[1]
            chunk = F.pad(chunk, (0, pad_tail))
        chunk_dev = ((chunk - mean_val) / std_val).unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_cuda):
            sep = apply_model(
                model, chunk_dev, shifts=0, split=True, overlap=0.10, progress=False, device=device
            )[0]
        sep_m = sep.float().mean(dim=1) * std_val + mean_val
        if pad_tail > 0:
            sep_m = sep_m[:, :-pad_tail]
        stems_np = _to_16k_gpu(sep_m)
        full_16k = _to_16k_gpu(mix.mean(dim=0, keepdim=True).to(device))[0]
        return {name: stems_np[i] for i, name in enumerate(source_names)}, full_16k

    out_stems = np.zeros((len(source_names), target_total_16k), dtype=np.float32)
    weight_sum = np.zeros(target_total_16k, dtype=np.float32)
    total_chunks = len(starts)

    for idx, start in enumerate(starts):
        end = n_samples if idx == total_chunks - 1 else min(n_samples, start + chunk_len)
        chunk = mix[:, start:end]
        pad_tail = 0
        if chunk.shape[1] < 44100 * 2:
            pad_tail = 44100 * 2 - chunk.shape[1]
            chunk = F.pad(chunk, (0, pad_tail))
        chunk_dev = ((chunk - mean_val) / std_val).unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_cuda):
            sep = apply_model(
                model, chunk_dev, shifts=0, split=True, overlap=0.10, progress=False, device=device
            )[0]
        sep_m = sep.float().mean(dim=1) * std_val + mean_val
        if pad_tail > 0:
            sep_m = sep_m[:, :-pad_tail]
        seg_np = _to_16k_gpu(sep_m)

        s16 = int(round(start * TARGET_SR / 44100.0))
        e16 = min(target_total_16k, s16 + seg_np.shape[1])
        use_len = e16 - s16
        if use_len <= 0:
            continue
        seg_np = seg_np[:, :use_len]
        win = np.ones(use_len, dtype=np.float32)
        ov16 = int(round(overlap_len * TARGET_SR / 44100.0))
        if idx > 0:
            f_in = min(ov16, use_len)
            win[:f_in] = np.linspace(0.0, 1.0, f_in, dtype=np.float32)
        if idx < total_chunks - 1:
            f_out = min(ov16, use_len)
            win[-f_out:] = np.linspace(1.0, 0.0, f_out, dtype=np.float32)
        out_stems[:, s16:e16] += seg_np * win[None, :]
        weight_sum[s16:e16] += win

    out_stems /= np.maximum(weight_sum[None, :], 1e-6)
    full_16k = _to_16k_gpu(mix.mean(dim=0, keepdim=True).to(device))[0]
    return {name: out_stems[i] for i, name in enumerate(source_names)}, full_16k


def _build_song_demucs_records(
    stems_16k: Dict[str, np.ndarray],
    full_16k: np.ndarray,
    base_bpm: float,
    offset_sec: float,
    approx_beats: float,
    charts: List[Tuple[str, dict]],
):
    """Compute 66-ch (30 stem + 24 Mel + 12 Chroma) features, 8-target masks, and clean note tokens."""
    song_feats: List[np.ndarray] = []
    recs: List[Tuple[int, int, int, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]] = []
    base_feat_idx: Optional[int] = None

    def _compute_66ch(tb_len: float, bpm_ev: Optional[List[Tuple[float, float]]]) -> np.ndarray:
        f30 = extract_stem_grid_features(
            stems_16k, TARGET_SR, base_bpm, tb_len, bpm_ev, offset_sec, full_mono=full_16k
        )
        f36 = extract_flow_mel_chroma(
            stems_16k, TARGET_SR, base_bpm, tb_len, bpm_ev, offset_sec
        )
        m_len = min(f30.shape[0], f36.shape[0])
        return np.concatenate([f30[:m_len], f36[:m_len]], axis=1).astype(np.float16)

    for diff, bm in charts:
        notes, bombs, arc_starts, chains, bpm_changes, is_v3 = _parse_chart_elements(bm)
        if len(notes) < 50:
            continue
        max_note_b = notes[-1][0]
        total_beats = min(max_note_b + 4.0, approx_beats * 1.35)
        if total_beats < 16.0:
            continue

        if bpm_changes:
            feats = _compute_66ch(total_beats, bpm_changes)
            feat_idx = len(song_feats)
            song_feats.append(feats)
        else:
            if base_feat_idx is None:
                max_b = max(approx_beats, total_beats)
                feats = _compute_66ch(max_b, None)
                base_feat_idx = len(song_feats)
                song_feats.append(feats)
            elif int(np.floor(total_beats / 0.25)) > song_feats[base_feat_idx].shape[0]:
                feats = _compute_66ch(total_beats, None)
                song_feats[base_feat_idx] = feats
            feat_idx = base_feat_idx
            feats = song_feats[feat_idx]

        n_slots = min(feats.shape[0], max(1, int(np.floor(total_beats / 0.25))))
        targets = np.zeros((n_slots, TARGET_DIM), dtype=np.uint8)
        by_slot: Dict[int, List[Tuple[int, int, int, int]]] = {}
        for b, x, y, c, d in notes:
            if b < 0.0:
                continue
            si = int(round(b * 4.0))
            if 0 <= si < n_slots:
                by_slot.setdefault(si, []).append((x, y, c, d))

        prev_hands: Optional[set] = None
        for si in sorted(by_slot.keys()):
            items = by_slot[si]
            hands = {it[2] for it in items}
            targets[si, 0] = 1
            if len(hands) >= 2:
                targets[si, 1] = 1
            elif prev_hands is not None and len(prev_hands) == 1 and hands == prev_hands:
                targets[si, 2] = 1
            if any(it[1] == 2 for it in items):
                targets[si, 6] = 1
            if any(it[0] in (0, 3) for it in items):
                targets[si, 7] = 1
            prev_hands = hands

        for ab in arc_starts:
            si = int(round(ab * 4.0))
            if 0 <= si < n_slots:
                targets[si, 3] = 1
        for cb in chains:
            si = int(round(cb * 4.0))
            if 0 <= si < n_slots:
                targets[si, 4] = 1
        for bb in bombs:
            si = int(round(bb * 4.0))
            if 0 <= si < n_slots:
                targets[si, 5] = 1

        masks = np.sum(targets * (1 << _BITS), axis=1).astype(np.uint8)
        clean_seq = _pack_clean_note_sequence(notes, n_slots)
        recs.append((feat_idx, DIFF_INDEX[diff], 1 if is_v3 else 0, masks, clean_seq))

    return song_feats, recs


def _load_song_charts_and_audio_44k(song_dir: Path):
    """Parse beatmaps and decode 44.1 kHz stereo audio for GPU Demucs batching."""
    info_p = song_dir / "Info.dat"
    if not info_p.is_file():
        info_p = song_dir / "info.dat"
    if not info_p.is_file():
        return None
    try:
        info = json.loads(info_p.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    base_bpm = float(info.get("_beatsPerMinute", 0.0))
    if base_bpm <= 20.0:
        return None
    song_fn = info.get("_songFilename")
    if not song_fn:
        return None
    audio_path = song_dir / song_fn
    if not audio_path.is_file():
        return None
    offset_sec = float(info.get("_songTimeOffset", 0.0))

    charts: List[Tuple[str, dict]] = []
    for s in info.get("_difficultyBeatmapSets", []):
        if s.get("_beatmapCharacteristicName") != "Standard":
            continue
        for x in s.get("_difficultyBeatmaps", []):
            diff = x.get("_difficulty")
            if diff not in ("Hard", "Expert", "ExpertPlus"):
                continue
            reqs = x.get("_customData", {}).get("_requirements", [])
            if any(r in ("Noodle Extensions", "Mapping Extensions") for r in reqs):
                continue
            bm_p = song_dir / x.get("_beatmapFilename", "")
            if not bm_p.is_file():
                continue
            try:
                bm = json.loads(bm_p.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            charts.append((diff, bm))

    if not charts:
        return None
    try:
        stereo = decode_audio_stereo(audio_path, sample_rate=44100)
    except Exception:
        return None
    dur_sec = stereo.shape[1] / 44100.0
    approx_beats = dur_sec * (base_bpm / 60.0)
    if dur_sec < 10.0 or approx_beats < 16.0 or approx_beats > 2400.0:
        return None
    return song_dir.name, base_bpm, offset_sec, approx_beats, stereo, charts


def extract_demucs_shards(
    levels_dir: Path,
    cache_dir: Path,
    max_demucs_songs: int = 3000,
    songs_per_shard: int = 50,
    workers: int = 16,
    resume: bool = True,
) -> None:
    """Extract 30-channel Demucs-separated stem shards on RTX 4070 Ti with full checkpoint/resume."""
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = cache_dir / "demucs_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    sel_log = cache_dir / "demucs_selected.txt"
    proc_log = cache_dir / "demucs_processed.txt"

    if resume and sel_log.is_file():
        selected = [levels_dir / line.strip() for line in sel_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        selected = _select_demucs_candidates(levels_dir, max_songs=max_demucs_songs, workers=workers)
        sel_log.write_text("\n".join(p.name for p in selected) + "\n", encoding="utf-8")

    done_set: Set[str] = set()
    if resume and proc_log.is_file():
        done_set = {line.strip() for line in proc_log.read_text(encoding="utf-8").splitlines() if line.strip()}

    todo = [p for p in selected if p.name not in done_set]
    print(f"Demucs extraction: selected={len(selected)} | done={len(done_set)} | remaining={len(todo)}", flush=True)
    if not todo:
        return

    _ensure_openunmix_stub()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load_local_htdemucs(device=device)
    source_names = list(model.sources)
    print(f"Loaded local htdemucs on {device} (sources={source_names})", flush=True)

    existing_shards = sorted(shards_dir.glob("shard_*.npz"))
    shard_idx = len(existing_shards)

    decode_ex = ThreadPoolExecutor(max_workers=4)
    feat_ex = ThreadPoolExecutor(max_workers=6)
    batches = [todo[b_start : b_start + songs_per_shard] for b_start in range(0, len(todo), songs_per_shard)]
    next_batch_futs = [decode_ex.submit(_load_song_charts_and_audio_44k, sd) for sd in batches[0]] if batches else []

    processed_here = 0
    try:
        for b_idx, batch_dirs in enumerate(batches):
            cur_futs = next_batch_futs
            if b_idx + 1 < len(batches):
                next_batch_futs = [decode_ex.submit(_load_song_charts_and_audio_44k, sd) for sd in batches[b_idx + 1]]
            else:
                next_batch_futs = []

            feat_futs = []
            done_names: List[str] = []

            for sd, dfut in zip(batch_dirs, cur_futs):
                done_names.append(sd.name)
                try:
                    item = dfut.result()
                except Exception:
                    item = None
                if item is None:
                    continue
                _, base_bpm, offset_sec, approx_beats, stereo, charts = item
                try:
                    stems_16k, full_16k = _separate_song_gpu_16k(model, source_names, stereo, device=device)
                    feat_futs.append(
                        feat_ex.submit(
                            _build_song_demucs_records, stems_16k, full_16k, base_bpm, offset_sec, approx_beats, charts
                        )
                    )
                except Exception as exc:
                    print(f"  Demucs warn {sd.name}: {exc}", flush=True)

            shard_feats: List[np.ndarray] = []
            feat_bounds: List[int] = [0]
            chart_feat_idx: List[int] = []
            chart_diff: List[int] = []
            chart_is_v3: List[int] = []
            chart_masks: List[np.ndarray] = []
            chart_bounds: List[int] = [0]

            clean_feat_idx: List[int] = []
            clean_diff: List[int] = []
            clean_is_v3: List[int] = []
            clean_slots: List[np.ndarray] = []
            clean_packed: List[np.ndarray] = []
            clean_bounds: List[int] = [0]

            for ff in feat_futs:
                try:
                    s_feats, recs = ff.result()
                except Exception as exc:
                    print(f"  Feat warn: {exc}", flush=True)
                    continue
                if not recs:
                    continue
                base_f = len(shard_feats)
                for fa in s_feats:
                    shard_feats.append(fa)
                    feat_bounds.append(feat_bounds[-1] + fa.shape[0])
                for lf_idx, d_idx, is_v3, masks, c_seq in recs:
                    f_abs = base_f + lf_idx
                    chart_feat_idx.append(f_abs)
                    chart_diff.append(d_idx)
                    chart_is_v3.append(is_v3)
                    chart_masks.append(masks)
                    chart_bounds.append(chart_bounds[-1] + len(masks))
                    if c_seq is not None:
                        s_arr, p_arr = c_seq
                        clean_feat_idx.append(f_abs)
                        clean_diff.append(d_idx)
                        clean_is_v3.append(is_v3)
                        clean_slots.append(s_arr)
                        clean_packed.append(p_arr)
                        clean_bounds.append(clean_bounds[-1] + len(s_arr))

            if chart_masks:
                shard_path = shards_dir / f"shard_{shard_idx:05d}.npz"
                c_slots_cat = np.concatenate(clean_slots, axis=0) if clean_slots else np.empty((0,), dtype=np.uint16)
                c_pack_cat = np.concatenate(clean_packed, axis=0) if clean_packed else np.empty((0,), dtype=np.uint16)
                np.savez(
                    shard_path,
                    feats=np.concatenate(shard_feats, axis=0),
                    feat_bounds=np.array(feat_bounds, dtype=np.int64),
                    chart_feat_idx=np.array(chart_feat_idx, dtype=np.int32),
                    chart_diff=np.array(chart_diff, dtype=np.uint8),
                    chart_is_v3=np.array(chart_is_v3, dtype=np.uint8),
                    chart_masks=np.concatenate(chart_masks, axis=0),
                    chart_bounds=np.array(chart_bounds, dtype=np.int64),
                    clean_feat_idx=np.array(clean_feat_idx, dtype=np.int32),
                    clean_diff=np.array(clean_diff, dtype=np.uint8),
                    clean_is_v3=np.array(clean_is_v3, dtype=np.uint8),
                    clean_slots=c_slots_cat,
                    clean_packed=c_pack_cat,
                    clean_bounds=np.array(clean_bounds, dtype=np.int64),
                )
                shard_idx += 1

            with open(proc_log, "a", encoding="utf-8") as f:
                for nm in done_names:
                    f.write(nm + "\n")

            processed_here += len(batch_dirs)
            done_n = len(done_set) + processed_here
            elapsed = time.time() - t0
            rate = processed_here / max(1e-3, elapsed)
            eta_min = (len(todo) - processed_here) / max(1e-3, rate) / 60.0
            print(
                f"  [Demucs] {done_n}/{len(selected)} | Shards: {shard_idx} | {rate:.2f} songs/s | ETA: {eta_min:.1f} min",
                flush=True,
            )
            del feat_futs, shard_feats, chart_masks
            gc.collect()
    finally:
        decode_ex.shutdown(wait=False)
        feat_ex.shutdown(wait=True)

    if device == "cuda":
        del model
        torch.cuda.empty_cache()


def train_from_shards(
    cache_dir: Path,
    arch: str = "transformer_gru",
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 6e-4,
    win: int = 128,
    use_demucs_shards: bool = False,
) -> None:
    """Train 8-target RhythmTransformerGRU on GPU AMP (supports 30-ch Demucs shards or 22-ch full-mix shards)."""
    shards_dir = (cache_dir / "demucs_shards") if use_demucs_shards else (cache_dir / "shards")
    if not shards_dir.is_dir() or not list(shards_dir.glob("shard_*.npz")):
        shards_dir = (cache_dir / "demucs_shards") if (cache_dir / "demucs_shards").is_dir() else (cache_dir / "shards")
    shards = sorted(shards_dir.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No .npz shards found in {shards_dir}")

    sample_feats = np.load(shards[0])["feats"]
    feat_dim = min(int(sample_feats.shape[1]), STEM_FEATURE_DIM) if use_demucs_shards else int(sample_feats.shape[1])
    in_dim = feat_dim + 3

    device = get_device()
    use_cuda = device.type == "cuda"
    print(f"Training {arch} (feat_dim={feat_dim}, in_dim={in_dim}, 8 targets, win={win}) on {device} across {len(shards)} shards...", flush=True)

    rng = random.Random(42)
    shuffled = list(shards)
    rng.shuffle(shuffled)
    if len(shuffled) >= 8:
        val_count = max(1, min(10, int(round(len(shuffled) * 0.08))))
        val_shards = shuffled[:val_count]
        train_shards = shuffled[val_count:]
    else:
        val_shards = [shuffled[-1]] if len(shuffled) > 1 else []
        train_shards = shuffled[:-1] if len(shuffled) > 1 else shuffled

    if arch == "transformer_gru":
        model: nn.Module = RhythmTransformerGRU(
            in_dim=in_dim, hidden_dim=384, num_layers=3, nhead=8, attn_layers=4, out_dim=TARGET_DIM
        )
        cfg_meta = {
            "arch": "transformer_gru",
            "in_dim": in_dim,
            "hidden_dim": 384,
            "num_layers": 3,
            "nhead": 8,
            "attn_layers": 4,
            "out_dim": TARGET_DIM,
        }
    else:
        model = RhythmBiGRU(in_dim=in_dim, hidden_dim=96, num_layers=2, out_dim=TARGET_DIM)
        cfg_meta = {"arch": "bigru", "in_dim": in_dim, "hidden_dim": 96, "num_layers": 2, "out_dim": TARGET_DIM}

    print(f"Rhythm model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)

    # [hit, double, same_hand, arc_start, chain, bomb, high_row, outer_lane]
    pos_weight = torch.tensor([1.0, 2.5, 2.8, 3.5, 4.5, 5.0, 1.8, 1.4], dtype=torch.float32, device=device)
    raw_bce = nn.BCEWithLogitsLoss(reduction="none")
    weighted_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    val_rng = random.Random(999)
    val_batches: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for sp in val_shards:
        vx, vy, vv3 = _sample_shard_windows(sp, win=win, rng=val_rng, oversample_v3=True, max_feat_cols=feat_dim)
        if len(vx) > 0:
            val_batches.append((vx, vy, vv3))

    # Count actual steps in first epoch to calibrate exact cosine LR schedule
    est_batches_per_epoch = max(1, len(train_shards) * (14 if use_demucs_shards else 28))
    total_steps = max(10, epochs * est_batches_per_epoch)
    warmup_steps = max(10, int(0.06 * total_steps))
    global_step = 0
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        ep_steps = 0
        model.train()
        rng.shuffle(train_shards)
        tr_loss = 0.0
        tr_n = 0

        for s_idx, sp in enumerate(train_shards):
            X_np, Y_np, V3_np = _sample_shard_windows(sp, win=win, rng=rng, oversample_v3=True, max_feat_cols=feat_dim)
            if len(X_np) == 0:
                continue

            for i in range(0, len(X_np), batch_size):
                cur_lr = lr * _lr_warmup_cosine(global_step, total_steps, warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                bx = torch.from_numpy(X_np[i : i + batch_size]).to(device, non_blocking=True)
                by = torch.from_numpy(Y_np[i : i + batch_size]).to(device, non_blocking=True)
                bv3 = torch.from_numpy(V3_np[i : i + batch_size]).to(device, non_blocking=True)

                loss_mask = torch.ones_like(by)
                loss_mask[:, :, 3] = bv3[:, None]
                loss_mask[:, :, 4] = bv3[:, None]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    logits = model(bx)
                    pt = torch.exp(-raw_bce(logits, by))
                    focal_mod = (1.0 - pt) ** 1.5
                    focal_loss = focal_mod * weighted_bce(logits, by) * loss_mask
                    loss = focal_loss.sum() / torch.clamp(loss_mask.sum(), min=1.0)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                bs = bx.size(0)
                tr_loss += float(loss.item()) * bs
                tr_n += bs
                global_step += 1
                ep_steps += 1

            if (s_idx + 1) % max(5, len(train_shards) // 5) == 0 or (s_idx + 1) == len(train_shards):
                print(
                    f"  [Rhythm] Epoch {epoch:2d}/{epochs} | shard {s_idx + 1}/{len(train_shards)} | "
                    f"lr={cur_lr:.2e} | loss={tr_loss / max(1, tr_n):.4f} ({time.time() - ep_t0:.1f}s)",
                    flush=True,
                )

        if epoch == 1 and ep_steps > 0:
            total_steps = max(global_step + 1, epochs * ep_steps)

        model.eval()
        va_loss = 0.0
        va_n = 0
        with torch.no_grad():
            for vx, vy, vv3 in val_batches:
                for i in range(0, len(vx), batch_size):
                    bx = torch.from_numpy(vx[i : i + batch_size]).to(device)
                    by = torch.from_numpy(vy[i : i + batch_size]).to(device)
                    bv3 = torch.from_numpy(vv3[i : i + batch_size]).to(device)
                    loss_mask = torch.ones_like(by)
                    loss_mask[:, :, 3] = bv3[:, None]
                    loss_mask[:, :, 4] = bv3[:, None]
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        logits = model(bx)
                        pt = torch.exp(-raw_bce(logits, by))
                        focal_loss = ((1.0 - pt) ** 1.5) * weighted_bce(logits, by) * loss_mask
                        loss = focal_loss.sum() / torch.clamp(loss_mask.sum(), min=1.0)
                    va_loss += float(loss.item()) * bx.size(0)
                    va_n += bx.size(0)

        mean_tr = tr_loss / max(1, tr_n)
        mean_va = (va_loss / va_n) if va_n > 0 else mean_tr
        print(f"==> [Rhythm] Epoch {epoch:2d}/{epochs} DONE | train={mean_tr:.4f} | val={mean_va:.4f} | {time.time() - ep_t0:.1f}s", flush=True)

        if mean_va <= best_val:
            best_val = mean_va
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save({**cfg_meta, "model_state": cpu_state, "val_loss": best_val}, MODEL_PATH)
            print(f"    Saved best Rhythm checkpoint -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / (1024*1024):.2f} MB)", flush=True)


def _sample_multihand_windows(
    shard_path: Path,
    seq_len: int = 64,
    rng: Optional[random.Random] = None,
):
    """Build bidirectional multi-hand (L+R simultaneous) event windows from Demucs/clean shards."""
    data = np.load(shard_path)
    if "clean_feat_idx" not in data or len(data["clean_feat_idx"]) == 0:
        return None

    feats = data["feats"]
    feat_bounds = data["feat_bounds"]
    cl_fidx = data["clean_feat_idx"]
    cl_diff = data["clean_diff"]
    cl_v3 = data["clean_is_v3"] if "clean_is_v3" in data else np.zeros(len(cl_fidx), dtype=np.uint8)
    cl_slots = data["clean_slots"]
    cl_packed = data["clean_packed"]
    cl_bounds = data["clean_bounds"]

    r = rng or random.Random()
    dp_list, dn_list, bs_list, dbl_list = [], [], [], []
    df_list, af_list = [], []
    th_list, tlc_list, tld_list, trc_list, trd_list = [], [], [], [], []

    for ci in range(len(cl_fidx)):
        fi = int(cl_fidx[ci])
        f0, f1 = int(feat_bounds[fi]), int(feat_bounds[fi + 1])
        n0, n1 = int(cl_bounds[ci]), int(cl_bounds[ci + 1])
        if n1 - n0 < seq_len + 4 or f1 - f0 < 16:
            continue

        slots = cl_slots[n0:n1].astype(np.int64)
        packed = cl_packed[n0:n1].astype(np.int64)
        song_feats = feats[f0:f1]
        n_f = song_feats.shape[0]
        diff_id = int(cl_diff[ci])
        is_v3 = int(cl_v3[ci])

        cs = (packed >> 9) & 1
        xs = (packed >> 7) & 3
        ys = (packed >> 5) & 3
        ds = packed & 15
        cells = xs * 3 + ys

        # Group simultaneous L+R strikes into beat-synchronous events
        ev_slots_l: List[int] = []
        ev_dbl_l: List[int] = []
        ev_h_l: List[int] = []
        ev_lc_l: List[int] = []
        ev_ld_l: List[int] = []
        ev_rc_l: List[int] = []
        ev_rd_l: List[int] = []

        idx = 0
        m_notes = len(slots)
        while idx < m_notes:
            si = int(slots[idx])
            lc, ld = CELL_REST, DIR_REST
            rc, rd = CELL_REST, DIR_REST
            while idx < m_notes and int(slots[idx]) == si:
                if cs[idx] == 0 and lc == CELL_REST:
                    lc, ld = int(cells[idx]), int(ds[idx])
                elif cs[idx] == 1 and rc == CELL_REST:
                    rc, rd = int(cells[idx]), int(ds[idx])
                idx += 1
            if lc == CELL_REST and rc == CELL_REST:
                continue
            has_l = lc != CELL_REST
            has_r = rc != CELL_REST
            ev_slots_l.append(si)
            ev_dbl_l.append(1 if (has_l and has_r) else 0)
            ev_h_l.append(0 if has_l else 1)
            ev_lc_l.append(lc)
            ev_ld_l.append(ld)
            ev_rc_l.append(rc)
            ev_rd_l.append(rd)

        n_ev = len(ev_slots_l)
        if n_ev < seq_len + 2:
            continue

        ev_slots = np.array(ev_slots_l, dtype=np.int64)
        ev_dbl = np.array(ev_dbl_l, dtype=np.int64)
        ev_h = np.array(ev_h_l, dtype=np.int64)
        ev_lc = np.array(ev_lc_l, dtype=np.int64)
        ev_ld = np.array(ev_ld_l, dtype=np.int64)
        ev_rc = np.array(ev_rc_l, dtype=np.int64)
        ev_rd = np.array(ev_rd_l, dtype=np.int64)

        n_win = max(2, min(22, (n_ev // 40) * (2 if is_v3 else 1)))
        for _ in range(n_win):
            st = r.randint(0, n_ev - seq_len)
            en = st + seq_len
            ws = ev_slots[st:en]

            dp = np.empty(seq_len, dtype=np.int64)
            dn = np.empty(seq_len, dtype=np.int64)
            dp[0] = 16
            dn[-1] = 16
            for j in range(1, seq_len):
                dp[j] = quantize_dt_slots(int(ws[j] - ws[j - 1]))
            for j in range(seq_len - 1):
                dn[j] = quantize_dt_slots(int(ws[j + 1] - ws[j]))

            bs_arr = (ws % 16).astype(np.int64)
            df_arr = np.full(seq_len, diff_id, dtype=np.int64)
            af_arr = song_feats[np.clip(ws, 0, n_f - 1)]

            dp_list.append(dp)
            dn_list.append(dn)
            bs_list.append(bs_arr)
            dbl_list.append(ev_dbl[st:en])
            df_list.append(df_arr)
            af_list.append(af_arr)
            th_list.append(ev_h[st:en])
            tlc_list.append(ev_lc[st:en])
            tld_list.append(ev_ld[st:en])
            trc_list.append(ev_rc[st:en])
            trd_list.append(ev_rd[st:en])

    if not dp_list:
        return None
    perm = np.random.permutation(len(dp_list))
    return (
        np.stack(dp_list)[perm],
        np.stack(dn_list)[perm],
        np.stack(bs_list)[perm],
        np.stack(dbl_list)[perm],
        np.stack(df_list)[perm],
        np.stack(af_list)[perm],
        np.stack(th_list)[perm],
        np.stack(tlc_list)[perm],
        np.stack(tld_list)[perm],
        np.stack(trc_list)[perm],
        np.stack(trd_list)[perm],
    )


def _apply_maskgit_corruption(
    t_lc: torch.Tensor,
    t_ld: torch.Tensor,
    t_rc: torch.Tensor,
    t_rd: torch.Tensor,
    all_masked: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply MaskGIT cosine masking over L/R choreography tokens."""
    B, T = t_lc.shape
    device = t_lc.device
    if all_masked:
        mask = torch.ones((B, T), dtype=torch.bool, device=device)
    else:
        u = torch.rand((B, 1), device=device)
        ratio = torch.cos(u * (math.pi * 0.5))
        # Ensure ~15% completely masked scratch examples per batch
        scratch = torch.rand((B, 1), device=device) < 0.15
        ratio = torch.where(scratch, torch.ones_like(ratio), ratio)
        mask = torch.rand((B, T), device=device) < ratio

    lc_in = torch.where(mask, torch.full_like(t_lc, CELL_MASK), t_lc)
    ld_in = torch.where(mask, torch.full_like(t_ld, DIR_MASK), t_ld)
    rc_in = torch.where(mask, torch.full_like(t_rc, CELL_MASK), t_rc)
    rd_in = torch.where(mask, torch.full_like(t_rd, DIR_MASK), t_rd)
    return lc_in, ld_in, rc_in, rd_in


def train_flow_from_shards(
    cache_dir: Path,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 7e-4,
    seq_len: int = 64,
    use_demucs_shards: bool = True,
) -> None:
    """Train bidirectional MaskGIT MultiHandFlowTransformer on 66-ch stem+Mel+Chroma shards."""
    shards_dir = (cache_dir / "demucs_shards") if use_demucs_shards else (cache_dir / "shards")
    if not shards_dir.is_dir() or not list(shards_dir.glob("shard_*.npz")):
        shards_dir = (cache_dir / "demucs_shards") if (cache_dir / "demucs_shards").is_dir() else (cache_dir / "shards")
    shards = sorted(shards_dir.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No .npz shards found in {shards_dir}")

    sample_feats = np.load(shards[0])["feats"]
    audio_dim = int(sample_feats.shape[1])

    device = get_device()
    use_cuda = device.type == "cuda"
    print(f"Training MultiHandFlowTransformer (MaskGIT, audio_dim={audio_dim}, seq_len={seq_len}) on {device} across {len(shards)} shards...", flush=True)

    rng = random.Random(101)
    shuffled = list(shards)
    rng.shuffle(shuffled)
    val_count = max(1, min(10, int(round(len(shuffled) * 0.08)))) if len(shuffled) >= 8 else (1 if len(shuffled) > 1 else 0)
    val_shards = shuffled[:val_count]
    train_shards = shuffled[val_count:] if val_count > 0 else shuffled

    model = MultiHandFlowTransformer(
        audio_dim=audio_dim, d_model=320, nhead=8, num_layers=6, max_len=max(seq_len, 96)
    )
    print(f"MultiHandFlow model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    ce_none = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    def _masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid_cnt = mask.sum()
        if valid_cnt < 1:
            return logits.sum() * 0.0
        safe_t = torch.where(mask, target, torch.zeros_like(target))
        loss_map = ce_none(logits.reshape(-1, logits.size(-1)), safe_t.reshape(-1))
        return (loss_map * mask.reshape(-1).float()).sum() / valid_cnt.float()

    val_rng = random.Random(777)
    val_batches = []
    for sp in val_shards:
        vb = _sample_multihand_windows(sp, seq_len=seq_len, rng=val_rng)
        if vb is not None:
            val_batches.append(vb)

    est_batches_per_epoch = max(1, len(train_shards) * 16)
    total_steps = max(10, epochs * est_batches_per_epoch)
    warmup_steps = max(10, int(0.06 * total_steps))
    global_step = 0
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        ep_steps = 0
        model.train()
        rng.shuffle(train_shards)
        tr_loss = 0.0
        tr_n = 0

        for s_idx, sp in enumerate(train_shards):
            bt = _sample_multihand_windows(sp, seq_len=seq_len, rng=rng)
            if bt is None:
                continue
            dp_a, dn_a, bs_a, dbl_a, df_a, af_a, th_a, tlc_a, tld_a, trc_a, trd_a = bt
            n_tot = len(dp_a)

            for i in range(0, n_tot, batch_size):
                cur_lr = lr * _lr_warmup_cosine(global_step, total_steps, warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                sl = slice(i, i + batch_size)
                t_dp = torch.from_numpy(dp_a[sl]).to(device, non_blocking=True)
                t_dn = torch.from_numpy(dn_a[sl]).to(device, non_blocking=True)
                t_bs = torch.from_numpy(bs_a[sl]).to(device, non_blocking=True)
                t_dbl = torch.from_numpy(dbl_a[sl]).to(device, non_blocking=True)
                t_df = torch.from_numpy(df_a[sl]).to(device, non_blocking=True)
                t_af = torch.from_numpy(af_a[sl]).float().to(device, non_blocking=True)
                t_th = torch.from_numpy(th_a[sl]).to(device, non_blocking=True)
                t_lc = torch.from_numpy(tlc_a[sl]).to(device, non_blocking=True)
                t_ld = torch.from_numpy(tld_a[sl]).to(device, non_blocking=True)
                t_rc = torch.from_numpy(trc_a[sl]).to(device, non_blocking=True)
                t_rd = torch.from_numpy(trd_a[sl]).to(device, non_blocking=True)

                lc_in, ld_in, rc_in, rd_in = _apply_maskgit_corruption(t_lc, t_ld, t_rc, t_rd, all_masked=False)
                m_single = (t_dbl == 0)
                m_left = (t_lc < NUM_CELLS)
                m_right = (t_rc < NUM_CELLS)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    h_log, lc_log, ld_log, rc_log, rd_log = model(
                        lc_in, ld_in, rc_in, rd_in, t_dbl, t_dp, t_dn, t_bs, t_df, t_af
                    )
                    loss = (
                        0.85 * _masked_ce(h_log, t_th, m_single)
                        + 0.55 * _masked_ce(lc_log, t_lc, m_left)
                        + 0.50 * _masked_ce(ld_log, t_ld, m_left)
                        + 0.55 * _masked_ce(rc_log, t_rc, m_right)
                        + 0.50 * _masked_ce(rd_log, t_rd, m_right)
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                bs_cur = t_dp.size(0)
                tr_loss += float(loss.item()) * bs_cur
                tr_n += bs_cur
                global_step += 1
                ep_steps += 1

            if (s_idx + 1) % max(4, len(train_shards) // 5) == 0 or (s_idx + 1) == len(train_shards):
                print(
                    f"  [Flow] Epoch {epoch:2d}/{epochs} | shard {s_idx + 1}/{len(train_shards)} | "
                    f"lr={cur_lr:.2e} | loss={tr_loss / max(1, tr_n):.4f} ({time.time() - ep_t0:.1f}s)",
                    flush=True,
                )

        if epoch == 1 and ep_steps > 0:
            total_steps = max(global_step + 1, epochs * ep_steps)

        model.eval()
        va_loss = 0.0
        va_n = 0
        c1_ok = c3_ok = d1_ok = c_tot = 0
        h_ok = h_tot = 0
        with torch.no_grad():
            for bt in val_batches:
                dp_a, dn_a, bs_a, dbl_a, df_a, af_a, th_a, tlc_a, tld_a, trc_a, trd_a = bt
                for i in range(0, len(dp_a), batch_size):
                    sl = slice(i, i + batch_size)
                    t_dp = torch.from_numpy(dp_a[sl]).to(device)
                    t_dn = torch.from_numpy(dn_a[sl]).to(device)
                    t_bs = torch.from_numpy(bs_a[sl]).to(device)
                    t_dbl = torch.from_numpy(dbl_a[sl]).to(device)
                    t_df = torch.from_numpy(df_a[sl]).to(device)
                    t_af = torch.from_numpy(af_a[sl]).float().to(device)
                    t_th = torch.from_numpy(th_a[sl]).to(device)
                    t_lc = torch.from_numpy(tlc_a[sl]).to(device)
                    t_ld = torch.from_numpy(tld_a[sl]).to(device)
                    t_rc = torch.from_numpy(trc_a[sl]).to(device)
                    t_rd = torch.from_numpy(trd_a[sl]).to(device)

                    # Validate 100%-masked audio-driven prediction (zero ground-truth peeking!)
                    lc_in, ld_in, rc_in, rd_in = _apply_maskgit_corruption(t_lc, t_ld, t_rc, t_rd, all_masked=True)
                    m_single = (t_dbl == 0)
                    m_left = (t_lc < NUM_CELLS)
                    m_right = (t_rc < NUM_CELLS)

                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        h_log, lc_log, ld_log, rc_log, rd_log = model(
                            lc_in, ld_in, rc_in, rd_in, t_dbl, t_dp, t_dn, t_bs, t_df, t_af
                        )
                        loss = (
                            0.85 * _masked_ce(h_log, t_th, m_single)
                            + 0.55 * _masked_ce(lc_log, t_lc, m_left)
                            + 0.50 * _masked_ce(ld_log, t_ld, m_left)
                            + 0.55 * _masked_ce(rc_log, t_rc, m_right)
                            + 0.50 * _masked_ce(rd_log, t_rd, m_right)
                        )
                    va_loss += float(loss.item()) * t_dp.size(0)
                    va_n += t_dp.size(0)

                    # Accuracy diagnostics on masked audio-to-choreography prediction
                    h_ok += int(((h_log.argmax(-1) == t_th) & m_single).sum().item())
                    h_tot += int(m_single.sum().item())
                    for c_log, d_log, yc, yd, mk in (
                        (lc_log, ld_log, t_lc, t_ld, m_left),
                        (rc_log, rd_log, t_rc, t_rd, m_right),
                    ):
                        n_m = int(mk.sum().item())
                        if n_m > 0:
                            yc_m = yc[mk]
                            yd_m = yd[mk]
                            c_m = c_log[mk]
                            d_m = d_log[mk]
                            c1_ok += int((c_m.argmax(-1) == yc_m).sum().item())
                            c3_ok += int((c_m.topk(3, dim=-1).indices == yc_m[:, None]).any(-1).sum().item())
                            d1_ok += int((d_m.argmax(-1) == yd_m).sum().item())
                            c_tot += n_m

        mean_tr = tr_loss / max(1, tr_n)
        mean_va = (va_loss / va_n) if va_n > 0 else mean_tr
        h_acc = 100.0 * h_ok / max(1, h_tot)
        c1_acc = 100.0 * c1_ok / max(1, c_tot)
        c3_acc = 100.0 * c3_ok / max(1, c_tot)
        d1_acc = 100.0 * d1_ok / max(1, c_tot)
        print(
            f"==> [Flow] Epoch {epoch:2d}/{epochs} DONE | train={mean_tr:.4f} | val_masked={mean_va:.4f} | "
            f"hand={h_acc:.1f}% cell@1={c1_acc:.1f}% cell@3={c3_acc:.1f}% dir@1={d1_acc:.1f}% | {time.time() - ep_t0:.1f}s",
            flush=True,
        )

        if mean_va <= best_val:
            best_val = mean_va
            NEXT_NOTE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "arch": "multihand_maskgit",
                    "audio_dim": audio_dim,
                    "d_model": 320,
                    "nhead": 8,
                    "num_layers": 6,
                    "max_len": max(seq_len, 96),
                    "model_state": cpu_state,
                    "val_loss": best_val,
                },
                NEXT_NOTE_MODEL_PATH,
            )
            print(
                f"    Saved best MultiHandFlow checkpoint -> {NEXT_NOTE_MODEL_PATH} "
                f"({NEXT_NOTE_MODEL_PATH.stat().st_size / (1024*1024):.2f} MB)",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="BeatSaberMapGen Dataset Extractor & GPU Trainer")
    parser.add_argument("--levels-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--arch", choices=("transformer_gru", "bigru"), default="transformer_gru")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--next-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--next-lr", type=float, default=7e-4)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--songs-per-shard", type=int, default=300)
    parser.add_argument("--max-phrases", type=int, default=40000)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--train-rhythm-only", action="store_true")
    parser.add_argument("--train-flow-only", action="store_true")
    parser.add_argument("--skip-rhythm", action="store_true")
    parser.add_argument("--skip-next-note", action="store_true")
    parser.add_argument("--use-demucs", action="store_true")
    parser.add_argument("--max-demucs-songs", type=int, default=3000)
    args = parser.parse_args()

    if not args.train_only and not args.train_rhythm_only and not args.train_flow_only:
        if args.use_demucs:
            extract_demucs_shards(
                levels_dir=args.levels_dir,
                cache_dir=args.cache_dir,
                max_demucs_songs=args.max_demucs_songs,
                songs_per_shard=min(50, args.songs_per_shard),
                workers=args.workers,
                resume=not args.no_resume,
            )
        else:
            extract_sharded_dataset(
                levels_dir=args.levels_dir,
                cache_dir=args.cache_dir,
                workers=args.workers,
                songs_per_shard=args.songs_per_shard,
                max_phrases=args.max_phrases,
                resume=not args.no_resume,
            )

    if not args.extract_only:
        if not args.train_flow_only and not args.skip_rhythm:
            train_from_shards(
                cache_dir=args.cache_dir,
                arch=args.arch,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                win=128,
                use_demucs_shards=args.use_demucs,
            )
        if not args.train_rhythm_only and not args.skip_next_note:
            train_flow_from_shards(
                cache_dir=args.cache_dir,
                epochs=args.next_epochs,
                batch_size=args.batch_size,
                lr=args.next_lr,
                seq_len=64,
                use_demucs_shards=args.use_demucs,
            )


if __name__ == "__main__":
    main()
