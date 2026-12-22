"""Human 4-beat Beat Saber phrase library and fast vectorized retrieval."""

from __future__ import annotations

import gzip
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .audio_io import APP_ROOT
from .flow_rules import dir_parity_for_hand, is_safe_pair, opposite_angle_deviation

PHRASE_BANK_PATH = APP_ROOT / "models" / "phrase_bank.pkl.gz"

MIRROR_DIR: Dict[int, int] = {
    0: 0,
    1: 1,
    2: 3,
    3: 2,
    4: 5,
    5: 4,
    6: 7,
    7: 6,
    8: 8,
}


@dataclass(frozen=True)
class PhraseEntry:
    diff: str
    notes: Tuple[Tuple[float, int, int, int, int], ...]  # (rel_b, x, y, c, d)
    entry_left: Optional[str]
    entry_right: Optional[str]
    exit_left: Optional[str]
    exit_right: Optional[str]
    first_l_b: Optional[float]
    first_r_b: Optional[float]
    last_l_b: Optional[float]
    last_r_b: Optional[float]
    rhythm_vec: Tuple[float, ...]  # length 16
    double_frac: float
    energy_mean: float
    centroid_mean: float
    rhythm_sig: int  # 16-bit mask of active 16th slots
    high_frac: float = 0.25   # fraction of notes on top row y=2
    outer_frac: float = 0.45  # fraction of notes on outer lanes x in (0,3)
    pitch_contour: Tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)
    is_v3: bool = False
    triplet_vec: Tuple[float, ...] = (0.0,) * 12
    is_triplet: bool = False


def mirror_phrase(p: PhraseEntry) -> PhraseEntry:
    """Return horizontally mirrored copy of a PhraseEntry."""
    m_notes = tuple(
        (rb, 3 - x, y, 1 - c, MIRROR_DIR.get(d, d)) for (rb, x, y, c, d) in p.notes
    )
    return PhraseEntry(
        diff=p.diff,
        notes=m_notes,
        entry_left=p.entry_right,
        entry_right=p.entry_left,
        exit_left=p.exit_right,
        exit_right=p.exit_left,
        first_l_b=p.first_r_b,
        first_r_b=p.first_l_b,
        last_l_b=p.last_r_b,
        last_r_b=p.last_l_b,
        rhythm_vec=p.rhythm_vec,
        double_frac=p.double_frac,
        energy_mean=p.energy_mean,
        centroid_mean=p.centroid_mean,
        rhythm_sig=p.rhythm_sig,
        high_frac=p.high_frac,
        outer_frac=p.outer_frac,
        pitch_contour=getattr(p, "pitch_contour", (0.5, 0.5, 0.5, 0.5)),
        is_v3=getattr(p, "is_v3", False),
        triplet_vec=getattr(p, "triplet_vec", (0.0,) * 12),
        is_triplet=getattr(p, "is_triplet", False),
    )


def validate_and_build_phrase(
    diff: str,
    rel_notes: List[Tuple[float, int, int, int, int]],
    energy_mean: float,
    centroid_mean: float,
    is_v3: bool = False,
) -> Optional[PhraseEntry]:
    """Validate modern ergonomic flow (parity, angle, no claps/dot-spam/vision-blocks) for a 4-beat bar."""
    if len(rel_notes) < 2 or len(rel_notes) > 16:
        return None

    rel_notes.sort(key=lambda t: (t[0], t[3], t[1], t[2]))

    # Reject messy dot-note spam phrases while keeping occasional dot accents
    dot_cnt = sum(1 for _, _, _, _, d in rel_notes if d == 8)
    if len(rel_notes) >= 4 and (dot_cnt / float(len(rel_notes))) > 0.34:
        return None

    last_hand: Dict[int, Tuple[float, Optional[str], int, int, int]] = {}
    entry_par: Dict[int, Optional[str]] = {0: None, 1: None}
    exit_par: Dict[int, Optional[str]] = {0: None, 1: None}
    first_b: Dict[int, Optional[float]] = {0: None, 1: None}
    last_b: Dict[int, Optional[float]] = {0: None, 1: None}

    rhythm_arr = np.zeros(16, dtype=np.float32)
    triplet_arr = np.zeros(12, dtype=np.float32)
    mask = 0
    by_slot: Dict[int, set] = {}
    slot_notes: Dict[int, List[Tuple[int, int, int, int]]] = {}
    q_heights: List[List[float]] = [[], [], [], []]
    high_cnt = 0
    outer_cnt = 0
    tri_cnt = 0

    for rb, x, y, c, d in rel_notes:
        if not (0.0 <= rb < 4.0 and 0 <= x <= 3 and 0 <= y <= 2 and c in (0, 1) and 0 <= d <= 8):
            return None
        if (x, y) in ((1, 1), (2, 1)) and len(rel_notes) >= 4:
            return None

        par = dir_parity_for_hand(c, d)
        if c not in last_hand:
            entry_par[c] = par
            first_b[c] = rb
        else:
            pb, pp, pd, px, py = last_hand[c]
            dt = rb - pb
            if abs(dt) < 0.04:
                if d != pd:
                    return None
            else:
                if dt < 1.70 and pp is not None and par is not None and par == pp:
                    return None
                # Reject jagged rapid wrist turns (>95 deg) and huge 16th-note cross-grid leaps
                if dt < 0.65 and opposite_angle_deviation(pd, d) > 95.0:
                    return None
                if dt < 0.35 and ((x - px) ** 2 + (y - py) ** 2) > 5:
                    return None
        if par is not None:
            exit_par[c] = par
        last_b[c] = rb
        prev_par_keep = last_hand[c][1] if c in last_hand else None
        last_hand[c] = (rb, par if par is not None else prev_par_keep, d, x, y)

        if y == 2:
            high_cnt += 1
        if x in (0, 3):
            outer_cnt += 1
        q_idx = min(3, max(0, int(rb)))
        q_heights[q_idx].append(y / 2.0)

        slot_idx = min(15, max(0, int(round(rb * 4.0))))
        rhythm_arr[slot_idx] = min(1.5, rhythm_arr[slot_idx] + 0.75)
        tri_idx = min(11, max(0, int(round(rb * 3.0))))
        triplet_arr[tri_idx] = min(1.5, triplet_arr[tri_idx] + 0.75)
        if abs(rb * 3.0 - round(rb * 3.0)) < 0.08 and abs(rb * 4.0 - round(rb * 4.0)) > 0.09:
            tri_cnt += 1
        mask |= 1 << slot_idx
        by_slot.setdefault(slot_idx, set()).add(c)
        slot_notes.setdefault(slot_idx, []).append((x, y, c, d))

    # Reject cross-hand overlaps & inward claps on simultaneous two-hand chords
    for items in slot_notes.values():
        lefts = [it for it in items if it[2] == 0]
        rights = [it for it in items if it[2] == 1]
        for lx, ly, _, ld in lefts:
            for rx, ry, _, rd in rights:
                if not is_safe_pair(lx, ly, ld, rx, ry, rd):
                    return None

    if len(by_slot) < 2:
        return None

    doubles = sum(1 for hands in by_slot.values() if len(hands) >= 2)
    double_frac = doubles / float(len(by_slot))

    norm = float(np.linalg.norm(rhythm_arr))
    if norm < 1e-6:
        return None
    rhythm_norm = tuple(round(float(v / norm), 4) for v in rhythm_arr)

    tri_norm_val = float(np.linalg.norm(triplet_arr))
    triplet_norm = (
        tuple(round(float(v / tri_norm_val), 4) for v in triplet_arr) if tri_norm_val > 1e-6 else (0.0,) * 12
    )
    is_tri = tri_cnt >= 2 or (tri_cnt / float(len(rel_notes))) >= 0.25

    mean_y = sum(y / 2.0 for _, _, y, _, _ in rel_notes) / float(len(rel_notes))
    contour = tuple(
        round(sum(qh) / float(len(qh)), 3) if qh else round(mean_y, 3)
        for qh in q_heights
    )

    clean_notes = tuple((round(rb, 3), int(x), int(y), int(c), int(d)) for rb, x, y, c, d in rel_notes)

    return PhraseEntry(
        diff=diff,
        notes=clean_notes,
        entry_left=entry_par[0],
        entry_right=entry_par[1],
        exit_left=exit_par[0],
        exit_right=exit_par[1],
        first_l_b=first_b[0],
        first_r_b=first_b[1],
        last_l_b=last_b[0],
        last_r_b=last_b[1],
        rhythm_vec=rhythm_norm,
        double_frac=round(double_frac, 3),
        energy_mean=round(float(energy_mean), 3),
        centroid_mean=round(float(centroid_mean), 3),
        rhythm_sig=mask,
        high_frac=round(high_cnt / float(len(rel_notes)), 3),
        outer_frac=round(outer_cnt / float(len(rel_notes)), 3),
        pitch_contour=contour,  # type: ignore[arg-type]
        is_v3=is_v3,
        triplet_vec=triplet_norm,
        is_triplet=is_tri,
    )


class IndexedPhraseBank:
    """In-memory vectorized index over human Beat Saber phrases per difficulty."""

    def __init__(self, phrases_by_diff: Dict[str, List[PhraseEntry]]) -> None:
        self.phrases_by_diff: Dict[str, List[PhraseEntry]] = {}
        self.rhythm_mats: Dict[str, np.ndarray] = {}
        self.energies: Dict[str, np.ndarray] = {}
        self.doubles: Dict[str, np.ndarray] = {}
        self.centroids: Dict[str, np.ndarray] = {}
        self.highs: Dict[str, np.ndarray] = {}
        self.outers: Dict[str, np.ndarray] = {}
        self.contours: Dict[str, np.ndarray] = {}
        self.triplet_mats: Dict[str, np.ndarray] = {}
        self.is_triplets: Dict[str, np.ndarray] = {}

        for diff, plist in phrases_by_diff.items():
            expanded: List[PhraseEntry] = []
            seen_notes = set()
            for p in plist:
                if p.notes not in seen_notes:
                    seen_notes.add(p.notes)
                    expanded.append(p)
                mp = mirror_phrase(p)
                if mp.notes not in seen_notes:
                    seen_notes.add(mp.notes)
                    expanded.append(mp)

            self.phrases_by_diff[diff] = expanded
            if expanded:
                self.rhythm_mats[diff] = np.array([p.rhythm_vec for p in expanded], dtype=np.float32)
                self.energies[diff] = np.array([p.energy_mean for p in expanded], dtype=np.float32)
                self.doubles[diff] = np.array([p.double_frac for p in expanded], dtype=np.float32)
                self.centroids[diff] = np.array([p.centroid_mean for p in expanded], dtype=np.float32)
                self.highs[diff] = np.array([getattr(p, "high_frac", 0.25) for p in expanded], dtype=np.float32)
                self.outers[diff] = np.array([getattr(p, "outer_frac", 0.45) for p in expanded], dtype=np.float32)
                self.contours[diff] = np.array(
                    [getattr(p, "pitch_contour", (0.5, 0.5, 0.5, 0.5)) for p in expanded], dtype=np.float32
                )
                self.triplet_mats[diff] = np.array(
                    [getattr(p, "triplet_vec", (0.0,) * 12) for p in expanded], dtype=np.float32
                )
                self.is_triplets[diff] = np.array(
                    [1.0 if getattr(p, "is_triplet", False) else 0.0 for p in expanded], dtype=np.float32
                )

    def query_bar_priors(
        self,
        difficulty: str,
        rhythm_vec: np.ndarray,
        energy: float,
        double_frac: float,
        pitch_contour: Tuple[float, float, float, float],
        is_triplet: bool = False,
        triplet_vec: Optional[np.ndarray] = None,
        allow_cross: bool = True,
        top_k: int = 8,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Retrieve top-K matching human phrases for a 4-beat bar and build per-slot soft priors."""
        phrases = self.phrases_by_diff.get(difficulty)
        if not phrases:
            fallback_order = ("Expert", "ExpertPlus", "Hard")
            for fd in fallback_order:
                if self.phrases_by_diff.get(fd):
                    difficulty = fd
                    phrases = self.phrases_by_diff[fd]
                    break
        if not phrases:
            return None

        r_norm = float(np.linalg.norm(rhythm_vec))
        if r_norm < 1e-6:
            return None
        q_r = (rhythm_vec / r_norm).astype(np.float32)

        r_mat = self.rhythm_mats[difficulty]
        sim = r_mat @ q_r
        if is_triplet and triplet_vec is not None and float(np.linalg.norm(triplet_vec)) > 1e-6:
            q_t = (triplet_vec / float(np.linalg.norm(triplet_vec))).astype(np.float32)
            t_sim = self.triplet_mats[difficulty] @ q_t
            sim = 0.55 * sim + 0.45 * t_sim + 0.12 * self.is_triplets[difficulty]

        e_diff = np.abs(self.energies[difficulty] - float(energy))
        d_diff = np.abs(self.doubles[difficulty] - float(double_frac))
        c_mat = self.contours[difficulty]
        q_c = np.asarray(pitch_contour, dtype=np.float32)
        c_diff = np.mean(np.abs(c_mat - q_c[None, :]), axis=1)

        total_score = sim - 0.35 * e_diff - 0.30 * d_diff - 0.28 * c_diff
        cand_count = min(len(phrases), max(24, top_k * 5))
        top_idx = np.argpartition(total_score, -cand_count)[-cand_count:]
        top_idx = top_idx[np.argsort(total_score[top_idx])[::-1]]

        hand_mass = np.zeros((16, 2), dtype=np.float32)
        l_cell = np.zeros((16, 12), dtype=np.float32)
        l_dir = np.zeros((16, 9), dtype=np.float32)
        r_cell = np.zeros((16, 12), dtype=np.float32)
        r_dir = np.zeros((16, 9), dtype=np.float32)

        used = 0
        best_sim = float(total_score[top_idx[0]]) if len(top_idx) else 0.0
        for idx in top_idx:
            p = phrases[int(idx)]
            if total_score[int(idx)] < 0.20:
                continue
            # Filter out any vision-block notes or cross-lane notes when crossovers are disabled
            safe_phrase = True
            for _, nx, ny, nc, _ in p.notes:
                if (nx, ny) in ((1, 1), (2, 1)):
                    safe_phrase = False
                    break
                if not allow_cross and ((nc == 0 and nx >= 2) or (nc == 1 and nx <= 1)):
                    safe_phrase = False
                    break
            if not safe_phrase:
                continue

            w = max(0.05, float(total_score[int(idx)]))
            for rb, nx, ny, nc, nd in p.notes:
                slot = min(15, max(0, int(round(rb * 4.0))))
                c_idx = nx * 3 + ny
                if nc == 0:
                    hand_mass[slot, 0] += w
                    l_cell[slot, c_idx] += w
                    l_dir[slot, nd] += w
                else:
                    hand_mass[slot, 1] += w
                    r_cell[slot, c_idx] += w
                    r_dir[slot, nd] += w
            used += 1
            if used >= top_k:
                break

        if used == 0:
            return None

        def _norm_rows(arr: np.ndarray) -> np.ndarray:
            s = np.sum(arr, axis=-1, keepdims=True)
            out = np.zeros_like(arr)
            np.divide(arr, np.maximum(s, 1e-6), out=out, where=(s > 1e-6))
            return out

        return {
            "hand": _norm_rows(hand_mass),
            "l_cell": _norm_rows(l_cell),
            "l_dir": _norm_rows(l_dir),
            "r_cell": _norm_rows(r_cell),
            "r_dir": _norm_rows(r_dir),
            "match_conf": np.array([max(0.0, min(1.0, best_sim))], dtype=np.float32),
        }


def save_phrase_bank(phrases_by_diff: Dict[str, List[PhraseEntry]], path: Path = PHRASE_BANK_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        pickle.dump(phrases_by_diff, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_phrase_bank(path: Path = PHRASE_BANK_PATH) -> Optional[IndexedPhraseBank]:
    if not path.is_file():
        return None
    with gzip.open(path, "rb") as f:
        phrases_by_diff = pickle.load(f)
    return IndexedPhraseBank(phrases_by_diff)
