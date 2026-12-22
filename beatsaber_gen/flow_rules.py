"""Beat Saber ergonomics, parity state machine, motif choreography, and EX-calibrated NJS/offset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Cut directions in Beat Saber:
# 0=Up, 1=Down, 2=Left, 3=Right, 4=UpLeft, 5=UpRight, 6=DownLeft, 7=DownRight, 8=Any(Dot)
FOREHAND = "forehand"  # Downward / inward swing
BACKHAND = "backhand"  # Upward / outward swing

DIR_TO_PARITY: Dict[int, str] = {
    0: BACKHAND,
    4: BACKHAND,
    5: BACKHAND,
    1: FOREHAND,
    6: FOREHAND,
    7: FOREHAND,
}

# Hand-aware parity (includes horizontal cuts 2=Left, 3=Right)
def dir_parity_for_hand(color: int, cut_dir: int) -> str | None:
    if cut_dir in DIR_TO_PARITY:
        return DIR_TO_PARITY[cut_dir]
    if cut_dir == 2:  # Left cut
        return BACKHAND if color == 0 else FOREHAND
    if cut_dir == 3:  # Right cut
        return FOREHAND if color == 0 else BACKHAND
    return None


MOTIFS = (
    "HIGH_LOW_GROOVE",
    "OUTER_SWEEP",
    "CROSS_DIAGONAL",
    "LATERAL_STEP",
    "INWARD_TECH",
)


@dataclass
class DifficultyConfig:
    name: str
    rank: int
    filename: str
    target_nps: float
    max_nps: float
    min_gap_beats: float
    min_same_hand_gap: float
    allow_sixteenths: bool
    allow_triplets: bool
    double_prob: float
    arc_prob: float
    chain_prob: float
    bomb_prob: float
    wall_density: float
    base_njs: float
    offset_bias: float


@dataclass(frozen=True)
class PlaystyleSettings:
    """User-tunable playstyle multipliers. All defaults preserve exact baseline behavior."""

    density: float = 1.0       # 0.60 .. 1.40 (Плотность нот)
    streams: float = 1.0       # 0.50 .. 1.50 (Дроби и стримы)
    mobility: float = 1.0      # 0.00 .. 2.00 (Подвижность и кроссоверы)
    arcs_chains: float = 1.0   # 0.00 .. 2.00 (Арки и цепи)
    walls_bombs: float = 1.0   # 0.00 .. 2.00 (Стены и бомбы)
    njs_offset: float = 0.0    # -3.0 .. +3.0 (Скорость нот NJS)

    def normalized(self) -> "PlaystyleSettings":
        return PlaystyleSettings(
            density=max(0.60, min(1.40, float(self.density))),
            streams=max(0.50, min(1.50, float(self.streams))),
            mobility=max(0.00, min(2.00, float(self.mobility))),
            arcs_chains=max(0.00, min(2.00, float(self.arcs_chains))),
            walls_bombs=max(0.00, min(2.00, float(self.walls_bombs))),
            njs_offset=max(-3.0, min(3.0, float(self.njs_offset))),
        )


DIFFICULTY_PRESETS: Dict[str, DifficultyConfig] = {
    "Hard": DifficultyConfig(
        name="Hard",
        rank=5,
        filename="HardStandard.dat",
        target_nps=3.5,
        max_nps=5.0,
        min_gap_beats=0.5,
        min_same_hand_gap=0.5,
        allow_sixteenths=False,
        allow_triplets=False,
        double_prob=0.18,
        arc_prob=0.22,
        chain_prob=0.0,
        bomb_prob=0.10,
        wall_density=0.45,
        base_njs=15.0,
        offset_bias=-0.05,
    ),
    "Expert": DifficultyConfig(
        name="Expert",
        rank=7,
        filename="ExpertStandard.dat",
        target_nps=4.6,
        max_nps=6.5,
        min_gap_beats=0.25,
        min_same_hand_gap=0.5,
        allow_sixteenths=True,
        allow_triplets=True,
        double_prob=0.24,
        arc_prob=0.26,
        chain_prob=0.10,
        bomb_prob=0.14,
        wall_density=0.55,
        base_njs=17.0,
        offset_bias=-0.25,
    ),
    "ExpertPlus": DifficultyConfig(
        name="ExpertPlus",
        rank=9,
        filename="ExpertPlusStandard.dat",
        target_nps=5.6,
        max_nps=8.6,
        min_gap_beats=0.25,
        min_same_hand_gap=0.25,
        allow_sixteenths=True,
        allow_triplets=True,
        double_prob=0.28,
        arc_prob=0.30,
        chain_prob=0.18,
        bomb_prob=0.18,
        wall_density=0.65,
        base_njs=18.5,
        offset_bias=-0.40,
    ),
}


def compute_njs_and_offset(
    cfg: DifficultyConfig,
    bpm: float,
    beatmap: Dict | None = None,
    duration_sec: float = 0.0,
    style: PlaystyleSettings | None = None,
) -> Tuple[float, float]:
    """Compute NJS and beat offset anchored to comfortable Reaction Time (ms) & chart complexity."""
    fast_frac = 0.0
    cross_frac = 0.0
    avg_nps = cfg.target_nps
    peak_nps = cfg.target_nps

    if beatmap and beatmap.get("colorNotes"):
        notes = beatmap["colorNotes"]
        n_tot = len(notes)
        beat_dur_s = 60.0 / max(30.0, bpm)
        eff_dur = duration_sec if duration_sec > 5.0 else (float(notes[-1]["b"]) * beat_dur_s)
        avg_nps = n_tot / max(5.0, eff_dur - 2.0)

        fast_cnt = 0
        cross_cnt = 0
        last_b = float(notes[0]["b"])
        # Rolling 2-second peak density via beat window
        win_beats = 2.0 / max(0.25, beat_dur_s)
        j = 0
        max_2s_cnt = 0
        for i, n in enumerate(notes):
            b = float(n["b"])
            if 0.01 < (b - last_b) * beat_dur_s <= 0.165:
                fast_cnt += 1
            last_b = b
            if (n["c"] == 0 and n["x"] >= 2) or (n["c"] == 1 and n["x"] <= 1):
                cross_cnt += 1
            while j < i and (b - float(notes[j]["b"])) > win_beats:
                j += 1
            max_2s_cnt = max(max_2s_cnt, i - j + 1)

        fast_frac = fast_cnt / float(n_tot)
        cross_frac = cross_cnt / float(n_tot)
        peak_nps = max_2s_cnt / 2.0

    # Dynamic NJS tuned to stream speed & difficulty comfort bounds
    stream_boost = min(1.8, fast_frac * 3.5 + max(0.0, peak_nps - cfg.target_nps) * 0.16)
    bpm_adj = 0.0
    if bpm > 175.0:
        bpm_adj = min(1.5, (bpm - 175.0) * 0.035)
    elif bpm < 110.0:
        bpm_adj = -min(1.2, (110.0 - bpm) * 0.03)

    lo_hi = {"Hard": (13.5, 16.5), "Expert": (15.5, 18.8), "ExpertPlus": (17.2, 21.2)}
    njs_lo, njs_hi = lo_hi.get(cfg.name, (14.0, 20.5))
    njs = round(min(njs_hi, max(njs_lo, cfg.base_njs + stream_boost + bpm_adj)), 1)
    if style is not None and abs(style.njs_offset) > 1e-6:
        njs = round(min(24.0, max(11.0, njs + float(style.njs_offset))), 1)

    # Target Reaction Time (half-jump duration in seconds) per difficulty + sight-read adjustments
    base_rt_map = {"Hard": 0.68, "Expert": 0.59, "ExpertPlus": 0.53}
    target_rt = base_rt_map.get(cfg.name, 0.59)
    # Complex crossovers & intense burst rolls appreciate slightly extra read time; sparse chill maps stay snappy
    if avg_nps < cfg.target_nps * 0.65 and fast_frac < 0.08:
        target_rt -= 0.025
    else:
        target_rt += min(0.055, cross_frac * 0.35 + max(0.0, fast_frac - 0.12) * 0.12)

    # Clamp effective jump distance (2 * njs * rt) comfortably to [15.5m, 23.0m]
    min_rt = max(0.45, 7.75 / njs)
    max_rt = min(0.82, 11.5 / njs)
    target_rt = min(max_rt, max(min_rt, target_rt))

    # Solve exact Beat Saber Half Jump Duration (HJD) offset for target_rt
    beat_dur = 60.0 / max(30.0, bpm)
    base_hjd = 4.0
    while njs * beat_dur * base_hjd > 17.999 and base_hjd > 0.25:
        base_hjd *= 0.5
    desired_hjd = max(0.25, target_rt / beat_dur)
    offset = round(max(-1.45, min(1.45, desired_hjd - base_hjd)), 3)
    return njs, offset


@dataclass
class HandState:
    color: int  # 0 = Left/Red, 1 = Right/Blue
    parity: str = FOREHAND
    last_beat: float = -100.0
    last_x: int = 1
    last_y: int = 0
    prev_x: int = 1
    prev_y: int = 0
    last_dir: int = 1
    hit_count: int = 0
    last_sec: float = -10.0

    def next_parity(
        self,
        beat: float,
        time_sec: float | None = None,
        bpm: float = 120.0,
    ) -> str:
        """Return required parity for ergonomic swing alternation; reset only after >= 2.0s pause."""
        pause_sec = (
            (time_sec - self.last_sec)
            if time_sec is not None
            else (beat - self.last_beat) * (60.0 / max(40.0, bpm))
        )
        if pause_sec >= 2.0:
            return FOREHAND
        return BACKHAND if self.parity == FOREHAND else FOREHAND

    def record_hit(
        self,
        beat: float,
        x: int,
        y: int,
        cut_dir: int,
        parity: str,
        time_sec: float | None = None,
    ) -> None:
        self.prev_x, self.prev_y = self.last_x, self.last_y
        self.last_x, self.last_y = x, y
        self.last_beat = beat
        if time_sec is not None:
            self.last_sec = time_sec
        self.last_dir = cut_dir
        self.parity = parity
        self.hit_count += 1


def motif_cells_for_hand(
    color: int,
    parity: str,
    motif: str,
    pitch_norm: float,
    is_fast: bool,
    allow_cross: bool,
    step_idx: int,
) -> List[Tuple[int, int]]:
    """Return ordered (x, y) cells for the active motif, strictly avoiding (1,1) and (2,1)."""
    if is_fast:
        # Fast 16th-note streams stay compact and ergonomic while still using y=0, 1, 2
        if color == 0:
            pool = [(1, 0), (0, 0), (0, 1)] if parity == FOREHAND else [(0, 2), (1, 2), (0, 1)]
        else:
            pool = [(2, 0), (3, 0), (3, 1)] if parity == FOREHAND else [(3, 2), (2, 2), (3, 1)]
        shift = step_idx % len(pool)
        return pool[shift:] + pool[:shift]

    if motif == "HIGH_LOW_GROOVE":
        if color == 0:
            pool = [(1, 0), (0, 0), (1, 0), (0, 1)] if parity == FOREHAND else [(1, 2), (0, 2), (0, 1), (1, 2)]
        else:
            pool = [(2, 0), (3, 0), (2, 0), (3, 1)] if parity == FOREHAND else [(2, 2), (3, 2), (3, 1), (2, 2)]
    elif motif == "OUTER_SWEEP":
        if color == 0:
            pool = [(0, 0), (0, 1), (1, 0)] if parity == FOREHAND else [(0, 2), (0, 1), (1, 2)]
        else:
            pool = [(3, 0), (3, 1), (2, 0)] if parity == FOREHAND else [(3, 2), (3, 1), (2, 2)]
    elif motif == "CROSS_DIAGONAL":
        if color == 0:
            pool = [(1, 0), (0, 0), (2, 0) if allow_cross else (0, 1)] if parity == FOREHAND else [(0, 2), (1, 2), (2, 2) if allow_cross else (0, 1)]
        else:
            pool = [(2, 0), (3, 0), (1, 0) if allow_cross else (3, 1)] if parity == FOREHAND else [(3, 2), (2, 2), (1, 2) if allow_cross else (3, 1)]
    elif motif == "LATERAL_STEP":
        if color == 0:
            seq = [(0, 0), (1, 0), (2, 0), (1, 0)] if allow_cross else [(0, 0), (1, 0), (0, 1)]
            if parity == BACKHAND:
                seq = [(0, 2), (1, 2), (2, 2), (1, 2)] if allow_cross else [(0, 2), (1, 2), (0, 1)]
        else:
            seq = [(3, 0), (2, 0), (1, 0), (2, 0)] if allow_cross else [(3, 0), (2, 0), (3, 1)]
            if parity == BACKHAND:
                seq = [(3, 2), (2, 2), (1, 2), (2, 2)] if allow_cross else [(3, 2), (2, 2), (3, 1)]
        pool = seq
    else:  # INWARD_TECH
        if color == 0:
            pool = [(0, 0), (1, 0), (0, 1)] if parity == FOREHAND else [(1, 2), (0, 2), (0, 1)]
        else:
            pool = [(3, 0), (2, 0), (3, 1)] if parity == FOREHAND else [(2, 2), (3, 2), (3, 1)]

    # Bias toward high cells when melody pitch rises
    if pitch_norm > 0.65 and parity == BACKHAND:
        highs = [c for c in pool if c[1] == 2]
        others = [c for c in pool if c[1] != 2]
        pool = highs + others

    # Rotate order by step_idx so consecutive cycles explore fresh positions instead of 1-2-1-2 ping-pong
    shift = step_idx % len(pool)
    rotated = pool[shift:] + pool[:shift]
    # Deduplicate preserving order
    seen = set()
    unique = []
    for cell in rotated:
        if cell not in seen:
            seen.add(cell)
            unique.append(cell)
    return unique


def choose_cut_direction(
    color: int,
    parity: str,
    motif: str,
    x: int,
    y: int,
    prev_x: int,
    prev_y: int,
    is_accent: bool,
    is_quiet: bool,
    rng,
) -> int:
    """Pick a comfortable Beat Saber cut direction matching parity, motif, and grid movement."""
    if is_quiet and rng.random() < 0.35:
        return 8  # Calm intro/break dot notes like EX/492ac

    dx = x - prev_x

    # Occasional horizontal cut in INWARD_TECH or LATERAL_STEP
    if motif in ("INWARD_TECH", "LATERAL_STEP") and abs(dx) >= 1 and y in (0, 2) and rng.random() < 0.28:
        if parity == FOREHAND:
            return 3 if color == 0 else 2
        else:
            return 2 if color == 0 else 3

    if parity == FOREHAND:
        if color == 0:
            if dx < 0 or x == 0:
                choices = [6, 1, 6, 7]
            elif dx > 0:
                choices = [7, 1, 7]
            else:
                choices = [1, 6, 7, 1]
        else:
            if dx > 0 or x == 3:
                choices = [7, 1, 7, 6]
            elif dx < 0:
                choices = [6, 1, 6]
            else:
                choices = [1, 7, 6, 1]
        if is_accent and y == 0 and rng.random() < 0.05:
            return 8
        return int(rng.choice(choices))

    else:
        if color == 0:
            if dx < 0 or x == 0:
                choices = [4, 0, 4, 5]
            elif dx > 0:
                choices = [5, 0, 5]
            else:
                choices = [0, 4, 5, 0]
        else:
            if dx > 0 or x == 3:
                choices = [5, 0, 5, 4]
            elif dx < 0:
                choices = [4, 0, 4]
            else:
                choices = [0, 5, 4, 0]
        if is_accent and y >= 1 and rng.random() < 0.05:
            return 8
        return int(rng.choice(choices))


def is_safe_pair(
    lx: int,
    ly: int,
    ld: int,
    rx: int,
    ry: int,
    rd: int,
    allow_mid_center: bool = False,
) -> bool:
    """Ensure a simultaneous left+right pair has no vertical stack, overlap, vision block, inward clap, or vertical+horizontal mix."""
    if (lx, ly) == (rx, ry):
        return False
    # Never stack two different-color notes vertically in the same column (always Left on left, Right on right)
    if lx >= rx:
        return False
    if ly == ry and abs(lx - rx) == 1:
        if ld in (3, 5, 7) and rd in (2, 4, 6):
            return False
    # Never place notes in eye-level center slots (1,1) / (2,1)
    if (lx, ly) in ((1, 1), (2, 1)) or (rx, ry) in ((1, 1), (2, 1)):
        return False
    # Never mix horizontal (2,3) with vertical/diagonal cuts (e.g. Down + Right on adjacent lanes)
    l_horiz = ld in (2, 3)
    r_horiz = rd in (2, 3)
    if l_horiz != r_horiz:
        return False
    if l_horiz and r_horiz:
        if ld == 3 and rd == 2:
            return False
        if ly == ry and not (ld == 2 and rd == 3):
            return False
    return True


# Cut direction angles in degrees (0=Up clockwise: 5=45, 3=90, 7=135, 1=180, 6=225, 2=270, 4=315)
DIR_ANGLE_DEG: Dict[int, float] = {
    0: 0.0,
    5: 45.0,
    3: 90.0,
    7: 135.0,
    1: 180.0,
    6: 225.0,
    2: 270.0,
    4: 315.0,
}


def opposite_angle_deviation(prev_dir: int, next_dir: int) -> float:
    """Return angular deviation (0..180 deg) between next_dir and the ideal opposite of prev_dir."""
    a1 = DIR_ANGLE_DEG.get(prev_dir)
    a2 = DIR_ANGLE_DEG.get(next_dir)
    if a1 is None or a2 is None:
        return 0.0
    ideal = (a1 + 180.0) % 360.0
    diff = abs(a2 - ideal) % 360.0
    return min(diff, 360.0 - diff)


def valid_dirs_for_hand_parity(color: int, parity: str) -> Tuple[int, ...]:
    """Return all directional cut codes matching a hand parity (excluding dot=8)."""
    if parity == FOREHAND:
        return (1, 6, 7, 3) if color == 0 else (1, 6, 7, 2)
    return (0, 4, 5, 2) if color == 0 else (0, 4, 5, 3)


def mirror_y_for_flip(y: int, target_parity: str) -> int:
    """Adjust vertical row when flipping stroke parity so forehand stays low/mid and backhand high/mid."""
    if y == 0 and target_parity == BACKHAND:
        return 2
    if y == 2 and target_parity == FOREHAND:
        return 0
    return y
