"""Beatmap simulation engine: timing, jumps, objects, arcs, chains, walls, lights, and map stats."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
import math
from typing import Optional

from .colors import CLEAR, Color, ColorPalette, DEFAULT_COLORS, get_environment_colors
from .easings import (
    beatmap_ease,
    clamp01,
    cubic_out,
    ease_from_string,
    expo_out,
    quad_in_out,
    quad_out,
    sine_out,
)
from .models import (
    BeatmapBasicEvent,
    BeatmapBombNote,
    BeatmapBurstSlider,
    BeatmapColorNote,
    BeatmapDifficultyData,
    BeatmapObstacle,
    BeatmapSlider,
    Difficulty,
    DifficultyRank,
    LoadedMap,
)
from .settings import SettingsManager

# ArcViewer / Beat Saber constants
MOVE_Z = 300.0
MOVE_TIME = 0.975
ROTATION_ANIMATION_TIME = 0.3
BEHIND_CAMERA_TIME = -1.0
OBJECT_FLOOR_OFFSET = -0.6

GRID_BOTTOM_LEFT_X = -0.9
GRID_BOTTOM_LEFT_Y = 0.0
LANE_WIDTH = 0.6
ROW_HEIGHT = 0.55
START_Y_SPACING = 0.6
WALL_H_SCALE = 0.6
PRECISION_UNITS = 0.6
PLAYER_CUT_PLANE_DISTANCE = 0.65
DEFAULT_PLAYER_HEIGHT = 1.8
MIN_WALL_SIZE = 0.06

VANILLA_ROW_HEIGHTS = {0: 0.0, 1: 0.55, 2: 1.05}
DIRECTION_ANGLES = {
    0: 180.0,
    1: 0.0,
    2: -90.0,
    3: 90.0,
    4: -135.0,
    5: 135.0,
    6: -45.0,
    7: 45.0,
    8: 0.0,
}
MIRRORED_CUT_DIRECTION = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}

MAX_NOTE_SCORE = 115
MAX_CHAIN_HEAD_SCORE = 85
MAX_CHAIN_LINK_SCORE = 20
COMBO_MULTIPLIERS = (1, 2, 4, 8)
HITS_FOR_COMBO_INCREASE = (2, 4, 8, 255)


def _approx(a: float, b: float, eps: float = 1e-4) -> bool:
    return abs(a - b) <= eps


def _check_same_time(t1: float, t2: float) -> bool:
    return abs(t1 - t2) <= 0.001


def _delta_angle(a: float, b: float) -> float:
    d = (b - a) % 360.0
    if d > 180.0:
        d -= 360.0
    return d


def _sign(x: float) -> float:
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


def _me_precision(val: float) -> float:
    if abs(val) >= 1000.0:
        val -= 1000.0 * _sign(val)
        val /= 1000.0
    return val


def _me_angle(cut_dir: int) -> Optional[float]:
    if cut_dir >= 1000:
        angle = (cut_dir - 1000) % 360
        if angle > 180:
            angle -= 360
        return float(-angle)
    return None


def direction_vector(angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return (math.sin(rad), -math.cos(rad))


def calculate_object_position(
    x: float,
    y: float,
    coordinates: Optional[list[float]],
    mapping_extensions: bool,
    clamp_x: bool = True,
) -> tuple[float, float]:
    px, py = GRID_BOTTOM_LEFT_X, GRID_BOTTOM_LEFT_Y
    if coordinates and len(coordinates) >= 2:
        px += (coordinates[0] + 2.0) * PRECISION_UNITS
        py += coordinates[1] * PRECISION_UNITS
        return (px, py)
    if mapping_extensions:
        px += _me_precision(x) * PRECISION_UNITS
        py += _me_precision(y) * PRECISION_UNITS
        return (px, py)
    cx = int(max(0, min(3, x))) if clamp_x else x
    px += cx * LANE_WIDTH
    cy = int(max(0, min(2, y)))
    py += cy * ROW_HEIGHT
    return (px, py)


def calculate_object_angle(cut_dir: int, angle_offset: float, mapping_extensions: bool) -> float:
    if mapping_extensions:
        me = _me_angle(cut_dir)
        if me is not None:
            return me
    base = DIRECTION_ANGLES.get(max(0, min(8, cut_dir)), 0.0)
    angle = (base + angle_offset) % 360.0
    if angle > 180.0:
        angle -= 360.0
    elif angle < -180.0:
        angle += 360.0
    return angle


def _mirror_pos(p: int) -> int:
    if abs(p) >= 1000:
        pos = _me_precision(float(p))
        pos = -(pos - 2.0) + 1.0
        return round(pos * 1000.0 + _sign(pos) * 1000.0)
    return -(p - 2) + 1


def _mirror_noodle(p: float) -> float:
    return -(p + 0.5) - 0.5


def _mirror_dir(d: int) -> int:
    if d >= 1000:
        ang = (d - 1000) % 360
        if ang > 180:
            ang -= 360
        ang *= -1
        return 1000 + (ang + 360 if ang < 0 else ang)
    return MIRRORED_CUT_DIRECTION.get(max(0, min(8, d)), 8)


# --- Runtime map elements ---

@dataclass
class BpmChange:
    beat: float
    time: float
    bpm: float


@dataclass
class NjsEvent:
    beat: float
    time: float
    extend: bool
    easing: int
    relative_njs: float


@dataclass
class SimNote:
    beat: float
    time: float
    x: float
    y: float
    color: int
    angle: float
    start_y: float
    flip_start_x: float
    flip_y_height: float
    is_dot: bool
    is_chain_head: bool
    custom_color: Optional[Color] = None
    custom_njs: Optional[float] = None
    custom_rt: Optional[float] = None


@dataclass
class SimBomb:
    beat: float
    time: float
    x: float
    y: float
    start_y: float
    custom_color: Optional[Color] = None
    custom_njs: Optional[float] = None
    custom_rt: Optional[float] = None


@dataclass
class SimWall:
    beat: float
    time: float
    end_time: float
    duration_beats: float
    duration_time: float
    x: float
    y: float
    width: float
    height: float
    clamp_player_height: bool
    custom_color: Optional[Color] = None
    custom_njs: Optional[float] = None
    custom_rt: Optional[float] = None


@dataclass
class SimChainLink:
    beat: float
    time: float
    x: float
    y: float
    color: int
    angle: float
    start_y: float
    custom_color: Optional[Color] = None
    custom_njs: Optional[float] = None
    custom_rt: Optional[float] = None


@dataclass
class SimArc:
    beat: float
    time: float
    tail_beat: float
    tail_time: float
    color: int
    x: float
    y: float
    tail_x: float
    tail_y: float
    head_control: tuple[float, float]
    tail_control: tuple[float, float]
    head_angle: float
    head_dot: bool
    has_head_attachment: bool
    head_start_y: float
    tail_start_y: float
    mid_rotation: int  # 0=None, 1=CW, 2=CCW
    base_curve: list[tuple[float, float, float]] = field(default_factory=list)
    custom_color: Optional[Color] = None
    custom_njs: Optional[float] = None
    custom_rt: Optional[float] = None


@dataclass
class SimLightEvent:
    beat: float
    time: float
    event_type: int
    value: int
    float_value: float
    custom_color: Optional[Color] = None
    light_ids: Optional[set[int]] = None
    easing: str = "easeLinear"
    hsv_lerp: bool = False
    speed: float = 0.0
    lock_rotation: bool = False
    direction: int = -1

    @property
    def is_transition(self) -> bool:
        return self.value in (4, 8, 12)


@dataclass
class MapStatsData:
    note_count: int = 0
    bomb_count: int = 0
    wall_count: int = 0
    arc_count: int = 0
    chain_count: int = 0
    event_count: int = 0
    njs_event_count: int = 0
    bpm_event_count: int = 0
    swing_count: int = 0
    notes_per_second: float = 0.0
    swings_per_second: float = 0.0
    nps_peak_16: float = 0.0
    nps_peak_8: float = 0.0
    nps_peak_4: float = 0.0
    sps_peak_16: float = 0.0
    sps_peak_8: float = 0.0
    sps_peak_4: float = 0.0


@dataclass
class LightState:
    back_lasers: Color = field(default_factory=lambda: CLEAR)
    rings: Color = field(default_factory=lambda: CLEAR)
    left_lasers: Color = field(default_factory=lambda: CLEAR)
    right_lasers: Color = field(default_factory=lambda: CLEAR)
    center_lights: Color = field(default_factory=lambda: CLEAR)
    left_laser_speed: float = 0.0
    right_laser_speed: float = 0.0
    boost_active: bool = False
    ring_rotation: float = 0.0
    ring_zoom: float = 0.0
    ring_rotations: tuple[float, ...] = ()
    ring_zooms: tuple[float, ...] = ()


class MapEngine:
    """Self-contained simulation engine for a loaded Beat Saber map."""

    def __init__(self, settings: SettingsManager):
        self.settings = settings
        self.loaded_map: Optional[LoadedMap] = None
        self.difficulty: Optional[Difficulty] = None

        # Playback state
        self.song_length: float = 0.0
        self.current_time: float = 0.0
        self.current_beat: float = 0.0
        self.time_scale: float = 1.0
        self.playing: bool = False
        self.loop: bool = False
        self.scrubbing: bool = False

        # Timing / BPM
        self.base_bpm: float = 120.0
        self.bpm_changes: list[BpmChange] = []
        self._bpm_beats: list[float] = []
        self._bpm_times: list[float] = []

        # Jump / NJS
        self.base_njs: float = 10.0
        self.spawn_offset: float = 0.0
        self.default_hjd: float = 4.0
        self.default_jump_distance: float = 20.0
        self.jump_distance: float = 20.0
        self.njs: float = 10.0
        self.half_jump_distance: float = 10.0
        self.reaction_time: float = 1.0
        self.effective_njs: float = 10.0
        self.njs_events: list[NjsEvent] = []
        self._njs_beats: list[float] = []

        self.mapping_extensions: bool = False
        self.noodle_extensions: bool = False
        self.use_v4_walls: bool = True

        # Objects (sorted by time)
        self.notes: list[SimNote] = []
        self.note_times: list[float] = []
        self.bombs: list[SimBomb] = []
        self.bomb_times: list[float] = []
        self.walls: list[SimWall] = []
        self.chain_links: list[SimChainLink] = []
        self.chain_link_times: list[float] = []
        self.arcs: list[SimArc] = []
        self.chain_count: int = 0

        # Colors & Lights
        self.colors: ColorPalette = DEFAULT_COLORS
        self.boost_events: list[tuple[float, bool]] = []
        self.light_channels: dict[int, list[SimLightEvent]] = {0: [], 1: [], 2: [], 3: [], 4: []}
        self.light_times: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: [], 4: []}
        self.laser_speed_events: dict[int, list[SimLightEvent]] = {12: [], 13: []}
        self.ring_spin_beats: list[float] = []
        self.ring_zoom_beats: list[float] = []

        # Stats
        self.stats = MapStatsData()

        self.settings.subscribe(self._on_settings_changed)

    def _on_settings_changed(self, key: str) -> None:
        if key in (
            "all",
            "environmentcolors",
            "difficultycolors",
            "playercolors",
            "coloroverride",
            "leftnotecolor",
            "rightnotecolor",
            "lightcolor1",
            "lightcolor2",
            "whitelightcolor",
            "boostlightcolor1",
            "boostlightcolor2",
            "boostwhitelightcolor",
            "wallcolor",
        ):
            self.update_colors()
        if key in ("all", "arcdensity") and self.difficulty is not None:
            for arc in self.arcs:
                arc.base_curve = self._build_arc_curve(arc)

    @property
    def player_height(self) -> float:
        return max(1.2, min(2.4, self.settings.get_float("playerheight", 1.8)))

    @property
    def player_height_offset(self) -> float:
        return max(-0.2, min(0.6, (self.player_height - DEFAULT_PLAYER_HEIGHT) / 2.0))

    @property
    def cut_plane_pos(self) -> float:
        return 0.0

    # --- Timing ---

    @staticmethod
    def raw_time_from_beat(beat: float, bpm: float) -> float:
        return 0.0 if bpm <= 0.0 else (beat / bpm) * 60.0

    @staticmethod
    def raw_beat_from_time(t: float, bpm: float) -> float:
        return 0.0 if bpm <= 0.0 else (t / 60.0) * bpm

    def time_from_beat(self, beat: float) -> float:
        if not self.bpm_changes or self._bpm_beats[0] >= beat:
            return self.raw_time_from_beat(beat, self.base_bpm)
        idx = bisect_left(self._bpm_beats, beat) - 1
        if idx < 0:
            return self.raw_time_from_beat(beat, self.base_bpm)
        chg = self.bpm_changes[idx]
        return chg.time + self.raw_time_from_beat(beat - chg.beat, chg.bpm)

    def beat_from_time(self, t: float) -> float:
        if not self.bpm_changes or self._bpm_times[0] >= t:
            return self.raw_beat_from_time(t, self.base_bpm)
        idx = bisect_left(self._bpm_times, t) - 1
        if idx < 0:
            return self.raw_beat_from_time(t, self.base_bpm)
        chg = self.bpm_changes[idx]
        return chg.beat + self.raw_beat_from_time(t - chg.time, chg.bpm)

    def get_current_bpm(self) -> float:
        if not self.bpm_changes or self._bpm_beats[0] >= self.current_beat:
            return self.base_bpm
        idx = bisect_left(self._bpm_beats, self.current_beat) - 1
        if idx >= 0 and self.bpm_changes[idx].bpm > 0:
            return self.bpm_changes[idx].bpm
        return self.base_bpm

    def set_time(self, t: float) -> None:
        t = max(0.0, t)
        if self.song_length > 0.0 and t >= self.song_length:
            if self.loop and self.playing:
                t = 0.0
            else:
                t = self.song_length
                self.playing = False
        self.current_time = t
        self.current_beat = self.beat_from_time(t)
        self._update_njs_for_time()

    def set_progress(self, p: float) -> None:
        p = clamp01(p)
        self.set_time(self.song_length * p)

    # --- Map & Difficulty loading ---

    def set_map(self, loaded_map: LoadedMap, song_length: float) -> None:
        self.loaded_map = loaded_map
        self.song_length = max(song_length, loaded_map.info.song_duration, 1.0)
        self.base_bpm = max(0.0001, loaded_map.info.bpm)
        self.playing = False
        self.current_time = 0.0
        default_diff = self.get_default_difficulty()
        if default_diff is not None:
            self.set_difficulty(default_diff)

    def get_default_difficulty(self) -> Optional[Difficulty]:
        if not self.loaded_map or not self.loaded_map.difficulties:
            return None
        by_char: dict[int, list[Difficulty]] = {}
        for d in self.loaded_map.difficulties:
            by_char.setdefault(int(d.characteristic), []).append(d)
        first_char = min(by_char.keys())
        return max(by_char[first_char], key=lambda d: int(d.difficulty_rank))

    def set_difficulty(self, difficulty: Difficulty) -> None:
        self.difficulty = difficulty
        bm = difficulty.beatmap_difficulty
        self.mapping_extensions = "Mapping Extensions" in difficulty.requirements
        self.noodle_extensions = "Noodle Extensions" in difficulty.requirements
        self.use_v4_walls = self._should_use_v4_walls(bm.version)

        # BPM changes
        self.bpm_changes.clear()
        sorted_bpm = sorted(bm.bpm_events, key=lambda e: e.b)
        cur_t = 0.0
        last_b = 0.0
        last_bpm = self.base_bpm
        for ev in sorted_bpm:
            cur_t += self.raw_time_from_beat(ev.b - last_b, last_bpm)
            self.bpm_changes.append(BpmChange(beat=ev.b, time=cur_t, bpm=ev.m))
            last_b = ev.b
            last_bpm = ev.m
        self._bpm_beats = [c.beat for c in self.bpm_changes]
        self._bpm_times = [c.time for c in self.bpm_changes]

        # NJS & Jump Distance
        self.spawn_offset = difficulty.spawn_offset
        njs = difficulty.note_jump_speed
        if _approx(njs, 0.0):
            if difficulty.difficulty_rank in (DifficultyRank.Easy, DifficultyRank.Normal, DifficultyRank.Hard):
                njs = 10.0
            elif difficulty.difficulty_rank == DifficultyRank.Expert:
                njs = 12.0
            else:
                njs = 16.0
        self.base_njs = njs

        hjd = 4.0
        while self._calc_jump_distance(hjd, self.base_bpm, njs) > 35.998:
            hjd /= 2.0
        self.default_hjd = hjd
        effective_hjd = max(hjd + self.spawn_offset, 0.25)
        self.default_jump_distance = self._calc_jump_distance(effective_hjd, self.base_bpm, njs)
        self.jump_distance = self.default_jump_distance
        self.njs = self.base_njs
        self.half_jump_distance = self.jump_distance / 2.0
        self.reaction_time = self.half_jump_distance / max(0.01, self.njs)

        self.njs_events = sorted(
            [NjsEvent(beat=e.b, time=self.time_from_beat(e.b), extend=e.p > 0, easing=e.e, relative_njs=e.d) for e in bm.njs_events],
            key=lambda e: e.beat,
        )
        self._njs_beats = [e.beat for e in self.njs_events]

        self.update_colors()
        self._build_objects(bm)
        self._build_lights(bm)
        self._compute_stats(bm)
        self.set_time(self.current_time)

    @staticmethod
    def _calc_jump_distance(hjd: float, bpm: float, njs: float) -> float:
        rt = (60.0 / bpm) * hjd
        return njs * 2.0 * rt

    def get_custom_rt(self, custom_offset: float) -> float:
        hjd = self.default_hjd + custom_offset
        return (60.0 / self.base_bpm) * hjd

    @staticmethod
    def _should_use_v4_walls(version: str) -> bool:
        if not version:
            return True
        parts = version.split(".")
        if len(parts) < 3:
            return True
        try:
            major = int(parts[0])
            minor = int(parts[1])
        except ValueError:
            return True
        if major < 4:
            return False
        if major == 4 and minor < 1:
            return False
        return True

    def update_colors(self) -> None:
        if self.settings.get_bool("coloroverride", False):
            pal = ColorPalette(
                left_note=self.settings.get_color("leftnotecolor"),
                right_note=self.settings.get_color("rightnotecolor"),
                light_1=self.settings.get_color("lightcolor1"),
                light_2=self.settings.get_color("lightcolor2"),
                white_light=self.settings.get_color("whitelightcolor"),
                boost_light_1=self.settings.get_color("boostlightcolor1"),
                boost_light_2=self.settings.get_color("boostlightcolor2"),
                boost_white_light=self.settings.get_color("boostwhitelightcolor"),
                wall=self.settings.get_color("wallcolor"),
            )
        elif self.difficulty is not None and self.settings.get_bool("environmentcolors", True):
            env_pal = get_environment_colors(self.difficulty.environment_name)
            # Keep default Red/Blue notes unless level specifies custom note colors
            pal = ColorPalette(
                left_note=DEFAULT_COLORS.left_note,
                right_note=DEFAULT_COLORS.right_note,
                light_1=env_pal.light_1,
                light_2=env_pal.light_2,
                white_light=env_pal.white_light,
                boost_light_1=env_pal.boost_light_1,
                boost_light_2=env_pal.boost_light_2,
                boost_white_light=env_pal.boost_white_light,
                wall=env_pal.wall,
            )
        else:
            pal = DEFAULT_COLORS

        if self.difficulty is not None and self.settings.get_bool("difficultycolors", True):
            pal = pal.stack(self.difficulty.song_core_colors).stack(self.difficulty.color_scheme)
        self.colors = pal

    # --- Jump math ---

    def _update_njs_for_time(self) -> None:
        use_var = self.settings.get_bool("variablenjs", True)
        if not self.njs_events or not use_var:
            self.njs = self.base_njs
            self.jump_distance = self.default_jump_distance
            self.half_jump_distance = self.jump_distance * 0.5
            self.reaction_time = self.half_jump_distance / max(0.01, self.njs)
        else:
            last_idx = bisect_right(self._njs_beats, self.current_beat) - 1
            if last_idx >= 0:
                cur_ev = self.njs_events[last_idx]
                cur_offset = cur_ev.relative_njs
                cur_time = cur_ev.time
                if cur_ev.extend:
                    cur_offset = 0.0
                    for i in range(last_idx - 1, -1, -1):
                        if not self.njs_events[i].extend:
                            cur_offset = self.njs_events[i].relative_njs
                            break
            else:
                cur_offset = 0.0
                cur_time = 0.0

            nxt = self.njs_events[last_idx + 1] if last_idx + 1 < len(self.njs_events) else None
            if nxt is not None and not nxt.extend and nxt.time > cur_time:
                t = (self.current_time - cur_time) / (nxt.time - cur_time)
                t = beatmap_ease(clamp01(t), nxt.easing)
                cur_offset = cur_offset + (nxt.relative_njs - cur_offset) * t

            self.njs = max(self.base_njs + cur_offset, 0.01)
            base_rt = (self.default_jump_distance * 0.5) / max(0.01, self.base_njs)
            njs_ratio = min(self.njs / max(0.01, self.base_njs), 1.0)
            self.reaction_time = 1000.0 if _approx(njs_ratio, 0.0) else base_rt / njs_ratio
            self.half_jump_distance = self.reaction_time * self.njs
            self.jump_distance = self.half_jump_distance * 2.0

        self.effective_njs = self.get_adjusted_njs(self.njs, self.reaction_time)

    def get_adjusted_njs(self, njs: float, rt: float) -> float:
        return njs

    def get_z_position(self, object_time: float, njs: float, rt: float, hjd: float) -> float:
        jump_time = self.current_time + rt
        if object_time <= jump_time:
            return (object_time - self.current_time) * njs + self.cut_plane_pos
        time_dist = (object_time - jump_time) / MOVE_TIME
        return hjd + MOVE_Z * time_dist

    def get_object_y(self, start_y: float, target_y: float, z_pos: float, hjd: float, object_time: float, rt: float) -> float:
        if object_time > self.current_time + rt or _approx(hjd, 0.0):
            return start_y
        t = z_pos - self.cut_plane_pos
        d2 = hjd * hjd
        val = -((target_y - start_y) / d2) * (t * t) + target_y
        return max(-9999.0, min(9999.0, val))

    # --- Object building ---

    def _build_objects(self, bm: BeatmapDifficultyData) -> None:
        @dataclass
        class _SliderEnd:
            idx: int
            b: float
            x: int
            y: int
            coords: Optional[list[float]]
            is_head: bool
            start_y: float = 0.0
            attached: bool = False

        items: list[tuple[float, str, object]] = []
        slider_heads: list[_SliderEnd] = []
        slider_tails: list[_SliderEnd] = []

        for n in bm.notes:
            items.append((n.b, "note", n))

        for b in bm.bombs:
            items.append((b.b, "bomb", b))

        for w in bm.walls:
            items.append((w.b, "wall", w))

        for idx, a in enumerate(bm.arcs):
            hd = _SliderEnd(idx=idx, b=a.b, x=a.x, y=a.y, coords=a.custom_data.coordinates if a.custom_data else None, is_head=True)
            tl = _SliderEnd(idx=idx, b=a.tb, x=a.tx, y=a.ty, coords=a.custom_data.tail_coordinates if a.custom_data else None, is_head=False)
            if a.tb < a.b:
                slider_tails.append(hd)
                slider_heads.append(tl)
                items.append((tl.b, "arc_end", tl))
                items.append((hd.b, "arc_end", hd))
            else:
                slider_heads.append(hd)
                slider_tails.append(tl)
                items.append((hd.b, "arc_end", hd))
                items.append((tl.b, "arc_end", tl))

        for c in bm.chains:
            items.append((c.b, "chain", c))

        items.sort(key=lambda it: it[0])

        notes_out: list[SimNote] = []
        bombs_out: list[SimBomb] = []
        walls_out: list[SimWall] = []
        chain_links_out: list[SimChainLink] = []
        arcs_out: list[SimArc] = []
        self.chain_count = len(bm.chains)

        def end_attaches(end: _SliderEnd, ox: int, oy: int, ocoords: Optional[list[float]]) -> bool:
            if end.x == ox and end.y == oy:
                return True
            if ocoords and len(ocoords) >= 2:
                if end.coords and len(end.coords) >= 2:
                    return _approx(end.coords[0], ocoords[0]) and _approx(end.coords[1], ocoords[1])
                return round(ocoords[0] + 2.0) == end.x and round(ocoords[1] + 2.0) == end.y
            return False

        def calc_start_y(obj_x: int, obj_y: int, stack_objs: list[object]) -> int:
            if obj_y <= 0:
                return 0
            below = [o for o in stack_objs if o.x == obj_x and o.y < obj_y]
            if not below:
                return 0
            return max(calc_start_y(o.x, o.y, below) for o in below) + 1

        i = 0
        n_items = len(items)
        while i < n_items:
            cur_beat = items[i][0]
            cur_time = self.time_from_beat(cur_beat)
            same_notes: list[BeatmapColorNote] = []
            same_bombs: list[BeatmapBombNote] = []
            same_chains: list[BeatmapBurstSlider] = []
            same_walls: list[BeatmapObstacle] = []
            same_ends: list[_SliderEnd] = []

            j = i
            while j < n_items:
                t_j = self.time_from_beat(items[j][0])
                if j == i or _check_same_time(t_j, cur_time):
                    kind = items[j][1]
                    obj = items[j][2]
                    if kind == "note":
                        same_notes.append(obj)  # type: ignore
                    elif kind == "bomb":
                        same_bombs.append(obj)  # type: ignore
                    elif kind == "chain":
                        same_chains.append(obj)  # type: ignore
                    elif kind == "wall":
                        same_walls.append(obj)  # type: ignore
                    elif kind == "arc_end":
                        same_ends.append(obj)  # type: ignore
                    j += 1
                else:
                    break
            i = j

            notes_and_bombs: list[object] = [*same_notes, *same_bombs]

            # Chains
            chain_start_ys = [OBJECT_FLOOR_OFFSET for _ in same_chains]

            # Snap angles
            red_snap, blue_snap = self._get_snap_angles(same_notes)

            arc_attachment = False
            chain_attachment = False
            beat_sim_notes: list[SimNote] = []

            for n in same_notes:
                px, py = calculate_object_position(
                    n.x, n.y, n.custom_data.coordinates if n.custom_data else None,
                    self.mapping_extensions,
                )
                ang = calculate_object_angle(n.d, n.a, self.mapping_extensions)
                if n.custom_data and n.custom_data.angle is not None:
                    ang = n.custom_data.angle
                if n.c == 0 and red_snap is not None:
                    ang = red_snap
                elif n.c == 1 and blue_snap is not None:
                    ang = blue_snap

                sy = float(calc_start_y(n.x, n.y, notes_and_bombs)) * START_Y_SPACING + OBJECT_FLOOR_OFFSET

                # Chain head attachment
                is_chain_head = False
                for ci, ch in enumerate(same_chains):
                    if ch.x == n.x and ch.y == n.y and ch.c == n.c:
                        is_chain_head = True
                        chain_start_ys[ci] = sy
                        break
                chain_attachment = chain_attachment or is_chain_head

                # Arc attachment
                for end in same_ends:
                    if not end.attached and end_attaches(end, n.x, n.y, n.custom_data.coordinates if n.custom_data else None):
                        end.start_y = sy
                        end.attached = True
                        arc_attachment = True

                cd = n.custom_data
                custom_col = Color.from_custom_array(cd.color) if (cd and cd.color) else None
                custom_njs = cd.note_jump_movement_speed if cd else None
                custom_rt = self.get_custom_rt(cd.note_jump_start_beat_offset) if (cd and cd.note_jump_start_beat_offset is not None) else None

                beat_sim_notes.append(
                    SimNote(
                        beat=n.b,
                        time=cur_time,
                        x=px,
                        y=py,
                        color=n.c,
                        angle=ang,
                        start_y=sy,
                        flip_start_x=px,
                        flip_y_height=0.0,
                        is_dot=(n.d == 8),
                        is_chain_head=is_chain_head,
                        custom_color=custom_col,
                        custom_njs=custom_njs,
                        custom_rt=custom_rt,
                    )
                )

            if len(same_notes) == 2 and not arc_attachment and not chain_attachment:
                h0, h1 = self._get_flip_y_heights(same_notes[0], same_notes[1])
                beat_sim_notes[0].flip_y_height = h0
                beat_sim_notes[1].flip_y_height = h1
                if h0 != 0.0:
                    beat_sim_notes[0].flip_start_x = beat_sim_notes[1].x
                if h1 != 0.0:
                    beat_sim_notes[1].flip_start_x = beat_sim_notes[0].x

            notes_out.extend(beat_sim_notes)

            # Bombs
            for b in same_bombs:
                px, py = calculate_object_position(
                    b.x, b.y, b.custom_data.coordinates if b.custom_data else None,
                    self.mapping_extensions,
                )
                sy = float(calc_start_y(b.x, b.y, notes_and_bombs)) * START_Y_SPACING + OBJECT_FLOOR_OFFSET
                for end in same_ends:
                    if not end.attached and end_attaches(end, b.x, b.y, b.custom_data.coordinates if b.custom_data else None):
                        end.start_y = sy
                        end.attached = True

                cd = b.custom_data
                custom_col = Color.from_custom_array(cd.color) if (cd and cd.color) else None
                custom_njs = cd.note_jump_movement_speed if cd else None
                custom_rt = self.get_custom_rt(cd.note_jump_start_beat_offset) if (cd and cd.note_jump_start_beat_offset is not None) else None

                bombs_out.append(
                    SimBomb(
                        beat=b.b,
                        time=cur_time,
                        x=px,
                        y=py,
                        start_y=sy,
                        custom_color=custom_col,
                        custom_njs=custom_njs,
                        custom_rt=custom_rt,
                    )
                )

            # Chain links & tail arc attachment
            for ci, ch in enumerate(same_chains):
                for end in same_ends:
                    if not end.attached and end_attaches(end, ch.tx, ch.ty, ch.custom_data.tail_coordinates if ch.custom_data else None):
                        end.start_y = chain_start_ys[ci]
                        end.attached = True
                chain_links_out.extend(self._create_chain_links(ch, chain_start_ys[ci]))

            # Walls
            for w in same_walls:
                walls_out.append(self._create_wall(w))

        # Build arcs from paired ends
        for idx, a in enumerate(bm.arcs):
            arcs_out.append(self._create_arc(a, slider_heads[idx], slider_tails[idx]))

        notes_out.sort(key=lambda o: o.time)
        bombs_out.sort(key=lambda o: o.time)
        walls_out.sort(key=lambda o: o.time)
        chain_links_out.sort(key=lambda o: o.time)
        arcs_out.sort(key=lambda o: o.time)

        self.notes = notes_out
        self.note_times = [o.time for o in notes_out]
        self.bombs = bombs_out
        self.bomb_times = [o.time for o in bombs_out]
        self.walls = walls_out
        self.chain_links = chain_links_out
        self.chain_link_times = [o.time for o in chain_links_out]
        self.arcs = arcs_out

    def _get_snap_angles(self, same_beat_notes: list[BeatmapColorNote]) -> tuple[Optional[float], Optional[float]]:
        red = [n for n in same_beat_notes if n.c == 0]
        blue = [n for n in same_beat_notes if n.c == 1]

        def snap_pair(pair: list[BeatmapColorNote]) -> Optional[float]:
            if len(pair) != 2:
                return None
            n1, n2 = pair[0], pair[1]
            has_dot = (n1.d == 8) or (n2.d == 8)
            if not has_dot and (n1.x == n2.x or n1.y == n2.y):
                return None
            if not (n1.d == n2.d or has_dot):
                return None
            p1 = calculate_object_position(n1.x, n1.y, n1.custom_data.coordinates if n1.custom_data else None, self.mapping_extensions)
            p2 = calculate_object_position(n2.x, n2.y, n2.custom_data.coordinates if n2.custom_data else None, self.mapping_extensions)
            dx, dy = p1[0] - p2[0], p1[1] - p2[1]
            a1 = calculate_object_angle(n1.d, 0.0, self.mapping_extensions)
            a2 = calculate_object_angle(n2.d, 0.0, self.mapping_extensions)
            desired = math.degrees(math.atan2(-dx, dy))
            ref = a2 if n1.d == 8 else a1
            if abs(_delta_angle(desired, ref)) > 90.0:
                desired = math.degrees(math.atan2(dx, -dy))
            if (n1.d != 8 and abs(_delta_angle(desired, a1)) > 40.0) or (n2.d != 8 and abs(_delta_angle(desired, a2)) > 40.0):
                return None
            return desired

        return (snap_pair(red), snap_pair(blue))

    @staticmethod
    def _get_flip_y_heights(first: BeatmapColorNote, second: BeatmapColorNote) -> tuple[float, float]:
        if first.c == second.c:
            return (0.0, 0.0)
        if (first.c == 0 and first.x <= second.x) or (first.c == 1 and first.x >= second.x):
            return (0.0, 0.0)
        over, under = 0.45, -0.15
        if first.c == 0:
            return (under, over) if first.y < second.y else (over, under)
        return (over, under) if first.y > second.y else (under, over)

    def _create_chain_links(self, ch: BeatmapBurstSlider, start_y: float) -> list[SimChainLink]:
        start_x, start_py = calculate_object_position(
            ch.x, ch.y, ch.custom_data.coordinates if ch.custom_data else None,
            self.mapping_extensions, clamp_x=False,
        )
        end_x, end_py = calculate_object_position(
            ch.tx, ch.ty, ch.custom_data.tail_coordinates if ch.custom_data else None,
            self.mapping_extensions, clamp_x=False,
        )
        ang = calculate_object_angle(ch.d, 0.0, self.mapping_extensions)
        dist = math.hypot(end_x - start_x, end_py - start_py)
        dvx, dvy = direction_vector(ang)
        mid_x = start_x + dvx * dist * 0.5
        mid_y = start_py + dvy * dist * 0.5

        squish = 1.0 if ch.s < 0.001 else ch.s
        duration = ch.tb - ch.b
        cd = ch.custom_data
        custom_col = Color.from_custom_array(cd.color) if (cd and cd.color) else None
        custom_njs = cd.note_jump_movement_speed if cd else None
        custom_rt = self.get_custom_rt(cd.note_jump_start_beat_offset) if (cd and cd.note_jump_start_beat_offset is not None) else None

        links: list[SimChainLink] = []
        seg_count = max(1, ch.sc)
        for idx in range(1, seg_count):
            tp = idx / float(seg_count - 1) if seg_count > 1 else 1.0
            beat = ch.b + duration * tp
            t = tp * squish
            inv = 1.0 - t
            lx = inv * inv * start_x + 2.0 * inv * t * mid_x + t * t * end_x
            ly = inv * inv * start_py + 2.0 * inv * t * mid_y + t * t * end_py
            dx = 2.0 * inv * (mid_x - start_x) + 2.0 * t * (end_x - mid_x)
            dy = 2.0 * inv * (mid_y - start_py) + 2.0 * t * (end_py - mid_y)
            lang = math.degrees(math.atan2(dx, -dy))
            links.append(
                SimChainLink(
                    beat=beat,
                    time=self.time_from_beat(beat),
                    x=lx,
                    y=ly,
                    color=ch.c,
                    angle=lang,
                    start_y=start_y,
                    custom_color=custom_col,
                    custom_njs=custom_njs,
                    custom_rt=custom_rt,
                )
            )
        return links

    def _create_wall(self, o: BeatmapObstacle) -> SimWall:
        cd = o.custom_data
        width_val = float(o.w)
        height_val = float(o.h)
        if cd and cd.size:
            width_val = cd.size[0]
            if len(cd.size) > 1:
                height_val = cd.size[1]

        y = o.y
        if not self.mapping_extensions and not self.noodle_extensions:
            y = max(0, min(4 if self.use_v4_walls else 2, y))
            height_val = min(height_val, 5.0 - y)

        if self.mapping_extensions:
            world_w = _me_precision(width_val) * LANE_WIDTH
            world_h = _me_precision(height_val) * WALL_H_SCALE
        else:
            world_w = width_val * LANE_WIDTH
            world_h = height_val * WALL_H_SCALE

        if cd and cd.coordinates and len(cd.coordinates) >= 2:
            wx = GRID_BOTTOM_LEFT_X + (cd.coordinates[0] + 2.0) * LANE_WIDTH
            wy = GRID_BOTTOM_LEFT_Y + cd.coordinates[1] * WALL_H_SCALE
        elif self.mapping_extensions:
            wx = GRID_BOTTOM_LEFT_X + _me_precision(float(o.x)) * LANE_WIDTH
            wy = GRID_BOTTOM_LEFT_Y + _me_precision(float(y)) * WALL_H_SCALE
        else:
            wx = GRID_BOTTOM_LEFT_X + float(o.x) * LANE_WIDTH
            wy = GRID_BOTTOM_LEFT_Y + float(y) * WALL_H_SCALE

        wx += (world_w - LANE_WIDTH) * 0.5
        wy += world_h * 0.5

        beat = o.b
        dur = o.d
        if dur < 0.0:
            beat = beat + dur
            dur = -dur

        t0 = self.time_from_beat(beat)
        t1 = self.time_from_beat(beat + dur)

        return SimWall(
            beat=beat,
            time=t0,
            end_time=t1,
            duration_beats=dur,
            duration_time=t1 - t0,
            x=wx,
            y=wy,
            width=max(abs(world_w), MIN_WALL_SIZE) * _sign(world_w or 1.0),
            height=max(abs(world_h), MIN_WALL_SIZE) * _sign(world_h or 1.0),
            clamp_player_height=(cd is None or cd.coordinates is None) and not (self.mapping_extensions and abs(o.y) >= 1000),
            custom_color=Color.from_custom_array(cd.color) if (cd and cd.color) else None,
            custom_njs=cd.note_jump_movement_speed if cd else None,
            custom_rt=self.get_custom_rt(cd.note_jump_start_beat_offset) if (cd and cd.note_jump_start_beat_offset is not None) else None,
        )

    def _create_arc(self, a: BeatmapSlider, head_end, tail_end) -> SimArc:
        cd = a.custom_data
        hp = calculate_object_position(a.x, a.y, cd.coordinates if cd else None, self.mapping_extensions, clamp_x=False)
        tp = calculate_object_position(a.tx, a.ty, cd.tail_coordinates if cd else None, self.mapping_extensions, clamp_x=False)
        ha = calculate_object_angle(a.d, 0.0, self.mapping_extensions)
        ta = calculate_object_angle(a.tc, 0.0, self.mapping_extensions)
        hd_vec = (0.0, 0.0) if a.d == 8 else direction_vector(ha)
        td_vec = (0.0, 0.0) if a.tc == 8 else (-direction_vector(ta)[0], -direction_vector(ta)[1])

        h_ctrl = (hp[0] + hd_vec[0] * a.mu * 2.5, hp[1] + hd_vec[1] * a.mu * 2.5)
        t_ctrl = (tp[0] + td_vec[0] * a.tmu * 2.5, tp[1] + td_vec[1] * a.tmu * 2.5)

        hb, tb = a.b, a.tb
        h_cut = a.d
        if tb < hb:
            hb, tb = tb, hb
            hp, tp = tp, hp
            ha, ta = ta, ha
            h_cut = a.tc
            hd_vec, td_vec = td_vec, hd_vec
            h_ctrl, t_ctrl = t_ctrl, h_ctrl

        diff_a = abs(ha - ta)
        same_plane = _approx(diff_a, 0.0) or _approx(diff_a, 180.0)
        mid_rot = max(0, min(2, a.m)) if (same_plane and a.x == a.tx) else 0

        half_off = 0.225
        has_head_att = bool(head_end.attached)
        head_sy = hp[1]
        tail_sy = tp[1]
        if head_end.attached:
            ox, oy = hd_vec[0] * half_off, hd_vec[1] * half_off
            hp = (hp[0] + ox, hp[1] + oy)
            h_ctrl = (h_ctrl[0] + ox, h_ctrl[1] + oy)
            head_sy = head_end.start_y + oy
        if tail_end.attached:
            ox, oy = td_vec[0] * half_off, td_vec[1] * half_off
            tp = (tp[0] + ox, tp[1] + oy)
            t_ctrl = (t_ctrl[0] + ox, t_ctrl[1] + oy)
            tail_sy = tail_end.start_y + oy

        arc = SimArc(
            beat=hb,
            time=self.time_from_beat(hb),
            tail_beat=tb,
            tail_time=self.time_from_beat(tb),
            color=a.c,
            x=hp[0],
            y=hp[1],
            tail_x=tp[0],
            tail_y=tp[1],
            head_control=h_ctrl,
            tail_control=t_ctrl,
            head_angle=ha,
            head_dot=(h_cut == 8),
            has_head_attachment=has_head_att,
            head_start_y=head_sy,
            tail_start_y=tail_sy,
            mid_rotation=mid_rot,
            custom_color=Color.from_custom_array(cd.color) if (cd and cd.color) else None,
            custom_njs=cd.note_jump_movement_speed if cd else None,
            custom_rt=self.get_custom_rt(cd.note_jump_start_beat_offset) if (cd and cd.note_jump_start_beat_offset is not None) else None,
        )
        arc.base_curve = self._build_arc_curve(arc)
        return arc

    def _build_arc_curve(self, arc: SimArc) -> list[tuple[float, float, float]]:
        duration = max(0.001, arc.tail_time - arc.time)
        njs = arc.custom_njs if arc.custom_njs is not None else self.base_njs
        length = duration * njs

        p0 = (arc.x, arc.y, 0.0)
        p1 = (arc.head_control[0], arc.head_control[1], 0.0)
        p2 = (arc.tail_control[0], arc.tail_control[1], length)
        p3 = (arc.tail_x, arc.tail_y, length)

        density = max(24, min(120, self.settings.get_int("arcdensity", 48)))
        count = max(density // 3, min(density * 3, int(density * duration) + 1))

        def bezier(q0, q1, q2, q3, t: float) -> tuple[float, float, float]:
            inv = 1.0 - t
            a0, a1, a2, a3 = inv ** 3, 3.0 * inv * inv * t, 3.0 * inv * t * t, t ** 3
            return (
                a0 * q0[0] + a1 * q1[0] + a2 * q2[0] + a3 * q3[0],
                a0 * q0[1] + a1 * q1[1] + a2 * q2[1] + a3 * q3[1],
                a0 * q0[2] + a1 * q1[2] + a2 * q2[2] + a3 * q3[2],
            )

        if arc.mid_rotation != 0:
            mid = [(p0[0] + p3[0]) * 0.5, (p0[1] + p3[1]) * 0.5, (p0[2] + p3[2]) * 0.5]
            rot_deg = -90.0 if arc.mid_rotation == 1 else 90.0
            if not arc.head_dot:
                dv = direction_vector(arc.head_angle + rot_deg)
                mid[0] += dv[0] * 2.5
                mid[1] += dv[1] * 2.5
            mid_t = tuple(mid)
            p1_dist = (abs(p1[0] - mid[0]), abs(p1[1] - mid[1]), abs(p1[2] - mid[2]))
            p2_dist = (abs(p2[0] - mid[0]), abs(p2[1] - mid[1]), abs(p2[2] - mid[2]))
            cx = 0.0 if _approx(p1[0] - p0[0], p2[0] - p3[0]) else (p1_dist[0] + p2_dist[0]) * 0.25
            cy = 0.0 if _approx(p1[1] - p0[1], p2[1] - p3[1]) else (p1_dist[1] + p2_dist[1]) * 0.25
            cz = (p1_dist[2] + p2_dist[2]) * 0.15
            if p1[0] < p2[0]:
                cx = -cx
            if p1[1] < p2[1]:
                cy = -cy
            hm_ctrl = (mid[0] + cx, mid[1] + cy, mid[2] - cz)
            mt_ctrl = (mid[0] - cx, mid[1] - cy, mid[2] + cz)
            if count % 2 == 0:
                count += 1
            mid_idx = count // 2 + 1
            pts = []
            for k in range(mid_idx):
                t = quad_in_out(k / float(mid_idx))
                pts.append(bezier(p0, p1, hm_ctrl, mid_t, t))
            for k in range(mid_idx, count):
                denom = max(1, count - mid_idx - 1)
                t = quad_in_out((k - mid_idx) / float(denom))
                pts.append(bezier(mid_t, mt_ctrl, p2, p3, t))
            return pts

        pts = []
        for k in range(count):
            t = quad_in_out(k / float(max(1, count - 1)))
            pts.append(bezier(p0, p1, p2, p3, t))
        return pts

    # --- Lighting ---

    def _build_lights(self, bm: BeatmapDifficultyData) -> None:
        env = self.difficulty.environment_name if self.difficulty else "DefaultEnvironment"
        flip_back = env in ("DragonsEnvironment", "FitBeatEnvironment")

        self.boost_events = sorted([(e.b, e.o) for e in bm.boost_events], key=lambda x: x[0])
        self.light_channels = {0: [], 1: [], 2: [], 3: [], 4: []}
        self.laser_speed_events = {12: [], 13: []}
        self.ring_spin_beats = []
        self.ring_zoom_beats = []

        def mirror_val(v: int) -> int:
            if 1 <= v <= 4:
                return v + 4
            if 5 <= v <= 8:
                return v - 4
            return v

        for ev in bm.basic_events:
            t = self.time_from_beat(ev.b)
            cd = ev.custom_data
            if ev.et in (0, 1, 2, 3, 4):
                val = mirror_val(ev.i) if (ev.et == 0 and flip_back) else ev.i
                self.light_channels[ev.et].append(
                    SimLightEvent(
                        beat=ev.b,
                        time=t,
                        event_type=ev.et,
                        value=val,
                        float_value=ev.f,
                        custom_color=Color.from_custom_array(cd.color) if (cd and cd.color) else None,
                        light_ids=set(cd.light_id) if (cd and cd.light_id) else None,
                        easing=cd.easing or "easeLinear" if cd else "easeLinear",
                        hsv_lerp=(cd.lerp_type == "HSV") if cd else False,
                    )
                )
            elif ev.et in (12, 13):
                spd = float(cd.speed if (cd and cd.speed is not None) else ev.i) * 20.0
                self.laser_speed_events[ev.et].append(
                    SimLightEvent(
                        beat=ev.b,
                        time=t,
                        event_type=ev.et,
                        value=ev.i,
                        float_value=ev.f,
                        speed=spd,
                        lock_rotation=cd.lock_rotation if cd else False,
                        direction=cd.direction if (cd and cd.direction is not None) else -1,
                    )
                )
            elif ev.et == 8:
                self.ring_spin_beats.append(t)
            elif ev.et == 9:
                self.ring_zoom_beats.append(t)

        for k in self.light_channels:
            self.light_channels[k].sort(key=lambda e: e.time)
        self.light_times = {k: [e.time for e in v] for k, v in self.light_channels.items()}
        for k in self.laser_speed_events:
            self.laser_speed_events[k].sort(key=lambda e: e.time)
        self.ring_spin_beats.sort()
        self.ring_zoom_beats.sort()

    def evaluate_lights(self) -> LightState:
        state = LightState()
        static = self.settings.get_bool("staticlights", False) or (
            self.scrubbing and self.settings.get_bool("staticlightswhilescrubbing", False)
        )
        if static:
            state.back_lasers = self.colors.light_2
            state.rings = self.colors.light_2
            state.center_lights = self.colors.light_2
            return state

        if self.boost_events:
            b_beats = [b[0] for b in self.boost_events]
            idx = bisect_right(b_beats, self.current_beat) - 1
            if idx >= 0:
                state.boost_active = self.boost_events[idx][1]

        c1 = self.colors.boost_light_1 if state.boost_active else self.colors.light_1
        c2 = self.colors.boost_light_2 if state.boost_active else self.colors.light_2
        cw = self.colors.boost_white_light if state.boost_active else self.colors.white_light
        use_chroma = self.settings.get_bool("chromalightcolors", True)

        def base_color(ev: SimLightEvent) -> Color:
            if use_chroma and ev.custom_color is not None:
                c = Color(ev.custom_color.r, ev.custom_color.g, ev.custom_color.b, ev.custom_color.a)
            elif ev.value in (5, 6, 7, 8):
                c = Color(c1.r, c1.g, c1.b, 1.0)
            elif ev.value in (1, 2, 3, 4):
                c = Color(c2.r, c2.g, c2.b, 1.0)
            elif ev.value in (9, 10, 11, 12):
                c = Color(cw.r, cw.g, cw.b, 1.0)
            else:
                return Color(0.0, 0.0, 0.0, 0.0)
            c.a *= ev.float_value
            return c

        def eval_channel(ch: int) -> Color:
            evs = self.light_channels[ch]
            times = self.light_times[ch]
            if not evs:
                return CLEAR
            idx = bisect_right(times, self.current_time) - 1
            if idx < 0:
                return CLEAR
            ev = evs[idx]
            nxt = evs[idx + 1] if idx + 1 < len(evs) else None
            v = ev.value
            if v in (0, 1, 4, 5, 8, 9, 12):
                col = base_color(ev)
                if nxt is not None and nxt.is_transition and nxt.time > ev.time:
                    tcol = base_color(nxt)
                    if v == 0:
                        col = Color(tcol.r, tcol.g, tcol.b, 0.0)
                    t = clamp01((self.current_time - ev.time) / (nxt.time - ev.time))
                    t = ease_from_string(ev.easing, t)
                    col = col.lerp_hsv(tcol, t) if ev.hsv_lerp else col.lerp(tcol, t)
                return col
            if v in (2, 6, 10):  # Flash
                col = base_color(ev)
                dt = self.current_time - ev.time
                if dt < 0.6:
                    t = clamp01(dt / 0.6)
                    col.a *= 1.2 + (1.0 - 1.2) * cubic_out(t)
                return col
            if v in (3, 7, 11):  # Fade
                col = base_color(ev)
                dt = self.current_time - ev.time
                if dt >= 1.5:
                    col.a = 0.0
                else:
                    t = clamp01(dt / 1.5)
                    col.a *= 1.2 * (1.0 - expo_out(t))
                return col
            return CLEAR

        state.back_lasers = eval_channel(0)
        state.rings = eval_channel(1)
        state.left_lasers = eval_channel(2)
        state.right_lasers = eval_channel(3)
        state.center_lights = eval_channel(4)

        for ch, attr in ((12, "left_laser_speed"), (13, "right_laser_speed")):
            sevs = self.laser_speed_events[ch]
            if sevs:
                stimes = [e.time for e in sevs]
                idx = bisect_right(stimes, self.current_time) - 1
                if idx >= 0:
                    setattr(state, attr, sevs[idx].speed)

        spin_dur = 0.75
        zoom_dur = 0.55
        if self.ring_spin_beats:
            s_idx = bisect_right(self.ring_spin_beats, self.current_time)
            # Compute smooth base rotation (ring 0) + staggered tunnel ripple for 7 rings
            base_ang = 0.0
            k_back = max(0, s_idx - 8)
            base_ang += k_back * 45.0
            for idx_s in range(k_back, s_idx):
                dt_s = self.current_time - self.ring_spin_beats[idx_s]
                base_ang += 45.0 * (1.0 if dt_s >= spin_dur else cubic_out(clamp01(dt_s / spin_dur)))
            state.ring_rotation = base_ang
            ring_rots: list[float] = []
            for r_i in range(7):
                t_r = self.current_time - r_i * 0.045
                r_idx = bisect_right(self.ring_spin_beats, t_r)
                rk_back = max(0, r_idx - 8)
                ang_r = rk_back * 45.0
                for idx_s in range(rk_back, r_idx):
                    dt_s = t_r - self.ring_spin_beats[idx_s]
                    ang_r += 45.0 * (1.0 if dt_s >= spin_dur else cubic_out(clamp01(dt_s / spin_dur)))
                ring_rots.append(ang_r)
            state.ring_rotations = tuple(ring_rots)
        else:
            state.ring_rotations = (0.0,) * 7

        if self.ring_zoom_beats:
            def _eval_zoom_at(t_q: float) -> float:
                z_idx = bisect_right(self.ring_zoom_beats, t_q)
                k0 = max(0, z_idx - 4)
                val = 1.0 if (k0 % 2 == 1) else 0.0
                for kz in range(k0, z_idx):
                    target = 1.0 if ((kz + 1) % 2 == 1) else 0.0
                    dt_z = t_q - self.ring_zoom_beats[kz]
                    p = 1.0 if dt_z >= zoom_dur else quad_in_out(clamp01(dt_z / zoom_dur))
                    val = val + (target - val) * p
                return val

            state.ring_zoom = _eval_zoom_at(self.current_time)
            state.ring_zooms = tuple(_eval_zoom_at(self.current_time - r_i * 0.03) for r_i in range(7))
        else:
            state.ring_zooms = (0.0,) * 7

        return state

    # --- Map Stats ---

    def _compute_stats(self, bm: BeatmapDifficultyData) -> None:
        s = MapStatsData(
            note_count=len(self.notes),
            bomb_count=len(self.bombs),
            wall_count=len(self.walls),
            arc_count=len(self.arcs),
            chain_count=self.chain_count,
            event_count=len(bm.basic_events) + len(bm.boost_events),
            njs_event_count=len(self.njs_events),
            bpm_event_count=len(self.bpm_changes),
        )
        if self.notes:
            start_r = self.notes[0].time
            end_r = self.notes[-1].time
            eff_len = max(0.01, end_r - start_r)
            beat_time = max(0.01, self.raw_time_from_beat(1.0, self.base_bpm))
            slider_prec = 1.0 / 9.0

            prev_red: Optional[SimNote] = None
            prev_blue: Optional[SimNote] = None
            swings16: list[float] = []
            swings8: list[float] = []
            swings4: list[float] = []
            notes16: list[float] = []
            notes8: list[float] = []
            notes4: list[float] = []
            pk_s16 = pk_s8 = pk_s4 = 0
            pk_n16 = pk_n8 = pk_n4 = 0

            for n in self.notes:
                prev = prev_red if n.color == 0 else prev_blue
                same_ang = prev is not None and (n.is_dot or prev.is_dot or _approx(prev.angle, n.angle))
                if prev is None or (not _check_same_time(n.time, prev.time) and ((n.beat - prev.beat) > slider_prec or not same_ang)):
                    s.swing_count += 1
                    swings16.append(n.time)
                    swings8.append(n.time)
                    swings4.append(n.time)
                notes16.append(n.time)
                notes8.append(n.time)
                notes4.append(n.time)

                while swings16 and swings16[0] < n.time - 16.0 * beat_time:
                    swings16.pop(0)
                while swings8 and swings8[0] < n.time - 8.0 * beat_time:
                    swings8.pop(0)
                while swings4 and swings4[0] < n.time - 4.0 * beat_time:
                    swings4.pop(0)
                while notes16 and notes16[0] < n.time - 16.0 * beat_time:
                    notes16.pop(0)
                while notes8 and notes8[0] < n.time - 8.0 * beat_time:
                    notes8.pop(0)
                while notes4 and notes4[0] < n.time - 4.0 * beat_time:
                    notes4.pop(0)

                pk_s16 = max(pk_s16, len(swings16))
                pk_s8 = max(pk_s8, len(swings8))
                pk_s4 = max(pk_s4, len(swings4))
                pk_n16 = max(pk_n16, len(notes16))
                pk_n8 = max(pk_n8, len(notes8))
                pk_n4 = max(pk_n4, len(notes4))

                if n.color == 0:
                    prev_red = n
                else:
                    prev_blue = n

            s.notes_per_second = round(s.note_count / eff_len, 2)
            s.swings_per_second = round(s.swing_count / eff_len, 2)
            s.sps_peak_16 = round(pk_s16 / (16.0 * beat_time), 2)
            s.sps_peak_8 = round(pk_s8 / (8.0 * beat_time), 2)
            s.sps_peak_4 = round(pk_s4 / (4.0 * beat_time), 2)
            s.nps_peak_16 = round(pk_n16 / (16.0 * beat_time), 2)
            s.nps_peak_8 = round(pk_n8 / (8.0 * beat_time), 2)
            s.nps_peak_4 = round(pk_n4 / (4.0 * beat_time), 2)

        self.stats = s
