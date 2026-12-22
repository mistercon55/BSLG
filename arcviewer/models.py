"""Unified Beatmap (V2/V3/V4) data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

from .colors import Color, NullableColorPalette


class DifficultyCharacteristic(IntEnum):
    Standard = 0
    OneSaber = 1
    NoArrows = 2
    Ninety = 3
    ThreeSixty = 4
    Lightshow = 5
    Lawless = 6
    Legacy = 7
    Unknown = 99

    @classmethod
    def from_string(cls, name: str) -> "DifficultyCharacteristic":
        s = (name or "").strip()
        for suffix in ("OldDots", "-PinkPlay_Controllable"):
            if s.endswith(suffix):
                s = s[: -len(suffix)]
        for prefix in ("Inverse", "Inverted", "Vertical", "Horizontal"):
            if s.startswith(prefix):
                s = s[len(prefix) :]
        low = s.lower()
        if low == "360degree":
            return cls.ThreeSixty
        if low == "90degree":
            return cls.Ninety
        for member in cls:
            if member.name.lower() == low:
                return member
        return cls.Unknown


class DifficultyRank(IntEnum):
    Easy = 1
    Normal = 3
    Hard = 5
    Expert = 7
    ExpertPlus = 9

    @classmethod
    def from_string(cls, name: str) -> "DifficultyRank":
        low = (name or "").strip().lower()
        for member in cls:
            if member.name.lower() == low:
                return member
        return cls.ExpertPlus

    @property
    def default_label(self) -> str:
        return "Expert+" if self == DifficultyRank.ExpertPlus else self.name


@dataclass
class BeatmapBpmEvent:
    b: float = 0.0
    m: float = 120.0


@dataclass
class BeatmapRotationEvent:
    b: float = 0.0
    e: float = 0.0
    r: float = 0.0


@dataclass
class BeatmapNjsEvent:
    b: float = 0.0
    p: int = 0
    e: int = 0
    d: float = 0.0


@dataclass
class BeatmapCustomObjectData:
    coordinates: Optional[list[float]] = None
    color: Optional[list[float]] = None
    note_jump_movement_speed: Optional[float] = None
    note_jump_start_beat_offset: Optional[float] = None
    angle: Optional[float] = None
    size: Optional[list[float]] = None
    tail_coordinates: Optional[list[float]] = None


@dataclass
class BeatmapColorNote:
    b: float = 0.0
    x: int = 0
    y: int = 0
    c: int = 0
    d: int = 0
    a: int = 0
    custom_data: Optional[BeatmapCustomObjectData] = None


@dataclass
class BeatmapBombNote:
    b: float = 0.0
    x: int = 0
    y: int = 0
    custom_data: Optional[BeatmapCustomObjectData] = None


@dataclass
class BeatmapObstacle:
    b: float = 0.0
    x: int = 0
    y: int = 0
    d: float = 0.0
    w: int = 1
    h: int = 1
    custom_data: Optional[BeatmapCustomObjectData] = None


@dataclass
class BeatmapSlider:
    b: float = 0.0
    x: int = 0
    y: int = 0
    c: int = 0
    d: int = 0
    mu: float = 1.0
    tb: float = 0.0
    tx: int = 0
    ty: int = 0
    tc: int = 0
    tmu: float = 1.0
    m: int = 0
    custom_data: Optional[BeatmapCustomObjectData] = None


@dataclass
class BeatmapBurstSlider:
    b: float = 0.0
    x: int = 0
    y: int = 0
    c: int = 0
    d: int = 0
    tb: float = 0.0
    tx: int = 0
    ty: int = 0
    sc: int = 1
    s: float = 1.0
    custom_data: Optional[BeatmapCustomObjectData] = None


@dataclass
class BeatmapCustomBasicEventData:
    light_id: Optional[list[int]] = None
    color: Optional[list[float]] = None
    easing: Optional[str] = None
    lerp_type: Optional[str] = None
    lock_rotation: bool = False
    name_filter: Optional[str] = None
    rotation: Optional[float] = None
    step: Optional[float] = None
    prop: Optional[float] = None
    speed: Optional[float] = None
    direction: Optional[int] = None


@dataclass
class BeatmapBasicEvent:
    b: float = 0.0
    et: int = 0
    i: int = 0
    f: float = 1.0
    custom_data: Optional[BeatmapCustomBasicEventData] = None


@dataclass
class BeatmapBoostEvent:
    b: float = 0.0
    o: bool = False


@dataclass
class Bookmark:
    beat: float = 0.0
    label: str = ""
    text: str = ""
    color: Color = field(default_factory=lambda: Color(1.0, 1.0, 1.0, 1.0))


@dataclass
class BeatmapDifficultyData:
    version: str = "3.3.0"
    bpm_events: list[BeatmapBpmEvent] = field(default_factory=list)
    rotation_events: list[BeatmapRotationEvent] = field(default_factory=list)
    notes: list[BeatmapColorNote] = field(default_factory=list)
    bombs: list[BeatmapBombNote] = field(default_factory=list)
    walls: list[BeatmapObstacle] = field(default_factory=list)
    arcs: list[BeatmapSlider] = field(default_factory=list)
    chains: list[BeatmapBurstSlider] = field(default_factory=list)
    njs_events: list[BeatmapNjsEvent] = field(default_factory=list)
    basic_events: list[BeatmapBasicEvent] = field(default_factory=list)
    boost_events: list[BeatmapBoostEvent] = field(default_factory=list)
    bookmarks: list[Bookmark] = field(default_factory=list)


@dataclass
class Difficulty:
    characteristic: DifficultyCharacteristic = DifficultyCharacteristic.Standard
    difficulty_rank: DifficultyRank = DifficultyRank.ExpertPlus
    beatmap_difficulty: BeatmapDifficultyData = field(default_factory=BeatmapDifficultyData)
    note_jump_speed: float = 0.0
    spawn_offset: float = 0.0
    environment_name: str = "DefaultEnvironment"
    color_scheme: Optional[NullableColorPalette] = None
    song_core_colors: Optional[NullableColorPalette] = None
    mappers: list[str] = field(default_factory=list)
    lighters: list[str] = field(default_factory=list)
    label: str = "Expert+"
    requirements: list[str] = field(default_factory=list)
    force_one_saber: bool = False

    @property
    def is_one_saber(self) -> bool:
        return self.force_one_saber or self.characteristic == DifficultyCharacteristic.OneSaber


@dataclass
class BeatmapInfo:
    version: str = "4.0.0"
    title: str = ""
    sub_title: str = ""
    author: str = ""
    song_filename: str = ""
    song_duration: float = 0.0
    audio_data_filename: str = ""
    bpm: float = 120.0
    cover_image_filename: str = ""
    environment_names: list[str] = field(default_factory=lambda: ["DefaultEnvironment"])
    color_schemes: list[NullableColorPalette] = field(default_factory=list)
    song_time_offset: Optional[float] = None
    use_audio_metadata: bool = True


@dataclass
class LoadedMap:
    info: BeatmapInfo
    difficulties: list[Difficulty]
    song_bytes: bytes = b""
    song_filename: str = ""
    cover_bytes: Optional[bytes] = None
    source_path: str = ""
