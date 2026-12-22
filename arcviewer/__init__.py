"""Standalone offline ArcViewer widget for CustomTkinter."""

from .colors import Color, ColorPalette, NullableColorPalette
from .engine import MapEngine, MapStatsData
from .loader import load_map
from .models import Difficulty, DifficultyCharacteristic, DifficultyRank, LoadedMap
from .renderer import SceneRenderer
from .settings import SettingsManager
from .widget import ArcViewerWidget

__all__ = [
    "ArcViewerWidget",
    "Color",
    "ColorPalette",
    "NullableColorPalette",
    "Difficulty",
    "DifficultyCharacteristic",
    "DifficultyRank",
    "LoadedMap",
    "MapEngine",
    "MapStatsData",
    "SceneRenderer",
    "SettingsManager",
    "load_map",
]
