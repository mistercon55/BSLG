"""Standalone local settings management stored strictly inside the package folder."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Optional

from .colors import Color, DEFAULT_COLORS

DEFAULT_SETTINGS_FILE = Path(__file__).resolve().parent / "user_settings.json"


def _default_bools() -> dict[str, bool]:
    return {
        "chromaobjectcolors": True,
        "chromalightcolors": True,
        "environmentcolors": True,
        "difficultycolors": True,
        "playercolors": True,
        "coloroverride": False,
        "staticlights": False,
        "staticlightswhilescrubbing": False,
        "variablenjs": True,
        "simplenotes": False,
        "simplebombs": False,
        "rotateanimations": True,
        "moveanimations": True,
        "flipanimations": True,
        "arcfadeanimation": True,
        "arctextureanimation": True,
        "randomhitsoundpitch": True,
    }


def _default_ints() -> dict[str, int]:
    return {
        "hitsound": 0,
        "arcdensity": 48,
        "camerafov": 80,
        "cameratilt": 0,
        "freecamfov": 80,
        "framecap": 60,
    }


def _default_floats() -> dict[str, float]:
    return {
        "musicvolume": 0.5,
        "hitsoundvolume": 0.5,
        "chainvolume": 0.8,
        "wallopacity": 0.5,
        "notesize": 1.0,
        "ambientlightbrightness": 0.0,
        "lightglowbrightness": 1.0,
        "arcbrightness": 1.0,
        "arcwidth": 0.5,
        "cameraposition": -2.0,
        "playerheight": 1.8,
        "freecamsensitivity": 1.0,
        "renderscale": 1.0,
        # Custom override colors
        "leftnotecolor.r": DEFAULT_COLORS.left_note.r,
        "leftnotecolor.g": DEFAULT_COLORS.left_note.g,
        "leftnotecolor.b": DEFAULT_COLORS.left_note.b,
        "rightnotecolor.r": DEFAULT_COLORS.right_note.r,
        "rightnotecolor.g": DEFAULT_COLORS.right_note.g,
        "rightnotecolor.b": DEFAULT_COLORS.right_note.b,
        "lightcolor1.r": DEFAULT_COLORS.light_1.r,
        "lightcolor1.g": DEFAULT_COLORS.light_1.g,
        "lightcolor1.b": DEFAULT_COLORS.light_1.b,
        "lightcolor2.r": DEFAULT_COLORS.light_2.r,
        "lightcolor2.g": DEFAULT_COLORS.light_2.g,
        "lightcolor2.b": DEFAULT_COLORS.light_2.b,
        "whitelightcolor.r": 1.0,
        "whitelightcolor.g": 1.0,
        "whitelightcolor.b": 1.0,
        "boostlightcolor1.r": DEFAULT_COLORS.boost_light_1.r,
        "boostlightcolor1.g": DEFAULT_COLORS.boost_light_1.g,
        "boostlightcolor1.b": DEFAULT_COLORS.boost_light_1.b,
        "boostlightcolor2.r": DEFAULT_COLORS.boost_light_2.r,
        "boostlightcolor2.g": DEFAULT_COLORS.boost_light_2.g,
        "boostlightcolor2.b": DEFAULT_COLORS.boost_light_2.b,
        "boostwhitelightcolor.r": 1.0,
        "boostwhitelightcolor.g": 1.0,
        "boostwhitelightcolor.b": 1.0,
        "wallcolor.r": DEFAULT_COLORS.wall.r,
        "wallcolor.g": DEFAULT_COLORS.wall.g,
        "wallcolor.b": DEFAULT_COLORS.wall.b,
    }


class SettingsManager:
    """Instance-scoped settings manager with optional local JSON persistence."""

    def __init__(self, settings_path: Optional[Path | str] = DEFAULT_SETTINGS_FILE):
        self.settings_path = Path(settings_path) if settings_path is not None else None
        self.bools: dict[str, bool] = _default_bools()
        self.ints: dict[str, int] = _default_ints()
        self.floats: dict[str, float] = _default_floats()
        self._listeners: list[Callable[[str], None]] = []
        self.load()

    def subscribe(self, callback: Callable[[str], None]) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def _notify(self, name: str) -> None:
        for cb in list(self._listeners):
            cb(name)

    def load(self) -> None:
        if self.settings_path is None or not self.settings_path.exists():
            return
        try:
            raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
            if isinstance(raw.get("Bools"), dict):
                for k, v in raw["Bools"].items():
                    if k in self.bools:
                        self.bools[k] = bool(v)
            if isinstance(raw.get("Ints"), dict):
                for k, v in raw["Ints"].items():
                    if k in self.ints:
                        self.ints[k] = int(v)
            if isinstance(raw.get("Floats"), dict):
                for k, v in raw["Floats"].items():
                    if k in self.floats:
                        self.floats[k] = float(v)
        except Exception:
            pass

    def save(self) -> None:
        if self.settings_path is None:
            return
        try:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "Bools": self.bools,
                "Ints": self.ints,
                "Floats": self.floats,
            }
            self.settings_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def get_bool(self, name: str, default: bool = False) -> bool:
        return self.bools.get(name, default)

    def get_int(self, name: str, default: int = 0) -> int:
        return self.ints.get(name, default)

    def get_float(self, name: str, default: float = 0.0) -> float:
        return self.floats.get(name, default)

    def get_color(self, name: str) -> Color:
        return Color(
            self.get_float(f"{name}.r", 1.0),
            self.get_float(f"{name}.g", 1.0),
            self.get_float(f"{name}.b", 1.0),
            1.0,
        )

    def set(self, name: str, value: Any, save_now: bool = True, notify: bool = True) -> None:
        if isinstance(value, bool):
            self.bools[name] = value
        elif isinstance(value, int):
            self.ints[name] = value
        elif isinstance(value, float):
            self.floats[name] = value
        elif isinstance(value, Color):
            self.floats[f"{name}.r"] = float(value.r)
            self.floats[f"{name}.g"] = float(value.g)
            self.floats[f"{name}.b"] = float(value.b)
        if save_now:
            self.save()
        if notify:
            self._notify(name)

    def reset_defaults(self) -> None:
        self.bools = copy.deepcopy(_default_bools())
        self.ints = copy.deepcopy(_default_ints())
        self.floats = copy.deepcopy(_default_floats())
        self.save()
        self._notify("all")
