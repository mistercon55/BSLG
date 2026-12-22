"""Lightweight RU / EN localization helper with persistent user preference."""

from __future__ import annotations

import json
from pathlib import Path

from .audio_io import APP_ROOT

_SETTINGS_FILE = APP_ROOT / "ui_settings.json"
_SUPPORTED = ("en", "ru")
_current_lang: str = "en"


def load_saved_lang(default: str = "en") -> str:
    """Load persisted UI language ('en' or 'ru') from ui_settings.json."""
    global _current_lang
    try:
        if _SETTINGS_FILE.is_file():
            data = json.loads(_SETTINGS_FILE.read_text(encoding="utf-8"))
            val = str(data.get("lang", default)).strip().lower()
            if val in _SUPPORTED:
                _current_lang = val
                return _current_lang
    except Exception:
        pass
    _current_lang = default if default in _SUPPORTED else "en"
    return _current_lang


def get_lang() -> str:
    return _current_lang


def set_lang(lang: str, persist: bool = True) -> str:
    """Switch active language between 'en' and 'ru' and optionally persist it."""
    global _current_lang
    norm = (lang or "en").strip().lower()
    if norm not in _SUPPORTED:
        norm = "en"
    _current_lang = norm
    if persist:
        try:
            payload: dict = {}
            if _SETTINGS_FILE.is_file():
                try:
                    loaded = json.loads(_SETTINGS_FILE.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        payload = loaded
                except Exception:
                    payload = {}
            payload["lang"] = norm
            _SETTINGS_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return _current_lang


def tr(en: str, ru: str) -> str:
    """Return English or Russian string according to the active language."""
    return ru if _current_lang == "ru" else en


load_saved_lang()
