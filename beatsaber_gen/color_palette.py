"""Extract Beat Saber note/light/wall color palettes from cover art and format Info.dat customData."""

from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from PIL import Image

_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


def normalize_hex(value: str, fallback: str = "#FFFFFF") -> str:
    """Normalize a hex color string to '#RRGGBB' uppercase, or return fallback if invalid."""
    raw = (value or "").strip()
    if not _HEX_RE.match(raw):
        return fallback
    return f"#{raw.lstrip('#').upper()}"


def is_valid_hex(value: str) -> bool:
    return bool(_HEX_RE.match((value or "").strip()))


def hex_to_rgb_tuple(hex_str: str) -> Tuple[int, int, int]:
    h = normalize_hex(hex_str).lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_tuple_to_hex(rgb: Tuple[int, int, int]) -> str:
    r = max(0, min(255, int(round(rgb[0]))))
    g = max(0, min(255, int(round(rgb[1]))))
    b = max(0, min(255, int(round(rgb[2]))))
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_bs_dict(hex_str: str) -> Dict[str, float]:
    r, g, b = hex_to_rgb_tuple(hex_str)
    return {
        "r": round(r / 255.0, 4),
        "g": round(g / 255.0, 4),
        "b": round(b / 255.0, 4),
    }


def _hsv_to_hex(h: float, s: float, v: float) -> str:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v)))
    return rgb_tuple_to_hex((r * 255.0, g * 255.0, b * 255.0))


def _hue_dist(h1: float, h2: float) -> float:
    d = abs((h1 % 1.0) - (h2 % 1.0))
    return min(d, 1.0 - d)


def _rgb_dist(rgb1: Tuple[int, int, int], rgb2: Tuple[int, int, int]) -> float:
    return ((rgb1[0] - rgb2[0]) ** 2 + (rgb1[1] - rgb2[1]) ** 2 + (rgb1[2] - rgb2[2]) ** 2) ** 0.5


@dataclass(frozen=True)
class LevelColorPalette:
    left_note: str = "#D92638"
    right_note: str = "#2280E8"
    env_left: str = "#D92638"
    env_right: str = "#2280E8"
    obstacle: str = "#C82848"

    def normalized(self) -> "LevelColorPalette":
        d = LevelColorPalette()
        return LevelColorPalette(
            left_note=normalize_hex(self.left_note, d.left_note),
            right_note=normalize_hex(self.right_note, d.right_note),
            env_left=normalize_hex(self.env_left, d.env_left),
            env_right=normalize_hex(self.env_right, d.env_right),
            obstacle=normalize_hex(self.obstacle, d.obstacle),
        )

    def to_beat_saber_custom_data(self) -> Dict[str, Dict[str, float]]:
        p = self.normalized()
        return {
            "_colorLeft": hex_to_bs_dict(p.left_note),
            "_colorRight": hex_to_bs_dict(p.right_note),
            "_envColorLeft": hex_to_bs_dict(p.env_left),
            "_envColorRight": hex_to_bs_dict(p.env_right),
            "_envColorLeftBoost": hex_to_bs_dict(p.env_right),
            "_envColorRightBoost": hex_to_bs_dict(p.env_left),
            "_obstacleColor": hex_to_bs_dict(p.obstacle),
        }


DEFAULT_PALETTE = LevelColorPalette()


def extract_palette_from_image(img: Image.Image) -> LevelColorPalette:
    """Extract actual dominant colors directly from cover artwork with no saturation/brightness clamps."""
    import numpy as np

    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h_px, w_px, _ = arr.shape
    step = max(1, min(h_px, w_px) // 96)
    sub = Image.fromarray(arr[::step, ::step], mode="RGB")
    quant = sub.quantize(colors=14, method=Image.Quantize.MEDIANCUT)
    raw_pal = quant.getpalette() or []
    counts = quant.getcolors() or []

    clusters: list[tuple[float, int, Tuple[int, int, int]]] = []
    total_px = max(1, sum(cnt for cnt, _ in counts))

    for cnt, idx in counts:
        base = idx * 3
        if base + 2 >= len(raw_pal):
            continue
        rgb = (int(raw_pal[base]), int(raw_pal[base + 1]), int(raw_pal[base + 2]))
        _, s, v = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
        area_w = (cnt / float(total_px)) ** 0.50
        # Visual prominence ranking only — preserves exact sampled RGB (including black, white, gray, dark, pastel)
        score = area_w * (0.45 + 0.55 * s) * (0.35 + 0.65 * v)
        clusters.append((score, cnt, rgb))

    if not clusters:
        return DEFAULT_PALETTE

    clusters.sort(key=lambda t: t[0], reverse=True)
    c1 = clusters[0][2]

    # Second distinct actual color from cover
    best_c2: Optional[Tuple[int, int, int]] = None
    best_c2_sc = -1.0
    for sc, _cnt, rgb in clusters[1:]:
        d = _rgb_dist(c1, rgb)
        if d < 55.0:
            continue
        sep = sc * (0.5 + d / 255.0)
        if sep > best_c2_sc:
            best_c2_sc = sep
            best_c2 = rgb

    if best_c2 is None:
        best_c2 = max((rgb for _, _, rgb in clusters[1:]), key=lambda rgb: _rgb_dist(c1, rgb), default=c1)

    # Third distinct actual color from cover for walls (or midpoint of the two dominant cover colors)
    c3: Optional[Tuple[int, int, int]] = None
    best_c3_sc = -1.0
    for sc, _cnt, rgb in clusters[1:]:
        d1 = _rgb_dist(c1, rgb)
        d2 = _rgb_dist(best_c2, rgb)
        if min(d1, d2) < 40.0:
            continue
        sep = sc * (0.5 + min(d1, d2) / 255.0)
        if sep > best_c3_sc:
            best_c3_sc = sep
            c3 = rgb
    if c3 is None:
        c3 = tuple(int(round((c1[k] + best_c2[k]) * 0.5)) for k in range(3))  # type: ignore[assignment]

    left_hex = rgb_tuple_to_hex(c1)
    right_hex = rgb_tuple_to_hex(best_c2)
    wall_hex = rgb_tuple_to_hex(c3)

    return LevelColorPalette(
        left_note=left_hex,
        right_note=right_hex,
        env_left=left_hex,
        env_right=right_hex,
        obstacle=wall_hex,
    )
