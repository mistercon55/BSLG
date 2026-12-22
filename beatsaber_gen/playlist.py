"""Beat Saber .bplist playlist builder with exact SongCore SHA-1 custom_level hashes."""

from __future__ import annotations

import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from PIL import Image, ImageDraw

from .exporter import sanitize_folder_name
from .i18n import tr


def compute_level_hash(level_dir: Path) -> str:
    """Compute Beat Saber's exact 40-char uppercase SHA-1 over Info.dat + difficulty .dat bytes."""
    info_path = level_dir / "Info.dat"
    if not info_path.is_file():
        info_path = level_dir / "info.dat"
    if not info_path.is_file():
        raise FileNotFoundError(f"Info.dat not found in {level_dir}")

    info_bytes = info_path.read_bytes()
    info = json.loads(info_bytes.decode("utf-8-sig"))

    hasher = hashlib.sha1()
    hasher.update(info_bytes)

    for bset in info.get("_difficultyBeatmapSets") or []:
        for dm in bset.get("_difficultyBeatmaps") or []:
            fname = dm.get("_beatmapFilename")
            if not fname:
                continue
            diff_path = level_dir / fname
            if diff_path.is_file():
                hasher.update(diff_path.read_bytes())

    return hasher.hexdigest().upper()


def _load_square_image(path: Path, size: int) -> Optional[Image.Image]:
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            return rgb.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)
    except Exception:
        return None


def build_playlist_cover_b64(
    level_dirs: Iterable[Path],
    custom_cover_path: Optional[Path] = None,
    preferred_cover_dir: Optional[Path] = None,
    size: int = 512,
) -> str:
    """Create a 'base64,...' JPEG cover from custom file, chosen track cover.jpg, or first cover."""
    canvas: Optional[Image.Image] = None

    if custom_cover_path is not None and custom_cover_path.is_file():
        canvas = _load_square_image(custom_cover_path, size)

    if canvas is None and preferred_cover_dir is not None:
        pref_cp = preferred_cover_dir / "cover.jpg"
        if pref_cp.is_file():
            canvas = _load_square_image(pref_cp, size)

    if canvas is None:
        for ld in level_dirs:
            cp = ld / "cover.jpg"
            if cp.is_file():
                canvas = _load_square_image(cp, size)
                if canvas is not None:
                    break

    if canvas is None:
        canvas = Image.new("RGB", (size, size), (16, 20, 32))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((24, 24, size - 24, size - 24), outline=(45, 115, 225), width=6)

    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"base64,{b64}"


def export_bplist(
    out_dir: Path,
    title: str,
    author: str,
    level_entries: List[Tuple[Path, str, str]],
    description: str = "",
    custom_cover_path: Optional[Path] = None,
    preferred_cover_dir: Optional[Path] = None,
) -> Path:
    """Write a Beat Saber .bplist file into out_dir referencing all generated custom levels."""
    if not level_entries:
        raise ValueError("Cannot create an empty playlist.")

    out_dir.mkdir(parents=True, exist_ok=True)
    clean_title = (title or "").strip() or f"BSLG Pack ({len(level_entries)})"
    clean_author = (author or "").strip() or "BSLG"
    clean_desc = (description or "").strip() or tr(
        f"Created with BSLG Standalone ({len(level_entries)} tracks)",
        f"Создано в BSLG Standalone ({len(level_entries)} треков)",
    )

    songs = []
    level_dirs: List[Path] = []
    for level_dir, song_name, mapper_name in level_entries:
        lvl_hash = compute_level_hash(level_dir)
        songs.append(
            {
                "songName": song_name or level_dir.name,
                "levelAuthorName": mapper_name or clean_author,
                "hash": lvl_hash,
                "levelid": f"custom_level_{lvl_hash}",
            }
        )
        level_dirs.append(level_dir)

    image_b64 = build_playlist_cover_b64(
        level_dirs,
        custom_cover_path=custom_cover_path,
        preferred_cover_dir=preferred_cover_dir,
    )

    payload = {
        "playlistTitle": clean_title,
        "playlistAuthor": clean_author,
        "playlistDescription": clean_desc,
        "songs": songs,
        "image": image_b64,
    }

    base_stem = sanitize_folder_name(clean_title)
    out_path = out_dir / f"{base_stem}.bplist"
    if out_path.exists():
        idx = 2
        while (out_dir / f"{base_stem} ({idx}).bplist").exists():
            idx += 1
        out_path = out_dir / f"{base_stem} ({idx}).bplist"

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
