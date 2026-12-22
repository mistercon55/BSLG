"""Audio I/O, metadata extraction, cover art handling, and OGG/Vorbis (.egg) export."""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable, Optional

import mutagen
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Hide console windows spawned by ffmpeg when running from GUI on Windows.
_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

APP_ROOT = Path(__file__).resolve().parent.parent
FFMPEG_PATH = APP_ROOT / "bin" / "ffmpeg.exe"


@dataclass
class TrackMetadata:
    title: str
    artist: str
    sub_name: str = ""
    cover_image: Optional[Image.Image] = None


def get_ffmpeg_exe() -> str:
    """Return path to bundled local ffmpeg.exe (falls back to system PATH if missing)."""
    if FFMPEG_PATH.is_file():
        return str(FFMPEG_PATH)
    return "ffmpeg"


def extract_metadata(audio_path: Path) -> TrackMetadata:
    """Read title, artist, and embedded cover art from mp3/wav/flac using mutagen."""
    fallback_title = audio_path.stem.replace("_", " ").strip() or "Untitled"
    title = fallback_title
    artist = "Unknown Artist"
    cover_bytes: Optional[bytes] = None

    # Common "Artist - Title" filename fallback
    if " - " in fallback_title:
        parts = fallback_title.split(" - ", 1)
        if parts[0].strip() and parts[1].strip():
            artist = parts[0].strip()
            title = parts[1].strip()

    try:
        audio = mutagen.File(str(audio_path))
        if audio is not None:
            tags = audio.tags
            if tags is not None:
                # ID3 tags (MP3)
                if hasattr(tags, "getall"):
                    tit2 = tags.get("TIT2")
                    tpe1 = tags.get("TPE1")
                    if tit2 and getattr(tit2, "text", None):
                        title = str(tit2.text[0]).strip() or title
                    if tpe1 and getattr(tpe1, "text", None):
                        artist = str(tpe1.text[0]).strip() or artist
                    apics = tags.getall("APIC")
                    if apics:
                        cover_bytes = apics[0].data
                # Vorbis / FLAC / MP4-like dict tags
                if cover_bytes is None and hasattr(audio, "pictures") and audio.pictures:
                    cover_bytes = audio.pictures[0].data
                for key in ("title", "TITLE", "\xa9nam"):
                    if key in tags and tags[key]:
                        val = tags[key][0] if isinstance(tags[key], list) else tags[key]
                        if str(val).strip():
                            title = str(val).strip()
                            break
                for key in ("artist", "ARTIST", "\xa9ART"):
                    if key in tags and tags[key]:
                        val = tags[key][0] if isinstance(tags[key], list) else tags[key]
                        if str(val).strip():
                            artist = str(val).strip()
                            break
    except Exception:
        pass

    cover_img: Optional[Image.Image] = None
    if cover_bytes:
        try:
            cover_img = Image.open(BytesIO(cover_bytes)).convert("RGB")
        except Exception:
            cover_img = None

    return TrackMetadata(title=title, artist=artist, cover_image=cover_img)


def decode_audio_stereo(audio_path: Path, sample_rate: int = 44100) -> np.ndarray:
    """Decode any audio file (mp3/wav/flac/ogg) into float32 array of shape (2, N)."""
    cmd = [
        get_ffmpeg_exe(),
        "-v", "error",
        "-i", str(audio_path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "2",
        "-ar", str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_SUBPROCESS_FLAGS,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg decode failed for {audio_path.name}: {err}")

    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    n_frames = len(pcm) // 2
    if n_frames == 0:
        raise RuntimeError(f"Audio file {audio_path.name} contains no audio samples.")
    stereo = pcm[: n_frames * 2].reshape(n_frames, 2).T.copy()
    return stereo


def export_song_egg(
    audio_path: Path,
    out_egg_path: Path,
    pad_start_sec: float = 0.0,
    quality: int = 6,
    duration_sec: float = 0.0,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> None:
    """Convert input audio to OGG Vorbis (song.egg), optionally prepending silence for beat alignment."""
    cmd = [
        get_ffmpeg_exe(),
        "-y",
        "-v", "error",
        "-i", str(audio_path),
    ]
    if pad_start_sec > 0.002:
        delay_ms = int(round(pad_start_sec * 1000.0))
        cmd.extend(["-af", f"adelay={delay_ms}|{delay_ms}"])
    if progress_cb is not None and duration_sec > 0.5:
        cmd.extend(["-progress", "pipe:1", "-nostats"])
    cmd.extend([
        "-vn",
        "-c:a", "libvorbis",
        "-q:a", str(quality),
        "-f", "ogg",
        str(out_egg_path),
    ])
    if progress_cb is not None and duration_sec > 0.5:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        last_pct = -1
        if proc.stdout is not None:
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                    try:
                        us = float(line.split("=", 1)[1])
                        frac = max(0.0, min(0.99, (us / 1_000_000.0) / duration_sec))
                        pct = int(frac * 100)
                        if pct >= last_pct + 4:
                            last_pct = pct
                            progress_cb(frac)
                    except Exception:
                        pass
                elif line == "progress=end":
                    progress_cb(1.0)
        _, err_txt = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg OGG export failed: {err_txt}")
        return

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_SUBPROCESS_FLAGS,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg OGG export failed: {err}")


def save_cover_jpg(
    meta: TrackMetadata,
    out_cover_path: Path,
    bpm: float,
    size: int = 512,
) -> None:
    """Save square 512x512 cover.jpg (from embedded art or generated neon Beat Saber artwork)."""
    if meta.cover_image is not None:
        img = meta.cover_image.copy()
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
        img = img.resize((size, size), Image.Resampling.LANCZOS)
        img.save(out_cover_path, format="JPEG", quality=92)
        return

    # Generate stylish procedural cover art
    img = Image.new("RGB", (size, size), (12, 14, 24))
    draw = ImageDraw.Draw(img)

    # Background radial-like neon glow
    glow = Image.new("RGB", (size, size), (12, 14, 24))
    gdraw = ImageDraw.Draw(glow)
    # Red left glow, Blue right glow
    gdraw.ellipse((-80, 60, 320, 460), fill=(195, 28, 52))
    gdraw.ellipse((200, 60, 600, 460), fill=(26, 120, 225))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=75))
    img = Image.blend(img, glow, alpha=0.55)
    draw = ImageDraw.Draw(img)

    # Geometric Beat Saber-inspired diamond grid
    cx, cy = size // 2, size // 2 - 20
    for r, col, width in [(165, (255, 65, 90), 3), (125, (70, 175, 255), 3), (82, (235, 240, 255), 2)]:
        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        draw.polygon(pts, outline=col, width=width)

    # Stylized opposing saber slash triangles
    draw.polygon([(cx - 48, cy + 12), (cx - 12, cy - 34), (cx - 12, cy + 12)], fill=(235, 45, 70))
    draw.polygon([(cx + 48, cy - 12), (cx + 12, cy + 34), (cx + 12, cy - 12)], fill=(45, 155, 255))

    # Text footer
    try:
        font_title = ImageFont.truetype("arialbd.ttf", 28)
        font_artist = ImageFont.truetype("arial.ttf", 20)
        font_bpm = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font_title = ImageFont.load_default()
        font_artist = font_title
        font_bpm = font_title

    title_txt = meta.title[:28] + ("..." if len(meta.title) > 28 else "")
    artist_txt = meta.artist[:34] + ("..." if len(meta.artist) > 34 else "")
    bpm_txt = f"{round(bpm)} BPM  |  AUTO-MAPPED"

    draw.rectangle((0, size - 118, size, size), fill=(8, 10, 18))
    draw.text((size // 2, size - 90), title_txt, fill=(245, 247, 255), font=font_title, anchor="mm")
    draw.text((size // 2, size - 56), artist_txt, fill=(175, 190, 220), font=font_artist, anchor="mm")
    draw.text((size // 2, size - 26), bpm_txt, fill=(110, 175, 255), font=font_bpm, anchor="mm")

    img.save(out_cover_path, format="JPEG", quality=92)
