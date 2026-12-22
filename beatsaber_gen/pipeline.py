"""End-to-end offline Beat Saber map generation pipeline."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .audio_io import TrackMetadata, decode_audio_stereo, extract_metadata
from .choreographer import generate_difficulty_map
from .color_palette import LevelColorPalette, extract_palette_from_image
from .exporter import export_level_folder
from .flow_rules import PlaystyleSettings
from .i18n import tr
from .lightshow import generate_lightshow
from .stem_analyzer import ProgressCallback, analyze_track


@dataclass
class GenerationOptions:
    audio_path: Path
    output_dir: Path
    title: Optional[str] = None
    artist: Optional[str] = None
    mapper_name: str = "BSLG"
    difficulties: tuple[str, ...] = ("Hard", "Expert", "ExpertPlus")
    environment: str = "DefaultEnvironment"
    make_zip: bool = False
    style: PlaystyleSettings = field(default_factory=PlaystyleSettings)
    bpm_mode: str = "auto"
    manual_bpm: Optional[float] = None
    color_mode: str = "default"  # "default", "cover", "manual"
    custom_palette: Optional[LevelColorPalette] = None


@dataclass
class GenerationStats:
    level_dir: Path
    zip_path: Optional[Path]
    bpm: float
    duration_sec: float
    per_difficulty: Dict[str, Dict[str, int]]
    song_title: str = ""
    mapper_name: str = "BSLG"


def generate_beat_saber_map(
    options: GenerationOptions,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> GenerationStats:
    """Run complete offline audio -> Beat Saber level folder pipeline."""
    if not options.audio_path.is_file():
        raise FileNotFoundError(tr(f"File not found: {options.audio_path}", f"Файл не найден: {options.audio_path}"))

    if progress_cb:
        progress_cb(0.01, tr("Reading tags & cover art (0%)...", "Чтение тегов и обложки (0%)..."))

    meta = extract_metadata(options.audio_path)
    if options.title and options.title.strip():
        meta.title = options.title.strip()
    if options.artist and options.artist.strip():
        meta.artist = options.artist.strip()

    if progress_cb:
        progress_cb(0.02, tr("Decoding audio to PCM (FFmpeg)...", "Декодирование аудио в PCM (FFmpeg)..."))

    stereo = decode_audio_stereo(options.audio_path, sample_rate=44100)

    if progress_cb:
        progress_cb(0.04, tr("Audio decoded: 100%", "Аудио декодировано: 100%"))

    if cancel_event and cancel_event.is_set():
        raise InterruptedError(tr("Generation cancelled by user.", "Генерация отменена пользователем."))

    analysis = analyze_track(
        stereo=stereo,
        sample_rate=44100,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        bpm_override=options.manual_bpm,
        bpm_mode=options.bpm_mode,
    )

    if cancel_event and cancel_event.is_set():
        raise InterruptedError(tr("Generation cancelled by user.", "Генерация отменена пользователем."))

    if progress_cb:
        progress_cb(0.67, tr("Generating lightshow: 100%", "Генерация светового шоу: 100%"))

    light_events = generate_lightshow(analysis)

    beatmaps: Dict[str, Dict] = {}
    per_diff_stats: Dict[str, Dict[str, int]] = {}
    seed_key = f"{meta.artist}-{meta.title}-{analysis.bpm}"

    style = options.style.normalized()
    n_diffs = max(1, len(options.difficulties))

    for idx, diff in enumerate(options.difficulties):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError(tr("Generation cancelled by user.", "Генерация отменена пользователем."))
        d_lo = 0.68 + 0.22 * (idx / float(n_diffs))
        d_hi = 0.68 + 0.22 * ((idx + 1) / float(n_diffs))
        diff_cb = (lambda lp, msg, lo=d_lo, hi=d_hi: progress_cb(lo + (hi - lo) * lp, msg)) if progress_cb else None
        bm = generate_difficulty_map(analysis, diff, seed_key=seed_key, style=style, progress_cb=diff_cb)
        bm["basicBeatmapEvents"] = light_events
        beatmaps[diff] = bm
        per_diff_stats[diff] = {
            "notes": len(bm["colorNotes"]),
            "arcs": len(bm["sliders"]),
            "chains": len(bm["burstSliders"]),
            "walls": len(bm["obstacles"]),
            "bombs": len(bm["bombNotes"]),
            "lights": len(bm["basicBeatmapEvents"]),
        }
        if progress_cb:
            progress_cb(d_hi, tr(f"{diff}: done (100%)", f"{diff}: готово (100%)"))

    active_palette: Optional[LevelColorPalette] = None
    c_mode = (options.color_mode or "default").strip().lower()
    if c_mode == "cover":
        if meta.cover_image is not None:
            active_palette = extract_palette_from_image(meta.cover_image)
    elif c_mode == "manual" and options.custom_palette is not None:
        active_palette = options.custom_palette.normalized()

    eff_mapper = (options.mapper_name or "").strip() or "BSLG"
    level_dir, zip_path = export_level_folder(
        audio_path=options.audio_path,
        output_root=options.output_dir,
        meta=meta,
        analysis=analysis,
        beatmaps=beatmaps,
        environment_name=options.environment,
        mapper_name=eff_mapper,
        make_zip=options.make_zip,
        style=style,
        palette=active_palette,
        progress_cb=progress_cb,
    )

    if progress_cb:
        progress_cb(1.0, tr("Done! 100%", "Готово! 100%"))

    return GenerationStats(
        level_dir=level_dir,
        zip_path=zip_path,
        bpm=analysis.bpm,
        duration_sec=analysis.duration_sec,
        per_difficulty=per_diff_stats,
        song_title=meta.title,
        mapper_name=eff_mapper,
    )
