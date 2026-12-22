"""Export Beat Saber level folder (Info.dat, *Standard.dat, song.egg, cover.jpg, optional .zip)."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .audio_io import TrackMetadata, export_song_egg, save_cover_jpg
from .color_palette import LevelColorPalette
from .flow_rules import DIFFICULTY_PRESETS, PlaystyleSettings, compute_njs_and_offset
from .i18n import tr
from .stem_analyzer import AnalysisResult


def sanitize_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "", name).strip().rstrip(".")
    return cleaned or "BeatSaberMap"


def build_info_dat(
    meta: TrackMetadata,
    analysis: AnalysisResult,
    difficulties: List[str],
    environment_name: str = "DefaultEnvironment",
    mapper_name: str = "BSLG",
    beatmaps: Optional[Dict[str, Dict]] = None,
    style: Optional[PlaystyleSettings] = None,
    palette: Optional[LevelColorPalette] = None,
) -> Dict:
    diff_entries = []
    custom_colors = palette.to_beat_saber_custom_data() if palette is not None else None
    for diff in sorted(difficulties, key=lambda d: DIFFICULTY_PRESETS[d].rank):
        cfg = DIFFICULTY_PRESETS[diff]
        bm_d = beatmaps.get(diff) if beatmaps else None
        njs, offset = compute_njs_and_offset(cfg, analysis.bpm, bm_d, analysis.duration_sec, style=style)
        entry: Dict = {
            "_difficulty": cfg.name,
            "_difficultyRank": cfg.rank,
            "_beatmapFilename": cfg.filename,
            "_noteJumpMovementSpeed": njs,
            "_noteJumpStartBeatOffset": offset,
        }
        if custom_colors is not None:
            entry["_customData"] = dict(custom_colors)
        diff_entries.append(entry)

    return {
        "_version": "2.0.0",
        "_songName": meta.title,
        "_songSubName": meta.sub_name,
        "_songAuthorName": meta.artist,
        "_levelAuthorName": mapper_name,
        "_beatsPerMinute": analysis.bpm,
        "_shuffle": 0.0,
        "_shufflePeriod": 0.5,
        "_previewStartTime": analysis.preview_start_sec,
        "_previewDuration": 12.0,
        "_songTimeOffset": 0.0,
        "_songFilename": "song.egg",
        "_coverImageFilename": "cover.jpg",
        "_environmentName": environment_name,
        "_allDirectionsEnvironmentName": "GlassDesertEnvironment",
        "_difficultyBeatmapSets": [
            {
                "_beatmapCharacteristicName": "Standard",
                "_difficultyBeatmaps": diff_entries,
            }
        ],
    }


def export_level_folder(
    audio_path: Path,
    output_root: Path,
    meta: TrackMetadata,
    analysis: AnalysisResult,
    beatmaps: Dict[str, Dict],
    environment_name: str = "DefaultEnvironment",
    mapper_name: str = "BSLG",
    make_zip: bool = False,
    style: Optional[PlaystyleSettings] = None,
    palette: Optional[LevelColorPalette] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[Path, Optional[Path]]:
    """Write all Beat Saber level files into output_root/<Artist - Title> (and optional .zip)."""
    output_root.mkdir(parents=True, exist_ok=True)
    folder_title = sanitize_folder_name(f"{meta.artist} - {meta.title}")
    level_dir = output_root / folder_title
    if level_dir.exists():
        idx = 2
        while (output_root / f"{folder_title} ({idx})").exists():
            idx += 1
        level_dir = output_root / f"{folder_title} ({idx})"
    level_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(0.91, tr("Writing Info.dat & difficulty maps...", "Запись Info.dat и карт сложности..."))

    # 1. Info.dat
    difficulties = list(beatmaps.keys())
    info_dat = build_info_dat(
        meta=meta,
        analysis=analysis,
        difficulties=difficulties,
        environment_name=environment_name,
        mapper_name=mapper_name,
        beatmaps=beatmaps,
        style=style,
        palette=palette,
    )
    (level_dir / "Info.dat").write_text(
        json.dumps(info_dat, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Difficulty .dat files
    for diff, bm in beatmaps.items():
        cfg = DIFFICULTY_PRESETS[diff]
        (level_dir / cfg.filename).write_text(
            json.dumps(bm, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
        )

    # 3. Audio (song.egg) with beat-zero alignment padding
    if progress_cb:
        progress_cb(0.92, tr("Encoding audio to song.egg: 0%", "Кодирование аудио в song.egg: 0%"))
    export_song_egg(
        audio_path=audio_path,
        out_egg_path=level_dir / "song.egg",
        pad_start_sec=analysis.pad_start_sec,
        duration_sec=analysis.duration_sec,
        progress_cb=(
            lambda frac: progress_cb(
                0.92 + 0.06 * frac,
                tr(f"Encoding audio to song.egg: {int(frac * 100)}%", f"Кодирование аудио в song.egg: {int(frac * 100)}%"),
            )
        ) if progress_cb else None,
    )

    # 4. Cover art (cover.jpg)
    if progress_cb:
        progress_cb(0.985, tr("Saving cover.jpg...", "Сохранение обложки cover.jpg..."))
    save_cover_jpg(meta=meta, out_cover_path=level_dir / "cover.jpg", bpm=analysis.bpm)

    # 5. Optional .zip archive
    zip_path: Optional[Path] = None
    if make_zip:
        if progress_cb:
            progress_cb(0.992, tr("Packing .zip archive...", "Упаковка .zip архива..."))
        zip_path = output_root / f"{level_dir.name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(level_dir.iterdir()):
                if item.is_file():
                    zf.write(item, arcname=item.name)

    return level_dir, zip_path
