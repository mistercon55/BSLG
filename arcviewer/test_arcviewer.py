"""Comprehensive standalone tests for the offline ArcViewer CustomTkinter widget."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import unittest
import wave
import zipfile

import customtkinter as ctk
import numpy as np

from arcviewer import (
    ArcViewerWidget,
    DifficultyCharacteristic,
    DifficultyRank,
    MapEngine,
    SceneRenderer,
    SettingsManager,
    load_map,
)


def _write_test_wav(path: Path, seconds: float = 2.5, sr: int = 22050) -> None:
    t = np.linspace(0.0, seconds, int(seconds * sr), endpoint=False)
    samples = (np.sin(2.0 * np.pi * 440.0 * t) * 0.2 * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


class ArcViewerStandaloneTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = Path(__file__).resolve().parent / "_test_tmp"
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)

    def tearDown(self) -> None:
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    def test_no_online_imports(self) -> None:
        pkg_dir = Path(__file__).resolve().parent
        forbidden = re.compile(r"\b(urllib|requests|httpx|aiohttp|websockets|http\.client)\b")
        for py_file in pkg_dir.glob("*.py"):
            if py_file.name == "test_arcviewer.py":
                continue
            txt = py_file.read_text(encoding="utf-8")
            self.assertIsNone(forbidden.search(txt), f"Unexpected network import in {py_file.name}")

    def test_load_v3_zip_and_engine(self) -> None:
        map_dir = self.tmp_root / "v3map"
        map_dir.mkdir()
        _write_test_wav(map_dir / "song.wav", seconds=4.0)
        (map_dir / "Info.dat").write_text(
            json.dumps(
                {
                    "_version": "2.1.0",
                    "_songName": "Test V3 Song",
                    "_songSubName": "Sub",
                    "_songAuthorName": "Artist",
                    "_levelAuthorName": "Mapper",
                    "_beatsPerMinute": 120.0,
                    "_songFilename": "song.wav",
                    "_coverImageFilename": "",
                    "_environmentName": "DragonsEnvironment",
                    "_difficultyBeatmapSets": [
                        {
                            "_beatmapCharacteristicName": "Standard",
                            "_difficultyBeatmaps": [
                                {
                                    "_difficulty": "ExpertPlus",
                                    "_difficultyRank": 9,
                                    "_beatmapFilename": "ExpertPlusStandard.dat",
                                    "_noteJumpMovementSpeed": 18.0,
                                    "_noteJumpStartBeatOffset": 0.0,
                                }
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (map_dir / "ExpertPlusStandard.dat").write_text(
            json.dumps(
                {
                    "version": "3.2.0",
                    "bpmEvents": [{"b": 2.0, "m": 240.0}],
                    "colorNotes": [
                        {"b": 1.0, "x": 1, "y": 0, "c": 0, "d": 1, "a": 0},
                        {"b": 1.0, "x": 2, "y": 1, "c": 1, "d": 0, "a": 15},
                        {"b": 2.0, "x": 2, "y": 0, "c": 0, "d": 8, "a": 0, "customData": {"color": [1.0, 0.2, 0.8]}},
                    ],
                    "bombNotes": [{"b": 1.5, "x": 0, "y": 0}],
                    "obstacles": [{"b": 1.0, "x": 0, "y": 0, "d": 2.0, "w": 1, "h": 5}],
                    "sliders": [{"b": 1.0, "x": 1, "y": 0, "c": 0, "d": 1, "mu": 1.0, "tb": 3.0, "tx": 2, "ty": 2, "tc": 0, "tmu": 1.0, "m": 1}],
                    "burstSliders": [{"b": 2.0, "x": 2, "y": 0, "c": 0, "d": 8, "tb": 2.5, "tx": 2, "ty": 2, "sc": 5, "s": 0.8}],
                    "basicBeatMapEvents": [{"b": 0.5, "et": 0, "i": 5, "f": 1.0}],
                    "colorBoostBeatMapEvents": [{"b": 1.0, "o": True}],
                    "customData": {"bookmarks": [{"b": 1.0, "n": "Drop", "c": [0.2, 0.8, 1.0]}]},
                }
            ),
            encoding="utf-8",
        )
        zip_path = self.tmp_root / "test_v3.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for f in map_dir.iterdir():
                zf.write(f, f.name)

        loaded = load_map(zip_path)
        self.assertEqual(loaded.info.title, "Test V3 Song")
        self.assertEqual(len(loaded.difficulties), 1)
        self.assertEqual(len(loaded.difficulties[0].beatmap_difficulty.bookmarks), 1)

        settings = SettingsManager(settings_path=None)
        engine = MapEngine(settings)
        engine.set_map(loaded, 4.0)
        self.assertEqual(engine.stats.note_count, 3)
        self.assertEqual(engine.stats.bomb_count, 1)
        self.assertEqual(engine.stats.wall_count, 1)
        self.assertEqual(engine.stats.arc_count, 1)
        self.assertEqual(engine.stats.chain_count, 1)
        self.assertEqual(len(engine.chain_links), 4)
        # BPM check: beat 2 is at 1.0s (120bpm), beat 4 is at 1.5s (240bpm)
        self.assertAlmostEqual(engine.time_from_beat(2.0), 1.0, places=4)
        self.assertAlmostEqual(engine.time_from_beat(4.0), 1.5, places=4)

        renderer = SceneRenderer(settings)
        engine.set_time(0.5)
        img = renderer.render(engine, 640, 360)
        self.assertEqual(img.size, (640, 360))
        self.assertGreater(np.asarray(img).std(), 1.0)

    def test_load_v4_folder_and_widget(self) -> None:
        v4_dir = self.tmp_root / "v4map"
        v4_dir.mkdir()
        _write_test_wav(v4_dir / "song.wav", seconds=3.0)
        (v4_dir / "AudioData.dat").write_text(
            json.dumps(
                {
                    "version": "4.0.0",
                    "songSampleCount": 66150,
                    "songFrequency": 22050,
                    "bpmData": [{"si": 0, "ei": 44100, "sb": 0.0, "eb": 4.0}],
                }
            ),
            encoding="utf-8",
        )
        (v4_dir / "Lightshow.dat").write_text(
            json.dumps(
                {
                    "version": "4.0.0",
                    "basicEvents": [{"b": 0.0, "i": 0}],
                    "basicEventsData": [{"t": 1, "i": 2, "f": 1.0}],
                    "colorBoostEvents": [],
                    "colorBoostEventsData": [],
                }
            ),
            encoding="utf-8",
        )
        (v4_dir / "ExpertPlus.dat").write_text(
            json.dumps(
                {
                    "version": "4.1.0",
                    "colorNotes": [{"b": 1.0, "i": 0}],
                    "colorNotesData": [{"x": 1, "y": 0, "c": 0, "d": 1, "a": 0}],
                    "bombNotes": [],
                    "bombNotesData": [],
                    "obstacles": [],
                    "obstaclesData": [],
                    "arcs": [],
                    "arcsData": [],
                    "chains": [],
                    "chainsData": [],
                    "spawnRotations": [],
                    "spawnRotationsData": [],
                    "njsEvents": [{"b": 0.5, "i": 0}],
                    "njsEventData": [{"p": 0, "e": 0, "d": 4.0}],
                }
            ),
            encoding="utf-8",
        )
        (v4_dir / "Info.dat").write_text(
            json.dumps(
                {
                    "version": "4.0.0",
                    "song": {"title": "V4 Map", "subTitle": "", "author": "Tester"},
                    "audio": {"songFilename": "song.wav", "songDuration": 3.0, "audioDataFilename": "AudioData.dat", "bpm": 120.0},
                    "environmentNames": ["LatticeEnvironment"],
                    "colorSchemes": [],
                    "difficultyBeatmaps": [
                        {
                            "characteristic": "Standard",
                            "difficulty": "ExpertPlus",
                            "beatmapAuthors": {"mappers": ["M"], "lighters": ["L"]},
                            "environmentNameIdx": 0,
                            "beatmapColorSchemeIdx": 0,
                            "noteJumpMovementSpeed": 16.0,
                            "noteJumpStartBeatOffset": 0.0,
                            "lightshowDataFilename": "Lightshow.dat",
                            "beatmapDataFilename": "ExpertPlus.dat",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        root = ctk.CTk()
        root.withdraw()
        settings_file = self.tmp_root / "local_settings.json"
        viewer = ArcViewerWidget(root, settings_path=settings_file)
        viewer.pack(fill="both", expand=True)
        loaded = viewer.load_map_sync(v4_dir)
        self.assertEqual(loaded.info.title, "V4 Map")
        viewer.seek(0.6)
        viewer.set_speed(1.5)
        viewer.set_freecam(True)
        viewer.settings.set("wallopacity", 0.75)
        self.assertTrue(settings_file.exists())
        viewer.play()
        for _ in range(5):
            viewer._tick()
            root.update_idletasks()
        viewer.pause()
        self.assertTrue(viewer.select_difficulty_by_name("Standard", "ExpertPlus"))
        root.update_idletasks()
        viewer.destroy()
        root.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
