"""Offline audio & hitsound playback engine using pygame.mixer + soundfile/PyAV."""

from __future__ import annotations

from bisect import bisect_right
import io
from pathlib import Path
import random
import time
from typing import Optional

import numpy as np

from .engine import MapEngine
from .settings import SettingsManager

ASSETS_SFX_DIR = Path(__file__).resolve().parent / "assets" / "sfx"

HITSOUND_FILES = [
    ("Chromapper Tick", "hitsounds/ChromapperTick.wav"),
    ("Galx Hitsound", "hitsounds/GalxHitsound.wav"),
    ("Osu Hitsound", "hitsounds/OsuHitsound.wav"),
    ("RabbitViewer Tick", "hitsounds/RabbitViewerTick.wav"),
    ("Thumpy Hitsound", "hitsounds/ThumpyHitsound.wav"),
]


def _resample_audio(data: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    elif data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]

    if src_sr == dst_sr or len(data) == 0:
        return np.ascontiguousarray(data, dtype=np.float32)

    ratio = dst_sr / float(src_sr)
    new_len = max(1, int(round(len(data) * ratio)))
    x_old = np.linspace(0.0, 1.0, len(data), endpoint=False)
    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
    left = np.interp(x_new, x_old, data[:, 0])
    right = np.interp(x_new, x_old, data[:, 1])
    return np.ascontiguousarray(np.stack([left, right], axis=1), dtype=np.float32)


def _trim_leading_silence(pcm: np.ndarray, sr: int, threshold: float = 0.008) -> np.ndarray:
    """Trim WebAudio ~185ms leading padding from hitsound WAVs so ticks fire with 0ms lag."""
    if len(pcm) == 0:
        return pcm
    env = np.max(np.abs(pcm), axis=1) if pcm.ndim == 2 else np.abs(pcm)
    pk = float(np.max(env))
    if pk <= 1e-5:
        return pcm
    nz = np.where(env >= max(threshold, pk * 0.05))[0]
    if len(nz) == 0:
        return pcm
    pre_pad = max(0, int(0.002 * sr))
    start = max(0, int(nz[0]) - pre_pad)
    if start <= int(0.005 * sr):
        return pcm
    trimmed = pcm[start:].copy()
    # Apply gentle 1.5ms fade-in to prevent click on slice boundary
    fade = min(len(trimmed), max(1, int(0.0015 * sr)))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None] if trimmed.ndim == 2 else np.linspace(0.0, 1.0, fade, dtype=np.float32)
        trimmed[:fade] *= ramp
    return trimmed


def decode_audio_bytes(song_bytes: bytes, target_sr: int) -> tuple[np.ndarray, float]:
    """Decode OGG/EGG/WAV/FLAC/MP3 bytes in memory to stereo float32 at target_sr."""
    if not song_bytes:
        return np.zeros((0, 2), dtype=np.float32), 0.0

    # Primary: soundfile (handles .egg / .ogg / .wav / .flac cleanly in memory)
    try:
        import soundfile as sf

        data, sr = sf.read(io.BytesIO(song_bytes), dtype="float32", always_2d=True)
        out = _resample_audio(data, int(sr), target_sr)
        return out, len(out) / float(target_sr)
    except Exception:
        pass

    # Fallback: PyAV for MP3 / AAC / etc.
    try:
        import av

        container = av.open(io.BytesIO(song_bytes))
        stream = next(s for s in container.streams if s.type == "audio")
        resampler = av.AudioResampler(format="flt", layout="stereo", rate=target_sr)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray()
                if arr.ndim == 2 and arr.shape[0] == 2:
                    arr = arr.T
                chunks.append(arr.astype(np.float32, copy=False))
        container.close()
        if chunks:
            out = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
            return out, len(out) / float(target_sr)
    except Exception:
        pass

    return np.zeros((0, 2), dtype=np.float32), 0.0


class AudioEngine:
    """Contiguous zero-drift SDL audio playback + debounced hitsound trigger engine."""

    def __init__(self, settings: SettingsManager):
        self.settings = settings
        self.available = False
        self.sample_rate = 44100
        self.song_pcm = np.zeros((0, 2), dtype=np.float32)
        self._song_int16 = np.zeros((0, 2), dtype=np.int16)
        self._speed_pcm_cache: dict[float, np.ndarray] = {}
        self.song_length = 0.0

        self._pygame = None
        self._music_channel = None
        self._active_song_sound = None
        self._playing = False
        self._speed = 1.0
        self._anchor_song_t = 0.0
        self._anchor_wall = 0.0
        self._last_hitsound_song_t = -10.0

        self._hitsound_variants: list[list[object]] = []

        self._init_mixer()

    def _init_mixer(self) -> None:
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(32)
            info = pygame.mixer.get_init()
            if info:
                self.sample_rate = int(info[0])
            self._pygame = pygame
            self._music_channel = pygame.mixer.Channel(0)
            self.available = True
            self._load_sfx()
        except Exception:
            self.available = False

    def _load_wav_variants(self, rel_path: str, make_pitch_variants: bool) -> list[object]:
        full = ASSETS_SFX_DIR / rel_path
        if not full.exists() or not self.available:
            return []
        try:
            pcm, _ = decode_audio_bytes(full.read_bytes(), self.sample_rate)
            pcm = _trim_leading_silence(pcm, self.sample_rate)
            if len(pcm) == 0:
                return []
            rates = [0.95, 1.0, 1.05] if make_pitch_variants else [1.0]
            sounds = []
            for r in rates:
                if abs(r - 1.0) < 1e-4:
                    scaled = pcm
                else:
                    n_new = max(1, int(len(pcm) / r))
                    x0 = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
                    x1 = np.linspace(0.0, 1.0, n_new, endpoint=False)
                    scaled = np.stack([np.interp(x1, x0, pcm[:, 0]), np.interp(x1, x0, pcm[:, 1])], axis=1)
                int16 = np.clip(scaled * 32767.0, -32768, 32767).astype(np.int16)
                sounds.append(self._pygame.sndarray.make_sound(np.ascontiguousarray(int16)))
            return sounds
        except Exception:
            return []

    def _load_sfx(self) -> None:
        self._hitsound_variants = [self._load_wav_variants(rel, True) for _, rel in HITSOUND_FILES]

    def load_song(self, song_bytes: bytes) -> float:
        self.stop()
        self._speed_pcm_cache.clear()
        if not song_bytes:
            self.song_pcm = np.zeros((0, 2), dtype=np.float32)
            self._song_int16 = np.zeros((0, 2), dtype=np.int16)
            self.song_length = 0.0
            return 0.0
        pcm, dur = decode_audio_bytes(song_bytes, self.sample_rate)
        self.song_pcm = pcm
        self._song_int16 = np.ascontiguousarray(np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16))
        self.song_length = dur
        return dur

    def _get_speed_int16(self, speed: float) -> np.ndarray:
        if abs(speed - 1.0) < 1e-3 or len(self.song_pcm) == 0:
            return self._song_int16
        key = round(speed, 3)
        if key in self._speed_pcm_cache:
            return self._speed_pcm_cache[key]
        seg = self.song_pcm
        new_len = max(1, int(round(len(seg) / speed)))
        x0 = np.linspace(0.0, 1.0, len(seg), endpoint=False)
        x1 = np.linspace(0.0, 1.0, new_len, endpoint=False)
        res = np.stack([np.interp(x1, x0, seg[:, 0]), np.interp(x1, x0, seg[:, 1])], axis=1)
        arr = np.ascontiguousarray(np.clip(res * 32767.0, -32768, 32767).astype(np.int16))
        if len(self._speed_pcm_cache) > 3:
            self._speed_pcm_cache.clear()
        self._speed_pcm_cache[key] = arr
        return arr

    def play(self, start_time: float, speed: float = 1.0) -> None:
        self._speed = max(0.1, speed)
        cur_t = max(0.0, min(self.song_length, start_time)) if self.song_length > 0.0 else max(0.0, start_time)
        self._last_hitsound_song_t = cur_t - 0.001
        self._playing = True

        if not self.available or len(self._song_int16) == 0:
            self._anchor_song_t = cur_t
            self._anchor_wall = time.perf_counter()
            return

        self._music_channel.stop()
        self._music_channel.set_volume(max(0.0, min(1.0, self.settings.get_float("musicvolume", 0.5))))

        arr = self._get_speed_int16(self._speed)
        s_idx = int((cur_t / self._speed) * self.sample_rate)
        if 0 <= s_idx < len(arr):
            sliced = np.ascontiguousarray(arr[s_idx:])
            self._active_song_sound = self._pygame.sndarray.make_sound(sliced)
            self._music_channel.play(self._active_song_sound)
        else:
            self._active_song_sound = None

        # Anchor wall-clock immediately after SDL channel starts playing so A/V never drifts
        self._anchor_song_t = cur_t
        self._anchor_wall = time.perf_counter()

    def stop(self) -> None:
        self._playing = False
        if self.available and self._music_channel is not None:
            self._music_channel.stop()
        self._active_song_sound = None

    def set_speed(self, new_speed: float, current_time: float) -> None:
        if abs(new_speed - self._speed) < 1e-4:
            return
        if self._playing:
            self.play(current_time, new_speed)
        else:
            self._speed = max(0.1, new_speed)

    def update_volume(self) -> None:
        if self.available and self._music_channel is not None:
            self._music_channel.set_volume(max(0.0, min(1.0, self.settings.get_float("musicvolume", 0.5))))

    def step(self, engine: MapEngine) -> float:
        """Advance playback clock strictly locked to continuous SDL audio stream and fire debounced hitsounds."""
        if not engine.playing:
            if self._playing:
                self.stop()
            return engine.current_time

        if not self._playing:
            self.play(engine.current_time, engine.time_scale)
            return engine.current_time

        if abs(engine.time_scale - self._speed) > 1e-3:
            self.set_speed(engine.time_scale, engine.current_time)

        prev_time = engine.current_time
        elapsed_wall = max(0.0, time.perf_counter() - self._anchor_wall)
        next_time = self._anchor_song_t + elapsed_wall * self._speed

        if self.available and len(self._song_int16) > 0:
            self.update_volume()

        # Handle loop / end of song cleanly
        if engine.song_length > 0.0 and next_time >= engine.song_length:
            if engine.loop:
                engine.set_time(0.0)
                self.play(0.0, engine.time_scale)
                return 0.0
            else:
                engine.set_time(engine.song_length)
                self.stop()
                return engine.song_length

        engine.set_time(next_time)
        self._trigger_hitsounds(engine, prev_time, next_time)
        return next_time

    def _trigger_hitsounds(self, engine: MapEngine, t0: float, t1: float) -> None:
        if not self.available or t1 <= t0:
            return
        vol = max(0.0, min(1.0, self.settings.get_float("hitsoundvolume", 0.5)))
        if vol <= 0.001:
            return

        rand_pitch = self.settings.get_bool("randomhitsoundpitch", True)
        hs_idx = max(0, min(len(self._hitsound_variants) - 1, self.settings.get_int("hitsound", 0)))

        variants = self._hitsound_variants[hs_idx] if self._hitsound_variants else []

        def pick_sound():
            if not variants:
                return None
            if rand_pitch and len(variants) == 3:
                return random.choice(variants)
            return variants[1] if len(variants) == 3 else variants[0]

        # Notes: strict 32ms cross-frame debounce prevents double/triple stutter on chords or stacked notes
        i0 = bisect_right(engine.note_times, t0)
        i1 = bisect_right(engine.note_times, t1)
        for i in range(i0, i1):
            n = engine.notes[i]
            if (n.time - self._last_hitsound_song_t) < 0.032:
                continue
            snd = pick_sound()
            if snd is not None:
                snd.set_volume(vol)
                snd.play()
                self._last_hitsound_song_t = n.time

        # Chain links: space chain ticks >= 55ms apart so fast burstSliders don't stutter 4x in 40ms
        chain_vol = max(0.0, min(1.0, self.settings.get_float("chainvolume", 0.8))) * vol
        if chain_vol > 0.001:
            c0 = bisect_right(engine.chain_link_times, t0)
            c1 = bisect_right(engine.chain_link_times, t1)
            for i in range(c0, c1):
                cl = engine.chain_links[i]
                if (cl.time - self._last_hitsound_song_t) < 0.055:
                    continue
                snd = pick_sound()
                if snd is not None:
                    snd.set_volume(chain_vol)
                    snd.play()
                    self._last_hitsound_song_t = cl.time

    def shutdown(self) -> None:
        self.stop()
        self._active_song_sound = None
        self._speed_pcm_cache.clear()
