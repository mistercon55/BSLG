"""Embeddable standalone CustomTkinter ArcViewer widget (100% offline)."""

from __future__ import annotations

import ctypes
import io
import math
import os
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog
from typing import Callable, Optional

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont, ImageTk

from .audio import AudioEngine, HITSOUND_FILES
from .engine import MapEngine
from .loader import load_map
from .models import Difficulty, DifficultyCharacteristic, DifficultyRank, LoadedMap
from .renderer import SceneRenderer
from .settings import DEFAULT_SETTINGS_FILE, SettingsManager


def _fmt_time(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec) // 60
    s = int(sec) % 60
    return f"{m}:{s:02d}"


class ArcViewerWidget(ctk.CTkFrame):
    """Standalone, embeddable 3D Beat Saber map previewer for CustomTkinter."""

    def __init__(
        self,
        master,
        settings_path: Optional[Path | str] = DEFAULT_SETTINGS_FILE,
        show_top_bar: bool = True,
        show_info_panel: bool = True,
        show_timeline: bool = True,
        on_map_loaded: Optional[Callable[[LoadedMap], None]] = None,
        on_difficulty_changed: Optional[Callable[[Difficulty], None]] = None,
        on_time_changed: Optional[Callable[[float, float], None]] = None,
        **kwargs,
    ):
        super().__init__(master, fg_color="#0d111a", **kwargs)

        self.settings = SettingsManager(settings_path=settings_path)
        self.engine = MapEngine(self.settings)
        self.audio = AudioEngine(self.settings)
        self.renderer = SceneRenderer(self.settings)

        self._on_map_loaded = on_map_loaded
        self._on_difficulty_changed = on_difficulty_changed
        self._on_time_changed = on_time_changed

        self._show_top_bar = show_top_bar
        self._info_visible = show_info_panel
        self._settings_visible = False
        self._show_timeline = show_timeline

        self._destroyed = False
        self._loading = False
        self._tick_after_id: Optional[str] = None
        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._photo_size: tuple[int, int] = (0, 0)
        self._cover_ctk_image: Optional[ctk.CTkImage] = None
        self._vp_width = 800
        self._vp_height = 500
        self._fps_counter = 0
        self._fps_timer = time.perf_counter()
        self._current_fps = 0
        self._next_frame_t = 0.0
        self._ui_tick_div = 0
        self._last_clock_txt = ""
        self._win_timer_period = False
        if os.name == "nt":
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                self._win_timer_period = True
            except Exception:
                pass

        # Freecam input state
        self._keys_held: set[str] = set()
        self._dragging = False
        self._drag_last_x = 0
        self._drag_last_y = 0
        self._last_frame_wall = time.perf_counter()

        # UI refs
        self._char_buttons: list[ctk.CTkButton] = []
        self._diff_buttons: list[ctk.CTkButton] = []
        self._timeline_scrubbing = False
        self._key_bind_top = None
        self._key_down_bind_id = None
        self._key_up_bind_id = None

        self._build_ui()
        self._bind_events()
        self._schedule_tick()

    # ------------------------------------------------------------------
    # Public API for host CustomTkinter projects
    # ------------------------------------------------------------------

    def load_map(self, path: str | Path) -> None:
        """Load a local Beat Saber map directory or .zip archive asynchronously."""
        target = Path(path)
        self._loading = True
        self._set_status(f"Loading {target.name}...")

        def worker():
            try:
                loaded = load_map(target)
                dur = self.audio.load_song(loaded.song_bytes)
                if dur <= 0.0:
                    dur = loaded.info.song_duration
                if not self._destroyed:
                    self.after(0, lambda: self._apply_loaded_map(loaded, dur))
            except Exception as exc:
                err_msg = f"Failed to load map: {exc}"
                if not self._destroyed:
                    self.after(0, lambda: self._on_load_error(err_msg))

        threading.Thread(target=worker, daemon=True).start()

    def load_map_sync(self, path: str | Path) -> LoadedMap:
        """Load a local Beat Saber map directory or .zip archive synchronously."""
        loaded = load_map(path)
        dur = self.audio.load_song(loaded.song_bytes)
        if dur <= 0.0:
            dur = loaded.info.song_duration
        self._apply_loaded_map(loaded, dur)
        return loaded

    def select_difficulty(self, difficulty: Difficulty) -> None:
        was_playing = self.engine.playing
        self.engine.set_difficulty(difficulty)
        if was_playing:
            self.audio.play(self.engine.current_time, self.engine.time_scale)
        self._refresh_diff_ui()
        if self._on_difficulty_changed:
            self._on_difficulty_changed(difficulty)

    def select_difficulty_by_name(
        self,
        characteristic: DifficultyCharacteristic | str,
        rank: DifficultyRank | str,
    ) -> bool:
        if not self.engine.loaded_map:
            return False
        c_enum = (
            characteristic
            if isinstance(characteristic, DifficultyCharacteristic)
            else DifficultyCharacteristic.from_string(characteristic)
        )
        r_enum = rank if isinstance(rank, DifficultyRank) else DifficultyRank.from_string(rank)
        match = next(
            (d for d in self.engine.loaded_map.difficulties if d.characteristic == c_enum and d.difficulty_rank == r_enum),
            None,
        )
        if match is None:
            return False
        self.select_difficulty(match)
        return True

    def play(self) -> None:
        if self.engine.loaded_map is None:
            return
        if self.engine.song_length > 0 and self.engine.current_time >= self.engine.song_length:
            self.engine.set_time(0.0)
        self.engine.playing = True
        self.audio.play(self.engine.current_time, self.engine.time_scale)
        self._play_btn.configure(text="Pause")

    def pause(self) -> None:
        self.engine.playing = False
        self.audio.stop()
        self._play_btn.configure(text="Play")

    def toggle_play(self) -> None:
        if self.engine.playing:
            self.pause()
        else:
            self.play()

    def seek(self, seconds: float) -> None:
        self.engine.set_time(seconds)
        if self.engine.playing:
            self.audio.play(self.engine.current_time, self.engine.time_scale)

    def seek_beat(self, beat: float) -> None:
        self.seek(self.engine.time_from_beat(beat))

    def set_speed(self, speed: float) -> None:
        speed = max(0.25, min(2.0, float(speed)))
        self.engine.time_scale = speed
        self.audio.set_speed(speed, self.engine.current_time)
        self._speed_var.set(f"{speed:.2f}x".rstrip("0").rstrip(".") + ("x" if not f"{speed:.2f}".rstrip("0").rstrip(".").endswith("x") else ""))
        # Format cleanly like 1x, 0.5x, 1.25x
        label = f"{speed:g}x"
        if hasattr(self, "_speed_menu"):
            self._speed_var.set(label)

    def set_freecam(self, enabled: bool) -> None:
        self.renderer.camera.freecam = enabled
        if hasattr(self, "_freecam_btn"):
            self._freecam_btn.configure(
                fg_color="#1f6aa5" if enabled else "#232a3b",
                text="Freecam: ON" if enabled else "Freecam",
            )

    def reset_camera(self) -> None:
        self.set_freecam(False)
        self.renderer.sync_camera_from_settings(self.engine)

    def destroy(self) -> None:
        self._destroyed = True
        if self._key_bind_top is not None:
            try:
                if self._key_down_bind_id:
                    self._key_bind_top.unbind("<KeyPress>", self._key_down_bind_id)
                if self._key_up_bind_id:
                    self._key_bind_top.unbind("<KeyRelease>", self._key_up_bind_id)
            except Exception:
                pass
            self._key_bind_top = None
        if self._tick_after_id is not None:
            try:
                self.after_cancel(self._tick_after_id)
            except Exception:
                pass
            self._tick_after_id = None
        if self._win_timer_period and os.name == "nt":
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._win_timer_period = False
        self.audio.shutdown()
        self.renderer.release()
        super().destroy()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(1, weight=1)

        if self._show_top_bar:
            self._build_top_bar()

        # Full level path bar (always visible across the top of the preview)
        path_bar = ctk.CTkFrame(self, fg_color="#0f1522", corner_radius=0)
        path_bar.grid(row=1, column=0, columnspan=3, sticky="ew")
        path_bar.grid_columnconfigure(0, weight=1)
        self._current_map_path = ""
        self._path_bar_lbl = ctk.CTkLabel(
            path_bar,
            text="Путь к уровню: —",
            anchor="w",
            justify="left",
            text_color="#9db2d4",
            font=ctk.CTkFont(family="Consolas", size=11),
        )
        self._path_bar_lbl.grid(row=0, column=0, sticky="ew", padx=(10, 6), pady=3)
        self._copy_path_btn = ctk.CTkButton(
            path_bar,
            text="Копировать",
            width=76,
            height=20,
            corner_radius=4,
            fg_color="#1f283b",
            hover_color="#2d3b57",
            font=ctk.CTkFont(size=10),
            command=self._copy_map_path,
        )
        self._copy_path_btn.grid(row=0, column=1, padx=(0, 8), pady=3)
        path_bar.bind(
            "<Configure>",
            lambda e: self._path_bar_lbl.configure(wraplength=max(200, int(e.width) - 108)),
            add="+",
        )

        # Left Info Panel
        self._info_panel = ctk.CTkScrollableFrame(self, width=265, fg_color="#121724", corner_radius=0)
        if self._info_visible:
            self._info_panel.grid(row=2, column=0, sticky="nsew")
        self._build_info_panel()

        # Center 3D Viewport
        self._viewport_frame = ctk.CTkFrame(self, fg_color="#07090f", corner_radius=0)
        self._viewport_frame.grid(row=2, column=1, sticky="nsew")
        self._viewport_frame.grid_rowconfigure(0, weight=1)
        self._viewport_frame.grid_columnconfigure(0, weight=1)

        self._viewport_label = tk.Label(self._viewport_frame, bg="#07090f", bd=0, highlightthickness=0)
        self._viewport_label.grid(row=0, column=0, sticky="nsew")

        # Status banner when no map loaded or loading
        self._status_label = ctk.CTkLabel(
            self._viewport_frame,
            text="Open a local Beat Saber map folder or .zip to preview",
            text_color="#9aa7c2",
            fg_color="#131926",
            corner_radius=8,
            padx=14,
            pady=6,
            font=ctk.CTkFont(size=12),
        )
        self._status_label.place(relx=0.5, rely=0.05, anchor="n")

        # Right Settings Drawer
        self._settings_panel = ctk.CTkScrollableFrame(self, width=275, fg_color="#121724", corner_radius=0)
        self._build_settings_panel()

        # Bottom Timeline
        self._timeline_frame = ctk.CTkFrame(self, height=74, fg_color="#111622", corner_radius=0)
        if self._show_timeline:
            self._timeline_frame.grid(row=3, column=0, columnspan=3, sticky="ew")
        self._build_timeline_bar()

    def _build_top_bar(self) -> None:
        bar = ctk.CTkFrame(self, height=40, fg_color="#141a29", corner_radius=0)
        bar.grid(row=0, column=0, columnspan=3, sticky="ew")
        bar.pack_propagate(False)
        self._top_bar = bar
        self._full_top_title = "ArcViewer Standalone"

        btn_style = dict(height=28, corner_radius=6, fg_color="#232a3b", hover_color="#2f3952", font=ctk.CTkFont(size=12))
        ctk.CTkButton(bar, text="Open Folder", width=96, command=self._prompt_open_folder, **btn_style).pack(side="left", padx=(8, 4), pady=6)
        ctk.CTkButton(bar, text="Open .zip", width=86, command=self._prompt_open_zip, **btn_style).pack(side="left", padx=4, pady=6)

        # Pack right-side controls BEFORE expanding title so long song names never clip buttons
        self._settings_btn = ctk.CTkButton(bar, text="Settings", width=78, command=self._toggle_settings_panel, **btn_style)
        self._settings_btn.pack(side="right", padx=(4, 8), pady=6)
        self._info_btn = ctk.CTkButton(bar, text="Info", width=60, command=self._toggle_info_panel, **btn_style)
        self._info_btn.pack(side="right", padx=4, pady=6)
        self._freecam_btn = ctk.CTkButton(bar, text="Freecam", width=88, command=lambda: self.set_freecam(not self.renderer.camera.freecam), **btn_style)
        self._freecam_btn.pack(side="right", padx=4, pady=6)

        self._top_title_lbl = ctk.CTkLabel(
            bar, text=self._full_top_title, text_color="#d8e0f0", font=ctk.CTkFont(size=13, weight="bold"), anchor="w"
        )
        self._top_title_lbl.pack(side="left", fill="x", expand=True, padx=(10, 8))
        bar.bind("<Configure>", lambda _e: self._fit_top_title(), add="+")

    def _fit_top_title(self) -> None:
        if not hasattr(self, "_top_title_lbl") or not hasattr(self, "_top_bar"):
            return
        txt = getattr(self, "_full_top_title", "")
        bar_w = int(self._top_bar.winfo_width() or 0)
        if bar_w <= 100:
            self._top_title_lbl.configure(text=txt)
            return
        reserved = 96 + 86 + 78 + 60 + 88 + 70
        avail_px = max(60, bar_w - reserved)
        max_chars = max(8, int(avail_px / 7.6))
        if len(txt) > max_chars:
            txt = txt[: max(1, max_chars - 1)].rstrip() + "…"
        self._top_title_lbl.configure(text=txt)

    def _build_info_panel(self) -> None:
        p = self._info_panel
        self._cover_label = ctk.CTkLabel(p, text="", width=160, height=160, fg_color="#1a2133", corner_radius=8)
        self._cover_label.pack(pady=(12, 8), padx=12)

        self._song_title_lbl = ctk.CTkLabel(p, text="No Map Loaded", font=ctk.CTkFont(size=15, weight="bold"), wraplength=235, justify="center")
        self._song_title_lbl.pack(padx=10)
        self._song_sub_lbl = ctk.CTkLabel(p, text="", text_color="#94a3b8", font=ctk.CTkFont(size=12), wraplength=235)
        self._song_sub_lbl.pack(padx=10)
        self._song_author_lbl = ctk.CTkLabel(p, text="", text_color="#cbd5e1", font=ctk.CTkFont(size=12), wraplength=235)
        self._song_author_lbl.pack(padx=10, pady=(2, 4))

        self._path_info_lbl = ctk.CTkLabel(
            p,
            text="",
            text_color="#7e94b8",
            font=ctk.CTkFont(family="Consolas", size=10),
            wraplength=235,
            justify="center",
        )
        self._path_info_lbl.pack(padx=10, pady=(0, 8))

        ctk.CTkLabel(p, text="Characteristic", text_color="#7c8aa6", font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=12, pady=(4, 2))
        self._char_frame = ctk.CTkFrame(p, fg_color="transparent")
        self._char_frame.pack(fill="x", padx=10, pady=(0, 6))

        ctk.CTkLabel(p, text="Difficulty", text_color="#7c8aa6", font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=12, pady=(4, 2))
        self._diff_frame = ctk.CTkFrame(p, fg_color="transparent")
        self._diff_frame.pack(fill="x", padx=10, pady=(0, 8))

        # Jump overrides
        ctk.CTkLabel(p, text="Jump Overrides", text_color="#7c8aa6", font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=12, pady=(4, 2))
        jmp_card = ctk.CTkFrame(p, fg_color="#182032", corner_radius=8)
        jmp_card.pack(fill="x", padx=10, pady=(0, 8))

        self._njs_lbl = ctk.CTkLabel(jmp_card, text="NJS: -", font=ctk.CTkFont(size=12))
        self._njs_lbl.pack(anchor="w", padx=10, pady=(6, 0))
        self._njs_slider = ctk.CTkSlider(jmp_card, from_=1, to=30, number_of_steps=58, command=self._on_njs_slider)
        self._njs_slider.pack(fill="x", padx=10, pady=(2, 6))

        self._jd_lbl = ctk.CTkLabel(jmp_card, text="Jump Distance: -", font=ctk.CTkFont(size=12))
        self._jd_lbl.pack(anchor="w", padx=10)
        self._jd_slider = ctk.CTkSlider(jmp_card, from_=6, to=40, number_of_steps=68, command=self._on_jd_slider)
        self._jd_slider.pack(fill="x", padx=10, pady=(2, 8))

        ctk.CTkButton(jmp_card, text="Reset Jump", height=24, fg_color="#25304a", command=self._reset_jump_settings).pack(padx=10, pady=(0, 8), fill="x")

        # Stats
        ctk.CTkLabel(p, text="Map Statistics", text_color="#7c8aa6", font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=12, pady=(4, 2))
        self._stats_lbl = ctk.CTkLabel(p, text="-", justify="left", text_color="#cbd5e1", font=ctk.CTkFont(family="Consolas", size=11))
        self._stats_lbl.pack(anchor="w", padx=12, pady=(0, 12))

    def _build_settings_panel(self) -> None:
        p = self._settings_panel
        ctk.CTkLabel(p, text="Settings (Local Only)", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=12, pady=(10, 6))

        def add_section(title: str) -> None:
            ctk.CTkLabel(p, text=title, text_color="#60a5fa", font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=12, pady=(10, 2))

        def add_switch(label: str, key: str) -> None:
            var = ctk.BooleanVar(value=self.settings.get_bool(key, False))
            sw = ctk.CTkSwitch(
                p, text=label, variable=var, font=ctk.CTkFont(size=12),
                command=lambda k=key, v=var: self.settings.set(k, bool(v.get())),
            )
            sw.pack(anchor="w", padx=12, pady=3)
            self._setting_widgets.append((key, "bool", var))

        def add_slider(label: str, key: str, lo: float, hi: float, is_int: bool = False) -> None:
            val = self.settings.get_int(key) if is_int else self.settings.get_float(key)
            lbl = ctk.CTkLabel(p, text=f"{label}: {val:.2f}" if not is_int else f"{label}: {val}", font=ctk.CTkFont(size=11))
            lbl.pack(anchor="w", padx=12, pady=(4, 0))
            var = ctk.DoubleVar(value=float(val))

            def on_slide(v, k=key, l=lbl, t=label, ii=is_int):
                if ii:
                    iv = int(round(float(v)))
                    self.settings.set(k, iv)
                    l.configure(text=f"{t}: {iv}")
                else:
                    fv = float(v)
                    self.settings.set(k, fv)
                    l.configure(text=f"{t}: {fv:.2f}")

            sl = ctk.CTkSlider(p, from_=lo, to=hi, variable=var, command=on_slide)
            sl.pack(fill="x", padx=12, pady=(0, 4))
            self._setting_widgets.append((key, "int" if is_int else "float", var, lbl, label))

        self._setting_widgets = []

        add_section("Audio")
        add_slider("Music Volume", "musicvolume", 0.0, 1.0)
        add_slider("Hitsound Volume", "hitsoundvolume", 0.0, 1.0)
        add_slider("Chain Volume", "chainvolume", 0.0, 1.0)

        hs_names = [n for n, _ in HITSOUND_FILES]
        hs_var = ctk.StringVar(value=hs_names[max(0, min(len(hs_names) - 1, self.settings.get_int("hitsound", 0)))])
        ctk.CTkLabel(p, text="Hitsound", font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12, pady=(4, 0))
        ctk.CTkOptionMenu(
            p, values=hs_names, variable=hs_var, height=26,
            command=lambda choice: self.settings.set("hitsound", hs_names.index(choice)),
        ).pack(fill="x", padx=12, pady=(2, 4))
        add_switch("Random Pitch", "randomhitsoundpitch")

        add_section("Visuals & Lighting")
        add_switch("Static Lights", "staticlights")
        add_switch("Chroma Object Colors", "chromaobjectcolors")
        add_switch("Chroma Light Colors", "chromalightcolors")
        add_switch("Environment Colors", "environmentcolors")
        add_switch("Difficulty Colors", "difficultycolors")
        add_switch("Move Animations", "moveanimations")
        add_switch("Rotate Animations", "rotateanimations")
        add_switch("Flip Animations", "flipanimations")
        add_switch("Arc Fade Animation", "arcfadeanimation")
        add_slider("Wall Opacity", "wallopacity", 0.0, 1.0)
        add_slider("Note Size", "notesize", 0.5, 1.0)
        add_slider("Arc Width", "arcwidth", 0.1, 1.0)
        add_slider("Arc Brightness", "arcbrightness", 0.0, 2.0)
        add_slider("Light Glow", "lightglowbrightness", 0.0, 2.0)

        add_section("Camera & Rendering")
        add_slider("Camera FOV", "camerafov", 40, 100, is_int=True)
        add_slider("Camera Z Pos", "cameraposition", -4.0, 0.0)
        add_slider("Camera Tilt", "cameratilt", -30, 30, is_int=True)
        add_slider("Player Height", "playerheight", 1.2, 2.4)
        add_slider("Render Scale", "renderscale", 0.5, 1.0)

        ctk.CTkButton(
            p, text="Reset Defaults", height=28, fg_color="#5c2832", hover_color="#783442",
            command=self._reset_all_settings,
        ).pack(fill="x", padx=12, pady=12)

    def _build_timeline_bar(self) -> None:
        tf = self._timeline_frame
        tf.grid_columnconfigure(1, weight=1)

        # Top row: custom canvas scrubber with bookmarks
        self._timeline_canvas = tk.Canvas(tf, height=24, bg="#0b0f18", highlightthickness=0, cursor="hand2")
        self._timeline_canvas.grid(row=0, column=0, columnspan=4, sticky="ew", padx=10, pady=(6, 2))
        self._timeline_canvas.bind("<Button-1>", self._on_timeline_down)
        self._timeline_canvas.bind("<B1-Motion>", self._on_timeline_drag)
        self._timeline_canvas.bind("<ButtonRelease-1>", self._on_timeline_up)

        # Bottom controls row
        ctrl = ctk.CTkFrame(tf, fg_color="transparent")
        ctrl.grid(row=1, column=0, columnspan=4, sticky="ew", padx=10, pady=(0, 6))

        btn_kw = dict(height=28, corner_radius=6, fg_color="#232a3b", hover_color="#2f3952", font=ctk.CTkFont(size=12))
        ctk.CTkButton(ctrl, text="-5s", width=44, command=lambda: (self._viewport_label.focus_set(), self.seek(self.engine.current_time - 5.0)), **btn_kw).pack(side="left", padx=(0, 4))
        self._play_btn = ctk.CTkButton(ctrl, text="Play", width=66, height=28, corner_radius=6, fg_color="#1f6aa5", hover_color="#2882c8", command=lambda: (self._viewport_label.focus_set(), self.toggle_play()))
        self._play_btn.pack(side="left", padx=4)
        ctk.CTkButton(ctrl, text="+5s", width=44, command=lambda: (self._viewport_label.focus_set(), self.seek(self.engine.current_time + 5.0)), **btn_kw).pack(side="left", padx=4)

        self._loop_btn = ctk.CTkButton(ctrl, text="Loop: OFF", width=76, command=lambda: (self._viewport_label.focus_set(), self._toggle_loop()), **btn_kw)
        self._loop_btn.pack(side="left", padx=(8, 4))

        self._time_lbl = ctk.CTkLabel(ctrl, text="0:00 / 0:00  |  Beat 0.00  |  120.0 BPM", text_color="#cbd5e1", font=ctk.CTkFont(family="Consolas", size=12))
        self._time_lbl.pack(side="left", padx=14)

        self._speed_var = ctk.StringVar(value="1x")
        self._speed_menu = ctk.CTkOptionMenu(
            ctrl,
            values=["0.25x", "0.5x", "0.75x", "1x", "1.25x", "1.5x", "2x"],
            variable=self._speed_var,
            width=78,
            height=28,
            command=lambda s: self.set_speed(float(s.rstrip("x"))),
        )
        self._speed_menu.pack(side="right", padx=(4, 0))
        ctk.CTkLabel(ctrl, text="Speed:", text_color="#94a3b8", font=ctk.CTkFont(size=12)).pack(side="right", padx=(8, 2))

    # ------------------------------------------------------------------
    # Event Binding & Input
    # ------------------------------------------------------------------

    def _bind_events(self) -> None:
        vp = self._viewport_label
        vp.bind("<Configure>", self._on_vp_resize)
        vp.bind("<Button-1>", self._on_vp_click)
        vp.bind("<Button-3>", self._on_vp_rdown)
        vp.bind("<B3-Motion>", self._on_vp_rmove)
        vp.bind("<ButtonRelease-3>", self._on_vp_rup)
        vp.bind("<B1-Motion>", self._on_vp_lmove)
        vp.bind("<ButtonRelease-1>", self._on_vp_lup)
        vp.bind("<MouseWheel>", self._on_vp_wheel)

        # Bind keys at toplevel so Space / Left / Right work anywhere outside text inputs without double-firing
        top = self.winfo_toplevel()
        self._key_bind_top = top
        self._key_down_bind_id = top.bind("<KeyPress>", self._on_key_down, add="+")
        self._key_up_bind_id = top.bind("<KeyRelease>", self._on_key_up, add="+")

    def _on_vp_resize(self, event) -> None:
        self._vp_width = max(160, int(event.width))
        self._vp_height = max(120, int(event.height))

    def _on_vp_click(self, event) -> None:
        self._viewport_label.focus_set()
        if self.renderer.camera.freecam:
            self._dragging = True
            self._drag_last_x = event.x
            self._drag_last_y = event.y

    def _on_vp_lmove(self, event) -> None:
        if self.renderer.camera.freecam and self._dragging:
            self._rotate_freecam(event.x - self._drag_last_x, event.y - self._drag_last_y)
            self._drag_last_x = event.x
            self._drag_last_y = event.y

    def _on_vp_lup(self, _event) -> None:
        self._dragging = False

    def _on_vp_rdown(self, event) -> None:
        self._viewport_label.focus_set()
        if not self.renderer.camera.freecam:
            self.set_freecam(True)
        self._dragging = True
        self._drag_last_x = event.x
        self._drag_last_y = event.y

    def _on_vp_rmove(self, event) -> None:
        if self._dragging and self.renderer.camera.freecam:
            self._rotate_freecam(event.x - self._drag_last_x, event.y - self._drag_last_y)
            self._drag_last_x = event.x
            self._drag_last_y = event.y

    def _on_vp_rup(self, _event) -> None:
        self._dragging = False

    def _rotate_freecam(self, dx: int, dy: int) -> None:
        sens = max(0.1, min(3.0, self.settings.get_float("freecamsensitivity", 1.0))) * 0.25
        self.renderer.camera.yaw += dx * sens
        self.renderer.camera.pitch = max(-89.0, min(89.0, self.renderer.camera.pitch - dy * sens))

    def _on_vp_wheel(self, event) -> None:
        delta = 1 if event.delta > 0 else -1
        if self.renderer.camera.freecam:
            self._move_freecam_step(forward=delta * 0.65)
        else:
            self.seek(self.engine.current_time + delta * 0.5)

    def _is_text_input_focused(self) -> bool:
        try:
            w = self.focus_get()
            if w is None:
                return False
            if isinstance(w, (tk.Entry, tk.Text)):
                return True
            if w.winfo_class() in ("Entry", "TEntry", "Text", "Spinbox"):
                return True
        except Exception:
            return False
        return False

    @staticmethod
    def _normalize_key(event) -> str:
        ks = (getattr(event, "keysym", "") or "").lower()
        if ks in ("space", "left", "right", "shift_l", "shift_r", "f", "r", "h", "w", "a", "s", "d", "q", "e", "c"):
            return ks
        kc_map = {32: "space", 37: "left", 39: "right", 70: "f", 82: "r", 72: "h", 87: "w", 65: "a", 83: "s", 68: "d", 81: "q", 69: "e", 67: "c"}
        return kc_map.get(int(getattr(event, "keycode", 0) or 0), ks)

    def _on_key_down(self, event) -> Optional[str]:
        if self._destroyed or self._is_text_input_focused():
            return None
        ks = self._normalize_key(event)
        self._keys_held.add(ks)
        if ks == "space" and not self.renderer.camera.freecam:
            self.toggle_play()
            return "break"
        elif ks == "f":
            self.set_freecam(not self.renderer.camera.freecam)
            return "break"
        elif ks == "r":
            self.reset_camera()
            return "break"
        elif ks == "left":
            step = 5.0 if (getattr(event, "state", 0) & 0x1) else 2.0
            self.seek(self.engine.current_time - step)
            return "break"
        elif ks == "right":
            step = 5.0 if (getattr(event, "state", 0) & 0x1) else 2.0
            self.seek(self.engine.current_time + step)
            return "break"
        elif ks == "h":
            self._toggle_info_panel()
            return "break"
        return None

    def _on_key_up(self, event) -> None:
        ks = self._normalize_key(event)
        self._keys_held.discard(ks)

    def _move_freecam_step(self, forward: float = 0.0, right: float = 0.0, up: float = 0.0) -> None:
        cam = self.renderer.camera
        yaw_r = math.radians(cam.yaw)
        pitch_r = math.radians(cam.pitch)
        fx = math.sin(yaw_r) * math.cos(pitch_r)
        fy = math.sin(pitch_r)
        fz = math.cos(yaw_r) * math.cos(pitch_r)
        rx = math.cos(yaw_r)
        rz = -math.sin(yaw_r)
        cam.pos[0] += fx * forward + rx * right
        cam.pos[1] += fy * forward + up
        cam.pos[2] += fz * forward + rz * right

    def _update_freecam_keys(self, dt: float) -> None:
        if not self.renderer.camera.freecam or not self._keys_held:
            return
        speed = 10.0 if ("shift_l" in self._keys_held or "shift_r" in self._keys_held) else 3.5
        step = speed * dt
        fwd = (1.0 if "w" in self._keys_held else 0.0) - (1.0 if "s" in self._keys_held else 0.0)
        rgt = (1.0 if "d" in self._keys_held else 0.0) - (1.0 if "a" in self._keys_held else 0.0)
        up = (1.0 if ("e" in self._keys_held or "space" in self._keys_held) else 0.0) - (1.0 if ("q" in self._keys_held or "c" in self._keys_held) else 0.0)
        if fwd or rgt or up:
            self._move_freecam_step(fwd * step, rgt * step, up * step)

    # ------------------------------------------------------------------
    # Timeline & Controls Callbacks
    # ------------------------------------------------------------------

    def _timeline_x_to_progress(self, x: float) -> float:
        w = max(1, self._timeline_canvas.winfo_width())
        return max(0.0, min(1.0, x / float(w)))

    def _on_timeline_down(self, event) -> None:
        self._timeline_scrubbing = True
        self.engine.scrubbing = True
        p = self._timeline_x_to_progress(event.x)
        self.seek(self.engine.song_length * p)

    def _on_timeline_drag(self, event) -> None:
        if self._timeline_scrubbing:
            p = self._timeline_x_to_progress(event.x)
            self.seek(self.engine.song_length * p)

    def _on_timeline_up(self, _event) -> None:
        self._timeline_scrubbing = False
        self.engine.scrubbing = False

    def _toggle_loop(self) -> None:
        self.engine.loop = not self.engine.loop
        self._loop_btn.configure(
            text="Loop: ON" if self.engine.loop else "Loop: OFF",
            fg_color="#1f6aa5" if self.engine.loop else "#232a3b",
        )

    def _copy_map_path(self) -> None:
        if not self._current_map_path:
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(self._current_map_path)
        except Exception:
            pass

    def _toggle_info_panel(self) -> None:
        self._info_visible = not self._info_visible
        if self._info_visible:
            self._info_panel.grid(row=2, column=0, sticky="nsew")
        else:
            self._info_panel.grid_forget()

    def _toggle_settings_panel(self) -> None:
        self._settings_visible = not self._settings_visible
        if self._settings_visible:
            self._settings_panel.grid(row=2, column=2, sticky="nsew")
        else:
            self._settings_panel.grid_forget()

    def _on_njs_slider(self, val) -> None:
        if self.engine.difficulty is None:
            return
        self.engine.base_njs = float(val)
        self.engine.set_time(self.engine.current_time)
        self._update_jump_labels()

    def _on_jd_slider(self, val) -> None:
        if self.engine.difficulty is None:
            return
        self.engine.default_jump_distance = float(val)
        self.engine.set_time(self.engine.current_time)
        self._update_jump_labels()

    def _reset_jump_settings(self) -> None:
        if self.engine.difficulty is not None:
            self.engine.set_difficulty(self.engine.difficulty)
            self._update_jump_labels()

    def _reset_all_settings(self) -> None:
        self.settings.reset_defaults()
        for item in self._setting_widgets:
            key, kind, var = item[0], item[1], item[2]
            if kind == "bool":
                var.set(self.settings.get_bool(key))
            elif kind == "int":
                iv = self.settings.get_int(key)
                var.set(float(iv))
                item[3].configure(text=f"{item[4]}: {iv}")
            else:
                fv = self.settings.get_float(key)
                var.set(fv)
                item[3].configure(text=f"{item[4]}: {fv:.2f}")

    def _prompt_open_folder(self) -> None:
        d = filedialog.askdirectory(title="Select Beat Saber Map Folder")
        if d:
            self.load_map(d)

    def _prompt_open_zip(self) -> None:
        f = filedialog.askopenfilename(title="Select Beat Saber Map .zip", filetypes=[("Beatmap Zip", "*.zip"), ("All files", "*.*")])
        if f:
            self.load_map(f)

    # ------------------------------------------------------------------
    # Refresh Map / Difficulty UI
    # ------------------------------------------------------------------

    def _set_status(self, msg: Optional[str]) -> None:
        if msg:
            self._status_label.configure(text=msg)
            self._status_label.place(relx=0.5, rely=0.04, anchor="n")
        else:
            self._status_label.place_forget()

    def _on_load_error(self, msg: str) -> None:
        self._loading = False
        self._set_status(msg)

    def _apply_loaded_map(self, loaded: LoadedMap, dur: float) -> None:
        self._loading = False
        self.pause()
        self.engine.set_map(loaded, dur)
        self.set_freecam(False)
        self._refresh_map_ui()
        self._set_status(None)
        if self._on_map_loaded:
            self._on_map_loaded(loaded)
        if self.engine.difficulty and self._on_difficulty_changed:
            self._on_difficulty_changed(self.engine.difficulty)

    def _refresh_map_ui(self) -> None:
        m = self.engine.loaded_map
        if m is None:
            return
        title = m.info.title or "Untitled Map"
        full_path = str(Path(m.source_path).resolve()) if m.source_path else ""
        self._current_map_path = full_path
        self._path_bar_lbl.configure(text=f"Путь: {full_path}" if full_path else "Путь: —")
        self._path_info_lbl.configure(text=full_path)
        self._song_title_lbl.configure(text=title)
        self._song_sub_lbl.configure(text=m.info.sub_title)
        self._song_author_lbl.configure(text=f"by {m.info.author}" if m.info.author else "")
        if hasattr(self, "_top_title_lbl"):
            self._full_top_title = f"{title} — {m.info.author}" if m.info.author else title
            self._fit_top_title()

        if m.cover_bytes:
            try:
                pil_cov = Image.open(io.BytesIO(m.cover_bytes)).convert("RGBA")
                self._cover_ctk_image = ctk.CTkImage(light_image=pil_cov, dark_image=pil_cov, size=(160, 160))
                self._cover_label.configure(image=self._cover_ctk_image, text="")
            except Exception:
                self._cover_label.configure(image=None, text="No Cover")
        else:
            self._cover_label.configure(image=None, text="No Cover")

        self._refresh_diff_ui()

    def _refresh_diff_ui(self) -> None:
        m = self.engine.loaded_map
        cur = self.engine.difficulty
        if m is None or cur is None:
            return

        for b in self._char_buttons:
            b.destroy()
        for b in self._diff_buttons:
            b.destroy()
        self._char_buttons.clear()
        self._diff_buttons.clear()

        chars = []
        for d in m.difficulties:
            if d.characteristic not in chars:
                chars.append(d.characteristic)

        for ch in chars:
            active = ch == cur.characteristic
            btn = ctk.CTkButton(
                self._char_frame,
                text=ch.name,
                height=24,
                width=74,
                font=ctk.CTkFont(size=11),
                fg_color="#1f6aa5" if active else "#1e2638",
                command=lambda c=ch: self._select_char(c),
            )
            btn.pack(side="left", padx=2, pady=2)
            self._char_buttons.append(btn)

        diffs = [d for d in m.difficulties if d.characteristic == cur.characteristic]
        for d in diffs:
            active = d is cur
            btn = ctk.CTkButton(
                self._diff_frame,
                text=d.label or d.difficulty_rank.default_label,
                height=24,
                font=ctk.CTkFont(size=11),
                fg_color="#1f6aa5" if active else "#1e2638",
                command=lambda diff=d: self.select_difficulty(diff),
            )
            btn.pack(fill="x", pady=2)
            self._diff_buttons.append(btn)

        self._update_jump_labels()
        st = self.engine.stats
        mappers = ", ".join(cur.mappers) if cur.mappers else "-"
        stats_txt = (
            f"Mapper:  {mappers}\n"
            f"Notes:   {st.note_count}   Bombs: {st.bomb_count}\n"
            f"Walls:   {st.wall_count}   Arcs:  {st.arc_count}\n"
            f"Chains:  {st.chain_count}   Lights:{st.event_count}\n"
            f"Swings:  {st.swing_count}   BPM:   {self.engine.base_bpm:.1f}\n"
            f"NPS:     {st.notes_per_second:.2f} (4b:{st.nps_peak_4:.1f} 8b:{st.nps_peak_8:.1f})\n"
            f"SPS:     {st.swings_per_second:.2f} (4b:{st.sps_peak_4:.1f} 8b:{st.sps_peak_8:.1f})"
        )
        self._stats_lbl.configure(text=stats_txt)

    def _select_char(self, ch: DifficultyCharacteristic) -> None:
        if not self.engine.loaded_map:
            return
        diffs = [d for d in self.engine.loaded_map.difficulties if d.characteristic == ch]
        if diffs:
            self.select_difficulty(diffs[-1])

    def _update_jump_labels(self) -> None:
        self._njs_lbl.configure(text=f"NJS: {self.engine.njs:.2f}")
        self._jd_lbl.configure(text=f"Jump Distance: {self.engine.jump_distance:.2f} (RT: {self.engine.reaction_time * 1000:.0f}ms)")
        self._njs_slider.set(max(1.0, min(30.0, self.engine.base_njs)))
        self._jd_slider.set(max(6.0, min(40.0, self.engine.default_jump_distance)))

    # ------------------------------------------------------------------
    # Main Render & Simulation Loop
    # ------------------------------------------------------------------

    def _schedule_tick(self) -> None:
        if self._destroyed or not self.winfo_exists():
            return
        if self._tick_after_id is not None:
            try:
                self.after_cancel(self._tick_after_id)
            except Exception:
                pass
            self._tick_after_id = None
        frame_cap = max(15, min(144, self.settings.get_int("framecap", 60)))
        period = 1.0 / float(frame_cap)
        now = time.perf_counter()
        if self._next_frame_t <= 0.0 or (now - self._next_frame_t) > period * 2.5:
            self._next_frame_t = now + period
        else:
            self._next_frame_t += period
        rem_ms = max(1, int((self._next_frame_t - now) * 1000.0))
        self._tick_after_id = self.after(rem_ms, self._tick)

    def _tick(self) -> None:
        self._tick_after_id = None
        if self._destroyed or not self.winfo_exists():
            return

        now = time.perf_counter()
        dt = min(0.1, max(0.0, now - self._last_frame_wall))
        self._last_frame_wall = now

        self._update_freecam_keys(dt)

        prev_playing = self.engine.playing
        self.audio.step(self.engine)
        if prev_playing and not self.engine.playing:
            self._play_btn.configure(text="Play")

        if self._on_time_changed and self.engine.loaded_map is not None:
            self._on_time_changed(self.engine.current_time, self.engine.current_beat)

        # Render 3D Viewport & update Tk image buffer in-place when size matches
        img = self.renderer.render(self.engine, self._vp_width, self._vp_height)
        self._draw_hud_overlay(img)
        if self._photo_image is None or self._photo_size != img.size:
            self._photo_image = ImageTk.PhotoImage(img)
            self._photo_size = img.size
            self._viewport_label.configure(image=self._photo_image)
        else:
            self._photo_image.paste(img)

        # Throttle timeline & clock redraws to ~20Hz during playback (instant when scrubbing/paused)
        self._ui_tick_div = (self._ui_tick_div + 1) % 3
        if self._ui_tick_div == 0 or not self.engine.playing or self._timeline_scrubbing:
            self._update_timeline_canvas()
            clock_txt = (
                f"{_fmt_time(self.engine.current_time)} / {_fmt_time(self.engine.song_length)}"
                f"  |  Beat {self.engine.current_beat:.2f}  |  {self.engine.get_current_bpm():.1f} BPM"
            )
            if clock_txt != self._last_clock_txt:
                self._last_clock_txt = clock_txt
                self._time_lbl.configure(text=clock_txt)

        self._fps_counter += 1
        elapsed_fps = now - self._fps_timer
        if elapsed_fps >= 0.5:
            self._current_fps = int(round(self._fps_counter / elapsed_fps))
            self._fps_counter = 0
            self._fps_timer = now

        self._schedule_tick()

    def _draw_hud_overlay(self, img: Image.Image) -> None:
        draw = ImageDraw.Draw(img, "RGBA")
        w, _h = img.size
        # FPS + Camera info top-right
        mode_txt = "FREECAM" if self.renderer.camera.freecam else "PREVIEW"
        draw.rectangle([w - 150, 8, w - 8, 30], fill=(10, 14, 24, 170))
        draw.text((w - 142, 13), f"{mode_txt} | {self._current_fps} FPS", fill=(200, 215, 240, 230))

    def _update_timeline_canvas(self) -> None:
        c = self._timeline_canvas
        w = max(2, c.winfo_width())
        h = max(2, c.winfo_height())
        c.delete("all")

        # Track bar
        c.create_rectangle(0, 7, w, h - 7, fill="#1c2436", outline="")

        total = max(0.001, self.engine.song_length)
        prog = max(0.0, min(1.0, self.engine.current_time / total))
        px = int(prog * w)
        c.create_rectangle(0, 7, px, h - 7, fill="#2c7be5", outline="")

        # Bookmarks
        if self.engine.difficulty is not None:
            for bm in self.engine.difficulty.beatmap_difficulty.bookmarks:
                bt = self.engine.time_from_beat(bm.beat)
                bx = int(max(0.0, min(1.0, bt / total)) * w)
                c.create_rectangle(bx - 1, 2, bx + 2, h - 2, fill=bm.color.to_hex(), outline="")

        # Playhead
        c.create_oval(px - 6, h // 2 - 6, px + 6, h // 2 + 6, fill="#ffffff", outline="#1f6aa5", width=2)
