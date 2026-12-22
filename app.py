"""Offline BeatSaberMapGen Studio GUI with embedded 3D ArcViewer map preview."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import tkinter as tk
import traceback
from pathlib import Path

# When launched via pythonw.exe (no console), stdout/stderr are None and print() can fail.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
from tkinter import colorchooser, filedialog, messagebox
from typing import Optional

import customtkinter as ctk
from PIL import Image, ImageTk

from arcviewer import ArcViewerWidget
from beatsaber_gen.audio_io import APP_ROOT, extract_metadata
from beatsaber_gen.color_palette import (
    DEFAULT_PALETTE,
    LevelColorPalette,
    extract_palette_from_image,
    is_valid_hex,
    normalize_hex,
)
from beatsaber_gen.flow_rules import PlaystyleSettings
from beatsaber_gen.i18n import get_lang, set_lang, tr
from beatsaber_gen.pipeline import GenerationOptions, GenerationStats, generate_beat_saber_map
from beatsaber_gen.playlist import export_bplist

ENVIRONMENTS = [
    "DefaultEnvironment",
    "BigMirrorEnvironment",
    "TriangleEnvironment",
    "NiceEnvironment",
    "FitBeatEnvironment",
]


def _style_tooltips() -> dict[str, str]:
    return {
        "density": tr(
            "Note Density (default 100%)\n"
            "Adjusts accent detection threshold, NPS ceiling, and double frequency.\n"
            "• < 100% — main hits only, calmer chart;\n"
            "• > 100% — more notes, accents, and simultaneous pairs.",
            "Плотность нот (по умолч. 100%)\n"
            "Меняет порог попадания нот в музыкальные акценты, потолок NPS и частоту даблов.\n"
            "• < 100% — только главные удары, карта спокойнее;\n"
            "• > 100% — больше нот, акцентов и одновременных пар.",
        ),
        "streams": tr(
            "Streams & Rolls (default 100%)\n"
            "Controls length and speed ceiling for 1/16 streams, fills, and 1/32 bursts.\n"
            "• < 100% — trims long continuous rolls;\n"
            "• > 100% — more willing to generate extended 1/16 streams & bursts.",
            "Дроби и стримы (по умолч. 100%)\n"
            "Управляет длиной и потолком скорости для 1/16-дорожек и барабанных сбивок.\n"
            "• < 100% — урезает затяжные серии «дроби»;\n"
            "• > 100% — охотнее строит продолжительные 1/16-стримы.",
        ),
        "mobility": tr(
            "Mobility / Tech (default 100%)\n"
            "Adjusts lane/row spread, diagonal/side angles, and crossovers.\n"
            "• < 100% — stricter straight cuts on each hand's home side;\n"
            "• > 100% — reduces lane camping and widens movement range.",
            "Подвижность / тех (по умолч. 100%)\n"
            "Регулирует разброс по колонкам/рядам, диагональные/боковые углы и кроссоверы.\n"
            "• < 100% — строгие прямые удары на своей стороне без заходов;\n"
            "• > 100% — ломает зацикливание в одной колонке и расширяет амплитуду движений.",
        ),
        "arcs_chains": tr(
            "Arcs & Chains (default 100%)\n"
            "Scales v3 arc (slider) frequency on vocal/synth sustains and chains on fills.\n"
            "• 0% — classic cubes only, no arcs or chains.",
            "Арки и цепи (по умолч. 100%)\n"
            "Масштабирует частоту v3-арок (sliders) на вокале/синте и цепей (chains) на сбивках.\n"
            "• 0% — чистые классические кубы без арок и цепей.",
        ),
        "walls_bombs": tr(
            "Walls & Bombs (default 100%)\n"
            "Controls side/flash/lean walls and bombs in open lanes.\n"
            "• 0% — disables all walls and bombs.",
            "Стены и бомбы (по умолч. 100%)\n"
            "Управляет количеством боковых стен и бомб в свободных дорожках.\n"
            "• 0% — полностью отключает стены и бомбы на карте.",
        ),
        "njs_offset": tr(
            "Note Jump Speed (default +0.0)\n"
            "Shifts base Note Jump Speed in Info.dat for all difficulties\n"
            "with automatic comfortable reaction-time Offset recalculation.",
            "Скорость подлёта NJS (по умолч. +0.0)\n"
            "Сдвигает базовый Note Jump Speed в Info.dat для всех сложностей\n"
            "с автоматическим пересчётом комфортной дистанции появления (Offset).",
        ),
    }


def _playlist_tooltip_text() -> str:
    return tr(
        "Batch Beat Saber Playlist (.bplist)\n"
        "When processing 2+ tracks, creates a .bplist file next to the output folders.\n"
        "• Computes exact Beat Saber SHA-1 hashes (custom_level_...) from Info.dat and .dat;\n"
        "• Pick cover art from any track in the batch (defaults to track 1)\n"
        "  or choose an external image file;\n"
        "• Copy the generated .bplist into Beat Saber's Playlists folder.",
        "Пакетный плейлист Beat Saber (.bplist)\n"
        "При обработке 2+ треков создаёт файл .bplist рядом с уровнями в папке вывода.\n"
        "• SHA-1 хеши (custom_level_...) вычисляются точно по Info.dat и .dat карт;\n"
        "• Обложку можно выбрать с любого трека из пакета (по умолч. с 1-го трека)\n"
        "  или указать отдельный файл изображения;\n"
        "• Готовый .bplist скопируйте в папку Playlists в каталоге Beat Saber.",
    )


def _bpm_tooltip_text() -> str:
    return tr(
        "Tempo (BPM) Settings\n"
        "• Auto — automatic tempo detection with half-time protection;\n"
        "• ×2 / ÷2 — force double or halve detected BPM\n"
        "  (useful for fast metal, e.g. 95 ↔ 190 BPM);\n"
        "• Right input — exact manual BPM (e.g. 190), overrides Auto/×2/÷2.",
        "Настройка темпа (BPM)\n"
        "• Авто — автоопределение темпа с защитой от 1/2-октавы;\n"
        "• ×2 / ÷2 — принудительно удвоить или поделить найденный BPM\n"
        "  (удобно для быстрого метала, например 95 ↔ 190 BPM);\n"
        "• Поле справа — точный BPM вручную (например 190), перекрывает Авто/×2/÷2.",
    )


def _palette_tooltip_text() -> str:
    return tr(
        "Level Color Palette (Info.dat)\n"
        "• Default — standard Beat Saber environment colors;\n"
        "• From Cover — automatic palette extracted from track cover art\n"
        "  (in batch mode, extracted separately per track);\n"
        "• Manual — click a swatch or enter HEX (#RRGGBB).\n"
        "  Editing a color in From Cover mode switches to Manual.",
        "Цветовая палитра уровня (Info.dat)\n"
        "• Стандарт — цвета сцены Beat Saber по умолчанию;\n"
        "• Из обложки — автоподбор контрастной палитры из обложки трека\n"
        "  (в пакете подбирается отдельно под каждый трек);\n"
        "• Вручную — нажмите на цвет или впишите HEX (#RRGGBB).\n"
        "  Правка цвета в режиме «Из обложки» переключит режим на «Вручную».",
    )


def _bpm_mode_labels() -> list[str]:
    return [tr("Auto", "Авто"), "×2", "÷2"]


def _bpm_key_from_label(val: str) -> str:
    if val == "×2":
        return "x2"
    if val == "÷2":
        return "/2"
    return "auto"


def _bpm_label_from_key(key: str) -> str:
    if key == "x2":
        return "×2"
    if key == "/2":
        return "÷2"
    return tr("Auto", "Авто")


def _color_mode_labels() -> list[str]:
    return [tr("Default", "Стандарт"), tr("From Cover", "Из обложки"), tr("Manual", "Вручную")]


def _color_key_from_label(val: str) -> str:
    if val in ("From Cover", "Из обложки"):
        return "cover"
    if val in ("Manual", "Вручную"):
        return "manual"
    return "default"


def _color_label_from_key(key: str) -> str:
    if key == "cover":
        return tr("From Cover", "Из обложки")
    if key == "manual":
        return tr("Manual", "Вручную")
    return tr("Default", "Стандарт")


class _HoverTooltip:
    """Crisp dark floating tooltip for CustomTkinter slider rows (single active instance)."""

    _active: Optional["_HoverTooltip"] = None

    def __init__(self, row_widget: tk.Misc, sub_widgets: list[tk.Misc], text: str) -> None:
        self._row = row_widget
        self.text = text
        self._tip_win: Optional[tk.Toplevel] = None
        self._after_id: Optional[str] = None
        self._poll_id: Optional[str] = None
        for w in sub_widgets:
            try:
                w.bind("<Enter>", self._on_enter, add="+")
                w.bind("<Leave>", self._on_leave, add="+")
                w.bind("<ButtonPress>", self._on_hide_now, add="+")
            except Exception:
                pass
        try:
            row_widget.bind("<Destroy>", self._on_destroy, add="+")
        except Exception:
            pass

    def _pointer_inside_row(self) -> bool:
        try:
            if not self._row.winfo_exists():
                return False
            px, py = self._row.winfo_pointerxy()
            target = self._row.winfo_containing(px, py)
            while target is not None:
                if target is self._row:
                    return True
                target = getattr(target, "master", None)
        except Exception:
            return False
        return False

    def _on_enter(self, _event=None) -> None:
        if _HoverTooltip._active is not None and _HoverTooltip._active is not self:
            _HoverTooltip._active._on_hide_now()
        if self._after_id is not None:
            try:
                self._row.after_cancel(self._after_id)
            except Exception:
                pass
        self._after_id = self._row.after(200, self._scheduled_show)

    def _scheduled_show(self) -> None:
        self._after_id = None
        if self._pointer_inside_row():
            self.show()

    def _on_leave(self, _event=None) -> None:
        if self._pointer_inside_row():
            return
        self._on_hide_now()

    def _poll_cursor(self) -> None:
        self._poll_id = None
        if self._tip_win is None:
            return
        if not self._pointer_inside_row():
            self.hide()
            return
        try:
            if self._row.winfo_exists():
                self._poll_id = self._row.after(100, self._poll_cursor)
        except Exception:
            self.hide()

    def _on_hide_now(self, _event=None) -> None:
        if self._after_id is not None:
            try:
                self._row.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self.hide()

    def _on_destroy(self, _event=None) -> None:
        self._on_hide_now()

    def show(self) -> None:
        self._after_id = None
        if _HoverTooltip._active is not None and _HoverTooltip._active is not self:
            _HoverTooltip._active._on_hide_now()
        if self._tip_win is not None:
            return
        try:
            if not self._row.winfo_exists():
                return
            x = self._row.winfo_rootx() + self._row.winfo_width() + 10
            y = self._row.winfo_rooty() - 4
            sw = self._row.winfo_screenwidth()
            sh = self._row.winfo_screenheight()
            win = tk.Toplevel(self._row)
            win.wm_overrideredirect(True)
            win.attributes("-topmost", True)
            frame = tk.Frame(win, bg="#192234", bd=1, relief="solid", highlightbackground="#4b6ea8", highlightthickness=1)
            frame.pack()
            lbl = tk.Label(
                frame,
                text=self.text,
                justify="left",
                bg="#192234",
                fg="#e6edf7",
                font=("Segoe UI", 9),
                padx=10,
                pady=7,
                wraplength=340,
            )
            lbl.pack()
            win.update_idletasks()
            tw, th = win.winfo_reqwidth(), win.winfo_reqheight()
            if x + tw > sw - 12:
                x = max(8, self._row.winfo_rootx() - tw - 10)
            if y + th > sh - 12:
                y = max(8, sh - th - 12)
            win.wm_geometry(f"+{x}+{y}")
            self._tip_win = win
            _HoverTooltip._active = self
            self._poll_id = self._row.after(100, self._poll_cursor)
        except Exception:
            self.hide()

    def hide(self) -> None:
        if self._poll_id is not None:
            try:
                self._row.after_cancel(self._poll_id)
            except Exception:
                pass
            self._poll_id = None
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except Exception:
                pass
            self._tip_win = None
        if _HoverTooltip._active is self:
            _HoverTooltip._active = None


class BeatSaberGenApp(ctk.CTk):
    def __init__(self) -> None:
        if os.name == "nt":
            try:
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BSLG.Standalone.App")
            except Exception:
                pass
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("BSLG Standalone")
        self.geometry("1400x820")
        self.minsize(1120, 680)
        self.resizable(True, True)
        self._worker_thread: Optional[threading.Thread] = None
        self._cancel_event: Optional[threading.Event] = None
        self._last_level_dir: Optional[Path] = None
        self._batch_paths: list[Path] = []
        self._loaded_cover_image: Optional[Image.Image] = None
        self._playlist_cover_path: Optional[Path] = None
        self._playlist_cover_audio_path: Optional[Path] = None
        self._playlist_cover_track_map: dict[str, Path] = {}
        self._updating_palette_ui = False
        self._bpm_mode_key: str = "auto"
        self._color_mode_key: str = "default"
        self._status_state: str = "ready"
        self._has_cuda: bool = False
        self._cuda_name: str = ""
        self._is_busy: bool = False
        self._lang_var = tk.StringVar(value=get_lang().upper())
        self._closing = False
        self._app_icon_photo: Optional[ImageTk.PhotoImage] = None
        self._apply_window_icon()
        self.after(220, self._apply_window_icon)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._build_ui()
        self.after(200, self._autoload_latest_output)

    def _apply_window_icon(self) -> None:
        if self._closing:
            return
        assets_dir = APP_ROOT / "assets"
        ico_path = assets_dir / "bslg_icon.ico"
        png_path = assets_dir / "bslg_icon.png"
        try:
            if ico_path.is_file() and os.name == "nt":
                self.iconbitmap(str(ico_path))
                self.wm_iconbitmap(str(ico_path))
        except Exception:
            pass
        try:
            if png_path.is_file():
                if self._app_icon_photo is None:
                    im = Image.open(png_path).convert("RGBA").resize((64, 64), Image.Resampling.LANCZOS)
                    self._app_icon_photo = ImageTk.PhotoImage(im)
                self.wm_iconphoto(True, self._app_icon_photo)
        except Exception:
            pass

    def _build_ui(self) -> None:
        # Root 2-pane split: Left generator controls (fixed 410px), Right embedded 3D ArcViewer
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)

        left = ctk.CTkFrame(self, width=410, corner_radius=0, fg_color="#141822")
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_propagate(False)

        viewer_host = ctk.CTkFrame(self, corner_radius=0, fg_color="#0d111a")
        viewer_host.grid(row=0, column=1, sticky="nsew")
        viewer_host.grid_rowconfigure(0, weight=1)
        viewer_host.grid_columnconfigure(0, weight=1)

        pad_x = 16

        # Header with RU / EN language switcher
        header_row = ctk.CTkFrame(left, fg_color="transparent")
        header_row.pack(fill="x", padx=pad_x, pady=(14, 2))

        ctk.CTkLabel(
            header_row,
            text="Beat Saber Map Generator",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(side="left", anchor="w")

        self.lang_seg_btn = ctk.CTkSegmentedButton(
            header_row,
            values=["EN", "RU"],
            variable=self._lang_var,
            width=74,
            height=24,
            font=ctk.CTkFont(size=10, weight="bold"),
            command=self._on_lang_changed,
        )
        self.lang_seg_btn.pack(side="right", anchor="e")

        import torch
        self._has_cuda = bool(torch.cuda.is_available())
        self._cuda_name = torch.cuda.get_device_name(0) if self._has_cuda else ""
        self._subtitle_label = ctk.CTkLabel(
            left,
            text="",
            font=ctk.CTkFont(size=11),
            text_color="#9AA5B4",
        )
        self._subtitle_label.pack(anchor="w", padx=pad_x, pady=(0, 10))

        # Bottom action buttons & progress card (packed at bottom first so they never clip)
        btn_area = ctk.CTkFrame(left, fg_color="transparent")
        btn_area.pack(side="bottom", fill="x", padx=pad_x, pady=(6, 12))

        btn_row1 = ctk.CTkFrame(btn_area, fg_color="transparent")
        btn_row1.pack(fill="x", pady=(0, 6))

        self.start_btn = ctk.CTkButton(
            btn_row1,
            text="Создать карту",
            height=38,
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self._start_generation,
        )
        self.start_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.cancel_btn = ctk.CTkButton(
            btn_row1,
            text="Отмена",
            height=38,
            width=96,
            fg_color="#4A252D",
            hover_color="#6E313D",
            state="disabled",
            command=self._cancel_generation,
        )
        self.cancel_btn.pack(side="right")

        btn_row2 = ctk.CTkFrame(btn_area, fg_color="transparent")
        btn_row2.pack(fill="x")

        self.open_btn = ctk.CTkButton(
            btn_row2,
            text="Открыть папку",
            height=32,
            fg_color="#2A4D3E",
            hover_color="#356852",
            state="disabled",
            command=self._open_last_folder,
        )
        self.open_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.preview_pick_btn = ctk.CTkButton(
            btn_row2,
            text="Превью из папки...",
            height=32,
            fg_color="#253652",
            hover_color="#324B72",
            command=self._pick_preview_folder,
        )
        self.preview_pick_btn.pack(side="right", fill="x", expand=True)

        # Progress & Status card above bottom buttons
        prog_frame = ctk.CTkFrame(left, height=136)
        prog_frame.pack(side="bottom", fill="x", padx=pad_x, pady=(4, 4))
        prog_frame.pack_propagate(False)

        status_row = ctk.CTkFrame(prog_frame, fg_color="transparent")
        status_row.pack(fill="x", padx=10, pady=(8, 4))

        self.progress_pct_label = ctk.CTkLabel(
            status_row,
            text="0%",
            width=40,
            anchor="e",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#7AB8FF",
        )
        self.progress_pct_label.pack(side="right", padx=(6, 0))

        self.status_label = ctk.CTkLabel(
            status_row,
            text="Готов. Выберите трек или откройте готовую карту в 3D-плеере справа.",
            anchor="w",
            wraplength=310,
            justify="left",
            font=ctk.CTkFont(size=11),
        )
        self.status_label.pack(side="left", fill="x", expand=True)

        self.progress_bar = ctk.CTkProgressBar(prog_frame)
        self.progress_bar.pack(fill="x", padx=10, pady=(0, 6))
        self.progress_bar.set(0.0)

        self.result_label = ctk.CTkLabel(
            prog_frame,
            text="",
            anchor="nw",
            justify="left",
            wraplength=355,
            font=ctk.CTkFont(size=10),
            text_color="#A8B3C5",
        )
        self.result_label.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        # Scrollable settings area between header and bottom progress/buttons
        controls_scroll = ctk.CTkScrollableFrame(left, fg_color="transparent")
        controls_scroll.pack(fill="both", expand=True, padx=0, pady=(0, 2))

        # Audio & Output file card
        file_frame = ctk.CTkFrame(controls_scroll)
        file_frame.pack(fill="x", padx=pad_x - 4, pady=(0, 8))

        self._audio_hdr_lbl = ctk.CTkLabel(
            file_frame, text="", font=ctk.CTkFont(size=12, weight="bold")
        )
        self._audio_hdr_lbl.pack(anchor="w", padx=12, pady=(8, 2))

        row1 = ctk.CTkFrame(file_frame, fg_color="transparent")
        row1.pack(fill="x", padx=12, pady=(0, 6))

        self.audio_var = tk.StringVar()
        self.audio_entry = ctk.CTkEntry(row1, textvariable=self.audio_var)
        self.audio_entry.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.browse_dir_btn = ctk.CTkButton(row1, text="", width=68, command=self._pick_audio_folder)
        self.browse_dir_btn.pack(side="right")

        self.browse_btn = ctk.CTkButton(row1, text="", width=68, command=self._pick_audio)
        self.browse_btn.pack(side="right", padx=(0, 4))

        self._out_hdr_lbl = ctk.CTkLabel(
            file_frame, text="", font=ctk.CTkFont(size=12, weight="bold")
        )
        self._out_hdr_lbl.pack(anchor="w", padx=12, pady=(2, 2))

        row2 = ctk.CTkFrame(file_frame, fg_color="transparent")
        row2.pack(fill="x", padx=12, pady=(0, 8))

        default_out = str(APP_ROOT / "output")
        self.out_var = tk.StringVar(value=default_out)
        self.out_entry = ctk.CTkEntry(row2, textvariable=self.out_var)
        self.out_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.out_btn = ctk.CTkButton(row2, text="", width=92, command=self._pick_output)
        self.out_btn.pack(side="right")

        # Batch playlist options inside file_frame
        pl_top = ctk.CTkFrame(file_frame, fg_color="transparent")
        pl_top.pack(fill="x", padx=12, pady=(0, 4))

        self.playlist_var = tk.BooleanVar(value=False)
        self.playlist_cb = ctk.CTkCheckBox(
            pl_top,
            text="",
            variable=self.playlist_var,
            checkbox_width=18,
            checkbox_height=18,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._refresh_playlist_controls_state,
        )
        self.playlist_cb.pack(side="left")

        pl_row = ctk.CTkFrame(file_frame, fg_color="transparent")
        pl_row.pack(fill="x", padx=12, pady=(0, 4))

        self.playlist_title_var = tk.StringVar(value="")
        self.playlist_title_entry = ctk.CTkEntry(
            pl_row,
            textvariable=self.playlist_title_var,
            height=24,
            font=ctk.CTkFont(size=11),
        )
        self.playlist_title_entry.pack(fill="x", expand=True)

        pl_cov_row = ctk.CTkFrame(file_frame, fg_color="transparent")
        pl_cov_row.pack(fill="x", padx=12, pady=(0, 8))

        self._pl_cov_lbl = ctk.CTkLabel(pl_cov_row, text="", font=ctk.CTkFont(size=11))
        self._pl_cov_lbl.pack(side="left", padx=(0, 6))

        self.playlist_cover_source_var = tk.StringVar(value=tr("1st track (auto)", "С 1-го трека (авто)"))
        self.playlist_cover_menu = ctk.CTkOptionMenu(
            pl_cov_row,
            variable=self.playlist_cover_source_var,
            values=[tr("1st track (auto)", "С 1-го трека (авто)")],
            height=24,
            font=ctk.CTkFont(size=11),
            command=self._on_playlist_cover_source_changed,
        )
        self.playlist_cover_menu.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.playlist_cover_btn = ctk.CTkButton(
            pl_cov_row,
            text="",
            width=64,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#263147",
            hover_color="#344361",
            command=self._pick_playlist_cover,
        )
        self.playlist_cover_btn.pack(side="left")

        self._playlist_tooltip = _HoverTooltip(
            pl_top,
            [pl_top, self.playlist_cb, self.playlist_title_entry, self._pl_cov_lbl, self.playlist_cover_menu, self.playlist_cover_btn],
            _playlist_tooltip_text(),
        )
        self._refresh_playlist_controls_state()

        # Metadata & settings card
        meta_frame = ctk.CTkFrame(controls_scroll)
        meta_frame.pack(fill="x", padx=pad_x - 4, pady=(0, 8))

        grid = ctk.CTkFrame(meta_frame, fg_color="transparent")
        grid.pack(fill="x", padx=12, pady=(8, 6))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        self._title_lbl = ctk.CTkLabel(grid, text="", font=ctk.CTkFont(size=11))
        self._title_lbl.grid(row=0, column=0, sticky="w", padx=(0, 6))
        self._artist_lbl = ctk.CTkLabel(grid, text="", font=ctk.CTkFont(size=11))
        self._artist_lbl.grid(row=0, column=1, sticky="w")

        self.title_var = tk.StringVar()
        self.artist_var = tk.StringVar()
        self.title_entry = ctk.CTkEntry(grid, textvariable=self.title_var, height=28)
        self.title_entry.grid(
            row=1, column=0, sticky="ew", padx=(0, 6), pady=(2, 4)
        )
        self.artist_entry = ctk.CTkEntry(grid, textvariable=self.artist_var, height=28)
        self.artist_entry.grid(
            row=1, column=1, sticky="ew", pady=(2, 4)
        )

        mapper_row = ctk.CTkFrame(meta_frame, fg_color="transparent")
        mapper_row.pack(fill="x", padx=12, pady=(0, 6))
        self._mapper_lbl = ctk.CTkLabel(mapper_row, text="", font=ctk.CTkFont(size=11))
        self._mapper_lbl.pack(side="left", padx=(0, 8))
        self.mapper_var = tk.StringVar(value="BSLG")
        self.mapper_entry = ctk.CTkEntry(
            mapper_row, textvariable=self.mapper_var, height=26, placeholder_text="BSLG"
        )
        self.mapper_entry.pack(side="left", fill="x", expand=True)

        # Difficulties
        diff_row = ctk.CTkFrame(meta_frame, fg_color="transparent")
        diff_row.pack(fill="x", padx=12, pady=(0, 6))

        self._diff_lbl = ctk.CTkLabel(diff_row, text="", font=ctk.CTkFont(size=12, weight="bold"))
        self._diff_lbl.pack(side="left", padx=(0, 8))
        self.diff_vars = {
            "Hard": tk.BooleanVar(value=True),
            "Expert": tk.BooleanVar(value=True),
            "ExpertPlus": tk.BooleanVar(value=True),
        }
        for name, var in self.diff_vars.items():
            ctk.CTkCheckBox(diff_row, text=name, variable=var, width=20, checkbox_width=18, checkbox_height=18).pack(
                side="left", padx=(0, 10)
            )

        # Environment + Zip
        opt_row = ctk.CTkFrame(meta_frame, fg_color="transparent")
        opt_row.pack(fill="x", padx=12, pady=(0, 6))

        self._env_lbl = ctk.CTkLabel(opt_row, text="", font=ctk.CTkFont(size=12))
        self._env_lbl.pack(side="left", padx=(0, 6))
        self.env_var = tk.StringVar(value=ENVIRONMENTS[0])
        ctk.CTkOptionMenu(opt_row, variable=self.env_var, values=ENVIRONMENTS, width=165, height=26).pack(
            side="left", padx=(0, 10)
        )

        self.zip_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(opt_row, text=".zip", variable=self.zip_var, checkbox_width=18, checkbox_height=18).pack(
            side="left"
        )

        # BPM Mode (Auto / ×2 / ÷2) + optional exact BPM override
        bpm_row = ctk.CTkFrame(meta_frame, fg_color="transparent")
        bpm_row.pack(fill="x", padx=12, pady=(0, 8))

        self._bpm_lbl = ctk.CTkLabel(bpm_row, text="", font=ctk.CTkFont(size=11))
        self._bpm_lbl.pack(side="left", padx=(0, 6))

        self.bpm_mode_var = tk.StringVar(value=_bpm_label_from_key(self._bpm_mode_key))
        self.bpm_seg_btn = ctk.CTkSegmentedButton(
            bpm_row,
            values=_bpm_mode_labels(),
            variable=self.bpm_mode_var,
            width=124,
            height=24,
            font=ctk.CTkFont(size=11),
            command=self._on_bpm_mode_changed,
        )
        self.bpm_seg_btn.pack(side="left", padx=(0, 6))

        self.manual_bpm_var = tk.StringVar(value="")
        self.manual_bpm_entry = ctk.CTkEntry(
            bpm_row,
            textvariable=self.manual_bpm_var,
            width=74,
            height=24,
            font=ctk.CTkFont(size=11),
        )
        self.manual_bpm_entry.pack(side="left", fill="x", expand=True)

        self._bpm_tooltip = _HoverTooltip(
            bpm_row,
            [bpm_row, self._bpm_lbl, self.bpm_seg_btn, self.manual_bpm_entry],
            _bpm_tooltip_text(),
        )

        # Level color palette card (Default / From Cover / Manual)
        palette_frame = ctk.CTkFrame(controls_scroll)
        palette_frame.pack(fill="x", padx=pad_x - 4, pady=(0, 8))

        pal_hdr = ctk.CTkFrame(palette_frame, fg_color="transparent")
        pal_hdr.pack(fill="x", padx=12, pady=(8, 6))

        self._pal_lbl = ctk.CTkLabel(
            pal_hdr, text="", font=ctk.CTkFont(size=12, weight="bold")
        )
        self._pal_lbl.pack(side="left")

        self.color_mode_var = tk.StringVar(value=_color_label_from_key(self._color_mode_key))
        self.color_seg_btn = ctk.CTkSegmentedButton(
            pal_hdr,
            values=_color_mode_labels(),
            variable=self.color_mode_var,
            width=220,
            height=24,
            font=ctk.CTkFont(size=11),
            command=self._on_color_mode_changed,
        )
        self.color_seg_btn.pack(side="right")

        pal_grid = ctk.CTkFrame(palette_frame, fg_color="transparent")
        pal_grid.pack(fill="x", padx=10, pady=(0, 8))
        self._palette_specs = [
            ("left_note", DEFAULT_PALETTE.left_note),
            ("right_note", DEFAULT_PALETTE.right_note),
            ("env_left", DEFAULT_PALETTE.env_left),
            ("env_right", DEFAULT_PALETTE.env_right),
            ("obstacle", DEFAULT_PALETTE.obstacle),
        ]
        self.palette_vars: dict[str, tk.StringVar] = {}
        self._palette_labels: dict[str, ctk.CTkLabel] = {}
        self._palette_swatches: dict[str, ctk.CTkButton] = {}
        self._palette_entries: dict[str, ctk.CTkEntry] = {}

        for col_i, (pkey, pdef) in enumerate(self._palette_specs):
            pal_grid.columnconfigure(col_i, weight=1)
            plbl = ctk.CTkLabel(
                pal_grid, text="", font=ctk.CTkFont(size=10), text_color="#A8B3C5"
            )
            plbl.grid(row=0, column=col_i, pady=(0, 2))
            self._palette_labels[pkey] = plbl

            pvar = tk.StringVar(value=pdef)
            self.palette_vars[pkey] = pvar

            swatch = ctk.CTkButton(
                pal_grid,
                text="",
                height=22,
                corner_radius=5,
                fg_color=pdef,
                hover_color=pdef,
                border_width=1,
                border_color="#41506B",
                command=lambda k=pkey: self._pick_palette_color(k),
            )
            swatch.grid(row=1, column=col_i, sticky="ew", padx=2, pady=(0, 3))
            self._palette_swatches[pkey] = swatch

            entry = ctk.CTkEntry(
                pal_grid,
                textvariable=pvar,
                height=22,
                font=ctk.CTkFont(family="Consolas", size=10),
                justify="center",
            )
            entry.grid(row=2, column=col_i, sticky="ew", padx=2)
            entry.bind("<FocusOut>", lambda _e, k=pkey: self._on_palette_hex_commit(k))
            entry.bind("<Return>", lambda _e, k=pkey: self._on_palette_hex_commit(k))
            pvar.trace_add("write", lambda *_args, k=pkey: self._on_palette_hex_typed(k))
            self._palette_entries[pkey] = entry

        self._palette_tooltip = _HoverTooltip(
            pal_hdr,
            [pal_hdr, self._pal_lbl, self.color_seg_btn],
            _palette_tooltip_text(),
        )
        self._refresh_palette_controls_state()

        # Playstyle sliders card (defaults preserve exact baseline behavior)
        style_frame = ctk.CTkFrame(controls_scroll)
        style_frame.pack(fill="x", padx=pad_x - 4, pady=(0, 4))

        style_hdr = ctk.CTkFrame(style_frame, fg_color="transparent")
        style_hdr.pack(fill="x", padx=12, pady=(8, 4))

        self._style_hdr_lbl = ctk.CTkLabel(
            style_hdr, text="", font=ctk.CTkFont(size=12, weight="bold")
        )
        self._style_hdr_lbl.pack(side="left")

        self.reset_style_btn = ctk.CTkButton(
            style_hdr,
            text="",
            width=74,
            height=22,
            font=ctk.CTkFont(size=11),
            fg_color="#263147",
            hover_color="#344361",
            command=self._reset_playstyle,
        )
        self.reset_style_btn.pack(side="right")

        self._style_specs = [
            ("density", 0.60, 1.40, 16, 1.00, "pct"),
            ("streams", 0.50, 1.50, 20, 1.00, "pct"),
            ("mobility", 0.00, 2.00, 20, 1.00, "pct"),
            ("arcs_chains", 0.00, 2.00, 20, 1.00, "pct"),
            ("walls_bombs", 0.00, 2.00, 20, 1.00, "pct"),
            ("njs_offset", -3.00, 3.00, 12, 0.00, "signed"),
        ]
        self.style_vars: dict[str, tk.DoubleVar] = {}
        self._style_name_labels: dict[str, ctk.CTkLabel] = {}
        self._style_val_labels: dict[str, ctk.CTkLabel] = {}
        self._style_sliders: list[ctk.CTkSlider] = []
        self._style_tooltips: dict[str, _HoverTooltip] = {}

        for key, vmin, vmax, steps, default_v, fmt_kind in self._style_specs:
            row = ctk.CTkFrame(style_frame, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=(0, 4))
            row.columnconfigure(0, minsize=122)
            row.columnconfigure(1, weight=1)
            row.columnconfigure(2, minsize=46)

            name_lbl = ctk.CTkLabel(
                row, text="", font=ctk.CTkFont(size=11), anchor="w"
            )
            name_lbl.grid(row=0, column=0, sticky="w", padx=(0, 6))
            self._style_name_labels[key] = name_lbl

            var = tk.DoubleVar(value=default_v)
            self.style_vars[key] = var

            val_lbl = ctk.CTkLabel(
                row,
                text=self._format_style_val(default_v, fmt_kind),
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color="#8FB3FF",
                anchor="e",
                width=44,
            )
            val_lbl.grid(row=0, column=2, sticky="e", padx=(6, 0))
            self._style_val_labels[key] = val_lbl

            slider = ctk.CTkSlider(
                row,
                from_=vmin,
                to=vmax,
                number_of_steps=steps,
                variable=var,
                height=14,
                command=lambda v, k=key, fk=fmt_kind: self._on_style_slider(k, v, fk),
            )
            slider.grid(row=0, column=1, sticky="ew")
            self._style_sliders.append(slider)

            tip_targets: list[tk.Misc] = [row, name_lbl, slider, val_lbl]
            for inner_attr in ("_label", "_canvas"):
                for holder in (name_lbl, slider, val_lbl):
                    inner = getattr(holder, inner_attr, None)
                    if isinstance(inner, tk.Misc):
                        tip_targets.append(inner)
            self._style_tooltips[key] = _HoverTooltip(row, tip_targets, "")

        ctk.CTkFrame(style_frame, height=4, fg_color="transparent").pack()

        # Embedded standalone 3D ArcViewerWidget
        self.viewer = ArcViewerWidget(
            viewer_host,
            settings_path=APP_ROOT / "arcviewer" / "user_settings.json",
            show_top_bar=True,
            show_info_panel=True,
            show_timeline=True,
        )
        self.viewer.grid(row=0, column=0, sticky="nsew")
        self._apply_language()

    def _palette_label_map(self) -> dict[str, str]:
        return {
            "left_note": tr("Left", "Лев."),
            "right_note": tr("Right", "Прав."),
            "env_left": tr("Light 1", "Свет 1"),
            "env_right": tr("Light 2", "Свет 2"),
            "obstacle": tr("Walls", "Стены"),
        }

    def _on_lang_changed(self, value: str) -> None:
        set_lang("ru" if value == "RU" else "en", persist=True)
        if _HoverTooltip._active is not None:
            _HoverTooltip._active._on_hide_now()
        self._apply_language()

    def _on_bpm_mode_changed(self, value: str) -> None:
        self._bpm_mode_key = _bpm_key_from_label(value)

    def _apply_language(self) -> None:
        dev_info = f"GPU: {self._cuda_name}" if self._has_cuda else tr("CPU (CUDA unavailable)", "CPU (CUDA недоступна)")
        self._subtitle_label.configure(text=f"Demucs + Mel/Chroma MaskGIT + RT-NJS • {dev_info}")

        # Buttons
        if len(self._batch_paths) > 1:
            self.start_btn.configure(text=tr(f"Generate Batch ({len(self._batch_paths)})", f"Создать пакет ({len(self._batch_paths)})"))
        else:
            self.start_btn.configure(text=tr("Generate Map", "Создать карту"))
        self.cancel_btn.configure(text=tr("Cancel", "Отмена"))
        self.open_btn.configure(text=tr("Open Folder", "Открыть папку"))
        self.preview_pick_btn.configure(text=tr("Preview Folder...", "Превью из папки..."))
        self.browse_dir_btn.configure(text=tr("Folder...", "Папка..."))
        self.browse_btn.configure(text=tr("Files...", "Файлы..."))
        self.out_btn.configure(text=tr("Folder...", "Папка..."))
        self.playlist_cover_btn.configure(text=tr("File...", "Файл..."))
        self.reset_style_btn.configure(text=tr("Reset", "Сбросить"))

        # Labels & checkboxes
        self._audio_hdr_lbl.configure(text=tr("Audio files (single or batch)", "Аудиофайлы (1 или пакет)"))
        self._out_hdr_lbl.configure(text=tr("Output folder", "Папка вывода"))
        self.playlist_cb.configure(text=tr("Create playlist (.bplist) for batch", "Создать плейлист (.bplist) при пакете"))
        self._pl_cov_lbl.configure(text=tr("Cover:", "Обложка:"))
        self._title_lbl.configure(text=tr("Track title", "Название трека"))
        self._artist_lbl.configure(text=tr("Artist", "Исполнитель"))
        self._mapper_lbl.configure(text=tr("Mapper:", "Автор уровня:"))
        self._diff_lbl.configure(text=tr("Difficulties:", "Сложности:"))
        self._env_lbl.configure(text=tr("Stage:", "Сцена:"))
        self._bpm_lbl.configure(text=tr("Tempo (BPM):", "Темп (BPM):"))
        self._pal_lbl.configure(text=tr("Map Colors", "Цвета карты"))
        self._style_hdr_lbl.configure(text=tr("Map Style", "Стиль карты"))

        # Placeholders
        self.audio_entry.configure(placeholder_text=tr("1 or more .mp3 / .wav / .flac...", "1 или несколько .mp3 / .wav / .flac..."))
        self.playlist_title_entry.configure(placeholder_text=tr("Playlist title (Auto)", "Название плейлиста (Авто)"))
        self.title_entry.configure(placeholder_text=tr("Auto from tags", "Авто из тегов"))
        self.artist_entry.configure(placeholder_text=tr("Auto from tags", "Авто из тегов"))
        self.manual_bpm_entry.configure(placeholder_text=tr("Manual BPM", "Ручн. BPM"))

        # Segmented buttons (preserve canonical mode key)
        self.bpm_seg_btn.configure(values=_bpm_mode_labels())
        self.bpm_mode_var.set(_bpm_label_from_key(self._bpm_mode_key))
        self.color_seg_btn.configure(values=_color_mode_labels())
        self.color_mode_var.set(_color_label_from_key(self._color_mode_key))

        # Palette swatch labels
        p_map = self._palette_label_map()
        for key, lbl in self._palette_labels.items():
            lbl.configure(text=p_map.get(key, key))

        # Playstyle slider names & tooltips
        s_names = {
            "density": tr("Note Density", "Плотность нот"),
            "streams": tr("Streams & Rolls", "Дроби и стримы"),
            "mobility": tr("Mobility / Tech", "Подвижность / тех"),
            "arcs_chains": tr("Arcs & Chains", "Арки и цепи"),
            "walls_bombs": tr("Walls & Bombs", "Стены и бомбы"),
            "njs_offset": tr("Speed (NJS)", "Скорость (NJS)"),
        }
        for key, lbl in self._style_name_labels.items():
            lbl.configure(text=s_names.get(key, key))
        tips = _style_tooltips()
        for key, tip in self._style_tooltips.items():
            tip.text = tips[key]
        self._playlist_tooltip.text = _playlist_tooltip_text()
        self._bpm_tooltip.text = _bpm_tooltip_text()
        self._palette_tooltip.text = _palette_tooltip_text()

        # Refresh batch entry text & playlist cover dropdown without losing selection
        if len(self._batch_paths) > 1:
            preview = ", ".join(p.name for p in self._batch_paths[:3])
            suffix = "..." if len(self._batch_paths) > 3 else ""
            prefix = tr(f"[Batch: {len(self._batch_paths)} files]", f"[Пакет: {len(self._batch_paths)} файлов]")
            self.audio_var.set(f"{prefix} {preview}{suffix}")
        self._update_playlist_cover_options(self._batch_paths)

        # Idle status label
        if not self._is_busy:
            if self._status_state == "ready":
                self.status_label.configure(
                    text=tr(
                        "Ready. Select a track or open a generated map in the 3D preview.",
                        "Готов. Выберите трек или откройте готовую карту в 3D-плеере справа.",
                    )
                )
            elif self._status_state == "cancelled":
                self.status_label.configure(text=tr("Generation cancelled.", "Генерация отменена."))
            elif self._status_state == "error":
                self.status_label.configure(text=tr("Generation error.", "Ошибка генерации."))

    def _autoload_latest_output(self) -> None:
        if self._closing:
            return
        out_root = APP_ROOT / "output"
        if not out_root.is_dir():
            return
        candidates = [
            p for p in out_root.iterdir()
            if p.is_dir() and ((p / "Info.dat").is_file() or (p / "info.dat").is_file())
        ]
        if not candidates:
            return
        latest = max(candidates, key=lambda p: p.stat().st_mtime)
        self._last_level_dir = latest
        self.open_btn.configure(state="normal")
        self.viewer.load_map(latest)

    def _apply_audio_selection(self, paths: list[Path]) -> None:
        valid = [p for p in paths if p.is_file()]
        self._batch_paths = valid
        self._update_playlist_cover_options(valid)
        if not valid:
            self._loaded_cover_image = None
            self.start_btn.configure(text=tr("Generate Map", "Создать карту"))
            self.title_entry.configure(state="normal")
            self.artist_entry.configure(state="normal")
            return
        if len(valid) == 1:
            p = valid[0]
            self.audio_var.set(str(p))
            self.title_entry.configure(state="normal")
            self.artist_entry.configure(state="normal")
            self.start_btn.configure(text=tr("Generate Map", "Создать карту"))
            try:
                meta = extract_metadata(p)
                self.title_var.set(meta.title)
                self.artist_var.set(meta.artist)
                self._loaded_cover_image = meta.cover_image
                if self._color_mode_key == "cover":
                    self._apply_cover_palette_preview()
            except Exception:
                self._loaded_cover_image = None
        else:
            self._loaded_cover_image = None
            preview = ", ".join(p.name for p in valid[:3])
            suffix = "..." if len(valid) > 3 else ""
            prefix = tr(f"[Batch: {len(valid)} files]", f"[Пакет: {len(valid)} файлов]")
            self.audio_var.set(f"{prefix} {preview}{suffix}")
            self.title_var.set("")
            self.artist_var.set("")
            self.title_entry.configure(state="disabled")
            self.artist_entry.configure(state="disabled")
            self.start_btn.configure(text=tr(f"Generate Batch ({len(valid)})", f"Создать пакет ({len(valid)})"))

    def _pick_audio(self) -> None:
        paths = filedialog.askopenfilenames(
            title=tr("Select one or more audio files", "Выберите один или несколько аудиофайлов"),
            filetypes=[
                (tr("Audio files", "Аудиофайлы"), "*.mp3 *.wav *.flac *.ogg *.m4a"),
                (tr("All files", "Все файлы"), "*.*"),
            ],
        )
        if not paths:
            return
        self._apply_audio_selection([Path(p) for p in paths])

    def _pick_audio_folder(self) -> None:
        dir_str = filedialog.askdirectory(title=tr("Select folder with audio files for batch", "Выберите папку с аудиофайлами для пакета"))
        if not dir_str:
            return
        exts = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
        found = sorted(
            [p for p in Path(dir_str).iterdir() if p.is_file() and p.suffix.lower() in exts],
            key=lambda p: p.name.lower(),
        )
        if not found:
            messagebox.showwarning(
                tr("No audio files", "Нет аудиофайлов"),
                tr(
                    f"No audio files (.mp3/.wav/.flac/.ogg/.m4a) found in folder:\n{dir_str}",
                    f"В папке не найдены аудиофайлы (.mp3/.wav/.flac/.ogg/.m4a):\n{dir_str}",
                ),
            )
            return
        self._apply_audio_selection(found)

    def _pick_output(self) -> None:
        dir_str = filedialog.askdirectory(title=tr("Select output folder", "Выберите папку вывода"))
        if dir_str:
            self.out_var.set(dir_str)

    def _pick_preview_folder(self) -> None:
        init_dir = self.out_var.get().strip() or str(APP_ROOT / "output")
        if not Path(init_dir).is_dir():
            init_dir = str(APP_ROOT)
        dir_str = filedialog.askdirectory(title=tr("Select Beat Saber level folder", "Выберите папку уровня Beat Saber"), initialdir=init_dir)
        if dir_str:
            p = Path(dir_str)
            self._last_level_dir = p
            self.open_btn.configure(state="normal")
            self.viewer.load_map(p)

    @staticmethod
    def _format_style_val(val: float, fmt_kind: str) -> str:
        if fmt_kind == "signed":
            return f"{round(float(val), 1):+.1f}"
        return f"{int(round(float(val) * 100))}%"

    def _on_style_slider(self, key: str, value: float, fmt_kind: str) -> None:
        lbl = self._style_val_labels.get(key)
        if lbl is not None:
            lbl.configure(text=self._format_style_val(value, fmt_kind))

    def _reset_playstyle(self) -> None:
        for key, _vmin, _vmax, _steps, default_v, fmt_kind in self._style_specs:
            self.style_vars[key].set(default_v)
            self._on_style_slider(key, default_v, fmt_kind)

    def _current_playstyle(self) -> PlaystyleSettings:
        return PlaystyleSettings(
            density=round(float(self.style_vars["density"].get()), 2),
            streams=round(float(self.style_vars["streams"].get()), 2),
            mobility=round(float(self.style_vars["mobility"].get()), 2),
            arcs_chains=round(float(self.style_vars["arcs_chains"].get()), 2),
            walls_bombs=round(float(self.style_vars["walls_bombs"].get()), 2),
            njs_offset=round(float(self.style_vars["njs_offset"].get()), 1),
        ).normalized()

    def _set_palette_fields(self, pal: LevelColorPalette) -> None:
        p = pal.normalized()
        self._updating_palette_ui = True
        try:
            for key, hex_val in (
                ("left_note", p.left_note),
                ("right_note", p.right_note),
                ("env_left", p.env_left),
                ("env_right", p.env_right),
                ("obstacle", p.obstacle),
            ):
                self.palette_vars[key].set(hex_val)
                self._palette_swatches[key].configure(fg_color=hex_val, hover_color=hex_val)
        finally:
            self._updating_palette_ui = False

    def _apply_cover_palette_preview(self) -> None:
        if self._loaded_cover_image is not None:
            pal = extract_palette_from_image(self._loaded_cover_image)
        else:
            pal = DEFAULT_PALETTE
        self._set_palette_fields(pal)

    def _refresh_palette_controls_state(self, busy: bool = False) -> None:
        is_default = (self._color_mode_key == "default")
        field_state = "disabled" if (busy or is_default) else "normal"
        for key in self.palette_vars:
            self._palette_swatches[key].configure(state=field_state)
            self._palette_entries[key].configure(state=field_state)

    def _on_color_mode_changed(self, value: str) -> None:
        self._color_mode_key = _color_key_from_label(value)
        if self._color_mode_key == "default":
            self._set_palette_fields(DEFAULT_PALETTE)
        elif self._color_mode_key == "cover":
            self._apply_cover_palette_preview()
        self._refresh_palette_controls_state(busy=False)

    def _pick_palette_color(self, key: str) -> None:
        if self._color_mode_key == "default":
            return
        cur_hex = normalize_hex(self.palette_vars[key].get(), getattr(DEFAULT_PALETTE, key))
        title_map = {
            "left_note": tr("Left cube color", "Цвет левых кубов"),
            "right_note": tr("Right cube color", "Цвет правых кубов"),
            "env_left": tr("Light 1 color", "Цвет света 1"),
            "env_right": tr("Light 2 color", "Цвет света 2"),
            "obstacle": tr("Wall color", "Цвет стен"),
        }
        chosen = colorchooser.askcolor(color=cur_hex, title=title_map.get(key, tr("Pick color", "Выберите цвет")))
        if chosen and chosen[1]:
            new_hex = normalize_hex(chosen[1], cur_hex)
            self._updating_palette_ui = True
            try:
                self.palette_vars[key].set(new_hex)
                self._palette_swatches[key].configure(fg_color=new_hex, hover_color=new_hex)
            finally:
                self._updating_palette_ui = False
            if self._color_mode_key == "cover":
                self._color_mode_key = "manual"
                self.color_mode_var.set(_color_label_from_key("manual"))

    def _on_palette_hex_typed(self, key: str) -> None:
        if self._updating_palette_ui:
            return
        raw = self.palette_vars[key].get().strip()
        if is_valid_hex(raw):
            norm = normalize_hex(raw)
            self._palette_swatches[key].configure(fg_color=norm, hover_color=norm)
            if self._color_mode_key == "cover":
                self._color_mode_key = "manual"
                self.color_mode_var.set(_color_label_from_key("manual"))

    def _on_palette_hex_commit(self, key: str) -> None:
        if self._updating_palette_ui:
            return
        raw = self.palette_vars[key].get().strip()
        fallback = getattr(DEFAULT_PALETTE, key)
        norm = normalize_hex(raw, fallback)
        self._updating_palette_ui = True
        try:
            self.palette_vars[key].set(norm)
            self._palette_swatches[key].configure(fg_color=norm, hover_color=norm)
        finally:
            self._updating_palette_ui = False

    def _current_manual_palette(self) -> Optional[LevelColorPalette]:
        vals = {}
        p_map = self._palette_label_map()
        for key, _def in self._palette_specs:
            raw = self.palette_vars[key].get().strip()
            if not is_valid_hex(raw):
                title = p_map.get(key, key)
                messagebox.showwarning(
                    tr("Invalid HEX color", "Неверный HEX-цвет"),
                    tr(
                        f"Field '{title}' must be a HEX color like #RRGGBB (e.g. #FF3050).",
                        f"Поле «{title}» должно содержать цвет в формате #RRGGBB (например #FF3050).",
                    ),
                )
                return None
            vals[key] = normalize_hex(raw)
        return LevelColorPalette(**vals)

    def _update_playlist_cover_options(self, batch_paths: list[Path]) -> None:
        self._playlist_cover_track_map.clear()
        auto_lbl = tr("1st track (auto)", "С 1-го трека (авто)")
        opts = [auto_lbl]
        selected_label: Optional[str] = None
        if len(batch_paths) >= 2:
            for idx, p in enumerate(batch_paths):
                stem = p.stem.replace("_", " ").strip() or p.name
                short = (stem[:22] + "...") if len(stem) > 25 else stem
                label = f"{idx + 1}. {short}"
                while label in self._playlist_cover_track_map:
                    label += " "
                self._playlist_cover_track_map[label] = p
                opts.append(label)
                if self._playlist_cover_audio_path is not None and p == self._playlist_cover_audio_path:
                    selected_label = label

        if self._playlist_cover_path is not None:
            name = self._playlist_cover_path.name
            short = (name[:18] + "...") if len(name) > 21 else name
            file_lbl = tr(f"File: {short}", f"Файл: {short}")
            if file_lbl not in opts:
                opts.append(file_lbl)
            self.playlist_cover_menu.configure(values=opts)
            self.playlist_cover_source_var.set(file_lbl)
            return

        self.playlist_cover_menu.configure(values=opts)
        if selected_label is not None:
            self.playlist_cover_source_var.set(selected_label)
        else:
            self.playlist_cover_source_var.set(auto_lbl)
            self._playlist_cover_audio_path = None

    def _on_playlist_cover_source_changed(self, value: str) -> None:
        if value.startswith("File: ") or value.startswith("Файл: "):
            return
        self._playlist_cover_path = None
        self._playlist_cover_audio_path = self._playlist_cover_track_map.get(value)
        self._update_playlist_cover_options(self._batch_paths)

    def _pick_playlist_cover(self) -> None:
        path_str = filedialog.askopenfilename(
            title=tr("Select playlist cover image", "Выберите изображение обложки плейлиста"),
            filetypes=[
                (tr("Images", "Изображения"), "*.jpg *.jpeg *.png *.webp"),
                (tr("All files", "Все файлы"), "*.*"),
            ],
        )
        if not path_str:
            return
        self._playlist_cover_path = Path(path_str)
        self._playlist_cover_audio_path = None
        self._update_playlist_cover_options(self._batch_paths)
        self._refresh_playlist_controls_state()

    def _refresh_playlist_controls_state(self, busy: bool = False) -> None:
        enabled = bool(self.playlist_var.get()) and not busy
        st = "normal" if enabled else "disabled"
        self.playlist_title_entry.configure(state=st)
        self.playlist_cover_menu.configure(state=st)
        self.playlist_cover_btn.configure(state=st)

    def _set_busy(self, busy: bool) -> None:
        self._is_busy = busy
        state = "disabled" if busy else "normal"
        self.browse_btn.configure(state=state)
        self.browse_dir_btn.configure(state=state)
        self.out_btn.configure(state=state)
        self.start_btn.configure(state=state)
        self.reset_style_btn.configure(state=state)
        self.bpm_seg_btn.configure(state=state)
        self.manual_bpm_entry.configure(state=state)
        self.color_seg_btn.configure(state=state)
        self.playlist_cb.configure(state=state)
        self._refresh_playlist_controls_state(busy=busy)
        self._refresh_palette_controls_state(busy=busy)
        for sld in self._style_sliders:
            sld.configure(state=state)
        if not busy and len(self._batch_paths) <= 1:
            self.title_entry.configure(state="normal")
            self.artist_entry.configure(state="normal")
        else:
            self.title_entry.configure(state="disabled")
            self.artist_entry.configure(state="disabled")
        self.cancel_btn.configure(state="normal" if busy else "disabled")

    def _resolve_audio_queue(self) -> list[Path]:
        audio_str = self.audio_var.get().strip()
        if len(self._batch_paths) > 1 and (audio_str.startswith("[Пакет:") or audio_str.startswith("[Batch:")):
            return [p for p in self._batch_paths if p.is_file()]
        if ";" in audio_str:
            parts = [Path(s.strip().strip('"')) for s in audio_str.split(";") if s.strip()]
            valid = [p for p in parts if p.is_file()]
            if valid:
                return valid
        if audio_str:
            p = Path(audio_str.strip('"'))
            if p.is_file():
                return [p]
        return []

    def _start_generation(self) -> None:
        audio_str = self.audio_var.get().strip()
        if not audio_str:
            messagebox.showwarning(
                tr("No file", "Нет файла"),
                tr("Select an audio file (or batch) .mp3 / .wav / .flac.", "Выберите аудиофайл (или пакет файлов) .mp3 / .wav / .flac."),
            )
            return
        queue = self._resolve_audio_queue()
        if not queue:
            messagebox.showerror(
                tr("Error", "Ошибка"),
                tr(f"File(s) not found:\n{audio_str}", f"Файл(ы) не найдены:\n{audio_str}"),
            )
            return

        selected_diffs = tuple(name for name, var in self.diff_vars.items() if var.get())
        if not selected_diffs:
            messagebox.showwarning(
                tr("No difficulties", "Нет сложностей"),
                tr("Select at least one difficulty.", "Выберите хотя бы одну сложность."),
            )
            return

        self.viewer.pause()
        out_dir = Path(self.out_var.get().strip() or str(APP_ROOT / "output"))
        mapper_val = self.mapper_var.get().strip() or "BSLG"
        env_val = self.env_var.get()
        zip_val = self.zip_var.get()
        style_val = self._current_playstyle()
        bpm_mode_val = self._bpm_mode_key
        raw_mbpm = self.manual_bpm_var.get().strip().replace(",", ".")
        manual_bpm_val: Optional[float] = None
        if raw_mbpm:
            try:
                parsed_bpm = float(raw_mbpm)
                if not (40.0 <= parsed_bpm <= 300.0):
                    raise ValueError
                manual_bpm_val = parsed_bpm
            except ValueError:
                messagebox.showwarning(
                    tr("Invalid BPM", "Неверный BPM"),
                    tr(
                        "Enter manual BPM as a number between 40 and 300 (or leave empty for Auto).",
                        "Укажите ручной BPM числом от 40 до 300 (или очистите поле для Авто).",
                    ),
                )
                return
        color_mode_val = self._color_mode_key
        manual_palette_val: Optional[LevelColorPalette] = None
        if color_mode_val == "manual":
            manual_palette_val = self._current_manual_palette()
            if manual_palette_val is None:
                return
        is_batch = len(queue) > 1
        make_playlist_val = bool(self.playlist_var.get()) and is_batch
        playlist_title_val = self.playlist_title_var.get().strip()
        playlist_cover_val = self._playlist_cover_path
        playlist_cover_audio_val = self._playlist_cover_audio_path
        title_override = None if is_batch else (self.title_var.get().strip() or None)
        artist_override = None if is_batch else (self.artist_var.get().strip() or None)

        self._cancel_event = threading.Event()
        self._last_level_dir = None
        self._status_state = "custom"
        self.open_btn.configure(state="disabled")
        self.result_label.configure(text="")
        self.progress_bar.set(0.0)
        self.progress_pct_label.configure(text="0%")
        self._set_busy(True)

        def _worker() -> None:
            total = len(queue)
            completed: list[GenerationStats] = []
            completed_by_audio: dict[Path, Path] = {}
            failed: list[tuple[str, str]] = []
            try:
                for idx, audio_path in enumerate(queue):
                    if self._cancel_event and self._cancel_event.is_set():
                        raise InterruptedError(tr("Generation cancelled by user.", "Генерация отменена пользователем."))
                    options = GenerationOptions(
                        audio_path=audio_path,
                        output_dir=out_dir,
                        title=title_override,
                        artist=artist_override,
                        mapper_name=mapper_val,
                        difficulties=selected_diffs,
                        environment=env_val,
                        make_zip=zip_val,
                        style=style_val,
                        bpm_mode=bpm_mode_val,
                        manual_bpm=manual_bpm_val,
                        color_mode=color_mode_val,
                        custom_palette=manual_palette_val,
                    )

                    def _prog(p: float, msg: str, i_cur: int = idx, name_cur: str = audio_path.name) -> None:
                        if total > 1:
                            overall = (i_cur + max(0.0, min(1.0, p))) / float(total)
                            full_msg = f"[{i_cur + 1}/{total}] {name_cur}: {msg}"
                        else:
                            overall = p
                            full_msg = msg
                        self.after(0, self._on_progress, overall, full_msg)

                    try:
                        st = generate_beat_saber_map(
                            options,
                            progress_cb=_prog,
                            cancel_event=self._cancel_event,
                        )
                        completed.append(st)
                        completed_by_audio[audio_path] = st.level_dir
                        if total > 1:
                            self.after(0, self._on_batch_item_done, idx + 1, total, st, len(failed))
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        if total == 1:
                            raise
                        failed.append((audio_path.name, str(exc)))

                playlist_path: Optional[Path] = None
                if is_batch and make_playlist_val and completed:
                    eff_pl_title = playlist_title_val
                    if not eff_pl_title:
                        parents = {p.parent for p in queue}
                        if len(parents) == 1:
                            p_name = queue[0].parent.name
                            if p_name and p_name.lower() not in ("downloads", "music", "desktop"):
                                eff_pl_title = p_name
                        if not eff_pl_title:
                            eff_pl_title = f"BSLG Pack ({len(completed)})"
                    pl_entries = [
                        (st.level_dir, st.song_title or st.level_dir.name, st.mapper_name or mapper_val)
                        for st in completed
                    ]
                    pref_cover_dir = completed_by_audio.get(playlist_cover_audio_val) if playlist_cover_audio_val is not None else None
                    playlist_path = export_bplist(
                        out_dir=out_dir,
                        title=eff_pl_title,
                        author=mapper_val,
                        level_entries=pl_entries,
                        custom_cover_path=playlist_cover_val,
                        preferred_cover_dir=pref_cover_dir,
                    )

                if total == 1 and completed:
                    self.after(0, self._on_success, completed[0])
                else:
                    self.after(0, self._on_batch_done, completed, failed, total, playlist_path)
            except InterruptedError:
                self.after(0, self._on_cancelled)
            except Exception as exc:
                self.after(0, self._on_error, str(exc))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _cancel_generation(self) -> None:
        if self._cancel_event:
            self._cancel_event.set()
            self.status_label.configure(text=tr("Cancelling...", "Отмена..."))
            self.cancel_btn.configure(state="disabled")

    def _on_progress(self, value: float, msg: str) -> None:
        clamped = max(0.0, min(1.0, float(value)))
        self.progress_bar.set(clamped)
        self.progress_pct_label.configure(text=f"{int(round(clamped * 100))}%")
        self.status_label.configure(text=msg)

    def _on_success(self, stats: GenerationStats) -> None:
        self._set_busy(False)
        self._status_state = "custom"
        self.progress_bar.set(1.0)
        self.progress_pct_label.configure(text="100%")
        self.status_label.configure(
            text=tr(
                f"Done! Folder: {stats.level_dir.name} (loaded in 3D preview)",
                f"Готово! Папка: {stats.level_dir.name} (загружено в 3D-превью)",
            )
        )
        self._last_level_dir = stats.level_dir
        self.open_btn.configure(state="normal")

        dur_lbl = tr("Duration", "Длительность")
        lines = [f"BPM: {stats.bpm}  |  {dur_lbl}: {int(stats.duration_sec // 60)}:{int(stats.duration_sec % 60):02d}"]
        for diff, st in stats.per_difficulty.items():
            lines.append(
                tr(
                    f"• {diff}: {st['notes']} notes, {st['arcs']} arcs, {st['chains']} chains, "
                    f"{st['walls']} walls, {st['bombs']} bombs, {st['lights']} light events",
                    f"• {diff}: {st['notes']} нот, {st['arcs']} арок, {st['chains']} цепей, "
                    f"{st['walls']} стен, {st['bombs']} бомб, {st['lights']} свет. событий",
                )
            )
        if stats.zip_path:
            lines.append(f"ZIP: {stats.zip_path.name}")
        self.result_label.configure(text="\n".join(lines))

        # Auto-load newly generated map into embedded ArcViewer 3D preview
        self.viewer.load_map(stats.level_dir)

    def _on_batch_item_done(self, done_idx: int, total: int, stats: GenerationStats, fail_cnt: int) -> None:
        self._last_level_dir = stats.level_dir
        self.open_btn.configure(state="normal")
        err_part = tr(f" | Errors: {fail_cnt}", f" | Ошибок: {fail_cnt}") if fail_cnt else ""
        self.result_label.configure(
            text=tr(
                f"Batch: processed {done_idx}/{total}{err_part}\nLatest ready: {stats.level_dir.name} ({stats.bpm} BPM)",
                f"Пакет: обработано {done_idx}/{total}{err_part}\nПоследний готовый: {stats.level_dir.name} ({stats.bpm} BPM)",
            )
        )

    def _on_batch_done(
        self,
        completed: list[GenerationStats],
        failed: list[tuple[str, str]],
        total: int,
        playlist_path: Optional[Path] = None,
    ) -> None:
        self._set_busy(False)
        self._status_state = "custom"
        final_p = 1.0 if completed else 0.0
        self.progress_bar.set(final_p)
        self.progress_pct_label.configure(text=f"{int(round(final_p * 100))}%")
        ok_cnt = len(completed)
        fail_cnt = len(failed)
        self.status_label.configure(
            text=tr(
                f"Batch finished: {ok_cnt}/{total} levels created" + (f" (errors: {fail_cnt})" if fail_cnt else ""),
                f"Пакет завершён: {ok_cnt}/{total} уровней создано" + (f" (ошибок: {fail_cnt})" if fail_cnt else ""),
            )
        )
        lines = [tr(f"Batch created: {ok_cnt} of {total} tracks", f"Пакетно создано: {ok_cnt} из {total} треков")]
        if playlist_path is not None:
            lines.append(tr(f"Playlist: {playlist_path.name}", f"Плейлист: {playlist_path.name}"))
        for st in completed[-3:]:
            tot_n = sum(v.get("notes", 0) for v in st.per_difficulty.values())
            lines.append(tr(f"• {st.level_dir.name} ({st.bpm} BPM, {tot_n} notes)", f"• {st.level_dir.name} ({st.bpm} BPM, {tot_n} нот)"))
        if len(completed) > 3:
            lines.insert(
                1,
                tr(
                    f"... and {len(completed) - 3} more level(s) in output folder",
                    f"... и ещё {len(completed) - 3} уровн(ей) в папке вывода",
                ),
            )
        if failed:
            lines.append(tr("Errors:", "Ошибки:"))
            for fname, err in failed[:3]:
                lines.append(f"× {fname}: {err}")
        self.result_label.configure(text="\n".join(lines))
        if completed:
            last_st = completed[-1]
            self._last_level_dir = last_st.level_dir
            self.open_btn.configure(state="normal")
            self.viewer.load_map(last_st.level_dir)
        elif failed:
            messagebox.showerror(
                tr("Batch error", "Ошибка пакета"),
                tr(
                    f"Failed to process any file:\n{failed[0][0]}: {failed[0][1]}",
                    f"Не удалось обработать ни один файл:\n{failed[0][0]}: {failed[0][1]}",
                ),
            )

    def _on_cancelled(self) -> None:
        self._set_busy(False)
        self._status_state = "cancelled"
        self.progress_bar.set(0.0)
        self.progress_pct_label.configure(text="0%")
        self.status_label.configure(text=tr("Generation cancelled.", "Генерация отменена."))

    def _on_error(self, err: str) -> None:
        self._set_busy(False)
        self._status_state = "error"
        self.progress_bar.set(0.0)
        self.progress_pct_label.configure(text="0%")
        self.status_label.configure(text=tr("Generation error.", "Ошибка генерации."))
        messagebox.showerror(tr("Error", "Ошибка"), err)

    def _open_last_folder(self) -> None:
        if self._last_level_dir and self._last_level_dir.is_dir():
            os.startfile(str(self._last_level_dir))

    def _on_close(self) -> None:
        self.destroy()

    def destroy(self) -> None:
        self._closing = True
        if hasattr(self, "viewer"):
            try:
                self.viewer.destroy()
            except Exception:
                pass
        super().destroy()


if __name__ == "__main__":
    try:
        app = BeatSaberGenApp()
        app.mainloop()
    except Exception:
        try:
            log_p = APP_ROOT / "bslg_error.log"
            log_p.write_text(traceback.format_exc(), encoding="utf-8")
            messagebox.showerror("BSLG Standalone", f"Startup error. See log:\n{log_p}")
        except Exception:
            pass
        raise
