"""Standalone launcher for ArcViewerWidget: `py -m arcviewer [map_folder_or_zip]`."""

from __future__ import annotations

import sys
import customtkinter as ctk

from .widget import ArcViewerWidget


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    root = ctk.CTk()
    root.title("ArcViewer Standalone")
    root.geometry("1280x760")
    root.minsize(840, 520)

    viewer = ArcViewerWidget(root)
    viewer.pack(fill="both", expand=True)

    if len(args) >= 1:
        viewer.load_map_sync(args[0])

    def on_close():
        viewer.destroy()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
