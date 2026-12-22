# ArcViewer Standalone Widget (CustomTkinter)

Fully offline 3D Beat Saber map preview widget for `customtkinter` applications. All online features (BeatSaver, BeatLeader/ScoreSaber API, web streaming, avatar downloads, update checks, and external links) have been removed. Assets and settings live strictly inside `arcviewer/`.

## Quick Start (Embed in Your App)

Copy the `arcviewer` folder into your project and import `ArcViewerWidget`:

```python
import customtkinter as ctk
from arcviewer import ArcViewerWidget

app = ctk.CTk()
app.geometry("1280x760")

viewer = ArcViewerWidget(app)
viewer.pack(fill="both", expand=True)

# Programmatically load a local map folder or .zip archive
viewer.load_map("path/to/map_or_zip")

app.mainloop()
```

## Run Standalone

```bash
python -m arcviewer
# or open a map immediately:
python -m arcviewer "path/to/map_folder_or_zip"
```

## `ArcViewerWidget` API

- `ArcViewerWidget(master, settings_path=..., show_top_bar=True, show_info_panel=True, show_timeline=True, on_map_loaded=..., on_difficulty_changed=..., on_time_changed=...)`
  - Pass `settings_path=None` to skip creating `user_settings.json`.
- `load_map(path)` / `load_map_sync(path)` — loads a map folder or `.zip` archive (V2, V3, V4).
- `select_difficulty(difficulty)` / `select_difficulty_by_name(characteristic, rank)`
- `play()` / `pause()` / `toggle_play()` / `seek(seconds)` / `seek_beat(beat)` / `set_speed(speed)`
- `set_freecam(enabled)` / `reset_camera()`
