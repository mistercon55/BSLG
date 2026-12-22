# ArcViewer Standalone Widget (CustomTkinter)

Полностью автономный оффлайн-виджет 3D-просмотра карт Beat Saber для проектов на `customtkinter`. Все онлайн-функции (BeatSaver, BeatLeader/ScoreSaber API, веб-стриминг реплеев, загрузка аватаров, проверка обновлений, внешние ссылки) удалены. Все ресурсы и настройки хранятся строго внутри папки `arcviewer/`.

## Быстрый старт (импорт в свой проект)

Скопируйте папку `arcviewer` в ваш проект и импортируйте `ArcViewerWidget`:

```python
import customtkinter as ctk
from arcviewer import ArcViewerWidget

app = ctk.CTk()
app.geometry("1280x760")

viewer = ArcViewerWidget(app)
viewer.pack(fill="both", expand=True)

# Программная загрузка локальной папки карты или .zip-архива
viewer.load_map("path/to/map_or_zip")

# Опционально: загрузка локального .bsor реплея
# viewer.load_replay("path/to/replay.bsor")

app.mainloop()
```

## Запуск как отдельное приложение

```bash
py -m arcviewer
# или сразу с картой:
py -m arcviewer "path/to/map_folder_or_zip"
```

## Параметры и методы `ArcViewerWidget`

- `ArcViewerWidget(master, settings_path=..., show_top_bar=True, show_info_panel=True, show_timeline=True, on_map_loaded=..., on_difficulty_changed=..., on_time_changed=...)`
  - Передайте `settings_path=None`, чтобы не создавать файл `user_settings.json`.
- `load_map(path)` / `load_map_sync(path)` — загрузка папки или `.zip` карты (поддерживаются V2, V3, V4).
- `load_replay(path)` / `clear_replay()` — локальный просмотр `.bsor` реплея.
- `select_difficulty(difficulty)` / `select_difficulty_by_name(characteristic, rank)`
- `play()` / `pause()` / `toggle_play()` / `seek(seconds)` / `seek_beat(beat)` / `set_speed(speed)`
- `set_freecam(enabled)` / `reset_camera()`
