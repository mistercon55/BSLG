# BSLG Standalone — Beat Saber v3 Map Generator

Offline **Beat Saber (v3.0.0)** map generator for `.mp3`, `.wav`, `.flac`, and `.ogg` audio files, featuring neural choreography, batch playlist export (`.bplist`), cover-based custom colors, and an embedded 60 FPS OpenGL 3D `ArcViewer` preview with synchronized audio.

## Key Features

- **Offline Stem Separation & Neural Models (GPU CUDA / CPU)**:
  - Local `htdemucs` (4 stems: drums, bass, vocals, other/melody).
  - `RhythmTransformerGRU` (30 stem/acoustic feature channels) for beat placement, doubles, arcs, chains, and bombs.
  - Bidirectional MaskGIT `MultiHandFlowTransformer` (66 channels: Demucs + Mel + Chroma) paired with a human phrase bank (`phrase_bank.pkl.gz`).
- **Musical Choreography**:
  - Supports **Hard**, **Expert**, and **ExpertPlus** (Standard), floating tempo (`bpmEvents`), and manual BPM controls (`Auto` / `×2` / `÷2` / custom BPM).
  - `1/16` streams, triplets (`1/3`), fast `1/6` drum fills, and short `1/32` bursts/rolls across drums and other instruments.
  - Natural left/right hand lane weaving calibrated against real custom maps (avoiding rigid left/right camping).
  - v3 arcs, chains, same-color stacks, `angleOffset` tilts, side/flash walls, and lean walls (no crouch/duck walls).
  - Playstyle sliders: note density, streams/rolls, mobility/crossovers, arcs & chains, walls & bombs, and `NJS` offset.
- **Custom Color Palettes (SongCore / v3 `_customData`)**:
  - Modes: **Default**, **From Cover** (raw extracted colors without artificial hue shifts or brightness clamping), and **Manual** (HEX input + color picker).
- **Batch Processing & `.bplist` Playlists**:
  - Generate multiple songs in one run with a detailed per-stage progress bar.
  - Automatically export a `.bplist` playlist with exact Beat Saber SHA-1 hashing and single-track cover selection (from any track in the batch or an external image file).
- **Embedded 3D Preview (`ArcViewer`)**:
  - Hardware-accelerated ModernGL renderer (60 FPS) with floor reflections, lasers, rings, HDR bloom, synchronized audio & hitsounds, and keyboard controls (`Space` to play/pause, `←` / `→` to seek).

## Installation

### Option 1 — Portable Standalone (Windows x64, Recommended)

No Python setup required — everything is bundled (portable Python, PyTorch with CUDA/CPU support, all neural models, FFmpeg, and the zero-console `BSLG.exe` launcher).

1. Download **`BSLG-Standalone-v1.0.0-win64.7z`** (~1.43 GiB) from **[GitHub Releases](https://github.com/mistercon55/BSLG/releases/tag/v1.0.0)**.
2. Extract it with [7-Zip](https://www.7-zip.org/) to any folder.
3. Launch **`BSLG.exe`**.

*(Optional: verify integrity against `SHA256SUMS-standalone.txt`.)*

### Option 2 — From Source

1. Clone this repository (or download the source archive).
2. Download `BSLG-Standalone-Assets-v1.0.0.zip` (~158 MiB) from **[GitHub Releases](https://github.com/mistercon55/BSLG/releases/tag/v1.0.0)** and extract it into the project root so you have:
   - `models/955717e8-8726e21a.th` (Demucs weights)
   - `models/htdemucs.yaml`
   - `models/rhythm_gru.pt`
   - `models/next_note.pt`
   - `models/phrase_bank.pkl.gz`
   - `bin/ffmpeg.exe`
3. Install Python dependencies:
   - Run **`setup.bat`** (requires Python 3.11+ in `PATH`; creates `.venv` and installs `requirements.txt`), **or** place a portable Python + PyTorch CUDA environment inside `runtime/`.
4. Launch **`run.bat`**.

## Controls

- **`EN / RU` toggle** (top-left header) — switches the entire GUI and generation status messages live between English and Russian (persisted to `ui_settings.json`).
- **`Space`** — play / pause in the 3D preview.
- **`←` / `→`** — seek backward / forward.
- **BPM Mode** — `Auto`, `×2`, `÷2`, or enter a custom BPM value.
- **Mapper Name** — editable in the UI (defaults to `BSLG`).

## Training Models on Your Own Map Library

The training pipeline supports sharded streaming dataset extraction with resume (`--resume`) and GPU mixed-precision (AMP) training:

```bat
runtime\python.exe -s -m beatsaber_gen.dataset_builder ^
  --levels-dir "C:\path\to\CustomLevels" ^
  --cache-dir "_train_cache" ^
  --use-demucs ^
  --max-demucs-songs 3000 ^
  --epochs 14 ^
  --next-epochs 14 ^
  --batch-size 256 ^
  --workers 16
```

Trained weights are saved to `models/rhythm_gru.pt` and `models/next_note.pt`.

## Third-Party Components

- **Demucs (`htdemucs`)** — Meta Research (MIT)
- **PyTorch** — BSD-3-Clause
- **FFmpeg** — LGPL/GPL (distributed separately in release assets)
- **CustomTkinter** — MIT
- **ArcViewer** (local offline preview widget adaptation)

## License

[MIT](LICENSE)
