# BSLG Standalone v1.0.0

First public release of **BSLG Standalone** — an offline **Beat Saber (v3.0.0)** map generator with neural choreography, batch `.bplist` playlist export, custom cover-extracted color palettes, and an embedded 3D `ArcViewer` preview (OpenGL 60 FPS).

## Downloads

### Option 1 — Portable Standalone (Windows x64, Recommended)
- **`BSLG-Standalone-v1.0.0-win64.7z`** (1,530,149,906 bytes / ~1.43 GiB, unpacked ~4.1 GiB):
  - Ready-to-run offline package with native zero-console `BSLG.exe` launcher.
  - Bundles the portable Python `runtime/` (PyTorch CUDA + CPU, ModernGL, CustomTkinter, Demucs, etc.), all neural models, phrase bank, and `bin/ffmpeg.exe`.
  - No installation required — extract with 7-Zip and run `BSLG.exe`.
- **Checksum**: `SHA256SUMS-standalone.txt` (`C1055E5CB95BE30F26E59040AA5E4000C61CD8396B75C439517A8F440F28ECDA`).

### Option 2 — Source + Assets Only
- **Source code**: `app.py`, `beatsaber_gen/`, `arcviewer/`, `assets/`, `setup.bat`, `run.bat`, `requirements.txt`.
- **`BSLG-Standalone-Assets-v1.0.0.zip`** (165,733,248 bytes / ~158 MiB, unpacked ~208 MB):
  - `models/955717e8-8726e21a.th` — Demucs (`htdemucs`) weights
  - `models/htdemucs.yaml`
  - `models/rhythm_gru.pt` — 30-channel rhythm & v3 effects predictor
  - `models/next_note.pt` — 66-channel MaskGIT `MultiHandFlowTransformer`
  - `models/phrase_bank.pkl.gz` — human pattern phrase bank
  - `bin/ffmpeg.exe`
- **Checksum**: `SHA256SUMS.txt` (`98BBA4E1AE36F1A0CCA6FAB53E3A5DA76AE639052DB40338158138A7EA52865E`).

## Highlights
- **Hard / Expert / ExpertPlus** (Standard), floating tempo (`bpmEvents`), and tempo overrides (`Auto` / `×2` / `÷2` / manual BPM).
- Expressive choreography: `1/16` streams, triplets, `1/6` fills, short `1/32` bursts across drums and other instruments (up to 9 notes at `<= 112 BPM`), natural center-weaving hand flow calibrated on real custom maps, arcs, chains, same-color stacks, `angleOffset` tilts, flash walls, and lean walls (no crouch walls).
- Custom color palettes extracted directly from cover art (no artificial clamping or hue shifts) or set manually in HEX — with accurate dark/black cube rendering in `ArcViewer`.
- Batch processing and `.bplist` playlist generation with exact Beat Saber SHA-1 hashing and single-track cover selection.
- Detailed per-stage progress bar and 3D preview with audio, hitsounds, and keyboard controls (`Space`, `←`, `→`).
- Built-in **EN / RU** language toggle in the header (defaults to English, persists across restarts, updates UI and live generation statuses).
- Safe console-less startup via `pythonw.exe` (`BSLG.exe`), logging any unexpected startup error to `bslg_error.log`.

## Quick Start
- **Standalone:** Extract `BSLG-Standalone-v1.0.0-win64.7z` with 7-Zip and run `BSLG.exe`.
- **From Source:** Clone the repo, extract `BSLG-Standalone-Assets-v1.0.0.zip` into the project root, run `setup.bat` (Python 3.11+ in `PATH`), and launch `run.bat`.
