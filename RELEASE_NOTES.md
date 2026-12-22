# BSLG Standalone v1.0.0

First public release of **BSLG Standalone** — an offline **Beat Saber (v3.0.0)** map generator with neural choreography, batch `.bplist` playlist export, custom cover-extracted color palettes, and an embedded 3D `ArcViewer` preview (OpenGL 60 FPS).

## Included Files
- **Source code**: `app.py`, `beatsaber_gen/`, `arcviewer/`, `assets/`, `setup.bat`, `run.bat`, `requirements.txt`.
- **Binary release archive**: `BSLG-Standalone-Assets-v1.0.0.zip` (~208 MB unpacked, ~158 MB zipped):
  - `models/955717e8-8726e21a.th` — Demucs (`htdemucs`) weights
  - `models/htdemucs.yaml`
  - `models/rhythm_gru.pt` — 30-channel rhythm & v3 effects predictor
  - `models/next_note.pt` — 66-channel MaskGIT `MultiHandFlowTransformer`
  - `models/phrase_bank.pkl.gz` — human pattern phrase bank
  - `bin/ffmpeg.exe`
- **Checksum**: `SHA256SUMS.txt` (`98BBA4E1AE36F1A0CCA6FAB53E3A5DA76AE639052DB40338158138A7EA52865E`).

*(The ~5 GB portable `runtime/` folder with PyTorch CUDA is excluded from the repo and release archive — run `setup.bat` to install dependencies into `.venv`.)*

## Highlights
- **Hard / Expert / ExpertPlus** (Standard), floating tempo (`bpmEvents`), and tempo overrides (`Auto` / `×2` / `÷2` / manual BPM).
- Expressive choreography: `1/16` streams, triplets, `1/6` fills, short `1/32` bursts across drums and other instruments (up to 9 notes at `<= 112 BPM`), natural center-weaving hand flow calibrated on real custom maps, arcs, chains, same-color stacks, `angleOffset` tilts, flash walls, and lean walls (no crouch walls).
- Custom color palettes extracted directly from cover art (no artificial clamping or hue shifts) or set manually in HEX — with accurate dark/black cube rendering in `ArcViewer`.
- Batch processing and `.bplist` playlist generation with exact Beat Saber SHA-1 hashing and single-track cover selection.
- Detailed per-stage progress bar and 3D preview with audio, hitsounds, and keyboard controls (`Space`, `←`, `→`).
- Built-in **EN / RU** language toggle in the header (defaults to English, persists across restarts, updates UI and live generation statuses).

## Quick Start
1. Clone this repository (or download the source archive) and extract `BSLG-Standalone-Assets-v1.0.0.zip` into the project root.
2. Run `setup.bat` (requires Python 3.11+ in `PATH`).
3. Run `run.bat`.
