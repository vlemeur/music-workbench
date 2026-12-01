# 🎵 Music Workbench

[![CI](https://github.com/vlemeur/music-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/vlemeur/music-workbench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> A comprehensive music production toolkit powered by [demucs-infer](https://github.com/openmirlab/demucs-infer), written in Python with a Streamlit interface.

Music Workbench is a local web app for musicians, producers, and learners: upload a track, split it into stems, detect its chord progression, and practice harmony live on your MIDI keyboard.

Repository name: `music-workbench`

<!-- TODO: screenshot des 3 onglets -->

---

## 🚀 Quickstart

```bash
just setup   # uv sync --locked + prek hooks
just run     # launch the Streamlit app, then open http://localhost:8501
```

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just). Python 3.14 is installed automatically by `uv sync`.

### Detailed setup

#### 1. Clone the repository

```bash
git clone git@github.com:vlemeur/music-workbench.git
cd music-workbench
```

#### 2. Set up the environment

```bash
uv venv
source .venv/bin/activate
uv sync --locked
```

This project uses `demucs-infer` as the maintained inference backend for stem
separation. The app uses its in-process Python API and writes WAV stems with
`soundfile`.

`uv sync` also installs the Python dependencies needed by the optional
`ChordMini` chord-recognition backends. The first time you run one of those
backends from the app or CLI, Music Workbench will auto-download the ChordMini
repository into `.cache/chordmini/` unless you point `CHORDMINI_DIR` to an
existing local checkout.


#### 3. (Optional) Enable prek hooks

```bash
uv run prek install
```

#### 4. Quality checks

This project uses [Just](https://github.com/casey/just) as a modern alternative to Make.
Run the common quality commands with:

```bash
just format
just lint
just check
```

To install Just:
- **macOS**: `brew install just`
- **Linux**: `cargo install just` (requires Rust)
- **Other**: See [Just installation guide](https://github.com/casey/just#installation).

---

## 🛠️ Technical highlights

* **In-process Demucs inference** — stem separation runs through the `demucs-infer` Python API inside the app's own environment (no CLI subprocess, no torchcodec save path); stems are written as WAV with `soundfile`.
* **Multi-model selection** — switch between Demucs-family models (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`) from the UI or CLI; the 6-source model adds guitar and piano stems.
* **Automatic mp3 → wav conversion** — any non-WAV upload is decoded once to float32 WAV and reused on subsequent runs.
* **Auto-downloaded ChordMini backends** — the ChordMini repository and checkpoints are fetched into `.cache/chordmini/` on first use (configurable via `CHORDMINI_DIR` / `CHORDMINI_AUTO_DOWNLOAD`), alongside the local Madmom deep-chroma baseline.
* **Real-time MIDI chord detection** — a background listener tracks pressed notes on your keyboard and identifies the chord (with alternatives and confidence) live, plus a guided ii-V-I trainer with staff notation.

---

## 📦 Features

### 🎚️ Stem Separation
* 🔹 Upload `.wav` or `.mp3` audio files
* 🔹 Automatic stem separation using Demucs-compatible inference (vocals, drums, bass, other, guitar, piano)
* 🔹 Download individual stems or all stems as a ZIP
* 🔹 Support for multiple Demucs-family models (htdemucs, htdemucs_ft, htdemucs_6s)

### 🎼 Chord Detection
* 🔹 Detect chords from audio stems using Madmom's deep learning pipeline
* 🔹 Visualize chord progressions with interactive waveform plots
* 🔹 Preview and play back specific sections of audio
* 🔹 Export chord annotations as .lab files

### 🎹 Live Harmony (NEW!)
* 🔹 Connect your MIDI keyboard and detect chords in real-time
* 🔹 See the notes you're playing and the detected chord
* 🔹 Create and save chord sequences for practice
* 🔹 Support for all standard chord types (maj, min, 7ths, suspended, diminished, augmented)

---

## 🎚️ Usage

### Run the Streamlit application

Launch the web interface locally:

```bash
uv run streamlit run src/music_workbench/ui/app.py
```

Then open your browser at:

```
http://localhost:8501
```

Music Workbench exposes three main workflows:

### 🎚️ Stem Separation Tab
* Upload an audio file (`.wav` or `.mp3`)
* Run stem separation with your choice of model
* Preview and download the resulting stems (vocals, drums, bass, other, etc.)

### 🎼 Chord Detection Tab
* Select a separated stem (typically "other" for harmonic content)
* Run chord detection to identify the chord progression
* Visualize chords on the waveform with zoom and playback controls
* Export chord annotations as .lab files

### 🎹 Live Harmony Tab (NEW!)
* Connect your MIDI keyboard
* Play chords and see them detected in real-time
* View the individual notes being played
* Create and manage chord sequences
* See alternative chord interpretations

---

## 🎹 Live Harmony Setup

To use the Live Harmony feature with your MIDI keyboard:

1. **Connect your keyboard** via USB or MIDI interface
2. **Verify it's detected**: On macOS, open "Audio MIDI Setup" app to check your device appears
3. **Ensure MIDI output is enabled** on your keyboard
4. **Install required packages**:
   ```bash
   uv pip install mido python-rtmidi
   ```
5. **Launch the app** and go to the "Live Harmony" tab
6. **Select your device** from the dropdown and click "Start"

For quick MIDI input debugging outside the UI:

```bash
python scripts/midi_monitor.py
```

If several MIDI inputs are available, the script selects the first one by default and prints the exact commands to open a different port.

## 🧠 Notes

* The application runs `demucs-infer` from the active Python environment.
* Output files are stored in a local workspace directory (`.streamlit_workdir/`).
* NumPy is pinned to `>=2.2,<3` for compatibility with PyTorch / torchaudio on Python 3.14.
* For portability, the project pins `torchaudio` below `2.9` on non-Intel platforms.

---

## 📈 Performance references

Published benchmark numbers for the models used here (links to the papers):

- **Stem separation** — MUSDB18-HQ test set (50 tracks, mean SDR): Demucs v4
  `htdemucs` ~9 dB ([arXiv:2211.08553](https://arxiv.org/abs/2211.08553));
  BS-RoFormer ~9.8 dB without extra data, higher with community checkpoints
  ([arXiv:2309.02612](https://arxiv.org/abs/2309.02612)); Mel-Band RoFormer
  ([arXiv:2310.01809](https://arxiv.org/abs/2310.01809)) reported above
  BS-RoFormer on vocals/drums/other.
- **Chord detection** — [ChordMini](https://github.com/ptnghia-j/ChordMini)
  (large-vocabulary backend integrated here, weights auto-downloaded);
  its benchmark numbers are in the paper "Enhancing Automatic Chord
  Recognition via Pseudo-Labeling and Knowledge Distillation"
  ([arXiv:2602.19778](https://arxiv.org/abs/2602.19778));
  Madmom DeepChroma is the historical baseline
  ([madmom](https://github.com/CPJKU/madmom)).
- **Why these models**: Demucs v4 (`htdemucs`, `htdemucs_6s`) is the default
  backend: single-pass inference, in-process Python API via demucs-infer,
  and 6-stem output (vocals/drums/bass/other/guitar/piano) in one run.
  The RoFormer family scores higher on the 4-stem benchmark, at the cost of
  per-stem multi-pass inference, and no public 6-stem RoFormer checkpoint
  exists (guitar/piano stems are only available from `htdemucs_6s`); it is
  available through
  [audio-separator](https://github.com/karaokenerds/python-audio-separator)
  for users who want maximum 4-stem quality. ChordMini is the current
  large-vocabulary chord SOTA with usable weights; Madmom is kept as a
  reference baseline.

To reproduce a separation comparison locally (self-contained: downloads the
MUSDB18 7s sample and the model weights on first run, then reports SDR per
model x stem on the test split — heavy download + compute, run it yourself):

```bash
just eval-sep                 # 10 test excerpts, htdemucs / htdemucs_ft
just eval-sep --n-tracks 50   # full 50-track test split
```

Report: `docs/eval/separation_musdb7s.json` (protocol, per-track records,
aggregated mean/std). Dataset, model weights and stem caches all land under
`.cache/eval/` (git-ignored).

---

## 📜 License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Vincent LE MEUR.
