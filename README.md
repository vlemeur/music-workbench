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

## 📊 Benchmark

The repo ships a reproducible evaluation harness for its two core tasks — stem
separation and chord detection. Full runs are launched manually (they take
hours and download model weights on first use); CI only runs the smoke path.

```bash
just bench-sep --smoke       # CI path: 1 synthetic 6 s track, htdemucs only
just bench-chords --smoke    # CI path: 1 synthetic track, madmom only
just bench-sep               # full: MUSDB 7 s sample (932 MB), all 4 models
just bench-chords            # full: chord corpus, all backends, 2 conditions
just bench-tables            # re-render results/*/table.md from results JSON
```

The `bench` dependency group (`uv sync --locked --group bench`) adds
`audio-separator` (RoFormer checkpoints), `museval` and `mir_eval`; it is not
installed by default, so CI and the app stay light. Datasets and checkpoints
live under `data/` (git-ignored, md5-verified at download); raw metrics under
`results/*/results.json` (git-ignored); only the publishable
`results/*/table.md` tables are tracked.

### Protocol — stem separation

* **Dataset**: MUSDB18, 7 s WAV excerpts of all 150 tracks (Zenodo record
  3270814, `MUSDB18-7-WAV.zip`, md5-checked) for first passes;
  `just bench-sep --full`-style runs use the full MUSDB18-HQ (Zenodo record
  3338373, 22.7 GB). Evaluation subset: `test` (the 50-track SiSEC18 test
  split); `train` is never mixed in.
* **Models** (4 stems each: vocals / drums / bass / other): `htdemucs` and
  `htdemucs_ft` via demucs-infer (repo's existing engine); BS-RoFormer
  (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) and Mel-Band RoFormer
  (`model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt`) via `audio-separator`
  — checkpoints download on first run into `data/models/` (outside git).
* **Metric**: SDR in dB per stem, BSS Eval v4 projection SDR
  (`s_target = <ref,est>/||ref||² · ref`, `SDR = 10·log10(||s_target||² /
  ||est − s_target||²)`), computed with `museval` when the bench group is
  installed, with a numerically equivalent internal implementation otherwise.
  Reported as mean ± sample std over tracks, per (model × stem).
* **Runner**: `scripts/bench_separation.py` → `results/separation/results.json`
  (protocol block: dataset, subset, checkpoints, package versions, git SHA,
  device, timestamp) → `results/separation/table.md`.

| Model | Stem | Metric | Mean (dB) | Std (dB) | n tracks |
|---|---|---|---|---|---|
| _filled by `just bench-sep`_ | | | | | |

(See also `results/separation/table.md`.)

### Protocol — chord detection

* **Dataset**: ChordETA corpus when its distribution URL is available
  (`scripts/download_chords.py --source chordeta --url …`); otherwise the
  McGill Billboard annotations (`--source billboard`, `billboard-2.0.1-lab`,
  URL pinned as in mirdata 1.0.0) with user-supplied audio via `--audio-dir`.
  Audio and annotations stay outside git. If a source URL moves, the download
  script fails with an explicit message instead of using a stale mirror.
* **Models**: madmom DeepChroma (baseline, bundled weights) and ChordMini
  ChordNet / 2E1D (`chordmini_chordnet`, grand vocabulary, weights
  auto-downloaded). ChordFormer is excluded: no public weights were found.
* **Conditions** (both reported): chords on the **full mix**, and chords on the
  **`other` stem** separated by `htdemucs` — this measures how much separation
  helps (or hurts) chord recognition.
* **Metrics**: Chord Symbol Recall (CSR — for each reference segment, the
  estimated segment with maximal overlap must carry the same label; CSR is the
  duration-weighted fraction of correct reference segments) and frame-wise
  accuracy on a 10 ms grid; each reported separately for the **majmin**
  vocabulary (root + maj/min by third, MIREX-style) and the **full** grand
  vocabulary (normalized `root:quality`). Internal implementation, unit-tested
  on known cases; `mir_eval.chord` cross-check available with the bench group.
  Mean ± std over tracks, per (model × condition × vocabulary × metric).
* **Runner**: `scripts/bench_chords.py` → `results/chords/results.json` →
  `results/chords/table.md`.

| Model | Condition | Vocabulary | Metric | Mean | Std | n tracks |
|---|---|---|---|---|---|---|
| _filled by `just bench-chords`_ | | | | | | |

(See also `results/chords/table.md`.)

---

## 🧠 Notes

* The application runs `demucs-infer` from the active Python environment.
* Output files are stored in a local workspace directory (`.streamlit_workdir/`).
* NumPy is pinned to `>=2.2,<3` for compatibility with PyTorch / torchaudio on Python 3.14.
* For portability, the project pins `torchaudio` below `2.9` on non-Intel platforms.

---

## 📜 License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Vincent LE MEUR.
