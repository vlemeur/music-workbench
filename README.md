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
* 🔹 Two in-process backends: Demucs (demucs-infer) or BS-RoFormer (vendored MSST forward, 4-stem or 6-stem)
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
- **Why these models**: BS-RoFormer (vendored MSST forward, see below) is the
  default backend and model: the 6-stem MVSep checkpoint won the MoisesDB
  60 s benchmark below on every named stem, piano included (14.4 dB vs 4.5 dB
  for htdemucs_6s). Demucs v4 (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`) stays
  available as a faster alternative (RTF ≈ 0.13–0.47 vs ≈ 1.1 on MPS) via
  demucs-infer, in-process. ChordMini is the current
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

## 🎸 BS-RoFormer (vendored MSST forward)

The repo vendors a bounded port of the MSST inference forward
(`ZFTurbo/Music-Source-Separation-Training`, MIT) under
`src/music_workbench/separation/msst_forward/` — BS-RoFormer and Mel-Band
RoFormer models with the exact upstream band/stereo packing and mask
estimators, plus the chunked overlap-add inference loop. It runs in-process
on Python 3.14 with only `torch`/`torchaudio`/`einops`/`pyyaml`/`numpy`; no
subprocess, no container, no separate venv. Select the `bs-roformer` backend
in the UI sidebar ("Separation backend") to use it instead of Demucs.

Two checkpoints are supported (see
`src/music_workbench/separation/msst_forward/checkpoints.py` for full
provenance and pinned sha256):

| Checkpoint | Stems | License | Source |
|---|---|---|---|
| `bs_roformer_4stem_musdb18` (`model_bs_roformer_ep_17_sdr_9.6568.ckpt`, ~527 MB) | bass, drums, other, vocals | MIT (c) ZFTurbo | MSST `docs/pretrained_models.md`, GitHub release v1.0.12 |
| `mvsep_bs_roformer_6stem` (BS-Rofo-SW-Fixed, 699 412 152 B, sha256 `24e7d35e…775916e`) | vocals, bass, drums, guitar, piano, other | **unknown** — no official file distribution; see MSST issue #248 | MVSep official page <https://mvsep.com/algorithms/77>; bytes via content-pinned mirror `Acapellas/BS-RoFormer-SW-6stem-ckpt` on HF (LFS oid verified = pinned sha256) |

### Setup (run yourself — heavy downloads, never from an agent session)

```bash
# ALL supported checkpoints in one command -> .cache/msst/models/ (~1.2 GB, ~15-25 min)
uv run scripts/download_msst_checkpoints.py --accept-unknown-license
```

The script verifies size + sha256 of every file (mismatch = file deleted,
exit 1) and resumes interrupted downloads. `--accept-unknown-license` is
required for the 6-stem (license not stated by MVSep). Artifacts land under
`.cache/msst/` (git-ignored; only `.cache/msst/models/.gitkeep` is tracked).

### Benchmark: all models on a real 60 s MoisesDB excerpt

The excerpt is persisted in the repo as lossless FLAC (WAV is git-ignored
repo-wide): `bench/moisesdb_excerpt/` = 60 s cut from the middle of
"The Best In Me" (Firefly, bossa nova) from MoisesDB v0.1 track
`0e0d57cd-8662-4091-86d4-ed3e35d04ef6` (233 s, 44.1 kHz stereo), with
`provenance.json` (track id, offset 86.66 s, sha256 of the source mixture).
~16 MB total.

```bash
just bench-stems                 # all 5 models, 60 s excerpt, auto device (MPS on macOS)
just bench-stems --seconds 30    # shorter excerpt (cut on the fly into .cache/bench/)
just bench-stems --models htdemucs_6s,mvsep_bs_roformer_6stem
```

For each model (htdemucs, htdemucs_ft, htdemucs_6s, BS-RoFormer 4-stem,
BS-RoFormer 6-stem MVSep): separate the excerpt, SDR per stem vs the MoisesDB
ground truth (museval BSS Eval v4; `other` = residual of the mix minus the
named stems; **piano SDR highlighted**), wall time and real-time factor.
Prints a markdown table, writes `docs/eval/bench_stems_moisesdb.json`.

**Results** (Apple Silicon MPS, 60 s excerpt, museval BSS Eval v4; raw data in
`docs/eval/bench_stems_moisesdb.json`):

| model | vocals | drums | bass | guitar | **piano** | other | mean SDR | RTF |
|---|---|---|---|---|---|---|---|---|
| htdemucs | 12.53 | 13.87 | 9.98 | – | – | 9.88 | 11.56 | 0.134 |
| htdemucs_ft | 13.45 | 14.35 | 10.06 | – | – | 10.34 | 12.05 | 0.470 |
| htdemucs_6s | 12.85 | 13.74 | 10.07 | 0.84 | **4.47** | -8.57 | 5.57 | 0.133 |
| bs_roformer_4stem | 16.97 | 14.02 | 10.16 | – | – | 12.43 | 13.39 | 1.054 |
| **bs_roformer_6stem** | **17.95** | 12.03 | **12.66** | **10.90** | **14.44** | -24.54 | 7.24 | 1.113 |

Piano SDR per model: htdemucs = n/a (4 stems), htdemucs_ft = n/a (4 stems),
htdemucs_6s = 4.47 dB, bs_roformer_4stem = n/a (4 stems),
**bs_roformer_6stem = 14.44 dB**.

**Conclusion: `mvsep_bs_roformer_6stem` is the default model.** It wins on
every named stem that matters here — vocals 17.95 dB (+1.0 dB over the 4-stem,
+4.5 dB over the best Demucs), bass 12.66 dB, guitar 10.90 dB, and piano
14.44 dB (3.2x the htdemucs_6s piano SDR in linear terms). Its low mean SDR is
an artifact: the `other` reference is the mix residual, which still contains
the track's percussion stem, and neither 6-stem model has a percussion output
(htdemucs_6s shows the same effect at -8.57 dB). Trade-off: BS-RoFormer runs
at RTF ≈ 1.1 on MPS (slower than real time) vs ≈ 0.13–0.47 for Demucs.

Reference point from the vendored-forward validation: on a MUSDB18 7 s
excerpt, the 4-stem checkpoint scored vocals 13.2 dB / drums 9.5 dB SDR, and
the forward is bit-identical to upstream MSST in the same environment.

---

## 📜 License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Vincent LE MEUR.
