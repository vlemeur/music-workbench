# 🎵 Music Workbench

[![CI](https://github.com/vlemeur/music-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/vlemeur/music-workbench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> A local music production toolkit in Python with a Streamlit interface: stem separation (BS-RoFormer by default, Demucs as an alternative), chord detection, and live MIDI harmony practice.

Music Workbench is a local web app for musicians, producers, and learners: upload a track, split it into stems, detect its chord progression, and practice harmony live on your MIDI keyboard.

## 🚀 Quickstart

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just) — Python 3.14 is installed automatically by `uv sync`:

```bash
git clone git@github.com:vlemeur/music-workbench.git && cd music-workbench
just setup   # uv sync --locked + prek hooks; installs everything (incl. mido/python-rtmidi)
just run     # launch the Streamlit app, then open http://localhost:8501
```

## 📦 Features

### 🎚️ Stem separation
* Upload `.wav` or `.mp3` (non-WAV is decoded once to float32 WAV and reused)
* **Default backend: BS-RoFormer** — vendored MSST forward, in-process, 4-stem or 6-stem (vocals, drums, bass, guitar, piano, other); see [Stem separation backends](#-stem-separation-backends)
* Alternative backend: Demucs (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`) via demucs-infer, also in-process
* Preview stems and download them individually or as a ZIP

### 🎼 Chord detection
* Madmom deep-chroma baseline, plus ChordMini large-vocabulary backends (repo and checkpoints auto-downloaded into `.cache/chordmini/` on first use, configurable via `CHORDMINI_DIR` / `CHORDMINI_AUTO_DOWNLOAD`)
* Interactive chord progression on the waveform, section preview/playback, `.lab` export
* Backend comparison (runtime, label agreement) in the UI or via `just bench-chords`

### 🎹 Live harmony
* Real-time chord detection from your MIDI keyboard, with alternatives and confidence
* Guided ii-V-I trainer with staff notation
* `mido` / `python-rtmidi` are locked dependencies — nothing extra to install

## 🎚️ Usage

```bash
just run     # then open http://localhost:8501
```

Five tabs:

* **Stem separation** — pick a backend and model in the sidebar, split the track, preview and download the stems
* **Chord detection** — run a backend on a separated stem, visualize the progression on the waveform, export `.lab`
* **Transcription** — audio (or a stem) to note events + MIDI; Basic Pitch (ONNX, no prerequisites) by default, MuScriptor (optional extra, gated) for quality
* **Partition** — current transcription to sheet music: MusicXML is always produced; PDF is engraved by MuseScore 4 and previewed in the app (pages rendered to PNG in-process via pypdfium2)
* **Live harmony** — select your MIDI device, press "Start", play

The Partition tab has a single engraving chain: music21 builds the MusicXML,
**MuseScore 4** (`brew install --cask musescore`, or `MUSESCORE_PATH`) is the only
optional prerequisite and the only PDF engine — without it you still get the
MusicXML plus a guided warning, and the PDF is displayed in the page when present.

Every long-running operation (separation, chords, transcription, partition) reports
progress through a mandatory callback, shown as a percentage bar in the UI.
Separation, transcription and partition also cache their outputs on disk
(`.workspace/outputs/`): re-running with identical inputs skips the compute and
reloads the existing files.

For quick MIDI input debugging outside the UI:

```bash
just midi-monitor
```

## 🎸 Stem separation backends

The default backend is a bounded, in-process port of the MSST inference forward
(`ZFTurbo/Music-Source-Separation-Training`, MIT) under
`src/music_workbench/separation/msst_forward/` — BS-RoFormer models with the
exact upstream band/stereo packing and the chunked overlap-add inference loop.

It runs on Python 3.14 with only `torch`/`torchaudio`/`einops`/`pyyaml`/`numpy`.

BS-RoFormer checkpoints are downloaded explicitly (~1.2 GB, sha256-verified,
into the git-ignored `.cache/msst/models/`):

```bash
just download-msst-checkpoints
```

| Checkpoint | Stems | License |
|---|---|---|
| `bs_roformer_4stem_musdb18` (~527 MB) | bass, drums, other, vocals | MIT (c) ZFTurbo |
| `mvsep_bs_roformer_6stem` — **default** (~699 MB) | vocals, bass, drums, guitar, piano, other | unknown (MVSep; see MSST issue #248) |

Full provenance and pinned sha256: `src/music_workbench/separation/msst_forward/checkpoints.py`.

Demucs model weights (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`) need no setup:
demucs-infer downloads them automatically on first use.

## 📈 Benchmarks

Metric definitions (SDR / SIR / SAR / RTF, CSR per `mir_eval.chord`) and
published references: [**docs/bench/benchmarks.md**](docs/bench/benchmarks.md).

The decision benchmark for the separation backend (manifest, N=12 MoisesDB +
10 MAESTRO) is [**docs/bench/separation.md**](docs/bench/separation.md).

```bash
just bench-separation          # decision bench: 6 models x manifest, resumable (heavy, user-run)
just bench-chords song.wav     # chord-detection backends on one file (rich-label probe: docs/bench/chords.md)
```

## 🛠️ Development

```bash
just lint         # ruff check + format --check
just type-check   # ty
just test         # fast pytest suite (-m "not slow")
just check        # lint + type-check + test
```

### Optional extras

```bash
uv sync --extra muscriptor                  # muscriptor 0.4.0 (Kyutai/Mirelo, MIT) — MT3 transcription; not installed by default
cp .env.example .env                        # fill HF_TOKEN inside; .env is git-ignored, the script loads it itself
uv run python scripts/muscriptor_smoke.py   # smoke test; runbook in the script docstring
```

## 📜 License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Vincent LE MEUR.
