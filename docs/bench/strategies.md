# Strategies and decision table

Every number below cites its benchmark and its dataset: **URMP = body**
(multitrack + per-instrument MIDI GT), **MAESTRO = control** (piano solo,
official MIDI), **IDMT-SMT-CHORDS = chord probe** (rich human-reference GT),
**MoisesDB = separation body** (12 excerpts, N/A-GT for transcription).
A cell without a source does not exist. Raw aggregates:
`.workspace/bench/aggregates/` (git-ignored, reproducible via the runbooks).

Bench references: [separation.md](separation.md) (N=22: 12 MoisesDB + 10
MAESTRO, 60 s excerpts), [transcription.md](transcription.md) (N=22: 12 URMP
+ 10 MAESTRO), [chords.md](chords.md) (N=16 IDMT wavs).

## 1. Strategy table — one line per complete app pipeline

Costs are wall-clock on Apple M4 (MPS) from the real bench timings
(`rtf` / `wall_s` in the aggregates); "s/min" = seconds per minute of audio.

| # | pipeline | measured quality | cost (M4) | prerequisites | source bench × dataset |
|---|---|---|---|---|---|
| S1 | mix → basic-pitch-onnx | onset F1 0.75 / frame 0.75 / offset 0.66 (N=22) | RTF ≈ 0.05–0.2 (~3–12 s/min) | none (ONNX weights, pip) | transcription.md × URMP+MAESTRO |
| S2 | mix → muscriptor-medium + conditioning (flagship) | onset 0.73 / frame 0.78 / multi 0.24 (N=22); MAESTRO onset 0.885 | ~30–90 s per 60 s excerpt (~0.5–1.5 s/s) | HF_TOKEN (gated repo) + `.env` | transcription.md × URMP+MAESTRO |
| S3 | stem → basic-pitch-onnx | frame **0.84** (+9 pts vs S1), offset 0.72 (N=52 stem cells) | S1 cost + separation cost | separator checkpoint | transcription.md × URMP oracle stems |
| S4 | stem-**oracle** → muscriptor + cond (**CEILING — scientific reference, not an app strategy**) | multi F1 **0.42** at best (URMP stem+on) | n/a (uses ground-truth stems) | URMP oracle stems | transcription.md × URMP |
| sep | 6-stem BS-RoFormer (default) | macro SDR **9.34 dB** (N=12 comparable) | RTF 1.21 (~73 s/min) | checkpoint, license acceptance (unknown license) | separation.md × MoisesDB+MAESTRO |
| sep-fast | Demucs v4 (`htdemucs`) | macro SDR 5.29 dB, RTF **0.30** (~18 s/min) | ~18 s/min | none (demucs-infer, MIT) | separation.md × MoisesDB+MAESTRO |
| chords | ChordMini **ChordNet** (default, ratified) | CSR Exact rich **0.492**, MajMin 0.890 (N=16) | ~15 s/min (4.8 s / 19.2 min wav, MPS) | ChordMini checkout + checkpoint | chords.md × IDMT |
| chords-alt | ChordMini BTC | Exact 0.490, MajMin 0.879 (N=16) | ~16 s/min | same | chords.md × IDMT |
| chords-base | Madmom DeepChroma | Exact 0.232, MajMin 0.876 (N=16) — maj/min only | ~10 s/min | none | chords.md × IDMT |

App-separator limitation (quantified, not a strategy row): the 6-stem
`other` stem vs URMP oracle stems = **−28.3 to −38.9 dB SDR** on the 3 checked
chamber excerpts — the current pipeline does not isolate chamber instruments
(transcription.md mini-check × URMP).

## 2. Decision table — one line per technology of the repo

This table **exposes the criteria, it does not decide**: verdicts are the
user's arbitrations (next phase). The "reco" column, where pre-filled, is a
**suggestion — decision belongs to the user**.

Doctrine: the permissive no-prerequisite path is a **first-class criterion**,
not a handicap.

| technology | measured perf | cost (M4) | prerequisites (gated?) | license | verdict | reco (suggestion) |
|---|---|---|---|---|---|---|
| bs_roformer_6stem (BS-RoFormer MVSep 6-stem) | macro SDR 9.34 dB, wins every shared stem (separation.md × MoisesDB+MAESTRO) | RTF 1.21 | checkpoint download + `--accept-unknown-license` | **unknown** (assumed, acceptance required) | ratified default | keep as default |
| demucs v4 / v4_6s (demucs-infer) | macro 5.29 / 4.39 dB, RTF 0.30 / 0.25 | ~18 s/min | none | MIT | keep as fast option | keep-option |
| bs_roformer_4stem, mel_band_4stem, mvsep_mega_53 | macro 6.08 / 5.31 / N/A (MAESTRO-only) | RTF 3.3 / 4.8 / 9.4 | checkpoints | MIT (mega/4stem/mel), n/a | exposed, not defaulted | keep-option (bench only) |
| basic-pitch-onnx | onset 0.75 / frame 0.75 (transcription.md × URMP+MAESTRO); +9 pts frame on stems | RTF 0.05–0.2 | none | Apache-2.0 | ratified (permissive path) | keep |
| muscriptor-medium (+ native score engraving) | MAESTRO onset 0.885, multi 0.24–0.42 (transcription.md); only model with instrument identity | ~0.5–1.5 s/s | HF_TOKEN gated repo | MIT | ratified flagship | keep |
| chordmini_chordnet | CSR Exact 0.492 / MajMin 0.890 (chords.md × IDMT) | ~15 s/min | local checkout + checkpoint | MIT | **ratified default** | keep as default |
| chordmini_btc | Exact 0.490 / MajMin 0.879 (chords.md × IDMT) | ~16 s/min | same | MIT | keep-option (rich alternative) | keep-option |
| madmom | Exact 0.232, maj/min only (chords.md × IDMT) | ~10 s/min | none | BSD + CC BY-NC-SA (non-commercial) | keep as no-prereq baseline | keep (baseline) |
| MuseScore 4 (PDF engraving) | qualitative (score PDF) | slow, external binary | installed binary, not pip | GPL-3.0 (core) | keep (only engraving engine) | keep |
| verovio | — | — | — | LGPL-3.0 | **removed** (historical line: replaced by music21 → MusicXML → MuseScore) | removed |

## See also

- Separation decision + full tables: [separation.md](separation.md)
- Transcription matrix + reading: [transcription.md](transcription.md)
- Chord probe + decision: [chords.md](chords.md)
- Metric definitions + published references: [benchmarks.md](benchmarks.md)
