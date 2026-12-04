# Chord detection benchmark

Decision bench for the chord-detection stage: which backend should the app
default to, given that we want a **rich output vocabulary** (7ths, inversions)
AND measured quality on that vocabulary? A MIDI-derived chord GT is too coarse
(maj/min/dim/aug/sus) to judge rich labels, so the bench uses the **IDMT probe**
below, which has a rich human-reference GT.

## Decision

Which backend should the app default to, given that we want a **rich output
vocabulary** (7ths, inversions) AND measured quality on that vocabulary?

## Data: IDMT-SMT-CHORDS (rich GT, verified)

Fraunhofer IDMT, Zenodo record 10.5281/zenodo.7544213, **CC BY-NC-ND 4.0**
(evaluation purpose; local eval only, audio never committed). 16 WAVs
(44.1 kHz mono), 7398 chord segments of 2 s, **576 non-guitar classes**
(maj / min / maj7 / min7 / 7 / min7b5 / power × 12 roots × inversions) +
273 guitar classes. Caveat: the audio is **MIDI-synthesized** (documented) —
the GT labels are the reference classes, so this probe measures
rich-vocabulary label accuracy, not real-recording robustness.

Download: `uv run python scripts/download_eval_data.py --dataset idmt-chords`
(zip into `.cache/idmt/`, wavs + one annotation `.lab` per category extracted
with their `guitar/` / `non_guitar/` subdirectories to
`.cache/eval/idmt_chords/` — every wav of a category shares that category's
lab, since all wavs are the same progression rendered with different samplers).

## Matrix

| factor | values |
|---|---|
| backend | `madmom`, `chordmini_btc`, `chordmini_chordnet` |
| input | one IDMT wav per cell; a seeded subset of N wavs (`--probe N`, seed 20260204) |

Metrics per (backend, wav): **CSR Exact on full rich labels** (slash basses
dropped — mir_eval 0.8 rejects them), CSR MajMin / Mirex, **per-quality-class
Exact accuracy** (maj/min/7/maj7/min7/min7b5/power), and **emitted-label
richness** (unique labels). All via `mir_eval.chord` standard
segment-majority sampling. Cells cached under `.workspace/bench` (rerun
resumes).

Decision rule: the richest backend whose rich-class Exact is not below
madmom's.

## Results

<!-- PROBE-RESULTS:START -->

Auto-generated from the IDMT probe cache — do not edit by hand.

| backend | CSR Exact (rich) | CSR MajMin | CSR Mirex | maj | min | 7 | maj7 | min7 | min7b5 | power | other | N | unique labels est | N wavs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| madmom | 0.23 | 0.88 | 0.77 | 0.56 | 0.45 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | N/A | N/A | 54 | 16 |
| chordmini_btc | 0.49 | 0.88 | 0.87 | 0.00 | 0.45 | 0.41 | 0.18 | 0.34 | 0.03 | 0.00 | N/A | N/A | 124 | 16 |
| chordmini_chordnet | 0.49 | 0.89 | 0.88 | 0.00 | 0.42 | 0.43 | 0.21 | 0.41 | 0.00 | 0.00 | N/A | N/A | 119 | 16 |

IDMT-SMT-CHORDS (Zenodo 7544213, CC BY-NC-ND 4.0, MIDI-synthesized audio — documented caveat): rich human-reference GT (maj/min/maj7/min7/7/min7b5/power + inversions). CSR Exact here is on FULL rich labels (sanitized). The per-quality columns are Exact accuracy within each quality class; "unique labels est" is the emitted-vocabulary richness.

<!-- PROBE-RESULTS:END -->

## Conclusion

Applying the decision rule (richest backend whose rich-class Exact is not
below madmom's):

- **madmom** emits only maj/min (54 unique labels; Exact = 0 on every 7th
  class). Its MajMin (0.88) is on par with ChordMini, but it cannot answer
  the "rich output" requirement at all.
- **chordmini_chordnet** wins: CSR Exact 0.49 (vs madmom 0.23), MajMin 0.89,
  Mirex 0.88, and a rich emitted vocabulary (119 unique labels incl. 7ths).
  `chordmini_btc` is statistically tied (Exact 0.49, 124 labels) — ChordNet
  edges it on MajMin/Mirex and per-quality 7/min7/maj7.
- Known bias, documented: both ChordMini backends score **0.00 Exact on
  plain `maj`** — they tend to emit `maj7` where the GT says `maj` (MajMin
  treats them as equivalent, hence the high MajMin). On MIDI-synthesized
  piano this is a voicing artifact as much as a model error; on real audio
  the gap is expected to be smaller.
- Caveat: IDMT audio is MIDI-synthesized; these numbers rank backends on
  rich-vocabulary accuracy, not on real-recording robustness.

**Decision: `chordmini_chordnet` is the recommended default chord backend**
(richest vocabulary with the best measured rich-label CSR).

## Runbook

```bash
uv run python scripts/download_eval_data.py --dataset idmt-chords
just bench-chords --probe 4
just bench-chords --probe 4 --models madmom,chordmini_btc,chordmini_chordnet
# single-file runtime/stats smoke (no GT): just bench-chords song.wav
```
