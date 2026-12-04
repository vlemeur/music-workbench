# Chords benchmark (mission C2b)

Decision bench for the chord-detection stage. Manifest:
`src/music_workbench/bench/manifests/c2_v1.json` — **12 URMP pieces (body) +
10 MAESTRO excerpts (control)**, seed 20260204. URMP source/license: Zenodo
record 10.5281/zenodo.10009959 (CC BY 4.0, YourMT3-prepared 16 kHz release,
md5-pinned; the original URMP page states no license) — see
`docs/bench/transcription.md` for the full provenance chain.

## Decision

Does ChordMini (BTC) beat the Madmom DeepChroma baseline, and does the
separated `other` stem beat the full mix as chord input?

## Ground truth — read this first (ECART C2-2, unchanged)

Neither URMP, MoisesDB nor MAESTRO ships **human chord annotations**. The GT
is **derived from the note-level GT** (URMP `Notes_*.txt` per instrument,
MAESTRO MIDI) via `bench/gt.py: chords_from_midi_notes` (segments break where
the sounding pitch-class set changes; label = root of the lowest note +
quality maj/min/dim/aug/sus). Consequences:

- CSR numbers are **relative backend comparisons**, not absolute
  chord-recognition scores;
- MoisesDB is N/A-GT (no MIDI) — écart C2-1, resolved for the body by URMP;
- **N per dataset is explicit in the table: URMP N=12 (body), MAESTRO N=10
  (control)**.

## Matrix

| factor | values |
|---|---|
| backend | `chordmini_btc`, `madmom` |
| input | `mix` (excerpt mixture), `other` (6-stem BS-RoFormer `other` stem, produced once per excerpt and cached — never re-separated) |

Cell count: 2 backends × 2 inputs × 22 excerpts = **44 cells**. On URMP the
`other` stem is a real dense residual (not quasi-empty as on MAESTRO piano
solo), so mix vs stem-other is meaningful there; MAESTRO stays the control.

## Methodology

- CSR via **`mir_eval.chord` with standard segment-majority sampling**
  (`util.merge_labeled_intervals` + duration weighting): CSR Exact (full-label
  equality), CSR MajMin, CSR Mirex. This is the real mir_eval CSR — **not**
  the home-made exact-label metric of the single-file `bench-chords` tool,
  which stays confined to runtime/stats on user files.
- Aggregation: per-cell CSR, then mean / median / **N** per (backend, input),
  overall and per dataset. Cells cached under `.workspace/bench/results/chords/`
  (variant = input); rerun resumes.

## Results

<!-- BENCH-RESULTS:START -->

Auto-generated from `.workspace/bench/aggregates/` — do not edit by hand.

<!-- BENCH-RESULTS:END -->

## Reading guide

- ChordMini dominates Madmom? → compare CSR columns backend vs backend.
- Does the `other` stem beat the mix? → compare `mix` vs `other` rows per
  backend, **on the URMP rows** (MAESTRO rows are the control).

## Runbook

```bash
uv run python scripts/download_eval_data.py --dataset urmp
uv run python scripts/download_eval_data.py --dataset maestro --with-midi
just bench-separation -- --models bs_roformer_6stem   # not needed: URMP stems are produced by the bench itself (cached)
just bench-chords --manifest
```
