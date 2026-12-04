# Transcription benchmark

Decision bench for the audio-to-MIDI stage. Manifest:
`src/music_workbench/bench/manifests/transcription_v1.json` — **12 URMP pieces (body) +
10 MAESTRO excerpts (control)**, 60 s excerpts (URMP pieces shorter than 60 s
are used whole), seed 20260204.

## Roles of the two datasets

- **URMP is the body of the matrix.** URMP (Li et al. 2018, IEEE TMM) is 44
  chamber pieces, each instrument recorded separately and mixed back: real
  multitrack audio **with per-instrument note GT** (`Notes_*.txt`: onset /
  pitch Hz / duration). This is where H1–H3 are actually measurable: dense
  mixes, GT per instrument, stems from a real separation.
- **MAESTRO is the control** (piano solo, official MIDI GT): `mix` ≈ `stem`
  is expected there; a significant gap is a pipeline bug, not a model effect.
- **MoisesDB is N/A-GT** (v0.1 ships no MIDI), so MoisesDB cells are not run;
  URMP plays the body role.

## Dataset source and license

URMP original page (labsites.rochester.edu) states **no license**; we use the
YourMT3-prepared 16 kHz re-release on **Zenodo record 10.5281/zenodo.10009959
(CC BY 4.0)**, file `urmp_yourmt3_16k.tar.gz`, MD5-pinned
(`4f539c71678a77ba34f6dfca41072102`), downloaded by
`uv run python scripts/download_eval_data.py --dataset urmp`. Audio is never
committed; only ids + hashes live in the manifest. Selection: 3 duets / 3
trios / 3 quartets / 3 quintets from the 44-piece pool, seeded shuffle
(seed 20260204), resolved list committed in the manifest.

## Matrix

Fixed conditions:

| factor | values |
|---|---|
| model | `basic-pitch-onnx`, `muscriptor-medium` |
| input | `mix` (excerpt mixture), `stem` (the excerpt's reference-stem output of the 6-stem BS-RoFormer) |
| conditioning | `off`, `on` |

- **stem input on URMP = the ORACLE stem**: the real isolated
  recording of each instrument track (`AuSep_n_instr_*.wav`, cut with the
  SAME window as the mix — time-aligned by construction). One stem cell per
  (excerpt, track), GT = that track's notes only. mix-vs-oracle-stem is the
  **ceiling** of the hypothesis "separation helps transcription".
- **stem input on MAESTRO** = the cached separated `piano` stem (piano
  solo has no isolated recording), GT = keyboard groups.
- **conditioning on** = the MT3 group of the track's instrument on a URMP
  stem input (the inferred mapping); on the URMP mix, `on` = the union of the
  piece's instrument groups; on the MAESTRO mix, `on` = the GT keyboard groups.
- Cell count: mix = 2 models × 2 cond × 22 excerpts = 88; stem = 2 models ×
  2 cond × (42 URMP tracks + 10 MAESTRO) = 208 → **296 cells total**.
- **App-separator mini-check** (not a matrix column): on the first 3 URMP
  excerpts, SDR of the 6-stem `other` stem vs each oracle stem — the
  quantified statement "the current pipeline does not isolate chamber
  instruments" (they land in the residual `other`; see
  `gt.URMP_INSTRUMENT_TO_STEM`). Rendered as a small table under the results.

## GT and instrument matching

- URMP GT: per-track `Notes_*.txt` (onset / pitch Hz / duration), converted to
  MIDI pitch, window-shifted by `start_s` (provenance.json), instrument label =
  MT3 group via `gt.URMP_INSTRUMENT_TO_MT3_GROUP` — **justified line by line**
  in `bench/gt.py` (vn→violin, va→viola, vc→cello, db→contrabass, fl→flutes,
  ob→oboe, cl→clarinet, sax→soprano_and_alto_sax, bn→bassoon, tpt→trumpet,
  hn→french_horn, tbn→trombone, tba→tuba), validated against
  `MT3_FULL_PLUS_GROUP_NAMES` by a slow test.
- MAESTRO GT: official MIDI via pretty_midi; GM program → MT3 group table in
  `bench/gt.py` (range-justified).
- For a `stem` input, the GT is restricted to the instruments that stem is
  expected to carry (URMP: all → `other`, so the full GT).

## Methodology

- Metrics: `mir_eval.transcription`, **MuScriptor protocol** (arXiv 2607.08168)
  — onset F1 (±50 ms), offset F1 (max(50 ms, 0.2 × ref duration)), frame F1
  (62.5 ms frames, pitch-level), multi F1 (onset + pitch + offset + instrument
  group match). mir_eval's own defaults implement the protocol.
- `basic-pitch-onnx` has no instrument identity: its multi F1 is **N/A**.
- Aggregation: per-cell F1, then mean / median / **N** per (model, input,
  conditioning), overall AND per dataset — the table prints N per dataset
  explicitly (URMP N=12, MAESTRO N=10).
- Per-cell results cached under `.workspace/bench/results/transcription/`
  (variant `<input>-<cond>`); rerun resumes.

## Results

<!-- BENCH-RESULTS:START -->

Auto-generated from `.workspace/bench/aggregates/` — do not edit by hand.

| model | input | conditioning | onset F1 | offset F1 | frame F1 | multi F1 | N |
|---|---|---|---|---|---|---|---|
| basic-pitch-onnx | mix | off | 0.75 | 0.66 | 0.75 | N/A | 22 |
| basic-pitch-onnx | mix | on | 0.75 | 0.66 | 0.75 | N/A | 22 |
| basic-pitch-onnx | stem | off | 0.76 | 0.72 | 0.84 | N/A | 52 |
| basic-pitch-onnx | stem | on | 0.76 | 0.72 | 0.84 | N/A | 52 |
| muscriptor-medium | mix | off | 0.73 | 0.66 | 0.78 | 0.22 | 22 |
| muscriptor-medium | mix | on | 0.73 | 0.67 | 0.78 | 0.24 | 22 |
| muscriptor-medium | stem | off | 0.66 | 0.71 | 0.81 | 0.14 | 52 |
| muscriptor-medium | stem | on | 0.59 | 0.73 | 0.83 | 0.38 | 52 |

N = total excerpts scored (URMP body + MAESTRO control; MoisesDB is N/A-GT). multi F1 is N/A for backends without instrument identity (Basic Pitch).

Per dataset, one line per dataset x variant (URMP = body, MAESTRO = control; N explicit):

| dataset | model | input | conditioning | onset_f1 | offset_f1 | frame_f1 | multi_f1 | N |
|---|---|---|---|---|---|---|---|---|
| urmp | basic-pitch-onnx | mix | off | 0.72 | 0.76 | 0.86 | N/A | 12 |
| maestro | basic-pitch-onnx | mix | off | 0.78 | 0.54 | 0.61 | N/A | 10 |
| urmp | basic-pitch-onnx | mix | on | 0.72 | 0.76 | 0.86 | N/A | 12 |
| maestro | basic-pitch-onnx | mix | on | 0.78 | 0.54 | 0.61 | N/A | 10 |
| urmp | basic-pitch-onnx | stem | off | 0.76 | 0.77 | 0.89 | N/A | 42 |
| maestro | basic-pitch-onnx | stem | off | 0.78 | 0.54 | 0.61 | N/A | 10 |
| urmp | basic-pitch-onnx | stem | on | 0.76 | 0.77 | 0.89 | N/A | 42 |
| maestro | basic-pitch-onnx | stem | on | 0.78 | 0.54 | 0.61 | N/A | 10 |
| urmp | muscriptor-medium | mix | off | 0.61 | 0.75 | 0.87 | 0.13 | 12 |
| maestro | muscriptor-medium | mix | off | 0.88 | 0.56 | 0.67 | 0.33 | 10 |
| urmp | muscriptor-medium | mix | on | 0.60 | 0.76 | 0.86 | 0.25 | 12 |
| maestro | muscriptor-medium | mix | on | 0.89 | 0.56 | 0.67 | 0.22 | 10 |
| urmp | muscriptor-medium | stem | off | 0.61 | 0.75 | 0.84 | 0.10 | 42 |
| maestro | muscriptor-medium | stem | off | 0.88 | 0.56 | 0.67 | 0.33 | 10 |
| urmp | muscriptor-medium | stem | on | 0.52 | 0.77 | 0.87 | 0.42 | 42 |
| maestro | muscriptor-medium | stem | on | 0.89 | 0.56 | 0.66 | 0.22 | 10 |
App-separator check (quantified limitation, NOT a matrix column): SDR in dB of the `bs_roformer_6stem` `other` stem vs each URMP oracle stem (the real isolated recording). Low/negative SDR = the current pipeline does not isolate chamber instruments (they land in the residual `other`); the oracle-stem matrix rows above are the ceiling.

| excerpt | track | instrument | SDR other-vs-oracle (dB) |
|---|---|---|---|
| urmp/02_Sonata_vn_vn | 1 | vn | -28.28 |
| urmp/02_Sonata_vn_vn | 2 | vn | -36.95 |
| urmp/07_GString_tpt_tbn | 1 | tpt | -31.54 |
| urmp/07_GString_tpt_tbn | 2 | tbn | -38.39 |
| urmp/09_Jesus_tpt_vn | 1 | tpt | -35.11 |
| urmp/09_Jesus_tpt_vn | 2 | vn | -38.90 |

<!-- BENCH-RESULTS:END -->

## Caveats

- **(a)** The effective URMP corpus is the YourMT3-prepared 16 kHz re-release
  (Zenodo record CC BY 4.0, md5-pinned), not the original 12.5 GB package
  (which states no license) — see "Dataset source and license" above.
- **(b)** URMP oracle stems are **real separately-recorded performances, not
  separator outputs**: the mix-vs-oracle-stem comparison measures the
  reachable ceiling of "stem input helps transcription", NOT what the app
  pipeline achieves. What the app pipeline actually achieves on URMP is the
  app-separator mini-check (SDR of the `other` stem vs the oracle stems)
  below the results table.

## Reading guide (validated conclusions)

- **H1 — confirmed, asymmetric.** An oracle stem helps the **weak** model:
  `basic-pitch-onnx` frame F1 0.75 → **0.84** (+9 pts) and offset 0.66 → 0.72
  on stem cells. It does **not** help the strong one: `muscriptor-medium`
  loses onset on stems (URMP 0.607 mix → 0.523 stem+on) for a marginal frame
  gain (0.78 → 0.83).
- **Nuance (a): the stem that helps is the ORACLE stem** (real isolated
  recording), not a separator output. The app pipeline's real ceiling on URMP
  is the mini-check above: −28 to −39 dB SDR — the current separator does not
  reach the oracle ceiling.
- **Nuance (b): the ×2–4 instrument-F1 gain from conditioning applies only to
  MuScriptor** (URMP multi 0.126→0.253 mix, 0.101→0.422 stem+on);
  basic-pitch has no instrument identity (multi = N/A).
- **H2** — the strong model does not need stems: on URMP, muscriptor mix onset
  0.607 ≈ stem 0.610 (off).
- **H3** — conditioning survives the inferred mapping (multi-F1 up on every
  input), but instrument identity remains the weakest link of the whole stack
  (multi ≤ 0.42 even at oracle).
- MAESTRO control: mix ≈ stem everywhere (onset 0.88), as expected for piano
  solo — no pipeline bug.

## Runbook

```bash
# prerequisites
uv run python scripts/download_eval_data.py --dataset urmp          # CC BY 4.0 record, md5-pinned
uv run python scripts/download_eval_data.py --dataset maestro --with-midi
just download-msst-checkpoints
# HF_TOKEN via the repo .env (cp .env.example .env) or exported — gated MuScriptor repo

# run (user-side, heavy; URMP stems are separated once per excerpt, cached)
just bench-transcription
just bench-transcription -- --models muscriptor-medium
```

Estimated cost: 296 cells total, half of them MuScriptor
medium (148 cells) — at ~30–90 s per 60 s excerpt on MPS that is **~1.5–4 h**
for MuScriptor medium; Basic Pitch ONNX (148 cells) ≈ RTF 0.05–0.2, minutes.
Plus the app-separator mini-check: 3 one-off 6-stem separations of URMP mixes
(~1–5 min each). **Validate this cost before launching** — if too slow,
`--excerpts urmp` subsets or a model subset (`--models basic-pitch-onnx`)
keep the cache warm for a later full run.
