# Separation benchmark

Decision benchmark for the app's separation backend: the two shipped models
plus the upgrade candidates and MSST references they must beat. Pattern follows
[benchmarks.md](benchmarks.md); per-cell JSON and aggregates live under the
git-ignored `.workspace/bench/`, datasets and weights under `.cache/`. Runs are
user-launched:

This is the manifest-level decision benchmark (C1) and the only separation
bench of the repo; metric definitions and published references live in
[benchmarks.md](benchmarks.md).

```bash
uv run python scripts/download_eval_data.py   # eval excerpts (heavy, idempotent)
just download-msst-checkpoints                # BS-RoFormer checkpoints incl. Mega 53
just bench-separation                         # the matrix; resumes on rerun
```

## Decision

| model | role | verdict |
|---|---|---|
| `bs_roformer_6stem` | current default | **Confirmed.** Best on every shared stem (macro 9.34). |
| `demucs_v4` (`htdemucs`) | permissive path | **Kept** as the fast option: −4 dB macro for RTF 0.30. |
| `demucs_v4_6s` | candidate | **Rejected**: its piano stem scores −3.00 dB. |
| `bs_roformer_4stem_musdb`, `mel_band_roformer_4stem_musdb` | MSST references | Dominated on every shared stem; not app candidates. |
| `mvsep_mega_53` | keys-stem upgrade candidate | **Rejected**: OOM on MPS, RTF 9.4, 1.3 GB; its `keys` stem loses to the 6-stem on the piano control (28.6 vs 35.9 dB). |

Caveats, stated plainly: N=12 MoisesDB excerpts (locally available tracks
passing the density criterion, not the canonical signed-archive draw) and
Mega 53 completed only the MAESTRO control. This is a compact decisional
bench, not a statistical study; margins are far larger than sampling noise.

## Manifest

`src/music_workbench/bench/manifests/separation_v1.json` — versioned, committed:

- **12 MoisesDB v0.1 excerpts** (60 s middle cuts). Density criterion: ≥ 5
  active stems on the window (per-stem RMS ≥ −60 dBFS), verified at excerpt
  time and recorded in each `provenance.json`. The canonical draw (seed
  20240517 over the 88 official benchmark track ids) requires the signed
  archive link; the committed manifest lists the 12 locally available
  qualifying tracks.
- **10 MAESTRO v3.0.0 excerpts** (piano-solo control), 60 s middle cuts, pool
  `split=test`, 120–600 s, same seed.

Both datasets are **CC BY-NC-SA 4.0**: local evaluation only, audio never
committed (`.cache/eval/`, git-ignored); the manifest carries ids and sha256
provenance only.

## Models

| model | backend | checkpoint | license | size |
|---|---|---|---|---|
| `bs_roformer_6stem` | vendored MSST forward | MVSep "BS Roformer Multi" (content-pinned mirror) | unknown (accepted via flag) | ~0.7 GB |
| `demucs_v4` / `demucs_v4_6s` | demucs-infer (`htdemucs` / `htdemucs_6s`) | demucs-infer managed | Apache-2.0 | ~80 / ~160 MB |
| `bs_roformer_4stem_musdb` | vendored MSST forward | MSST v1.0.12 `model_bs_roformer_ep_17_sdr_9.6568.ckpt` | MIT | ~0.5 GB |
| `mel_band_roformer_4stem_musdb` | vendored MSST forward | MSST v1.0.11 `model_mel_band_roformer_ep_5_sdr_8.9443` | MIT | ~3.5 GB |
| `mvsep_mega_53` | vendored MSST forward | MSST v1.0.21 `mvsep_mega_model_bs_roformer_53_stems_v1.ckpt` + yaml | MIT (MSST repo) | ~1.3 GB |

Mega 53 runs in a single pass through the same vendored forward
(`training.model_type: bs_roformer`) and emits 53 stems, including a dedicated
`keys` stem — the keyboard-player upgrade candidate.

Substitutions (rule: unsourced or license-doubtful checkpoints are replaced by
MSST-compatible ones): TB-RoFormer is not runnable by the vendored forward
(only `bs_roformer` / `mel_band_roformer` archs) → replaced by
`bs_roformer_4stem_musdb`. BS-RoFormer large (ep_317) exists only through
community mirrors of unstated license → dropped; the RoFormer family is already
covered by the 4-stem / 6-stem / Mega 53 entries.

## Methodology

- **SDR per stem via museval (BSS Eval v4)**, same definition as
  `benchmarks.md`; `mir_eval` as cross-check. No home-made metric. Aggregates:
  mean + median + N per model.
- **Stem mapping** (`bench/stem_mapping.py`): each MoisesDB reference stem maps
  to the sum of the model stems that honestly correspond, with a justification
  comment per entry. A reference stem with no counterpart is **N/A, never
  imputed** — N/A cells are structural, not missing data.
- **Macro mean**: per excerpt, mean over that model's comparable stems; then
  mean/median/N over the MoisesDB excerpts. MAESTRO excerpts (piano solo) are a
  control scored on the piano stem only, outside the macro mean.
- **Bonus**: Mega 53 `keys` SDR against the MoisesDB `piano` reference on
  piano-active excerpts — reported separately, outside the macro mean.
- RTF = wall time / audio duration (see benchmarks.md). Measured on M4/MPS.

## Results

<!-- BENCH-RESULTS:START -->

Auto-generated from `.workspace/bench/aggregates/` — do not edit by hand.

| model | vocals | drums | bass | guitar | piano | percussion | other | macro mean | N (macro, MoisesDB) | N cells | mean RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bs_roformer_6stem | 13.28 | 12.45 | 15.58 | 7.81 | 6.04 | N/A | 0.19 | 9.34 | 12 | 22 | 1.21 |
| demucs_v4 | 9.83 | 10.67 | 13.62 | N/A | N/A | N/A | -12.96 | 5.29 | 12 | 22 | 0.30 |
| demucs_v4_6s | 9.96 | 10.68 | 13.53 | 2.34 | -3.00 | N/A | -8.81 | 4.39 | 12 | 22 | 0.25 |
| bs_roformer_4stem_musdb | 12.32 | 11.69 | 12.87 | N/A | N/A | N/A | -12.56 | 6.08 | 12 | 22 | 3.30 |
| mel_band_roformer_4stem_musdb | 11.76 | 10.44 | 11.47 | N/A | N/A | N/A | -12.45 | 5.31 | 12 | 22 | 4.81 |
| mvsep_mega_53 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A (MAESTRO only) | 10 | 9.43 |

N/A = the model has no honest counterpart for that reference stem (see the mapping table in this doc); the macro mean is computed over comparable stems only, per excerpt then over excerpts.

Bonus — `keys` stem of mvsep_mega_53 vs the `piano` reference on MAESTRO piano-solo excerpts (reference = the mixture itself): mean 28.61 dB, median 35.67 dB, N=10.

<!-- BENCH-RESULTS:END -->

## Reading guide

- Compare on the **macro mean** and on the per-stem cells models share
  (vocals/drums/bass/other for all; guitar/piano only for the RoFormers).
- The `other` column is not comparable across taxonomies: 4-stem models dump
  everything unmatched (guitar, piano, keys...) into a residual that the
  reference split scores harshly. Trust vocals/drums/bass and the macro mean,
  not `other`.
- **Null vs gain**: the Mega 53 upgrade hypothesis was a `keys`/keyboard gain
  at the cost of 1.3 GB and higher RTF. The null (keep the 6-stem) holds: no
  macro gain (not even computable: MoisesDB cells OOM), RTF ~8× the 6-stem,
  and the `keys` stem loses on the piano control. The decision needs exactly
  the three recorded columns: macro mean, mean RTF, checkpoint size.
