# Separation benchmark (mission C1)

Exhaustive comparison of the 3 app separation candidates on a versioned
manifest. Pattern follows [benchmarks.md](benchmarks.md); raw per-cell JSON and
aggregates live under the git-ignored `.workspace/bench/`, datasets and weights
under `.cache/`. Runs are launched by the user only:

```bash
uv run python scripts/download_eval_data.py          # eval excerpts (heavy, idempotent)
just download-msst-checkpoints                       # BS-RoFormer checkpoints incl. Mega 53
just bench-separation                                # the matrix; resumes on rerun
```

## Manifest

`src/music_workbench/bench/manifests/separation_v1.json` (versioned, committed):

- **12 MoisesDB v0.1 excerpts**, 60 s cut from the middle of each track. The
  canonical draw (seed 20240517 over the 88 official benchmark track ids of
  `wearemusicai/moisesdb`, `benchmark/oracle6.csv`) requires the signed archive
  link; the committed manifest lists the 12 locally available tracks that pass
  the density criterion: at least 5 stems active on the 60 s window
  (RMS >= -60 dBFS per stem), verified at excerpt time by
  `scripts/download_eval_data.py` and recorded in each `provenance.json`.
- **10 MAESTRO v3.0.0 excerpts** (piano solo control), 60 s middle cuts, pool =
  `split=test` with 120 s <= duration <= 600 s, same seed.

Both datasets are **CC BY-NC-SA 4.0**: local evaluation only, audio is never
committed (git-ignored under `.cache/eval/`); the manifest carries ids and
sha256 provenance only.

## Models

| model | backend | checkpoint | license | size |
|---|---|---|---|---|
| `bs_roformer_6stem` | vendored MSST forward | MVSep "BS Roformer Multi" (content-pinned mirror) | unknown (accepted via flag) | ~0.7 GB |
| `demucs_v4` | demucs-infer (`htdemucs`) | demucs-infer managed | Apache-2.0 | ~80 MB |
| `demucs_v4_6s` | demucs-infer (`htdemucs_6s`) | demucs-infer managed | Apache-2.0 | ~160 MB |
| `bs_roformer_4stem_musdb` | vendored MSST forward | MSST release v1.0.12 `model_bs_roformer_ep_17_sdr_9.6568.ckpt` | MIT | ~0.5 GB |
| `mel_band_roformer_4stem_musdb` | vendored MSST forward | MSST release **v1.0.11** `model_mel_band_roformer_ep_5_sdr_8.9443` (split zip, 2 parts) | MIT | ~3.5 GB |
| `mvsep_mega_53` | vendored MSST forward | MSST release **v1.0.21** `mvsep_mega_model_bs_roformer_53_stems_v1.ckpt` + yaml | MIT (MSST repo) | **1 368 919 887 B (~1.3 GB)** |

Mega 53 runs in one pass through the same vendored forward
(`training.model_type: bs_roformer` in its config) and emits 53 stems
including a dedicated `keys` stem — the keyboard-player upgrade candidate.

**Documented substitutions** (mission rule: unsourced or license-doubtful
checkpoints are replaced by MSST-compatible ones): TB-RoFormer is not runnable
by the vendored forward (only `bs_roformer` / `mel_band_roformer` archs) ->
replaced by `bs_roformer_4stem_musdb`. BS-RoFormer large (ep_317) is only
available through community mirrors of unstated license -> dropped; the
RoFormer family is already covered by the 4-stem / 6-stem / Mega 53 entries.

## Metric and comparability methodology

- **SDR per stem via museval (BSS Eval v4)** — same definition as
  `benchmarks.md`; `mir_eval` provides a cross-check (`bench.metrics`). No
  home-made metric. Aggregates are mean + median + N per model.
- **Stem mapping** (`bench/stem_mapping.py`): each MoisesDB reference stem
  (vocals, drums, bass, guitar, piano, percussion, other-residual) maps to the
  sum of the model stems that honestly correspond to it, with a justification
  comment per entry. A reference stem with no counterpart is **N/A**, never
  imputed: `demucs_v4` is scored on its 4 stems only; Mega 53 has no residual
  `other` output, so its `other` cell is N/A.
- **Macro mean**: per excerpt, mean over that model's comparable stems; then
  mean/median/N over the 12 MoisesDB excerpts. MAESTRO excerpts (piano solo)
  are a control scored on the piano stem only and stay out of the macro mean.
- **Bonus**: Mega 53 `keys` stem SDR against the MoisesDB `piano` reference on
  excerpts with an active piano stem — reported separately, not in the macro
  mean.

## Results

<!-- BENCH-RESULTS:START -->
_Not run yet — launch `just bench-separation` (user-side, heavy). The table is
rewritten automatically between these markers on every run._
<!-- BENCH-RESULTS:END -->

## Reading guide

- Compare models on the **macro mean (comparable stems)** and on the
  per-stem cells they share (vocals/drums/bass/other for all three; guitar and
  piano only for the two RoFormers). N/A cells are structural, not missing data.
- **Null hypothesis vs gain**: the upgrade hypothesis for Mega 53 is a gain on
  `keys`/keyboard-heavy material at the cost of ~1.3 GB and a higher RTF; the
  null (keep `bs_roformer_6stem` as default) holds if the macro mean does not
  improve and RTF/size regress. The decision table needs exactly the three
  columns the run records per model: macro mean, mean RTF, checkpoint size.
- RTF is wall time / audio duration (see benchmarks.md); on Apple Silicon the
  existing 60 s bench measured RTF ≈ 1.1 for the 6-stem RoFormer and ≈ 0.13
  for `htdemucs` — expect Mega 53 to be several times slower than the 6-stem.
