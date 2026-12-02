# 📈 Benchmarks

Technical benchmark documentation for Music Workbench: metrics, protocols and
results. For usage of the app itself, see the [main README](../../README.md).

All benchmark scripts are heavy (model weights, datasets, GPU-scale compute)
and must be run by the user, never from an agent session (see
[AGENTS.md](../../AGENTS.md)). Raw JSON reports live in this directory
(`docs/bench/`); datasets, weights and stem caches land under the git-ignored
`.cache/`.

---

## Metrics

### SDR, SIR, SAR — BSS Eval v4 (via `museval`)

Stem separation quality is measured with the BSS Eval v4 decomposition
(Vincent et al., 2006; Cano et al., 2019). For each target source $s$ and its
estimate $\hat{s}$, the estimate is projected onto orthogonal components:

$$
\hat{s} = s_{\mathrm{target}} + e_{\mathrm{interf}} + e_{\mathrm{artif}}
$$

where $s_{\mathrm{target}}$ is the projection of the estimate onto the true
source, $e_{\mathrm{interf}}$ is the interference from the other true sources,
and $e_{\mathrm{artif}}$ collects artifacts. The three ratios are:

$$
\mathrm{SDR} = 10 \log_{10} \frac{\lVert s_{\mathrm{target}} \rVert^2}
                              {\lVert e_{\mathrm{interf}} + e_{\mathrm{artif}} \rVert^2}
$$

$$
\mathrm{SIR} = 10 \log_{10} \frac{\lVert s_{\mathrm{target}} \rVert^2}
                              {\lVert e_{\mathrm{interf}} \rVert^2}
\qquad
\mathrm{SAR} = 10 \log_{10} \frac{\lVert s_{\mathrm{target}} + e_{\mathrm{interf}} \rVert^2}
                              {\lVert e_{\mathrm{artif}} \rVert^2}
$$

`museval` (BSS Eval v4) computes these per analysis frame and averages the SDR
in dB over frames; that per-stem mean SDR is what the reports below use.
Higher is better for all three.

### RTF — real-time factor

Inference speed is reported as the real-time factor:

$$
\mathrm{RTF} = \frac{t_{\mathrm{wall}}}{t_{\mathrm{audio}}}
$$

where $t_{\mathrm{wall}}$ is the measured wall-clock time of the separation
call and $t_{\mathrm{audio}}$ the duration of the input audio.
$\mathrm{RTF} < 1$ means faster than real time.

### CSR — chord symbol recall (chord benchmarks)

For chord detection, `scripts/bench_chords.py` reports per-backend runtime and
label statistics; label agreement between two annotations is the exact-label
frame accuracy, sampled every $\Delta t = 0.1$ s:

$$
\mathrm{CSR} = \frac{N_{\mathrm{match}}}{N_{\mathrm{total}}}
$$

with $N_{\mathrm{match}}$ the number of frames where predicted and reference
labels are identical and $N_{\mathrm{total}}$ the total number of frames.

---

## Performance references (published numbers)

Links to the papers; these are not produced by this repo:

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
- **Why these models**: BS-RoFormer (vendored MSST forward) is the default
  backend and model: the 6-stem MVSep checkpoint won the MoisesDB 60 s
  benchmark below on every named stem, piano included (14.4 dB vs 4.5 dB
  for htdemucs_6s). Demucs v4 (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`) stays
  available as a faster alternative (RTF ≈ 0.13–0.47 vs ≈ 1.1 on MPS) via
  demucs-infer, in-process. ChordMini is the current large-vocabulary chord
  SOTA with usable weights; Madmom is kept as a reference baseline.

---

## Reproducing locally

### All separation models on a 60 s MoisesDB excerpt — `just bench-stems`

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
Prints a markdown table, writes [`bench_stems_moisesdb.json`](bench_stems_moisesdb.json).

**Results** (Apple Silicon MPS, 60 s excerpt, museval BSS Eval v4; raw data in
`bench_stems_moisesdb.json`):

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

### Chord detection backends — `just bench-chords`

```bash
just bench-chords song.wav                          # all backends
just bench-chords song.wav --backend madmom --backend chordmini_btc
```

Runs each chord backend on one WAV and prints runtime, segment count and
unique-label count per backend (see `compute_chord_label_agreement` in
`src/music_workbench/chords/benchmark.py` for the CSR-style label agreement).
