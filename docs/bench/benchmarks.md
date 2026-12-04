# 📈 Benchmarks

Technical benchmark documentation for Music Workbench: metric definitions and
published references. For usage of the app itself, see the [main README](../../README.md).

The only decision benchmark is the manifest-level one in
[**separation.md**](separation.md) (results under the git-ignored
`.workspace/bench/`). All benchmark runs are heavy (model weights, datasets,
GPU-scale compute) and must be launched by the user, never from an agent
session (see [AGENTS.md](../../AGENTS.md)); datasets, weights and caches land
under the git-ignored `.cache/`.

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

### Label agreement — exact-label frame accuracy (chord benchmarks)

For chord detection, `scripts/bench_chords.py` reports per-backend runtime and
label statistics; label agreement between two annotations is the exact-label
frame accuracy, sampled every $\Delta t = 0.1$ s:

$$
\mathrm{LA} = \frac{N_{\mathrm{match}}}{N_{\mathrm{total}}}
$$

with $N_{\mathrm{match}}$ the number of frames where predicted and reference
labels are identical and $N_{\mathrm{total}}$ the total number of frames.
This is a local agreement metric, **not** the standard chord symbol recall.

### CSR — chord symbol recall (via `mir_eval.chord`, chord decision bench C2)

The standard CSR samples both annotations per segment (majority label) and
compares them, with variants Exact / MajMin / Mirel2010 etc., as implemented by
`mir_eval.chord`:

$$
\mathrm{CSR} = \frac{N_{\mathrm{match}}}{N_{\mathrm{total}}}
$$

with $N_{\mathrm{match}}$ the number of segments whose predicted and reference
labels agree under the chosen variant. The chord decision benchmark (C2) will
report CSR via `mir_eval.chord`; the local frame-accuracy metric above is only
a quick runtime/statistics aid for `just bench-chords` and is not CSR.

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
  backend and model, per the manifest-level decision benchmark in
  [separation.md](separation.md) (N=12 MoisesDB + 10 MAESTRO control): the
  6-stem MVSep checkpoint wins on every shared stem (macro SDR 9.34 dB, RTF
  ≈ 1.2 on MPS). Demucs v4 (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`) stays
  available as a faster alternative (RTF ≈ 0.3 on MPS, −4 dB macro) via
  demucs-infer, in-process. ChordMini is the current large-vocabulary chord
  SOTA with usable weights; Madmom is kept as a reference baseline.

---

## Local tools

### Chord detection backends — `just bench-chords` (superseded by the C2 chord bench)

```bash
just bench-chords song.wav                          # all backends
just bench-chords song.wav --backend madmom --backend chordmini_btc
```

Runs each chord backend on one WAV and prints runtime, segment count and
unique-label count per backend (exact-label frame agreement, see the metrics
section above — not CSR). Kept as a quick runtime/statistics tool; the chord
**decision** benchmark (C2) will replace it and report CSR via
`mir_eval.chord`.
