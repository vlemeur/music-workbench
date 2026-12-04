"""Stem mapping: MoisesDB reference taxonomy -> each model's own stem names.

This table is where wrong benchmark numbers would hide, so every entry is
explicit and justified. The rule: for each MoisesDB *reference* stem we name
the model stems that are summed to form the estimate. A reference stem with no
honest counterpart in a model maps to ``None`` -> reported as N/A, never
fudged (see docs/bench/separation.md, "Comparability methodology").

MoisesDB v0.1 reference taxonomy (per track): bass, drums, guitar, percussion,
piano, vocals (+ "other" = mix minus the named stems, a residual, not a real
source). MAESTRO excerpts are piano solo: the mixture itself is the piano
reference (control set).
"""

from __future__ import annotations

# Reference stems scored on MoisesDB excerpts, in table order. "other" is the
# residual of the mix minus the named stems (same convention as the existing
# docs/bench/benchmarks.md bench).
MOISESDB_REF_STEMS: tuple[str, ...] = (
    "vocals",
    "drums",
    "bass",
    "guitar",
    "piano",
    "percussion",
    "other",
)

# The 53 output stems of MVSep Mega 53 (MSST release v1.0.21 config
# mvsep_mega_model_bs_roformer_53_stems.yaml, training.instruments, order kept).
MEGA53_STEMS: tuple[str, ...] = (
    "accordion",
    "acoustic-guitar",
    "back-vocal",
    "banjo",
    "bass",
    "bassoon",
    "bells",
    "bowed_strings",
    "brass",
    "cello",
    "clarinet",
    "congas",
    "digital-piano",
    "dobro",
    "double-bass",
    "drums",
    "electric-guitar",
    "flute",
    "french-horn",
    "glockenspiel",
    "guitar",
    "harmonica",
    "harp",
    "harpsichord",
    "hh",
    "keys",
    "kick",
    "lead-vocal",
    "mandolin",
    "marimba",
    "oboe",
    "organ",
    "percussion",
    "piano",
    "saxophone",
    "sitar",
    "snare",
    "strings",
    "synth",
    "tambourine",
    "timpani",
    "toms",
    "triangle",
    "trombone",
    "trumpet",
    "tuba",
    "ukulele",
    "viola",
    "violin",
    "vocal",
    "wind",
    "wind-chimes",
    "woodwind",
)

# model_id -> {reference stem -> model stems summed for the estimate}.
# None means: no honest counterpart -> N/A cell in the table.
# The three 4-stem models (demucs_v4, bs_roformer_4stem_musdb,
# mel_band_roformer_4stem_musdb) share the MUSDB taxonomy
# (vocals/drums/bass/other): no guitar/piano/percussion output -> N/A for
# those reference stems ("other" absorbs them, as in docs/bench/benchmarks.md).
FOUR_STEM_MAPPING: dict[str, tuple[str, ...] | None] = {
    "vocals": ("vocals",),
    "drums": ("drums",),
    "bass": ("bass",),
    "guitar": None,
    "piano": None,
    "percussion": None,
    "other": ("other",),
}

STEM_MAPPING: dict[str, dict[str, tuple[str, ...] | None]] = {
    "demucs_v4": dict(FOUR_STEM_MAPPING),
    # htdemucs_6s has the same 6 outputs as the 6-stem RoFormer.
    "demucs_v4_6s": {
        "vocals": ("vocals",),
        "drums": ("drums",),
        "bass": ("bass",),
        "guitar": ("guitar",),
        "piano": ("piano",),
        "percussion": None,
        "other": ("other",),
    },
    "bs_roformer_4stem_musdb": dict(FOUR_STEM_MAPPING),
    "mel_band_roformer_4stem_musdb": dict(FOUR_STEM_MAPPING),
    # BS-RoFormer 6-stem (MVSep 'BS Roformer Multi'): same 4 stems plus guitar
    # and piano as first-class outputs. MoisesDB "percussion" has no output
    # (it lands in "other") -> N/A, same convention as docs/bench/benchmarks.md.
    "bs_roformer_6stem": {
        "vocals": ("vocals",),
        "drums": ("drums",),
        "bass": ("bass",),
        "guitar": ("guitar",),
        "piano": ("piano",),
        "percussion": None,
        "other": ("other",),
    },
    # MVSep Mega 53: fine-grained taxonomy. Justifications per reference stem:
    "mvsep_mega_53": {
        # MoisesDB "vocals" = all sung parts; mega splits them into lead /
        # backing / generic vocal -> sum all three.
        "vocals": ("lead-vocal", "back-vocal", "vocal"),
        # MoisesDB "drums" = the drum kit; mega splits kit pieces out
        # (kick/snare/hh/toms) plus a "drums" bus -> sum them.
        "drums": ("drums", "kick", "snare", "hh", "toms"),
        # MoisesDB "bass" covers electric and acoustic/double bass.
        "bass": ("bass", "double-bass"),
        # MoisesDB "guitar" covers all guitar-family plucked strings.
        "guitar": (
            "guitar",
            "acoustic-guitar",
            "electric-guitar",
            "banjo",
            "dobro",
            "mandolin",
            "ukulele",
        ),
        # MoisesDB "piano" covers acoustic/electric keyboard; mega has
        # piano / digital-piano / harpsichord. "keys" (synth keys) and "organ"
        # are deliberately NOT folded in here: "keys" gets its own bonus SDR
        # against the piano reference (keyboard-player use case), and organ is
        # a distinct instrument -> left out of the piano estimate.
        "piano": ("piano", "digital-piano", "harpsichord"),
        # MoisesDB "percussion" = non-kit percussion; map mega's percussion bus
        # + hand percussion. Marimba/glockenspiel stay out (pitched).
        "percussion": (
            "percussion",
            "congas",
            "tambourine",
            "triangle",
            "bells",
            "wind-chimes",
        ),
        # No residual "other" output in the 53-stem model -> N/A; the macro
        # mean is computed over comparable stems only (see report).
        "other": None,
    },
}

# Bonus metric (keyboard-player use case): mega "keys" stem scored against the
# MoisesDB "piano" reference on excerpts whose piano stem is active. Reported
# separately, never mixed into the macro mean.
KEYS_BONUS = {"model_id": "mvsep_mega_53", "model_stem": "keys", "reference_stem": "piano"}

# Mega53 stems intentionally NOT scored: MoisesDB has no reference for
# orchestral/wind/strings/synth sources. Listing them here documents that the
# omission is deliberate, not an oversight.
MEGA53_UNSCORED_STEMS: tuple[str, ...] = tuple(
    s
    for s in MEGA53_STEMS
    if s not in {t for m in STEM_MAPPING["mvsep_mega_53"].values() if m for t in m}
    and s != KEYS_BONUS["model_stem"]
)


def model_estimate_stems(model_id: str, ref_stem: str) -> tuple[str, ...] | None:
    """Model stems summed for ``ref_stem``'s estimate, or None for N/A."""
    try:
        return STEM_MAPPING[model_id][ref_stem]
    except KeyError:
        raise ValueError(
            f"No mapping for model {model_id!r}, reference stem {ref_stem!r}. "
            f"Known models: {sorted(STEM_MAPPING)}, reference stems: {MOISESDB_REF_STEMS}"
        ) from None


def comparable_ref_stems(model_id: str) -> tuple[str, ...]:
    """Reference stems the model can be honestly scored on (non-None mapping)."""
    return tuple(s for s in MOISESDB_REF_STEMS if model_estimate_stems(model_id, s) is not None)


def validate_mapping(model_id: str, model_stems: tuple[str, ...]) -> None:
    """Fail loudly if a mapping names a stem the model does not emit."""
    unknown = {s for m in STEM_MAPPING[model_id].values() if m for s in m} - set(model_stems)
    if unknown:
        raise ValueError(f"Mapping for {model_id!r} names unknown model stems: {sorted(unknown)}")
