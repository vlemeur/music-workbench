"""Mapping from separation stems to MuScriptor MT3_FULL_PLUS instrument groups.

The 35 group names are validated against ``muscriptor.tokenizer.mt3``
``MT3_FULL_PLUS_GROUP_NAMES`` by tests/test_transcription_mt3_mapping.py (slow,
skipped when the muscriptor extra is absent).
"""

from __future__ import annotations

# Each stem maps to the MT3 groups it can plausibly contain. "other" is the
# residual stem of the separation: every pitched/percussive group that has no
# dedicated stem. "voice" is deliberately excluded from "other" because the
# "vocals" stem already owns it; drums/piano/guitar/bass likewise have their own
# stems, so conditioning "other" on them would only mask what the separation
# already isolated. synth_lead/synth_pad stay in "other" (no synth stem exists).
STEM_TO_MT3_GROUPS: dict[str, tuple[str, ...]] = {
    "piano": ("acoustic_piano", "electric_piano", "organ"),
    "guitar": ("acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"),
    "bass": ("acoustic_bass", "electric_bass"),
    "drums": ("drums",),
    "vocals": ("voice",),
    "other": (
        "chromatic_percussion",
        "violin",
        "viola",
        "cello",
        "contrabass",
        "orchestral_harp",
        "timpani",
        "string_ensemble",
        "synth_strings",
        "orchestra_hit",
        "trumpet",
        "trombone",
        "tuba",
        "french_horn",
        "brass_section",
        "soprano_and_alto_sax",
        "tenor_sax",
        "baritone_sax",
        "oboe",
        "english_horn",
        "bassoon",
        "clarinet",
        "flutes",
        "synth_lead",
        "synth_pad",
    ),
}

STEMS: tuple[str, ...] = tuple(STEM_TO_MT3_GROUPS.keys())


def mt3_groups_for_stem(stem: str) -> list[str]:
    """Return the MT3 conditioning groups for a separation stem name."""
    try:
        return list(STEM_TO_MT3_GROUPS[stem])
    except KeyError:
        raise ValueError(f"Unknown stem {stem!r}; known stems: {', '.join(STEMS)}") from None
