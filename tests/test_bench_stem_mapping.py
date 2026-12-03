"""Unit tests for the MoisesDB -> model stem mapping (the anti-fake-numbers table)."""

from __future__ import annotations

import pytest

from music_workbench.bench.registry import MODELS
from music_workbench.bench.stem_mapping import (
    KEYS_BONUS,
    MEGA53_STEMS,
    MEGA53_UNSCORED_STEMS,
    MOISESDB_REF_STEMS,
    STEM_MAPPING,
    comparable_ref_stems,
    model_estimate_stems,
    validate_mapping,
)


def test_every_registry_model_has_a_mapping() -> None:
    for model_id in MODELS:
        if MODELS[model_id].task == "separation":
            assert model_id in STEM_MAPPING, model_id


def test_mapping_covers_all_reference_stems() -> None:
    for model_id, mapping in STEM_MAPPING.items():
        assert set(mapping) == set(MOISESDB_REF_STEMS), model_id


def test_mapping_only_names_real_model_stems() -> None:
    for model_id, spec in MODELS.items():
        if spec.task == "separation":
            validate_mapping(model_id, spec.stems)  # raises on unknown stems


def test_demucs_is_four_stems_only() -> None:
    assert comparable_ref_stems("demucs_v4") == ("vocals", "drums", "bass", "other")
    assert model_estimate_stems("demucs_v4", "piano") is None  # N/A, not fudged


def test_mega53_covers_more_but_not_other() -> None:
    comparable = comparable_ref_stems("mvsep_mega_53")
    assert "piano" in comparable and "percussion" in comparable and "guitar" in comparable
    assert model_estimate_stems("mvsep_mega_53", "other") is None  # no residual output
    # the keys bonus stem exists in the mega taxonomy and is excluded from the
    # scored mapping (reported separately)
    assert KEYS_BONUS["model_stem"] in MEGA53_STEMS
    assert KEYS_BONUS["model_stem"] not in MEGA53_UNSCORED_STEMS


def test_mega53_unscored_stems_are_the_unscored_rest() -> None:
    scored = {s for m in STEM_MAPPING["mvsep_mega_53"].values() if m for s in m}
    assert set(MEGA53_STEMS) == scored | set(MEGA53_UNSCORED_STEMS) | {KEYS_BONUS["model_stem"]}
    assert len(MEGA53_STEMS) == 53


def test_unknown_model_or_stem_raises() -> None:
    with pytest.raises(ValueError, match="No mapping"):
        model_estimate_stems("nope", "vocals")
    with pytest.raises(ValueError, match="No mapping"):
        model_estimate_stems("demucs_v4", "trumpet")
