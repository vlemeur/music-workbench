"""Slow test: validate STEM_TO_MT3_GROUPS against the real muscriptor package.

Requires the muscriptor extra; skipped cleanly when it is not installed.
"""

from __future__ import annotations

import pytest

from music_workbench.transcription import STEM_TO_MT3_GROUPS

pytestmark = pytest.mark.slow

muscriptor = pytest.importorskip("muscriptor", reason="muscriptor extra not installed")


def test_every_mapped_group_exists_in_mt3_full_plus() -> None:
    import importlib

    mt3 = importlib.import_module("muscriptor.tokenizer.mt3")
    valid = set(mt3.MT3_FULL_PLUS_GROUP_NAMES)
    assert len(valid) == 35
    for stem, groups in STEM_TO_MT3_GROUPS.items():
        for group in groups:
            assert group in valid, f"stem {stem}: unknown MT3 group {group!r}"


def test_mapping_covers_all_35_groups_exactly_once() -> None:
    import importlib

    mt3 = importlib.import_module("muscriptor.tokenizer.mt3")
    all_groups = [g for groups in STEM_TO_MT3_GROUPS.values() for g in groups]
    assert sorted(all_groups) == sorted(mt3.MT3_FULL_PLUS_GROUP_NAMES)
