"""Slow tests: model loading through the vendored forward (needs checkpoints).

Excluded from `just test` (CI has no checkpoints/datasets); run with
`just test-all` on a machine where `just download-msst-checkpoints` has been
launched by the user.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from music_workbench.bench.registry import MODELS
from music_workbench.bench.stem_mapping import MEGA53_STEMS, validate_mapping
from music_workbench.separation.bs_roformer_backend import (
    BS_ROFORMER_MODELS,
    BS_ROFORMER_STEMS,
    checkpoint_paths,
    missing_prerequisites,
)
from music_workbench.separation.msst_forward import (
    get_spec,
    instruments_from_config,
    load_config,
    model_type_from_config,
)


@pytest.mark.slow
def test_mega53_spec_is_mit_and_size_pinned() -> None:
    spec = get_spec("mvsep_mega_53stem")
    assert spec.license == "MIT"
    assert spec.arch == "bs_roformer"
    assert spec.num_stems == 53
    assert spec.ckpt_size == 1_368_919_887
    assert spec.ckpt_url is not None and "v1.0.21" in spec.ckpt_url
    assert spec.config_sha256 is not None  # config yaml content-pinned


@pytest.mark.slow
def test_mega53_registered_as_app_model() -> None:
    assert "mvsep_mega_53stem" in BS_ROFORMER_MODELS
    assert tuple(BS_ROFORMER_STEMS["mvsep_mega_53stem"]) == MEGA53_STEMS
    validate_mapping("mvsep_mega_53", tuple(BS_ROFORMER_STEMS["mvsep_mega_53stem"]))
    assert MODELS["mvsep_mega_53"].model_name == "mvsep_mega_53stem"


@pytest.mark.slow
def test_mega53_config_builds_bs_roformer_with_53_stems(tmp_path: Path) -> None:
    spec = get_spec("mvsep_mega_53stem")
    ckpt, config = checkpoint_paths(spec)
    if missing_prerequisites(spec.spec_id):
        pytest.skip("checkpoints not downloaded (user-run: just download-msst-checkpoints)")
    cfg = load_config(config)
    assert model_type_from_config(cfg) == "bs_roformer"
    assert tuple(instruments_from_config(cfg)) == MEGA53_STEMS
    assert Path(ckpt).exists()
