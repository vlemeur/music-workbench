"""Registry of the public MSST checkpoints supported by the vendored forward.

Provenance and licenses are documented per entry. Weights are never committed:
they are downloaded by ``scripts/download_msst_checkpoints.py`` into the
git-ignored ``.cache/msst/models/`` directory.

- ``bs_roformer_4stem_musdb18``: BS-RoFormer 4-stem (bass/drums/other/vocals),
  ``model_bs_roformer_ep_17_sdr_9.6568.ckpt`` + ``config_bs_roformer_384_8_2_485100.yaml``,
  from the official MSST ``docs/pretrained_models.md`` table, served as GitHub
  release assets of ZFTurbo/Music-Source-Separation-Training (release v1.0.12).
  License: MIT (MSST repository, (c) ZFTurbo / MVSep).

- ``mvsep_bs_roformer_6stem``: BS-RoFormer SW "BS Roformer Multi"
  (vocals/bass/drums/guitar/piano/other), the 6-stem model served by MVSep at
  https://mvsep.com/algorithms/77 (MVSep is run by the MSST author). MVSep does
  not publish a freely downloadable weight file with a stated license: the
  checkpoint circulates as ``BS-Rofo-SW-Fixed.ckpt`` through third-party
  Hugging Face mirrors whose license is unknown (tracked upstream in
  ZFTurbo/Music-Source-Separation-Training issue #248). The registry therefore
  points at a content-pinned mirror (sha256-verified by the download script)
  and the download still requires an explicit ``--accept-unknown-license``.

- ``mvsep_mega_53stem``: "MVSep Mega 53 stems" (53 output stems, incl. a
  dedicated ``keys`` stem), official MSST release v1.0.21 assets
  (``mvsep_mega_model_bs_roformer_53_stems_v1.ckpt`` + yaml). Same BS-RoFormer
  architecture, so the vendored forward runs it unchanged. License: MIT, like
  the whole MSST repository. ~1.3 GB. GitHub release assets publish no sha256
  oid, so the entry is size-pinned and the download script records the sha256
  sidecar after transfer (same policy as the other entries).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Local, git-ignored cache for checkpoints + configs (see AGENTS.md).
MODEL_CACHE_DIR: Path = Path(".cache") / "msst" / "models"

MSST_REPO: str = "https://github.com/ZFTurbo/Music-Source-Separation-Training"
MSST_LICENSE_URL: str = f"{MSST_REPO}/blob/main/LICENSE"
MSST_PRETRAINED_DOC: str = f"{MSST_REPO}/blob/main/docs/pretrained_models.md"


@dataclass(frozen=True)
class CheckpointSpec:
    """One downloadable MSST checkpoint (+ its training config yaml)."""

    spec_id: str
    arch: str  # "bs_roformer" | "mel_band_roformer"
    num_stems: int
    ckpt_url: str | None
    config_url: str | None
    ckpt_filename: str
    config_filename: str
    license: str
    license_url: str | None
    provenance: str
    requires_license_acceptance: bool = False
    # Content hashes from the Hugging Face LFS pointers (authoritative oids),
    # cross-verified by openmirlab/bs-roformer-infer against two independent
    # downloads. Used by scripts/download_msst_checkpoints.py to verify bytes.
    ckpt_sha256: str | None = None
    ckpt_size: int | None = None
    # Official release served as a split zip (part.001 + part.002): the
    # downloader fetches every part, joins them and extracts the inner .ckpt.
    ckpt_url_parts: tuple[str, ...] | None = None
    # Size of the joined split-zip archive (used to recognize an already-joined
    # archive on disk); ckpt_size is the size of the EXTRACTED .ckpt.
    ckpt_archive_size: int | None = None
    config_sha256: str | None = None
    config_size: int | None = None


CHECKPOINTS: dict[str, CheckpointSpec] = {
    "bs_roformer_4stem_musdb18": CheckpointSpec(
        spec_id="bs_roformer_4stem_musdb18",
        arch="bs_roformer",
        num_stems=4,
        ckpt_url=(f"{MSST_REPO}/releases/download/v1.0.12/model_bs_roformer_ep_17_sdr_9.6568.ckpt"),
        config_url=(
            f"{MSST_REPO}/releases/download/v1.0.12/config_bs_roformer_384_8_2_485100.yaml"
        ),
        ckpt_filename="model_bs_roformer_ep_17_sdr_9.6568.ckpt",
        config_filename="config_bs_roformer_384_8_2_485100.yaml",
        license="MIT",
        license_url=MSST_LICENSE_URL,
        provenance=(
            "MSST docs/pretrained_models.md, 'Multi-stem models (MUSDB18HQ)' table "
            "(MUSDB test avg SDR 9.65: bass 8.48, drums 11.61, vocals 11.08, other 7.44). "
            "Weights (c) ZFTurbo, released under the MIT license of the MSST repository."
        ),
        ckpt_sha256="3e9daecd70aaed5b5a0d1f861cc4d77eaa45afb3fc6301b1cf32c1be0f5868fb",
        ckpt_size=527_385_512,
        config_sha256="d8afb980318d0c08b9c2e24a7adc00d4f3150320c127a7e4de861800d1321939",
        config_size=4566,
    ),
    "mvsep_bs_roformer_6stem": CheckpointSpec(
        spec_id="mvsep_bs_roformer_6stem",
        arch="bs_roformer",
        num_stems=6,
        # No official freely-downloadable file with a stated license (MSST
        # issue #248): default to the content-pinned mirror (sha256 below);
        # --six-stem-url/--six-stem-config-url still override it, and the
        # download requires --accept-unknown-license.
        # Live mirrors verified to carry the pinned LFS oid (sha256 above):
        # Acapellas/BS-RoFormer-SW-6stem-ckpt (default), koidn/BS-RoFormer-SW-6stem,
        # FractalSurfer/BS-RoFormer-SW-6stem. energ jazzer/BS-ROFO-SW-Fixed now 401s.
        ckpt_url=(
            "https://huggingface.co/Acapellas/BS-RoFormer-SW-6stem-ckpt/resolve/main/BS-Rofo-SW-Fixed.ckpt"
        ),
        config_url=(
            "https://huggingface.co/Acapellas/BS-RoFormer-SW-6stem-ckpt/resolve/main/BS-Rofo-SW-Fixed.yaml"
        ),
        ckpt_filename="BS-Rofo-SW-Fixed.ckpt",
        config_filename="BS-Rofo-SW-Fixed.yaml",
        license="unknown",
        license_url=None,
        provenance=(
            "MVSep official algorithm page https://mvsep.com/algorithms/77 "
            "('BS Roformer Multi', 6 stems: vocals, bass, drums, guitar, piano, other; "
            "Multisong SDR: vocals 11.30, bass 14.62, drums 14.11, guitar 9.05, "
            "piano 7.83, other 8.71). MVSep is operated by the MSST author (ZFTurbo), "
            "but the weight file itself is only available through third-party mirrors "
            "of unstated license. A content-pinned mirror (sha256 below) is suggested "
            "in the README runbook."
        ),
        requires_license_acceptance=True,
        ckpt_sha256="24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e",
        ckpt_size=699_412_152,
        config_sha256="f9fada9f94e5ba2d2e4600196299459294bc5f532b314c209cc156ac63e4329b",
        config_size=4613,
    ),
    "mvsep_mega_53stem": CheckpointSpec(
        spec_id="mvsep_mega_53stem",
        arch="bs_roformer",
        num_stems=53,
        ckpt_url=(
            f"{MSST_REPO}/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems_v1.ckpt"
        ),
        config_url=(
            f"{MSST_REPO}/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems.yaml"
        ),
        ckpt_filename="mvsep_mega_model_bs_roformer_53_stems_v1.ckpt",
        config_filename="mvsep_mega_model_bs_roformer_53_stems.yaml",
        license="MIT",
        license_url=MSST_LICENSE_URL,
        provenance=(
            "Official MSST release v1.0.21 'MVSep Mega 53 Stems model' "
            "(https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21), "
            "the model served by MVSep as 'mega' (https://mvsep.com), one pass, 53 stems "
            "(training.instruments of the shipped yaml, incl. 'keys'). Released under the "
            "MIT license of the MSST repository. GitHub release assets publish no sha256 "
            "oid: the entry is size-pinned and the downloader writes a sha256 sidecar."
        ),
        ckpt_sha256=None,  # no published oid for GitHub release assets; size-pinned
        ckpt_size=1_368_919_887,
        config_sha256="7e198062a251587088adb91215a4f44ab59e67bd62fcc805cf54d6e7dfc51103",
        config_size=4184,
    ),
    "mel_band_roformer_4stem_musdb": CheckpointSpec(
        spec_id="mel_band_roformer_4stem_musdb",
        arch="mel_band_roformer",
        num_stems=4,
        # Mel-Band RoFormer 4-stem MUSDB (ep_5, SDR 8.9443), official MSST
        # release v1.0.11. The weight file is distributed as a split zip
        # (ckpt_url_parts); the config is a plain yaml asset.
        ckpt_url=None,
        ckpt_url_parts=(
            f"{MSST_REPO}/releases/download/v1.0.11/model_mel_band_roformer_ep_5_sdr_8.9443.zip.001",
            f"{MSST_REPO}/releases/download/v1.0.11/model_mel_band_roformer_ep_5_sdr_8.9443.zip.002",
        ),
        config_url=(
            f"{MSST_REPO}/releases/download/v1.0.11/"
            "model_mel_band_roformer_ep_5_sdr_8.9443_config_mel_384_8_4_485100_big_fft_4096_skip_connect.yaml"
        ),
        ckpt_filename="model_mel_band_roformer_ep_5_sdr_8.9443.ckpt",
        config_filename=(
            "model_mel_band_roformer_ep_5_sdr_8.9443"
            "_config_mel_384_8_4_485100_big_fft_4096_skip_connect.yaml"
        ),
        license="MIT",
        license_url=MSST_LICENSE_URL,
        provenance=(
            "Official MSST release v1.0.11 asset (Mel-Band RoFormer 4-stem MUSDB18-HQ, "
            "training.instruments: drums/bass/other/vocals, num_stems: 4), MIT license of "
            "the MSST repository. Weight file published as split zip (2 parts, ~3.5 GB "
            "total); no sha256 oid published for release assets -> size-pinned, sha256 "
            "sidecar written after the parts are concatenated."
        ),
        ckpt_sha256=None,
        ckpt_size=3_764_045_764,  # extracted .ckpt (the joined zip is 3_495_483_322)
        ckpt_archive_size=2_097_152_000 + 1_398_331_322,
        config_sha256=None,
        config_size=4080,
    ),
}


def get_spec(spec_id: str) -> CheckpointSpec:
    try:
        return CHECKPOINTS[spec_id]
    except KeyError:
        raise ValueError(
            f"Unknown checkpoint spec: {spec_id!r}. Available: {', '.join(sorted(CHECKPOINTS))}"
        ) from None
