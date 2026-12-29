from __future__ import annotations

import base64
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from music_workbench.chords.detection import (
    get_chord_detection_backend,
    list_ui_chord_detection_backends,
)
from music_workbench.chords.inspection import (
    ChordSegment,
    extract_wav_clip_bytes,
    load_waveform_for_plot,
    predict_chords_for_stem,
    read_chords_lab,
)
from music_workbench.core import (
    clear_workspace,
    read_text_file,
    safe_filename,
    save_bytes_to_file,
    validate_extension,
)
from music_workbench.live_harmony import query_midi_devices
from music_workbench.live_harmony.chord_detector import ChordDetector
from music_workbench.live_harmony.midi import MIDI_NOTE_TO_NAME, MIDIDeviceQueryResult
from music_workbench.live_harmony.trainer import (
    VISIBLE_MAJOR_KEYS,
    VISIBLE_MINOR_KEYS,
    build_visible_exercises,
    compare_note_sets,
    display_chord_symbol,
    export_live_chord_progression_svg,
    render_detected_voicing_gallery,
    render_played_chord_gallery,
    render_progression_svg,
)
from music_workbench.progress import ProgressCallback
from music_workbench.separation import (
    BS_ROFORMER_MODELS,
    BS_ROFORMER_STEMS,
    DEFAULT_BS_ROFORMER_MODEL,
    DEMUCS_MODELS,
    SEPARATION_BACKENDS,
)
from music_workbench.separation.bs_roformer_backend import missing_prerequisites
from music_workbench.separation.workspace import (
    list_stems_wav,
    mix_all_except,
    read_stems,
    run_split,
    zip_stems,
)
from music_workbench.ui.theme import inject_ui_tweaks, render_theme_toggle

if TYPE_CHECKING:
    from music_workbench.score.model import ScoreResult
    from music_workbench.transcription.models import TranscriptionResult

APP_TITLE: str = "Music Workbench"

WORK_DIR: Path = Path(".workspace")
UPLOAD_DIR: Path = WORK_DIR / "uploads"
OUTPUT_DIR: Path = WORK_DIR / "outputs"

SUPPORTED_EXT: set[str] = {".wav", ".mp3"}

# Model-specific stems for Demucs v4 and BS-RoFormer checkpoints
MODEL_STEMS: dict[str, list[str]] = {
    "htdemucs": ["drums", "bass", "other", "vocals"],
    "htdemucs_ft": ["drums", "bass", "other", "vocals"],
    "htdemucs_6s": ["drums", "bass", "other", "vocals", "guitar", "piano"],
    **BS_ROFORMER_STEMS,
}

BACKEND_MODEL_OPTIONS: dict[str, tuple[str, ...]] = {
    "demucs": DEMUCS_MODELS,
    "bs-roformer": BS_ROFORMER_MODELS,
}

BACKEND_MODEL_LABELS: dict[str, str] = {
    "bs_roformer_4stem_musdb18": "BS-RoFormer 4 stems (MSST, MIT)",
    "mvsep_bs_roformer_6stem": "BS-RoFormer 6 stems (MVSep) — default, best bench SDR",
}

# Default separation backend/model: the MVSep 6-stem BS-RoFormer won the
# MoisesDB 60 s benchmark (README "Benchmark" section), piano SDR included.
DEFAULT_SEP_BACKEND: str = "bs-roformer"
DEFAULT_SEP_MODEL: str = DEFAULT_BS_ROFORMER_MODEL

# Session state keys
SESSION_KEY_STEMS_DIR: str = "stems_dir"
SESSION_KEY_TRACK_NAME: str = "track_name"
SESSION_KEY_ZOOM: str = "zoom_enabled"
SESSION_KEY_ZOOM_RANGE: str = "zoom_range_s"
SESSION_KEY_ZOOM_START_S: str = "zoom_start_s"
SESSION_KEY_ZOOM_END_S: str = "zoom_end_s"
SESSION_KEY_SELECTED_MODEL: str = "selected_model"
SESSION_KEY_SEP_BACKEND: str = "sep_backend"
SESSION_KEY_ACTIVE_WORKSPACE: str = "active_workspace"
SESSION_KEY_CHORD_BACKEND: str = "chord_backend"
SESSION_KEY_CHORD_SINGLE_HAND: str = "chord_single_hand"
SESSION_KEY_ANALYSIS_STEM: str = "analysis_stem"
SESSION_KEY_ANALYSIS_SOURCE: str = "analysis_source"
SESSION_KEY_CHORDS_LAB: str = "chords_lab_name"
SESSION_KEY_TRANSCRIPTION_BACKEND: str = "transcription_backend"
SESSION_KEY_MUSCRIPTOR_MODEL: str = "muscriptor_model"
SESSION_KEY_TRANSCRIPTION_RESULT: str = "transcription_result"
SESSION_KEY_TRANSCRIPTION_SOURCE: str = "transcription_source"
SESSION_KEY_SCORE_RESULT: str = "score_result"

# Live Harmony session state keys
SESSION_KEY_LIVE_NOTES: str = "live_notes"
SESSION_KEY_LIVE_CHORD: str = "live_chord"
SESSION_KEY_LIVE_CHORD_ALTS: str = "live_chord_alts"
SESSION_KEY_LIVE_CONFIDENCE: str = "live_confidence"
SESSION_KEY_LIVE_RUNNING: str = "live_running"
SESSION_KEY_LIVE_THREAD: str = "live_thread"
SESSION_KEY_LIVE_STOP_EVENT: str = "live_stop_event"
SESSION_KEY_LIVE_SNAPSHOT: str = "live_snapshot"
SESSION_KEY_LIVE_ERROR: str = "live_error"
SESSION_KEY_LIVE_CHART: str = "live_chord_chart"
SESSION_KEY_LIVE_CHART_NAME: str = "live_chord_chart_name"
SESSION_KEY_LIVE_CHART_SINGLE_HAND: str = "live_chord_chart_single_hand"
SESSION_KEY_LIVE_CHART_EXPORT_FORMAT: str = "live_chord_chart_export_format"
SESSION_KEY_251_MODE: str = "trainer_251_mode"
SESSION_KEY_251_KEY: str = "trainer_251_key"
SESSION_KEY_251_VARIANT: str = "trainer_251_variant"
SESSION_KEY_251_STEP: str = "trainer_251_step"
SESSION_KEY_251_AUTO_ADVANCE: str = "trainer_251_auto_advance"
SESSION_KEY_251_LAST_MATCHED_STEP: str = "trainer_251_last_matched_step"
SESSION_KEY_251_CHAIN_MODE: str = "trainer_251_chain_mode"
SESSION_KEY_251_CHAIN_KEYS: str = "trainer_251_chain_keys"
SESSION_KEY_251_CHAIN_INDEX: str = "trainer_251_chain_index"
SESSION_KEY_MIDI_SELECTED_DEVICE: str = "live_selected_device"
SESSION_KEY_MIDI_QUERY_CACHE: str = "live_midi_query_cache"
SESSION_KEY_MIDI_QUERY_CACHE_TS: str = "live_midi_query_cache_ts"
SESSION_KEY_AUDIO_SELECTED_DEVICE: str = "live_audio_selected_device"
SESSION_KEY_AUDIO_INPUT_CHANNEL_CONFIG: str = "live_audio_input_channel_config"
SESSION_KEY_AUDIO_LATENCY_PROFILE: str = "live_audio_latency_profile"
SESSION_KEY_AUDIO_INPUT_RUNNING: str = "live_audio_input_running"
SESSION_KEY_AUDIO_MONITOR_PID: str = "live_audio_monitor_pid"
SESSION_KEY_AUDIO_INPUT_ERROR: str = "live_audio_input_error"
SESSION_KEY_AUDIO_INPUT_RMS: str = "live_audio_input_rms"
SESSION_KEY_AUDIO_INPUT_PEAK: str = "live_audio_input_peak"
SESSION_KEY_AUDIO_INPUT_SIGNAL_PRESENT: str = "live_audio_input_signal_present"
SESSION_KEY_AUDIO_INPUT_PER_CHANNEL_PEAKS: str = "live_audio_input_per_channel_peaks"
LIVE_REFRESH_INTERVAL_S: float = 0.2
VISIBLE_251_EXERCISES = build_visible_exercises()
LIVE_CHARTS_DIR: Path = WORK_DIR / "live_charts"
AUDIO_MONITOR_STATE_FILE: Path = WORK_DIR / "audio_monitor_state.json"
AUDIO_MONITOR_PID_FILE: Path = WORK_DIR / "audio_monitor.pid"
AUDIO_MONITOR_LOG_FILE: Path = WORK_DIR / "audio_monitor.log"
MIDI_QUERY_CACHE_TTL_S: float = 3.0
LATENCY_PROFILE_TO_BLOCKSIZE: dict[str, int] = {
    "Stable": 512,
    "Balanced": 256,
    "Low latency": 128,
}


@dataclass(frozen=True)
class ChordsPlotConfig:
    """
    Configuration for chord waveform plotting.

    Attributes
    ----------
    start_s : float
        Start time (seconds).
    end_s : float
        End time (seconds).
    """

    start_s: float
    end_s: float


class LiveChartEntry(TypedDict):
    label: str
    display: str
    notes: tuple[str, ...]


def _collapse_chord_segments(segments: list) -> list:
    """Filter out non-chords and keep unique chord labels in first-seen order."""
    collapsed: list = []
    seen_labels: set[str] = set()

    for segment in segments:
        normalized_label = segment.label.strip()
        if normalized_label in {"", "N", "N.C.", "NC", "X"}:
            continue
        if normalized_label in seen_labels:
            continue
        seen_labels.add(normalized_label)
        collapsed.append(segment)

    return collapsed


def _segments_in_time_range(segments: list, start_s: float, end_s: float) -> list:
    """Return only the chord segments that overlap the requested time range."""
    return [
        segment for segment in segments if not (segment.end_s < start_s or segment.start_s > end_s)
    ]


def _render_detected_chord_chart(segments: list) -> None:
    """Render detected chord voicings without time-based text clutter."""
    condensed = _collapse_chord_segments(segments)
    if not condensed:
        return

    st.subheader("Chord chart")
    single_hand = st.toggle(
        "Single-hand voicings",
        key=SESSION_KEY_CHORD_SINGLE_HAND,
        help="Switch between one-hand and split two-hand keyboard voicings.",
    )

    notation_labels = [segment.label for segment in condensed[:24]]
    st.markdown(
        render_detected_voicing_gallery(notation_labels, single_hand=bool(single_hand)),
        unsafe_allow_html=True,
    )
    if len(condensed) > 24:
        st.caption(
            "The voicing gallery shows the first 24 harmonic events to keep the layout readable."
        )


@dataclass
class LiveHarmonySnapshot:
    """Thread-safe snapshot for the Live Harmony listener state."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    notes: list[str] = field(default_factory=list)
    chord: str | None = None
    alternatives: list[str] = field(default_factory=list)
    confidence: float = 0.0
    error: str | None = None

    def update(
        self,
        *,
        notes: list[str],
        chord: str | None,
        alternatives: list[str],
        confidence: float,
    ) -> None:
        with self.lock:
            self.notes = notes
            self.chord = chord
            self.alternatives = alternatives
            self.confidence = confidence
            self.error = None

    def set_error(self, message: str) -> None:
        with self.lock:
            self.error = message

    def reset(self) -> None:
        with self.lock:
            self.notes = []
            self.chord = None
            self.alternatives = []
            self.confidence = 0.0
            self.error = None

    def read(self) -> tuple[list[str], str | None, list[str], float, str | None]:
        with self.lock:
            return (
                self.notes.copy(),
                self.chord,
                self.alternatives.copy(),
                self.confidence,
                self.error,
            )


@dataclass(frozen=True)
class AudioInputDevice:
    """Audio device metadata used by the Live Harmony settings UI."""

    name: str
    index: int
    max_input_channels: int
    default_samplerate: float


@dataclass(frozen=True)
class AudioInputQueryResult:
    """Result of audio input device enumeration."""

    devices: list[AudioInputDevice]
    backend: str
    error: str | None = None


def _init_session_state() -> None:
    """
    Initialize Streamlit session state keys used by the app.

    Returns
    -------
    None
    """
    if SESSION_KEY_STEMS_DIR not in st.session_state:
        st.session_state[SESSION_KEY_STEMS_DIR] = None
    if SESSION_KEY_ZOOM not in st.session_state:
        st.session_state[SESSION_KEY_ZOOM] = False
    if SESSION_KEY_ZOOM_START_S not in st.session_state:
        st.session_state[SESSION_KEY_ZOOM_START_S] = 0.0
    if SESSION_KEY_ZOOM_END_S not in st.session_state:
        st.session_state[SESSION_KEY_ZOOM_END_S] = 0.0
    if SESSION_KEY_SELECTED_MODEL not in st.session_state:
        st.session_state[SESSION_KEY_SELECTED_MODEL] = DEFAULT_SEP_MODEL
    if SESSION_KEY_SEP_BACKEND not in st.session_state:
        st.session_state[SESSION_KEY_SEP_BACKEND] = DEFAULT_SEP_BACKEND
    if SESSION_KEY_ACTIVE_WORKSPACE not in st.session_state:
        st.session_state[SESSION_KEY_ACTIVE_WORKSPACE] = "Audio Analysis"
    elif st.session_state[SESSION_KEY_ACTIVE_WORKSPACE] == "Analyse audio":
        st.session_state[SESSION_KEY_ACTIVE_WORKSPACE] = "Audio Analysis"
    if SESSION_KEY_CHORD_BACKEND not in st.session_state:
        st.session_state[SESSION_KEY_CHORD_BACKEND] = "chordmini_chordnet"
    if SESSION_KEY_TRANSCRIPTION_BACKEND not in st.session_state:
        # Best available backend by default: muscriptor when the extra is
        # installed and an HF token is present, else the no-prerequisite one.
        from music_workbench.transcription.registry import default_backend_id

        st.session_state[SESSION_KEY_TRANSCRIPTION_BACKEND] = default_backend_id()
    if SESSION_KEY_MUSCRIPTOR_MODEL not in st.session_state:
        from music_workbench.transcription.muscriptor_backend import DEFAULT_MUSCRIPTOR_MODEL

        st.session_state[SESSION_KEY_MUSCRIPTOR_MODEL] = DEFAULT_MUSCRIPTOR_MODEL


def _dbfs_from_amplitude(amplitude: float) -> float:
    """Convert a normalized amplitude value to dBFS."""
    if amplitude <= 0.0:
        return -120.0
    return 20.0 * math.log10(min(amplitude, 1.0))


def _get_midi_query_result(*, force_refresh: bool = False) -> MIDIDeviceQueryResult:
    """Return MIDI device diagnostics with a short-lived session cache."""
    cached_result = st.session_state.get(SESSION_KEY_MIDI_QUERY_CACHE)
    cached_at = float(st.session_state.get(SESSION_KEY_MIDI_QUERY_CACHE_TS, 0.0))
    if (
        not force_refresh
        and isinstance(cached_result, MIDIDeviceQueryResult)
        and (time.time() - cached_at) < MIDI_QUERY_CACHE_TTL_S
    ):
        return cached_result

    result = query_midi_devices()
    st.session_state[SESSION_KEY_MIDI_QUERY_CACHE] = result
    st.session_state[SESSION_KEY_MIDI_QUERY_CACHE_TS] = time.time()
    return result


def _query_audio_input_devices() -> AudioInputQueryResult:
    """Return available audio devices for interface checks and monitoring."""
    try:
        import sounddevice as sd
    except ImportError:
        return AudioInputQueryResult(
            devices=[],
            backend="sounddevice unavailable",
            error="Audio interface discovery requires the optional `sounddevice` package.",
        )

    try:
        raw_devices = sd.query_devices()
        backend = sd.default.hostapi
        hostapis = sd.query_hostapis()
        backend_name = str(hostapis[backend]["name"]) if isinstance(backend, int) else "unknown"
    except Exception as exc:
        return AudioInputQueryResult(devices=[], backend="unknown", error=str(exc))

    devices: list[AudioInputDevice] = []
    for index, raw_device in enumerate(raw_devices):
        max_input_channels = int(raw_device.get("max_input_channels", 0))
        if max_input_channels <= 0:
            continue
        devices.append(
            AudioInputDevice(
                name=str(raw_device.get("name", f"Input {index}")),
                index=index,
                max_input_channels=max_input_channels,
                default_samplerate=float(raw_device.get("default_samplerate", 44100.0)),
            )
        )

    return AudioInputQueryResult(devices=devices, backend=backend_name)


def _build_input_channel_options(device: AudioInputDevice) -> list[tuple[str, tuple[int, ...]]]:
    """Return selectable mono/stereo channel mappings for an input device."""
    options: list[tuple[str, tuple[int, ...]]] = []
    for channel_index in range(device.max_input_channels):
        channel_number = channel_index + 1
        options.append((f"Mono {channel_number}", (channel_index,)))

    for channel_index in range(0, device.max_input_channels - 1, 2):
        left = channel_index + 1
        right = channel_index + 2
        options.append((f"Stereo {left}/{right}", (channel_index, channel_index + 1)))

    return options


def _is_pid_running(pid: int | None) -> bool:
    """Return whether a process ID appears to still be alive."""
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _read_audio_monitor_state_file() -> dict | None:
    """Read the latest daemon state file if available."""
    if not AUDIO_MONITOR_STATE_FILE.exists():
        return None
    try:
        return json.loads(AUDIO_MONITOR_STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_audio_monitor_log_tail(max_chars: int = 4000) -> str | None:
    """Return the tail of the daemon log file if it exists."""
    if not AUDIO_MONITOR_LOG_FILE.exists():
        return None
    try:
        content = AUDIO_MONITOR_LOG_FILE.read_text(encoding="utf-8")
    except Exception:
        return None
    return content[-max_chars:] if content else None


def _audio_monitor_config_matches(
    daemon_state: dict | None,
    *,
    input_device: AudioInputDevice | None,
    input_channels: tuple[int, ...] | None,
    blocksize: int,
) -> bool:
    """Return whether the running daemon matches the currently selected UI config."""
    if daemon_state is None or input_device is None or input_channels is None:
        return False
    return (
        int(daemon_state.get("input_device_index", -1)) == int(input_device.index)
        and list(daemon_state.get("input_channels", []))
        == [channel + 1 for channel in input_channels]
        and int(daemon_state.get("blocksize", -1)) == int(blocksize)
    )


def _render_live_harmony_sidebar_controls() -> None:
    """Render compact live-harmony controls inside the sidebar."""
    _init_live_harmony_state()

    st.header("Inputs")

    if st.button("Refresh inputs", width="stretch"):
        _get_midi_query_result(force_refresh=True)
        st.rerun()

    midi_query = _get_midi_query_result()
    midi_devices = midi_query.devices
    selected_midi = st.session_state.get(SESSION_KEY_MIDI_SELECTED_DEVICE)
    if selected_midi not in midi_devices:
        st.session_state[SESSION_KEY_MIDI_SELECTED_DEVICE] = (
            midi_devices[0] if midi_devices else None
        )
        selected_midi = st.session_state.get(SESSION_KEY_MIDI_SELECTED_DEVICE)

    st.caption("MIDI")
    if midi_devices:
        selected_midi = st.selectbox(
            "MIDI device",
            midi_devices,
            index=midi_devices.index(selected_midi or midi_devices[0]),
            key=SESSION_KEY_MIDI_SELECTED_DEVICE,
            label_visibility="collapsed",
        )
        if st.session_state.get(SESSION_KEY_LIVE_RUNNING, False):
            if st.button("Stop MIDI", width="stretch"):
                _stop_midi_listener()
        else:
            if st.button("Start MIDI", width="stretch"):
                _start_midi_listener(selected_midi)
    else:
        st.caption("No MIDI device")

    st.markdown("---")

    audio_query = _query_audio_input_devices()
    input_devices = [device for device in audio_query.devices if device.max_input_channels > 0]
    input_names = [device.name for device in input_devices]
    selected_audio_name = st.session_state.get(SESSION_KEY_AUDIO_SELECTED_DEVICE)
    if selected_audio_name not in input_names:
        st.session_state[SESSION_KEY_AUDIO_SELECTED_DEVICE] = (
            input_names[0] if input_names else None
        )
        selected_audio_name = st.session_state.get(SESSION_KEY_AUDIO_SELECTED_DEVICE)

    st.caption("Audio")
    if input_devices:
        selected_audio_name = st.selectbox(
            "Audio input",
            input_names,
            index=input_names.index(selected_audio_name or input_names[0]),
            key=SESSION_KEY_AUDIO_SELECTED_DEVICE,
            label_visibility="collapsed",
        )
        selected_audio_device = next(
            device for device in input_devices if device.name == selected_audio_name
        )
        channel_options = _build_input_channel_options(selected_audio_device)
        channel_labels = [label for label, _channels in channel_options]
        selected_channel = st.session_state.get(SESSION_KEY_AUDIO_INPUT_CHANNEL_CONFIG)
        if selected_channel not in channel_labels:
            st.session_state[SESSION_KEY_AUDIO_INPUT_CHANNEL_CONFIG] = channel_labels[0]
        st.selectbox(
            "Input channels",
            channel_labels,
            key=SESSION_KEY_AUDIO_INPUT_CHANNEL_CONFIG,
            label_visibility="collapsed",
        )
        st.selectbox(
            "Scan profile",
            options=list(LATENCY_PROFILE_TO_BLOCKSIZE.keys()),
            key=SESSION_KEY_AUDIO_LATENCY_PROFILE,
            label_visibility="collapsed",
        )
        selected_channels = dict(channel_options)[
            str(st.session_state.get(SESSION_KEY_AUDIO_INPUT_CHANNEL_CONFIG, channel_labels[0]))
        ]
        blocksize = LATENCY_PROFILE_TO_BLOCKSIZE[
            str(st.session_state.get(SESSION_KEY_AUDIO_LATENCY_PROFILE, "Balanced"))
        ]
        daemon_state = _read_audio_monitor_state_file()
        config_matches = _audio_monitor_config_matches(
            daemon_state,
            input_device=selected_audio_device,
            input_channels=selected_channels,
            blocksize=blocksize,
        )
        if st.session_state.get(SESSION_KEY_AUDIO_INPUT_RUNNING, False):
            if st.button("Stop Audio Check", width="stretch"):
                _stop_audio_input_monitor()
            elif not config_matches and st.button("Apply Audio", width="stretch"):
                _start_audio_input_monitor(selected_audio_device, selected_channels, blocksize)
        else:
            if st.button("Start Audio Check", width="stretch"):
                _start_audio_input_monitor(selected_audio_device, selected_channels, blocksize)
    else:
        st.caption("No audio input")


def _render_sidebar() -> tuple[str, str, str, str]:
    """
    Render the sidebar controls.

    Returns
    -------
    tuple[str, str, str, str]
        The selected separation backend, model, active workspace, and chord backend.
    """
    with st.sidebar:
        render_theme_toggle()
        st.markdown("---")
        st.header("Navigation")
        active_workspace = st.radio(
            "Workspace",
            options=("Audio Analysis", "Live Harmony"),
            key=SESSION_KEY_ACTIVE_WORKSPACE,
            label_visibility="collapsed",
        )

        if active_workspace == "Audio Analysis":
            st.caption("Upload a track, separate its stems, then analyze the chord progression.")
        else:
            st.caption("Play your MIDI keyboard to see notes and chords update in real time.")

        st.markdown("---")

        sep_backend = st.session_state.get(SESSION_KEY_SEP_BACKEND, DEFAULT_SEP_BACKEND)
        if sep_backend not in SEPARATION_BACKENDS:
            sep_backend = DEFAULT_SEP_BACKEND
            st.session_state[SESSION_KEY_SEP_BACKEND] = sep_backend

        selected_model = st.session_state.get(SESSION_KEY_SELECTED_MODEL, DEFAULT_SEP_MODEL)
        selected_backend = st.session_state.get(SESSION_KEY_CHORD_BACKEND, "chordmini_chordnet")

        model_options = BACKEND_MODEL_OPTIONS.get(sep_backend, DEMUCS_MODELS)
        if selected_model not in model_options:
            selected_model = model_options[0]
            st.session_state[SESSION_KEY_SELECTED_MODEL] = selected_model

        backend_ids = [backend.backend_id for backend in list_ui_chord_detection_backends()]
        if selected_backend not in backend_ids:
            selected_backend = "chordmini_chordnet"
            st.session_state[SESSION_KEY_CHORD_BACKEND] = selected_backend

        if active_workspace == "Audio Analysis":
            st.header("Settings")
            sep_backend = st.selectbox(
                "Separation backend",
                options=list(SEPARATION_BACKENDS),
                key=SESSION_KEY_SEP_BACKEND,
                help=(
                    "**demucs**: demucs-infer in-process.\n"
                    "**bs-roformer**: vendored MSST forward (BS-RoFormer checkpoints, "
                    "see .cache/msst/models + scripts/download_msst_checkpoints.py)."
                ),
            )
            model_tooltip = {
                "htdemucs": "Default Hybrid Transformer model - 9.0 dB SDR, best balance",
                "htdemucs_ft": "Fine-tuned Hybrid Transformer - 9.2 dB SDR, 4x slower",
                "htdemucs_6s": "6-source model: drums, bass, vocals, other, guitar, piano",
                "bs_roformer_4stem_musdb18": (
                    "BS-RoFormer 4 stems (bass/drums/other/vocals), MSST MUSDB18-HQ checkpoint, "
                    "MIT — needs uv run scripts/download_msst_checkpoints.py"
                ),
                "mvsep_bs_roformer_6stem": (
                    "BS-RoFormer 6 stems MVSep (vocals/bass/drums/guitar/piano/other), "
                    "best on the MoisesDB bench — download with "
                    "uv run scripts/download_msst_checkpoints.py --accept-unknown-license"
                ),
            }

            selected_model = st.selectbox(
                "Model" if sep_backend == "bs-roformer" else "Demucs Model",
                options=list(model_options),
                key=SESSION_KEY_SELECTED_MODEL,
                format_func=lambda m: BACKEND_MODEL_LABELS.get(m, m),
                help="\n".join(
                    f"**{m}**: {model_tooltip.get(m, 'No description')}" for m in model_options
                ),
            )

            selected_backend = st.selectbox(
                "Chord Backend",
                options=backend_ids,
                key=SESSION_KEY_CHORD_BACKEND,
                format_func=lambda backend_id: get_chord_detection_backend(backend_id).label,
                help="Select the chord-recognition backend used in the Chord Detection tab.",
            )
            st.caption(get_chord_detection_backend(selected_backend).description)

            from music_workbench.transcription import (
                DEFAULT_TRANSCRIPTION_BACKEND,
                get_backend,
                list_backends,
            )

            transcription_backend_ids = list_backends()
            selected_transcription_backend = st.session_state.get(SESSION_KEY_TRANSCRIPTION_BACKEND)
            if selected_transcription_backend not in transcription_backend_ids:
                st.session_state[SESSION_KEY_TRANSCRIPTION_BACKEND] = DEFAULT_TRANSCRIPTION_BACKEND
            st.selectbox(
                "Transcription backend",
                options=transcription_backend_ids,
                key=SESSION_KEY_TRANSCRIPTION_BACKEND,
                format_func=lambda backend_id: get_backend(backend_id).label,
                help="Backend used in the Transcription tab.",
            )

            if st.session_state[SESSION_KEY_TRANSCRIPTION_BACKEND] == "muscriptor":
                from music_workbench.transcription.muscriptor_backend import (
                    DEFAULT_MUSCRIPTOR_MODEL,
                    MUSCRIPTOR_MODELS,
                )

                if st.session_state.get(SESSION_KEY_MUSCRIPTOR_MODEL) not in MUSCRIPTOR_MODELS:
                    st.session_state[SESSION_KEY_MUSCRIPTOR_MODEL] = DEFAULT_MUSCRIPTOR_MODEL
                st.selectbox(
                    "MuScriptor model",
                    options=list(MUSCRIPTOR_MODELS),
                    key=SESSION_KEY_MUSCRIPTOR_MODEL,
                    help="MuScriptor checkpoint used when the transcription backend is MuScriptor.",
                )

            st.markdown("---")
        else:
            _render_live_harmony_sidebar_controls()
            st.markdown("---")

        if st.button("Clear workspace"):
            clear_workspace(WORK_DIR)
            st.session_state[SESSION_KEY_STEMS_DIR] = None
            st.success("Workspace cleared.")

    return sep_backend, selected_model, active_workspace, selected_backend


def _simplify_chord_label(label: str) -> str:
    """
    Simplify chord labels for display purposes.

    This removes common inversion/voicing notation such as slash bass notes.
    Example: "G:maj/B" -> "G:maj".

    Parameters
    ----------
    label : str
        Original chord label from the .lab file.

    Returns
    -------
    str
        Simplified chord label.
    """
    simplified = label.strip()
    if "/" in simplified:
        simplified = simplified.split("/", maxsplit=1)[0].strip()
    return simplified


def _build_chords_waveform_figure(times_s, mono, segments, config: ChordsPlotConfig) -> go.Figure:
    """
    Build a Plotly figure with waveform and chord regions.

    The plot stays minimal (no chord text annotations). Chords are readable via
    a color legend (simplified labels) and full details are shown on hover
    (original label + timestamps).

    Parameters
    ----------
    times_s : numpy.ndarray
        Time axis in seconds.
    mono : numpy.ndarray
        Mono waveform samples (downsampled).
    segments : Sequence[ChordSegment]
        Chord segments parsed from a .lab file.
    config : ChordsPlotConfig
        Plot configuration.

    Returns
    -------
    plotly.graph_objects.Figure
        Plotly figure ready to be displayed in Streamlit.
    """
    fig = go.Figure()

    # Waveform (GL trace for performance)
    fig.add_trace(
        go.Scattergl(
            x=times_s,
            y=mono,
            mode="lines",
            name="Waveform",
            hoverinfo="skip",
            showlegend=False,
        )
    )

    palette = go.layout.Template().layout.colorway or [
        "#636EFA",
        "#EF553B",
        "#00CC96",
        "#AB63FA",
        "#FFA15A",
        "#19D3F3",
        "#FF6692",
        "#B6E880",
        "#FF97FF",
        "#FECB52",
    ]

    visible_segments = _segments_in_time_range(segments, config.start_s, config.end_s)
    simplified_labels = sorted({seg.label for seg in visible_segments})
    label_to_color: dict[str, str] = {
        chord_label: palette[i % len(palette)] for i, chord_label in enumerate(simplified_labels)
    }

    # Dummy traces to build a clean legend.
    for chord_label in simplified_labels:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 10, "color": label_to_color[chord_label]},
                name=chord_label,
                hoverinfo="skip",
                showlegend=True,
            )
        )

    # Regions + invisible markers for hover details.
    for seg in visible_segments:
        color = label_to_color.get(seg.label, "#999999")

        fig.add_vrect(
            x0=seg.start_s,
            x1=seg.end_s,
            fillcolor=color,
            opacity=0.22,
            line_width=0,
            layer="below",
        )

        mid = 0.5 * (seg.start_s + seg.end_s)
        fig.add_trace(
            go.Scattergl(
                x=[mid],
                y=[0.0],
                mode="markers",
                marker={"size": 6, "opacity": 0.0},
                hovertemplate=(
                    f"Chord: <b>{seg.label}</b><br>"
                    f"{seg.start_s:.2f}s → {seg.end_s:.2f}s"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

    # No y-axis. The side margins match the native audio player's control insets
    # (play button ~44px left, time + volume ~132px right in Chrome/Safari), so the
    # playable track below spans exactly the curve's visible width.
    fig.update_layout(
        margin={"l": 44, "r": 132, "t": 40, "b": 20},
        xaxis_title="Time (s)",
        yaxis={"visible": False},
        hovermode="x",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    fig.update_xaxes(range=[config.start_s, config.end_s])

    return fig


@st.cache_data(show_spinner=False)
def _load_stem_waveform(wav_path: str, mtime_ns: int) -> tuple:
    """Cached waveform load (keyed by path + mtime) for the stems preview grid."""
    from music_workbench.chords.inspection import load_waveform_for_plot

    times_s, mono, _duration_s = load_waveform_for_plot(Path(wav_path))
    return times_s, mono


def _render_stem_waveform_preview(wav_path: Path, key: str) -> None:
    """Render a compact amplitude waveform for one stem."""
    try:
        times_s, mono = _load_stem_waveform(str(wav_path), wav_path.stat().st_mtime_ns)
    except (OSError, RuntimeError, ValueError):
        return  # unreadable stem: the audio player below still works
    fig = go.Figure(
        go.Scattergl(x=times_s, y=mono, mode="lines", hoverinfo="skip", showlegend=False)
    )
    fig.update_layout(
        height=110,
        # Same horizontal insets as the audio player below (see inspector figure).
        margin={"l": 44, "r": 132, "t": 0, "b": 0},
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    st.plotly_chart(fig, width="stretch", key=key)


def _render_stems_block(
    stems_dir: Path, stems_paths: dict[str, Path], track_name: str, model: str
) -> None:
    """
    Render the stems of one split: downloads in an expander, then a 2-column
    grid with a waveform preview and an audio player per stem.

    Parameters
    ----------
    stems_dir : Path
        Directory containing the stem wav files.
    stems_paths : dict of str to Path
        Existing stems, mapping stem name to wav path.
    track_name : str
        Track name used in download file names.
    model : str
        Separation model id used in the ZIP file name.

    Returns
    -------
    None
    """
    stems_paths = dict(stems_paths)
    # Derived mixes previously written on disk (all_except_<stem>.wav) show up again.
    for extra in sorted(stems_dir.glob("all_except_*.wav")):
        stems_paths.setdefault(extra.stem, extra)

    stems = list(stems_paths.keys())
    excluded = st.selectbox(
        "Add a mix of all stems except…",
        options=["—"] + stems,
        key=f"mix_except_{track_name}_{model}",
        help="Writes all_except_<stem>.wav next to the stems (e.g. no vocals).",
    )
    if excluded != "—":
        mix_path = mix_all_except(stems_dir=stems_dir, stems=stems, excluded=excluded)
        if mix_path is not None and mix_path.stem not in stems_paths:
            stems_paths[mix_path.stem] = mix_path
            stems = list(stems_paths.keys())

    stems_bytes = read_stems(stems_dir=stems_dir, stems=stems)
    zip_bytes = zip_stems(stems_dir=stems_dir, stems=stems)

    with st.expander("Downloads", expanded=False):
        st.download_button(
            "Download all (ZIP)",
            data=zip_bytes,
            file_name=f"{track_name}_stems_{model}.zip",
            mime="application/zip",
        )
        cols = st.columns(min(3, len(stems)))
        for idx, stem in enumerate(stems):
            with cols[idx % len(cols)]:
                st.download_button(
                    f"{stem}.wav",
                    data=stems_bytes[stem],
                    file_name=f"{track_name}_{stem}.wav",
                    mime="audio/wav",
                    key=f"dl_{track_name}_{stem}",
                )

    st.subheader("Stems preview")
    sync = st.checkbox(
        "Sync players (one shared transport, mute per stem)",
        key=f"sync_players_{track_name}",
    )
    if sync:
        n_rows = -(-len(stems) // 3)  # ceil: 3 mute checkboxes per row
        components.html(_synced_player_html(stems), height=64 + 24 * n_rows, scrolling=False)
    for row_start in range(0, len(stems), 2):
        cols = st.columns(2)
        for col, stem in zip(cols, stems[row_start : row_start + 2], strict=False):
            with col:
                st.markdown(f"**{stem}**")
                _render_stem_waveform_preview(stems_paths[stem], key=f"wave_{track_name}_{stem}")
                st.audio(stems_bytes[stem], format="audio/wav")


def _synced_player_html(stems: list[str]) -> str:
    """HTML/JS transport that drives every stem <audio> element of the page in sync.

    The component iframe is same-origin (srcdoc), so window.parent gives access
    to the st.audio elements. Only /media/ sources are targeted (custom blob
    players from the Analysis tab are ignored). Mute checkboxes map to stems
    by DOM order.
    """
    labels = ", ".join(f'"{s}"' for s in stems)
    return f"""
<style>
  #sync-transport {{ color: #1a1a1a; }}
  #sync-transport button {{
    background: #f0f2f6; color: #1a1a1a; border: 1px solid #ccc;
    border-radius: 6px; cursor: pointer;
  }}
  @media (prefers-color-scheme: dark) {{
    #sync-transport {{ color: #fafafa; }}
    #sync-transport button {{
      background: #262730; color: #fafafa; border: 1px solid #555;
    }}
  }}
</style>
<div id="sync-transport" style="font-family: sans-serif; font-size: 13px; margin: 0;">
  <div style="display: flex; align-items: center; gap: 10px;">
    <button id="pp" style="width: 44px; font-size: 15px;"
            title="Play/pause all stems">&#9654;</button>
    <input id="seek" type="range" min="0" max="1000" value="0" style="flex: 1;">
    <span id="time" style="min-width: 90px; text-align: right;">0:00 / 0:00</span>
  </div>
  <div id="mutes" style="display: flex; flex-wrap: wrap; gap: 10px; margin-top: 6px;"></div>
</div>
<script>
(function() {{
  var parent = window.parent.document;
  var auds = Array.from(parent.querySelectorAll("audio"))
    .filter(function(a) {{ return a.src.indexOf("/media/") !== -1; }});
  var labels = [{labels}];
  var pp = document.getElementById("pp");
  var seek = document.getElementById("seek");
  var time = document.getElementById("time");
  var mutes = document.getElementById("mutes");
  if (!auds.length) {{
    pp.textContent = "?"; pp.disabled = true; pp.title = "No stem players found"; return;
  }}
  function fmt(s) {{
    s = Math.max(0, Math.floor(s || 0));
    return Math.floor(s/60) + ":" + ("0"+(s%60)).slice(-2);
  }}
  function duration() {{
    return Math.max.apply(null, auds.map(function(a) {{ return a.duration || 0; }}));
  }}
  labels.forEach(function(label, i) {{
    var cb = document.createElement("input");
    cb.type = "checkbox"; cb.checked = true; cb.id = "mute" + i;
    cb.addEventListener("change", function() {{ if (auds[i]) auds[i].muted = !cb.checked; }});
    var lb = document.createElement("label");
    lb.appendChild(cb);
    lb.appendChild(document.createTextNode(" " + label));
    mutes.appendChild(lb);
  }});
  pp.addEventListener("click", function() {{
    var anyPaused = auds.some(function(a) {{ return a.paused; }});
    auds.forEach(function(a) {{ if (anyPaused) {{ a.play(); }} else {{ a.pause(); }} }});
    pp.innerHTML = anyPaused ? "&#10074;&#10074;" : "&#9654;";
    pp.title = anyPaused ? "Pause all" : "Play all";
  }});
  seek.addEventListener("input", function() {{
    var t = (seek.value / 1000) * duration();
    auds.forEach(function(a) {{ a.currentTime = t; }});
  }});
  auds[0].addEventListener("timeupdate", function() {{
    var d = duration();
    if (d > 0) seek.value = Math.round(1000 * auds[0].currentTime / d);
    time.textContent = fmt(auds[0].currentTime) + " / " + fmt(d);
  }});
}})();
</script>
"""


def _render_split_tab(model: str, backend: str = "demucs") -> None:
    """
    Render the stem separation tab.

    Parameters
    ----------
    model : str
        The model to use for separation (Demucs-family or BS-RoFormer spec id).
    backend : str
        Separation backend: "demucs" or "bs-roformer".

    Returns
    -------
    None
    """
    stems = MODEL_STEMS.get(model, ["drums", "bass", "other", "vocals"])
    num_stems = len(stems)
    st.caption(f"Upload a track and get {num_stems} stems: {', '.join(stems)}.")

    stored_stems_dir = _get_existing_stems_dir()
    if stored_stems_dir is not None:
        stored_stems = list_stems_wav(stems_dir=stored_stems_dir, stems=stems)
        if stored_stems:
            st.subheader("Latest split")
            st.write("**Output folder:**", str(stored_stems_dir))
            _render_stems_block(
                stems_dir=stored_stems_dir,
                stems_paths=stored_stems,
                # Layout outputs/<track>/stems_<model>/: the track is the parent.
                track_name=(
                    stored_stems_dir.parent.name
                    if stored_stems_dir.name.startswith("stems_")
                    else stored_stems_dir.name
                ),
                model=model,
            )
            st.markdown("---")

    uploaded = st.file_uploader(
        "Upload audio",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXT],
    )
    if uploaded is None:
        st.info("Choose a .wav or .mp3 file to start.")
        return

    # Save upload
    filename = safe_filename(uploaded.name)
    audio_path = save_bytes_to_file(uploaded.getbuffer(), UPLOAD_DIR / filename)

    if not validate_extension(audio_path, SUPPORTED_EXT):
        st.error(f"Unsupported file type: {audio_path.suffix}")
        return

    track_name = audio_path.stem

    if st.button("Split track", type="primary"):
        with st.status("Running stem separation…", expanded=True) as status:
            on_progress = _make_progress_ui()

            try:
                stems_dir = run_split(
                    audio_path=audio_path,
                    output_dir=OUTPUT_DIR,
                    model=model,
                    backend=backend,
                    progress=on_progress,
                )
            except (subprocess.CalledProcessError, FileNotFoundError, OSError, ValueError) as exc:
                status.update(label="Failed", state="error", expanded=True)
                st.exception(exc)
                return

            if stems_dir is None:
                status.update(label="Failed", state="error", expanded=True)
                if backend == "bs-roformer" and (missing := missing_prerequisites(model)):
                    st.error(
                        f"Missing prerequisites for model {model}: {'; '.join(missing)}.\n\n"
                        "Download the checkpoints with:\n"
                        "```bash\n"
                        "uv run scripts/download_msst_checkpoints.py --accept-unknown-license\n"
                        "```"
                    )
                else:
                    st.error(
                        f"Stem separation finished, but stems were not found for model {model}. "
                        "Inspect .workspace/outputs to verify the output layout."
                    )
                return

            status.update(label="Done", state="complete", expanded=False)

        st.success("Split complete!")
        st.write("**Output folder:**", str(stems_dir))

        # Store stems_dir and track name for the Analysis tab.
        st.session_state[SESSION_KEY_STEMS_DIR] = str(stems_dir)
        st.session_state[SESSION_KEY_TRACK_NAME] = track_name

        stems_paths = list_stems_wav(stems_dir=stems_dir, stems=stems)
        if stems_paths:
            _render_stems_block(
                stems_dir=stems_dir,
                stems_paths=stems_paths,
                track_name=track_name,
                model=model,
            )


def _track_output_dir() -> Path:
    """Per-track output root: outputs/<track>/ (split track name, else uploaded file stem)."""
    track = str(st.session_state.get(SESSION_KEY_TRACK_NAME, "")) or str(
        st.session_state.get(SESSION_KEY_ANALYSIS_SOURCE, "")
    )
    return OUTPUT_DIR / (track or "misc")


def _load_cached_transcription(input_wav: Path, source_key: str) -> None:
    """Load a transcription already on disk (e.g. from scripts/pipeline.py).

    The UI otherwise only knows transcriptions from its own session; this makes
    CLI/pipeline caches visible so the Score action is usable immediately.
    """
    from music_workbench.transcription.basic_pitch_onnx.backend import DEFAULT_MODEL_REPO_ID
    from music_workbench.transcription.cache import load_cached_any_params

    midi = _track_output_dir() / "transcription" / f"{source_key}_basic_pitch_onnx.mid"
    if not midi.exists():
        return
    result = load_cached_any_params(
        midi, input_wav, "basic-pitch-onnx", DEFAULT_MODEL_REPO_ID, None
    )
    if result is not None:
        st.session_state[SESSION_KEY_TRANSCRIPTION_RESULT] = result
        st.session_state[SESSION_KEY_TRANSCRIPTION_SOURCE] = str(input_wav)


def _get_existing_stems_dir() -> Path | None:
    """
    Return the stems directory stored in session state if it still exists.

    Returns
    -------
    Path or None
        Stems directory if available and existing, otherwise None (silent).
    """
    from urllib.parse import unquote

    stems_dir_str = st.session_state.get(SESSION_KEY_STEMS_DIR)
    if stems_dir_str is None:
        return None

    # Streamlit may encode spaces as %20 in session state, decode them
    stems_dir = Path(unquote(str(stems_dir_str)))
    if not stems_dir.exists():
        st.session_state[SESSION_KEY_STEMS_DIR] = None
        return None

    return stems_dir


def _maybe_run_chords_prediction(
    input_wav: Path,
    output_lab: Path,
    backend_id: str,
    run_button: bool,
) -> None:
    """
    Run chord prediction if requested.

    Parameters
    ----------
    input_wav : Path
        Selected stem wav path.
    output_lab : Path
        Output chords lab file path.
    backend_id : str
        Chord-detection backend id.
    run_button : bool
        Whether the button was clicked.

    Returns
    -------
    None
    """
    if not run_button:
        return

    try:
        on_progress = _make_progress_ui()
        predict_chords_for_stem(
            input_wav=input_wav, output_lab=output_lab, backend_id=backend_id, progress=on_progress
        )
        st.success("Chord prediction completed.")
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        st.error(str(exc))


def _get_plot_config(duration_s: float) -> ChordsPlotConfig:
    """
    Render zoom UI and compute plot configuration.

    Parameters
    ----------
    duration_s : float
        Audio duration in seconds.

    Returns
    -------
    ChordsPlotConfig
        Plot configuration.
    """
    max_s = float(duration_s)
    zoom = st.toggle("Zoom", key=SESSION_KEY_ZOOM)
    if zoom:
        # Keyed widgets keep a stable identity across reruns, so the range no
        # longer snaps back to the default (the keyless slider did that).
        stored_range = st.session_state.get(SESSION_KEY_ZOOM_RANGE)
        if stored_range is not None:
            lo, hi = float(stored_range[0]), float(stored_range[1])
            if not 0.0 <= lo <= hi <= max_s:
                # Track shorter than the stored range: drop it so the slider
                # falls back to its default instead of going out of bounds.
                del st.session_state[SESSION_KEY_ZOOM_RANGE]
        start_s, end_s = st.slider(
            "Time range (seconds)",
            min_value=0.0,
            max_value=max_s,
            value=(0.0, min(max_s, 20.0)),
            step=0.1,
            key=SESSION_KEY_ZOOM_RANGE,
        )
        st.session_state[SESSION_KEY_ZOOM_START_S] = float(start_s)
        st.session_state[SESSION_KEY_ZOOM_END_S] = float(end_s)
        return ChordsPlotConfig(start_s=float(start_s), end_s=float(end_s))

    st.session_state[SESSION_KEY_ZOOM_START_S] = 0.0
    st.session_state[SESSION_KEY_ZOOM_END_S] = max_s
    return ChordsPlotConfig(start_s=0.0, end_s=max_s)


def _render_chords_plot(
    times_s,
    mono,
    duration_s: float,
    output_lab: Path,
    config: ChordsPlotConfig,
    lab_offset_s: float = 0.0,
) -> list:
    """
    Render the Plotly waveform (+ chord regions) for the audio inspector.

    Parameters
    ----------
    times_s, mono : numpy.ndarray
        Preloaded waveform preview.
    duration_s : float
        Audio duration in seconds.
    output_lab : Path
        Chords lab file to overlay.
    config : ChordsPlotConfig
        Plot configuration (zoom range).
    lab_offset_s : float
        Offset added to lab segment times (zoom start when the lab was predicted
        on the zoomed clip).

    Returns
    -------
    list
        Visible chord segments, in full-file time.
    """
    segments = read_chords_lab(output_lab) if output_lab.exists() else []
    if lab_offset_s:
        segments = [
            ChordSegment(
                start_s=seg.start_s + lab_offset_s,
                end_s=seg.end_s + lab_offset_s,
                label=seg.label,
            )
            for seg in segments
        ]
    if output_lab.exists() and not segments:
        st.warning(
            "No chords were detected in this audio. "
            "This can happen if the audio is silent or contains only drums/bass. "
            "Try selecting a different stem (e.g., 'other' for harmonic instruments)."
        )

    visible_segments = _segments_in_time_range(segments, config.start_s, config.end_s)
    fig = _build_chords_waveform_figure(
        times_s=times_s, mono=mono, segments=segments, config=config
    )
    st.plotly_chart(fig, width="stretch")
    return visible_segments


def _render_playback_controls(input_wav: Path, duration_s: float) -> None:
    """
    Render playback controls driven by the current visible time range.

    Parameters
    ----------
    input_wav : Path
        Selected stem WAV path.
    duration_s : float
        Total audio duration in seconds.

    Returns
    -------
    None
    """
    zoom_start = float(st.session_state.get(SESSION_KEY_ZOOM_START_S, 0.0))
    zoom_end = float(st.session_state.get(SESSION_KEY_ZOOM_END_S, float(duration_s)))
    visible_range_duration = max(0.0, zoom_end - zoom_start)
    is_full_track = zoom_start <= 0.0 and abs(zoom_end - float(duration_s)) < 0.1

    if visible_range_duration <= 0.0:
        st.warning("The current selection is empty.")
        return

    try:
        clip_bytes, clip_duration = extract_wav_clip_bytes(
            wav_path=input_wav,
            start_s=float(zoom_start),
            duration_s=float(visible_range_duration),
        )
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        st.error(str(exc))
        return

    if not clip_bytes or clip_duration <= 0.0:
        st.warning("No playable audio was found in the current selection.")
        return

    audio_base64 = base64.b64encode(clip_bytes).decode("ascii")
    player_id = (
        f"audio-player-{int(round(zoom_start * 10))}-"
        f"{int(round((zoom_start + clip_duration) * 10))}"
    )
    player_html = f"""
    <div style="width: 100%;">
      <audio id="{player_id}" controls preload="metadata" style="width: 100%;">
        Your browser does not support the audio element.
      </audio>
    </div>
    <script>
      (function() {{
        const audio = document.getElementById("{player_id}");
        const base64 = "{audio_base64}";
        const binary = window.atob(base64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i += 1) {{
          bytes[i] = binary.charCodeAt(i);
        }}
        const blob = new Blob([bytes], {{ type: "audio/wav" }});
        const url = URL.createObjectURL(blob);
        audio.src = url;
      }})();
    </script>
    """
    components.html(player_html, height=80)
    # Caption below the player so it sits directly under the curve.
    if is_full_track:
        st.caption(f"Selection: full track ({duration_s:.1f}s) — player matches the curve above.")
    else:
        st.caption(
            f"Selection: {zoom_start:.1f}s → {zoom_end:.1f}s ({visible_range_duration:.1f}s) "
            "— player matches the curve above."
        )


def _render_chords_results_expander(output_lab: Path) -> None:
    """
    Render the results expander containing timestamps and download button.

    Parameters
    ----------
    output_lab : Path
        Chords lab file path.

    Returns
    -------
    None
    """
    if not output_lab.exists():
        return

    with st.expander("Results (timestamps) / Download", expanded=False):
        try:
            lab_content = read_text_file(output_lab)
        except FileNotFoundError as exc:
            st.error(str(exc))
            return

        st.download_button(
            label="Download chords.lab",
            data=lab_content.encode("utf-8"),
            file_name="chords.lab",
            mime="text/plain",
        )
        st.code(lab_content, language="text")


def _extract_working_clip(input_wav: Path, start_s: float, duration_s: float) -> Path:
    """
    Extract the zoom-selected range to a temp wav used by the downstream actions.

    Parameters
    ----------
    input_wav : Path
        Full audio file.
    start_s : float
        Range start (seconds).
    duration_s : float
        Range duration (seconds).

    Returns
    -------
    Path
        Path of the written clip wav.
    """
    from music_workbench.chords.inspection import extract_wav_clip_bytes

    clip_bytes, _clip_duration = extract_wav_clip_bytes(
        wav_path=input_wav, start_s=start_s, duration_s=duration_s
    )
    # Non-hidden name so the clip stays visible in file pickers/uploaders.
    clip_path = input_wav.parent / f"zoom_clip_{start_s:.1f}_{start_s + duration_s:.1f}.wav"
    # Only write when the content actually changed: a stable mtime keeps any
    # downstream cache (keyed on the file) valid across reruns.
    if not clip_path.exists() or clip_path.stat().st_size != len(clip_bytes):
        clip_path.write_bytes(clip_bytes)
    return clip_path


def _render_analysis_tab() -> None:
    """
    Render the merged Analysis tab.

    One audio source (a stem from the latest split, or an uploaded file) drives
    the audio inspector. The zoom range defines the working clip on which the
    actions (chords, transcription, score) run.

    Returns
    -------
    None
    """
    st.caption(
        "Pick a stem from the latest split (or upload a file). Use zoom to select a range: "
        "the actions below then work on that range."
    )

    # --- Source: stems from the latest split, else an uploaded file ---
    stems_dir = _get_existing_stems_dir()
    stems_paths: dict[str, Path] = {}
    if stems_dir is not None:
        model = st.session_state.get(SESSION_KEY_SELECTED_MODEL, DEFAULT_SEP_MODEL)
        stems_paths = list_stems_wav(
            stems_dir=stems_dir,
            stems=MODEL_STEMS.get(model, ["drums", "bass", "other", "vocals"]),
        )

    stem_name: str | None = None
    if stems_paths:
        stem_names = list(stems_paths.keys())
        default_index = stem_names.index("other") if "other" in stem_names else 0
        if st.session_state.get(SESSION_KEY_ANALYSIS_STEM) not in stem_names:
            st.session_state[SESSION_KEY_ANALYSIS_STEM] = stem_names[default_index]
        stem_name = st.selectbox("Stem", stem_names, key=SESSION_KEY_ANALYSIS_STEM)
        input_wav = stems_paths[stem_name]
    else:
        st.info("No separation result yet — upload an audio file to analyze it directly.")
        uploaded = st.file_uploader(
            "Upload audio",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXT],
            key="analysis_upload",
        )
        if uploaded is None:
            return
        input_wav = save_bytes_to_file(
            uploaded.getbuffer(), UPLOAD_DIR / safe_filename(uploaded.name)
        )
        # No split: the uploaded file is its own "track" for the outputs layout.
        st.session_state.setdefault(SESSION_KEY_TRACK_NAME, input_wav.stem)
    if stems_dir is None:
        # No split yet: the uploaded file's folder holds the chords lab.
        stems_dir = input_wav.parent

    # Chord labs are cached per source (stem name, or uploaded file stem) so
    # switching stems never shows another stem's chord grid.
    source_key = stem_name or input_wav.stem
    st.session_state[SESSION_KEY_ANALYSIS_SOURCE] = source_key

    selected_backend = st.session_state.get(SESSION_KEY_CHORD_BACKEND, "chordmini_chordnet")

    try:
        times_s, mono, duration_s = load_waveform_for_plot(input_wav)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        st.error(f"Error loading audio: {exc}")
        return

    # --- Audio inspector: full waveform + zoom + synced player ---
    with st.container(border=True):
        st.subheader("Audio inspector")
        config = _get_plot_config(duration_s=float(duration_s))
        zoom_on = bool(st.session_state.get(SESSION_KEY_ZOOM, False))
        range_duration = config.end_s - config.start_s
        is_subrange = zoom_on and 0.0 < range_duration < float(duration_s) - 0.1
        if is_subrange:
            working_wav = _extract_working_clip(input_wav, config.start_s, range_duration)
            lab_offset_s = config.start_s
            output_lab = (
                stems_dir / f"chords_{source_key}_{selected_backend}"
                f"_zoom_{config.start_s:.1f}_{config.end_s:.1f}.lab"
            )
        else:
            working_wav = input_wav
            lab_offset_s = 0.0
            output_lab = stems_dir / f"chords_{source_key}_{selected_backend}.lab"
        # The score's chord grid must match the exact lab of the current
        # source AND zoom range — never a stale lab from another range.
        st.session_state[SESSION_KEY_CHORDS_LAB] = output_lab.name
        segments = _render_chords_plot(
            times_s, mono, duration_s, output_lab, config, lab_offset_s=lab_offset_s
        )
        _render_playback_controls(input_wav=input_wav, duration_s=float(duration_s))

    # The session transcription must match the current working clip: when the
    # stem or zoom range changes, drop the stale result (and the stale score),
    # then pick up a transcription already on disk (e.g. from just pipeline) —
    # but only for the full track, not a zoom clip.
    stored_source = st.session_state.get(SESSION_KEY_TRANSCRIPTION_SOURCE)
    if stored_source is not None and stored_source != str(working_wav):
        st.session_state[SESSION_KEY_TRANSCRIPTION_RESULT] = None
        st.session_state[SESSION_KEY_TRANSCRIPTION_SOURCE] = None
        st.session_state[SESSION_KEY_SCORE_RESULT] = None
    if st.session_state.get(SESSION_KEY_TRANSCRIPTION_RESULT) is None and not is_subrange:
        _load_cached_transcription(input_wav, source_key)

    # --- Actions: chords / transcription / score run on the working clip ---
    with st.container(border=True):
        st.subheader("Actions")
        # Buttons first in each column so all three start at the same level;
        # the per-action options sit below their button.
        col_chords, col_transcription, col_score = st.columns(3, vertical_alignment="top")

        with col_chords:
            st.markdown("**Chords**")
            predict = st.button("Predict chords", type="primary", width="stretch")

        with col_transcription:
            st.markdown("**Transcription**")
            transcribe = st.button("Transcribe", type="primary", width="stretch")
            conditioning, frame_threshold, onset_threshold, auto_thresholds = (
                _render_transcription_options(stem_name)
            )

        with col_score:
            st.markdown("**Score**")
            has_transcription = st.session_state.get(SESSION_KEY_TRANSCRIPTION_RESULT) is not None
            generate = st.button(
                "Generate the score",
                type="primary",
                width="stretch",
                disabled=not has_transcription,
            )
            score_options = _render_score_options()

        action_ran = False
        if predict:
            _maybe_run_chords_prediction(
                input_wav=working_wav,
                output_lab=output_lab,
                backend_id=selected_backend,
                run_button=True,
            )
            action_ran = output_lab.exists()
        if transcribe:
            _run_transcription(
                working_wav, conditioning, frame_threshold, onset_threshold, auto_thresholds
            )
            action_ran = (
                action_ran or st.session_state.get(SESSION_KEY_TRANSCRIPTION_RESULT) is not None
            )
        if generate and score_options is not None:
            _run_score(score_options)
            action_ran = action_ran or st.session_state.get(SESSION_KEY_SCORE_RESULT) is not None
        if action_ran:
            # Results were stored in session state during this run, after the
            # buttons above were rendered (e.g. "Generate the score" was disabled
            # before the transcription existed). Rerun so the UI reflects them.
            st.rerun()

    # --- Results in collapsible sections ---
    with st.expander("Chord chart", expanded=False):
        if not output_lab.exists():
            st.caption("No chords detected yet for this audio.")
        _render_detected_chord_chart(segments)
        _render_chords_results_expander(output_lab=output_lab)

    with st.expander("Transcription", expanded=False):
        result = st.session_state.get(SESSION_KEY_TRANSCRIPTION_RESULT)
        if result is None:
            st.caption("Run the Transcribe action above.")
        else:
            _render_transcription_result(result)

    with st.expander("Score", expanded=False):
        score_result = st.session_state.get(SESSION_KEY_SCORE_RESULT)
        if score_result is None:
            st.caption("Run the Score action above.")
        else:
            _render_score_result(score_result)


# =============================================================================
# Live Harmony Tab Functions
# =============================================================================


def _init_live_harmony_state() -> None:
    """
    Initialize session state for Live Harmony tab.

    Returns
    -------
    None
    """
    if SESSION_KEY_LIVE_NOTES not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_NOTES] = []
    if SESSION_KEY_LIVE_CHORD not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_CHORD] = None
    if SESSION_KEY_LIVE_CHORD_ALTS not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_CHORD_ALTS] = []
    if SESSION_KEY_LIVE_CONFIDENCE not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_CONFIDENCE] = 0.0
    if SESSION_KEY_LIVE_RUNNING not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_RUNNING] = False
    if SESSION_KEY_LIVE_THREAD not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_THREAD] = None
    if SESSION_KEY_LIVE_STOP_EVENT not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_STOP_EVENT] = None
    if SESSION_KEY_LIVE_SNAPSHOT not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_SNAPSHOT] = LiveHarmonySnapshot()
    if SESSION_KEY_LIVE_ERROR not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_ERROR] = None
    if SESSION_KEY_LIVE_CHART not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_CHART] = []
    if SESSION_KEY_LIVE_CHART_NAME not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_CHART_NAME] = ""
    if SESSION_KEY_LIVE_CHART_SINGLE_HAND not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_CHART_SINGLE_HAND] = False
    if SESSION_KEY_LIVE_CHART_EXPORT_FORMAT not in st.session_state:
        st.session_state[SESSION_KEY_LIVE_CHART_EXPORT_FORMAT] = "Text"
    if SESSION_KEY_251_MODE not in st.session_state:
        st.session_state[SESSION_KEY_251_MODE] = "major"
    if SESSION_KEY_251_KEY not in st.session_state:
        st.session_state[SESSION_KEY_251_KEY] = VISIBLE_MAJOR_KEYS[0]
    if SESSION_KEY_251_VARIANT not in st.session_state:
        st.session_state[SESSION_KEY_251_VARIANT] = "Type A"
    if SESSION_KEY_251_STEP not in st.session_state:
        st.session_state[SESSION_KEY_251_STEP] = 0
    if SESSION_KEY_251_AUTO_ADVANCE not in st.session_state:
        st.session_state[SESSION_KEY_251_AUTO_ADVANCE] = True
    if SESSION_KEY_251_LAST_MATCHED_STEP not in st.session_state:
        st.session_state[SESSION_KEY_251_LAST_MATCHED_STEP] = None
    if SESSION_KEY_251_CHAIN_MODE not in st.session_state:
        st.session_state[SESSION_KEY_251_CHAIN_MODE] = False
    if SESSION_KEY_251_CHAIN_KEYS not in st.session_state:
        st.session_state[SESSION_KEY_251_CHAIN_KEYS] = [VISIBLE_MAJOR_KEYS[0]]
    if SESSION_KEY_251_CHAIN_INDEX not in st.session_state:
        st.session_state[SESSION_KEY_251_CHAIN_INDEX] = 0
    if SESSION_KEY_MIDI_SELECTED_DEVICE not in st.session_state:
        st.session_state[SESSION_KEY_MIDI_SELECTED_DEVICE] = None
    if SESSION_KEY_MIDI_QUERY_CACHE not in st.session_state:
        st.session_state[SESSION_KEY_MIDI_QUERY_CACHE] = None
    if SESSION_KEY_MIDI_QUERY_CACHE_TS not in st.session_state:
        st.session_state[SESSION_KEY_MIDI_QUERY_CACHE_TS] = 0.0
    if SESSION_KEY_AUDIO_SELECTED_DEVICE not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_SELECTED_DEVICE] = None
    if SESSION_KEY_AUDIO_INPUT_CHANNEL_CONFIG not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_INPUT_CHANNEL_CONFIG] = None
    if SESSION_KEY_AUDIO_LATENCY_PROFILE not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_LATENCY_PROFILE] = "Balanced"
    if SESSION_KEY_AUDIO_INPUT_RUNNING not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_INPUT_RUNNING] = False
    if SESSION_KEY_AUDIO_MONITOR_PID not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_MONITOR_PID] = None
    if SESSION_KEY_AUDIO_INPUT_ERROR not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_INPUT_ERROR] = None
    if SESSION_KEY_AUDIO_INPUT_RMS not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_INPUT_RMS] = 0.0
    if SESSION_KEY_AUDIO_INPUT_PEAK not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_INPUT_PEAK] = 0.0
    if SESSION_KEY_AUDIO_INPUT_SIGNAL_PRESENT not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_INPUT_SIGNAL_PRESENT] = False
    if SESSION_KEY_AUDIO_INPUT_PER_CHANNEL_PEAKS not in st.session_state:
        st.session_state[SESSION_KEY_AUDIO_INPUT_PER_CHANNEL_PEAKS] = []


def _reset_live_harmony_session_values() -> None:
    """Clear live harmony values stored in the Streamlit session."""
    st.session_state[SESSION_KEY_LIVE_NOTES] = []
    st.session_state[SESSION_KEY_LIVE_CHORD] = None
    st.session_state[SESSION_KEY_LIVE_CHORD_ALTS] = []
    st.session_state[SESSION_KEY_LIVE_CONFIDENCE] = 0.0
    st.session_state[SESSION_KEY_LIVE_ERROR] = None


def _sync_live_harmony_snapshot() -> None:
    """Copy the listener snapshot into Streamlit session state."""
    snapshot = st.session_state.get(SESSION_KEY_LIVE_SNAPSHOT)
    if snapshot is None:
        return

    notes, chord, alternatives, confidence, error = snapshot.read()
    st.session_state[SESSION_KEY_LIVE_NOTES] = notes
    st.session_state[SESSION_KEY_LIVE_CHORD] = chord
    st.session_state[SESSION_KEY_LIVE_CHORD_ALTS] = alternatives
    st.session_state[SESSION_KEY_LIVE_CONFIDENCE] = confidence
    st.session_state[SESSION_KEY_LIVE_ERROR] = error


def _sync_audio_input_snapshot() -> None:
    """Copy the external audio monitor daemon state into Streamlit session state."""
    daemon_state = _read_audio_monitor_state_file()
    pid = st.session_state.get(SESSION_KEY_AUDIO_MONITOR_PID)
    running = _is_pid_running(pid)

    st.session_state[SESSION_KEY_AUDIO_INPUT_RUNNING] = running
    if daemon_state is None:
        if running:
            st.session_state[SESSION_KEY_AUDIO_INPUT_ERROR] = (
                "Audio monitor daemon started but no state has been published yet."
            )
        else:
            log_tail = _read_audio_monitor_log_tail()
            st.session_state[SESSION_KEY_AUDIO_INPUT_ERROR] = (
                log_tail or "Audio monitor daemon did not start correctly."
            )
        return

    st.session_state[SESSION_KEY_AUDIO_INPUT_RMS] = float(daemon_state.get("rms", 0.0))
    st.session_state[SESSION_KEY_AUDIO_INPUT_PEAK] = float(daemon_state.get("peak", 0.0))
    st.session_state[SESSION_KEY_AUDIO_INPUT_SIGNAL_PRESENT] = bool(
        daemon_state.get("peak", 0.0) >= 0.02
    )
    st.session_state[SESSION_KEY_AUDIO_INPUT_ERROR] = daemon_state.get("error")
    st.session_state[SESSION_KEY_AUDIO_INPUT_PER_CHANNEL_PEAKS] = list(
        daemon_state.get("per_channel_peaks", [])
    )


def _stop_midi_listener() -> None:
    """Stop the MIDI listener thread if running."""
    stop_event = st.session_state.get(SESSION_KEY_LIVE_STOP_EVENT)
    if stop_event is not None:
        stop_event.set()

    thread = st.session_state.get(SESSION_KEY_LIVE_THREAD)
    if thread and thread.is_alive():
        thread.join(timeout=1.0)

    snapshot = st.session_state.get(SESSION_KEY_LIVE_SNAPSHOT)
    if snapshot is not None:
        snapshot.reset()

    st.session_state[SESSION_KEY_LIVE_RUNNING] = False
    st.session_state[SESSION_KEY_LIVE_THREAD] = None
    st.session_state[SESSION_KEY_LIVE_STOP_EVENT] = None
    _reset_live_harmony_session_values()


def _stop_audio_input_monitor() -> None:
    """Stop the dedicated audio monitor daemon if running."""
    pid = st.session_state.get(SESSION_KEY_AUDIO_MONITOR_PID)
    if isinstance(pid, int) and _is_pid_running(pid):
        os.kill(pid, signal.SIGTERM)
    st.session_state[SESSION_KEY_AUDIO_INPUT_RUNNING] = False
    st.session_state[SESSION_KEY_AUDIO_MONITOR_PID] = None
    st.session_state[SESSION_KEY_AUDIO_INPUT_RMS] = 0.0
    st.session_state[SESSION_KEY_AUDIO_INPUT_PEAK] = 0.0
    st.session_state[SESSION_KEY_AUDIO_INPUT_SIGNAL_PRESENT] = False
    st.session_state[SESSION_KEY_AUDIO_INPUT_ERROR] = None
    st.session_state[SESSION_KEY_AUDIO_INPUT_PER_CHANNEL_PEAKS] = []
    AUDIO_MONITOR_PID_FILE.unlink(missing_ok=True)


def _midi_listener_thread(
    device_name: str,
    detector: ChordDetector,
    stop_event: threading.Event,
    snapshot: LiveHarmonySnapshot,
) -> None:
    """
    Background thread that listens to MIDI input and updates session state.

    Parameters
    ----------
    device_name : str
        Name of the MIDI device to listen to.
    detector : ChordDetector
        Chord detector instance.

    Returns
    -------
    None
    """
    import mido

    active_notes: dict[int, int] = {}

    try:
        # mido types are not recognized by ty, using type: ignore
        with mido.open_input(device_name) as port:  # type: ignore
            while not stop_event.is_set():
                try:
                    state_changed = False
                    for msg in port.iter_pending():
                        if msg.type == "note_on" and msg.velocity > 0:
                            active_notes[msg.note] = msg.velocity
                            state_changed = True
                        elif msg.type == "note_off" or (
                            msg.type == "note_on" and msg.velocity == 0
                        ):
                            active_notes.pop(msg.note, None)
                            state_changed = True

                    if state_changed:
                        note_numbers = sorted(active_notes.keys())
                        note_names = [
                            MIDI_NOTE_TO_NAME[n]
                            for n in note_numbers
                            if 0 <= n < len(MIDI_NOTE_TO_NAME)
                        ]
                        result = detector.detect(note_names)
                        snapshot.update(
                            notes=note_names,
                            chord=result.primary_chord,
                            alternatives=result.alternative_chords,
                            confidence=result.confidence,
                        )

                    time.sleep(0.01)

                except Exception as exc:
                    snapshot.set_error(f"MIDI error: {exc}")
                    stop_event.set()
                    break

    except Exception as exc:
        snapshot.set_error(f"Failed to open MIDI device: {exc}")
        stop_event.set()


def _start_midi_listener(device_name: str) -> None:
    """
    Start the MIDI listener in a background thread.

    Parameters
    ----------
    device_name : str
        Name of the MIDI device to connect to.

    Returns
    -------
    None
    """
    # Stop any existing listener first
    _stop_midi_listener()

    detector = ChordDetector(min_notes=2, min_match_ratio=0.6)
    stop_event = threading.Event()
    snapshot = st.session_state[SESSION_KEY_LIVE_SNAPSHOT]
    snapshot.reset()

    # Start new thread
    thread = threading.Thread(
        target=_midi_listener_thread,
        args=(device_name, detector, stop_event, snapshot),
        daemon=True,
    )
    st.session_state[SESSION_KEY_LIVE_THREAD] = thread
    st.session_state[SESSION_KEY_LIVE_STOP_EVENT] = stop_event
    st.session_state[SESSION_KEY_LIVE_RUNNING] = True
    thread.start()


def _start_audio_input_monitor(
    device: AudioInputDevice,
    selected_channels: tuple[int, ...],
    blocksize: int,
) -> None:
    """Start the dedicated audio monitor daemon."""
    _stop_audio_input_monitor()
    AUDIO_MONITOR_STATE_FILE.unlink(missing_ok=True)
    AUDIO_MONITOR_LOG_FILE.unlink(missing_ok=True)
    log_handle = AUDIO_MONITOR_LOG_FILE.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "music_workbench.live_harmony.audio_daemon",
            "--input-device-index",
            str(device.index),
            "--input-channels",
            ",".join(str(channel) for channel in selected_channels),
            "--input-total-channels",
            str(device.max_input_channels),
            "--state-file",
            str(AUDIO_MONITOR_STATE_FILE.resolve()),
            "--pid-file",
            str(AUDIO_MONITOR_PID_FILE.resolve()),
            "--preferred-sample-rate",
            str(device.default_samplerate),
            "--blocksize",
            str(blocksize),
        ],
        cwd=str(Path(__file__).resolve().parent),
        start_new_session=True,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    log_handle.close()
    st.session_state[SESSION_KEY_AUDIO_MONITOR_PID] = process.pid
    time.sleep(0.35)
    exit_code = process.poll()
    if exit_code is not None:
        st.session_state[SESSION_KEY_AUDIO_MONITOR_PID] = None
        st.session_state[SESSION_KEY_AUDIO_INPUT_RUNNING] = False
        st.session_state[SESSION_KEY_AUDIO_INPUT_ERROR] = (
            _read_audio_monitor_log_tail() or f"Audio monitor daemon exited with code {exit_code}."
        )
        return

    st.session_state[SESSION_KEY_AUDIO_INPUT_RUNNING] = True
    st.session_state[SESSION_KEY_AUDIO_INPUT_ERROR] = None


def _render_audio_interface_settings() -> None:
    """Render audio interface detection and direct-monitor readiness checks."""
    st.subheader("Audio Interface")
    st.caption(
        "The useful selectors now live in the left sidebar. "
        "This panel only shows readiness and diagnostics."
    )

    audio_query = _query_audio_input_devices()
    audio_devices = audio_query.devices
    input_devices = [device for device in audio_devices if device.max_input_channels > 0]
    selected_audio_name = st.session_state.get(SESSION_KEY_AUDIO_SELECTED_DEVICE)
    input_names = [device.name for device in input_devices]
    if selected_audio_name not in input_names:
        if input_devices:
            st.session_state[SESSION_KEY_AUDIO_SELECTED_DEVICE] = input_devices[0].name
            selected_audio_name = input_devices[0].name
        else:
            selected_audio_name = None

    status_col, refresh_col = st.columns([2, 1])
    with status_col:
        if input_devices:
            st.caption(f"{len(input_devices)} audio input(s) detected via {audio_query.backend}.")
        else:
            st.caption("No audio input detected for now.")
    with refresh_col:
        if st.button("Refresh audio", width="stretch"):
            st.rerun()

    if not input_devices:
        if audio_query.error:
            st.error(audio_query.error)
        st.info("Connect or enable an audio interface input to test external instruments.")
        return

    selected_audio_device = next(
        device for device in input_devices if device.name == selected_audio_name
    )
    channel_options = _build_input_channel_options(selected_audio_device)
    channel_labels = [label for label, _channels in channel_options]
    selected_channel_label = st.session_state.get(SESSION_KEY_AUDIO_INPUT_CHANNEL_CONFIG)
    if selected_channel_label not in channel_labels:
        preferred_label = "Stereo 1/2" if "Stereo 1/2" in channel_labels else channel_labels[0]
        st.session_state[SESSION_KEY_AUDIO_INPUT_CHANNEL_CONFIG] = preferred_label
        selected_channel_label = preferred_label

    channel_options = _build_input_channel_options(selected_audio_device)
    selected_channels = dict(channel_options)[selected_channel_label]
    latency_profile = str(st.session_state.get(SESSION_KEY_AUDIO_LATENCY_PROFILE, "Balanced"))
    blocksize = LATENCY_PROFILE_TO_BLOCKSIZE[latency_profile]
    daemon_state = _read_audio_monitor_state_file()
    config_matches = _audio_monitor_config_matches(
        daemon_state,
        input_device=selected_audio_device,
        input_channels=selected_channels,
        blocksize=blocksize,
    )

    st.caption(
        f"Input: `{selected_audio_device.name}` | Channels: `{selected_channel_label}` | "
        f"Scan: `{latency_profile}` | Sample rate: "
        f"`{int(round(selected_audio_device.default_samplerate))} Hz`"
    )
    if st.session_state.get(SESSION_KEY_AUDIO_INPUT_RUNNING, False) and not config_matches:
        st.warning(
            "The running audio scan does not match the current sidebar settings. "
            "Apply them from the left menu."
        )
    st.caption(
        "Listen through Scarlett direct monitoring or Focusrite Control. "
        "The app only verifies the input side."
    )

    audio_error = st.session_state.get(SESSION_KEY_AUDIO_INPUT_ERROR)
    if audio_error:
        st.error(audio_error)

    rms = float(st.session_state.get(SESSION_KEY_AUDIO_INPUT_RMS, 0.0))
    peak = float(st.session_state.get(SESSION_KEY_AUDIO_INPUT_PEAK, 0.0))
    signal_present = bool(st.session_state.get(SESSION_KEY_AUDIO_INPUT_SIGNAL_PRESENT, False))
    per_channel_peaks = list(st.session_state.get(SESSION_KEY_AUDIO_INPUT_PER_CHANNEL_PEAKS, []))
    active_channels = [
        str(channel_index + 1)
        for channel_index, channel_peak in enumerate(per_channel_peaks)
        if channel_peak >= 0.02
    ]
    midi_ready = bool(st.session_state.get(SESSION_KEY_LIVE_RUNNING, False))
    audio_ready = signal_present
    ready_col1, ready_col2, ready_col3 = st.columns(3)
    with ready_col1:
        st.metric("MIDI", "OK" if midi_ready else "Not listening")
    with ready_col2:
        st.metric("Audio Input", "OK" if audio_ready else "Waiting")
    with ready_col3:
        st.metric("Ready To Play", "YES" if (midi_ready and audio_ready) else "NO")

    meter_col, stats_col = st.columns([2, 1])
    with meter_col:
        st.markdown("**Input level**")
        st.progress(min(int(round(peak * 100)), 100))
        if st.session_state.get(SESSION_KEY_AUDIO_INPUT_RUNNING, False):
            if signal_present:
                st.success(f"Signal detected on {selected_channel_label}.")
            else:
                st.warning(
                    "No clear signal detected yet. Play a note, verify the Scarlett routing, "
                    "or try another channel pair."
                )
        else:
            st.info("Start the audio check to see live interface activity.")
        if active_channels:
            st.caption(f"Active input channel(s): {', '.join(active_channels)}")
        elif st.session_state.get(SESSION_KEY_AUDIO_INPUT_RUNNING, False):
            st.caption("No input channel is currently showing a detectable level.")

    with stats_col:
        st.metric("Peak", f"{_dbfs_from_amplitude(peak):.1f} dBFS")
        st.metric("RMS", f"{_dbfs_from_amplitude(rms):.1f} dBFS")

    st.markdown("**Per-channel input scan**")
    if per_channel_peaks:
        for channel_index, channel_peak in enumerate(per_channel_peaks, start=1):
            st.caption(f"Input {channel_index}: {_dbfs_from_amplitude(channel_peak):.1f} dBFS")
            st.progress(min(int(round(channel_peak * 100)), 100))
    else:
        st.caption("Start the audio check to scan all input channels.")


def _render_live_harmony_tab() -> None:
    """
    Render the Live Harmony tab for real-time MIDI chord detection.

    Returns
    -------
    None
    """
    _init_live_harmony_state()
    _sync_live_harmony_snapshot()
    _sync_audio_input_snapshot()

    live_thread = st.session_state.get(SESSION_KEY_LIVE_THREAD)
    if st.session_state.get(SESSION_KEY_LIVE_RUNNING, False) and (
        live_thread is None or not live_thread.is_alive()
    ):
        st.session_state[SESSION_KEY_LIVE_RUNNING] = False

    st.header("Live Harmony")
    st.markdown(
        """
        Connect your MIDI keyboard and play chords. The app will detect the notes
        you're playing and identify the chord in real-time.
        """
    )

    settings_tab, detection_tab, trainer_tab = st.tabs(
        ["Input Settings", "Chord Detection", "Jazz Trainer"]
    )

    midi_query = _get_midi_query_result()
    devices = midi_query.devices
    selected_device_name = st.session_state.get(SESSION_KEY_MIDI_SELECTED_DEVICE)
    if selected_device_name not in devices:
        if devices:
            selected_device_name = devices[0]
            st.session_state[SESSION_KEY_MIDI_SELECTED_DEVICE] = selected_device_name
        else:
            selected_device_name = None

    with settings_tab:
        st.subheader("Instrument Inputs")
        st.caption("The useful selectors and start/stop actions now live in the left sidebar.")
        _render_audio_interface_settings()

    live_error = st.session_state.get(SESSION_KEY_LIVE_ERROR)
    current_notes = st.session_state.get(SESSION_KEY_LIVE_NOTES, [])
    current_chord = st.session_state.get(SESSION_KEY_LIVE_CHORD, None)
    current_alts = st.session_state.get(SESSION_KEY_LIVE_CHORD_ALTS, [])
    confidence = st.session_state.get(SESSION_KEY_LIVE_CONFIDENCE, 0.0)

    with detection_tab:
        st.subheader("Chord Detection")
        show_alts = st.toggle("Show alternatives", value=False)

        if not devices:
            st.info("Connect and refresh a MIDI input device from the Input Settings tab.")
        else:
            if live_error:
                st.error(live_error)

            if st.session_state.get(SESSION_KEY_LIVE_RUNNING, False):
                st.caption(
                    f"Listening to `{st.session_state[SESSION_KEY_MIDI_SELECTED_DEVICE]}`..."
                )

            # Display in columns
            col1, col2 = st.columns([2, 1])

            with col1:
                if current_notes:
                    st.markdown("**Current Notes:**")
                    # Group notes by octave for better readability
                    notes_by_octave: dict[str, list[str]] = {}
                    for note in current_notes:
                        if len(note) > 1 and note[-1].isdigit():
                            octave = note[-1]
                            base = note[:-1]
                        else:
                            octave = "?"
                            base = note
                        if octave not in notes_by_octave:
                            notes_by_octave[octave] = []
                        notes_by_octave[octave].append(base)

                    for octave in sorted(notes_by_octave.keys()):
                        notes = sorted(notes_by_octave[octave])
                        st.markdown(f"- **Octave {octave}:** {', '.join(notes)}")
                else:
                    st.info("No notes being played. Play something on your keyboard!")

            with col2:
                if current_chord:
                    st.success(f"**Detected Chord:** {current_chord}")
                    st.caption(f"Confidence: {confidence:.1%}")
                else:
                    if current_notes:
                        st.warning("Notes detected but no chord recognized")

            if show_alts and current_alts:
                st.markdown("**Alternative Chords:**")
                for alt in current_alts[:5]:
                    st.markdown(f"- {alt}")

            st.markdown("---")
            _render_live_chord_chart(
                current_notes=current_notes,
                current_chord=current_chord,
                current_alts=current_alts,
            )

    with trainer_tab:
        st.subheader("Jazz Trainer")
        if not devices:
            st.info("Connect and refresh a MIDI input device from the Input Settings tab.")
        else:
            if live_error:
                st.error(live_error)
            _render_251_trainer(current_notes=current_notes)

    if st.session_state.get(SESSION_KEY_LIVE_RUNNING, False) or st.session_state.get(
        SESSION_KEY_AUDIO_INPUT_RUNNING, False
    ):
        time.sleep(LIVE_REFRESH_INTERVAL_S)
        st.rerun()


def _render_251_trainer(current_notes: list[str]) -> None:
    """Render guided ii-V-I practice with target voicings and staff notation."""
    st.subheader("251 Trainer")
    st.markdown(
        """
        Practice guided `ii-V-I` voicings with a target progression on staff.
        The trainer validates the current step and can auto-advance when the voicing matches.
        """
    )

    mode = st.radio(
        "Mode",
        options=["major", "minor"],
        horizontal=True,
        key=SESSION_KEY_251_MODE,
    )
    key_options = VISIBLE_MAJOR_KEYS if mode == "major" else VISIBLE_MINOR_KEYS
    current_key = st.session_state.get(SESSION_KEY_251_KEY, key_options[0])
    if current_key not in key_options:
        st.session_state[SESSION_KEY_251_KEY] = key_options[0]
        st.session_state[SESSION_KEY_251_STEP] = 0
        current_key = key_options[0]
    _sync_251_chain_state(key_options=key_options, fallback_key=current_key)

    col1, col2, col3, col4, col5 = st.columns([1.2, 1, 1, 1, 1])
    with col1:
        selected_key = st.selectbox(
            "Key",
            options=key_options,
            key=SESSION_KEY_251_KEY,
            disabled=st.session_state.get(SESSION_KEY_251_CHAIN_MODE, False),
        )
    with col2:
        st.selectbox(
            "Voicing",
            options=["Type A", "Type B"],
            key=SESSION_KEY_251_VARIANT,
        )
    with col3:
        st.toggle(
            "Auto-advance",
            key=SESSION_KEY_251_AUTO_ADVANCE,
            help="Advance to the next chord when the current target voicing is matched exactly.",
        )
    with col4:
        if st.button("Restart", width="stretch"):
            st.session_state[SESSION_KEY_251_STEP] = 0
            st.session_state[SESSION_KEY_251_CHAIN_INDEX] = 0
            st.session_state[SESSION_KEY_251_LAST_MATCHED_STEP] = None
            st.rerun()
    with col5:
        st.toggle(
            "Chain keys",
            key=SESSION_KEY_251_CHAIN_MODE,
            help="Practice several keys in sequence "
            "and move on only after validating the current chord.",
        )

    chain_mode = st.session_state.get(SESSION_KEY_251_CHAIN_MODE, False)
    if chain_mode:
        selected_chain_keys = st.multiselect(
            "Keys sequence",
            options=key_options,
            key=SESSION_KEY_251_CHAIN_KEYS,
            help="The trainer will walk through these keys in order.",
        )
        if not selected_chain_keys:
            st.session_state[SESSION_KEY_251_CHAIN_KEYS] = [selected_key]
            selected_chain_keys = st.session_state[SESSION_KEY_251_CHAIN_KEYS]
        chain_index = min(
            int(st.session_state.get(SESSION_KEY_251_CHAIN_INDEX, 0)),
            len(selected_chain_keys) - 1,
        )
        st.session_state[SESSION_KEY_251_CHAIN_INDEX] = chain_index
        selected_key = selected_chain_keys[chain_index]
        st.caption(
            f"Sequence {chain_index + 1}/{len(selected_chain_keys)}: current key `{selected_key}`"
        )

    exercise_id = (
        f"{st.session_state[SESSION_KEY_251_MODE]}:"
        f"{selected_key}:"
        f"{st.session_state[SESSION_KEY_251_VARIANT]}"
    )
    exercise = VISIBLE_251_EXERCISES[exercise_id]

    current_step = int(st.session_state.get(SESSION_KEY_251_STEP, 0))
    current_step = max(0, min(current_step, len(exercise.steps) - 1))
    step = exercise.steps[current_step]
    match_result = compare_note_sets(step.expected_notes, current_notes)
    _maybe_auto_advance_251(
        match_result=match_result,
        step_index=current_step,
        num_steps=len(exercise.steps),
    )

    if chain_mode:
        chain_has_next = chain_index < len(selected_chain_keys) - 1
    else:
        chain_has_next = False
    grid_complete = (
        match_result.exact and current_step >= len(exercise.steps) - 1 and not chain_has_next
    )

    nav1, nav2, nav3 = st.columns([1, 1, 2])
    with nav1:
        if st.button("← Previous", width="stretch", disabled=current_step == 0):
            st.session_state[SESSION_KEY_251_STEP] = current_step - 1
            st.session_state[SESSION_KEY_251_LAST_MATCHED_STEP] = None
            st.rerun()
    with nav2:
        if st.button(
            "Next →",
            width="stretch",
            disabled=chain_mode or current_step >= len(exercise.steps) - 1,
        ):
            st.session_state[SESSION_KEY_251_STEP] = current_step + 1
            st.session_state[SESSION_KEY_251_LAST_MATCHED_STEP] = None
            st.rerun()
    with nav3:
        suffix = f" in `{selected_key}`" if chain_mode else ""
        st.caption(f"Step {current_step + 1}/{len(exercise.steps)}: target `{step.symbol}`{suffix}")

    status_col1, status_col2, status_col3 = st.columns([1.2, 1.2, 2.2])
    with status_col1:
        if match_result.exact:
            if grid_complete:
                scope = "chain" if chain_mode else "grid"
                st.success(f"Exact voicing match — {scope} complete!")
            else:
                st.success("Exact voicing match")
        elif match_result.pitch_class_only:
            st.info("Right chord tones, different octave/spacing")
        elif current_notes:
            st.warning("Different voicing or chord")
        else:
            st.info("Play the target voicing to validate this step.")
    with status_col2:
        st.caption("Expected")
        st.code(", ".join(step.expected_notes))
    with status_col3:
        st.caption("Played")
        st.code(", ".join(current_notes) if current_notes else "No notes")

    st.markdown(
        render_progression_svg(exercise, active_step=current_step, played_notes=current_notes),
        unsafe_allow_html=True,
    )

    if exercise.mode == "minor":
        st.caption(
            "Minor voicings use compact four-note shapes with the altered dominant color "
            "(`7b9`) on staff for step-by-step practice."
        )


def _maybe_auto_advance_251(*, match_result, step_index: int, num_steps: int) -> None:
    """Advance the trainer when auto-advance is enabled and the voicing is correct."""
    if not st.session_state.get(SESSION_KEY_251_AUTO_ADVANCE, True):
        return

    last_matched_step = st.session_state.get(SESSION_KEY_251_LAST_MATCHED_STEP)
    if match_result.exact and last_matched_step != step_index:
        st.session_state[SESSION_KEY_251_LAST_MATCHED_STEP] = step_index
        if step_index < num_steps - 1:
            st.session_state[SESSION_KEY_251_STEP] = step_index + 1
            st.rerun()
        if st.session_state.get(SESSION_KEY_251_CHAIN_MODE, False):
            chain_keys = st.session_state.get(SESSION_KEY_251_CHAIN_KEYS, [])
            chain_index = int(st.session_state.get(SESSION_KEY_251_CHAIN_INDEX, 0))
            if chain_index < len(chain_keys) - 1:
                st.session_state[SESSION_KEY_251_CHAIN_INDEX] = chain_index + 1
                st.session_state[SESSION_KEY_251_STEP] = 0
                st.session_state[SESSION_KEY_251_LAST_MATCHED_STEP] = None
                st.rerun()
        return

    if not match_result.exact:
        st.session_state[SESSION_KEY_251_LAST_MATCHED_STEP] = None


def _sync_251_chain_state(*, key_options: list[str], fallback_key: str) -> None:
    """Keep chained-key practice state aligned with the currently selected mode."""
    chain_keys = st.session_state.get(SESSION_KEY_251_CHAIN_KEYS, [fallback_key])
    filtered_keys = [key_name for key_name in chain_keys if key_name in key_options]
    if not filtered_keys:
        filtered_keys = [fallback_key]
    if filtered_keys != chain_keys:
        st.session_state[SESSION_KEY_251_CHAIN_KEYS] = filtered_keys

    chain_index = int(st.session_state.get(SESSION_KEY_251_CHAIN_INDEX, 0))
    max_index = len(filtered_keys) - 1
    if chain_index > max_index:
        st.session_state[SESSION_KEY_251_CHAIN_INDEX] = max_index


def _serialize_live_chart(chart_entries: list[LiveChartEntry]) -> str:
    """Build a compact text representation of the captured chord chart."""
    return "\n".join(
        f"{index + 1}. {display_chord_symbol(str(entry['label']))}: "
        f"{', '.join(str(note) for note in entry['notes'])}"
        for index, entry in enumerate(chart_entries)
    )


def _save_live_chart(chart_name: str, chart_entries: list[LiveChartEntry]) -> Path:
    """Persist the captured chart as JSON in the app workspace."""
    LIVE_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = safe_filename(chart_name).replace(" ", "_") or "live_chord_chart"
    output_path = LIVE_CHARTS_DIR / f"{safe_name}.json"
    payload = {
        "title": chart_name,
        "chords": chart_entries,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _render_live_chord_chart(
    *,
    current_notes: list[str],
    current_chord: str | None,
    current_alts: list[str],
) -> None:
    """Capture live-played chords into a reusable chart."""
    st.subheader("Chord Chart")
    st.caption("Capture the chords you actually play, review them on staff, and save the chart.")

    current_symbol = display_chord_symbol(current_chord) if current_chord else "No chord"
    single_hand = bool(st.session_state.get(SESSION_KEY_LIVE_CHART_SINGLE_HAND, False))
    preview_col, action_col = st.columns([2, 1])

    with preview_col:
        st.toggle(
            "Single hand notation",
            key=SESSION_KEY_LIVE_CHART_SINGLE_HAND,
            help="Display captured voicings on one staff instead of split across both hands.",
        )
        if current_notes and current_chord:
            st.markdown(f"**Live capture:** `{current_symbol}`")
            st.markdown(
                render_played_chord_gallery(
                    [(current_chord, tuple(current_notes))],
                    single_hand=single_hand,
                ),
                unsafe_allow_html=True,
            )
        elif current_notes:
            st.warning("Notes are detected, but the current voicing is still ambiguous.")
        else:
            st.info("Play a chord on your MIDI keyboard to preview it here.")

    with action_col:
        st.text_input(
            "Chart name",
            key=SESSION_KEY_LIVE_CHART_NAME,
            placeholder="Autumn Leaves A section",
        )
        if st.button(
            "Add current chord",
            width="stretch",
            disabled=not (current_chord and current_notes),
            key="live_chart_add_current",
        ):
            if current_chord is None:
                st.rerun()
            chart_entries: list[LiveChartEntry] = list(
                st.session_state.get(SESSION_KEY_LIVE_CHART, [])
            )
            chart_entries.append(
                {
                    "label": current_chord,
                    "display": current_symbol,
                    "notes": tuple(current_notes),
                }
            )
            st.session_state[SESSION_KEY_LIVE_CHART] = chart_entries
            st.rerun()

        if st.button(
            "Undo last",
            width="stretch",
            disabled=not st.session_state.get(SESSION_KEY_LIVE_CHART),
            key="live_chart_undo_last",
        ):
            chart_entries: list[LiveChartEntry] = list(
                st.session_state.get(SESSION_KEY_LIVE_CHART, [])
            )
            chart_entries.pop()
            st.session_state[SESSION_KEY_LIVE_CHART] = chart_entries
            st.rerun()

        if st.button(
            "Clear chart",
            width="stretch",
            disabled=not st.session_state.get(SESSION_KEY_LIVE_CHART),
            key="live_chart_clear",
        ):
            st.session_state[SESSION_KEY_LIVE_CHART] = []
            st.rerun()

    if current_alts and current_chord:
        st.caption(
            "Alternative spellings: "
            + ", ".join(display_chord_symbol(chord_label) for chord_label in current_alts[:4])
        )

    chart_entries: list[LiveChartEntry] = list(st.session_state.get(SESSION_KEY_LIVE_CHART, []))
    if not chart_entries:
        st.info("No saved chords yet. Add live detections to build your chart.")
        return

    st.markdown("**Captured progression**")
    st.write(" | ".join(str(entry["display"]) for entry in chart_entries))

    notation_entries = [
        (
            str(entry["label"]),
            tuple(str(note) for note in entry["notes"]),
        )
        for entry in chart_entries
    ]
    st.markdown(
        render_played_chord_gallery(notation_entries, single_hand=single_hand),
        unsafe_allow_html=True,
    )

    chart_name = st.session_state.get(SESSION_KEY_LIVE_CHART_NAME, "").strip() or "Live chord chart"
    chart_text = _serialize_live_chart(chart_entries)
    output_path = _save_live_chart(chart_name, chart_entries)
    st.caption(f"Auto-saved to `{output_path}`")

    export_format = st.selectbox(
        "Export format",
        options=["Text", "SVG image"],
        key=SESSION_KEY_LIVE_CHART_EXPORT_FORMAT,
    )
    safe_chart_name = safe_filename(chart_name).replace(" ", "_") or "live_chord_chart"
    download_data: str
    download_file_name: str
    download_mime: str

    if export_format == "SVG image":
        chart_svg = export_live_chord_progression_svg(
            notation_entries,
            single_hand=single_hand,
        )
        if not chart_svg:
            st.warning("SVG export is not available for the current chart.")
            return
        download_data = chart_svg
        download_file_name = f"{safe_chart_name}.svg"
        download_mime = "image/svg+xml"
    else:
        download_data = chart_text
        download_file_name = f"{safe_chart_name}.txt"
        download_mime = "text/plain"

    st.download_button(
        "Download",
        data=download_data,
        file_name=download_file_name,
        mime=download_mime,
        width="stretch",
        key="live_chart_download",
    )


def _transcription_piano_roll_figure(notes: list) -> go.Figure:
    """Simple piano roll of transcribed notes (one horizontal bar per note)."""
    fig = go.Figure()
    if notes:
        fig.add_trace(
            go.Bar(
                y=[n.pitch for n in notes],
                x=[max(n.offset - n.onset, 0.01) for n in notes],
                base=[n.onset for n in notes],
                orientation="h",
                name="notes",
                marker_color="#4C78A8",
            )
        )
    pitches = list(range(21, 109))
    fig.update_layout(
        xaxis_title="Time (s)",
        yaxis_title="Pitch",
        yaxis=dict(
            tickmode="array", tickvals=pitches, ticktext=[MIDI_NOTE_TO_NAME[p] for p in pitches]
        ),
        height=420,
        margin=dict(l=60, r=20, t=30, b=40),
    )
    return fig


def _make_progress_ui() -> ProgressCallback:
    """Create a st.progress bar + status line and return the mandatory callback."""
    bar = st.progress(0.0)
    text = st.empty()

    def _cb(fraction: float, message: str) -> None:
        clamped = min(max(fraction, 0.0), 1.0)
        bar.progress(clamped)
        label = f"{message} — " if message else ""
        text.write(f"{label}{clamped:.0%}")

    return _cb


def _render_transcription_options(
    stem_name: str | None,
) -> tuple[list[str] | None, float, float, bool]:
    """
    Render the transcription options inside the Actions column.

    Parameters
    ----------
    stem_name : str or None
        Selected stem name (None when analyzing an uploaded file).

    Returns
    -------
    tuple of (conditioning, frame_threshold, onset_threshold, auto_thresholds)
        MT3 conditioning groups (or None), the Basic Pitch detection thresholds,
        and whether thresholds should be chosen automatically.
    """
    from music_workbench.transcription import DEFAULT_TRANSCRIPTION_BACKEND, mt3_groups_for_stem

    backend_id = str(
        st.session_state.get(SESSION_KEY_TRANSCRIPTION_BACKEND, DEFAULT_TRANSCRIPTION_BACKEND)
    )
    conditioning: list[str] | None = None
    if backend_id == "muscriptor" and stem_name is not None:
        if st.checkbox(
            f'Condition on the stem instrument "{stem_name}"',
            value=True,
            key="analysis_conditioning",
        ):
            conditioning = mt3_groups_for_stem(stem_name)
            st.caption(f"MT3 conditioning: {', '.join(conditioning)}")
    if backend_id == "basic-pitch-onnx":
        mode = st.selectbox(
            "Thresholds",
            options=["Auto", "Manual"],
            key="bp_threshold_mode",
            help="Auto: one model inference, the (frame, onset) pair is chosen by "
            "sweeping the post-processing and picking the highest stable frame "
            "threshold. Manual: use the sliders below.",
        )
        if mode == "Auto":
            return conditioning, 0.3, 0.5, True
        frame_threshold = st.slider(
            "Frame threshold",
            min_value=0.05,
            max_value=0.5,
            value=0.2,
            step=0.05,
            key="bp_frame_threshold",
            help="Lower = softer simultaneous notes are kept (chord tones). "
            "Higher = fewer, cleaner notes.",
        )
        onset_threshold = st.slider(
            "Onset threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            key="bp_onset_threshold",
            help="Lower = more note onsets detected.",
        )
        return conditioning, frame_threshold, onset_threshold, False
    return conditioning, 0.3, 0.5, False


def _run_transcription(
    input_wav: Path,
    conditioning: list[str] | None,
    frame_threshold: float = 0.3,
    onset_threshold: float = 0.5,
    auto_thresholds: bool = False,
) -> None:
    """
    Run the transcription action and store the result in session state.

    Parameters
    ----------
    input_wav : Path
        Working audio (full file or zoom clip).
    conditioning : list of str or None
        MT3 conditioning groups.
    frame_threshold, onset_threshold : float
        Basic Pitch detection thresholds (ignored by other backends).
    auto_thresholds : bool
        Let the backend choose the thresholds automatically.

    Returns
    -------
    None
    """
    from music_workbench.transcription import (
        DEFAULT_TRANSCRIPTION_BACKEND,
        TranscriptionError,
        get_backend,
    )
    from music_workbench.transcription.muscriptor_backend import (
        DEFAULT_MUSCRIPTOR_MODEL,
        MuScriptorBackend,
    )

    backend_id = str(
        st.session_state.get(SESSION_KEY_TRANSCRIPTION_BACKEND, DEFAULT_TRANSCRIPTION_BACKEND)
    )
    muscriptor_model = str(
        st.session_state.get(SESSION_KEY_MUSCRIPTOR_MODEL, DEFAULT_MUSCRIPTOR_MODEL)
    )
    backend = (
        MuScriptorBackend(model=muscriptor_model)
        if backend_id == "muscriptor"
        else get_backend(backend_id)
    )
    with st.status("Transcription in progress…", expanded=True):
        on_progress = _make_progress_ui()
        try:
            result = backend.transcribe(
                input_wav,
                conditioning=conditioning,
                output_dir=_track_output_dir() / "transcription",
                progress=on_progress,
                frame_threshold=frame_threshold,
                onset_threshold=onset_threshold,
                auto_thresholds=auto_thresholds,
            )
        except (TranscriptionError, ValueError) as exc:
            st.error(str(exc))
            return
    st.session_state[SESSION_KEY_TRANSCRIPTION_RESULT] = result
    st.session_state[SESSION_KEY_TRANSCRIPTION_SOURCE] = str(input_wav)


def _render_transcription_result(result: TranscriptionResult) -> None:
    """
    Render a transcription result: summary, MIDI download, piano roll, notes table.

    Parameters
    ----------
    result : TranscriptionResult
        Transcription result to display.

    Returns
    -------
    None
    """
    st.success(f"{len(result.notes)} notes detected — MIDI: `{result.midi_path}`")
    if result.sweep:
        with st.expander("Auto threshold sweep"):
            st.caption("One ONNX inference, post-processing swept over the grid:")
            st.dataframe(result.sweep)
    if result.midi_path is not None and result.midi_path.exists():
        st.download_button(
            "Download MIDI",
            data=result.midi_path.read_bytes(),
            file_name=result.midi_path.name,
            mime="audio/midi",
            width="stretch",
        )
    if result.notes:
        st.plotly_chart(_transcription_piano_roll_figure(result.notes), width="stretch")
        with st.expander("Notes"):
            st.dataframe(
                [
                    {
                        "pitch": n.pitch,
                        "name": MIDI_NOTE_TO_NAME[n.pitch]
                        if n.pitch < len(MIDI_NOTE_TO_NAME)
                        else str(n.pitch),
                        "onset_s": round(n.onset, 3),
                        "offset_s": round(n.offset, 3),
                        "instrument": n.instrument,
                        "velocity": n.velocity,
                    }
                    for n in result.notes
                ]
            )


COMMON_KEYS: tuple[str, ...] = tuple(
    f"{t} {m}"
    for t in ("C", "G", "D", "A", "E", "B", "F", "B-", "E-", "A-")
    for m in ("major", "minor")
)


def _find_chords_lab() -> Path | None:
    """The chords lab for the current source AND zoom range, if it exists.

    The exact lab name is stored in session state when the Analysis tab renders
    (chords_{source}_{backend}.lab, or ..._zoom_{start}_{end}.lab in zoom mode),
    so the score chord grid can never pick up a stale lab from another stem or
    another time range.
    """
    stems_dir_str = st.session_state.get(SESSION_KEY_STEMS_DIR)
    lab_name = st.session_state.get(SESSION_KEY_CHORDS_LAB)
    if not stems_dir_str or not lab_name:
        return None
    from urllib.parse import unquote

    stems_dir = Path(unquote(str(stems_dir_str)))
    lab = stems_dir / str(lab_name)
    return lab if lab.exists() else None


def _render_score_options() -> tuple[str, str, str, bool] | None:
    """
    Render the score option widgets inside the Actions column.

    Returns
    -------
    tuple of (engine, key, time_signature, include_chords) or None
        None when no transcription is available yet.
    """
    result = st.session_state.get(SESSION_KEY_TRANSCRIPTION_RESULT)
    if result is None:
        st.caption("Transcribe first.")
        return None

    # No UI choice: the final PDF is always the Standard engine — one merged
    # piano grand staff (treble over bass), regardless of the transcription
    # backend. The Advanced per-instrument sheets are not surfaced in the UI.
    engine = "music21"

    # Key: detected value shown, editable before engraving.
    detected_key = st.session_state.get("score_detected_key", "")
    key_choices = ["Auto-detect"] + list(COMMON_KEYS)
    default_idx = key_choices.index(detected_key) if detected_key in key_choices else 0
    key_choice = st.selectbox("Key", key_choices, index=default_idx)
    time_sig = st.selectbox("Time signature", ["4/4", "3/4", "2/4", "6/8"], index=0)

    chords_lab = _find_chords_lab()
    include_chords = st.checkbox(
        "Include the chord grid" + (f" ({chords_lab.name})" if chords_lab else " (no .lab found)"),
        value=chords_lab is not None,
        disabled=chords_lab is None,
    )
    return engine, key_choice, time_sig, include_chords


def _format_timestamp(seconds: float) -> str:
    """Format seconds as m:ss for the score title (zoom range)."""
    total = max(0, int(round(seconds)))
    return f"{total // 60}:{total % 60:02d}"


def _normalize_score_key(key_choice: str, detected_key: str) -> str | None:
    """Map the Key selectbox value to a ScoreOptions key (None = auto-detect).

    The selectbox is pre-filled with the last detected key, so that value must
    normalize back to None or every rerun busts the score cache.
    """
    if key_choice == "Auto-detect" or (detected_key and key_choice == detected_key):
        return None
    return key_choice


def _run_score(options: tuple[str, str, str, bool]) -> None:
    """
    Run the score engraving action and store the result in session state.

    Parameters
    ----------
    options : tuple of (engine, key, time_signature, include_chords)
        Values from the score option widgets.

    Returns
    -------
    None
    """
    from music_workbench.chords.inspection import read_chords_lab
    from music_workbench.score import (
        ScoreOptions,
        SheetsUnavailableError,
        muscriptor_sheets,
        score_from_transcription,
    )
    from music_workbench.transcription.errors import TranscriptionError

    engine, key_choice, time_sig, include_chords = options
    result = st.session_state.get(SESSION_KEY_TRANSCRIPTION_RESULT)
    if result is None:
        return

    # The Key selectbox is pre-filled with the previously detected key; treat
    # that selection as "Auto-detect" so a rerun with unchanged inputs still
    # hits the score cache instead of busting it with an explicit key.
    detected_key = str(st.session_state.get("score_detected_key", ""))
    key = _normalize_score_key(key_choice, detected_key)

    # Title: "track name - stem name" when both are known, plus the zoom range
    # as timestamps when the analysis runs on a sub-range.
    track_name = str(st.session_state.get(SESSION_KEY_TRACK_NAME, ""))
    source_key = str(st.session_state.get(SESSION_KEY_ANALYSIS_SOURCE, ""))
    if track_name and source_key and track_name != source_key:
        title = f"{track_name} - {source_key}"
    else:
        title = source_key or track_name or None
    if title and st.session_state.get(SESSION_KEY_ZOOM, False):
        start = float(st.session_state.get(SESSION_KEY_ZOOM_START_S, 0.0))
        end = float(st.session_state.get(SESSION_KEY_ZOOM_END_S, 0.0))
        title = f"{title} ({_format_timestamp(start)}–{_format_timestamp(end)})"

    chords_lab = _find_chords_lab()
    chords = read_chords_lab(chords_lab) if (include_chords and chords_lab) else None
    on_progress = _make_progress_ui()
    try:
        with st.spinner("Engraving in progress (MuseScore can be slow)…"):
            score_out_dir = _track_output_dir() / "score"
            if engine == "muscriptor":
                try:
                    score_result = muscriptor_sheets(
                        result, output_dir=score_out_dir, progress=on_progress
                    )
                except SheetsUnavailableError:
                    # Advanced unavailable at run time (e.g. MuseScore 4 missing):
                    # silently fall back to the Standard combined PDF.
                    engine = "music21"
            if engine == "music21":
                score_options = ScoreOptions(
                    key=key,
                    time_signature=time_sig,
                    include_chords=include_chords and chords is not None,
                    title=title,
                )
                score_result = score_from_transcription(
                    result,
                    chords=chords,
                    options=score_options,
                    output_dir=score_out_dir,
                    progress=on_progress,
                )
    except (SheetsUnavailableError, TranscriptionError, ValueError) as exc:
        st.error(str(exc))
        return

    st.session_state[SESSION_KEY_SCORE_RESULT] = score_result
    st.session_state["score_detected_key"] = score_result.key


def _render_score_result(score_result: ScoreResult) -> None:
    """
    Render a score result: summary, warnings, downloads (no in-app PDF preview).

    Parameters
    ----------
    score_result : ScoreResult
        Score result to display.

    Returns
    -------
    None
    """
    st.success(
        f"Score generated ({score_result.engine}) — key {score_result.key}, "
        f"{score_result.time_signature}"
    )
    for warning in score_result.warnings:
        st.warning(warning)

    st.download_button(
        "Download MusicXML",
        data=score_result.musicxml_path.read_bytes(),
        file_name=score_result.musicxml_path.name,
        mime="application/vnd.recordare.musicxml+xml",
        width="stretch",
    )
    if score_result.pdf_path is not None and score_result.pdf_path.exists():
        st.download_button(
            "Download PDF",
            data=score_result.pdf_path.read_bytes(),
            file_name=score_result.pdf_path.name,
            mime="application/pdf",
            width="stretch",
        )
    for extra in score_result.extra_files:
        if extra.suffix == ".pdf" and extra.exists():
            st.download_button(
                f"{extra.name}",
                data=extra.read_bytes(),
                file_name=extra.name,
                mime="application/pdf",
            )


def main() -> None:
    """
    Streamlit UI entrypoint.

    Returns
    -------
    None
    """
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    inject_ui_tweaks()
    st.title(APP_TITLE)

    WORK_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    _init_session_state()
    sep_backend, selected_model, active_workspace, _selected_backend = _render_sidebar()

    if active_workspace == "Audio Analysis":
        st.caption("Load a track, isolate its stems, then analyze, transcribe and engrave.")
        tab_split, tab_analysis = st.tabs(["Stem separation", "Analysis"])
        with tab_split:
            _render_split_tab(model=selected_model, backend=sep_backend)
        with tab_analysis:
            _render_analysis_tab()
    else:
        st.caption("Connect a MIDI keyboard to view live notes, chords, and exercises.")
        _render_live_harmony_tab()


if __name__ == "__main__":
    main()
