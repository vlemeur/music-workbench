"""Live harmony: chord vocabulary, MIDI input, and real-time chord detection."""

from music_workbench.live_harmony.chord_detector import (
    ChordDetectionResult,
    ChordDetector,
    LiveChordDetector,
)
from music_workbench.live_harmony.chord_library import (
    detect_chord_from_notes,
    detect_chords_from_notes,
    get_chord_notes,
)
from music_workbench.live_harmony.midi import (
    MIDIDeviceQueryResult,
    MIDIHandler,
    list_midi_devices,
    query_midi_devices,
)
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

__all__ = [
    "ChordDetectionResult",
    "ChordDetector",
    "LiveChordDetector",
    "MIDIDeviceQueryResult",
    "MIDIHandler",
    "VISIBLE_MAJOR_KEYS",
    "VISIBLE_MINOR_KEYS",
    "build_visible_exercises",
    "compare_note_sets",
    "detect_chord_from_notes",
    "detect_chords_from_notes",
    "display_chord_symbol",
    "export_live_chord_progression_svg",
    "get_chord_notes",
    "list_midi_devices",
    "query_midi_devices",
    "render_detected_voicing_gallery",
    "render_played_chord_gallery",
    "render_progression_svg",
]
