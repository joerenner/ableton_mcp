"""FastMCP server for Ableton Live control."""

from fastmcp import FastMCP

from .connection import get_connection

mcp = FastMCP("Ableton Live", instructions="""
MCP server for controlling Ableton Live. Provides tools for:
- Session info and playback control
- Track management (create, rename, volume, pan, mute, solo)
- Clip operations (info, properties, fire, stop)
- Warp markers (get, add, move, remove) — the core warping workflow
- Arrangement view clips
- MIDI notes (get, add, remove)

Clips are addressed by track_index + clip_index (session view) or
track_index + clip_index + arrangement=True (arrangement view).

Warp marker workflow:
1. get_clip_info to see the clip's state and file_path
2. get_warp_markers to read existing markers
3. add_warp_marker to place new markers at beat/sample positions
4. move_warp_marker to shift markers (this is how you warp/time-stretch)
5. remove_warp_marker to delete markers

Warp modes: 0=Beats, 1=Tones, 2=Texture, 3=Re-Pitch, 4=Complex, 6=Complex Pro
""")


def _cmd(command: str, params: dict | None = None) -> dict:
    return get_connection().send_command(command, params)


# ── Session / Playback ──


@mcp.tool()
def get_session_info() -> dict:
    """Get Ableton session info: tempo, time signature, play state, track/scene counts."""
    return _cmd("get_session_info")


@mcp.tool()
def get_tracks() -> dict:
    """Get all tracks with names, mute/solo/arm state, volume, panning."""
    return _cmd("get_tracks")


@mcp.tool()
def play() -> dict:
    """Start playback."""
    return _cmd("play")


@mcp.tool()
def stop() -> dict:
    """Stop playback."""
    return _cmd("stop")


@mcp.tool()
def set_tempo(bpm: float) -> dict:
    """Set the session tempo in BPM (20-999)."""
    return _cmd("set_tempo", {"bpm": bpm})


# ── Clip Operations ──


@mcp.tool()
def get_clip_info(track_index: int, clip_index: int, arrangement: bool = False) -> dict:
    """Get clip details: name, length, loop points, warp state, audio file path, etc.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot number (session) or clip number (arrangement), 0-indexed
        arrangement: If True, look in arrangement view instead of session view
    """
    return _cmd("get_clip_info", {
        "track_index": track_index, "clip_index": clip_index, "arrangement": arrangement,
    })


@mcp.tool()
def set_clip_property(
    track_index: int, clip_index: int, property: str, value: float | int | bool | str,
    arrangement: bool = False,
) -> dict:
    """Set a clip property. Allowed: name, looping, loop_start, loop_end,
    start_marker, end_marker, pitch_coarse, pitch_fine, gain.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        property: Property name to set
        value: New value
        arrangement: If True, target arrangement clip
    """
    numeric_props = {
        "loop_start", "loop_end", "start_marker", "end_marker",
        "pitch_coarse", "pitch_fine", "gain",
    }
    if property in numeric_props:
        value = float(value)
    return _cmd("set_clip_property", {
        "track_index": track_index, "clip_index": clip_index,
        "property": property, "value": value, "arrangement": arrangement,
    })


@mcp.tool()
def fire_clip(track_index: int, clip_index: int) -> dict:
    """Fire (trigger) a clip in session view.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot number (0-indexed)
    """
    return _cmd("fire_clip", {"track_index": track_index, "clip_index": clip_index})


@mcp.tool()
def stop_clip(track_index: int, clip_index: int) -> dict:
    """Stop a clip in session view.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot number (0-indexed)
    """
    return _cmd("stop_clip", {"track_index": track_index, "clip_index": clip_index})


# ── Warp Markers ──


@mcp.tool()
def get_warp_markers(track_index: int, clip_index: int, arrangement: bool = False) -> dict:
    """Get all warp markers from an audio clip. Returns list of {beat_time, sample_time}.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        arrangement: If True, target arrangement clip
    """
    return _cmd("get_warp_markers", {
        "track_index": track_index, "clip_index": clip_index, "arrangement": arrangement,
    })


@mcp.tool()
def add_warp_marker(
    track_index: int, clip_index: int, beat_time: float,
    sample_time: float | None = None, arrangement: bool = False,
) -> dict:
    """Add a warp marker to an audio clip.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        beat_time: Position in beats where the marker should be placed
        sample_time: Optional sample position to anchor to
        arrangement: If True, target arrangement clip
    """
    params = {"track_index": track_index, "clip_index": clip_index, "beat_time": beat_time, "arrangement": arrangement}
    if sample_time is not None:
        params["sample_time"] = sample_time
    return _cmd("add_warp_marker", params)


@mcp.tool()
def move_warp_marker(
    track_index: int, clip_index: int, beat_time: float, new_beat_time: float,
    arrangement: bool = False,
) -> dict:
    """Move a warp marker to a new beat position. This is how you warp/time-stretch audio.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        beat_time: Current beat position of the marker
        new_beat_time: New beat position to move the marker to
        arrangement: If True, target arrangement clip
    """
    return _cmd("move_warp_marker", {
        "track_index": track_index, "clip_index": clip_index,
        "beat_time": beat_time, "new_beat_time": new_beat_time, "arrangement": arrangement,
    })


@mcp.tool()
def remove_warp_marker(
    track_index: int, clip_index: int, beat_time: float, arrangement: bool = False,
) -> dict:
    """Remove a warp marker at the given beat position.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        beat_time: Beat position of the marker to remove
        arrangement: If True, target arrangement clip
    """
    return _cmd("remove_warp_marker", {
        "track_index": track_index, "clip_index": clip_index,
        "beat_time": beat_time, "arrangement": arrangement,
    })


@mcp.tool()
def set_warp_mode(track_index: int, clip_index: int, mode: int, arrangement: bool = False) -> dict:
    """Set the warp mode for an audio clip.

    Modes: 0=Beats, 1=Tones, 2=Texture, 3=Re-Pitch, 4=Complex, 6=Complex Pro

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        mode: Warp mode number
        arrangement: If True, target arrangement clip
    """
    return _cmd("set_warp_mode", {
        "track_index": track_index, "clip_index": clip_index, "mode": mode, "arrangement": arrangement,
    })


@mcp.tool()
def set_warping(track_index: int, clip_index: int, enabled: bool, arrangement: bool = False) -> dict:
    """Enable or disable warping on an audio clip.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        enabled: True to enable warping, False to disable
        arrangement: If True, target arrangement clip
    """
    return _cmd("set_warping", {
        "track_index": track_index, "clip_index": clip_index,
        "enabled": enabled, "arrangement": arrangement,
    })


# ── Track Operations ──


@mcp.tool()
def create_audio_track(index: int = -1) -> dict:
    """Create a new audio track. Index -1 appends at end.

    Args:
        index: Position to insert the track (-1 for end)
    """
    return _cmd("create_audio_track", {"index": index})


@mcp.tool()
def create_midi_track(index: int = -1) -> dict:
    """Create a new MIDI track. Index -1 appends at end.

    Args:
        index: Position to insert the track (-1 for end)
    """
    return _cmd("create_midi_track", {"index": index})


@mcp.tool()
def set_track_name(track_index: int, name: str) -> dict:
    """Rename a track.

    Args:
        track_index: Track number (0-indexed)
        name: New track name
    """
    return _cmd("set_track_name", {"track_index": track_index, "name": name})


@mcp.tool()
def set_track_volume(track_index: int, volume: float) -> dict:
    """Set track volume (0.0 to 1.0, where 0.85 ≈ 0dB).

    Args:
        track_index: Track number (0-indexed)
        volume: Volume level (0.0 to 1.0)
    """
    return _cmd("set_track_volume", {"track_index": track_index, "volume": volume})


@mcp.tool()
def set_track_panning(track_index: int, panning: float) -> dict:
    """Set track panning (-1.0 = full left, 0.0 = center, 1.0 = full right).

    Args:
        track_index: Track number (0-indexed)
        panning: Pan position (-1.0 to 1.0)
    """
    return _cmd("set_track_panning", {"track_index": track_index, "panning": panning})


@mcp.tool()
def set_track_mute(track_index: int, mute: bool) -> dict:
    """Mute or unmute a track.

    Args:
        track_index: Track number (0-indexed)
        mute: True to mute, False to unmute
    """
    return _cmd("set_track_mute", {"track_index": track_index, "mute": mute})


@mcp.tool()
def set_track_solo(track_index: int, solo: bool) -> dict:
    """Solo or unsolo a track.

    Args:
        track_index: Track number (0-indexed)
        solo: True to solo, False to unsolo
    """
    return _cmd("set_track_solo", {"track_index": track_index, "solo": solo})


@mcp.tool()
def get_arrangement_clips(track_index: int | None = None) -> dict:
    """Get clips in the arrangement view. Optionally filter by track.

    Returns list of clips with start_time, end_time, name, track info.

    Args:
        track_index: Optional track to filter by (None = all tracks)
    """
    params = {}
    if track_index is not None:
        params["track_index"] = track_index
    return _cmd("get_arrangement_clips", params)


# ── MIDI Notes ──


@mcp.tool()
def get_notes(
    track_index: int, clip_index: int,
    from_time: float = 0.0, from_pitch: int = 0,
    time_span: float | None = None, pitch_span: int = 128,
    arrangement: bool = False,
) -> dict:
    """Get MIDI notes from a clip. Returns list of {pitch, start_time, duration, velocity, mute}.

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        from_time: Start time in beats (default 0)
        from_pitch: Lowest pitch to include (default 0)
        time_span: Duration in beats (default: clip length)
        pitch_span: Number of pitches to include (default 128)
        arrangement: If True, target arrangement clip
    """
    params = {
        "track_index": track_index, "clip_index": clip_index,
        "from_time": from_time, "from_pitch": from_pitch,
        "pitch_span": pitch_span, "arrangement": arrangement,
    }
    if time_span is not None:
        params["time_span"] = time_span
    return _cmd("get_notes", params)


@mcp.tool()
def add_notes(
    track_index: int, clip_index: int,
    notes: list[dict],
    arrangement: bool = False,
) -> dict:
    """Add MIDI notes to a clip.

    Each note dict: {pitch: int, start_time: float, duration: float, velocity?: float, mute?: bool}

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        notes: List of note dicts with pitch, start_time, duration (velocity defaults to 100)
        arrangement: If True, target arrangement clip
    """
    return _cmd("add_notes", {
        "track_index": track_index, "clip_index": clip_index,
        "notes": notes, "arrangement": arrangement,
    })


@mcp.tool()
def remove_notes(
    track_index: int, clip_index: int,
    note_ids: list[int] | None = None,
    from_time: float = 0.0, from_pitch: int = 0,
    time_span: float | None = None, pitch_span: int = 128,
    arrangement: bool = False,
) -> dict:
    """Remove MIDI notes from a clip. Prefer note_ids if available (from get_notes).

    Args:
        track_index: Track number (0-indexed)
        clip_index: Clip slot/arrangement clip number (0-indexed)
        note_ids: Specific note IDs to remove (preferred, from get_notes)
        from_time: Start time for range removal
        from_pitch: Lowest pitch for range removal
        time_span: Duration for range removal
        pitch_span: Pitch range for range removal
        arrangement: If True, target arrangement clip
    """
    params = {
        "track_index": track_index, "clip_index": clip_index, "arrangement": arrangement,
    }
    if note_ids:
        params["note_ids"] = note_ids
    else:
        params["from_time"] = from_time
        params["from_pitch"] = from_pitch
        if time_span is not None:
            params["time_span"] = time_span
        params["pitch_span"] = pitch_span
    return _cmd("remove_notes", params)
