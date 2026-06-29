"""
Command handlers for AbletonMCP Remote Script.

Each handler method is named cmd_{command_name} and receives params dict.
Dispatched from the main thread via update_display().
"""


class CommandHandlers(object):

    def __init__(self, control_surface):
        self._cs = control_surface

    @property
    def song(self):
        return self._cs.song()

    def dispatch(self, command, params):
        method_name = "cmd_" + command
        method = getattr(self, method_name, None)
        if method is None:
            raise ValueError("Unknown command: %s" % command)
        return method(params)

    # ── Phase 1: Session Info ──

    def cmd_get_session_info(self, params):
        song = self.song
        return {
            "tempo": song.tempo,
            "signature_numerator": song.signature_numerator,
            "signature_denominator": song.signature_denominator,
            "is_playing": song.is_playing,
            "track_count": len(song.tracks),
            "return_track_count": len(song.return_tracks),
            "scene_count": len(song.scenes),
            "song_length": song.song_length,
        }

    # ── Phase 2: Playback + Tracks ──

    def cmd_play(self, params):
        self.song.start_playing()
        return {"status": "playing"}

    def cmd_stop(self, params):
        self.song.stop_playing()
        return {"status": "stopped"}

    def cmd_set_tempo(self, params):
        bpm = params.get("bpm")
        if bpm is None:
            raise ValueError("bpm parameter required")
        bpm = float(bpm)
        if bpm < 20 or bpm > 999:
            raise ValueError("bpm must be between 20 and 999")
        self.song.tempo = bpm
        return {"tempo": self.song.tempo}

    def cmd_get_tracks(self, params):
        tracks = []
        for i, track in enumerate(self.song.tracks):
            info = {
                "index": i,
                "name": track.name,
                "mute": track.mute,
                "solo": track.solo,
                "is_foldable": track.is_foldable,
                "can_be_armed": track.can_be_armed,
            }
            if track.can_be_armed:
                info["arm"] = track.arm
            if hasattr(track.mixer_device, "volume"):
                info["volume"] = track.mixer_device.volume.value
            if hasattr(track.mixer_device, "panning"):
                info["panning"] = track.mixer_device.panning.value
            tracks.append(info)
        return {"tracks": tracks}

    # ── Phase 3: Clips + Warp Markers ──

    def _get_clip(self, params):
        track_idx = params.get("track_index")
        clip_idx = params.get("clip_index")
        if track_idx is None or clip_idx is None:
            raise ValueError("track_index and clip_index required")
        track_idx = int(track_idx)
        clip_idx = int(clip_idx)
        tracks = self.song.tracks
        if track_idx < 0 or track_idx >= len(tracks):
            raise ValueError("track_index %d out of range (0-%d)" % (track_idx, len(tracks) - 1))
        track = tracks[track_idx]
        clip_slots = track.clip_slots
        if clip_idx < 0 or clip_idx >= len(clip_slots):
            raise ValueError("clip_index %d out of range (0-%d)" % (clip_idx, len(clip_slots) - 1))
        clip = clip_slots[clip_idx].clip
        if clip is None:
            raise ValueError("No clip at track %d, slot %d" % (track_idx, clip_idx))
        return clip

    def _get_arrangement_clip(self, params):
        """Get a clip from the arrangement view by track index and clip index."""
        track_idx = params.get("track_index")
        clip_idx = params.get("clip_index")
        if track_idx is None or clip_idx is None:
            raise ValueError("track_index and clip_index required")
        track_idx = int(track_idx)
        clip_idx = int(clip_idx)
        tracks = self.song.tracks
        if track_idx < 0 or track_idx >= len(tracks):
            raise ValueError("track_index %d out of range" % track_idx)
        track = tracks[track_idx]
        if not hasattr(track, "arrangement_clips"):
            raise ValueError("Track does not support arrangement_clips (requires Live 11+)")
        clips = track.arrangement_clips
        if clip_idx < 0 or clip_idx >= len(clips):
            raise ValueError("clip_index %d out of range (0-%d)" % (clip_idx, len(clips) - 1))
        return clips[clip_idx]

    def cmd_get_clip_info(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        info = {
            "name": clip.name,
            "length": clip.length,
            "is_audio_clip": clip.is_audio_clip,
            "is_midi_clip": clip.is_midi_clip,
            "looping": clip.looping,
            "loop_start": clip.loop_start,
            "loop_end": clip.loop_end,
            "start_marker": clip.start_marker,
            "end_marker": clip.end_marker,
            "is_playing": clip.is_playing,
            "is_triggered": clip.is_triggered,
        }
        if clip.is_audio_clip:
            info["warping"] = clip.warping
            info["warp_mode"] = clip.warp_mode
            if hasattr(clip, "pitch_coarse"):
                info["pitch_coarse"] = clip.pitch_coarse
            if hasattr(clip, "pitch_fine"):
                info["pitch_fine"] = clip.pitch_fine
            if hasattr(clip, "gain"):
                info["gain"] = clip.gain
            if hasattr(clip, "file_path"):
                info["file_path"] = clip.file_path
            elif hasattr(clip, "sample"):
                try:
                    info["file_path"] = clip.sample.file_path
                except Exception:
                    pass
        return info

    def cmd_set_clip_property(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        allowed = {
            "name", "looping", "loop_start", "loop_end",
            "start_marker", "end_marker",
            "pitch_coarse", "pitch_fine", "gain",
        }
        prop = params.get("property")
        value = params.get("value")
        if prop is None or value is None:
            raise ValueError("property and value required")
        if prop not in allowed:
            raise ValueError("Property '%s' not allowed. Allowed: %s" % (prop, ", ".join(sorted(allowed))))
        numeric_props = {
            "loop_start", "loop_end", "start_marker", "end_marker",
            "pitch_coarse", "pitch_fine", "gain",
        }
        if prop in numeric_props:
            value = float(value)
        setattr(clip, prop, value)
        return {"property": prop, "value": getattr(clip, prop)}

    def cmd_fire_clip(self, params):
        clip = self._get_clip(params)
        clip.fire()
        return {"status": "fired"}

    def cmd_stop_clip(self, params):
        clip = self._get_clip(params)
        clip.stop()
        return {"status": "stopped"}

    def cmd_debug_warp_api(self, params):
        """Introspect the warp marker API to find the right way to add markers."""
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        info = {}
        info["clip_type"] = str(type(clip))

        if hasattr(clip, "warp_markers") and len(clip.warp_markers) > 0:
            wm = clip.warp_markers[0]
            info["marker_type"] = str(type(wm))
            info["marker_class"] = type(wm).__name__
            info["marker_module"] = str(getattr(type(wm), "__module__", "unknown"))
            info["marker_dir"] = [a for a in dir(wm) if not a.startswith("_")]
            info["marker_beat_time"] = wm.beat_time
            info["marker_sample_time"] = wm.sample_time
            # Try constructing from class
            try:
                new_wm = type(wm)(2.0, 19.0)
                info["construct_2arg"] = "OK: " + str(new_wm)
                info["new_wm_beat"] = new_wm.beat_time
                info["new_wm_sample"] = new_wm.sample_time
            except Exception as e:
                info["construct_2arg"] = "FAIL: " + str(e)
            try:
                new_wm = type(wm)(beat_time=2.0, sample_time=19.0)
                info["construct_kwargs"] = "OK: " + str(new_wm)
                info["kwargs_beat"] = new_wm.beat_time
                info["kwargs_sample"] = new_wm.sample_time
            except Exception as e:
                info["construct_kwargs"] = "FAIL: " + str(e)
            # Try swapped args
            try:
                new_wm = type(wm)(19.0, 2.0)
                info["construct_swapped"] = "OK"
                info["swapped_beat"] = new_wm.beat_time
                info["swapped_sample"] = new_wm.sample_time
            except Exception as e:
                info["construct_swapped"] = "FAIL: " + str(e)

        # Check Live module
        try:
            import Live
            info["live_dir"] = [a for a in dir(Live) if "arp" in a.lower() or "arker" in a.lower()]
        except Exception as e:
            info["live_import"] = str(e)

        try:
            import Live.Clip
            info["clip_module_dir"] = [a for a in dir(Live.Clip) if "arp" in a.lower() or "arker" in a.lower()]
        except Exception as e:
            info["clip_module"] = str(e)

        # Check add_warp_marker signature
        add_method = getattr(clip, "add_warp_marker", None)
        if add_method:
            info["add_method_type"] = str(type(add_method))
            info["add_method_doc"] = str(getattr(add_method, "__doc__", "none"))

        return info

    def cmd_get_warp_markers(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        if not clip.is_audio_clip:
            raise ValueError("Clip is not an audio clip")
        if not clip.warping:
            raise ValueError("Warping is not enabled on this clip")
        markers = []
        if hasattr(clip, "warp_markers"):
            for wm in clip.warp_markers:
                markers.append({
                    "beat_time": wm.beat_time,
                    "sample_time": wm.sample_time,
                })
        return {"warp_markers": markers}

    def cmd_add_warp_marker(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        if not clip.is_audio_clip:
            raise ValueError("Clip is not an audio clip")
        beat_time = params.get("beat_time")
        sample_time = params.get("sample_time")
        if beat_time is None:
            raise ValueError("beat_time required")
        beat_time = float(beat_time)

        # If no sample_time given, interpolate from existing markers
        if sample_time is None and hasattr(clip, "warp_markers"):
            markers = list(clip.warp_markers)
            if len(markers) >= 2:
                # Find surrounding markers and interpolate
                for i in range(len(markers) - 1):
                    if markers[i].beat_time <= beat_time <= markers[i + 1].beat_time:
                        ratio = (beat_time - markers[i].beat_time) / (markers[i + 1].beat_time - markers[i].beat_time)
                        sample_time = markers[i].sample_time + ratio * (markers[i + 1].sample_time - markers[i].sample_time)
                        break
                if sample_time is None:
                    # Extrapolate from first two markers
                    rate = (markers[1].sample_time - markers[0].sample_time) / (markers[1].beat_time - markers[0].beat_time)
                    sample_time = markers[0].sample_time + (beat_time - markers[0].beat_time) * rate

        if sample_time is not None:
            sample_time = float(sample_time)

        # Construct WarpMarker from existing marker's type (Ableton 12+)
        # Constructor is WarpMarker(sample_time, beat_time) — NOT (beat, sample)!
        marker_class = type(clip.warp_markers[0])
        if sample_time is None:
            sample_time = 0.0
        wm = marker_class(sample_time, beat_time)
        clip.add_warp_marker(wm)
        return {"status": "added", "beat_time": beat_time, "sample_time": sample_time}

    def cmd_move_warp_marker(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        if not clip.is_audio_clip:
            raise ValueError("Clip is not an audio clip")
        beat_time = params.get("beat_time")
        new_beat_time = params.get("new_beat_time")
        if beat_time is None or new_beat_time is None:
            raise ValueError("beat_time and new_beat_time required")
        beat_time = float(beat_time)
        new_beat_time = float(new_beat_time)
        distance = new_beat_time - beat_time
        try:
            clip.move_warp_marker(beat_time, distance)
        except TypeError:
            # Newer API might need different args — try finding and modifying the marker
            if hasattr(clip, "warp_markers"):
                for wm in clip.warp_markers:
                    if abs(wm.beat_time - beat_time) < 0.001:
                        wm.beat_time = new_beat_time
                        break
        return {"status": "moved", "from": beat_time, "to": new_beat_time}

    def cmd_remove_warp_marker(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        if not clip.is_audio_clip:
            raise ValueError("Clip is not an audio clip")
        beat_time = params.get("beat_time")
        if beat_time is None:
            raise ValueError("beat_time required")
        beat_time = float(beat_time)
        # Try multiple API names — varies by Ableton version
        for method_name in ("remove_warp_marker", "delete_warp_marker"):
            if hasattr(clip, method_name):
                try:
                    getattr(clip, method_name)(beat_time)
                    return {"status": "removed", "beat_time": beat_time}
                except TypeError:
                    # Might need the marker object instead of beat_time
                    if hasattr(clip, "warp_markers"):
                        for wm in clip.warp_markers:
                            if abs(wm.beat_time - beat_time) < 0.001:
                                getattr(clip, method_name)(wm)
                                return {"status": "removed", "beat_time": beat_time}
        raise ValueError("No remove/delete warp_marker method available")

    def cmd_set_warp_mode(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        if not clip.is_audio_clip:
            raise ValueError("Clip is not an audio clip")
        mode = params.get("mode")
        if mode is None:
            raise ValueError("mode required (0=Beats, 1=Tones, 2=Texture, 3=Re-Pitch, 4=Complex, 6=Complex Pro)")
        clip.warp_mode = int(mode)
        return {"warp_mode": clip.warp_mode}

    def cmd_set_warping(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        if not clip.is_audio_clip:
            raise ValueError("Clip is not an audio clip")
        enabled = params.get("enabled")
        if enabled is None:
            raise ValueError("enabled parameter required (true/false)")
        clip.warping = bool(enabled)
        return {"warping": clip.warping}

    # ── Phase 4: Track Operations + Arrangement ──

    def cmd_create_audio_track(self, params):
        index = params.get("index", -1)
        song = self.song
        song.create_audio_track(int(index))
        return {"status": "created", "track_count": len(song.tracks)}

    def cmd_create_midi_track(self, params):
        index = params.get("index", -1)
        song = self.song
        song.create_midi_track(int(index))
        return {"status": "created", "track_count": len(song.tracks)}

    def cmd_set_track_name(self, params):
        track_idx = params.get("track_index")
        name = params.get("name")
        if track_idx is None or name is None:
            raise ValueError("track_index and name required")
        track = self.song.tracks[int(track_idx)]
        track.name = str(name)
        return {"name": track.name}

    def cmd_set_track_volume(self, params):
        track_idx = params.get("track_index")
        volume = params.get("volume")
        if track_idx is None or volume is None:
            raise ValueError("track_index and volume required")
        track = self.song.tracks[int(track_idx)]
        track.mixer_device.volume.value = float(volume)
        return {"volume": track.mixer_device.volume.value}

    def cmd_set_track_panning(self, params):
        track_idx = params.get("track_index")
        panning = params.get("panning")
        if track_idx is None or panning is None:
            raise ValueError("track_index and panning required")
        track = self.song.tracks[int(track_idx)]
        track.mixer_device.panning.value = float(panning)
        return {"panning": track.mixer_device.panning.value}

    def cmd_set_track_mute(self, params):
        track_idx = params.get("track_index")
        mute = params.get("mute")
        if track_idx is None or mute is None:
            raise ValueError("track_index and mute required")
        track = self.song.tracks[int(track_idx)]
        track.mute = bool(mute)
        return {"mute": track.mute}

    def cmd_set_track_solo(self, params):
        track_idx = params.get("track_index")
        solo = params.get("solo")
        if track_idx is None or solo is None:
            raise ValueError("track_index and solo required")
        track = self.song.tracks[int(track_idx)]
        track.solo = bool(solo)
        return {"solo": track.solo}

    def cmd_get_arrangement_clips(self, params):
        track_idx = params.get("track_index")
        if track_idx is not None:
            tracks_to_scan = [(int(track_idx), self.song.tracks[int(track_idx)])]
        else:
            tracks_to_scan = list(enumerate(self.song.tracks))

        result = []
        for i, track in tracks_to_scan:
            if not hasattr(track, "arrangement_clips"):
                continue
            for j, clip in enumerate(track.arrangement_clips):
                result.append({
                    "track_index": i,
                    "track_name": track.name,
                    "clip_index": j,
                    "name": clip.name,
                    "start_time": clip.start_time,
                    "end_time": clip.end_time,
                    "length": clip.length,
                    "is_audio_clip": clip.is_audio_clip,
                    "is_midi_clip": clip.is_midi_clip,
                })
        return {"clips": result}

    # ── Phase 5: MIDI Notes ──

    def cmd_get_notes(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        if not clip.is_midi_clip:
            raise ValueError("Clip is not a MIDI clip")

        from_time = float(params.get("from_time", 0))
        from_pitch = int(params.get("from_pitch", 0))
        time_span = float(params.get("time_span", clip.length))
        pitch_span = int(params.get("pitch_span", 128))

        notes = []
        if hasattr(clip, "get_notes_extended"):
            raw = clip.get_notes_extended(from_pitch, pitch_span, from_time, time_span)
            for note in raw:
                notes.append({
                    "pitch": note.pitch,
                    "start_time": note.start_time,
                    "duration": note.duration,
                    "velocity": note.velocity,
                    "mute": note.mute,
                    "note_id": note.note_id,
                })
        else:
            # Fallback for older API
            raw = clip.get_notes(from_time, from_pitch, time_span, pitch_span)
            for note in raw:
                notes.append({
                    "pitch": note[0],
                    "start_time": note[1],
                    "duration": note[2],
                    "velocity": note[3],
                    "mute": note[4],
                })
        return {"notes": notes}

    def cmd_add_notes(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        if not clip.is_midi_clip:
            raise ValueError("Clip is not a MIDI clip")
        notes_data = params.get("notes", [])
        if not notes_data:
            raise ValueError("notes list required")

        if hasattr(clip, "add_new_notes"):
            # Live 11+ API
            note_specs = []
            for n in notes_data:
                spec = {
                    "pitch": int(n["pitch"]),
                    "start_time": float(n["start_time"]),
                    "duration": float(n["duration"]),
                    "velocity": float(n.get("velocity", 100)),
                    "mute": bool(n.get("mute", False)),
                }
                note_specs.append(spec)
            clip.add_new_notes({"notes": note_specs})
        else:
            # Legacy API
            clip.deselect_all_notes()
            clip.replace_selected_notes()
            clip.notes_extended(len(notes_data))
            for n in notes_data:
                clip.note(
                    int(n["pitch"]),
                    float(n["start_time"]),
                    float(n["duration"]),
                    float(n.get("velocity", 100)),
                    bool(n.get("mute", False)),
                )
            clip.done()
        return {"status": "added", "count": len(notes_data)}

    def cmd_remove_notes(self, params):
        use_arrangement = params.get("arrangement", False)
        if use_arrangement:
            clip = self._get_arrangement_clip(params)
        else:
            clip = self._get_clip(params)
        if not clip.is_midi_clip:
            raise ValueError("Clip is not a MIDI clip")

        note_ids = params.get("note_ids")
        if note_ids and hasattr(clip, "remove_notes_by_id"):
            clip.remove_notes_by_id(note_ids)
            return {"status": "removed", "count": len(note_ids)}

        # Fallback: remove by range
        from_time = float(params.get("from_time", 0))
        from_pitch = int(params.get("from_pitch", 0))
        time_span = float(params.get("time_span", clip.length))
        pitch_span = int(params.get("pitch_span", 128))
        clip.remove_notes(from_time, from_pitch, time_span, pitch_span)
        return {"status": "removed"}

    # ── Phase 6: Arrangement clip repositioning ──

    def cmd_introspect_move_api(self, params):
        """Probe which Live API methods exist for moving/duplicating/deleting
        arrangement clips, so the move logic can target the right calls."""
        track_idx = int(params.get("track_index", 0))
        track = self.song.tracks[track_idx]
        info = {}
        info["track_methods"] = [a for a in dir(track)
                                 if any(k in a.lower() for k in ("clip", "delete", "duplicate"))]
        info["song_methods"] = [a for a in dir(self.song)
                                if any(k in a.lower() for k in ("clip", "delete", "duplicate"))]
        if hasattr(track, "arrangement_clips") and len(track.arrangement_clips) > 0:
            clip = track.arrangement_clips[0]
            info["clip_type"] = str(type(clip))
            info["clip_methods"] = [a for a in dir(clip)
                                    if any(k in a.lower() for k in ("move", "delete", "start_time"))]
            # Is start_time writable?
            try:
                clip.start_time = clip.start_time
                info["start_time_writable"] = True
            except Exception as e:
                info["start_time_writable"] = "FAIL: " + str(e)
        for m in ("duplicate_clip_to_arrangement", "delete_clip", "create_audio_clip"):
            info["track_has_" + m] = hasattr(track, m)
            info["song_has_" + m] = hasattr(self.song, m)
        return info

    def cmd_move_arrangement_clip(self, params):
        """Reposition an arrangement clip to dest_time by duplicating it there
        and deleting the original. Returns the new clip index."""
        track_idx = int(params["track_index"])
        clip_idx = int(params["clip_index"])
        dest = float(params["dest_time"])
        track = self.song.tracks[track_idx]
        clips = track.arrangement_clips
        clip = clips[clip_idx]
        src_start = clip.start_time

        if abs(dest - src_start) < 1e-6:
            return {"status": "noop", "start_time": src_start, "clip_index": clip_idx}

        if not hasattr(track, "duplicate_clip_to_arrangement"):
            raise ValueError("Track has no duplicate_clip_to_arrangement (Live 11+ required)")

        track.duplicate_clip_to_arrangement(clip, dest)

        # Delete the original. Try known deletion paths.
        deleted = False
        for target, meth in ((track, "delete_clip"), (self.song, "delete_clip")):
            if hasattr(target, meth):
                try:
                    getattr(target, meth)(clip)
                    deleted = True
                    break
                except Exception:
                    continue
        if not deleted and hasattr(clip, "delete"):
            try:
                clip.delete()
                deleted = True
            except Exception:
                pass

        # Find the new clip index at dest
        new_idx = None
        for j, c in enumerate(track.arrangement_clips):
            if abs(c.start_time - dest) < 1e-4:
                new_idx = j
                break
        return {
            "status": "moved",
            "from": src_start,
            "to": dest,
            "original_deleted": deleted,
            "clip_index": new_idx,
        }
