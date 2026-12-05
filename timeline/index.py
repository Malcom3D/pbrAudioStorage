# Copyright (C) 2025 Malcom3D <malcom3d.gpl@gmail.com>
#
# This file is part of pbrAudio.
#
# pbrAudio is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# pbrAudio is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with pbrAudio.  If not, see <https://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import uuid
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..lib.audio_data_type import AudioDataType
from ..utils.errors import StorageError
from .clip import ClipKind, TimelineClip
from .lane import TimelineLane
from .marker import MarkerKind, TimelineMarker
from .timebase import TempoMarker, TimeSignature, Timebase
from .track import TimelineTrack

# ----------------------------------------------------------------------
# Snapshot: what the GUI needs to re-render one viewport.
# ----------------------------------------------------------------------
@dataclass
class TimelineSnapshot:
    start_sample: int
    stop_sample: int
    timebase: Timebase
    tracks: List[TimelineTrack]
    markers: List[TimelineMarker]
    selected_clip_id: Optional[str] = None
    solo_tracks: List[str] = field(default_factory=list)
    muted_tracks: List[str] = field(default_factory=list)

class TimelineIndex:
    """
    The mutable timeline model, dual to the immutable AudioDataType tree
    in the storage backend.

    Responsibilities
    ----------------
    * **Discovery** — walk ``AudioDataType`` metadata (cheap, no audio
      touch) and synthesize tracks/lanes/clips from the storage tree.
      Each signal node becomes exactly one "occurrence" clip on lane 0,
      positioned at its own ``absolute_sample_idx``.
    * **Mutation** — add / remove / move clips, add markers, change
      tempo/signature — all in memory, cheap, GUI-friendly.
    * **Query** — range queries in absolute samples. The GUI calls
      ``snapshot(start, stop)`` and renders the result.
    * **Bridge to storage** — ``read_range`` returns a list of
      ``(clip, source_slice)`` tuples a playback engine can consume
      without touching the timeline model itself.
    """

    def __init__(self, storage_engine: Any, sample_rate: int, sfps: float, total_samples: int, collection_filter: Optional[Iterable[str]] = None, engine_filter: Optional[Iterable[str]] = None):
        """
        Parameters
        ----------
        storage_engine     : StorageEngine
        sample_rate        : int          — timeline clock
        sfps               : float        — frames per second (for BBT/frame views)
        total_samples      : int          — nominal project length
        collection_filter  : set[str]     — only discover these collections
        engine_filter      : set[str]     — only discover these engines
        """
        if sample_rate <= 0:
            raise StorageError("TimelineIndex.sample_rate must be > 0")
        if sfps <= 0:
            raise StorageError("TimelineIndex.sfps must be > 0")

        self._storage = storage_engine
        self._backend = getattr(storage_engine, "_backend", None)
        if self._backend is None:
            raise StorageError("StorageEngine backend not initialized")

        self.sample_rate = int(sample_rate)
        self.sfps = float(sfps)
        self.total_samples = int(total_samples)

        self._collection_filter = set(collection_filter) if collection_filter else None
        self._engine_filter = set(engine_filter) if engine_filter else None

        self.timebase = Timebase(sample_rate=self.sample_rate, sfps=self.sfps, tempo_map=[TempoMarker(bpm=120.0)], signature_map=[TimeSignature(4, 4)])

        self._tracks: Dict[str, TimelineTrack] = {}
        self._markers: Dict[str, TimelineMarker] = {}
        self._clips: Dict[str, TimelineClip] = {}       # flat lookup by clip_id
        self._selected_clip_id: Optional[str] = None

        self._discovered = False

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------
    def discover(self) -> int:
        """
        Walk the storage tree and synthesize timeline tracks/clips from
        metadata. Idempotent: a second call is a no-op.

        Each ``signal`` AudioDataType with a non-``none`` default_behavior
        becomes exactly one ``TimelineClip`` on lane 0 of its track.
        The clip's ``start_sample`` is taken from
        ``absolute_sample_idx`` of that signal node.
        """
        if self._discovered:
            return len(self._tracks)

        top_children = self._backend.list("/")

        # 1) Collections
        for coll_path in self._sorted_children(top_children, parent="/"):
            coll = coll_path.strip("/").split("/")[0]
            if self._collection_filter and coll not in self._collection_filter:
                continue

            # 2) Engines inside each collection
            engine_children = self._backend.list(f"/{coll}")
            for engine_path in self._sorted_children(engine_children, parent=f"/{coll}"):
                engine = engine_path.strip("/").split("/")[1]
                if self._engine_filter and engine not in self._engine_filter:
                    continue

                # 3) Objects inside each engine
                obj_children = self._backend.list(f"/{coll}/{engine}")
                for obj_path in self._sorted_children(obj_children, parent=f"/{coll}/{engine}"):
                    try:
                        obj_idx = int(obj_path.strip("/").split("/")[2])
                    except (ValueError, IndexError):
                        continue

                    # 4) Tracks inside each object
                    track_children = self._backend.list(f"/{coll}/{engine}/{obj_idx}")
                    for track_path in self._sorted_children(track_children, parent=f"/{coll}/{engine}/{obj_idx}"):
                        track_name = track_path.strip("/").split("/")[3]
                        try:
                            self._discover_track(coll, engine, obj_idx, track_name)
                        except Exception:
                            # One bad track must not abort discovery.
                            continue

        self._discovered = True
        return len(self._tracks)

    # ------------------------------------------------------------------
    def _discover_track(self, collection: str, engine: str, obj_idx: int, track_name: str) -> None:
        """Create a TimelineTrack and one TimelineClip per signal node."""
        track_meta: AudioDataType = self._backend.get_meta(
            f"/{collection}/{engine}/{obj_idx}/{track_name}"
        )

        track_id = self._make_track_id(collection, engine, obj_idx, track_name)
        if track_id in self._tracks:
            return

        track = TimelineTrack(
            track_id=track_id,
            name=track_meta.name or track_name,
            collection=collection,
            engine=engine,
            obj_idx=obj_idx,
            track_name=track_name,
            track_group=track_meta.track_group or "default",
            data_type=track_meta.data_type or "custom",
            chains=track_meta.chains,
        )

        lane = TimelineLane(
            lane_id=self._make_lane_id(track_id, 0),
            track_id=track_id,
            index=0,
            name=None,
        )
        track.add_lane(lane)

        # Each signal becomes one occurrence clip on lane 0.
        for child_idx, child_name in zip(track_meta.child_indices or [], track_meta.child_names or []):
            try:
                sig_meta: AudioDataType = self._backend.get_meta(f"/{collection}/{engine}/{obj_idx}/{track_name}", signal_idx=int(child_idx))
            except Exception:
                continue

            if sig_meta is None:
                continue
            if str(sig_meta.default_behavior) == "none":
                # The schema author explicitly said: don't contribute.
                continue

            # Absolute timeline position — the single source of truth.
            start_sample = int(sig_meta.absolute_sample_idx or 0)

            # We don't know the signal's own length without touching audio,
            # so default it to "until end of project". The GUI can trim
            # interactively; the storage layer will just return zeros
            # past the real signal end (Blosc2Backend already returns
            # padded audio on read).
            length_samples = max(1, self.total_samples - start_sample)

            clip = TimelineClip(
                clip_id=self._make_clip_id(track_id, int(child_idx)),
                kind=ClipKind.AUDIO,
                collection=collection,
                engine=engine,
                obj_idx=obj_idx,
                track_name=track_name,
                signal_name=sig_meta.name or child_name,
                start_sample=start_sample,
                length_samples=length_samples,
                offset_samples=0,
                source_length=length_samples,
                name=sig_meta.name or str(child_name),
                metadata={
                    "signal_idx": int(child_idx),
                    "sample_rate": int(sig_meta.sample_rate),
                    "track_group": str(sig_meta.track_group),
                    "data_type": str(sig_meta.data_type),
                },
            )

            lane.add_clip(clip)
            self._clips[clip.clip_id] = clip

        self._tracks[track_id] = track

    # ------------------------------------------------------------------
    # Lookup / iteration
    # ------------------------------------------------------------------
    @property
    def tracks(self) -> List[TimelineTrack]:
        return sorted(self._tracks.values(), key=lambda t: t.name.lower())

    @property
    def markers(self) -> List[TimelineMarker]:
        return sorted(self._markers.values(), key=lambda m: m.start_sample)

    def get_track(self, track_id: str) -> Optional[TimelineTrack]:
        return self._tracks.get(track_id)

    def get_clip(self, clip_id: str) -> Optional[TimelineClip]:
        return self._clips.get(clip_id)

    def get_clip_owner(self, clip_id: str) -> Optional[Tuple["TimelineTrack", "TimelineLane"]]:
        """Return (track, lane) for a clip; or None if not found."""
        for track in self._tracks.values():
            for lane in track.lanes:
                if lane.get_clip(clip_id) is not None:
                    return track, lane
        return None

    def clips_at(self, sample: int) -> List[Tuple["TimelineTrack", "TimelineLane", "TimelineClip"]]:
        """Every (track, lane, clip) whose range contains `sample`."""
        out = []
        for track in self._tracks.values():
            for lane in track.lanes:
                for clip in lane.clips:
                    if clip.contains(sample):
                        out.append((track, lane, clip))
        return out

    def clips_in_time_range(self, start: int, stop: int) -> List["TimelineClip"]:
        out = []
        for track in self._tracks.values():
            for lane in track.lanes:
                out.extend(lane.clips_in_range(start, stop))
        return out

    def clips_in_range(self, start: int, stop: int) -> List[Tuple[TimelineTrack, TimelineLane, TimelineClip]]:
        """All clips from all tracks whose timeline range intersects [start, stop)."""
        out: List[Tuple[TimelineTrack, TimelineLane, TimelineClip]] = []
        for track in self._tracks.values():
            for lane, clip in track.clips_in_range(start, stop):
                out.append((track, lane, clip))
        return out

    def get_marker(self, marker_id: str) -> Optional[TimelineMarker]:
        return self._markers.get(marker_id)

    def find_track(self, collection: str, engine: str, obj_idx: int, track_name: str) -> Optional[TimelineTrack]:
        return self._tracks.get(self._make_track_id(collection, engine, obj_idx, track_name))

    def markers_in_range(self, start: int, stop: int) -> List[TimelineMarker]:
        return [m for m in self._markers.values() if m.overlaps(start, stop)]

    # ------------------------------------------------------------------
    # Clip mutation
    # ------------------------------------------------------------------
    def add_clip(self, track_id: str, clip: TimelineClip, lane_index: int = 0) -> None:
        """
        Attach a clip to an existing track's lane.

        A normal timeline edit: create the clip here in memory; call
        ``flush_clip`` once the GUI is done and the storage metadata layer
        should reflect it.
        """
        track = self._tracks.get(track_id)
        if track is None:
            raise StorageError(f"unknown track {track_id!r}")

        lane = self._ensure_lane(track, lane_index)
        if clip.clip_id in self._clips:
            self.remove_clip(clip.clip_id)

        lane.add_clip(clip)
        self._clips[clip.clip_id] = clip

    def remove_clip(self, clip_id: str) -> bool:
        clip = self._clips.pop(clip_id, None)
        if clip is None:
            return False
        for track in self._tracks.values():
            for lane in track.lanes:
                if lane.remove_clip(clip_id):
                    return True
        return True

    def move_clip(self, clip_id: str, new_start_sample: int, new_track_id: Optional[str] = None, new_lane_index: Optional[int] = None) -> None:
        if new_start_sample < 0:
            new_start_sample = 0
        clip = self._clips.get(clip_id)
        if clip is None:
            raise StorageError(f"unknown clip {clip_id!r}")

        clip.start_sample = int(new_start_sample)

        if new_track_id is not None:
            old_track = self._find_clip_owner(clip_id)
            if old_track is not None:
                for lane in old_track.lanes:
                    lane.remove_clip(clip_id)
            new_track = self._tracks.get(new_track_id)
            if new_track is None:
                raise StorageError(f"unknown track {new_track_id!r}")
            self._ensure_lane(new_track, new_lane_index or 0).add_clip(clip)

    def contains_range(self, start: int, stop: int) -> bool:
        """True iff the clip covers [start, stop) entirely."""
        return self.start_sample <= start and stop <= self.end_sample

    def trim_clip(self, clip_id: str, new_start_sample: Optional[int] = None, new_length_samples: Optional[int] = None, new_offset_samples: Optional[int] = None) -> None:
        """
        Adjust a clip's timeline span. Does not touch audio on disk — only
        the in-memory metadata. Call ``flush_clip`` if the trim should be
        reflected by the storage read path (via ``write_clip``).
        """
        clip = self._clips.get(clip_id)
        if clip is None:
            raise StorageError(f"unknown clip {clip_id!r}")

        if new_offset_samples is not None:
            clip.offset_samples = max(0, int(new_offset_samples))
        if new_start_sample is not None:
            delta = int(new_start_sample) - clip.start_sample
            clip.start_sample = max(0, int(new_start_sample))
            clip.offset_samples = max(0, clip.offset_samples + delta)
        if new_length_samples is not None:
            clip.length_samples = max(1, int(new_length_samples))

    def split_clip(self, clip_id: str, at_sample: int) -> Tuple[TimelineClip, TimelineClip]:
        """
        Split a clip into two halves at a given absolute sample. Both
        halves share the same underlying audio; the second one references
        the original clip's source with a larger offset.
        """
        clip = self._clips.get(clip_id)
        if clip is None:
            raise StorageError(f"unknown clip {clip_id!r}")
        if not (clip.start_sample < at_sample < clip.end_sample):
            raise StorageError(f"split point {at_sample} not strictly inside clip [{clip.start_sample}, {clip.end_sample})")

        owner = self._find_clip_owner(clip_id)
        if owner is None:
            raise StorageError("clip owner not found (index corruption)")

        lane = None
        for ln in owner.lanes:
            if ln.get_clip(clip_id) is not None:
                lane = ln
                break
        if lane is None:
            raise StorageError("clip lane not found (index corruption)")

        first_len = at_sample - clip.start_sample
        second_len = clip.end_sample - at_sample

        # Left half keeps the same clip_id.
        clip.length_samples = first_len

        # Right half gets a new clip_id and is positioned at at_sample.
        right = TimelineClip(
            clip_id=self._make_clip_id(owner.track_id, len(lane.clips)),
            kind=clip.kind,
            collection=clip.collection,
            engine=clip.engine,
            obj_idx=clip.obj_idx,
            track_name=clip.track_name,
            signal_name=clip.signal_name,
            start_sample=at_sample,
            length_samples=second_len,
            offset_samples=clip.offset_samples + first_len,
            source_length=clip.source_length,
            gain_db=clip.gain_db,
            fade_in_samples=0,
            fade_out_samples=clip.fade_out_samples,
            color=clip.color,
            name=clip.name,
            metadata=dict(clip.metadata),
        )
        clip.fade_out_samples = 0

        lane.add_clip(right)
        self._clips[right.clip_id] = right
        return clip, right

    # ------------------------------------------------------------------
    # Markers
    # ------------------------------------------------------------------
    def add_marker(self, marker: TimelineMarker) -> None:
        self._markers[marker.marker_id] = marker

    def remove_marker(self, marker_id: str) -> bool:
        return self._markers.pop(marker_id, None) is not None

    def add_marker_at(self, kind: MarkerKind, name: str, start_sample: int, end_sample: Optional[int] = None, color: Optional[str] = None, **metadata: Any) -> TimelineMarker:
        marker = TimelineMarker(marker_id=self._make_marker_id(), kind=kind, name=name, start_sample=int(start_sample), end_sample=int(end_sample) if end_sample is not None else None, color=color, metadata=metadata)
        self.add_marker(marker)
        return marker

    # ------------------------------------------------------------------
    # Tempo / signature
    # ------------------------------------------------------------------
    def set_tempo_map(self, tempo_map: List[TempoMarker], signature_map: Optional[List[TimeSignature]] = None) -> None:
        self.timebase = Timebase(sample_rate=self.sample_rate, sfps=self.sfps, tempo_map=tempo_map or [TempoMarker(bpm=120.0)], signature_map=signature_map or [TimeSignature(4, 4)])

    # ------------------------------------------------------------------
    # Snapshot / diff
    # ------------------------------------------------------------------
    def snapshot(self, start_sample: int, stop_sample: int) -> TimelineSnapshot:
        """
        Return a *read-only* view of the timeline for a viewport. The GUI
        renders this and never mutates it; mutations go through the
        TimelineIndex methods.
        """
        if stop_sample <= start_sample:
            stop_sample = start_sample + 1

        tracks = self.tracks  # sorted
        markers = self.markers_in_range(start_sample, stop_sample)

        return TimelineSnapshot(
            start_sample=int(start_sample),
            stop_sample=int(stop_sample),
            timebase=self.timebase,
            tracks=tracks,
            markers=markers,
            selected_clip_id=self._selected_clip_id,
            solo_tracks=[t.track_id for t in tracks if t.solo],
            muted_tracks=[t.track_id for t in tracks if t.muted],
        )

    def select_clip(self, clip_id: Optional[str]) -> None:
        if clip_id is not None and clip_id not in self._clips:
            raise StorageError(f"select: unknown clip {clip_id!r}")
        self._selected_clip_id = clip_id

    def arrange_view(self, start_sample: int, stop_sample: int) -> "ArrangeView":
        """
        Build a frozen `ArrangeView` for GUI rendering.

        Unlike `snapshot()`, which returns a live-reference object, this
        returns a fully self-contained dataclass — safe to pass between
        threads and safe to serialize with ``.to_dict()``.
        """
        from .view import build_arrange_view
        selected = []
        if self._selected_clip_id is not None:
            selected = [self._selected_clip_id]
        return build_arrange_view(
            tracks=list(self._tracks.values()),
            markers=list(self._markers.values()),
            timebase=self.timebase,
            viewport_start=int(start_sample),
            viewport_stop=int(stop_sample),
            selected_clip_ids=selected
        )

    # ------------------------------------------------------------------
    # Storage bridge
    # ------------------------------------------------------------------
    def read_range(self, start_sample: int, stop_sample: int, solo: bool = True, include_gain: bool = True) -> List[Tuple[str, Any, float]]:
        """
        Return the audio slice of every non-muted track for a viewport.

        Result format:
            [(track_id, audio_ndarray, track_gain_db), ...]

        Each ``audio_ndarray`` is shape ``(1, stop - start)`` and covers
        exactly the requested window. The engine is not asked to do any
        cross-clip mixing — the caller is expected to sum these into a
        master bus (or route them per-track).
        """
        from .render import render_track
        viewport_len = max(1, int(stop_sample) - int(start_sample))
        out: List[Tuple[str, Any, float]] = []
        any_solo = any(t.solo for t in self._tracks.values()) if solo else False

        for track in self._tracks.values():
            if track.muted:
                continue
            if any_solo and not track.solo:
                continue
            buf = render_track(self._storage, track, start_sample, stop_sample, respect_mute_solo=True)
            if buf.shape[1] != viewport_len:
                continue
            gain = float(track.gain_db) if include_gain else 0.0
            out.append((track.track_id, buf, gain))
        return out

#        viewport_len = max(1, int(stop_sample) - int(start_sample))
#        out: List[Tuple[str, Any, float]] = []
#
#        any_solo = any(t.solo for t in self._tracks.values())
#
#        for track in self._tracks.values():
#            if track.muted:
#                continue
#            if any_solo and solo and not track.solo:
#                continue
#
#            # Sum every clip on the track that intersects the viewport.
#            track_buffer = np.zeros((1, viewport_len), dtype=np.float32)
#            has_audio = False
#
#            for lane, clip in track.iter_clips():
#                if not clip.overlaps(start_sample, stop_sample):
#                    continue
#
#                spec = clip.read_spec(start_sample, stop_sample)
#                if spec is None:
#                    continue
#                coll, engine, obj_idx, track_name, signal_name, src_ss, src_es = spec
#
#                try:
#                    audio = self._storage.read(collection=coll, engine=engine, obj_idx=obj_idx, track_name=track_name, signal_name=signal_name, absolute=False, chunk_start=int(src_ss), chunk_stop=int(src_es))
#                except Exception:
#                    continue
#
#                if audio is None or audio.size == 0:
#                    continue
#                audio = np.ascontiguousarray(audio, dtype=np.float32)
#                if audio.ndim == 1:
#                    audio = audio.reshape(1, -1)
#
#                # Where does the clip actually land in the viewport?
#                clip_view = clip.visible_range(start_sample, stop_sample)
#                if clip_view is None:
#                    continue
#                rel_start, rel_stop, _ = clip_view
#
#                n = min(audio.shape[1], rel_stop - rel_start)
#                if n <= 0:
#                    continue
#
#                dst = track_buffer[:, rel_start:rel_start + n]
#                src = audio[:, :n]
#
#                # Per-clip gain + fades.
#                if include_gain and (clip.gain_db != 0.0 or clip.fade_in_samples > 0 or clip.fade_out_samples > 0):
#                    gain_lin = float(10.0 ** (clip.gain_db / 20.0))
#                    env = np.ones((1, n), dtype=np.float32)
#
#                    if clip.fade_in_samples > 0:
#                        fi = min(clip.fade_in_samples, n)
#                        env[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
#
#                    if clip.fade_out_samples > 0:
#                        fo = min(clip.fade_out_samples, n)
#                        env[:, n - fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
#
#                    src = src * (gain_lin * env)
#
#                dst += src
#                has_audio = True
#
#            if has_audio:
#                track_gain = float(track.gain_db) if include_gain else 0.0
#                out.append((track.track_id, track_buffer, track_gain))
#        return out

    def mixdown(self, start_sample: int, stop_sample: int, routing: Optional["RoutingGraph"] = None) -> np.ndarray:
        """
        Render [start_sample, stop_sample) through the routing graph.
        """
        from .edit_mixdown import render_routing
        from .routing import RoutingGraph
        if routing is None:
            # Fallback: implicit stereo master, all tracks direct.
            routing = RoutingGraph()
            routing.add_bus(Bus(bus_id="master", name="Master", destination=None))
            for t in self._tracks.values():
                routing.set_track_output(t.track_id, "master")
        return render_routing(storage_engine=self._storage, tracks=list(self._tracks.values()), routing=routing, start=start_sample, stop=stop_sample)

    # ------------------------------------------------------------------
    # Persistence (opt-in)
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize the *edits* (clips, markers, tempo map, chain overrides),
        not the storage tree itself.

        Loading this dict back into a fresh TimelineIndex restores the
        GUI-facing state on top of a freshly discovered tree.
        """
        return {
            "sample_rate": self.sample_rate,
            "sfps": self.sfps,
            "total_samples": self.total_samples,
            "timebase": self.timebase.as_dict(),
            "tracks": [t.to_dict() for t in self._tracks.values()],
            "markers": [m.to_dict() for m in self._markers.values()],
            "selected_clip_id": self._selected_clip_id,
        }

    def load_dict(self, data: Dict[str, Any]) -> None:
        """
        Restore GUI-facing state from a prior ``to_dict`` call.

        The tracks/lanes/clips in ``data`` are the authoritative *edits*
        and replace whatever the discovery process synthesized for the
        matching track_ids. Unmatched tracks (still in storage) are kept
        from a fresh discovery pass.
        """
        # Tempo & signature
        tb = data.get("timebase") or {}
        tempo_map = [TempoMarker(
            bpm=float(t.get("bpm", 120.0)),
            at_bar=float(t.get("at_bar", 0.0)),
            ramp_to_bpm=t.get("ramp_to_bpm"),
        ) for t in (tb.get("tempo_map") or [])]
        sig_map = [TimeSignature(
            numerator=int(s.get("numerator", 4)),
            denominator=int(s.get("denominator", 4)),
            at_bar=float(s.get("at_bar", 0.0)),
        ) for s in (tb.get("signature_map") or [])]
        self.set_tempo_map(tempo_map, sig_map)

        incoming_tracks = data.get("tracks") or []

        # Rebuild tracks/clips indexes.
        new_tracks: Dict[str, TimelineTrack] = {}
        new_clips: Dict[str, TimelineClip] = {}

        for raw_track in incoming_tracks:
            track = TimelineTrack.from_dict(raw_track)
            # Keep any existing storage linkage the loaded dict omitted.
            existing = self._tracks.get(track.track_id)
            if existing is not None:
                track.collection = track.collection or existing.collection
                track.engine = track.engine or existing.engine
                track.obj_idx = track.obj_idx if track.obj_idx is not None else existing.obj_idx
                track.track_name = track.track_name or existing.track_name

            for lane in track.lanes:
                for clip in lane.clips:
                    new_clips[clip.clip_id] = clip

            # Fill any track present in discovery but absent from the dict.
            new_tracks[track.track_id] = track

        # Keep discovered tracks that had no matching override.
        for tid, track in self._tracks.items():
            if tid not in new_tracks:
                new_tracks[tid] = track
                for lane in track.lanes:
                    for clip in lane.clips:
                        new_clips.setdefault(clip.clip_id, clip)

        self._tracks = new_tracks
        self._clips = new_clips

        # Markers
        self._markers = {}
        for raw in (data.get("markers") or []):
            m = TimelineMarker.from_dict(raw)
            self._markers[m.marker_id] = m

        self._selected_clip_id = data.get("selected_clip_id")

    # ------------------------------------------------------------------
    # Flush: push in-memory edits back to storage metadata
    # ------------------------------------------------------------------
    def flush_clip(self, clip_id: str) -> bool:
        """
        Push one clip's placement to its source ``AudioDataType`` node.

        For an *audio* clip, this means rewriting the signal's
        ``absolute_sample_idx`` to the clip's start position — which is
        exactly the reverse of what discovery reads. A rendered/stereo
        view is then produced by ``StorageEngine.read`` at any
        ``(start_sample, stop_sample)`` the GUI asks for.

        Returns True when a metadata write was applied.
        """
        clip = self._clips.get(clip_id)
        if clip is None:
            return False

        if clip.kind is not ClipKind.AUDIO:
            return False

        signal_idx = clip.metadata.get("signal_idx")
        if signal_idx is None:
            return False

        try:
            return self._backend.set_signal_start_sample(
                collection=clip.collection,
                engine=clip.engine,
                obj_idx=clip.obj_idx,
                track_name=clip.track_name,
                signal_idx=int(signal_idx),
                absolute_sample_idx=int(clip.start_sample),
            )
        except NotImplementedError:
            return False
        except Exception:
            return False

    def flush(self) -> int:
        """Push every clip's placement back to storage metadata."""
        count = 0
        for clip_id in list(self._clips.keys()):
            if self.flush_clip(clip_id):
                count += 1
        return count

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _sorted_children(children: Iterable[str], parent: str = "/") -> List[str]:
        """Return children sorted so '1','2','10' come out numerically for idx-like names."""
        plen = len(parent.rstrip("/"))

        def _key(path: str):
            tail = path[plen:].strip("/").split("/", 1)[0]
            try:
                return (0, int(tail), path)
            except ValueError:
                return (1, 0, path)

        return sorted(set(children), key=_key)

    @staticmethod
    def _make_track_id(collection: str, engine: str, obj_idx: int, track_name: str) -> str:
        return f"{collection}/{engine}/{obj_idx}/{track_name}"

    @staticmethod
    def _make_lane_id(track_id: str, index: int) -> str:
        return f"{track_id}#lane{index}"

    @staticmethod
    def _make_clip_id(track_id: str, signal_idx: int) -> str:
        return f"{track_id}#clip{signal_idx}"

    @staticmethod
    def _make_marker_id() -> str:
        return f"marker-{uuid.uuid4().hex[:8]}"

    def _find_clip_owner(self, clip_id: str) -> Optional[TimelineTrack]:
        for track in self._tracks.values():
            for lane in track.lanes:
                if lane.get_clip(clip_id) is not None:
                    return track
        return None

    def _ensure_lane(self, track: TimelineTrack, index: int) -> TimelineLane:
        for lane in track.lanes:
            if lane.index == index:
                return lane
        lane = TimelineLane(
            lane_id=self._make_lane_id(track.track_id, index), track_id=track.track_id, index=index)
        track.add_lane(lane)
        return lane
