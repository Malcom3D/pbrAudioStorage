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

"""
Immutable rendering snapshot for a GUI viewport.

A GUI must never render from the live model — the model can be
mutated by another thread (audio callback, socket). A snapshot snapshot has
serializable dicts, no live references to `TimelineClip` instances,
so rendering is race-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .clip import ClipKind
from .marker import MarkerKind
from .timebase import Timebase

@dataclass(frozen=True)
class ViewClip:
    clip_id: str
    kind: str
    collection: str
    engine: str
    obj_idx: int
    track_name: str
    signal_name: Optional[str]
    start_sample: int
    length_samples: int
    offset_samples: int
    gain_db: float
    fade_in_samples: int
    fade_out_samples: int
    color: Optional[str]
    name: Optional[str]
    lane_id: str
    track_id: str

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.length_samples

    def rel(self, viewport_start: int) -> Tuple[int, int]:
        """Return (x0, x1) relative to viewport start, for GUI layout."""
        return (self.start_sample - viewport_start, self.end_sample - viewport_start)

    def visible(self, viewport_start: int, viewport_stop: int) -> bool:
        return not (self.end_sample <= viewport_start or self.start_sample >= viewport_stop)

@dataclass(frozen=True)
class ViewLane:
    lane_id: str
    track_id: str
    index: int
    name: Optional[str]
    muted: bool
    solo: bool
    height: int
    clips: Tuple[ViewClip, ...] = field(default_factory=tuple)

    def clips_in_range(self, start: int, stop: int) -> Tuple[ViewClip, ...]:
        return tuple(c for c in self.clips if c.visible(start, stop))

@dataclass(frozen=True)
class ViewTrack:
    track_id: str
    name: str
    collection: str
    engine: str
    obj_idx: int
    track_name: str
    track_group: str
    data_type: str
    color: Optional[str]
    gain_db: float
    pan: float
    muted: bool
    solo: bool
    lanes: Tuple[ViewLane, ...] = field(default_factory=tuple)

    def clips_in_range(self, start: int, stop: int) -> List[Tuple[ViewLane, ViewClip]]:
        out: List[Tuple[ViewLane, ViewClip]] = []
        for lane in self.lanes:
            for clip in lane.clips_in_range(start, stop):
                out.append((lane, clip))
        return out

@dataclass(frozen=True)
class ViewMarker:
    marker_id: str
    kind: str
    name: str
    start_sample: int
    end_sample: Optional[int]
    color: Optional[str]

    @property
    def is_region(self) -> bool:
        return self.end_sample is not None and self.end_sample > self.start_sample

    def visible(self, start: int, stop: int) -> bool:
        if self.is_region:
            return not (self.end_sample <= start or self.start_sample >= stop)
        return start <= self.start_sample < stop

@dataclass
class ArrangeView:
    """
    A frozen viewport for the GUI. Everything here is a plain
    dataclass — safe to serialize, safe to hand between threads.
    """
    viewport_start: int
    viewport_stop: int
    sample_rate: int
    sfps: float
    beat_lines: Tuple[int, ...] = field(default_factory=tuple)
    bar_lines: Tuple[int, ...] = field(default_factory=tuple)
    tracks: Tuple[ViewTrack, ...] = field(default_factory=tuple)
    markers: Tuple[ViewMarker, ...] = field(default_factory=tuple)
    selected_clip_ids: frozenset = field(default_factory=frozenset)

    @property
    def duration(self) -> int:
        return max(0, self.viewport_stop - self.viewport_start)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "viewport_start": self.viewport_start,
            "viewport_stop": self.viewport_stop,
            "sample_rate": self.sample_rate,
            "sfps": self.sfps,
            "beat_lines": list(self.beat_lines),
            "bar_lines": list(self.bar_lines),
            "selected_clip_ids": list(self.selected_clip_ids),
            "tracks": [
                {
                    "track_id": t.track_id, "name": t.name,
                    "collection": t.collection, "engine": t.engine,
                    "obj_idx": t.obj_idx, "track_name": t.track_name,
                    "track_group": t.track_group, "data_type": t.data_type,
                    "color": t.color, "gain_db": t.gain_db, "pan": t.pan,
                    "muted": t.muted, "solo": t.solo,
                    "lanes": [
                        {
                            "lane_id": l.lane_id, "index": l.index,
                            "name": l.name, "muted": l.muted,
                            "solo": l.solo, "height": l.height,
                            "clips": [
                                {
                                    "clip_id": c.clip_id, "kind": c.kind,
                                    "start_sample": c.start_sample,
                                    "length_samples": c.length_samples,
                                    "signal_name": c.signal_name,
                                    "name": c.name, "color": c.color,
                                    "gain_db": c.gain_db,
                                }
                                for c in l.clips_in_range(self.viewport_start, self.viewport_stop)
                            ],
                        }
                        for l in t.lanes
                    ],
                }
                for t in self.tracks
            ],
            "markers": [
                {"marker_id": m.marker_id, "kind": m.kind, "name": m.name,
                 "start_sample": m.start_sample, "end_sample": m.end_sample,
                 "color": m.color}
                for m in self.markers if m.visible(self.viewport_start, self.viewport_stop)
            ],
        }


def build_arrange_view(tracks: List[Any], markers: List[Any], timebase: Timebase,  viewport_start: int, viewport_stop: int, selected_clip_ids=None) -> ArrangeView:
    """
    Convert live tracks/markers into a frozen ArrangeView.

    `tracks` are `TimelineTrack`, `markers` are `TimelineMarker`.
    `timebase` is used to compute the bar/beat lines for the grid.
    """
    if viewport_stop <= viewport_start:
        viewport_stop = viewport_start + 1

    # --- bar/beat gridlines for the viewport --------------------------
    bar_lines: List[int] = []
    beat_lines: List[int] = []

    bar, beat, _ = timebase.sample_to_bbt(viewport_start)
    # step back one bar so the left edge line is drawn
    bar = max(0, bar - 1)
    sample = timebase.bbt_to_sample(float(bar), 0.0, 0.0)
    safety = 0
    while sample < viewport_stop and safety < 100_000:
        sig = timebase.signature_at(sample)
        bar_lines.append(int(sample))
        # beat lines
        for b in range(sig.numerator):
            beat_sample = timebase.bbt_to_sample(float(bar) + b / float(sig.numerator), 0.0, 0.0)
            if viewport_start <= beat_sample < viewport_stop:
                beat_lines.append(int(beat_sample))
        bar += 1
        sample = timebase.bbt_to_sample(float(bar), 0.0, 0.0)
        safety += 1

    # --- tracks ------------------------------------------------------
    view_tracks: List[ViewTrack] = []
       for t in tracks:
        view_lanes: List[ViewLane] = []
        for lane in sorted(t.lanes, key=lambda l: l.index):
            vclips: List[ViewClip] = []
            for c in lane.clips:
                if not c.overlaps(viewport_start, viewport_stop):
                    continue
                vclips.append(ViewClip(
                    clip_id=c.clip_id, kind=c.kind.value,
                    collection=c.collection, engine=c.engine,
                    obj_idx=c.obj_idx, track_name=c.track_name,
                    signal_name=c.signal_name,
                    start_sample=c.start_sample,
                    length_samples=c.length_samples,
                    offset_samples=c.offset_samples,
                    gain_db=c.gain_db,
                    fade_in_samples=c.fade_in_samples,
                    fade_out_samples=c.fade_out_samples,
                    color=c.color, name=c.name,
                    lane_id=lane.lane_id, track_id=t.track_id,
                ))
            view_lanes.append(ViewLane(
                lane_id=lane.lane_id, track_id=lane.track_id,
                index=lane.index, name=lane.name,
                muted=lane.muted, solo=lane.solo,
                height=lane.height, clips=tuple(vclips),
            ))
        view_tracks.append(ViewTrack(
            track_id=t.track_id, name=t.name,
            collection=t.col.collection, engine=t.engine,
            obj_idx=t.obj_idx, track_name=t.track_name,
            track_group=t.track_group, data_type=t.data_type,
            color=t.color, gain_db=t.gain_db, pan=t.pan,
            muted=t.muted, solo=t.solo, lanes=tuple(view_lanes),
        ))

    # --- markers -----------------------------------------------------
    view_markers: List[ViewMarker] = []
    for m in markers:
        if not m.overlaps(viewport_start, viewport_stop):
            continue
        view_markers.append(ViewMarker(marker_id=m.marker_id, kind=m.kind.value, name=m.name, start_sample=m.start_sample, end_sample=m.end_sample, color=m.color))

    return ArrangeView(
        viewport_start=viewport_start,
        viewport_stop=viewport_stop,
        sample_rate=timebase.sample_rate,
        sfps=timebase.sfps,
        beat_lines=tuple(beat_lines),
        bar_lines=tuple(bar_lines),
        tracks=tuple(view_tracks),
        markers=tuple(view_markers),
        selected_clip_ids=frozenset(selected_clip_ids or []),
    )
