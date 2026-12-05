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

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .lane import TimelineLane

@dataclass
class TimelineTrack:
    """
    A track in the timeline.

    A track is the *aggregated view* of all signal nodes for a given
    ``(collection, engine, obj_idx, track_name)`` quadruple across all
    lanes. The `reference` field is what the GUI needs for the track
    header; the lanes hold the actual clips.
    """
    track_id: str
    name: str
    collection: str
    engine: str
    obj_idx: int
    track_name: str

    track_group: str = "default"
    data_type: str = "custom"
    color: Optional[str] = None

    # Per-track mixer state.
    gain_db: float = 0.0
    pan: float = 0.0
    muted: bool = False
    solo: bool = False

    # Per-track chain spec. This is the *same* dict shape used by
    # `AudioDataType.chains` and StorageEngine `set_chains`, so
    # swapping a GUI chain into the storage layer is one call.
    chains: Optional[dict] = None

    lanes: List[TimelineLane] = field(default_factory=list)

    # ------------------------------------------------------------------
    def add_lane(self, lane: TimelineLane) -> None:
        self.lanes.append(lane)
        self.lanes.sort(key=lambda l: l.index)

    def get_lane(self, lane_id: str) -> Optional[TimelineLane]:
        for l in self.lanes:
            if l.lane_id == lane_id:
                return l
        return None

    def iter_clips(self):
        for lane in self.lanes:
            for clip in lane.clips:
                yield lane, clip

    def clips_in_range(self, start: int, stop: int):
        out = []
        for lane in self.lanes:
            for clip in lane.clips_in_range(start, stop):
                out.append((lane, clip))
        return out

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "name": self.name,
            "collection": self.collection,
            "engine": self.engine,
            "obj_idx": self.obj_idx,
            "track_name": self.track_name,
            "track_group": self.track_group,
            "data_type": self.data_type,
            "color": self.color,
            "gain_db": self.gain_db,
            "pan": self.pan,
            "muted": self.muted,
            "solo": self.solo,
            "chains": self.chains,
            "lanes": [l.to_dict() for l in self.lanes],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TimelineTrack":
        d = dict(d)
        lanes = [TimelineLane.from_dict(l) for l in d.pop("lanes", [])]
        track = cls(**d)
        track.lanes = lanes
        track.lanes.sort(key=lambda l: l.index)
        return track
