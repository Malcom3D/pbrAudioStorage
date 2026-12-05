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
from typing import List, Optional

from .clip import TimelineClip

@dataclass
class TimelineLane:
    """
    A horizontal strip inside a track.

    Lanes are the *ordering* primitive for both "comp lanes" and plain
    timeline stacking. The GUI draws `index`-th lane top-to-bottom.
    """
    lane_id: str
    track_id: str
    index: int = 0
    name: Optional[str] = None
    muted: bool = False
    solo: bool = False
    height: int = 80                    # pixel hint for the GUI
    clips: List[TimelineClip] = field(default_factory=list)

    def add_clip(self, clip: TimelineClip) -> None:
        self.clips.append(clip)
        self.clips.sort(key=lambda c: (c.start_sample, c.end_sample))

    def remove_clip(self, clip_id: str) -> bool:
        before = len(self.clips)
        self.clips = [c for c in self.clips if c c.clip_id != clip_id]
        return len(self.clips) != before

    def get_clip(self, clip_id_id: str) -> Optional[TimelineClip]:
        for c in self.clips:
            if c.clip_id == clip_id:
                return c
        return None

    def clips_in_range(self, start: int, stop: int) -> List[TimelineClip]:
        return [c for c in self.clips if c.overlaps(start, stop)]

    def to_dict(self) -> dict:
        return {
            "lane_id": self.lane_id,
            "track_id": self.track_id,
            "index": self.index,
            "name": self.name,
            "muted": self.muted,
            "solo": self.solo,
            "height": self.height,
            "clips": [c.to_dict() for c in self.clips],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TimelineLane":
        d = dict(d)
        clips = [TimelineClip.from_dict(c) for c in d.pop("clips", [])]
        lane = cls(**d)
        lane.clips = clips
        lane.clips.sort(key=lambda c: (c.start_sample, c.end_sample))
        return lane
