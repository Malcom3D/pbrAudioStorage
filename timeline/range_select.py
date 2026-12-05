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
Selection model for the GUI.

A selection is one of:
  - empty            : everything below is off
  - time range       : [start_sample, end_sample)
  - clip selection   : one or more clip_ids
  - marker selection : one or more marker_ids

All three can coexist (a DAW typically supports "time range plus
a set of selected clips"). Buttons in the UI check ``kind``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet, Optional, Set

class SelectionKind:
    NONE = "none"
    TIME = "time"
    CLIPS = "clips"
    MARKERS = "markers"
    MIXED = "mixed"

@dataclass
class Selection:
    time_start: Optional[int] = None
    time_end: Optional[int] = None
    clip_ids: Set[str] = field(default_factory=set)
    marker_ids: Set[str] = field(default_factory=set)

    # ------------------------------------------------------------------
    @property
    def has_time(self) -> bool:
        return self.time_start is not None and self.time_end is not None

    @property
    def has_clips(self) -> bool:
        return len(self.clip_ids) > 0

    @property
    def has_markers(self) -> bool:
        return len(self.marker_ids) > 0

    @property
    def kind(self) -> str:
        kinds = [self.has_time, self.has_clips, self.has_markers]
        if sum(kinds) == 0:
            return SelectionKind.NONE
        if sum(kinds) == 1:
            return [SelectionKind.TIME, SelectionKind.CLIPS, SelectionKind.MARKERS][kinds.index(True)]
        return SelectionKind.MIXED

    # ------------------------------------------------------------------
    def set_time(self, start: int, end: int) -> None:
        if end < start:
            start, end = end, start
        self.time_start = max(0, int(start))
        self.time_end = max(0, int(end))

    def clear_time(self) -> None:
        self.time_start = None
        self.time_end = None

    def add_clip(self, clip_id: str) -> None:
        self.clip_ids.add(clip_id)

    def toggle_clip(self, clip_id: str) -> None:
        if clip_id in self.clip_ids:
            self.clip_ids.discard(clip_id)
        else:
            self.clip_ids.add(clip_id)

    def clear_clips(self) -> None:
        self.clip_ids.clear()

    def add_marker(self, marker_id: str) -> None:
        self.marker_ids.add(marker_id)

    def clear(self) -> None:
        self.time_start = None
        self.time_end = None
        self.clip_ids.clear()
        self.marker_ids.clear()
