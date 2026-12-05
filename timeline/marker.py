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
from enum import Enum
from typing import Any, Dict, Optional


class MarkerKind(str, Enum):
    CUE = "cue"
    REGION = "region"
    LOOP = "loop"
    PUNCH = "punch"
    TEMPO = "tempo"
    SIGNATURE = "signature"

@dataclass
class TimelineMarker:
    """
    A named point or region on the timeline.

    `end_sample` is `None` for point markers (cue/punch-start/tempo/...),
    and set for region-style markers (loop/region/punch).
    """
    marker_id: str
    kind: MarkerKind
    name: str
    start_sample: int
    end_sample: Optional[int] = None
    color: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_region(self) -> bool:
        return self.end_sample is not None and self.end_sample > self.start_sample

    def overlaps(self, start: int, stop: int) -> bool:
        if self.is_region:
            return not (self.end_sample <= start or self.start_sample >= stop)
        return start <= self.start_sample < stop

    def to_dict(self) -> Dict[str, Any]:
        return {
            "marker_id": self.marker_id,
            "kind": self.kind.value,
            "name": self.name,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "color": self.color,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TimelineMarker":
        d = dict(d)
        d["kind"] = MarkerKind(d.get("kind", MarkerKind.CUE.value))
        return cls(**d)
