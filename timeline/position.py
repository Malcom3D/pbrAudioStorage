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

from dataclasses import dataclass
from typing import Any

from .timebase import Timebase

@dataclass(frozen=True)
class TimelinePosition:
    """
    A position on the timeline *in absolute samples*.

    Also carries the source `Timebase` reference (optional) so callers can
    convert to seconds/frames/BBT without consulting a global.
    """
    sample: int
    timebase: Any = None

    # ------------------------------------------------------------------
    def to_seconds(self) -> float:
        if self.timebase is None:
            raise ValueError("TimelinePosition has no timebase reference")
        return self.timebase.sample_to_seconds(self.sample)

    def to_frame(self) -> float:
        if self.timebase is None:
            raise ValueError("TimelinePosition has no timebase reference")
        return self.timebase.sample_to_frame(self.sample)

    def to_bbt(self):
        if self.timebase is None:
            raise ValueError("TimelinePosition has no timebase reference")
        return self.timebase.sample_to_bbt(self.sample)

def samples_to_frame(sample: int, sfps: float, sample_rate: int) -> float:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")
    return float(sample) * float(sfps) / float(sample_rate)

def frame_to_samples(frame: float, sfps: float, sample_rate: int) -> int:
    if sfps <= 0:
        raise ValueError("sfps must be > 0")
    return int(round(float(frame) * float(sample_rate) / float(sfps)))

def samples_to_seconds(sample: int, sample_rate: int) -> float:
    return float(sample) / float(sample_rate)

def seconds_to_samples(seconds: float, sample_rate: int) -> int:
    return int(round(float(seconds) * float(sample_rate)))
