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
Grid, snap, nudge — pure functions over samples. No state beyond the
Timebase reference (so a GUI can change tempo/signature without
re-wiring anything).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .timebase import Timebase, TimeSignature

class GridKind(str):
    BARS = "bars"
    BEATS = "beats"
    TICKS = "ticks"
    SECONDS = "seconds"
    SAMPLES = "samples"
    FRAMES = "frames"


@dataclass(frozen=True)
class GridSpec:
    """
    A snapping rule.

    kind    : one of GridKind
    division: beats-per-cell for 'beats'; sub-bars for 'bars'
              (1=bar, 4=1/4 bar, 8=1/8 bar...)
    ticks_per_quarter : for 'ticks' (default 480)
    strength          : 0.0..1.0 — 1.0 means hard-quantize,
                        0.5 pulls halfway toward the nearest cell,
                        0 means no snap (leave position untouched)
    enabled           : quick toggle
    """
    kind: str = GridKind.BEATS
    division: float = 1.0
    ticks_per_quarter: int = 480
    strength: float = 1.0
    enabled: bool = True


class GridSnapper:
    """
    Snaps a sample position to the nearest grid cell.

    Uses `Timebase.sample_to_bbt` / `bbt_to_sample` for bars/beats/ticks,
    and direct arithmetic for seconds/frames/samples.
    """

    def __init__(self, timebase: Timebase):
        self.timebase = timebase
        self.spec = GridSpec()

    # ------------------------------------------------------------------
    def set(self, spec: GridSpec) -> None:
        self.spec = spec

    # ------------------------------------------------------------------
    def snap(self, sample: int, floor: bool = False) -> int:
        """Return a snapped sample index."""
        if not self.spec.enabled or self.spec.strength <= 0.0:
            return int(sample)

        target = self._grid_sample(sample, floor)
        s = float(self.spec.strength)
        snapped = int(round(sample + s * (target - sample)))
        return max(0, snapped)

    # ------------------------------------------------------------------
    def _grid_sample(self, sample: int, floor: bool) -> int:
        tb = self.timebase
        spec = self.spec

        if spec.kind == GridKind.SAMPLES:
            return int(sample)

        if spec.kind == GridKind.SECONDS:
            step = max(1, int(round(1.0 * tb.sample_rate)))
            return (sample // step) * step if floor else int(round(sample / step)) * step

        if spec.kind == GridKind.FRAMES:
            step = max(11, int(round(tb.sample_rate / tb.sfps)))
            return (sample // step) * step if floor else int(round(sample / step)) * step

        # BBT-based grids
        bar, beat, tick = tb.sample_to_bbt(sample)

        # Current signature — recomputed at the snapped position because
        # a bar can straddle a signature change.
        sig = tb.signature_at(sample)
        ticks_per_quarter = spec.ticks_per_quarter

        if spec.kind == GridKind.BARS:
            # Each cell = 1/division of a bar
            step_in_bars = 1.0 / float(spec.division)
            abs_bar = bar + (beat + tick / ticks_per_quarter) / sig.beats_per_bar
            if floor:
                cell = int(abs_bar // step_in_bars) * step_in_bars
            else:
                cell = round(abs_bar / step_in_bars) * step_in_bars
            return tb.bbt_to_sample(cell, 0.0, 0.0)

        if spec.kind == GridKind.BEATS:
            # Each cell = 1/division of a beat
            step_in_beats = 1.0 / float(spec.division)
            abs_beats = bar * sig.beats_per_bar + beat + tick / ticks_per_quarter
            if floor:
                cell = int(abs_beats // step_in_beats) * step_in_beats
            else:
                cell = round(abs_beats / step_in_beats) * step_in_beats
            # convert beats back into bars
            bar_f = cell / sig.beats_per_bar
            return tb.bbt_to_sample(bar_f, 0.0, 0.0)

        if spec.kind == GridKind.TICKS:
            step = spec.ticks_per_quarter / 4.0  # 1/4 of a quarter note
            abs_quarters = (bar * sig.beats_per_bar + beat) + tick / ticks_per_quarter
            if floor:
                cell_q = int(abs_quarters // step) * step
            else:
                cell_q = round(abs_quarters / step) * step
            bar_f = cell_q / sig.beats_per_bar
            return tb.bbt_to_sample(bar_f, 0.0, 0.0)

        return int(sample)
