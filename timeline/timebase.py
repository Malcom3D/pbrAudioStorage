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
from typing import List, Optional, Tuple

from ..utils.errors import StorageError


@dataclass(frozen=True)
class TimeSignature:
    """
    A time-signature change on the timeline.

    Timing is expressed in *bars* because a DAW user thinks in bars,
    but for sample-precise conversion we also store the sample offset
    where the time-signature change fires.
    """
    numerator: int = 4
    denominator: int = 4
    at_bar: float = 0.0                    # 0-based bar position
    at_sample: Optional[int] = None        # filled by Timebase.resolve()

    def __post_init__(self):
        if self.numerator <= 0 or self.denominator <= 0:
            raise ValueError("TimeSignature numerator/denominator must be positive")
        if self.denominator not in (1, 2, 4, 8, 16, 32, 64):
            raise ValueError("TimeSignature denominator must be a power of 2")

    @property
    def beats_per_bar(self) -> float:
        return float(self.numerator)

    @property
    def beat_unit_quarters(self) -> float:
        # quarter note = 1.0; a whole note is 4.0 quarters; a beat of
        # denominator d is 4/d quarter notes.
        return 4.0 / float(self.denominator)

@dataclass(frozen=True)
class TempoMarker:
    """
    A tempo change on the timeline.

    `at_bar` and `at_sample` describe the same position; `Timebase.resolve()`
    fills `at_sample` at registration time so later conversions are O(log n).
    """
    bpm: float
    at_bar: float = 0.0
    at_sample: Optional[int] = None
    # Optional ramp target. When `ramp_to_bpm` is not None the tempo
    # linearly interpolates from `bpm` at `at_sample` toward `ramp_to_bpm`
    # at the next tempo marker (GUI editors commonly draw this).
    ramp_to_bpm: Optional[float] = None

    def __post_init__(self):
        if self.bpm <= 0.0:
            raise ValueError("TempoMarker.bpm must be positive")

class Timebase:
    """
    The timeline clock: sample rate + tempo map + time-signature map.

    All public methods accept/return samples. Conversion helpers to
    frames/seconds/BBT are pure functions of the sample value and the
    active tempo/signature at that sample.
    """

    def __init__(self, sample_rate: int, sfps: float, tempo_map: Optional[List[TempoMarker]] = None, signature_map: Optional[List[TimeSignature]] = None):
        if sample_rate <= 0:
            raise StorageError("Timebase.sample_rate must be > 0")
        if sfps <= 0:
            raise StorageError("Timebase.sfps must be > 0")

        self.sample_rate = int(sample_rate)
        self.sfps = float(sfps)

        self._tempo_map: List[TempoMarker] = sorted(tempo_map or [TempoMarker(bpm=120.0)], key=lambda t: t.at_bar)

        self._sig_map: List[TimeSignature] = sorted(signature_map or [TimeSignature(4, 4, at_bar=0.0)], key=lambda s: s.at_bar)

        self._resolve_positions()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _resolve_positions(self) -> None:
        """
        Walk the tempo map once, converting each `at_bar` into `at_sample`.

        Bars are cumulative; for a signature of 4/4 at 120 BPM, one bar
        is 2 seconds. With `sfps` = fps (frames per second) and
        `sample_rate` = 48000, a bar is `2 * 48000` samples.
        """
        resolved: List[TempoMarker] = []

        # First, always resolve bar=0 markers.
        base_tempo = self._tempo_map[0]
        resolved.append(TempoMarker(bpm=base_tempo.bpm, at_bar=base_tempo.at_bar, at_sample=0, ramp_to_bpm=base_tempo.ramp_to_bpm))

        # The signature map and tempo map both change at bar boundaries,
        # so we walk them together.
        current_sample = 0
        current_bar = 0.0
        current_tempo = base_tempo
        current_sig = self._sig_map[0]

        tempo_idx = 1
        sig_idx = 1

        while tempo_idx < len(self._tempo_map) or sig_idx < len(self._sig_map):
            # Find the next "event" bar.
            next_tempo_bar = (self._tempo_map[tempo_idx].at_bar if tempo_idx < len(self._tempo_map) else float("inf"))
            next_sig_bar = (self._sig_map[sig_idx].at_bar if sig_idx < len(self._sig_map) else float("inf"))
            next_bar = min(next_tempo_bar, next_sig_bar)

            # Advance to the next event, using the *current* tempo and
            # signature. If next_bar is inf, we only need to resolve
            # the first marker (the last marker stays "at infinity").
            if next_bar == float("inf"):
                break

            # Duration of the current segment (in bars), mapped to samples.
            bars_span = next_bar - current_bar
            if bars_span < 0:
                raise StorageError(f"Timebase: non-monotonic tempo/signature change at bar {next_bar}")
            current_sample += int(round(self._bars_to_samples(bars_span, current_sig, current_tempo)))
            current_bar = next_bar

#            samples_span = self._bars_to_samples(bars_span, sig, tempo)

            if next_tempo_bar == next_bar:
                t = self._tempo_map[tempo_idx]
                resolved.append(TempoMarker(bpm=t.bpm, at_bar=t.at_bar, at_sample=current_sample, ramp_to_bpm=t.ramp_to_bpm))
                current_tempo = t
                tempo_idx += 1
            if next_sig_bar == next_bar:
                s = self._sig_map[sig_idx]
                self._sig_map[sig_idx] = TimeSignature(numerator=s.numerator, denominator=s.denominator, at_bar=s.at_bar, at_sample=current_sample)
                current_sig = self._sig_map[sig_idx]
                sig_idx += 1

        self._tempo_map = resolved

#        # Rebuild the tempo map with resolved samples.
#        final_tempo_map: List[TempoMarker] = []
##        for t in self._tempo_map:
#        for t in resolved:
#            if t.at_sample is None:
#                if t.at_bar == 0.0:
#                    final_tempo_map.append(TempoMarker(bpm=t.bpm, at_bar=t.at_bar, at_sample=0, ramp_to_bpm=t.ramp_to_bpm))
#                else:
#                    sample = self._bar_to_sample(t.at_bar, final_tempo_map)
#                    final_tempo_map.append(TempoMarker(bpm=t.bpm, at_bar=t.at_bar, at_sample=sample, ramp_to_bpm=t.ramp_to_bpm))
#            else:
#                final_tempo_map.append(t)
#        self._tempo_map = final_tempo_map

        # Resolve any signature not yet resolved.
        for i, s in enumerate(self._sig_map):
            if s.at_sample is None:
                self._sig_map[i] = TimeSignature(numerator=s.numerator, denominator=s.denominator, at_bar=s.at_bar, at_sample=self._bar_to_sample(s.at_bar, self._tempo_map))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _bars_to_samples(self, bars: float, sig: TimeSignature, tempo: TempoMarker) -> float:
        beats = bars * sig.beats_per_bar
        quarters = beats * sig.beat_unit_quarters
        seconds = (quarters * 60.0) / tempo.bpm
        return seconds * self.sample_rate

    def _bar_to_sample(self, bar: float, tempo_map: List[TempoMarker]) -> int:
        """
        Convert a bar position into a sample position using a *piecewise*
        tempo map. Tempo is assumed constant between markers.
        """
        if bar < 0:
            raise StorageError("Bar position cannot be negative")

        current_bar = 0.0
        current_sample = 0
        active_tempo = tempo_map[0]
        active_sig = self._sig_map[0]

        # Iterate over event boundaries (both tempo and signature).
        boundaries: List[float] = sorted({t.at_bar for t in tempo_map} | {s.at_bar for s in self._sig_map if s.at_sample is not None or s.at_bar == 0.0})

        for b in boundaries:
            if b == 0.0:
                continue
            if b > bar:
                break
            span = b - current_bar
            current_sample += int(round(self._bars_to_samples(span, active_sig, active_tempo)))
            current_bar = b

            # pick the tempo/sig that becomes active at `b`
            active_tempo = next(
                (t for t in tempo_map if t.at_bar == b), active_tempo
            )
            active_sig = next(
                (s for s in self._sig_map if s.at_bar == b), active_sig
            )

        span = bar - current_bar
        current_sample += int(round(self._bars_to_samples(span, active_sig, active_tempo)))
        return current_sample

    # ------------------------------------------------------------------
    # Tempo / signature lookup
    # ------------------------------------------------------------------
    def tempo_at(self, sample: int) -> TempoMarker:
        active = self._tempo_map[0]
        for t in self._tempo_map:
            if t.at_sample is None or t.at_sample <= sample:
                active = t
            else:
                break
        return active

    def signature_at(self, sample: int) -> TimeSignature:
        active = self._sig_map[0]
        for s in self._sig_map:
            if s.at_sample is None or s.at_sample <= sample:
                active = s
            else:
                break
        return active

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------
    def sample_to_seconds(self, sample: float) -> float:
        return float(sample) / float(self.sample_rate)

    def seconds_to_sample(self, seconds: float) -> int:
        return int(round(float(seconds) * float(self.sample_rate)))

    def sample_to_frame(self, sample: float) -> float:
        return float(sample) * float(self.sfps) / float(self.sample_rate)

    def frame_to_sample(self, frame: float) -> int:
        return int(round(float(frame) * float(self.sample_rate) / float(self.sfps)))

    def sample_to_bbt(self, sample: float) -> Tuple[int, int, int]:
        """
        Convert a sample position to (bar, beat, tick) with 480 ticks
        per quarter note (the DAW standard; the GUI can rescale).
        """
        ticks_per_quarter = 480

        sig = self.signature_at(int(sample))
        tempo = self.tempo_at(int(sample))

        seg_start_sample = tempo.at_sample if tempo.at_sample is not None else 0
        seg_start_bar = tempo.at_bar if tempo.at_sample is not None else 0

        # We must know the sample where this segment *starts*. Tempo
        # markers are also signature markers in practice, but the GUI
        # may put them apart. To be safe, use the *last* event boundary
        # at or before `sample`.
        seg_start_sample = 0
        seg_start_bar = 0.0
        # Walk both maps
        events = [(t.at_sample, t.at_bar, "tempo")
                  for t in self._tempo_map if t.at_sample is not None]
        events += [(s.at_sample, s.at_bar, "sig")
                   for s in self._sig_map if s.at_sample is not None]
        events = [e for e in events if e[0] is not None and e[0] <= int(sample)]
        events.sort(key=lambda e: e[0])
        if events:
            seg_start_sample, seg_start_bar, _ = events[-1]

        active_tempo = self.tempo_at(seg_start_sample)
        active_sig = self.signature_at(seg_start_sample)

        delta_samples = float(sample) - float(seg_start_sample)
        delta_seconds = delta_samples / float(self.sample_rate)
        delta_quarters = (delta_seconds * active_tempo.bpm) / 60.0
        delta_beats = delta_quarters / active_sig.beat_unit_quarters
        delta_bars = delta_beats / active_sig.beats_per_bar

        abs_bar = seg_start_bar + delta_bars
        bar = int(abs_bar)
        frac = abs_bar - bar
        beats = frac * active_sig.beats_per_bar
        beat = int(beats)
        frac_beat = beats - beat
        ticks = int(round(frac_beat * ticks_per_quarter))
        if ticks >= ticks_per_quarter:
            ticks -= ticks_per_quarter
            beat += 1
        if beat >= active_sig.numerator:
            beat -= active_sig.numerator
            bar += 1

        return (bar, beat, ticks)

    def bbt_to_sample(self, bar: float, beat: float = 0.0, tick: float = 0.0) -> int:
        """
        Inverse of sample_to_bbt. The `bar` argument is fractional (bar
        and part-of-bar), which makes grid-snapping trivial.
        """
        ticks_per_quarter = 480
        sig = self.signature_at(self._bar_to_sample(bar, self._tempo_map))
        tempo = self.tempo_at(self._bar_to_sample(bar, self._tempo_map))

        # Convert full BBT to bars+beats
        absolute_bars = float(bar) + ((float(beat) + float(tick) / ticks_per_quarter) / sig.beats_per_bar)
        return self._bar_to_sample(absolute_bars, self._tempo_map)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def as_dict(self) -> dict:
        return {
            "sample_rate": self.sample_rate,
            "sfps": self.sfps,
            "tempo_map": [{"bpm": t.bpm, "at_bar": t.at_bar, "at_sample": t.at_sample, "ramp_to_bpm": t.ramp_to_bpm} for t in self._tempo_map],
            "signature_map": [{"numerator": s.numerator, "denominator": s.denominator, "at_bar": s.at_bar, "at_sample": s.at_sample} for s in self._sig_map]
        }
