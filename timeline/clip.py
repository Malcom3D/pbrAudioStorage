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

class ClipKind(str, Enum):
    """
    What the clip points to.

    AUDIO     : one signal node inside a track
    FOLDER    : a group of clips
    AUTOMATION: a control curve (rendered separately by the GUI)
    MARKER    : a marker track represented as a clip (rare, kept for
                a uniform representation in the GUI's clip list)
    """
    AUDIO = "audio"
    FOLDER = "folder"
    AUTOMATION = "automation"
    MARKER = "marker"

@dataclass
class TimelineClip:
    """
    A clip on the timeline.

    Parameters
    ----------
    clip_id          : str       Unique within the project.
    kind             : ClipKind  Content type.
    collection       : str       Storage collection (e.g. "objects").
    engine           : str       Storage engine (e.g. "rigidBody").
    obj_idx          : int       Object index.
    track_name       : str       Track within the object.
    signal_name      : Optional[str]
                                 Signal within the track. None means
                                 "the whole track", which the engine
                                 will concatenate at read time.
    start_sample     : int       Absolute timeline start.
    length_samples   : int       Length on the timeline.
    offset_samples   : int       Offset into source signal (trim-left).
    source_length    : int       Length of the *whole* source signal
                                 (for rendering wrap markers).
    gain_db          : float     Clip gain, applied per-read (not baked).
    fade_in_samples  : int
    fade_out_samples : int
    color            : Optional[str]  Hints for the GUI.
    name             : Optional[str]  User label.
    metadata         : dict      Free-form (lane group, comp pass, ...).
    """

    clip_id: str
    kind: ClipKind
    collection: str
    engine: str
    obj_idx: int
    track_name: str
    signal_name: Optional[str] = None

    start_sample: int = 0
    length_samples: int = 0
    offset_samples: int = 0
    source_length: int = 0

    gain_db: float = 0.0
    fade_in_samples: int = 0
    fade_out_samples: int = 0

    color: Optional[str] = None
    name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def end_sample(self) -> int:
        return self.start_sample + self.length_samples

    @property
    def source_end_sample(self) -> int:
        return self.offset_samples + self.length_samples

    # ------------------------------------------------------------------
    def overlaps(self, start: int, stop: int) -> bool:
        return not (self.end_sample <= start or self.start_sample >= stop)

    def contains(self, sample: int) -> bool:
        return self.start_sample <= sample < self.end_sample

    # ------------------------------------------------------------------
    # Range helpers
    # ------------------------------------------------------------------
    def visible_range(self, start: int, stop: int) -> Optional[tuple]:
        """
        Given a viewport [start, stop) in absolute samples, return the
        intersection of the clip's timeline range, in
        ``(clip_ss, clip_es, source_ss)``.

        ``clip_ss/clip_es`` are relative to the clip's own start sample;
        ``source_ss`` is the *source* offset for the slice.
        """
        cs = max(self.start_sample, start)
        ce = min(self.end_sample, stop)
        if cs >= ce:
            return None
        rel_start = cs - self.start_sample
        rel_stop = ce - self.start_sample
        source_start = self.offset_samples + rel_start
        return (rel_start, rel_stop, source_start)

    def read_spec(self, start: int, stop: int) -> Optional[tuple]:
        """
        Concrete (collection, engine, obj_idx, track, signal,
        source_start, source_stop) tuple for a `StorageEngine.read` call.
        """
        window = self.visible_range(start, stop)
        if window is None:
            return None
        rel_start, rel_stop, source_start = window
        source_stop = source_start + (rel_stop - rel_start)
        return (self.collection, self.engine, self.obj_idx, self.track_name, self.signal_name, source_start, source_stop)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "kind": self.kind.value,
            "collection": self.collection,
            "engine": self.engine,
            "obj_idx": self.obj_idx,
            "track_name": self.track_name,
            "signal_name": self.signal_name,
            "start_sample": self.start_sample,
            "length_samples": self.length_samples,
            "offset_samples": self.offset_samples,
            "source_length": self.source_length,
            "gain_db": self.gain_db,
            "fade_in_samples": self.fade_in_samples,
            "fade_out_samples": self.fade_out_samples,
            "color": self.color,
            "name": self.name,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TimelineClip":
        d = dict(d)
        d["kind"] = ClipKind(d.get("kind", ClipKind.AUDIO.value))
        return cls(**d)
