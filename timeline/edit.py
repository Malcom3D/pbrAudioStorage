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
Undoable editing for the timeline.

Every GUI action is a Command. The Command encapsulates:
  - the mutate() action (applied to a live TimelineIndex)
  - the undo() action (restore previous state)
  - a human-readable label for the UI's "undo" menu

For composite actions (like "paste N clips at a range"), the caller
uses `EditTransaction`, which batches many Commands into one undo step.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .clip import ClipKind, TimelineClip
from .lane import TimelineLane
from .marker import MarkerKind, TimelineMarker

class TimelineCommand:
    """Base class for undoable timeline edits."""
    label: str = ""

    def apply(self, index) -> None:      # noqa: D401 - interface
        raise NotImplementedError

    def undo(self, index) -> None:
        raise NotImplementedError

# ----------------------------------------------------------------------
# Concrete commands
# ----------------------------------------------------------------------
@dataclass
class AddClipCommand(TimelineCommand):
    track_id: str
    clip: TimelineClip
    lane_index: int = 0
    label: str = "Add clip"

    def apply(self, index):
        index.add_clip(self.track_id, self.clip, self.lane_index)

    def undo(self, index):
        index.remove_clip(self.clip.clip_id)

@dataclass
class RemoveClipCommand(TimelineCommand):
    clip_id: str
    label: str = "Remove clip"

    def __post_init__(self):
        self._snapshot: Optional[Tuple[str, int, TimelineClip]] = None

    def apply(self, index):
        clip = index.get_clip(self.clip_id)
        if clip is None:
            return
        # remember where it lived
        for t in index.tracks:
            for lane in t.lanes:
                if lane.get_clip(self.clip_id) is not None:
                    self._snapshot = (t.track_id, lane.index, copy.deepcopy(clip))
                    break
            if self._snapshot is not None:
                break
        index.remove_clip(self.clip_id)

    def undo(self, index):
        if self._snapshot is None:
            return
        track_id, lane_index, clip = self._snapshot
        index.add_clip(track_id, clip, lane_index)


@dataclass
class MoveClipCommand(TimelineCommand):
    clip_id: str
    new_start: int
    new_track_id: Optional[str] = None
    new_lane_index: Optional[int] = None
    label: str = "Move clip"

    def __post_init__(self):
        self._snapshot: Optional[Tuple[int, str, int]] = None

    def apply(self, index):
        clip = index.get_cl_clip(self.clip_id)
        if clip is None:
            return
        old_track = None
        old_lane_index = 0
        for t in index.tracks:
            for lane in t.lanes:
                if lane.get_clip(self.clip_id) is not None:
                    old_track = t.track_id
                    old_lane_index = lane.index
                    break
            if old_track is not None:
                break
        self._snapshot = (clip.start_sample, old_track or "", old_lane_index)
        index.move_clip(self.clip_id_id, self.new_start, self.new_track_id, self.new_lane_index)

    def undo(self, index):
        if self._snapshot is None:
            return
        start, track_id, lane_index = self._snapshot
        index.move_clip(self.clip_id, start, track_id if track_id else None, lane_index)

@dataclass
class TrimClipCommand(TimelineCommand):
    clip_id: str
    new_start: Optional[int] = None
    new_length: Optional[int] = None
    new_offset: Optional[int] = None
    label: str = "Trim clip"

    def __post_init__(self):
        self._snapshot = None

    def apply(self, index):
        clip = index.get_clip(self.clip_id)
        if clip is None:
            return
        self._snapshot = (clip.start_sample, clip.length_samples, clip.offset_samples)
        index.trim_clip(self.clip_id, self.new_start, self.new_length, self.new_offset)

    def undo(self, index):
        if self._snapshot is None:
            return
        s, ln, off = self._snapshot
        clip = index.get_clip(self.clip_id)
        if clip is None:
            return
        clip.start_sample = s
        clip.length_samples = ln
        clip.offset_samples = off


@dataclass
class SplitClipCommand(TimelineCommand):
    clip_id: str
    at_sample: int
    label: str = "Split clip"

    def __post_init__(self):
        self._left_before: Optional[TimelineClip] = None
        self._new_right_id: Optional[str] = None

    def apply(self, index):
        clip = index.get_clip(self.clip_id)
        if clip is None:
            return
        self._left_before = copy.deepcopy(clip)
        _, right = index.split_clip(self.clip_id, self.at_sample)
        self._new_right_id = right.clip_id

    def undo(self, index):
        if self._left_before is not None:
            index.remove_clip(self.clip_id)
            # restore the left clip where it was
            for t in index.tracks:
                for lane in t.lanes:
                    if any(c.clip_id == self.clip_id for c in lane.clips) or any(c.clip_id == self._new_right_id for c in lane.clips):
                        break
            # owner lookup from the stored copy
            owner_track = None
            owner_lane = 0
            for t in index.tracks:
                for lane in t.lanes:
                    if lane.get_clip(self._new_right_id) is not None:
                        owner_track = t.track_id
                        owner_lane = lane.index
                        break
                if owner_track is not None:
                    break
            if owner_track is not None:
                index.add_clip(owner_track, self._left_before, owner_lane)
        if self._new_right_id is not None:
            index.remove_clip(self._new_right_id)

@dataclass
class SetTrackPropertyCommand(TimelineCommand):
    track_id: str
    field: str
    value: Any
    label: str = "Set track property"

    def __post_init__(self):
        self._old = None

    def apply(self, index):
        t = index.get_track(self.track_id)
        if t is None:
            return
        self._old = getattr(t, self.field)
        setattr(t, self.field, self.value)

    def undo(self, index):
        t = index.get_track(self.track_id)
        if t is None:
            return
        setattr(t, self.field, self._old)

@dataclass
class AddMarkerCommand(TimelineCommand):
    marker: TimelineMarker
    label: str = "Add marker"

    def apply(self, index):
        index.add_marker(self.marker)

    def undo(self, index):
        index.remove_marker(self.marker.marker_id)

@dataclass
class RemoveMarkerCommand(TimelineCommand):
    marker_id: str
    label: str = "Remove marker"

    def __post_init__(self):
        self._marker: Optional[TimelineMarker] = None

    def apply(self, index):
        m = index.get_marker(self.marker_id)
        if m is None:
            return
        self._marker = copy.deepcopy(m)
        index.remove_marker(self.marker_id)

    def undo(self, index):
        if self._marker is not None:
            index.add_marker(self._marker)

@dataclass
class SetTempoMapCommand(TimelineCommand):
    tempo_map: List[Any]
    signature_map: Optional[List[Any]] = None
    label: str = "Set tempo map"

    def __post_init__(self):
        self._before_tempo = None
        self._before_sig = None

    def apply(self, index):
        self._before_tempo = list(index.timebase._tempo_map)
        self._before_sig = list(index.timebase._sig_map)
        index.set_tempo_map(self.tempo_map, self.signature_map)

    def undo(self, index):
        index.set_tempo_map(self._before_tempo, self._before_sig)

# ----------------------------------------------------------------------
# Transaction + stack
# ----------------------------------------------------------------------
@dataclass
class EditTransaction:
    """Batch many commands into one undo step (atomic)."""
    commands: List[TimelineCommand] = field(default_factory=list)

    def add(self, cmd: TimelineCommand) -> "EditTransaction":
        self.commands.append(cmd)
        return self

    def apply(self, index) -> None:
        for cmd in self.commands:
            cmd.apply(index)

    def undo(self, index) -> None:
        for cmd in reversed(self.commands):
            cmd.undo(index)

class UndoStack:
    """
    A capacity-limited undo/redo stack. Snapshots are user-visible
    commands; they are not serialized. If the GUI needs
    persistence, it should snapshot the "edit overlay" via
    `timeline/persist.py`.
    """

    def __init__(self, max_depth: int = 200):
        self._undo: List[Any] = []
        self._redo: List[Any] = []
        self._max = max_depth
        self._lock = None  # callers can inject a threading.Lock if needed

    # ------------------------------------------------------------------
    def push(self, command) -> None:
        self._undo.append(command)
        if len(self._undo) > self._max:
            self._undo.pop(0)
        self._redo.clear()

    def undo(self, index) -> Optional[Any]:
        if not self._undo:
            return None
        cmd = self._undo.pop()
        cmd.undo(index)
        self._redo.append(cmd)
        return cmd

    def redo(self, index) -> Optional[Any]:
        if not self._redo:
            return None
        cmd = self._redo.pop()
        cmd.apply(index)
        self._undo.append(cmd)
        return cmd

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_label(self) -> Optional[str]:
        if not self._undo:
            return None
        c = self._undo[-1]
        if isinstance(c, EditTransaction):
            return c.commands[0].label if c.commands else "transaction"
        return getattr(c, "label", None)

    @property
    def redo_label(self) -> Optional[str]:
        if not self._redo:
            return None
        c = self._redo[-1]
        if isinstance(c, EditTransaction):
            return c.commands[0].label if c.commands else "transaction"
        return getattr(c, "label", None)
