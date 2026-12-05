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
Timeline model for pbrAudioStorage.

The timeline is a *view* over AudioDataType/AudioSchema metadata:

    - absolute_sample_idx is the timeline position
    - sample_rate is the timeline clock
    - everything (frame, seconds, bars:beats:ticks) is derived

Making the timeline a non-destructive view (instead of writing a new
container format) means:

    - the audio itself stays in blosc2 / zarr;
    - chains still apply per signal;
    - a GUI edit is a metadata edit + a re-read.
"""

from .timebase import Timebase, TempoMarker, TimeSignature
from .position import TimelinePosition, samples_to_frame, frame_to_samples, samples_to_seconds, seconds_to_samples
from .clip import TimelineClip, ClipKind
from .marker import TimelineMarker, MarkerKind
from .track import TimelineTrack
from .lane import TimelineLane
from .index import TimelineIndex, TimelineSnapshot
from .grid import GridSpec, GridSnapper, GridKind
from .range_select import Selection, SelectionKind
from .routing import Bus, RoutingGraph
from .view import ArrangeView, ViewClip, ViewTrack, ViewLane, ViewMarker, build_arrange_view
from .render import render_clip, render_track, mix_to_buffer
from .edit import TimelineCommand, AddClipCommand, RemoveClipCommand, MoveClipCommand, TrimClipCommand, SplitClipCommand, SetTrackPropertyCommand, AddMarkerCommand, RemoveMarkerCommand, SetTempoMapCommand, EditTransaction, UndoStack
from .take import iter_active_clips, flatten_track
from .persist import build_overlay_diff, apply_overlay_diff

__all__ = [
    "Timebase",
    "TempoMarker",
    "TimeSignature",
    "TimelinePosition",
    "samples_to_frame",
    "frame_to_samples",
    "samples_to_seconds",
    "seconds_to_samples",
    "TimelineClip",
    "ClipKind",
    "TimelineMarker",
    "MarkerKind",
    "TimelineTrack",
    "TimelineLane",
    "TimelineIndex",
    "TimelineSnapshot",
    "GridSpec",
    "GridSnapper",
    "GridKind",
    "Selection",
    "SelectionKind",
    "Bus",
    "RoutingGraph",
    "ArrangeView",
    "ViewClip",
    "ViewTrack",
    "ViewLane",
    "ViewMarker",
    "build_arrange_view",
    "render_clip",
    "render_track",
    "mix_to_buffer",
    "TimelineCommand",
    "AddClipCommand",
    "RemoveClipCommand",
    "MoveClipCommand",
    "TrimClipCommand",
    "SplitClipCommand",
    "SetTrackPropertyCommand",
    "AddMarkerCommand",
    "RemoveMarkerCommand",
    "SetTempoMapCommand",
    "EditTransaction",
    "UndoStack",
    "iter_active_clips",
    "flatten_track",
    "build_overlay_diff",
    "apply_overlay_diff",
]
