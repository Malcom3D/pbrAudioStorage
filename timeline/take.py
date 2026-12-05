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
Take / comping helpers on top of TimelineLane.

A *take* is one lane of a track. The "active take" is the first
non-muted lane whose clip covers a given sample. This mirrors the
Studio-One / Pro-Tools convention:
  - lanes are all visible
  - the highlighted one is what the mixdown plays
"""

from __future__ import annotations

from typing import List, Optional

from .clip import TimelineClip
from .lane import TimelineLane
from .track import TimelineTrack

def iter_active_clips(track: TimelineTrack, start: int, stop: int) -> List[TimelineClip]:
    """
    Real comped playback: for each (sample, sample+1) in [start, stop),
    exactly one lane's clip wins. This returns the union of the winning
    clips (deduplicated by clip_id).
    """
    # Sort lanes by index; first unmuted lane wins.
    lanes = sorted(track.lanes, key=lambda l: l.index)
    active = [l for l in lanes if not l.muted]

    if not active:
        return []

    seen: set = set()
    out: List[TimelineClip] = []
    # Comp-boundaries are the union of all clip starts/stops on active lanes.
    boundaries = {int(start), int(stop)}
    for lane in active:
        for c in lane.clips:
            boundaries.add(max(start, c.start_sample))
            boundaries.add(min(stop, c.end_sample))
    boundaries = sorted(boundaries)

    for a, b in zip(boundaries, boundaries[1:]):
        if b <= a:
            continue
        for lane in active:
            for c in lane.clips:
                if c.contains_range(a, b):
                    if c.clip_id not in seen:
                        seen.add(c.clip_id)
                        out.append(c)
                    break   # first active lane wins for this chunk
    return out

def flatten_track(track: TimelineTrack, into_lane_index: int = 0, overlap_policy: str = "last_wins") -> TimelineLane:
    """
    Bake the comp: freeze the current active-lane wins into *one* lane.

    The result is a new lane at index `into_lane_index` (default = 0),
    with all other lanes muted.
    """
    target: Optional[TimelineLane] = None
    for lane in track.lanes:
        if lane.index == into_lane_index:
            target = lane
            break

    if target is None:
        target = TimelineLane(lane_id=f"{track.track_id}#lane{into_lane_index}", track_id=track.track_id, index=into_lane_index)
        track.add_lane(target)

    target.clips.clear()

    # Full-range flatten
    max_end = 0
    for lane in track.lanes:
        for clip in lane.clips:
            if clip.end_sample > max_end:
                max_end = clip.end_sample

    if max_end == 0:
        return target

    boundaries = {0, max_end}
    for lane in track.lanes:
        for clip in lane.clips:
            boundaries.add(clip.start_sample)
            boundaries.add(clip.end_sample)
    boundaries = sorted(boundaries)

    for a, b in zip(boundaries, boundaries[1:]):
        chosen = None
        for lane in sorted(track.lanes, key=lambda l: l.index):
            if lane.muted:
                continue
            for clip in lane.clips:
                if clip.contains_range(a, b):
                    chosen = clip
                    break
            if chosen is not None:
                break

        if chosen is None:
            continue

        # Offset into source for the flattened clip
        rel_start = a - chosen.start_sample
        new_clip = TimelineClip(
            clip_id=f"{target.lane_id}#bake-{a}",
            kind=chosen.kind,
            collection=chosen.collection,
            engine=chosen.engine,
            obj_idx=chosen.obj_idx,
            track_name=chosen.track_name,
            signal_name=chosen.signal_name,
            start_sample=a,
            length_samples=b - a,
            offset_samples=chosen.offset_samples + rel_start,
            source_length=chosen.source_length,
            gain_db=chosen.gain_db,
            fade_in_samples=chosen.fade_in_samples,
            fade_out_samples=chosen.fade_out_samples_samples,
            color=chosen.color,
            name=chosen.name,
            metadata={**chosen.metadata, "flattened_from": chosen.clip_id},
        )
        target.add_clip(new_clip)

    # Mute all other lanes
    for lane in track.lanes:
        if lane.lane_id != target.lane_id:
            lane.muted = True
    return target
