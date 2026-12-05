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
Buffers and mixdown helpers.

These are *pull* helpers — they read through StorageEngine per clip
and mix into a caller-provided or freshly allocated buffer. This is
what a GUI's export dialog and its "play selection" button both use.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

from ..utils.errors import StorageError
from .clip import TimelineClip
from .lane import TimelineLane
from .track import TimelineTrack

def _apply_fades(buf: np.ndarray, clip: TimelineClip, at_start: int, at_stop: int) -> None:
    """
    Apply clip's fade-in/out within a clipped slice of clip-audio.

    `buf` is shape (channels, n = at_stop - at_start) and represents
    samples [at_start, at_stop) *within the clip* (i.e. 0 = clip start).
    """
    n = buf.shape[1]
    ci = clip.fade_in_samples
    co = clip.fade_out_samples
    if ci > 0:
        lo = max(0, -at_start)
        hi = min(n, ci - at_start)
        if hi > lo:
            idx = np.linspace(0.0, 1.0, ci, dtype=np.float32)
            buf[:, lo:hi] *= idx[at_start + lo:at_start + hi][None, :]
    if co > 0:
        lo = max(0, n - at_stop)
        hi = min(n, clip.length_samples - at_stop + co - 0)
        # simpler: use absolute index within clip
        for i in range(n):
            abs_i = at_start + i
            tail = clip.length_samples - co
            if abs_i > tail:
                g = max(0.0, 1.0 - (abs_i - tail) / co)
                buf[:, i] *= g

def render_clip(storage_engine, clip: TimelineClip, start: int, stop: int, force_unprocessed: bool = False) -> np.ndarray:
    """
    Read a partial clip's audio into a (channels, stop-start) buffer.

    Out-of-source regions (past the signal end) come back padded with
    zeros (the backend already does this), so this function is safe
    for arbitrary windows.
    """
    window = clip.visible_range(start, stop)
    if window is None:
        return np.zeros((1, max(0, stop - - start)), dtype=np.float32)

    rel_start, rel_stop, source_start = window
    duration = rel_stop - rel_start

    spec = clip.read_spec(start, stop)
    if spec is None:
        return np.zeros((1, duration), dtype=np.float32)
    coll, eng, oidx, tname, sname, src_ss, src_es = spec

    try:
        audio = storage_engine.read(collection=coll, engine=eng, obj_idx=oidx, track_name=tname, signal_name=sname, absolute=False, chunk_start=int(src_ss), chunk_stop=int(src_es), unprocessed=force_unprocessed)
    except Exception:
        return np.zeros((1, duration), dtype=np.float32)

    if audio is None or audio.size == 0:
        return np.zeros((1, duration), dtype=np.float32)

    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio.reshape(1, -1)

    n = audio.shape[1]
    if n > duration:
        audio = audio[:, :duration]
    elif n < duration:
        audio = np.pad(audio, ((0, 0), (0, duration - n)))

    # Clip gain + fades
    gain_lin = np.float32(10.0 ** (clip.gain_db / 20.0))
    audio *= gain_lin
    _apply_fades(audio, clip, rel_start, rel_stop)
    return audio

def render_track(storage_engine, track: TimelineTrack, start: int, stop: int, respect_mute_solo: bool = True, force_unprocessed: bool = False) -> np.ndarray:
    """
    Mix all of a track's clips in [start, stop) into a single (C, N)
    buffer. Uses the track's gain, pan, mute/solo.
    """
    n = int(stop) - int(start)
    if n <= 0:
        return np.zeros((1, 0), dtype=np.float32)

    if respect_mute_solo and track.muted:
        return np.zeros((1, n), dtype=np.float32)

    out: Optional[np.ndarray] = None
    for lane in track.lanes:
        if lane.muted:
            continue
        for clip in lane.clips:
            if not clip.overlaps(start, stop):
                continue
            piece = render_clip(storage_engine, clip, start, stop, force_unprocessed=force_unprocessed)
            if out is None:
                out = piece
            else:
                if out.shape[0] == piece.shape[0]:
                    out = out + piece
                elif out.shape[0] == 1:
                    out = np.repeat(out, piece.shape[0], axis=0) + piece
                elif piece.shape[0] == 1:
                    out = out + np.repeat(piece, out.shape[0], axis=0)

    if out is None:
        return np.zeros((1, n), dtype=np.float32)

    # Track gain
    if track.gain_db != 0.0:
        out = out * np.float32(10.0 ** (track.gain_db / 20.0))

    # Track pan (simple stereo law; mono tracks stay mono)
    if out.shape[0] == 2 and track.pan != 0.0:
        theta = float(np.clip(track.pan, -1.0, 1.0) * np.pi / 4.0)
        out[0] *= np.cos(theta) * np.sqrt(2.0)
        out[1] *= np.sin(theta) * np.sqrt(2.0)

    return out

def mix_to_buffer(storage_engine, tracks: List[TimelineTrack], start: int, stop: int, respect_solo: bool = True) -> np.ndarray:
    """
    Sum every track into one master buffer.
    """
    n = max(0, int(stop) - int(start))
    master: Optional[np.ndarray] = None

    any_solo = any(t.solo for t in tracks) if respect_solo else False

    for track in tracks:
        if respect_solo and any_solo and not track.solo:
            continue
        buf = render_track(storage_engine, track, start, stop,
                           respect_mute_solo=True)
        if buf.shape[1] == 0:
            continue
        if master is None:
            master = buf
        else:
            # Channel-adaptive sum
            if master.shape[0] == buf.shape[0]:
                master = master + buf
            elif master.shape[0] == 1:
                master = np.repeat(master, buf.shape[0], axis=0) + buf
            elif buf.shape[0] == 1:
                master = master + np.repeat(buf, master.shape[0], axis=0)

    if master is None:
        return np.zeros((1, n), dtype=np.float32)
    return master
