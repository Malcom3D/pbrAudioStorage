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
Routing-aware mixdown.

Unlike `render.py::mix_to_buffer` which sums *all* tracks into one
flat buffer, this walker respects the routing graph: every track goes
through its bus chain (accumulating gains), then summed at master.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional

from .render import render_track
from .routing import RoutingGraph


def render_routing(storage_engine, tracks, routing: RoutingGraph, start: int, stop: int, respect_solo: bool = True) -> np.ndarray:
    """
    Sum the whole project along its bus routing.

    Audio goes: track → bus → bus → ... → master.

    Buses with solo = True solo *their* input on top of any
    track-level solos. This matches the convention in most DAWs:
    a bus can carry the solo state for its downstream consumers.
    """
    n = max(0, int(stop) - int(start))
    if n <= 0:
        return np.zeros((1, 0), dtype=np.float32)

    # Which buses are solo-active?
    any_bus_solo = any(b.solo for b in routing.buses())
    solo_buses = {b.bus_id for b in routing.buses() if any_bus_solo and b.solo}

    track_by_id = {t.track_id: t for t in tracks}
    any_track_solo = any(t.solo for t in tracks) if respect_solo else False

    # --- 1. Accumulate per-bus buffers -------------------------------
    bus_buffers: Dict[str, Optional[np.ndarray]] = {}

    def _accumulate_bus(bus_id: str, data: np.ndarray) -> None:
        existing = bus_buffers.get(bus_id)
        if existing is None:
            bus_buffers[bus_id] = data
            return
        if existing.shape[0] == data.shape[0]:
            bus_buffers[bus_id] = existing + data
        elif existing.shape[0] == 1:
            bus_buffers[bus_id] = np.repeat(existing, data.shape[0], axis=0) + data
        elif data.shape[0] == 1:
            bus_buffers[bus_id] = existing + np.repeat(data, existing.shape[0], axis=0)

    # --- 2. Track → its output bus -----------------------------------
    for track in tracks:
        if respect_solo and any_track_solo and not track.solo:
            continue
        dest = routing.get_track_output(track.track_id)
        if dest is None:
            continue
        if any_bus_solo and dest not in solo_buses:
            # The track feeds a bus that is not solo'd - skip.
            continue
        buf = render_track(storage_engine, track, start, stop, respect_mute_solo=True)
        if buf.shape[1] == 0:
            continue
        _accumulate_bus(dest, buf)

    # --- 3. Fold buses upward to master ------------------------------
    # Topological fold: buses that route to other buses must have
    # that bus accumulated first. Walk the graph from leaves to master.
    # Since we don't know the order in which buses were added, we use
    # an iterative fixed-point fold: as long as a bus's destination
    # hasn't been folded, delay.
    max_iters = len(routing.buses()) + 2
    for _ in range(max_iters):
        progress = False
        for bus in routing.buses():
            if bus.bus_id == routing.master_bus:
                continue
            buf = bus_buffers.get(bus.bus_id)
            if buf is None:
                continue
            # apply bus gain
            if bus.gain_db != 0.0:
                buf = buf * np.float32(10.0 ** (bus.gain_db / 20.0))
            if bus.muted:
                bus_buffers[bus.bus_id] = None
                progress = True
                continue
            dest = bus.destination
            if dest is None or dest not in bus_buffers and dest != routing.master_bus:
                # Nothing to fold into yet OR routing ends at an
                # unsolo'd bus. Leave for next pass.
                continue
            # check if the destination is itself a bus
            if dest == routing.master_bus or dest in bus_buffers:
                _accumulate_bus(dest, buf)
                bus_buffers[bus.bus_id] = None
                progress = True
        if not progress:
            break

    # --- 4. Master buffer --------------------------------------------
    master_id = routing.master_bus
    if master_id is None:
        return np.zeros((1, n), dtype=np.float32)

    out = bus_buffers.get(master_id)
    if out is None:
        return np.zeros((1, n), dtype=np.float32)

    # master gain
    master = next((b for b in routing.buses() if b.bus_id == master_id), None)
    if master is not None and master.gain_db != 0.0:
        out = out * np.float32(10.0 ** (master.gain_db / 20.0))

    return out
