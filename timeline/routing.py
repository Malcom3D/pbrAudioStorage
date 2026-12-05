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
Track-to-bus routing model for the DAW.

The timeline itself doesn't care where audio goes after mixing. This
module gives the GUI and a future mixdown engine a way to describe a
*route* — a directed graph of tracks feeding buses feeding the master.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set

from ..utils.errors import StorageError

@dataclass
class Bus:
    """
    A summing node (aux, group, master).

    Bus routes are always stereo unless explicitly set otherwise.
    """
    bus_id: str
    name: str
    channels: int = 2
    gain_db: float = 0.0
    muted: bool = False
    solo: bool = False
    # Destination bus_id or None for the master.
    destination: Optional[str] = None

class RoutingGraph:
    """
    Directed graph of track output → bus → ... → master.

    Tracks are added by id and given a bus destination. The audio
    engine (`render.py`) walks the graph from master up to leaves
    to mix. The graph itself is cycle-safe: `validate()` rejects any
    route that would create a loop.
    """

    def __init__(self):
        self._buses: Dict[str, Bus] = {}
        self._track_to_bus: Dict[str, str] = {}
        self._master: Optional[str] = None

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    def add_bus(self, bus: Bus) -> None:
        if bus.bus_id in self._buses:
            raise StorageError(f"duplicate bus {bus.bus_id!r}")
        self._buses[bus.bus_id] = bus
        if bus.destination is None:
            # Only one node may be the master.
            if self._master is not None and self._master != bus.bus_id:
                raise StorageError("only one bus may have destination=None")
            self._master = bus.bus_id

    def remove_bus(self, bus_id: str) -> bool:
        if bus_id == self._master:
            raise StorageError("cannot remove the master bus")
        removed = self._buses.pop(bus_id, None)
        if removed is None:
            return False
        # Any track routed to it falls back to master.
        for track_id, routed in list(self._track_to_bus.items()):
            if routed == bus_id:
                self._track_to_bus[track_id] = self._master or ""
        return True

    def set_track_output(self, track_id: str, bus_id: Optional[str]) -> None:
        if bus_id is None:
            self._track_to_bus.pop(track_id, None)
            return
        if bus_id not in self._buses:
            raise StorageError(f"unknown bus {bus_id!r}")
        self._track_to_bus[track_id] = bus_id

    def get_track_output(self, track_id: str) -> Optional[str]:
        return self._track_to_bus.get(track_id)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    @property
    def master_bus(self) -> Optional[str]:
        return self._master

    def buses(self) -> List[Bus]:
        return list(self._buses.values())

    def tracks_on_bus(self, bus_id: str) -> List[str]:
        return [t for t, b in self._track_to_bus.items() if b == bus_id]

    def route_of_track(self, track_id: str) -> List[str]:
        """Return the chain of buses a track feeds, from immediate to master."""
        chain: List[str] = []
        current = self._track_to_bus.get(track_id)
        seen: Set[str] = set()
        while current is not None:
            if current in seen:
                raise StorageError(f"routing cycle at {current!r}")
            seen.add(current)
            chain.append(current)
            bus = self._buses.get(current)
            if bus is None:
                break
            current = bus.destination
        return chain

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def validate(self) -> None:
        if self._master is None:
            raise StorageError("routing has no master bus")
        for track_id, bus_id in self._track_to_bus.items():
            if bus_id not in self._buses:
                raise StorageError(f"track {track_id!r} routed to missing bus {bus_id!r}")
            self.route_of_track(track_id)  # raises on cycle
