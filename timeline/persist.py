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
Persist the "edit overlay" as a Diff against a fresh discovery pass.

Unlike `TimelineIndex.to_dict()`, which serializes *everything*,
this module stores *only what changed since discovery*. That means a
new version of the scene (added signals) does not invalidate the
user's arrangement — the diff is re-applied on top.

Schema:
    {
      "version": 1,
      "sample_rate": int,
      "sfps": float,
      "total_samples": int,
      "timebase": {...},             # only if user changed it
      "clip_overrides": {
         clip_id: {"start_sample": int, "length_samples": int,
                   "offset_samples": int, "gain_db": float,
                   "fade_in_samples": int, "fade_out_samples": int,
                   "track_id": str, "lane_index": int},
         ...
      },
      "clip_removed": [clip_id, ...],
      "clip_added": [clip_dict, ...],   # clips added post-discovery
      "markers": [marker_dict, ...],    # the entire user marker set
      "track_overrides": {
         track_id: {"gain_db": float, "pan": float,
                    "muted": bool, "solo": bool,
                    "color": str, "name": str,
                    "chain": dict},
         ...
      },
      "selection": {"clip_ids": [...], "time_start": int, "time_end": int},
    }
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

from .clip import TimelineClip
from .marker import TimelineMarker
from .timebase import TempoMarker, TimeSignature, Timebase

_OVERLAY_VERSION = 1

# ----------------------------------------------------------------------
# Snapshot collection
# ----------------------------------------------------------------------
def build_overlay_diff(index) -> Dict[str, Any]:
    """
    Compute the delta between `index` (possibly mutated) and its
    *discovery baseline*.

    The discovery baseline is reconstructed by re-running the
    discovery pass against a *throwaway* TimelineIndex built from the
    same storage. Clips created by discovery have well-known ids of
    the form ``{track_id}#clip{signal_idx}``, so we can identify
    "user-added" clips by their id shape.

    Everything else that differs from the baseline is recorded.
    """
    baseline = _rebuild_baseline(index)

    # --- clip overrides / removed --------------------------------
    baseline_clip_ids = set(baseline._clips.keys())
    current_clip_ids = set(index._clips.keys())

    removed = sorted(baseline_clip_ids - current_clip_ids)

    overrides: Dict[str, Dict[str, Any]] = {}
    for cid in (baseline_clip_ids & current_clip_ids):
        old = baseline._clips[cid]
        new = index._clips[cid]
        patch: Dict[str, Any] = {}
        for f in ("start_sample", "length_samples", "offset_samples",
                  "gain_db", "fade_in_samples", "fade_out_samples"):
            a, b = getattr(old, f, None), getattr(new, f, None)
            if a != b:
                patch[f] = b
        # track / lane
        old_track, old_lane = _locate_clip(baseline, cid)
        new_track, new_lane = _locate_clip(index, cid)
        if old_track != new_track:
            patch["track_id"] = new_track
        if old_lane != new_lane:
            patch["lane_index"] = new_lane
        if patch:
            overrides[cid] = patch

    # --- user-added clips ----------------------------------------
    added: List[Dict[str, Any]] = []
    for cid in (current_clip_ids - baseline_clip_ids):
        c = index._clips[cid]
        track, lane = _locate_clip(index, cid)
        added.append({**_clip_to_dict(c), "track_id": track, "lane_index": lane})

    # --- markers -------------------------------------------------
    markers = [
        {
            "marker_id": m.marker_id, "kind": m.kind.value, "name": m.name,
            "start_sample": m.start_sample, "end_sample": m.end_sample,
            "color": m.color, "metadata": dict(m.metadata),
        }
        for m in index._markers.values()
    ]

    # --- track overrides -----------------------------------------
    track_overrides: Dict[str, Dict[str, Any]] = {}
    for tid, track in index._tracks.items():
        base = baseline._tracks.get(tid)
        patch: Dict[str, Any] = {}
        if base is not None:
            for f in ("gain_db", "pan", "muted", "solo", "color", "name"):
                a, b = getattr(base, f, None), getattr(track, f, None)
                if a != b:
                    patch[f] = b
        else:
            # new track (unusual — created by user)
            patch = {"gain_db": track.gain_db, "pan": track.pan,
                     "muted": track.muted, "solo": track.solo,
                     "color": track.color, "name": track.name}
        if track.chains is not None:
            patch["chain"] = copy.deepcopy(trackrack.chains)
        if patch:
            track_overrides[tid] = patch

    # --- timebase (only if changed) ------------------------------
    tb_dict = None
    if not _timebase_equal(index.timebase, baseline.timebase):
        tb_dict = index.timebase.as_dict()

    # --- selection -----------------------------------------------
    selection = {
        "clip_ids": list(index._selected_clip_id and [index._selected_clip_id] or []),
    }

    return {
        "version": _OVERLAY_VERSION,
        "sample_rate": index.sample_rate,
        "sfps": index.sfps,
        "total_samples": index.total_samples,
        "timebase": tb_dict,
        "clip_overrides": overrides,
        "clip_removed": removed,
        "clip_added": added,
        "markers": markers,
        "track_overrides": track_overrides,
        "selection": selection,
    }


# ----------------------------------------------------------------------
# Apply overlay
# ----------------------------------------------------------------------
def apply_overlay_diff(index, diff: Dict[str, Any]) -> int:
    """
    Re-apply a previously saved diff to a freshly discovered index.

    Returns the number of operations applied. Silently skips
    missing clips/tracks (their storage signal may have been
    re-rendered out of existence, which is a valid user expectation).
    """
    if diff.get("version") != _OVERLAY_VERSION:
        raise ValueError(f"unsupported overlay version {diff.get('version')}")

    if not (index.sample_rate == diff["sample_rate"] and
            abs(index.sfps - diff["sfps"]) < 1e-9):
        # Mismatched timebase — do not apply, warn.
        import logging
        logging.getLogger(__name__).warning(
            "Overlay rejected: timeline clock mismatch (%.2f/%.3f vs %.2f/%.3f)",
            index.sample_rate, index.sfps,
            diff["sample_rate"], diff["sfps"],
        )
        return 0

    ops = 0

    # 1) Remove clips the user deleted
    for cid in diff.get("clip_removed", []):
        if index.remove_clip(cid):
            ops += 1

    # 2) Apply overrides
    for cid, patch in diff.get("clip_overrides", {}).items():
        clip = index._clips.get(cid)
        if clip is None:
            continue
        for field, value in patch.items():
            if field in ("track_id", "lane_index"):
                continue
            setattr(clip, field, value)
        # track/lane move
        if "track_id" in patch or "lane_index" in patch:
            new_track = patch.get("track_id")
            if new_track is None:
                old = _locate_clip(index, cid)
                new_track = old[0] if old else None
            new_lane = patch.get("lane_index", 0)
            if new_track is not None:
                old = _locate_clip(index, cid)
                if old and old[0] is not None and old[0] != new_track:
                    for lane in index._tracks[old[0]].lanes:
                        lane.remove_clip(cid)
                    lane = index._ensure_lane(index._tracks[new_track], new_lane)
                    lane.add_clip(clip)
        ops += 1

    # 3) Re-add clips the user added
    for raw in diff.get("clip_added", []):
        clip = _dict_to_clip(raw)
        track_id = raw.get("track_id")
        lane_index = raw.get("lane_index", 0)
        if track_id is not None and track_id in index._tracks:
            index.add_clip(track_id, clip, lane_index)
            ops += 1

    # 4) Markers (rewrite the whole set — this is O(#markers), small)
    index._markers.clear()
    for rm in diff.get("markers", []):
        m = TimelineMarker(
            marker_id=rm["marker_id"],
            kind=_enum_marker_kind(rm["kind"]),
            name=rm["name"],
            start_sample=int(rm["start_sample"]),
            end_sample=rm.get("end_sample"),
            color=rm.get("color"),
            metadata=dict(rm.get("metadata") or {}),
        )
        index.add_marker(m)
        ops += 1

    # 5) Track overrides
    for tid, patch in diff.get("track_overrides", {}).items():
        track = index._tracks.get(tid)
        if track is None:
            continue
        for f in ("gain_db", "pan", "muted", "solo", "color", "name"):
            if f in patch:
                setattr(track, f, patch[f])
        if "chain" in patch:
            track.chains = copy.deepcopy(patch["chain"])
        ops += 1

    # 6) Timebase
    if diff.get("timebase") is not None:
        tb = diff["timebase"]
        tempo_map = [TempoMarker(bpm=float(t["bpm"]), at_bar=float(t["at_bar"]), ramp_to_bpm=t.get("ramp_to_bpm")) for t in tb.get("tempo_map", [])]
        sig_map = [TimeSignature(numerator=int(s["numerator"]), denominator=int(s["denominator"]), at_bar=float(s["at_bar"])) for s in tb.get("signature_map", [])]
        index.set_tempo_map(tempo_map, sig_map)
        ops += 1

    # 7) Selection
    sel = diff.get("selection") or {}
    clip_ids = sel.get("clip_ids") or []
    if clip_ids and clip_ids[0] in index._clips:
        index.select_clip(clip_ids[0])

    return ops

# ----------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------
def _rebuild_baseline(index) -> Any:
    """Re-run discovery against a *fresh* throwaway index."""
    from .index import TimelineIndex  # avoid top-level cycle
    baseline = TimelineIndex.__new__(TimelineIndex)
    # Reuse the live index's configuration — this is safe because the
    # only thing we change is the clip set.
    baseline.__dict__.update(index.__dict__)
    # wipe mutable state
    baseline._tracks = {}
    baseline._markers = {}
    baseline._clips = {}
    baseline._selected_clip_id = None
    baseline._discovered = False
    baseline.discover()
    return baseline

def _locate_clip(index, cid) -> tuple:
    for tid, t in index._tracks.items():
        for lane in t.lanes:
            if lane.get_clip(cid) is not None:
                return tid, lane.index
    return None, 0

def _clip_to_dict(clip: TimelineClip) -> Dict[str, Any]:
    return {
        "clip_id": clip.clip_id,
        "kind": clip.kind.value,
        "collection": clip.collection,
        "engine": clip.engine,
        "obj_idx": clip.obj_idx,
        "track_name": clip.track_name,
        "signal_name": clip.signal_name,
        "start_sample": clip.start_sample,
        "length_samples": clip.length_samples,
        "offset_samples": clip.offset_samples,
        "source_length": clip.source_length,
        "gain_db": clip.gain_db,
        "fade_in_samples": clip.fade_in_samples,
        "fade_out_samples": clip.fade_out_samples,
        "color": clip.color,
        "name": clip.name,
        "metadata": dict(clip.metadata),
    }

def _dict_to_clip(d: Dict Dict[str, Any]) -> TimelineClip:
    return TimelineClip(
        clip_id=d["clip_id"],
        kind=_enum_clip_kind(d["kind"]),
        collection=d["collection"],
        engine=d["engine"],
        obj_idx=int(d["obj_idx"]),
        track_name=d["track_name"],
        signal_name=d.get("signal_name"),
        start_sample=int(d["start_sample"]),
        length_samples=int(d["length_samples"]),
        offset_samples=int(d.get("offset_samples", 0)),
        source_length=int(d.get("source_length", 0)),
        gain_db=float(d.get("gain_db", 0.0)),
        fade_in_samples=int(d.get("fade_in_samples", 0)),
        fade_out_samples=int(d.get("fade_out_samples", 0)),
        color=d.get("color"),
        name=d.get("name"),
        metadata=dict(d.get("metadatametadata") or {}),
    )

def _enum_clip_kind(kind_str: str):
    from .clip import ClipKind
    for k in ClipKind:
        if k.value == kind_str:
            return k
