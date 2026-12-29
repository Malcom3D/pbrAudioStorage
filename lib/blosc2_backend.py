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

import os
import weakref
import numpy as np
import blosc2
from collections import deque
from typing import List, Tuple, Any, Dict, Optional
from dataclasses import dataclass, field

from pbrAudioCommon import debug_print, set_debug, set_debug_prefix

from ..lib.audio_data_type import AudioDataType
from ..lib.schema import AudioSchema
from ..utils.errors import BackendError

# urlpath (abspath) -> live Blosc2Backend instance
#
# If unused backends must GC'd, swap for:
#   _BACKEND_REGISTRY: "weakref.WeakValueDictionary[str, Blosc2Backend]" = weakref.WeakValueDictionary()
_BACKEND_REGISTRY: Dict[str, "Blosc2Backend"] = {}

# Let a few threads fetch the chunks ahead of decompression (once per process;
# BLOSC_PREFETCH=4 in the environment does the same)
blosc2.set_prefetch(2, piece_size=8 << 20)

# Serializes accesses with a sidecar lock file so several processes can safely write concurrently
os.environ["BLOSC_LOCKING"] = "1"

@dataclass
class Blosc2Backend:
    """
    Concrete backend that stores one blosc2.NDArray per object's track,
    inside a single blosc2.TreeStore with all metadata in the attrs
    """
    urlpath: str
    cparams: blosc2.CParams = None
    dparams: blosc2.DParams = None
    debug: bool = False
    _wstore: Optional[blosc2.TreeStore] = field(default=None, init=False, repr=False)
    _wpaths: List[str] = field(default_factory=list)
    _queue: deque = field(default_factory=deque)

    def __post_init__(self):
        set_debug(self.debug)
        set_debug_prefix(self.__class__.__name__)

        self.urlpath = os.path.abspath(self.urlpath)

        existing = _BACKEND_REGISTRY.get(self.urlpath)
        if existing is not None:
            # Re-use the already-initialized instance:
            #   * overwrite self's state with the registry owner's state
            #   * re-register self so that `self is existing` semantically
            #     (both names now refer to a fully-live backend)
            self.__dict__.update(existing.__dict__)
            return

        self._wstore = self.open(self.urlpath, mode='a', cparams=self.cparams, dparams=self.dparams)
        _BACKEND_REGISTRY[self.urlpath] = self

    def __del__(self):
        Blosc2Backend.close_all()

    @classmethod
    def close_all(cls):
        for backend in list(_BACKEND_REGISTRY.values()):
            try:
                if backend._wstore is not None:
                    backend._wstore.close()
            finally:
                pass
        _BACKEND_REGISTRY.clear()

    def open(self, path: str = None,  mode: str = 'a', cparams: blosc2.CParams = None, dparams: blosc2.DParams = None) -> (blosc2.TreeStore, blosc2.TreeStore):
        cparams = cparams or blosc2.CParams(codec=blosc2.Codec.LZ4, clevel=1, typesize=np.dtype(np.dtype).itemsize, nthreads=16)
        dparams = dparams or blosc2.DParams(nthreads=8)
        path = os.path.abspath(path) or self.urlpath
        if not os.path.exists(path):
            store = blosc2.TreeStore(localpath=path, mode='w', cparams=cparams, dparams=dparams)
            store.attrs['metadata'] = []
            store.close()
        if mode in ['w', 'a']:
            store = blosc2.TreeStore(localpath=path, mode=mode, cparams=cparams, dparams=dparams)
        elif mode == 'r':
            store = blosc2.TreeStore(localpath=path, mmap_mode=mode, mode=mode, cparams=cparams, dparams=dparams)
        return store

    def register(self, schema: AudioSchema) -> None:
        # save the AudioSchema to the blosc2.TreeStore attrs schemas metadata
#        if hasattr(self._wstore, 'attrs') and hasattr(self._wstore.attrs, 'metadata'):
#            schema_registry = self._wstore.attrs['metadata']
#            schema_registry = self.get_meta()
#            for _schema in schema_registry:
        debug_print('Check schema registration')
        for _schema in self._wstore.attrs['metadata']:
            if _schema == schema.to_dict():
                debug_print('register: schema already in registry')
                return False
        self._wstore.attrs['metadata'] += [schema.to_dict()]
        debug_print('New schema registered')
        return True

    def materialize(self, collection: str, engine: str, obj_idx: int, obj_name: str, obj_hash: str) -> None:
        debug_print('Materialize registered schema for collection', collection, 'engine', engine, 'obj_name', obj_name)
        schema = self.get_schema(collection, engine)
        signal_names = schema.signal_names or []
        absolute_sample_idx = schema.absolute_sample_idx
        total_samples = int(schema.total_samples)

        np_dtype = np.float32 if schema.signal_type == "float32" else np.float64
        n_signals = len(signal_names) if len(signal_names) > 0 else 1

        # create object's tracks array
        for t_idx, track_name in enumerate(schema.track_names):
            track_arr = blosc2.zeros((n_signals,total_samples), dtype=np_dtype)

            # write track's storage metadata
            track_arr.attrs['track'] = AudioDataType(
                name=track_name,
                id=t_idx,
                data_type=schema.default_kinds['track'],
                default_behavior=schema.default_behaviors['track'],
                absolute_sample_idx=schema.absolute_sample_idx,
                sample_rate=schema.sample_rate,
                bit_depth=schema.bit_depth,
                subtype=schema.subtype,
                track_group=schema.track_group,
                metadata=schema.metadata,
                child_names=signal_names or [],
                child_indices=np.arange(len(signal_names)).tolist() if signal_names is not None else []
            ).to_dict()

            # write signal's storage metadata
            track_arr.attrs['signals'] = []
            for s_idx in range(n_signals):
                track_arr.attrs['signals'].append(AudioDataType(
                    name=signal_names[s_idx] if len(signal_names) > 0 else s_idx,
                    id=s_idx,
                    data_type=schema.default_kinds['signal'],
                    default_behavior=schema.default_behaviors['signal'],
                    absolute_sample_idx=schema.absolute_sample_idx,
                    sample_rate=schema.sample_rate,
                    bit_depth=schema.bit_depth,
                    subtype=schema.subtype,
                    track_group=schema.track_group,
                    metadata=schema.metadata,
                    child_names=[],
                    child_indices=[]
                ).to_dict())

            # store the track's array
            self._wstore[f"/{collection}/{engine}/{obj_idx}/{track_name}"] = track_arr

        # write the object's metadata
        self._wstore[f"/{collection}/{engine}/{obj_idx}"].attrs['metadata'] = AudioDataType(
            name=obj_name,
            hash=obj_hash,
            id=obj_idx,
            data_type=schema.default_kinds['object'],
            default_behavior=schema.default_behaviors['object'],
            absolute_sample_idx=schema.absolute_sample_idx,
            sample_rate=schema.sample_rate,
            bit_depth=schema.bit_depth,
            subtype=schema.subtype,
            track_group=schema.track_group,
            metadata=schema.metadata,
            child_names=schema.track_names,
            child_indices=np.arange(len(schema.track_names)).tolist()
        ).to_dict()

        # check for engine's metadata
        engine_id = len(self._wstore.get_children(f"/{collection}")) - 1
        try:
            check = self._wstore[f"/{collection}/{engine}"].attrs['metadata']
            check.add_child(obj_idx, obj_name)
        except:
            # write the engine's metadata
            self._wstore[f"/{collection}/{engine}"].attrs['metadata'] = AudioDataType(
                name=engine,
                id=engine_id,
                data_type=schema.default_kinds['engine'],
                default_behavior=schema.default_behaviors['engine'],
                absolute_sample_idx=schema.absolute_sample_idx,
                sample_rate=schema.sample_rate,
                bit_depth=schema.bit_depth,
                subtype=schema.subtype,
                track_group=schema.track_group,
                metadata=schema.metadata,
                child_names=[obj_name],
                child_indices=[0]
            ).to_dict()

        # check for collection's metadata
        collection_id = len(self._wstore.get_children(f"/")) - 1
        try:
            check = self._wstore[f"/{collection}"].attrs['metadata']
            check.add_child(idx=engine_id, name=engine)
        except:
            # write the engine's metadata
            self._wstore[f"/{collection}"].attrs['metadata'] = AudioDataType(
                name=collection,
                id=collection_id,
                data_type=schema.default_kinds['collection'],
                default_behavior=schema.default_behaviors['collection'],
                absolute_sample_idx=schema.absolute_sample_idx,
                sample_rate=schema.sample_rate,
                bit_depth=schema.bit_depth,
                subtype=schema.subtype,
                track_group=schema.track_group,
                metadata=schema.metadata,
                child_names=[engine],
                child_indices=[engine_id]
            ).to_dict()

    def _drain(self):
        paths = ([f"{p[1][0]}/{p[1][1]}/{p[1][2]}/{p[1][3]}"] for p in self._queue)
        for path in paths:
            while self._queue and not path in self._wpaths:
                fn, args = self._queue.popleft()
                fn(*args)
            if self._queue:
                self._drain()

    def write(self, collection: str, engine: str, obj_idx: int, track_name: str, audio_data: np.ndarray, sample_start: int = 0, sample_stop: int = None, signal_name: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> None:
        path = f"/{collection}/{engine}/{obj_idx}/{track_name}"
        if path not in self._wstore:
            raise BackendError(f"Node {path} not materialized") 

        if path in self._wpaths:
            self._queue.append((self._write, (collection, engine, obj_idx, track_name, audio_data, sample_start, sample_stop, signal_name, metadata)))
        else:
            self._write(collection, engine, obj_idx, track_name, audio_data, sample_start, sample_stop, signal_name, metadata)
        self._drain()

    def _write(self, collection: str, engine: str, obj_idx: int, track_name: str, audio_data: np.ndarray, sample_start: int = 0, sample_stop: int = None, signal_name: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Write a track_name's signal to the blosc2.TreeStore
        """
        schema = self.get_schema(collection, engine)
        path = f"/{collection}/{engine}/{obj_idx}/{track_name}"
        self._wpaths.append(path)

        try:
            track_arr = self._wstore[path]
            track_meta = AudioDataType.from_dict(track_arr.attrs['track'])
            signals_meta = [AudioDataType.from_dict(signal_meta) for signal_meta in track_arr.attrs['signals']]
#            signals_meta: List[AudioDataType] = list(track_arr.attrs['signals'])
#            track_meta = track_arr.attrs['track']
#            signals_meta = track_arr.attrs['signals']

            signal_idx = None

            if signal_name is not None and signal_name in track_meta.child_names:
                # index signal_name in track_meta.child_names
                signal_idx = track_meta.child_names.index(signal_name)

            if signal_name is not None and signal_idx is None:
                # search signal_name or signals_meta
                for signal_meta in signals_meta:
#                    signal_meta = AudioDataType.from_dict(signal_meta)
                    if signal_name in signal_meta.name:
#                        signal_idx = signal_meta.id if signal_idx is None else signal_idx
                        signal_idx = signal_meta.id
                        break
                    # Search signal_name in signal_meta child
                    elif signal_name in signal_meta.child_names:
                        child_idx = signal_meta.child_names.index(signal_name)
                        signal_idx = signal_meta.child_indices[child_idx]
                        break

            # Always use signal_idx 0 if signal default_behaviors is 'single'
            if signal_idx is None and len(signals_meta) == 1 and schema.default_behaviors['signal'] == 'single':
                signal_idx = 0

#            new_meta = True if signal_idx is None or signal_idx == 0 else False
            new_meta = (signal_idx is None) or (signal_idx == 0 and len(signals_meta) <= 1)
            signal_idx = len(signals_meta) if signal_idx is None else signal_idx
            signal_name = signal_name if signal_name is not None else signal_idx

            # resize for new signal
            if not track_arr.shape[0] > signal_idx:
                new_shape = (signal_idx + 1, track_arr.shape[1])
                track_arr.resize(new_shape)

            if new_meta:
                # add signal info to track_meta
                track_meta.add_child(signal_idx, signal_name)
                track_arr.attrs['track'] = track_meta.to_dict()

                # write signal's metadata to signals_meta
                signals_meta.append(AudioDataType(
                    name=signal_name,
                    id=signal_idx,
                    data_type=schema.default_kinds['signal'],
                    default_behavior=schema.default_behaviors['signal'],
                    absolute_sample_idx=schema.absolute_sample_idx,
                    sample_rate=schema.sample_rate,
                    bit_depth=schema.bit_depth,
                    subtype=schema.subtype,
                    track_group=schema.track_group,
                    metadata=metadata or {},
                    child_names=[],
                    child_indices=[]
                ))
                track_arr.attrs['signals'] = [signal_meta.to_dict() for signal_meta in signals_meta]

            # check audio_data length
            debug_print('_write: check audio_data length', audio_data.shape, np.count_nonzero(audio_data))
            audio_data = audio_data if audio_data.ndim == 1 else audio_data.T
            debug_print('_write: check audio_data length', audio_data.shape, np.count_nonzero(audio_data))
            np_dtype = np.float32 if schema.signal_type == "float32" else np.float64

            sample_stop = audio_data.shape[0] if sample_stop is None else sample_stop
            sample_stop = sample_stop if sample_stop < schema.total_samples else schema.total_samples

            debug_print('_write: schema.total_samples', schema.total_samples, 'sample_stop', sample_stop)

            if audio_data.shape[0] < schema.total_samples:
                data_pad = np.zeros((schema.total_samples,), dtype=np_dtype)
                data_pad[sample_start:sample_stop] = audio_data
                audio_data = data_pad
            elif audio_data.shape[0] > schema.total_samples:
                audio_data = audio_data[:sample_stop]

            # write signal's audio_data to storage
            debug_print('_write: write signals audio_data to storage', audio_data.shape, np.count_nonzero(audio_data))
            track_arr[signal_idx] = audio_data

            # rewrite track_arr to storage
            self._wstore[path] = track_arr

        finally:
            # Drop our local reference so it can be freed while we move on
            del track_arr
            self._wpaths.remove(path)
        import gc
        gc.collect()

    def read(self, collection: str, engine: str, obj_idx: int, track_name: str, signal_idx: int, absolute: bool = False, chunk_start: int = None, chunk_stop: int = None, chunk_stride: int = None) -> np.ndarray:
        """
        Read a signal
        Engine must read chunked or full audio data
        Reader must read sliced, chunked or full absolute audio data
        """
        schema = self.get_schema(collection, engine)

        track_path = f"/{collection}/{engine}/{obj_idx}/{track_name}"
        track_arr = self._wstore[track_path]
#        audio_data = track_arr[signal_idx]

        if not absolute:
            chunk_start = 0 if chunk_start is None else max(0, chunk_start)
            chunk_stop = schema.total_samples if chunk_stop is None else min(schema.total_samples, chunk_stop)
            debug_print('chunk_start', chunk_start, 'chunk_stop', chunk_stop, 'chunk_stop - chunk_start', chunk_stop - chunk_start)
            audio_data = track_arr[signal_idx, chunk_start:chunk_stop] if track_arr[signal_idx].shape[0] == (chunk_stop - chunk_start) else np.zeros((chunk_stop - chunk_start,), dtype=np.float32)
#            chunk_stop = track_arr.shape[1] if chunk_stop is None else min(track_arr.shape[1], chunk_stop)
#            audio_data = track_arr[signal_idx, chunk_start:chunk_stop]  ########### se shape è 0 ritorna shape(1,0)
#            audio_data = audio_data.reshape(1,-1) if audio_data.shape[0] == (chunk_stop - chunk_start) else np.zeros((1,chunk_stop - chunk_start), dtype=np.float32)
            return audio_data.reshape(1,-1)
        if absolute:
            track_meta = self.get_meta(path=track_path, signal_idx=signal_idx)
            abs_data_length = track_meta.absolute_sample_idx + schema.total_samples

            samples_slice = None if chunk_stride is None else slice(chunk_start, chunk_stop, chunk_stride)
            chunk_start = 0 if chunk_start is None else chunk_start
            chunk_stop = abs_data_length if chunk_stop is None else min(abs_data_length, chunk_stop)
            if chunk_stop is not None and chunk_stop <= track_meta.absolute_sample_idx and 0 <= chunk_start < track_meta.absolute_sample_idx:
                zeros_data_length = chunk_stop - chunk_start if chunk_stride is None else len(range(*samples_slice.indices(track_arr.shape[1])))
                return np.zeros((1,zeros_data_length), dtype=np.float32)

            data_start = 0 if chunk_start < track_meta.absolute_sample_idx else chunk_start - track_meta.absolute_sample_idx
            abs_start = chunk_start if chunk_start > track_meta.absolute_sample_idx else track_meta.absolute_sample_idx

#            data_stop = chunk_stop - track_meta.absolute_sample_idx if track_meta.absolute_sample_idx < chunk_stop < abs_data_length else track_arr.shape[1]
            data_stop = chunk_stop - track_meta.absolute_sample_idx if track_meta.absolute_sample_idx < chunk_stop < abs_data_length else schema.total_samples
            abs_stop = abs_start + (data_stop - data_start)

            debug_print('schema.total_samples', schema.total_samples, 'abs_data_length', abs_data_length, 'chunk_start', chunk_start, 'chunk_stop', chunk_stop, 'abs_start', abs_start, 'abs_stop', abs_stop, 'data_start', data_start, 'data_stop', data_stop, 'track_arr[signal_idx].shape[0]', track_arr[signal_idx].shape[0])
 
            rel_abs_length = chunk_stop - chunk_start if chunk_stride is None else len(range(*samples_slice.indices(track_arr.shape[1])))

            rel_abs_start = abs_start - chunk_start if chunk_stride is None else 0
            rel_abs_stop = abs_stop - abs_start if chunk_stride is None else len(range(*samples_slice.indices(track_arr.shape[1])))

            abs_audio_data = np.zeros((rel_abs_length), dtype=np.float32)
            if chunk_stride is None:
                abs_audio_data[rel_abs_start:rel_abs_stop] = track_arr[signal_idx, data_start:data_stop] if not track_arr[signal_idx].shape[0] == 0 else np.zeros((data_stop - data_start,), dtype=np.float32)
                return abs_audio_data.reshape(1,-1)
            else:
                chunk_slice = (slice(signal_idx + 1), samples_slice)
                abs_audio_data[rel_abs_start:rel_abs_stop] = track_arr.slice(chunk_slice)
                return abs_audio_data.reshape(1,-1)

#            abs_audio_data = np.zeros((abs_data_length), dtype=np.float32)
#            abs_audio_data[abs_start:abs_stop] = track_arr[signal_idx, data_start:data_stop] if not track_arr[signal_idx].shape[0] == 0 else np.zeros((data_stop - data_start,), dtype=np.float32)
#            return abs_audio_data[chunk_start:chunk_stop].reshape(1,-1)

    def delete(self, path: str):
        """Delete a path from storage"""
        try:
            del self._wstore[path]
        except Exception as e:
            raise BackendError(f"Cannot remove {path}: {e}") from e

        # remove path from cached paths
        try:
            self._wpaths.remove(path)
        except:
            pass

    def get_child(self, paths: List[str] = ['/']) -> List[str]:
        for path in paths:
            childs = self._wstore.get_descendants(path)
            valid_childs = []
            for child in childs:
                if len(child.strip('/').split('/')) >= 4:
                    track_path = "/" + "/".join(child.strip('/').split('/')[0:4])
                    track_arr = self._wstore[track_path]
                    audio_data_type = track_arr.attrs['track']

#                    if len(child.strip('/').split('/')) > 3:
#                        signal_name = child.strip('/').split('/')[4:][0]
#                        signal_idx = audio_data_type.child_names.index(signal_name)
#                        if signal_idx is None:
#                            if str(signal_name).isdigit():
#                                signal_idx = int(signal_name)
#                        if signal_idx is not None:
#                            audio_data_type = track_arr.attrs['signals'][signal_idx]
                else:
                    audio_data_type = self._wstore[child].attrs['metadata']
                if not audio_data_type['default_behavior'] == "none":
                    valid_childs.append(child)
#                if len(valid_childs) > 0:
#                    valid_childs += self.get_child(valid_childs)
        return valid_childs

    def list(self, path: str = '/') -> List[str]:
        path_parts = path.strip('/').split('/')
#        if len(path_parts) >= 4:
#            track_path = "/" + "/".join(path_parts[0:4]) if path_parts else "/"
#            track_arr = self._wstore[track_path]
        if len(path_parts) >= 4:
            meta = self.get_meta(path=path)
            if len(meta.child_indices) > 0:
                childs_path = []
                for child_idx in meta.child_indices:
                    if len(path_parts) > 4:
                        childs_path += ([] if path_parts[4] == child_idx or path_parts[4] == meta.child_names[child_idx] else [f"{'/'.join(path_parts[0:4])}/{child_idx}"])
                    else:
                        childs_path += [f'{path}/{child_idx}']
                return childs_path
            return
#        elif len(path_parts) > 4:
#            meta = self.get_meta(path=path)
#            if len(meta.child_names) > 0:
#                for child_name in child_names:
#                    return f'{path}/{child_name}'
#            return
        return self._wstore.get_children(path)

    def list_paged(self, path: str = '/', offset: int = 0, limit: int = 100) -> Tuple[List[str], bool]:
        """
        Paginated immediate children of ``path``.

        Mirrors :py:meth:`list` but returns only the [offset, offset+limit)
        slice and a ``has_more`` flag.  For track/signal nodes the child list
        is already stored as a flat ``attrs`` list, so this is O(limit)
        in the number of children we return.
        """
        if offset < 0:
            raise BackendError(f"list_paged: offset must be >= 0, got {offset}")
        if limit < 0:
            raise BackendError(f"list_paged: limit must be >= 0, got {limit}")

        path_parts = path.strip('/').split('/') if path.strip('/') else []
        n_parts = len(path_parts)

        # Track node: children are the signal names in attrs['track'].
        if n_parts >= 4:
            track_path = "/" + "/".join(path_parts[0:4])
            try:
                track_arr = self._wstore[track_path]
            except Exception as e:
                raise BackendError(f"list_paged: cannot open {track_path}: {e}") from e

            if n_parts == 4:
                children = list(track_arr.attrs['track'].get('child_names', []))
            elif n_parts > 4 and path_parts[4] in track_arr.attrs['track'].get('child_names', []):
                sig_idx = track_arr.attrs['track']['child_names'].index(path_parts[4])
                try:
                    sig_meta = track_arr.attrs['signals'][sig_idx]
                except (IndexError, KeyError):
                    return ([], False)
                children = list(sig_meta.get('child_names', []))
            else:
                return ([], False)

            total = len(children)
            page = children[offset:offset + limit]
            return (page, (offset + limit) < total)

        # Collection / engine / object node: immediate children live in the
        # TreeStore hierarchy.  ``get_children`` returns immediate children
        # (not descendants), so this remains O(immediate children).
        try:
            children = self._wstore.get_children(path or "/")
        except Exception as e:
            raise BackendError(f"list_paged: cannot list {path!r}: {e}") from e

        # get_children returns full paths; normalize to bare names.
        names = [c.rstrip("/").rsplit("/", 1)[-1] for c in children]
        total = len(names)
        page = names[offset:offset + limit]
        return (page, (offset + limit) < total)

    def get_meta(self, path: str = '/', signal_name: str = None, signal_idx: int = None) -> AudioDataType | AudioSchema:
        # Normalize: strip trailing slash unless it's the root
        if len(path) == 1 and path.endswith('/'):
            schemas = []
            for schema in self._wstore.attrs['metadata']:
                schemas += [AudioSchema.from_dict(schema)]
            return (schemas)

        if len(path) > 1 and path.endswith('/'):
            path = path.rstrip('/')

        path_parts = path.strip('/').split('/')

        if len(path_parts) >= 4:
            track_arr = self._wstore[f"{'/'.join(path_parts[0:4])}"]
            if len(path_parts) == 4:
                return AudioDataType.from_dict(track_arr.attrs['track'])
            if len(path_parts) > 4:
                signal_args = signal_name if signal_name is not None else signal_idx
                debug_print('signal_args', signal_args, 'signal_name', signal_name, 'signal_idx', signal_idx)
                signal_args = signal_args if signal_args is not None else path_parts[4]
                debug_print('signal_args', signal_args, 'path_parts[4]', path_parts[4])
                if signal_args in track_arr.attrs['track']['child_names']:
                    signal_idx = track_arr.attrs['track']['child_indices'][track_arr.attrs['track']['child_names'].index(signal_args)]
                    debug_print('signal_args in child_names', 'signal_idx', signal_idx)
                elif signal_args in track_arr.attrs['track']['child_indices']:
                    signal_idx = signal_args
                    debug_print('signal_args in child_indices', 'signal_idx', signal_idx)
                else:
                    return
                return AudioDataType.from_dict(track_arr.attrs['signals'][signal_idx])
        return AudioDataType.from_dict(self._wstore[path].attrs['metadata'])

    def get_schema(self, collection: str, engine: str) -> AudioSchema:
        for schema in self._wstore.attrs['metadata']:
            if schema['collection'] == collection and schema['engine'] == engine:
                return AudioSchema.from_dict(schema)

    def del_schema(self, collection: str, engine: str = None) -> bool:
        new_registry = []
        try:
            for schema in self._wstore.attrs['metadata']:
                if engine is None and not schema['collection'] == collection:
                    new_registry += [schema]
                elif engine is not None and not (schema['collection'] == collection and schema['engine'] == engine):
                    new_registry += [schema]
            self._wstore.attrs['metadata'] = new_registry
            return True
        except Exception as e:
            raise BackendError(f"Schema not deleted", e)
            return False

    def set_chains(self, collection: str, engine: str, obj_idx: int, track_name: str, chains: Optional[Dict[str, Any]], signal_names: Optional[List[str]] = None) -> int:
        """
        Attach or clear `chains` on a track's signals (or the track itself
        if there are no signals).

        Returns the number of AudioDataType nodes updated.
        """
        path = f"/{collection}/{engine}/{obj_idx}/{track_name}"
        if path not in self._wstore:
            raise BackendError(f"Node {path} not materialized")

        try:
            track_arr = self._wstore[path]
        except Exception as e:
            raise BackendError(f"Cannot open {path}: {e}") from e

        updated = 0

        # Track-level metadata
        track_meta = AudioDataType.from_dict(track_arr.attrs['track'])

        # Signal-level metadata
        signals_meta_raw = track_arr.attrs['signals']

        if not signals_meta_raw:
            # No signals: apply to the track node itself.
            track_meta.chains = chains
            track_arr.attrs['track'] = track_meta.to_dict()
            self._wstore[path] = track_arr
            return 1

        # Signals: apply per-signal (or all)
        allowed = set(signal_names) if signal_names is not None else None
        for i, sig_raw in enumerate(signals_meta_raw):
            sig_dt = AudioDataType.from_dict(sig_raw)
            if allowed is None or sig_dt.name in allowed:
                sig_dt.chains = chains
                signals_meta_raw[i] = sig_dt.to_dict()
                updated += 1

#        # Also mirror onto the track node for traversal-time discovery.
#        track_meta.chains = chains
        track_arr.attrs['track'] = track_meta.to_dict()
        track_arr.attrs['signals'] = signals_meta_raw

        self._wstore[path] = track_arr
        return updated

    def set_signal_start_sample(self, collection: str, engine: str, obj_idx: int, track_name: str, signal_idx: int, absolute_sample_idx: int) -> bool:
        """
        Update one signal's ``absolute_sample_idx`` in-place.

        Signal metadata lives in ``track_arr.attrs['signals']`` — a plain
        list of dicts — so this is a shallow mutation of one element
        followed by a track-node writeback.
        """
        path = f"/{collection}/{engine}/{obj_idx}/{track_name}"
        if path not in self._wstore:
            raise BackendError(f"Node {path} not materialized")

        try:
            track_arr = self._wstore[path]
            signals_meta = track_arr.attrs["signals"]
            if signal_idx < 0 or signal_idx >= len(signals_meta):
                raise BackendError(f"signal_idx {signal_idx} out of range for {path} {len(signals_meta)} signals)")

            sig = AudioDataType.from_dict(signals_meta[signal_idx])
            sig.absolute_sample_idx = int(absolute_sample_idx)
            signals_meta[signal_idx] = sig.to_dict()

            track_arr.attrs["signals"] = signals_meta
            self._wstore[path] = track_arr
            return True
        except BackendError:
            raise
        except Exception as e:
            raise BackendError(f"set_signal_start_sample failed: {e}") from e
