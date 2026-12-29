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
import blosc2
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Iterable

from pbrAudioCommon import EntityManager
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix

from ..lib.schema import AudioSchema
from ..lib.audio_data_type import AudioDataType, DataTypeKind, DefaultBehavior
from ..lib.blosc2_backend import Blosc2Backend
from ..lib.zarr_backend import ZarrBackend

from ..utils.errors import StorageError

from ..timeline import TimelineIndex

from ..dag.dag_builder import DagBuilder
from ..dag.dag_evaluator import DagEvaluator, Props

_BACKENDS: Dict[str, Type[Any]] = {
    "blosc2": Blosc2Backend,
    "zarr": ZarrBackend,
}

@dataclass
class StorageEngine:
    """
    Backend-agnostic front-end for pbrAudioStorage.

    Parameters
    ----------
    entity_manager : EntityManager
        Used to read SystemConfig at init.
    backend : str
        A registered backend name ("blosc2", "zarr", ...).
    urlpath : str, optional
        Storage file/dir. Defaults to ``<cache_path>/storage``.
    """
    entity_manager: Any
    backend: Any = "blosc2"
    urlpath: Optional[str] = None

    # runtime
    _backend: Optional[Any] = field(default=None, init=False)

    def __post_init__(self):
        config = self.entity_manager.get('config')

        set_debug(config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        # Determine total samples
        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sample_rate = config.system.sample_rate
        sfps = ( fps / fps_base ) * subframes # subframes per seconds
        self.total_samples = int(config.system.total_frames * sample_rate / sfps)

        if config.storage.audio_storage.blosc2_codec == "LZ4":
            cparams = blosc2.CParams(codec=blosc2.Codec.LZ4, clevel=config.storage.audio_storage.blosc2_clevel, typesize=np.dtype(np.dtype).itemsize, nthreads=config.storage.audio_storage.blosc2_cparams_threads)
        dparams = blosc2.DParams(nthreads=config.storage.audio_storage.blosc2_dparams_threads)

        # resolve url
        if self.urlpath is None:
            self.urlpath = config.storage.audio_storage.root_path or f"{config.system.cache_path}/storage"
            self.backend = config.storage.audio_storage.backend

        # collection label
        self.collection = config.system.collection

        # instantiate backend
        cls = _BACKENDS[self.backend]
        if cls is None:
            raise StorageError(f"unknown backend {self.backend!r}; known: {sorted(_BACKENDS)}")
        self._backend = cls(urlpath=self.urlpath, cparams=cparams, dparams=dparams, debug=config.system.debug)

    def register(self, collection: str, objs_type: str, engine: str, track_group: str, track_names: Sequence[str], signal_type: str, default_behaviors: Dict[str, str], default_kinds: Dict[str, str], absolute_sample_idx: int = 0, total_samples: int = None, sample_rate: int = None, bit_depth: int = None, subtype: str = None, metadata: Optional[Dict[str, Any]] = None):
        """
        Register an audio data schema.

        Called by engine's _register_storage_schema method.
        Physically pre-allocate NDArrays and write AudioDataType for every schema's objects type.
        """
        config = self.entity_manager.get('config')

        # Determine total samples
        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sample_rate = int(sample_rate or config.system.sample_rate)
        bit_depth = int(bit_depth or config.system.bit_depth)
        subtype = subtype or 'FLOAT' if signal_type == 'float32' else 'DOUBLE'
        sfps = ( fps / fps_base ) * subframes # subframes per seconds
        total_samples = total_samples or self.total_samples
        metadata = dict(metadata or {})

        # validate default_behaviors
        behaviors = {}
        for entity, behavior in default_behaviors.items():
            behaviors[entity] = DefaultBehavior(behavior).value

        # validate default_kinds
        kinds = {}
        for entity, kind in default_kinds.items():
            kinds[entity] = DataTypeKind(kind).value

        schema = AudioSchema(
            collection=collection,
            objs_type=objs_type,
            engine=engine,
            track_group=track_group,
            track_names=track_names,
            signal_type=signal_type,
            total_samples=total_samples,
            absolute_sample_idx=absolute_sample_idx,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            subtype=subtype,
            metadata=metadata,
            default_behaviors=behaviors,
            default_kinds=kinds
        )

        # validate schema
        schema.validate()
        schema.validate_chain()
        need_materialize = self._backend.register(schema=schema)

        # Materialize schema
        if need_materialize:
            objs = getattr(config, schema.objs_type)
            for obj in objs:
                if not (schema.objs_type == 'sources' and obj.type in ['OBJECT', 'FRACTURE', 'PARTICLES']):
                    self._backend.materialize(collection=collection, engine=engine, obj_idx=obj.idx, obj_name=obj.name, obj_hash=obj.hash)

    def delete(self, path: str):
        """Delete a path from backend"""
        if not path.startswith('/'):
            raise StorageError(f"Path must start with '/': {path}")

        if len(path) > 1 and path.endswith('/'):
            path = path.rstrip('/')

        # delete path from backend
        try:
            self._backend.delete(path)
        except Exception as e:
            raise StorageError(f"Cannot remove {path}: {e}") from e


    def write(self, collection: str, engine: str, obj_idx: int, track_name: str, audio_data: np.ndarray, sample_start: int = 0, sample_stop: int = None, signal_name: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Write signal to the backend offloading the caller class. The caller class call write with:
        from concurrent.futures import ThreadPoolExecutor
        _executor = ThreadPoolExecutor(max_workers=config.system.physical_core)
        _futures = []  # keep refs so tasks aren't GC'd
        fut = _executor.submit(storage_engine.write(collection, engine, obj_idx, track_name, audio_data, signal_name, sample_start, sample_stop, metadata))
        _futures.append(fut)
        _futures = [f for f in self._futures if not f.done()]
        _executor.shutdown(wait=True)
        """
        self._backend.write(collection=collection, engine=engine, obj_idx=obj_idx, track_name=track_name, audio_data=audio_data, sample_start=sample_start, sample_stop=sample_stop, signal_name=signal_name, metadata=metadata)

    def read(self, collection: Optional[str], engine: Optional[str] = None, obj_idx: Optional[int] = None, track_name: Optional[str] = None, signal_name: Optional[str] = None, absolute: bool = False, chunk_start: int = None, chunk_stop: int = None, chunk_stride: int = None, unprocessed: bool = False) -> np.ndarray:
        """
        Read audio data from the backend

        Traverse the tree and use the DAG to evaluate the AudioDataType to process the raw float32 arrays from the signals.
        If ``unprocessed`` is True, returns raw float32 arrays evaluating the only the AudioDataType.default_behavior, without the signal processing chains.
        """
        if collection is not None and engine is not None and obj_idx is not None and track_name is not None and signal_name is not None:
            return self._traverse_signal(collection=collection, engine=engine, obj_idx=obj_idx, track_name=track_name, signal_name=child_name, absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)
        elif collection is not None and engine is not None and obj_idx is not None and track_name is not None and signal_name is None:
            return self._traverse_track(collection=collection, engine=engine, obj_idx=obj_idx, track_name=track_name, absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)
        elif collection is not None and engine is not None and obj_idx is not None and track_name is None and signal_name is None:
            return self._traverse_object(collection=collection, engine=engine, obj_idx=obj_idx, absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)
        elif collection is not None and engine is not None and obj_idx is None and track_name is None and signal_name is None:
            return self._traverse_engine(collection=collection, engine=engine, absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)
        elif collection is not None and engine is None and obj_idx is None and track_name is None and signal_name is None:
            return self._traverse_collection(collection=collection, absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)
        elif collection is None and engine is None and obj_idx is None and track_name is None and signal_name is None:
            return self._traverse_scene(absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)

    def _process_audio(self, audio_data: np.ndarray, audio_meta: AudioDataType, unprocessed: bool):
        audio_data = self._apply_behavior(audio_data, audio_meta) if audio_data is not None else None
        if audio_data is not None:
            props = self._get_props(audio_meta)
            audio_data = self._apply_chain(audio_data, audio_meta, props) if not unprocessed else audio_data
            audio_data = self._apply_kinds(audio_data, audio_meta)
        return audio_data

    def _align_parts_shape(self, parts: List[np.ndarray]) -> List[np.ndarray]:
        parts_shape = max(part.shape[1] for part in parts)
        for idx in range(len(parts)):
            if not parts[idx].shape[1] == parts_shape:
                part_zero = np.zeros((parts[idx].shape[0],parts_shape), dtype=np.float32)
                part_zero[:,0:parts[idx].shape[1]] = parts[idx]
                parts[idx] = part_zero
        return parts

    def _traverse_signal(self, collection: str, engine: str, obj_idx: int, track_name: str, signal_name: str, absolute: bool, chunk_start: Optional[int], chunk_stop: Optional[int], chunk_stride: Optional[int], unprocessed: bool) -> np.ndarray:
        audio_meta = self._backend.get_meta(path=f"/{collection}/{engine}/{obj_idx}/{track_name}", signal_name=signal_name)
#        signal_idx = audio_meta.id
        signal_idx = audio_meta.child_indices[audio_meta.child_names.index(signal_name)]
        debug_print('_traverse_signal signal_idx', signal_idx, 'signal_name', signal_name)
        audio_data = self._backend.read(collection=collection, engine=engine, obj_idx=obj_idx, track_name=track_name, signal_idx=signal_idx, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, absolute=absolute)
        parts = [audio_data]

        # check for signal childs
        if len(audio_meta.child_names) > 0:
            for child_idx in audio_meta.child_indices:
                child_data = self._backend.read(collection=collection, engine=engine, obj_idx=obj_idx, track_name=track_name, signal_idx=child_idx, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, absolute=absolute)
#                audio_data = np.append(audio_data, child_data, axis=0)
                parts.append(child_data)
        if parts:
            # align parts shape
            parts = self._align_parts_shape(parts)
            audio_data = np.concatenate(parts, axis=0)
            parts = None
        audio_data = self._process_audio(audio_data, audio_meta, unprocessed)
        return audio_data

    def _traverse_track(self, collection: str, engine: str, obj_idx: int, track_name: str, absolute: bool, chunk_start: Optional[int], chunk_stop: Optional[int], chunk_stride: Optional[int], unprocessed: bool) -> np.ndarray:
        audio_meta = self._backend.get_meta(path=f"/{collection}/{engine}/{obj_idx}/{track_name}")
        debug_print('_traverse_track audio_meta', audio_meta)
        parts = []

        # check for track childs
        if len(audio_meta.child_names) > 0:
            for child_name in audio_meta.child_names:
                child_data = self._traverse_signal(collection=collection, engine=engine, obj_idx=obj_idx, track_name=track_name, signal_name=child_name, absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)
                parts.append(child_data)
        if parts:
            # align parts shape
            parts = self._align_parts_shape(parts)
            audio_data = np.concatenate(parts, axis=0)
            parts = None
        else:
            if chunk_stop is not None:
                chunk_start = 0 if chunk_start is None else chunk_start
                audio_data_lenght = chunk_stop - chunk_start
            else:
                audio_data_lenght = self.total_samples + audio_meta.absolute_sample_idx if absolute else self.total_samples
            audio_data = np.zeros((1, audio_data_lenght), dtype=np.float32)
#                if 'audio_data' in locals():
#                    audio_data = np.append(audio_data, child_data, axis=0)
#                else:
#                    audio_data = child_data
#        if not 'audio_data' in locals():
#            audio_data = np.zeros((1,self.total_samples), dtype=np.float32)

        audio_data = self._process_audio(audio_data, audio_meta, unprocessed)
        return audio_data

    def _traverse_object(self, collection: str, engine: str, obj_idx: int, absolute: bool, chunk_start: Optional[int], chunk_stop: Optional[int], chunk_stride: Optional[int], unprocessed: bool) -> np.ndarray:
        audio_meta = self._backend.get_meta(path=f"/{collection}/{engine}/{obj_idx}")
        parts = []

        # check for object childs
        if len(audio_meta.child_names) > 0:
            for child_name in audio_meta.child_names:
                child_data = self._traverse_track(collection=collection, engine=engine, obj_idx=obj_idx, track_name=child_name, absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)
                parts.append(child_data)
        if parts:
            # align parts shape
            parts = self._align_parts_shape(parts)
            audio_data = np.concatenate(parts, axis=0)
            parts = None
        else:
            if chunk_stop is not None:
                chunk_start = 0 if chunk_start is None else chunk_start
                audio_data_lenght = chunk_stop - chunk_start
            else:
                audio_data_lenght = self.total_samples + audio_meta.absolute_sample_idx if absolute else self.total_samples
            audio_data = np.zeros((1, audio_data_lenght), dtype=np.float32)
#                if 'audio_data' in locals():
#                    audio_data = np.append(audio_data, child_data, axis=0)
#                else:
#                    audio_data = child_data
#        if not 'audio_data' in locals():
#            audio_data = np.zeros((1,self.total_samples), dtype=np.float32)

        audio_data = self._process_audio(audio_data, audio_meta, unprocessed)
        return audio_data

    def _traverse_engine(self, collection: str, engine: str, absolute: bool, chunk_start: Optional[int], chunk_stop: Optional[int], chunk_stride: Optional[int], unprocessed: bool) -> np.ndarray:
        audio_meta = self._backend.get_meta(path=f"/{collection}/{engine}")
        parts = []

        # check for engine childs
        if len(audio_meta.child_names) > 0:
            for child_index in audio_meta.child_indices:
                child_data = self._traverse_object(collection=collection, engine=engine, obj_idx=child_index, absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)
                parts.append(child_data)
        if parts:
            # align parts shape
            parts = self._align_parts_shape(parts)
            audio_data = np.concatenate(parts, axis=0)
            parts = None
        else:
            if chunk_stop is not None:
                chunk_start = 0 if chunk_start is None else chunk_start
                audio_data_lenght = chunk_stop - chunk_start
            else:
                audio_data_lenght = self.total_samples + audio_meta.absolute_sample_idx if absolute else self.total_samples
            audio_data = np.zeros((1, audio_data_lenght), dtype=np.float32)
#                if 'audio_data' in locals():
#                    audio_data = np.append(audio_data, child_data, axis=0)
#                else:
#                    audio_data = child_data
#        if not 'audio_data' in locals():
#            audio_data = np.zeros((1,self.total_samples), dtype=np.float32)

        audio_data = self._process_audio(audio_data, audio_meta, unprocessed)
        return audio_data

    def _traverse_collection(self, collection: str, absolute: bool, chunk_start: Optional[int], chunk_stop: Optional[int], chunk_stride: Optional[int], unprocessed: bool) -> np.ndarray:
        audio_meta = self._backend.get_meta(path=f"/{collection}")
        parts = []

        # check for collection childs
        if len(audio_meta.child_names) > 0:
            for child_name in audio_meta.child_names:
                child_data = self._traverse_engine(collection=collection, engine=child_name, absolute=absolute, chunk_start=chunk_start, chunk_stop=chunk_stop, chunk_stride=chunk_stride, unprocessed=unprocessed)
                parts.append(child_data)
        if parts:
            # align parts shape
            parts = self._align_parts_shape(parts)
            audio_data = np.concatenate(parts, axis=0)
            parts = None
        else:
            if chunk_stop is not None:
                chunk_start = 0 if chunk_start is None else chunk_start
                audio_data_lenght = chunk_stop - chunk_start
            else:
                audio_data_lenght = self.total_samples + audio_meta.absolute_sample_idx if absolute else self.total_samples
            audio_data = np.zeros((1, audio_data_lenght), dtype=np.float32)
#                if 'audio_data' in locals():
#                    audio_data = np.append(audio_data, child_data, axis=0)
#                else:
#                    audio_data = child_data
#        if not 'audio_data' in locals():
#            audio_data = np.zeros((1,self.total_samples), dtype=np.float32)

        audio_data = self._process_audio(audio_data, audio_meta, unprocessed)
        return audio_data

    def _traverse_scene(self, absolute: bool, chunk_start: Optional[int], chunk_stop: Optional[int], chunk_stride: Optional[int], unprocessed: bool) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
        # to be used for acoustic render
        scene = {}
        collection_paths = self._backend.list(path="/")
        for collection in collection_paths:
            collection_meta = self._backend.get_meta(path=f"/{collection}")
            if len(collection_meta.child_names) > 0:
                scene[collection] = {}
                for engine in collection_meta.child_names:
                    engine_meta = self._backend.get_meta(path=f"/{collection}/{engine}")
                    if len(engine_meta.child_names) > 0:
                        scene[collection][engine] = {}
                        for obj_idx in engine_meta.child_indices:
                            obj_meta = self._backend.get_meta(path=f"/{collection}/{engine}/{obj_idx}")
                            if len(obj_meta.child_names) > 0:
                                scene[collection][engine][obj_idx] = {}
                                for track_name in obj_meta.child_names:
                                    scene[collection][engine][obj_idx] = {track_name: self._traverse_track(collection, engine, obj_idx, track_name, absolute, chunk_start, chunk_stop, chunk_stride, unprocessed)}
#            if parts:
#                audio_data = np.concatenate(parts, axis=0)
#                parts = None
#            else:
#                if chunk_stop is not None:
#                    chunk_start = 0 if chunk_start is None else chunk_start
#                    audio_data_lenght = chunk_stop - chunk_start
#                else:
#                    audio_data_lenght = self.total_samples + audio_meta.absolute_sample_idx if absolute else self.total_samples
#                audio_data = np.zeros((1, audio_data_lenght), dtype=np.float32)
#                if 'audio_data' in locals():
#                    audio_data = np.append(audio_data, child_data, axis=0)
#                else:
#                    audio_data = child_data
#        if not 'audio_data' in locals():
#            audio_data = np.zeros((1,self.total_samples), dtype=np.float32)
#
#        audio_data = self._process_audio(audio_data, audio_meta, unprocessed)
#        return audio_data

    def _apply_behavior(self, audio_data: np.ndarray, audio_meta: AudioDataType):
        if audio_meta.default_behavior == DefaultBehavior.NONE.value:
            return
        elif audio_meta.default_behavior == DefaultBehavior.SINGLE.value:
            return audio_data[0].copy().reshape(1,-1)
        elif audio_meta.default_behavior == DefaultBehavior.MERGE.value:
            return np.sum(audio_data, axis=0).reshape(1,-1)
        elif audio_meta.default_behavior == DefaultBehavior.MULTI.value:
            return audio_data

    def _apply_kinds(self, audio_data: np.ndarray, audio_meta: AudioDataType):
        if audio_meta.data_type == DataTypeKind.MONO.value:
           if audio_data.shape[0] == 1:
               return audio_data
           else:
               return np.sum(audio_data, axis=0).reshape(1,-1) if audio_data.shape[0] == self.total_samples else audio_data # fallback to merge behavior
        elif audio_meta.data_type == DataTypeKind.MULTI_TRACK.value:
           return audio_data
        elif audio_meta.data_type == DataTypeKind.CUSTOM.value:
           # custom encoder stub - fallback to MULTI_TRACK
           # encoder = audio_meta.metadata['kind_encoder']
           return audio_data
        elif audio_meta.data_type == DataTypeKind.SURROUND.value:
           # surround encoder stub - fallback to MULTI_TRACK
           # encoder = audio_meta.metadata['kind_encoder']
           return audio_data
        elif audio_meta.data_type == DataTypeKind.AMBISONIC.value:
           # ambisonic encoder stub - fallback to MULTI_TRACK
           # encoder = audio_meta.metadata['kind_encoder']
           return audio_data
        return audio_data

#    def _traverse_child(self, paths: List[str], audio_meta: Dict[str, Dict[str, Any]], unprocessed: bool = False):
#        # read signals -> chain the signal -> apply behavior -> apply kind
#        datas = {}
#        for path in paths:
#            path_parts = path.strip('/').split('/')
#            _collection, _engine, _obj_idx, _track_name, _signal_idx = path_parts
#            audio_data = self._backend.read(collection=_collection, engine=_engine, obj_idx=_obj_idx, track_name=_track_name, signal_idx=_signal_idx, absolute=absolute)
#            props = self._get_props(audio_meta[path])
#            datas[path] = self._apply_chain(audio_meta[path], audio_data, props) if not unprocessed else audio_data
#
#            father_path = [f"{_collection}/{_engine}/{_obj_idx}/{_track_name}"]
#            main_path = audio_meta.keys()[0]
#            audio_data = {main_path: self._apply_behavior(father_path, datas, audio_meta)}
#            audio_data = self._apply_kinds(audio_data, audio_meta)
#        return audio_data[main_path]

#    def _traverse(self, paths: List[str], audio_datas: Dict[str, np.ndarray], audio_meta: Dict[str, Dict[str, Any]], unprocessed: bool = False):
#        datas = {}
#        for path in paths:
#            data = self._apply_behavior(path, audio_datas, audio_meta)
#            props = self._get_props(audio_meta[path])
#            datas[path] = self._apply_chain(audio_meta[path], data, props) if not unprocessed else data
#        datas = self._apply_kinds(datas, audio_meta)
#        return datas

#    def _apply_behavior(self, path: str, audio_datas: Dict[str, np.ndarray], audio_meta: Dict[str, Dict[str, Any]]):
#        datas = np.zeros((self.total_samples), dtype=np.float32)
#        multi = False
#        for child_path in audio_datas.keys():
#            if path in child_path:
#                if audio_meta[child_path].default_behavior == DefaultBehavior.NONE.value:
#                    continue
#                elif audio_meta[child_path].default_behavior == DefaultBehavior.SINGLE.value:
#                    datas = audio_datas[child_path]
#                    return datas
#                elif audio_meta[child_path].default_behavior == DefaultBehavior.MERGE.value:
#                    datas += audio_datas[child_path]
#                elif audio_meta[child_path].default_behavior == DefaultBehavior.MULTI.value:
#                    if not multi:
#                        datas += audio_datas[child_path]
#                        multi = True
#                    else:
#                        datas = np.stack((datas, audio_datas[child_path]), axis=0)
#        return datas

#    def _apply_kinds(self, audio_datas: Dict[str, np.ndarray], audio_meta: Dict[str, Dict[str, Any]]):
#        datas = {}
#        for path in audio_datas.keys():
#            if audio_meta[path].data_type == DataTypeKind.MONO.value:
#               if audio_datas[path].shape[0] == self.total_samples or audio_datas[path].shape[0] == 1 and audio_datas[path].ndim > 1:
#                   datas[path] = audio_datas[path].reshape(1,-1) if audio_datas[path].shape[0] == self.total_samples else audio_datas[path]
#               else:
#                   datas[path] = np.sum(audio_datas[path], axis=0).reshape(1,-1) # fallback to merge behavior
#            elif audio_meta[path].data_type == DataTypeKind.MULTI.value:
#               datas[path] = audio_datas[path]
#            elif audio_meta[path].data_type == DataTypeKind.CUSTOM.value:
#               # custom encoder stub - fallback to MULTI
#               # encoder = audio_meta[path].metadata[kind_encoder]
#               datas[path] = audio_datas[path]
#            elif audio_meta[path].data_type == DataTypeKind.SURROUND.value:
#               # surround encoder stub - fallback to MULTI
#               # encoder = audio_meta[path].metadata[kind_encoder]
#               datas[path] = audio_datas[path]
#            elif audio_meta[path].data_type == DataTypeKind.AMBISONIC.value:
#               # ambisonic encoder stub - fallback to MULTI
#               # encoder = audio_meta[path].metadata[kind_encoder]
#               datas[path] = audio_datas[path]
#        return datas

    def _build_chains_for_node(self, adt: AudioDataType) -> Optional[DagBuilder]:
        """
        Return a compiled DagBuilder for an AudioDataType's chain, or None
        when the node has no chain.

        The DAG is a linear pipeline: source = input signal,
        each processor = one chain step.
        """
        if not adt.chains:
            return None

        try:
            from pbrAudioSignals import get_processor
        except ImportError:
            return None

        builder = DagBuilder()
        prev = builder.add_source("__input__", None, metadata={"role": "input"})

        for step in adt.chains.get("processors", []):
            cls = get_processor(step["type"], track_group=adt.track_group)
            proc = cls(**(step.get("params") or {}))
            prev = builder.add_processor(
                name=step["type"],
                processor=proc,
                inputs=[prev],
                metadata={"role": "processor"},
            )
        builder.compile(roots=[prev])
        return builder

    def _get_props(self, audio_meta: AudioDataType) -> Props:
        """
        Build a single `Props` object for `DagEvaluator` from `audio_meta.chains`.

        Each chain step's `props.custom` describes *what* to inject into
        `props.custom`, and *where* to to read it from. Multiple chains are merged
        into a single `Props` (key collisions are last-writer-wins, but we
        namespace by entity name so that clashes only happen if the caller
        intends it).

        Supported `custom` payload entries (per chain step):
          - {"entity": "<em_entity>", "entity_idx": <int-like>}:
                pull from EntityManager, only matching the given idx/obj_idx.
          - {"path": "<storage path>"}:
                recursively read from this same StorageEngine.
          - {"datafile": "<path>", "dtype": "<numpy dtype str>"}:
                load a raw binary file with np.fromfile.
          - {"file": "<path>"}:
                pass the path string through untouched (host reads it).
        """
        props = Props()
        chains = audio_meta.chains
        if not chains:
            return props

        # audio_meta.chains is a dict like
        #   {"op": "sequential", "processors": [...], "props": {"custom": {...}}}
        # so we take its "props" sub sub-dict (may be absent).
        custom = ((chains.get("props") or {}).get("custom")) or {}

        if not custom:
            # Legacy / alternative layout: scan each processor's own props.custom
            for step in chains.get("processors", []) or []:
                step_custom = (step.get("props") or {}).get("custom") or {}
                self._inject_custom(props, step_custom)
            return props

        self._inject_custom(props, custom)
        return props

    def _inject_custom(self, props: Props, custom: Dict[str, Any]) -> None:
        """
        Resolve a single `custom` dict and merge its values into `props.custom`.
        """
        if not custom:
            return

        # --- EntiyManager-backed sidechain (e.g. forces) -----------------
        if "entity" in custom:
            entity_name = custom["entity"]
            entity_idx  = custom.get("entity_idx", None)
            entities    = self.entity_manager.get(entity_name) or {}

            # `entities` is typically a dict {idx: obj}; pick the one whose
            # `.idx` or `.obj_idx` matches, mirroring the original code.
            resolved = None
            for _, entity in entities.items() if isinstance(entities, dict) else []:
                ent_idx = getattr(entity, "idx", None)
                ent_obj = getattr(entity, "obj_idx", None)
                if (ent_idx is not None and ent_idx == entity_idx) or \
                   (ent_obj is not None and ent_obj == entity_idx):
                    resolved = entity
                    break

            if resolved is not None:
                # Two aliases so downstream processors can pick either convention.
                props.custom[entity_name] = resolved           # e.g. custom["forces"]
                props.custom["force"] = resolved               # e.g. custom["force"]
            return

        # --- Recursive StorageEngine read ---------------------------------
        if "path" in custom:
            props.custom["data"] = self.read(custom["path"])
            return

        # --- Raw binary file ----------------------------------------------
        if "datafile" in custom:
            dtype = custom.get("dtype", "float32")
            props.custom["data"] = np.fromfile(custom["datafile"], dtype=dtype)
            return

        # --- Host-managed file path ---------------------------------------
        if "file" in custom:
            props.custom["file"] = custom["file"]
            return

        # --- ObjectConfig injection --------------------------------
        if "obj_config" in custom:
            objs_type = custom.get("objs_type", "objects")
            obj_idx = custom.get("entity_idx")
            objs = getattr(self.entity_manager.get("config"), objs_type, []) or []
            for cfg_obj in objs:
                if getattr(cfg_obj, "idx", None) == obj_idx:
                    props.custom["obj_config"] = cfg_obj
                    break
            return

        # --- Recursive sibling signal reference ------------------
        # e.g. "modal_ref" -> the "rigidbody" track of the SAME object
        if "sibling_track" in custom:
            ref_collection = custom.get("collection", self.collection)
            ref_engine = custom.get("engine", "rigidBodyEngine")
            ref_obj = custom.get("entity_idx")
            ref_track = custom["sibling_track"]
            key = custom.get("key", "modal_ref")
            try:
                props.custom[key] = self.read(collection=ref_collection, engine=ref_engine, obj_idx=ref_obj, track_name=ref_track, unprocessed=False)
            except Exception:
                pass
            return

#    def _get_props(self, audio_meta: AudioDataType) -> List[Any]:
#        props = []
#        chains = audio_meta.chains
#        if chains is None:
#            return []
#        for chain in chains:
#            if chain.props.custom and 'entity' in chain.props.custom.keys():    # read from EntityManager/KleptoEntityStore
#                entities = self.entity_manager.get(chain.props.custom['entity'])
#                for entity in entities:
#                    if (entity.idx and entity.idx == chain.props.custom['entity_idx']) or (entity.obj_idx and entity.obj_idx == chain.props.custom['entity_idx']):
#                        props.append(entity)
#            elif chain.props.custom and 'path' in chain.props.custom.keys():    # read from pbrAudioStorage
#                data = self.read(chain.props.custom['path'])
#                props.append(data)
#            elif chain.props.custom and 'datafile' in chain.props.custom.keys():    # read data from filesystem
#                datafile = np.fromfile(chain.props.custom['datafile'], dtype=chain.props.custom['dtype'])
#                props.append(datafile)
#            elif chain.props.custom and 'file' in chain.props.custom.keys():    # the pbrAudioSignals host must read a file from filesystem
#                props.append(chain.props.custom['file'])
#        return props

    def _apply_chain(self, x: np.ndarray, adt: AudioDataType, props: Props) -> np.ndarray:
        """
        Apply `adt.chains` to `x` using a linear DagBuilder + DagEvaluator.

        Any other DAG-aware processor output that lives in `props.custom`
        is not modified — this is purely non-destructive.
        """
        builder = self._build_chains_for_node(adt)
        if builder is None:
            return x

        if builder._order is None:
            builder.compile(roots=[list(builder.nodes().keys())[-1]])

        source_id = builder._order[0]
        root_id = builder._order[-1]

        x2d = x.reshape(1, -1) if x.ndim == 1 else np.ascontiguousarray(x, dtype=np.float32)
        builder.node(source_id).audio = x2d.astype(np.float32, copy=False)

        evaluator = DagEvaluator(builder, props=props)
        try:
            out = evaluator.evaluate(root_id)
        except Exception:
            return x2d   # never destroy audio on a broken chain

        if out is None:
            return x2d
        if out.ndim == 1:
            out = out.reshape(1, -1)
        return out.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------
    def open_timeline(self, collection_filter: Optional[Iterable[str]] = None, engine_filter: Optional[Iterable[str]] = None) -> "TimelineIndex":
        """
        Build (and discover) a TimelineIndex rooted at this engine's
        backend. Idempotent: a second call rebuilds from the current
        storage metadata.

        The GUI owns the returned index and mutates it; it can call
        ``index.flush()`` when ready to persist edits back.
        """
        config = self.entity_manager.get("config")

        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sfps = (fps / fps_base) * subframes
        sample_rate = int(config.system.sample_rate)
        total_frames = int(config.system.total_frames or 0)
        total_samples = int(total_frames * sample_rate / sfps) if total_frames else 0

        idx = TimelineIndex(
            storage_engine=self,
            sample_rate=sample_rate,
            sfps=sfps,
            total_samples=total_samples,
            collection_filter=collection_filter,
            engine_filter=engine_filter,
        )
        idx.discover()
        return idx


    # ------------------------------------------------------------------
    # Metadata-only helpers (used by postProcess and similar tools)
    # ------------------------------------------------------------------
    def _signal_node_exists(self, collection: str, engine: str, obj_idx: int, track_name: str) -> bool:
        """Return True if the track node is materialized in the backend."""
        path = f"/{collection}/{engine}/{obj_idx}/{track_name}"
        try:
            self._backend.get_meta(path=path)
            return True
        except Exception:
            return False

    def get_meta(self, path: str = '/', signal_name: str = None, signal_idx: int = None) -> AudioDataType | AudioSchema:
        """
        Read the AudioDataType stored on nodes.

        Wraps the backend so callers never touch `_wstore` directly.
        Raises `StorageError` if the node is missing.
        """
        try:
            return self._backend.get_meta(path=path, signal_name=signal_name, signal_idx=signal_idx)
        except Exception as e:
            raise StorageError(f"Cannot read track meta at {path}: {e}") from e

    def get_track_meta(self, collection: str, engine: str, obj_idx: int, track_name: str) -> AudioDataType:
        """
        Read the AudioDataType stored on a *track* node.

        Wraps the backend so callers never touch `_wstore` directly.
        Raises `StorageError` if the node is missing.
        """
        path = f"/{collection}/{engine}/{obj_idx}/{track_name}"
        try:
            return self._backend.get_meta(path=path)
        except Exception as e:
            raise StorageError(f"Cannot read track meta at {path}: {e}") from e

    def get_signal_meta(self, collection: str, engine: str, obj_idx: int, track_name: str, signal_name: Optional[str] = None, signal_idx: Optional[int] = None) -> AudioDataType:
        """
        Read the AudioDataType stored on a *signal* node.
        """
        path = f"/{collection}/{engine}/{obj_idx}/{track_name}"
        try:
            return self._backend.get_meta(path=path, signal_name=signal_name, signal_idx=signal_idx)
        except Exception as e:
            raise StorageError(f"Cannot read signal meta at {path} (signal_name={signal_name!r}, signal_idx={signal_idx!r}): {e}") from e

    def list(self, path: str = '/') -> List[str]:
        """
        Return immediate children of ``path``.
        Wraps the backend so callers never touch `_wstore` directly.
        Raises `StorageError` if the path is missing.
        """
        try:
            return self._backend.list(path=path)
        except Exception as e:
            raise StorageError(f"Cannot list children of path {path}: {e}") from e

    def list_paged(self, prefix: str, offset: int = 0, limit: int = 100) -> Tuple[List[str], bool]:
        """
        Return immediate child names under ``prefix``, page [offset, offset+limit),
        plus a ``has_more`` flag.

        O(limit) with respect to the *returned* page: only immediate children
        of ``prefix`` are considered, never descendants. Backends that can
        answer the page natively should override ``_backend.list_paged``;
        otherwise we fall back to slicing ``_backend.list(prefix)``.

        Parameters
        ----------
        prefix : str
            Storage path. Accepts with or without a leading ``'/'``; a trailing
            ``'/'`` is ignored (unless the path is just ``'/'``).
        offset : int
            First child index to return (>= 0).
        limit : int
            Maximum number of children to return (>= 0).

        Returns
        -------
        (names, has_more)
            ``names`` is the page of immediate child names (bare names, not
            full paths — matching ``_backend.list`` semantics). ``has_more``
            is True iff there are more children after this page.
        """
        if offset < 0:
            raise StorageError(f"list_paged: offset must be >= 0, got {offset}")
        if limit < 0:
            raise StorageError(f"list_paged: limit must be >= 0, got {limit}")

        # Normalize path: backend.list accepts both "/a/b" and "a/b".
        path = prefix or "/"
        if len(path) > 1 and path.endswith("/"):
            path = path.rstrip("/")

        backend = self._backend

        # Preferred: backend-native pagination (no full materialization).
        native = getattr(backend, "list_paged", None)
        if callable(native):
            try:
                return native(path, offset, limit)
            except TypeError:
                # Backend has a list_paged with a different signature; fall through.
                pass

        # Fallback: slice the immediate-children list.
        children = backend.list(path)
        if children is None:
            return ([], False)

        # Some backends return full paths; normalize to bare names so the
        # contract is uniform regardless of backend.
        names = [self._basename(p) for p in children]
        total = len(names)
        page = names[offset:offset + limit]
        has_more = (offset + limit) < total
        return (page, has_more)

    @staticmethod
    def _basename(path: str) -> str:
        """Strip a leading '/' and any directory part, returning the last segment."""
        p = path.rstrip("/")
        if not p:
            return ""
        return p.rsplit("/", 1)[-1]

    def list_tracks(self, collection: str, engine: str, obj_idx: int) -> List[str]:
        """
        Return list of track paths of a object.
        """
        path = f'{collection}/{engine}/{obj_idx}'
        return self._backend.list(path)

    def list_signals(self, collection: str, engine: str, obj_idx: int, track_name: str) -> List[str]:
        """
        Return the child (signal) names of a track.
        """
        track_meta = self.get_track_meta(collection, engine, obj_idx, track_name)
        return list(track_meta.child_names)

    def set_chains(self, collection: str, engine: str, obj_idx: int, track_name: str, chains: Optional[Dict[str, Any]], signal_names: Optional[Sequence[str]] = None) -> int:
        """
        Write `chains` onto a track's (and optionally its signals')
        AudioDataType metadata.

        Parameters
        ----------
        chains : dict or None
            The chain spec, or None to *clear* existing chains.
        signal_names : sequence of str, optional
            If provided, the chain is written only to those signals.
            If None, the chain is written to every signal of the track.
            If the track has no signals, the chain is written to the
            track node itself.

        Returns
        -------
        int
            Number of nodes that were modified.
        """
        path = f"/{collection}/{engine}/{obj_idx}/{track_name}"
        if not self._signal_node_exists(collection, engine, obj_idx, track_name):
            debug_print(f"set_chains: {path} not materialized - skipped")
            return 0

        # Backend-specific write; Blosc2Backend supports this natively.
        return self._backend.set_chains(collection=collection, engine=engine, obj_idx=obj_idx, track_name=track_name, chains=chains, signal_names=signal_names)

    def clear_chains(self, collection: str, engine: str, obj_idx: int, track_name: str) -> int:
        """Convenience wrapper: remove all chains from a track's signals."""
        return self.set_chains(collection=collection, engine=engine, obj_idx=obj_idx, track_name=track_name, chains=None)

    def solve_hash(self, obj_hash: str):
        # get all object path with obj_hash in meta.hash
        paths = []
        collection_paths = self._backend.list()
        for collection_path in collection_paths:
            engine_paths = self._backend.list(collection_path)
            for engine_path in engine_paths:
                obj_paths = self._backend.list(engine_path)
                for obj_path in obj_paths:
                    obj_meta = self._backend.get_meta(obj_path)
                    if obj_hash == obj_meta.hash:
                        paths += [obj_path]
        return paths
