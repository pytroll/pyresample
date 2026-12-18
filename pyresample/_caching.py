"""Various tools for caching.

These tools are rarely needed by users and are used where they make sense
throughout pyresample.

"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import warnings
from functools import update_wrapper
from glob import glob
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

import pyresample

logger = logging.getLogger(__name__)

# Namespaces and versions of resampling LUT caches end up in directory names.
_SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+")


class JSONCacheHelper:
    """Decorator class to cache results to a JSON file on-disk."""

    def __init__(
            self,
            func: Callable,
            cache_config_key: str,
            cache_version: int = 1,
    ):
        self._callable = func
        self._cache_config_key = cache_config_key
        self._cache_version = cache_version
        self._uncacheable_arg_type_names = ("",)

    @staticmethod
    def cache_clear(cache_dir: str | None = None):
        """Remove all on-disk files associated with this function.

        Intended to mimic the :func:`functools.cache` behavior.
        """
        cache_path = _get_cache_dir_from_config(cache_dir=cache_dir, cache_version="*")
        for json_file in glob(str(cache_path / "*.json")):
            os.remove(json_file)

    def __call__(self, *args):
        """Call decorated function and cache the result to JSON."""
        should_cache = pyresample.config.get(self._cache_config_key, False)
        if not should_cache:
            return self._callable(*args)

        try:
            arg_hash = _hash_args(args)
        except TypeError as err:
            warnings.warn("Cannot cache function due to unhashable argument: " + str(err),
                          stacklevel=2)
            return self._callable(*args)

        return self._run_and_cache(arg_hash, args)

    def _run_and_cache(self, arg_hash: str, args: tuple[Any]) -> Any:
        base_cache_dir = _get_cache_dir_from_config(cache_version=self._cache_version)
        json_path = base_cache_dir / f"{arg_hash}.json"
        if not json_path.is_file():
            res = self._callable(*args)
            json_path.parent.mkdir(exist_ok=True)
            with open(json_path, "w") as json_cache:
                json.dump(res, json_cache, cls=_JSONEncoderWithSlice)

        # for consistency, always load the cached result
        with open(json_path, "r") as json_cache:
            res = json.load(json_cache, object_hook=_object_hook)
        return res


def _get_cache_dir_from_config(cache_dir: str | None = None, cache_version: int | str = 1) -> Path:
    cache_dir = cache_dir or pyresample.config.get("cache_dir")
    if cache_dir is None:
        raise RuntimeError("Can't use JSON caching. No 'cache_dir' configured.")
    subdir = f"geometry_slices_v{cache_version}"
    return Path(cache_dir) / subdir


def _hash_args(args: tuple[Any]) -> str:
    from pyresample.future.geometry import AreaDefinition, SwathDefinition
    from pyresample.geometry import AreaDefinition as LegacyAreaDefinition
    from pyresample.geometry import SwathDefinition as LegacySwathDefinition

    hashable_args = []
    for arg in args:
        if isinstance(arg, (SwathDefinition, LegacySwathDefinition)):
            raise TypeError(f"Unhashable type ({type(arg)})")
        if isinstance(arg, (AreaDefinition, LegacyAreaDefinition)):
            arg = hash(arg)
        hashable_args.append(arg)
    arg_hash = hashlib.sha1()  # nosec
    arg_hash.update(json.dumps(tuple(hashable_args)).encode("utf8"))
    return arg_hash.hexdigest()


class _JSONEncoderWithSlice(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, slice):
            return {"__slice__": True, "start": obj.start, "stop": obj.stop, "step": obj.step}
        return super().default(obj)


def _object_hook(obj: object) -> Any:
    if isinstance(obj, dict) and obj.get("__slice__", False):
        return slice(obj["start"], obj["stop"], obj["step"])
    return obj


def cache_to_json_if(cache_config_key: str) -> Callable:
    """Decorate a function and cache the results to a JSON file on disk.

    This caching only happens if the ``pyresample.config`` boolean value for
    the provided key is ``True`` as well as some other conditions. See
    :class:`JSONCacheHelper` for more information. Most importantly this
    decorator does not limit how many items can be cached and does not clear
    out old entries. It is up to the user to manage the size of the cache.

    """
    def _decorator(func: Callable) -> Callable:
        zarr_cacher = JSONCacheHelper(func, cache_config_key)
        wrapper = update_wrapper(zarr_cacher, func)
        return wrapper

    return _decorator


@runtime_checkable
class LUTCache(Protocol):
    """Cache of the look-up tables (LUTs) of one resampler, see :class:`ZarrCache`.

    A resampler gets its cache from a :class:`CacheFactory` with the namespace
    and version of what it stores, so the same factory can be shared by all
    resamplers.
    """

    @property
    def namespace(self) -> str:
        """Get the namespace of this cache, unique to the resampler using it."""

    @property
    def version(self) -> str:
        """Get the version of the format of the entries in this cache."""

    def load(self, key: str, chunks: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        """Load the arrays of the entry *key* lazily, or return ``None`` if there is no such entry."""

    def save(self, key: str, arrays: Mapping[str, Any], description: Mapping[str, Any] | None = None) -> None:
        """Compute and store the arrays as the entry *key*, with a human readable *description* of the inputs."""

    def location(self, key: str) -> str:
        """Get a human readable location of the entry *key*, for log messages."""


@runtime_checkable
class CacheFactory(Protocol):
    """Factory of the caches of resampling look-up tables (LUTs), see :class:`ZarrCacheFactory`.

    This is what users pass as ``cache`` to the resamplers. It decides where and
    how the LUTs are stored, while each resampler asks it for a
    :class:`LUTCache` of its own namespace and version.
    """

    def get_cache_namespace(self, namespace: str, version: str) -> LUTCache:
        """Get the cache for the LUTs of *namespace*, stored in the format *version*."""


def _check_safe_name(kind: str, value: str) -> None:
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value):
        raise ValueError(f"Cache {kind} must be a non-empty string of letters, digits, '.', '_' and '-', "
                         f"got {value!r}.")


class ZarrCacheFactory:
    """Factory of on-disk Zarr caches of resampling look-up tables (LUTs), all under the same directory.

    Pass this as ``cache`` to a resampler to cache its LUTs, see :class:`ZarrCache`
    for the layout of the cache directory.

    Args:
        cache_dir: Directory to store the caches under. If not given, the
            ``cache_dir`` of ``pyresample.config`` at the time of use is used.
    """

    def __init__(self, cache_dir: str | os.PathLike | None = None):
        self._cache_dir = cache_dir

    @property
    def cache_dir(self) -> str | os.PathLike | None:
        """Get the directory the caches are stored under, ``None`` meaning the configured ``cache_dir``."""
        return self._cache_dir

    def get_cache_namespace(self, namespace: str, version: str) -> ZarrCache:
        """Get the cache for the LUTs of *namespace*, stored in the format *version*."""
        return ZarrCache(namespace, version=version, cache_dir=self._cache_dir)

    def __repr__(self) -> str:
        """Get a representation of the factory showing its directory."""
        return f"{self.__class__.__name__}(cache_dir={self._cache_dir!r})"


def get_lut_cache(namespace: str, version: str,
                  cache: CacheFactory | str | os.PathLike | None = None,
                  cache_dir: str | os.PathLike | None = None) -> LUTCache | None:
    """Get the cache a resampler should store its look-up tables (LUTs) in, or ``None`` to not cache them.

    The first of these that is given decides:

    1. *cache_dir*, the directory passed to a resampler's ``precompute`` or
       ``resample`` method, as Satpy does with ``Scene.resample``.
    2. *cache*, a :class:`CacheFactory`, or a directory that is used with a
       :class:`ZarrCacheFactory`.
    3. The ``cache_resampling_luts`` option of ``pyresample.config``, in which
       case a :class:`ZarrCacheFactory` under the configured ``cache_dir`` is
       used.

    A given *cache_dir* or *cache* enables caching regardless of the configuration.

    Args:
        namespace: Namespace of the LUTs, unique to the resampler.
        version: Version of the format of the LUTs.
        cache: Cache factory, or a directory, given to the resampler.
        cache_dir: Directory given to the resampler's ``precompute`` or ``resample`` method.
    """
    if cache_dir:
        factory: CacheFactory = ZarrCacheFactory(cache_dir)
    elif isinstance(cache, (str, os.PathLike)):
        factory = ZarrCacheFactory(cache)
    elif cache is not None:
        factory = cache
    elif ZarrCache.is_enabled():
        factory = ZarrCacheFactory()
    else:
        return None
    return factory.get_cache_namespace(namespace, version)


class ZarrCache:
    """On-disk cache of named, geometry-only arrays stored as Zarr groups.

    This is meant for the expensive, reusable look-up tables (LUTs) that
    resamplers compute from their source and target geometries alone, for
    example the gradient search indices or the kd-tree neighbour
    indices. Each cache entry is a Zarr group holding one or more
    named arrays and is identified by a hexadecimal key, typically created with
    :func:`hash_cache_key` from everything the arrays depend on. Entries are
    stored in ``<cache_dir>/resampling_luts/<namespace>_v<version>/<key>.zarr``
    where ``cache_dir`` is ``pyresample.config["cache_dir"]`` unless given
    explicitly. Each user of the cache should have its own ``namespace``, and
    change its ``version`` whenever the content or layout of what it stores
    changes, so that stale entries are never read. The version is a string, for
    example ``"1"`` or ``"1.2.0"``. Both the namespace and the version may only
    contain letters, digits, ``.``, ``_`` and ``-``.

    Resamplers usually get their cache from a :class:`ZarrCacheFactory` rather
    than creating one directly.

    Each entry is self-describing: the attributes of its Zarr group record the
    namespace and version of the cache, the Pyresample version that wrote it and
    an optional, human readable description of the inputs the key was made from.
    An entry whose recorded namespace or version does not match the cache, for
    example because a cache directory was copied or renamed, is treated as
    missing and is replaced on the next save.

    Entries are written to a temporary directory first and then renamed into
    place, so a partially written entry is never visible to readers and
    concurrent writers of the same entry do not corrupt each other.

    Whether a resampler uses a cache at all, and which one, is decided by
    :func:`get_lut_cache`.

    Like the other caching in Pyresample, this cache does not limit its size nor
    expire old entries. It is up to the user to manage the cache directory.
    """

    config_key = "cache_resampling_luts"
    attrs_key = "pyresample_cache"

    def __init__(self, namespace: str, version: str = "1", cache_dir: str | os.PathLike | None = None):
        _check_safe_name("namespace", namespace)
        _check_safe_name("version", version)
        self._namespace = namespace
        self._version = version
        self._cache_dir = cache_dir

    @property
    def namespace(self) -> str:
        """Get the namespace of this cache."""
        return self._namespace

    @property
    def version(self) -> str:
        """Get the version of the format of the entries in this cache."""
        return self._version

    def __repr__(self) -> str:
        """Get a representation of the cache showing its namespace, version and directory."""
        return (f"{self.__class__.__name__}({self._namespace!r}, version={self._version!r}, "
                f"cache_dir={self._cache_dir!r})")

    @classmethod
    def is_enabled(cls) -> bool:
        """Check whether caching resampling LUTs is enabled in ``pyresample.config``."""
        return bool(pyresample.config.get(cls.config_key, False))

    @property
    def directory(self) -> Path:
        """Get the directory holding the entries of this namespace and version."""
        cache_dir = self._cache_dir or pyresample.config.get("cache_dir")
        if cache_dir is None:
            raise RuntimeError("Can't use Zarr caching. No 'cache_dir' configured.")
        return Path(cache_dir) / "resampling_luts" / f"{self._namespace}_v{self._version}"

    def get_path(self, key: str) -> Path:
        """Get the path of the Zarr group for the cache entry *key*."""
        return self.directory / f"{key}.zarr"

    def location(self, key: str) -> str:
        """Get the path of the Zarr group for the cache entry *key* as a string, for log messages."""
        return str(self.get_path(key))

    def load(self, key: str, chunks: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        """Load the arrays of a cache entry lazily as dask arrays.

        Args:
            key: Key of the cache entry.
            chunks: Mapping of array name to the chunks the loaded dask array
                should have. Arrays not in the mapping use the chunking they
                were stored with.

        Returns:
            Mapping of array names to dask arrays, or ``None`` if the entry
            does not exist or was written for another namespace or version.
        """
        import dask.array as da
        import zarr

        path = self.get_path(key)
        if not path.is_dir():
            return None
        if not self._is_compatible(self.get_attrs(key)):
            logger.warning("Ignoring incompatible cached resampling LUTs in %s", path)
            return None
        group = zarr.open_group(str(path), mode="r")
        chunks = chunks or {}
        logger.debug("Loading cached resampling LUTs from %s", path)
        return {name: da.from_zarr(group[name], chunks=chunks.get(name, None), inline_array=True)
                for name in sorted(group.array_keys())}

    def _is_compatible(self, attrs: Mapping[str, Any] | None) -> bool:
        return (attrs is not None and
                attrs.get("namespace") == self._namespace and
                attrs.get("version") == self._version)

    def get_attrs(self, key: str) -> dict[str, Any] | None:
        """Get the attributes describing the cache entry *key*.

        Returns:
            The attributes, with the keys ``namespace``, ``version``,
            ``pyresample_version`` and ``description``, or ``None`` if the
            entry does not exist, can't be read or has no such attributes.
        """
        import zarr

        path = self.get_path(key)
        if not path.is_dir():
            return None
        try:
            attrs = zarr.open_group(str(path), mode="r").attrs.get(self.attrs_key)
        except Exception:
            logger.debug("Can't read cached resampling LUTs in %s", path, exc_info=True)
            return None
        return dict(attrs) if isinstance(attrs, Mapping) else None

    def save(self, key: str, arrays: Mapping[str, Any], description: Mapping[str, Any] | None = None) -> None:
        """Compute and store arrays as a cache entry.

        Dask arrays are computed, in parallel, while being written. If a valid
        entry already exists it is left untouched, while an entry written with
        an incompatible namespace or version is replaced.

        Args:
            key: Key of the cache entry.
            arrays: Mapping of array names to numpy or dask arrays.
            description: JSON serializable, human readable description of the
                inputs the key was made from. It is stored with the entry for
                inspecting the cache and is not used when loading.
        """
        import dask
        import dask.array as da
        import zarr

        path = self.get_path(key)
        if self._is_compatible(self.get_attrs(key)):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = Path(tempfile.mkdtemp(prefix=f".{key}-", suffix=".tmp", dir=path.parent))
        try:
            writes = [da.to_zarr(da.asarray(arr), str(tmp_path), component=name, compute=False)
                      for name, arr in arrays.items()]
            dask.compute(*writes)
            zarr.open_group(str(tmp_path), mode="r+").attrs[self.attrs_key] = {
                "namespace": self._namespace,
                "version": self._version,
                "pyresample_version": pyresample.__version__,
                "description": dict(description or {}),
            }
            logger.debug("Saving resampling LUTs to %s", path)
            if path.is_dir():
                logger.info("Replacing incompatible cached resampling LUTs in %s", path)
                shutil.rmtree(path, ignore_errors=True)
            self._move_into_place(tmp_path, key)
        finally:
            if tmp_path.exists():
                shutil.rmtree(tmp_path, ignore_errors=True)

    def _move_into_place(self, tmp_path: Path, key: str) -> None:
        """Rename a fully written entry to the path of the cache entry *key*.

        The rename fails if another process wrote the same entry in the
        meantime. Their entry is kept if it is valid, any other error, such as
        missing permissions, is raised.
        """
        path = self.get_path(key)
        try:
            os.rename(tmp_path, path)
        except OSError:
            if not self._is_compatible(self.get_attrs(key)):
                raise
            logger.debug("Keeping cached resampling LUTs written concurrently to %s", path)

    def clear(self) -> None:
        """Remove all entries of this namespace and version."""
        shutil.rmtree(self.directory, ignore_errors=True)


def hash_cache_key(*parts: Any) -> str:
    """Create a cache key from geometries, numpy arrays and JSON serializable values.

    Geometries are hashed with their ``update_hash`` method, so the key only
    depends on the geometry's values (CRS, shape and extent for areas) and not
    on metadata such as its name. Arrays are hashed together with their dtype
    and shape, and other values as JSON with sorted keys. Each part is tagged
    with its kind and length, so different parts can't produce the same key by
    their bytes running together, like ``("a", "b")`` and ``("ab",)`` would.
    """
    import numpy as np

    the_hash = hashlib.sha1()  # nosec: B324
    for part in parts:
        if hasattr(part, "update_hash"):
            kind, payload = "geometry", part.update_hash().digest()
        elif isinstance(part, np.ndarray):
            kind = f"array:{part.dtype.str}:{list(part.shape)}"
            payload = np.ascontiguousarray(part).tobytes()
        else:
            kind, payload = "json", json.dumps(part, sort_keys=True).encode("utf8")
        the_hash.update(f"{kind}:{len(payload)}:".encode("utf8"))
        the_hash.update(payload)
    return the_hash.hexdigest()
