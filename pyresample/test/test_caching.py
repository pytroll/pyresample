# Copyright (C) 2026 Pyresample developers
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free
# Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with this program.  If not, see <http://www.gnu.org/licenses/>.
"""Tests for the on-disk Zarr cache."""

import os
import shutil
from unittest import mock

import dask.array as da
import numpy as np
import pytest

import pyresample
from pyresample._caching import ZarrCache, hash_cache_key
from pyresample.test.utils import assert_maximum_dask_computes


@pytest.fixture
def cache(tmp_path):
    """Create a cache in a temporary directory."""
    return ZarrCache("test_luts", version="3", cache_dir=tmp_path)


def test_is_enabled_follows_config():
    assert not ZarrCache.is_enabled()
    with pyresample.config.set(cache_resampling_luts=True):
        assert ZarrCache.is_enabled()


def test_directory_uses_cache_dir_from_config(tmp_path):
    cache = ZarrCache("test_luts", version="2")
    with pyresample.config.set(cache_dir=tmp_path):
        assert cache.directory == tmp_path / "resampling_luts" / "test_luts_v2"
        assert cache.get_path("abc") == tmp_path / "resampling_luts" / "test_luts_v2" / "abc.zarr"


def test_directory_without_cache_dir_raises():
    with pyresample.config.set(cache_dir=None), pytest.raises(RuntimeError, match="cache_dir"):
        _ = ZarrCache("test_luts").directory


def test_load_missing_entry_returns_none(cache):
    assert cache.load("missing") is None


def test_save_and_load_roundtrip(cache):
    indices = np.arange(12, dtype=np.int64).reshape(3, 4)
    distances = da.linspace(0, 1, 30, chunks=7).reshape(2, 15)

    cache.save("key", {"indices": indices, "distances": distances})
    with assert_maximum_dask_computes(0):
        loaded = cache.load("key", chunks={"distances": (2, 5)})

    assert set(loaded) == {"indices", "distances"}
    assert all(isinstance(arr, da.Array) for arr in loaded.values())
    assert loaded["distances"].chunks == ((2,), (5, 5, 5))
    assert loaded["indices"].dtype == indices.dtype
    np.testing.assert_array_equal(loaded["indices"].compute(), indices)
    np.testing.assert_array_equal(loaded["distances"].compute(), distances.compute())


def test_save_stores_attributes(cache):
    cache.save("key", {"arr": np.zeros(3)}, description={"source": "somewhere", "shape": [3]})

    assert cache.get_attrs("key") == {
        "namespace": "test_luts",
        "version": "3",
        "pyresample_version": pyresample.__version__,
        "description": {"source": "somewhere", "shape": [3]},
    }


def test_get_attrs_of_missing_entry_is_none(cache):
    assert cache.get_attrs("missing") is None


@pytest.mark.parametrize(("namespace", "version"), [("test_luts", "2"), ("other_luts", "3")])
def test_incompatible_entry_is_ignored_and_replaced(cache, tmp_path, namespace, version):
    """Test that an entry copied over from another namespace or version is not used."""
    other_cache = ZarrCache(namespace, version=version, cache_dir=tmp_path)
    other_cache.save("key", {"arr": np.ones(3)})
    cache.directory.mkdir(parents=True)
    shutil.copytree(other_cache.get_path("key"), cache.get_path("key"))

    assert cache.load("key") is None
    cache.save("key", {"arr": np.zeros(3)})

    np.testing.assert_array_equal(cache.load("key")["arr"].compute(), np.zeros(3))
    assert cache.get_attrs("key")["version"] == "3"
    assert os.listdir(cache.directory) == ["key.zarr"]


def test_entry_without_attributes_is_ignored_and_replaced(cache):
    cache.directory.mkdir(parents=True)
    da.to_zarr(da.ones(3), str(cache.get_path("key")), component="arr")

    assert cache.get_attrs("key") is None
    assert cache.load("key") is None
    cache.save("key", {"arr": np.zeros(3)})

    np.testing.assert_array_equal(cache.load("key")["arr"].compute(), np.zeros(3))


def test_unreadable_entry_is_ignored_and_replaced(cache):
    cache.get_path("key").mkdir(parents=True)

    assert cache.load("key") is None
    cache.save("key", {"arr": np.zeros(3)})

    np.testing.assert_array_equal(cache.load("key")["arr"].compute(), np.zeros(3))


def test_save_does_not_overwrite_existing_entry(cache):
    cache.save("key", {"arr": np.zeros(3)})
    cache.save("key", {"arr": np.ones(3)})

    np.testing.assert_array_equal(cache.load("key")["arr"].compute(), np.zeros(3))


def test_save_leaves_no_temporary_files(cache):
    cache.save("key", {"arr": np.zeros(3)})

    assert os.listdir(cache.directory) == ["key.zarr"]


def test_failed_save_leaves_no_entry(cache):
    def _fail(*args, **kwargs):
        raise ValueError("Boom")

    failing = da.zeros(3, chunks=1).map_blocks(_fail, dtype=float)
    with pytest.raises(ValueError, match="Boom"):
        cache.save("key", {"arr": failing})

    assert cache.load("key") is None
    assert os.listdir(cache.directory) == []


def test_concurrently_written_entry_is_kept(cache):
    """Test that losing the race to write an entry keeps the winner's entry."""
    def _other_process_wins(src, dst):
        shutil.copytree(src, dst)
        raise OSError("Directory not empty")

    with mock.patch("pyresample._caching.os.rename", side_effect=_other_process_wins):
        cache.save("key", {"arr": np.zeros(3)})

    assert os.listdir(cache.directory) == ["key.zarr"]
    np.testing.assert_array_equal(cache.load("key")["arr"].compute(), np.zeros(3))


@pytest.mark.parametrize("other_process_writes", [False, True])
def test_failed_rename_is_raised_unless_a_valid_entry_exists(cache, other_process_writes):
    """Test that errors like missing permissions are not hidden by an existing directory."""
    def _fail(src, dst):
        if other_process_writes:
            os.mkdir(dst)
        raise PermissionError("Permission denied")

    with mock.patch("pyresample._caching.os.rename", side_effect=_fail):
        with pytest.raises(PermissionError):
            cache.save("key", {"arr": np.zeros(3)})

    assert cache.load("key") is None


def test_clear(cache):
    cache.save("key", {"arr": np.zeros(3)})
    cache.clear()

    assert not cache.directory.exists()


def test_hash_cache_key_depends_on_values_not_names(create_test_area):
    proj_dict = {"proj": "stere", "lat_0": 90, "lon_0": 0, "ellps": "WGS84"}
    extent = (-1000, -1000, 1000, 1000)
    area1 = create_test_area(proj_dict, 10, 10, extent, attrs={"name": "one"})
    area2 = create_test_area(proj_dict, 10, 10, extent, attrs={"name": "two"})
    area3 = create_test_area(proj_dict, 10, 11, extent)

    assert hash_cache_key(area1, "wkt") == hash_cache_key(area2, "wkt")
    assert hash_cache_key(area1, "wkt") != hash_cache_key(area3, "wkt")
    assert hash_cache_key(area1, "wkt") != hash_cache_key(area1, "other wkt")
    assert hash_cache_key(np.arange(3), 1.5) == hash_cache_key(np.arange(3), 1.5)


@pytest.mark.parametrize(("parts1", "parts2"), [
    (("a", "b"), ("ab",)),
    ((1, 23), (12, 3)),
    ((np.zeros((2, 3)),), (np.zeros((3, 2)),)),
    ((np.zeros(4, dtype=np.float32),), (np.zeros(2, dtype=np.float64),)),
    ((np.zeros(2, dtype="<f8"),), (np.zeros(2, dtype=">f8"),)),
    ((np.arange(2), np.arange(1)), (np.arange(1), np.arange(2))),
    (("[1, 2]",), ([1, 2],)),
])
def test_hash_cache_key_distinguishes_parts(parts1, parts2):
    assert hash_cache_key(*parts1) != hash_cache_key(*parts2)


def test_hash_cache_key_does_not_depend_on_dict_order():
    assert hash_cache_key({"a": 1, "b": 2}) == hash_cache_key({"b": 2, "a": 1})


def test_hash_cache_key_handles_non_contiguous_arrays():
    arr = np.arange(12).reshape(3, 4)
    assert hash_cache_key(arr.T) == hash_cache_key(np.ascontiguousarray(arr.T))


@pytest.mark.parametrize("version", ["1", "1.2.0", "2-beta_1"])
def test_version_is_a_string_in_the_directory_name(tmp_path, version):
    cache = ZarrCache("test_luts", version=version, cache_dir=tmp_path)
    assert cache.version == version
    assert cache.directory == tmp_path / "resampling_luts" / f"test_luts_v{version}"


@pytest.mark.parametrize(("namespace", "version"), [
    ("test_luts", 1),
    ("test_luts", ""),
    ("test_luts", "1/2"),
    ("", "1"),
    ("../test_luts", "1"),
    ("test luts", "1"),
])
def test_unsafe_namespace_or_version_is_rejected(namespace, version):
    with pytest.raises(ValueError, match="must be a non-empty string"):
        ZarrCache(namespace, version=version)


def test_location_is_the_entry_path(cache):
    assert cache.location("abc") == str(cache.get_path("abc"))


def test_zarr_cache_and_factory_implement_the_protocols(cache, tmp_path):
    from pyresample.cache import CacheFactory, LUTCache, ZarrCacheFactory

    assert isinstance(cache, LUTCache)
    assert isinstance(ZarrCacheFactory(tmp_path), CacheFactory)


def test_factory_gives_caches_under_its_directory(tmp_path):
    from pyresample.cache import ZarrCacheFactory

    cache = ZarrCacheFactory(tmp_path).get_cache_namespace("test_luts", "1.2")

    assert isinstance(cache, ZarrCache)
    assert cache.namespace == "test_luts"
    assert cache.version == "1.2"
    assert cache.directory == tmp_path / "resampling_luts" / "test_luts_v1.2"


def test_factory_without_directory_uses_cache_dir_from_config(tmp_path):
    from pyresample.cache import ZarrCacheFactory

    cache = ZarrCacheFactory().get_cache_namespace("test_luts", "1")
    with pyresample.config.set(cache_dir=tmp_path):
        assert cache.directory == tmp_path / "resampling_luts" / "test_luts_v1"


class _DictCacheFactory:
    """Cache factory storing nothing, for checking which factory is used."""

    def get_cache_namespace(self, namespace, version):
        """Get the cache of the namespace."""
        return ("dict", namespace, version)


@pytest.mark.parametrize(("cache", "cache_dir", "config_enabled", "expected"), [
    (None, None, False, None),
    (None, None, True, "config"),
    (None, "kwarg", False, "kwarg"),
    (None, "kwarg", True, "kwarg"),
    ("factory", None, False, "factory"),
    ("factory", None, True, "factory"),
    ("factory", "kwarg", False, "kwarg"),
    ("path", None, False, "path"),
    ("path", "kwarg", True, "kwarg"),
])
def test_get_lut_cache_precedence(tmp_path, cache, cache_dir, config_enabled, expected):
    from pyresample._caching import get_lut_cache

    dirs = {name: tmp_path / name for name in ("config", "kwarg", "path")}
    caches = {None: None, "factory": _DictCacheFactory(), "path": dirs["path"]}
    with pyresample.config.set(cache_resampling_luts=config_enabled, cache_dir=dirs["config"]):
        lut_cache = get_lut_cache("test_luts", "1", cache=caches[cache],
                                  cache_dir=None if cache_dir is None else dirs[cache_dir])
        if expected is None:
            assert lut_cache is None
        elif expected == "factory":
            assert lut_cache == ("dict", "test_luts", "1")
        else:
            assert lut_cache.directory == dirs[expected] / "resampling_luts" / "test_luts_v1"
