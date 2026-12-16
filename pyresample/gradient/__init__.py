#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Copyright (c) 2013-2019
#
# Author(s):
#
#   Martin Raspaud <martin.raspaud@smhi.se>
#   Panu Lahtinen <panu.lahtinen@fmi.fi>
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with this program.  If not, see <http://www.gnu.org/licenses/>.

"""Implementation of the gradient search algorithm as described by Trishchenko."""
from __future__ import annotations

import logging
import os
import warnings
from functools import wraps
from typing import Any, Callable, Hashable, Mapping, Sequence, TypeAlias, cast

import dask
import dask.array as da
import numpy as np
import pyproj
import xarray as xr
from shapely.geometry import Polygon

from pyresample import CHUNK_SIZE
from pyresample._caching import CacheFactory, LUTCache, get_lut_cache, hash_cache_key
from pyresample.geometry import (
    AreaDefinition,
    CoordinateDefinition,
    SwathDefinition,
    get_geostationary_bounding_box_in_lonlats,
)
from pyresample.gradient._gradient_search import one_step_gradient_indices, one_step_gradient_search
from pyresample.resampler import BaseResampler, _normalize_chunks_for_area, resample_blocks

logger = logging.getLogger(__name__)

GeometryDefinition: TypeAlias = AreaDefinition | SwathDefinition
BlockInfo: TypeAlias = dict[Any, dict[str, Any]]
Coordinates: TypeAlias = tuple[np.ndarray, np.ndarray]
Gradients: TypeAlias = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]

# Bump the version whenever the gradient search or the layout of the cached indices changes.
# test_gradient.py::TestIndicesCaching::test_indices_are_pinned_to_cache_version enforces this.
_CACHE_NAMESPACE = "gradient_search_indices"
_CACHE_VERSION = "1"


def GradientSearchResampler(source_geo_def: GeometryDefinition,
                            target_geo_def: GeometryDefinition) -> ResampleBlocksGradientSearchResampler:
    """Create a gradient search resampler."""
    warnings.warn("`GradientSearchResampler` is deprecated, please use "
                  "`create_gradient_search_resampler` instead.",
                  DeprecationWarning, stacklevel=2)
    return create_gradient_search_resampler(source_geo_def, target_geo_def)


def create_gradient_search_resampler(source_geo_def: GeometryDefinition,
                                     target_geo_def: GeometryDefinition) -> ResampleBlocksGradientSearchResampler:
    """Create a gradient search resampler."""
    if (is_area_to_area(source_geo_def, target_geo_def) or
        is_swath_to_area(source_geo_def, target_geo_def) or
        is_area_to_swath(source_geo_def, target_geo_def)):
        return ResampleBlocksGradientSearchResampler(source_geo_def, target_geo_def)
    raise NotImplementedError


def is_area_to_area(source_geo_def: object, target_geo_def: object) -> bool:
    """Check if source is area and target is area."""
    return isinstance(source_geo_def, AreaDefinition) and isinstance(target_geo_def, AreaDefinition)


def is_swath_to_area(source_geo_def: object, target_geo_def: object) -> bool:
    """Check if source is swath and target is area."""
    return isinstance(source_geo_def, SwathDefinition) and isinstance(target_geo_def, AreaDefinition)


def is_area_to_swath(source_geo_def: object, target_geo_def: object) -> bool:
    """Check if source is area and targed is swath."""
    return isinstance(source_geo_def, AreaDefinition) and isinstance(target_geo_def, SwathDefinition)


def _gradient_resample_data(src_data: np.ndarray, src_x: np.ndarray, src_y: np.ndarray,
                            src_gradient_xl: np.ndarray, src_gradient_xp: np.ndarray,
                            src_gradient_yl: np.ndarray, src_gradient_yp: np.ndarray,
                            dst_x: np.ndarray, dst_y: np.ndarray,
                            method: str = 'bilinear') -> np.ndarray:
    """Resample using gradient search."""
    _check_input_coordinates(dst_x, dst_y,
                             src_gradient_xl, src_gradient_xp,
                             src_gradient_yl, src_gradient_yp,
                             src_x, src_y)
    if src_data.ndim != 3 or src_data.shape[1:] != src_x.shape:
        raise ValueError("Malformed input data.")

    image = one_step_gradient_search(src_data, src_x, src_y,
                                     src_gradient_xl, src_gradient_xp,
                                     src_gradient_yl, src_gradient_yp,
                                     dst_x, dst_y,
                                     method=method)
    return image


def _gradient_resample_indices(src_x: np.ndarray, src_y: np.ndarray,
                               src_gradient_xl: np.ndarray, src_gradient_xp: np.ndarray,
                               src_gradient_yl: np.ndarray, src_gradient_yp: np.ndarray,
                               dst_x: np.ndarray, dst_y: np.ndarray) -> np.ndarray:
    """Return indices computed using gradient search."""
    _check_input_coordinates(dst_x, dst_y,
                             src_gradient_xl, src_gradient_xp,
                             src_gradient_yl, src_gradient_yp,
                             src_x, src_y)

    indices_xy = one_step_gradient_indices(src_x, src_y,
                                           src_gradient_xl, src_gradient_xp,
                                           src_gradient_yl, src_gradient_yp,
                                           dst_x, dst_y)
    return indices_xy


def _check_input_coordinates(dst_x: np.ndarray, dst_y: np.ndarray,
                             src_gradient_xl: np.ndarray, src_gradient_xp: np.ndarray,
                             src_gradient_yl: np.ndarray, src_gradient_yp: np.ndarray,
                             src_x: np.ndarray, src_y: np.ndarray) -> None:
    if (src_x.ndim != 2 or
            src_y.ndim != 2 or
            src_gradient_xl.ndim != 2 or
            src_gradient_xp.ndim != 2 or
            src_gradient_yl.ndim != 2 or
            src_gradient_yp.ndim != 2 or
            dst_x.ndim != 2 or
            dst_y.ndim != 2):
        raise ValueError("Wrong number of dimensions.")
    source_shapes_equal = (src_x.shape == src_y.shape ==
                           src_gradient_xl.shape == src_gradient_xp.shape ==
                           src_gradient_yl.shape == src_gradient_yp.shape)
    if not source_shapes_equal:
        raise ValueError("Source arrays should all have the same shape")

    target_shapes_equal = (dst_x.shape == dst_y.shape)
    if not target_shapes_equal:
        raise ValueError("Target arrays should all have the same shape")


def parallel_gradient_search(data: Sequence[np.ndarray | None],
                             src_x: Sequence[np.ndarray], src_y: Sequence[np.ndarray],
                             dst_x: Sequence[np.ndarray], dst_y: Sequence[np.ndarray],
                             src_gradient_xl: Sequence[np.ndarray], src_gradient_xp: Sequence[np.ndarray],
                             src_gradient_yl: Sequence[np.ndarray], src_gradient_yp: Sequence[np.ndarray],
                             dst_mosaic_locations: Sequence[tuple[int, int]],
                             dst_slices: Sequence[tuple[int, int, int, int]],
                             **kwargs: Any) -> da.Array:
    """Run gradient search in parallel in input area coordinates."""
    method = kwargs.get('method', 'bilinear')
    # Determine the number of bands
    bands = np.array([arr.shape[0] for arr in data if arr is not None])
    num_bands = np.max(bands)
    if np.any(bands != num_bands):
        raise ValueError("All source data chunks have to have the same number of bands")
    chunks: dict[tuple[int, int], list[da.Array]] = {}
    is_pad = False
    # Collect co-located target chunks
    for i, arr in enumerate(data):
        if arr is None:
            is_pad = True
            res = da.full((num_bands, dst_slices[i][1] - dst_slices[i][0],
                           dst_slices[i][3] - dst_slices[i][2]), np.nan)
        else:
            is_pad = False
            res = dask.delayed(_gradient_resample_data)(
                arr,
                src_x[i], src_y[i],
                src_gradient_xl[i], src_gradient_xp[i],
                src_gradient_yl[i], src_gradient_yp[i],
                dst_x[i], dst_y[i],
                method=method)
            res = da.from_delayed(res, (num_bands, ) + dst_x[i].shape,
                                  meta=np.array((), dtype=arr.dtype),
                                  dtype=arr.dtype)
        if dst_mosaic_locations[i] in chunks:
            if not is_pad:
                chunks[dst_mosaic_locations[i]].append(res)
        else:
            chunks[dst_mosaic_locations[i]] = [res, ]

    return _concatenate_chunks(chunks)


def _concatenate_chunks(chunks: Mapping[tuple[int, int], Sequence[da.Array]]) -> da.Array:
    """Concatenate chunks to full output array."""
    # Form the full array
    col: list[da.Array] = []
    res: list[da.Array] = []
    prev_y = 0
    for y, x in sorted(chunks):
        if len(chunks[(y, x)]) > 1:
            chunk = da.nanmax(da.stack(chunks[(y, x)], axis=-1), axis=-1)
        else:
            chunk = chunks[(y, x)][0]
        if y == prev_y:
            col.append(chunk)
            continue
        res.append(da.concatenate(col, axis=1))
        col = [chunk]
        prev_y = y
    res.append(da.concatenate(col, axis=1))

    return da.concatenate(res, axis=2)


def _fill_in_coords(target_geo_def: AreaDefinition | CoordinateDefinition, data_coords: Mapping[Hashable, Any],
                    data_dims: Sequence[Hashable]) -> list[Any] | None:
    if not isinstance(target_geo_def, AreaDefinition):
        return None
    x_coord, y_coord = target_geo_def.get_proj_vectors()
    coords: list[Any] = []
    for key in data_dims:
        if key == 'x':
            coords.append(x_coord)
        elif key == 'y':
            coords.append(y_coord)
        else:
            coords.append(data_coords[key])
    return coords


def ensure_data_array(func: Callable[..., xr.DataArray]) -> Callable[..., xr.DataArray]:
    """Ensure the data is an instance of an xarray.DataArray with correct dimensions."""
    @wraps(func)
    def wrapper(self: Any, data: Any, *args: Any, **kwargs: Any) -> xr.DataArray:
        if not isinstance(data, xr.DataArray):
            if data.ndim != 2:
                raise TypeError("Use a xarray.DataArray to label the dimensions"
                                " of arrays with other than two dimensions.")
            else:
                data = xr.DataArray(data, dims=["y", "x"])
        dims = data.dims
        data = data.transpose(..., "y", "x")
        return func(self, data, *args, **kwargs).transpose(*dims)
    return wrapper


def _describe_area(area: AreaDefinition) -> dict[str, Any]:
    """Describe the values of an area that the cache key depends on, in a human readable form.

    The CRS is given as an authority code, like ``EPSG:4326``, when it has one and as WKT otherwise.
    """
    return {"crs": area.crs.to_string(),
            "shape": list(area.shape),
            "area_extent": [float(coord) for coord in area.area_extent]}


class ResampleBlocksGradientSearchResampler(BaseResampler):
    """Resample using gradient search based bilinear interpolation, using `resample_blocks` for lazy processing."""

    def __init__(self, source_geo_def: GeometryDefinition, target_geo_def: GeometryDefinition) -> None:
        """Init GradientResampler."""
        if isinstance(source_geo_def, SwathDefinition):
            source_geo_def.lons = source_geo_def.lons.persist()
            source_geo_def.lats = source_geo_def.lats.persist()
        super().__init__(source_geo_def, target_geo_def)
        self.indices_xy: da.Array | None = None

    def precompute(self, cache_dir: str | os.PathLike[str] | None = None,
                   cache: CacheFactory | str | os.PathLike[str] | None = None, **kwargs: Any) -> None:
        """Precompute resampling parameters.

        When both the source and the target are areas, the indices can be cached: they are read
        from the cache, or on first use computed and written to it. The cache is chosen by
        :func:`~pyresample._caching.get_lut_cache`: the ``cache_dir`` keyword argument, given for
        example by Satpy, takes precedence over the ``cache`` keyword argument, which takes
        precedence over the ``cache_resampling_luts`` and ``cache_dir`` configuration options.
        Giving either keyword argument enables caching regardless of the configuration. Both
        can also be passed to :meth:`resample`.

        The cache holds the source pixel indices of each target pixel, so the search is only done
        once for each pair of source and target areas. Source areas differing in resolution or
        extent, like the channels of different resolution of geostationary imagers, each get their
        own cache entry. The chunk size used (``PYTROLL_CHUNK_SIZE``) is also part of the cache key.
        The first time the indices are needed, they are computed for the whole target area and
        written to the cache by this method. Later uses read them lazily. The cached indices take up
        to 16 bytes per target pixel.

        Args:
            cache_dir: Directory to cache the indices in as Zarr. Overrides ``cache`` and the
                ``cache_resampling_luts`` and ``cache_dir`` configuration options.
            cache: Cache factory, like :class:`~pyresample.cache.ZarrCacheFactory`, to cache the
                indices with, or a directory to cache them in as Zarr. Overrides the
                ``cache_resampling_luts`` and ``cache_dir`` configuration options.
            kwargs: Ignored.
        """
        if self.indices_xy is not None:
            return
        chunk_size = (2, CHUNK_SIZE, CHUNK_SIZE)
        # Only area-to-area resampling is cached, as swath geometries usually change from one
        # dataset to the next.
        lut_cache = None
        if is_area_to_area(self.source_geo_def, self.target_geo_def):
            lut_cache = get_lut_cache(_CACHE_NAMESPACE, _CACHE_VERSION, cache=cache, cache_dir=cache_dir)
        if lut_cache is not None:
            key, chunks = self._get_cache_key(chunk_size)
            self.indices_xy = self._load_cached_indices(lut_cache, key, chunks)
        if self.indices_xy is None:
            indices_xy = self._get_indices(chunk_size)
            if lut_cache is not None:
                indices_xy = self._cache_indices(lut_cache, key, chunks, indices_xy)
            self.indices_xy = indices_xy

    def _get_indices(self, chunk_size: tuple[int, int, int]) -> da.Array:
        return resample_blocks(gradient_resampler_indices_block,
                               self.source_geo_def, [], self.target_geo_def,
                               chunk_size=chunk_size, dtype=float)

    def _get_cache_key(self, chunk_size: tuple[int, int, int]) -> tuple[str, tuple[tuple[int, ...], ...]]:
        """Get the cache key of the indices and the target block layout it depends on.

        The source is cropped per target block, so the block layout is part of the key,
        which keeps the cached indices identical to uncached ones.
        """
        source_area = cast(AreaDefinition, self.source_geo_def)
        target_area = cast(AreaDefinition, self.target_geo_def)
        chunks, _ = _normalize_chunks_for_area(target_area, chunk_size, float)
        return hash_cache_key(source_area, target_area, chunks), chunks

    @staticmethod
    def _load_cached_indices(cache: LUTCache, key: str, chunks: tuple[tuple[int, ...], ...]) -> da.Array | None:
        """Load the indices lazily from the cache, or return ``None`` if they are not cached."""
        cached = cache.load(key, chunks={"indices_xy": chunks})
        return None if cached is None else cached["indices_xy"]

    def _cache_indices(self, cache: LUTCache, key: str, chunks: tuple[tuple[int, ...], ...],
                       indices_xy: da.Array) -> da.Array:
        """Compute and cache the indices, returning them lazily read back from the cache.

        If the cached indices can't be read back, the given uncached indices are returned.
        """
        logger.info("Computing and caching gradient search indices to %s", cache.location(key))
        description = {"source_area": _describe_area(cast(AreaDefinition, self.source_geo_def)),
                       "target_area": _describe_area(cast(AreaDefinition, self.target_geo_def)),
                       "chunks": [list(dim_chunks) for dim_chunks in chunks]}
        cache.save(key, {"indices_xy": indices_xy}, description=description)
        cached = self._load_cached_indices(cache, key, chunks)
        if cached is None:
            logger.warning("Can't read the gradient search indices just cached to %s, "
                           "using uncached indices", cache.location(key))
            return indices_xy
        return cached

    @ensure_data_array
    def compute(self, data: xr.DataArray, method: str = "bilinear", cache_id: Any = None,
                cache: Any = None, **kwargs: Any) -> xr.DataArray:
        """Perform the resampling.

        The ``cache`` keyword argument is only used by :meth:`precompute`. It is accepted here
        because :meth:`resample` passes its keyword arguments to both methods.
        """
        if method == "bilinear":
            fun = block_bilinear_interpolator
        elif method in ["nearest_neighbour", "nn"]:
            fun = block_nn_interpolator
        else:
            raise ValueError(f"Unrecognized interpolation method {method} for gradient resampling.")

        chunks = list(data.shape[:-2]) + [CHUNK_SIZE, CHUNK_SIZE]

        res = resample_blocks(fun, self.source_geo_def, [data.data], self.target_geo_def,
                              dst_arrays=[self.indices_xy],
                              chunk_size=chunks, dtype=data.dtype, **kwargs)

        coords = _fill_in_coords(self.target_geo_def, data.coords, data.dims)

        res = xr.DataArray(res, attrs=data.attrs.copy(), dims=data.dims, coords=coords)
        res.attrs["area"] = self.target_geo_def
        return res


def ensure_3d_data(func: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """Ensure the data is in three dimensions."""
    @wraps(func)
    def wrapper(data: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        """Wrap around the original function."""
        if data.ndim == 2:
            data_3d = data[np.newaxis, :, :]
        else:
            data_3d = data

        resampled = func(data_3d, *args, **kwargs)

        if data.ndim == 2:
            resampled = resampled.squeeze(0)
        return resampled

    wrapper.__doc__ = ((wrapper.__doc__ or "") +
                       "\n\nThe input data can be 2d, or 3d with the two last axes being respectively `y` and `x`.")
    return wrapper


@ensure_3d_data
def gradient_resampler(data: np.ndarray, source_area: GeometryDefinition, target_area: GeometryDefinition,
                       method: str = 'bilinear') -> np.ndarray:
    """Do the gradient search resampling."""
    dst_coords, src_gradients, src_coords = _get_coordinates_in_same_projection(source_area, target_area)
    dst_x, dst_y = dst_coords
    src_gradient_xl, src_gradient_xp, src_gradient_yl, src_gradient_yp = src_gradients
    src_x, src_y = src_coords

    return _gradient_resample_data(data, src_x, src_y,
                                   src_gradient_xl, src_gradient_xp,
                                   src_gradient_yl, src_gradient_yp,
                                   dst_x, dst_y,
                                   method=method)


def gradient_resampler_indices_block(block_info: BlockInfo, **kwargs: Any) -> np.ndarray:
    """Do the gradient search resampling using block_info for areas, returning the resulting indices."""
    source_area = block_info[0]["area"]
    target_area = block_info[None]["area"]
    return gradient_resampler_indices(source_area, target_area, block_info, **kwargs)


def gradient_resampler_indices(source_area: GeometryDefinition, target_area: GeometryDefinition,
                               block_info: BlockInfo | None = None, **kwargs: Any) -> np.ndarray:
    """Do the gradient search resampling, returning the resulting indices."""
    dst_coords, src_gradients, src_coords = _get_coordinates_in_same_projection(source_area, target_area)
    dst_x, dst_y = dst_coords
    src_gradient_xl, src_gradient_xp, src_gradient_yl, src_gradient_yp = src_gradients
    src_x, src_y = src_coords

    indices_xy = _gradient_resample_indices(src_x, src_y,
                                            src_gradient_xl, src_gradient_xp,
                                            src_gradient_yl, src_gradient_yp,
                                            dst_x, dst_y)

    if block_info:
        y_slice, x_slice = block_info[0]["array-location"][-2:]
        indices_xy[0, :, :] += x_slice.start
        indices_xy[1, :, :] += y_slice.start

    return indices_xy


def _get_coordinates_in_same_projection(source_area: GeometryDefinition, target_area: GeometryDefinition
                                        ) -> tuple[Coordinates, Gradients, Coordinates]:
    target_crs = target_area.crs
    if isinstance(source_area, AreaDefinition):
        src_coords, src_gradients = _get_area_coordinates_and_gradients(source_area)
        work_crs = source_area.crs
    else:
        # source is a swath definition, use target crs instead
        lons, lats = source_area.get_lonlats()
        src_x, src_y = da.compute(lons, lats)
        trans = pyproj.Transformer.from_crs(source_area.crs, target_crs, always_xy=True)
        src_x, src_y = trans.transform(src_x, src_y)
        work_crs = target_crs
        src_gradient_xl, src_gradient_xp = np.gradient(src_x, axis=[0, 1])
        src_gradient_yl, src_gradient_yp = np.gradient(src_y, axis=[0, 1])
        src_coords = (src_x, src_y)
        src_gradients = (src_gradient_xl, src_gradient_xp, src_gradient_yl, src_gradient_yp)
    transformer = pyproj.Transformer.from_crs(target_crs, work_crs, always_xy=True)
    if isinstance(target_area, AreaDefinition):
        dst_x, dst_y = transformer.transform(*target_area.get_proj_coords())
    else:
        # target is a swath definition
        lons, lats = target_area.get_lonlats()
        dst_x, dst_y = transformer.transform(*da.compute(lons, lats))
    return (dst_x, dst_y), src_gradients, src_coords


def _get_area_coordinates_and_gradients(source_area: AreaDefinition) -> tuple[Coordinates, Gradients]:
    """Get the projection coordinates and their gradients for an area source.

    The coordinates of an area are an outer product of two 1D vectors, so the gradients along lines of x and along
    pixels of y are zero, and the other two only vary along one axis. Everything is therefore computed in 1D and
    returned as read-only broadcast views of the full 2D shape, which is identical to, but much cheaper than,
    calling ``np.gradient`` on the full ``get_proj_coords()`` arrays.
    """
    x_vec, y_vec = source_area.get_proj_vectors()
    shape = (y_vec.size, x_vec.size)
    src_x = np.broadcast_to(x_vec[np.newaxis, :], shape)
    src_y = np.broadcast_to(y_vec[:, np.newaxis], shape)
    zeros = np.broadcast_to(np.zeros((), dtype=x_vec.dtype), shape)
    src_gradient_xp = np.broadcast_to(np.gradient(x_vec)[np.newaxis, :], shape)
    src_gradient_yl = np.broadcast_to(np.gradient(y_vec)[:, np.newaxis], shape)
    return (src_x, src_y), (zeros, src_gradient_xp, src_gradient_yl, zeros)


def block_bilinear_interpolator(data: np.ndarray, indices_xy: np.ndarray, fill_value: float = np.nan,
                                block_info: BlockInfo | None = None, **kwargs: Any) -> np.ndarray:
    """Bilinear interpolation implementation for resample_blocks."""
    mask, x_indices, y_indices = _get_mask_and_adjusted_indices(indices_xy, block_info)

    weight_l, l_start = np.modf(y_indices.clip(0, data.shape[-2] - 1))
    weight_p, p_start = np.modf(x_indices.clip(0, data.shape[-1] - 1))

    weight_l = weight_l.astype(data.dtype)
    weight_p = weight_p.astype(data.dtype)

    l_start = l_start.astype(int)
    p_start = p_start.astype(int)
    l_end = np.clip(l_start + 1, 1, data.shape[-2] - 1)
    p_end = np.clip(p_start + 1, 1, data.shape[-1] - 1)

    res = ((1 - weight_l) * (1 - weight_p) * data[..., l_start, p_start] +
           (1 - weight_l) * weight_p * data[..., l_start, p_end] +
           weight_l * (1 - weight_p) * data[..., l_end, p_start] +
           weight_l * weight_p * data[..., l_end, p_end])
    res = np.where(mask, fill_value, res)
    return res


def block_nn_interpolator(data: np.ndarray, indices_xy: np.ndarray, fill_value: float = np.nan,
                          block_info: BlockInfo | None = None, **kwargs: Any) -> np.ndarray:
    """Nearest neighbour 'interpolator' for resample_blocks."""
    mask, x_indices, y_indices = _get_mask_and_adjusted_indices(indices_xy, block_info)

    x_indices = np.clip(np.rint(x_indices), 0, data.shape[-1] - 1).astype(int)
    y_indices = np.clip(np.rint(y_indices), 0, data.shape[-2] - 1).astype(int)

    res = data[..., y_indices, x_indices]
    return np.where(mask, fill_value, res)


def _get_mask_and_adjusted_indices(indices_xy: np.ndarray, block_info: BlockInfo | None
                                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Get a mask for valid data and adjusted x and y indices."""
    x_indices, y_indices = indices_xy
    if block_info:
        y_slice, x_slice = block_info[0]["array-location"][-2:]
        x_indices = x_indices - x_slice.start
        y_indices = y_indices - y_slice.start
    mask = np.isnan(y_indices)
    x_indices = np.nan_to_num(x_indices, 0)
    y_indices = np.nan_to_num(y_indices, 0)
    return mask, x_indices, y_indices
