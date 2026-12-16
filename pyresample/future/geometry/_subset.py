"""Functions and tools for subsetting a geometry object."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np

# this caching module imports the geometries so this subset module
# must be imported inside functions in the geometry modules if needed
# to avoid circular dependencies
from pyresample._caching import cache_to_json_if
from pyresample.boundary import Boundary
from pyresample.geometry import get_geostationary_bounding_box_in_lonlats, logger
from pyresample.utils import check_slice_orientation

if TYPE_CHECKING:
    from pyresample import AreaDefinition

# How far, in pixels, an extent can reach into a pixel without that pixel being
# included in a slice. Keeps floating point error from adding extra pixels. This
# must be larger than the misalignment between different resolutions of the same
# instrument's grid (ex. 0.0004 pixels between the 1km and 3km SEVIRI grids).
PIXEL_EDGE_TOLERANCE = 1e-3


@cache_to_json_if("cache_geometry_slices", cache_version=2)
def get_area_slices(
        src_area: AreaDefinition,
        area_to_cover: AreaDefinition,
        shape_divisible_by: int | None,
) -> tuple[slice, slice]:
    """Compute the slice to read based on an `area_to_cover`."""
    if not _is_area_like(src_area):
        raise NotImplementedError(f"Only AreaDefinitions are supported, not {type(src_area)}")
    if not _is_area_like(area_to_cover):
        raise NotImplementedError(f"Only AreaDefinitions are supported, not {type(area_to_cover)}")

    # Intersection only required for two different projections
    proj_def_to_cover = area_to_cover.crs
    proj_def = src_area.crs
    if proj_def_to_cover == proj_def:
        logger.debug('Projections for data and slice areas are identical: %s',
                     proj_def_to_cover)
        xstart, xstop, ystart, ystop = _get_slice_starts_stops(src_area, area_to_cover)
        x_slice = slice(xstart, xstop)
        y_slice = slice(ystart, ystop)
    else:
        x_slice, y_slice = _get_intersection_slices(src_area, area_to_cover)

    if shape_divisible_by is not None:
        x_slice = _make_slice_divisible(x_slice, src_area.width,
                                        factor=shape_divisible_by)
        y_slice = _make_slice_divisible(y_slice, src_area.height,
                                        factor=shape_divisible_by)

    return (check_slice_orientation(x_slice),
            check_slice_orientation(y_slice))


def _get_intersection_slices(src_area: AreaDefinition, area_to_cover: AreaDefinition) -> tuple[slice, slice]:
    """Get x and y slices covering the intersection of two areas with different projections."""
    data_boundary = _get_area_boundary(src_area)
    area_boundary = _get_area_boundary(area_to_cover)
    intersection = data_boundary.contour_poly.intersection(
        area_boundary.contour_poly)
    if intersection is None:
        logger.debug('Cannot determine appropriate slicing. '
                     "Data and projection area do not overlap.")
        raise NotImplementedError
    x, y = src_area.get_array_indices_from_lonlat(
        np.rad2deg(intersection.lon), np.rad2deg(intersection.lat))
    x_slice = slice(np.ma.min(x), np.ma.max(x) + 1)
    y_slice = slice(np.ma.min(y), np.ma.max(y) + 1)
    return _ensure_integer_slice(x_slice), _ensure_integer_slice(y_slice)


def _is_area_like(area_obj: Any) -> bool:
    return hasattr(area_obj, "crs") and hasattr(area_obj, "area_extent")


def _get_slice_starts_stops(src_area, area_to_cover):
    """Get x and y start and stop points for slicing."""
    llx, lly, urx, ury = area_to_cover.area_extent
    x, y = src_area.get_array_coordinates_from_projection_coordinates([llx, urx], [lly, ury])
    xstart, xstop = _get_start_stop(x, src_area.width)
    ystart, ystop = _get_start_stop(y, src_area.height)
    return xstart, xstop, ystart, ystop


def _get_start_stop(bounds: Iterable[float], size: int) -> tuple[int, int]:
    """Get start and stop of the pixels overlapping the range between two array coordinates.

    The coordinates can be in any order as either area may be flipped.
    """
    # Array coordinates are whole numbers at pixel centers. Add 0.5 so they are whole numbers at pixel edges.
    start = math.floor(min(bounds) + 0.5 + PIXEL_EDGE_TOLERANCE)
    stop = math.ceil(max(bounds) + 0.5 - PIXEL_EDGE_TOLERANCE)
    # A range smaller than the tolerance is still inside a pixel
    stop = max(stop, start + 1)

    start = max(start, 0)
    stop = min(stop, size)
    if start >= stop:
        logger.debug('Cannot determine appropriate slicing. '
                     "Data and projection area do not overlap.")
        raise NotImplementedError
    return start, stop


def _get_area_boundary(area_to_cover: AreaDefinition) -> Boundary:
    try:
        if area_to_cover.is_geostationary:
            return Boundary(*get_geostationary_bounding_box_in_lonlats(area_to_cover))
        boundary_shape = max(max(*area_to_cover.shape) // 100 + 1, 3)
        return area_to_cover.boundary(vertices_per_side=boundary_shape, force_clockwise=True)
    except ValueError as err:
        raise NotImplementedError("Can't determine boundary of area to cover") from err


def _make_slice_divisible(sli, max_size, factor=2):
    """Make the length of the given slice divisible by ``factor``.

    The slice is extended at the end and then, if it runs out of room, at the
    start. It is only shortened if there isn't enough room on either side. If
    ``max_size`` is less than ``factor`` then the slice is returned unchanged.
    """
    length = sli.stop - sli.start
    rem = length % factor
    if rem == 0 or max_size < factor:
        return sli

    new_length = length - rem + factor
    if new_length > max_size:
        return slice(sli.start, sli.stop - rem)
    stop = min(sli.start + new_length, max_size)
    return slice(stop - new_length, stop)


def _ensure_integer_slice(sli):
    start = sli.start
    stop = sli.stop
    step = sli.step
    return slice(
        math.floor(start) if start is not None else None,
        math.ceil(stop) if stop is not None else None,
        math.floor(step) if step is not None else None
    )
