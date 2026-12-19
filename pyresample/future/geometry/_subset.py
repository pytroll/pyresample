"""Functions and tools for subsetting a geometry object."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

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


@cache_to_json_if("cache_geometry_slices")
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
        # Get slice parameters
        xstart, xstop, ystart, ystop = _get_slice_starts_stops(src_area, area_to_cover)

        x_slice = check_slice_orientation(slice(xstart, xstop))
        y_slice = check_slice_orientation(slice(ystart, ystop))
        x_slice = _ensure_integer_slice(x_slice)
        y_slice = _ensure_integer_slice(y_slice)
        return x_slice, y_slice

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
    x_slice = _ensure_integer_slice(x_slice)
    y_slice = _ensure_integer_slice(y_slice)
    if shape_divisible_by is not None:
        x_slice = _make_slice_divisible(x_slice, src_area.width,
                                        factor=shape_divisible_by)
        y_slice = _make_slice_divisible(y_slice, src_area.height,
                                        factor=shape_divisible_by)

    return (check_slice_orientation(x_slice),
            check_slice_orientation(y_slice))


def _is_area_like(area_obj: Any) -> bool:
    return hasattr(area_obj, "crs") and hasattr(area_obj, "area_extent")


def _get_slice_starts_stops(src_area, area_to_cover):
    """Get x and y start and stop points for slicing."""
    llx, lly, urx, ury = area_to_cover.area_extent
    x0, y0 = src_area.pixel_upper_left
    xstart, xstop = _get_axis_bounds(llx, urx, x0, src_area.pixel_size_x, src_area.width)
    ystart, ystop = _get_axis_bounds(ury, lly, y0, -src_area.pixel_size_y, src_area.height)
    return xstart, xstop, ystart, ystop


def _get_axis_bounds(first, last, center, step, size):
    """Find the half-open range of pixels covering a projected interval."""
    if step < 0:
        first, last, center, step = -first, -last, -center, -step
    lower, upper = sorted((first, last))

    # Compare the nearest edges in projection space as in AreaDefinition.__getitem__.
    # Converting an aligned edge back to pixel coordinates can lose precision.
    start = round((lower - center) / step + 0.5)
    stop = round((upper - center) / step + 0.5)
    if center + (start - 0.5) * step > lower:
        start -= 1
    if center + (stop - 0.5) * step < upper:
        stop += 1
    return max(0, start), min(size, stop)


def _get_area_boundary(area_to_cover: AreaDefinition) -> Boundary:
    try:
        if area_to_cover.is_geostationary:
            return Boundary(*get_geostationary_bounding_box_in_lonlats(area_to_cover))
        boundary_shape = max(max(*area_to_cover.shape) // 100 + 1, 3)
        return area_to_cover.boundary(vertices_per_side=boundary_shape, force_clockwise=True)
    except ValueError as err:
        raise NotImplementedError("Can't determine boundary of area to cover") from err


def _make_slice_divisible(sli, max_size, factor=2):
    """Make the given slice even in size."""
    rem = (sli.stop - sli.start) % factor
    if rem != 0:
        adj = factor - rem
        if sli.stop + 1 + rem < max_size:
            sli = slice(sli.start, sli.stop + adj)
        elif sli.start > 0:
            sli = slice(sli.start - adj, sli.stop)
        else:
            sli = slice(sli.start, sli.stop - rem)

    return sli


def _ensure_integer_slice(sli):
    start = sli.start
    stop = sli.stop
    step = sli.step
    return slice(
        math.floor(start) if start is not None else None,
        math.ceil(stop) if stop is not None else None,
        math.floor(step) if step is not None else None
    )
