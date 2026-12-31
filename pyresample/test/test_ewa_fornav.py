#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Copyright (c) 2016-2019
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""Test EWA fornav module."""
import logging
import unittest

import numpy as np
import pytest

LOG = logging.getLogger(__name__)


class TestFornav(unittest.TestCase):
    """Test fornav resampling functions."""

    def test_fornav_swath_larger(self):
        """Test that a swath larger than the output grid fills the entire grid."""
        from pyresample.ewa import _fornav
        swath_shape = (1600, 3200)
        data_type = np.float32
        # Create a fake row and cols array
        rows = np.empty(swath_shape, dtype=np.float32)
        rows[:] = np.linspace(-500, 2500, 1600)[:, None]
        cols = np.empty(swath_shape, dtype=np.float32)
        cols[:] = np.linspace(-2500, 1500, 3200)
        rows_per_scan = 16
        # Create a fake data swath
        data = np.ones(swath_shape, dtype=data_type)
        out = np.empty((1000, 1000), dtype=data_type)

        grid_points_covered = _fornav.fornav_wrapper(cols, rows, (data,), (out,),
                                                     np.nan, np.nan, rows_per_scan)
        one_grid_points_covered = grid_points_covered[0]
        # The swath was larger than the grid, all of the grid should have
        # been covered by swath pixels
        self.assertEqual(one_grid_points_covered, out.size,
                         msg="Not all grid pixels were filled")
        # The swath was all 1s so there shouldn't be any non-1 values in the
        # output except outside the swath
        self.assertTrue(((out == 1) | np.isnan(out)).all(),
                        msg="Unexpected interpolation values were returned")

    def test_fornav_swath_wide_input(self):
        """Test that a swath with large input pixels on the left edge of the output."""
        from pyresample.ewa import _fornav
        swath_shape = (400, 800)
        data_type = np.float32
        # Create a fake row and cols array
        rows = np.empty(swath_shape, dtype=np.float32)
        rows[:] = np.linspace(-500, 500, 400)[:, None]
        cols = np.empty(swath_shape, dtype=np.float32)
        cols[:] = np.linspace(-500, 500, 800) + 0.5
        rows_per_scan = 16
        # Create a fake data swath
        data = np.ones(swath_shape, dtype=data_type)
        out = np.empty((800, 1000), dtype=data_type)

        grid_points_covered = _fornav.fornav_wrapper(cols, rows, (data,), (out,),
                                                     np.nan, np.nan, rows_per_scan)
        one_grid_points_covered = grid_points_covered[0]
        # the upper-left 500x500 square should be filled with 1s at least
        assert 500 * 500 <= one_grid_points_covered <= 505 * 505
        np.testing.assert_allclose(out[:500, :500], 1)

    def test_fornav_swath_smaller(self):
        """Test that a swath smaller than the output grid is entirely used."""
        from pyresample.ewa import _fornav
        swath_shape = (1600, 3200)
        data_type = np.float32
        # Create a fake row and cols array
        rows = np.empty(swath_shape, dtype=np.float32)
        rows[:] = np.linspace(500, 800, 1600)[:, None]
        cols = np.empty(swath_shape, dtype=np.float32)
        cols[:] = np.linspace(200, 600, 3200)
        rows_per_scan = 16
        # Create a fake data swath
        data = np.ones(swath_shape, dtype=data_type)
        out = np.empty((1000, 1000), dtype=data_type)

        grid_points_covered = _fornav.fornav_wrapper(cols, rows, (data,), (out,),
                                                     np.nan, np.nan, rows_per_scan)
        one_grid_points_covered = grid_points_covered[0]
        # The swath was smaller than the grid, make sure its whole area
        # was covered (percentage of grid rows/cols to overall size)
        self.assertAlmostEqual(one_grid_points_covered / float(out.size), 0.12, 2,
                               msg="Not all input swath pixels were used")
        # The swath was all 1s so there shouldn't be any non-1 values in the
        # output except outside the swath
        self.assertTrue(((out == 1) | np.isnan(out)).all(),
                        msg="Unexpected interpolation values were returned")

    def test_fornav_swath_smaller_int8(self):
        """Test that a swath smaller than the output grid is entirely used."""
        from pyresample.ewa import _fornav
        swath_shape = (1600, 3200)
        data_type = np.int8
        # Create a fake row and cols array
        rows = np.empty(swath_shape, dtype=np.float32)
        rows[:] = np.linspace(500, 800, 1600)[:, None]
        cols = np.empty(swath_shape, dtype=np.float32)
        cols[:] = np.linspace(200, 600, 3200)
        rows_per_scan = 16
        # Create a fake data swath
        data = np.ones(swath_shape, dtype=data_type)
        out = np.empty((1000, 1000), dtype=data_type)

        grid_points_covered = _fornav.fornav_wrapper(cols, rows, (data,), (out,),
                                                     -128, -128, rows_per_scan)
        one_grid_points_covered = grid_points_covered[0]
        # The swath was smaller than the grid, make sure its whole area
        # was covered (percentage of grid rows/cols to overall size)
        self.assertAlmostEqual(one_grid_points_covered / float(out.size), 0.12, 2,
                               msg="Not all input swath pixels were used")
        # The swath was all 1s so there shouldn't be any non-1 values in the
        # output except outside the swath
        # import ipdb; ipdb.set_trace()
        self.assertTrue(((out == 1) | (out == -128)).all(),
                        msg="Unexpected interpolation values were returned")

    def test_fornav_swath_one_scan_geo_nans(self):
        """Test that a swath treated as one large scan with NaNs in geolocation still succeeds."""
        from pyresample.ewa import _fornav
        swath_shape = (1600, 3200)
        data_type = np.float32
        # Create a fake row and cols array
        rows = np.empty(swath_shape, dtype=np.float32)
        rows[:] = np.linspace(500, 800, 1600)[:, None]
        cols = np.empty(swath_shape, dtype=np.float32)
        cols[:] = np.linspace(200, 600, 3200)
        rows[:10, :] = np.nan
        cols[:10, :] = np.nan
        rows_per_scan = rows.shape[0]
        # Create a fake data swath
        data = np.ones(swath_shape, dtype=data_type)
        out = np.empty((1000, 1000), dtype=data_type)

        grid_points_covered = _fornav.fornav_wrapper(cols, rows, (data,), (out,),
                                                     np.nan, np.nan, rows_per_scan)
        one_grid_points_covered = grid_points_covered[0]
        # The swath was smaller than the grid, make sure its whole area
        # was covered (percentage of grid rows/cols to overall size)
        self.assertAlmostEqual(one_grid_points_covered / float(out.size), 0.12, 2,
                               msg="Not all input swath pixels were used")
        # The swath was all 1s so there shouldn't be any non-1 values in the
        # output except outside the swath
        self.assertTrue(((out == 1) | np.isnan(out)).all(),
                        msg="Unexpected interpolation values were returned")


class TestFornavWrapper(unittest.TestCase):
    """Test the function wrapping the lower-level fornav code."""

    def test_fornav_swath_larger_float32(self):
        """Test that a swath larger than the output grid fills the entire grid."""
        from pyresample.ewa import fornav
        swath_shape = (1600, 3200)
        data_type = np.float32
        # Create a fake row and cols array
        rows = np.empty(swath_shape, dtype=np.float32)
        rows[:] = np.linspace(-500, 2500, 1600)[:, None]
        cols = np.empty(swath_shape, dtype=np.float32)
        cols[:] = np.linspace(-2500, 1500, 3200)
        # Create a fake data swath
        data = np.ones(swath_shape, dtype=data_type)
        out = np.empty((1000, 1000), dtype=data_type)
        # area can be None because `out` is specified
        area = None

        grid_points_covered, out_res = fornav(cols, rows, area, data,
                                              rows_per_scan=16, out=out)
        self.assertIs(out, out_res)
        # The swath was larger than the grid, all of the grid should have
        # been covered by swath pixels
        self.assertEqual(grid_points_covered, out.size,
                         msg="Not all grid pixels were filled")
        # The swath was all 1s so there shouldn't be any non-1 values in the
        # output except outside the swath
        self.assertTrue(((out == 1) | np.isnan(out)).all(),
                        msg="Unexpected interpolation values were returned")


def _partial_coverage_swath(dtype):
    """Create an all-ones swath that covers only part of a 1000x1000 grid.

    The right side of the grid is left uncovered so the output is guaranteed
    to contain fill pixels as well as data pixels.
    """
    swath_shape = (1600, 3200)
    rows = np.empty(swath_shape, dtype=np.float32)
    rows[:] = np.linspace(-500, 2500, swath_shape[0])[:, None]
    cols = np.empty(swath_shape, dtype=np.float32)
    cols[:] = np.linspace(-2500, 500, swath_shape[1])
    data = np.ones(swath_shape, dtype=dtype)
    out = np.empty((1000, 1000), dtype=dtype)
    return cols, rows, data, out


@pytest.mark.parametrize(
    ("dtype", "fill", "expected_fill"),
    [
        (np.int8, 0, 0),
        (np.int8, None, 127),
        (np.float32, 0.0, 0.0),
        (np.float32, None, np.nan),
        (np.float64, -999.0, -999.0),
        (np.float64, np.nan, np.nan),
    ],
)
def test_fornav_fill_used_in_output(dtype, fill, expected_fill):
    """Test that the user-supplied or default fill value is written to uncovered pixels (#689)."""
    from pyresample.ewa import fornav
    cols, rows, data, out = _partial_coverage_swath(dtype)

    grid_points_covered, out_res = fornav(cols, rows, None, data,
                                          rows_per_scan=16, fill=fill, out=out)

    assert out is out_res
    assert grid_points_covered > 0
    # The swath was all 1s so every grid cell is either data or the fill value
    is_fill = np.isnan(out) if np.isnan(expected_fill) else out == expected_fill
    assert ((out == 1) | is_fill).all(), "Output should only contain data and fill values"
    assert is_fill.any(), "Uncovered pixels should contain the fill value"


@pytest.mark.parametrize(
    ("dtype", "input_fill", "output_fill"),
    [
        (np.float32, -999.0, np.nan),
        (np.float64, -999.0, np.nan),
        (np.int8, -100, -128),
    ],
)
def test_fornav_input_fill_differs_from_output_fill(dtype, input_fill, output_fill):
    """Test that input fill pixels are excluded when input and output fill differ."""
    from pyresample.ewa import _fornav
    swath_shape = (400, 800)
    rows_per_scan = 16
    rows = np.empty(swath_shape, dtype=np.float32)
    rows[:] = np.linspace(-50, 350, swath_shape[0])[:, None]
    cols = np.empty(swath_shape, dtype=np.float32)
    cols[:] = np.linspace(-100, 500, swath_shape[1])
    data = np.ones(swath_shape, dtype=dtype)
    data[100:120, 200:260] = input_fill

    out = np.empty((300, 300), dtype=dtype)
    _fornav.fornav_wrapper(cols, rows, (data,), (out,), input_fill, output_fill, rows_per_scan)

    # The input fill pixels must not be averaged into the output: every grid
    # cell is either the swath value (1) or the output fill
    is_fill = np.isnan(out) if np.isnan(output_fill) else out == output_fill
    assert ((out == 1) | is_fill).all(), "Input fill was used as valid data"
    assert is_fill.any(), "Expected some output fill cells"


def _small_fornav_case(swath_shape=(4, 5), grid_shape=(3, 3), dtype=np.float32):
    """Build a small, self-consistent fornav input set covering the grid."""
    rows = np.empty(swath_shape, dtype=np.float32)
    rows[:] = np.linspace(-0.5, grid_shape[0] - 0.5, swath_shape[0])[:, None]
    cols = np.empty(swath_shape, dtype=np.float32)
    cols[:] = np.linspace(-0.5, grid_shape[1] - 0.5, swath_shape[1])
    data = np.ones(swath_shape, dtype=dtype)
    out = np.empty(grid_shape, dtype=dtype)
    return cols, rows, data, out


def test_fornav_wrapper_small_valid_case():
    """Test that the shape validation accepts consistent arrays."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case()
    valid = _fornav.fornav_wrapper(cols, rows, (data, data.copy()), (out, out.copy()), np.nan, np.nan, 2)
    assert len(valid) == 2
    assert valid[0] > 0


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("rows_shape", r"rows_array shape \(4, 4\) does not match cols_array shape \(4, 5\)"),
        ("input_shape", r"input_arrays\[0\] shape \(2, 5\) does not match cols_array"),
        ("second_input_shape", r"input_arrays\[1\] shape \(4, 6\) does not match cols_array"),
        ("input_ndim", r"input_arrays\[0\] must be 2-dimensional"),
        ("second_output_smaller",
         r"output_arrays\[1\] shape \(3, 3\) does not match output_arrays\[0\] shape \(5, 5\)"),
        ("output_ndim", r"output_arrays\[0\] must be 2-dimensional"),
        ("input_not_contiguous", "not C-contiguous"),
        ("output_not_contiguous", "not C-contiguous"),
    ],
)
def test_fornav_wrapper_rejects_inconsistent_arrays(case, match):
    """Test that mismatched array shapes raise instead of overrunning buffers (#809)."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case()
    inputs = (data, data.copy())
    outputs = (out, out.copy())
    if case == "rows_shape":
        rows = np.ascontiguousarray(rows[:, :4])
    elif case == "input_shape":
        inputs = (data[:2].copy(), data.copy())
    elif case == "second_input_shape":
        inputs = (data, np.ones((4, 6), dtype=data.dtype))
    elif case == "input_ndim":
        inputs = (data.ravel(), data.copy())
    elif case == "second_output_smaller":
        # The reporter's case: the grid size comes from the first output only
        cols, rows, data, _ = _small_fornav_case(swath_shape=(4, 5), grid_shape=(5, 5))
        inputs = (data, data.copy())
        outputs = (np.empty((5, 5), dtype=data.dtype), np.empty((3, 3), dtype=data.dtype))
    elif case == "output_ndim":
        outputs = (out.ravel(), out.copy())
    elif case == "input_not_contiguous":
        wide = np.ones((4, 10), dtype=data.dtype)
        inputs = (wide[:, ::2], data.copy())
    elif case == "output_not_contiguous":
        wide = np.empty((3, 6), dtype=out.dtype)
        outputs = (out, wide[:, ::2])

    with pytest.raises(ValueError, match=match):
        _fornav.fornav_wrapper(cols, rows, inputs, outputs, np.nan, np.nan, 2)


def test_fornav_weights_and_sums_wrapper_valid_case():
    """Test that the shape validation accepts consistent arrays."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case()
    weights = np.zeros(out.shape, dtype=np.float32)
    accums = np.zeros(out.shape, dtype=np.float32)
    assert _fornav.fornav_weights_and_sums_wrapper(cols, rows, data, weights, accums, np.nan, np.nan, 2)
    assert (weights > 0).any()


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("rows_shape", r"rows_array shape \(4, 4\) does not match cols_array"),
        ("input_shape", r"input_array shape \(2, 5\) does not match cols_array"),
        ("accums_shape", r"grid_accums shape \(2, 3\) does not match grid_weights shape \(3, 3\)"),
    ],
)
def test_fornav_weights_and_sums_wrapper_rejects_inconsistent_arrays(case, match):
    """Test that mismatched array shapes raise instead of overrunning buffers (#809)."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case()
    weights = np.zeros(out.shape, dtype=np.float32)
    accums = np.zeros(out.shape, dtype=np.float32)
    if case == "rows_shape":
        rows = np.ascontiguousarray(rows[:, :4])
    elif case == "input_shape":
        data = data[:2].copy()
    elif case == "accums_shape":
        accums = np.zeros((2, 3), dtype=np.float32)

    with pytest.raises(ValueError, match=match):
        _fornav.fornav_weights_and_sums_wrapper(cols, rows, data, weights, accums, np.nan, np.nan, 2)


@pytest.mark.parametrize(
    ("weights_shape", "accums_shape", "match"),
    [
        ((3, 3), (3, 3), None),
        ((2, 3), (3, 3), r"grid_weights shape \(2, 3\) does not match output_array shape \(3, 3\)"),
        ((3, 3), (3, 2), r"grid_accums shape \(3, 2\) does not match output_array shape \(3, 3\)"),
    ],
)
def test_write_grid_image_single_shape_validation(weights_shape, accums_shape, match):
    """Test that mismatched array shapes raise instead of overrunning buffers (#809)."""
    from pyresample.ewa import _fornav
    out = np.empty((3, 3), dtype=np.float32)
    weights = np.ones(weights_shape, dtype=np.float32)
    accums = np.full(accums_shape, 2.0, dtype=np.float32)
    if match is None:
        assert _fornav.write_grid_image_single(out, weights, accums, np.nan) == out.size
        np.testing.assert_allclose(out, 2.0)
        return
    with pytest.raises(ValueError, match=match):
        _fornav.write_grid_image_single(out, weights, accums, np.nan)


@pytest.mark.parametrize("swath_cols", [0, 1, 2])
def test_fornav_wrapper_rejects_narrow_swath(swath_cols):
    """Test that swaths too narrow for EWA raise instead of overrunning buffers (#810)."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case()
    cols = np.ascontiguousarray(cols[:, :swath_cols])
    rows = np.ascontiguousarray(rows[:, :swath_cols])
    data = np.ascontiguousarray(data[:, :swath_cols])
    with pytest.raises(ValueError, match="at least 3 columns wide"):
        _fornav.fornav_wrapper(cols, rows, (data,), (out,), np.nan, np.nan, 2)


@pytest.mark.parametrize("swath_cols", [0, 1, 2])
def test_fornav_weights_and_sums_wrapper_rejects_narrow_swath(swath_cols):
    """Test that swaths too narrow for EWA raise instead of overrunning buffers (#810)."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case()
    cols = np.ascontiguousarray(cols[:, :swath_cols])
    rows = np.ascontiguousarray(rows[:, :swath_cols])
    data = np.ascontiguousarray(data[:, :swath_cols])
    weights = np.zeros(out.shape, dtype=np.float32)
    accums = np.zeros(out.shape, dtype=np.float32)
    with pytest.raises(ValueError, match="at least 3 columns wide"):
        _fornav.fornav_weights_and_sums_wrapper(cols, rows, data, weights, accums, np.nan, np.nan, 2)


def test_fornav_wrapper_minimum_swath_width():
    """Test that the narrowest supported swath still resamples."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case(swath_shape=(4, 3), grid_shape=(3, 3))
    valid = _fornav.fornav_wrapper(cols, rows, (data,), (out,), np.nan, np.nan, 2)
    assert valid[0] > 0


@pytest.mark.parametrize("weight_count", [0, 1, 2**31 - 1, 2**31, 2**32 - 1])
def test_fornav_wrapper_rejects_invalid_weight_count(weight_count):
    """Test that out-of-range weight counts raise instead of overflowing the weight table (#807)."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case()
    with pytest.raises(ValueError, match="weight_count must be between 2 and"):
        _fornav.fornav_wrapper(cols, rows, (data,), (out,), np.nan, np.nan, 2, weight_count=weight_count)


@pytest.mark.parametrize("weight_count", [0, 1, 2**31 - 1, 2**31, 2**32 - 1])
def test_fornav_weights_and_sums_wrapper_rejects_invalid_weight_count(weight_count):
    """Test that out-of-range weight counts raise instead of overflowing the weight table (#807)."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case()
    weights = np.zeros(out.shape, dtype=np.float32)
    accums = np.zeros(out.shape, dtype=np.float32)
    with pytest.raises(ValueError, match="weight_count must be between 2 and"):
        _fornav.fornav_weights_and_sums_wrapper(cols, rows, data, weights, accums, np.nan, np.nan, 2,
                                                weight_count=weight_count)


def test_fornav_wrapper_small_weight_count():
    """Test that the smallest allowed weight count still resamples."""
    from pyresample.ewa import _fornav
    cols, rows, data, out = _small_fornav_case()
    valid = _fornav.fornav_wrapper(cols, rows, (data,), (out,), np.nan, np.nan, 2, weight_count=2)
    assert valid[0] > 0
