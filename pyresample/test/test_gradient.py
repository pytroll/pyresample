#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright (c) 2019

# Author(s):

#   Martin Raspaud <martin.raspaud@smhi.se>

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
"""Tests for the gradien search resampling."""

import logging
import unittest
import warnings
from unittest import mock

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from pyresample.area_config import create_area_def
from pyresample.geometry import AreaDefinition, SwathDefinition
from pyresample.gradient import (
    ResampleBlocksGradientSearchResampler,
    create_gradient_search_resampler,
    gradient_resampler_indices,
)


class TestRBGradientSearchResamplerArea2Area:
    """Test RBGradientSearchResampler for the Area to Area case."""

    def setup_method(self):
        """Set up the test case."""
        self.src_area = AreaDefinition('src', 'src area', None,
                                       {'ellps': 'WGS84', 'h': '35785831', 'proj': 'geos'},
                                       100, 100,
                                       (5550000.0, 5550000.0, -5550000.0, -5550000.0))

        self.dst_area = AreaDefinition('euro40', 'euro40', None,
                                       {'proj': 'stere', 'lon_0': 14.0,
                                        'lat_0': 90.0, 'lat_ts': 60.0,
                                        'ellps': 'bessel'},
                                       102, 102,
                                       (-2717181.7304994687, -5571048.14031214,
                                        1378818.2695005313, -1475048.1403121399))

        self.resampler = ResampleBlocksGradientSearchResampler(self.src_area, self.dst_area)

    def test_precompute_generates_indices(self):
        self.resampler.precompute()
        assert self.resampler.indices_xy.shape == (2, ) + self.dst_area.shape

    def test_resampler_accepts_only_dataarrays_if_not_2d(self):
        data = da.ones(self.src_area.shape + (1,), dtype=np.float64, chunks=40)
        self.resampler.precompute()
        with pytest.raises(TypeError):
            self.resampler.compute(data, method='bilinear').compute(scheduler='single-threaded')

    def test_resampler_returns_the_right_shape(self):
        data = xr.DataArray(da.ones((3, ) + self.src_area.shape,
                                    dtype=np.float64) *
                            np.array([1, 2, 3])[:, np.newaxis, np.newaxis],
                            dims=['bands', 'y', 'x'])
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear')
        assert res.shape == (3, ) + self.dst_area.shape

    def test_resampler_returns_a_dataarray(self):
        data = self.create_2d_src_data()
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear').compute(scheduler='single-threaded')
        assert isinstance(res, xr.DataArray)

    def test_resampler_returns_a_dataarray_with_correct_area_attribute(self):
        data = self.create_2d_src_data()
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear').compute(scheduler='single-threaded')
        assert res.attrs["area"] == self.dst_area

    def test_resampler_returns_a_dataarray_with_input_attributes(self):
        attrs = {"sky": "blue", "grass": "green"}
        data = self.create_2d_src_data(attrs)
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear').compute(scheduler='single-threaded')
        new_attrs = res.attrs.copy()
        new_attrs.pop("area")
        assert new_attrs == attrs

    def create_2d_src_data(self, attrs=None):
        data = xr.DataArray(da.ones(self.src_area.shape, dtype=np.float64),
                            dims=['y', 'x'], attrs=attrs)
        return data

    def test_resampler_returns_a_dataarray_with_input_dims(self):
        attrs = {"sky": "blue", "grass": "green"}
        data = self.create_2d_src_data(attrs)
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear').compute(scheduler='single-threaded')

        assert res.dims == data.dims

    def test_resampler_returns_a_dataarray_with_input_coords(self):
        attrs = {"sky": "blue", "grass": "green"}
        data = self.create_3d_rgb_src_data(attrs)
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear').compute(scheduler='single-threaded')

        assert all(res.coords["bands"] == data.coords["bands"])

    def create_3d_rgb_src_data(self, attrs=None):
        data = xr.DataArray(da.ones((3,) + self.src_area.shape, dtype=np.float64),
                            dims=["bands", 'y', 'x'], attrs=attrs,
                            coords={"bands": ["R", "G", "B"]})
        return data

    def test_resampler_returns_a_dataarray_with_correct_xy_coords(self):
        data = self.create_3d_rgb_src_data()
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear').compute(scheduler='single-threaded')

        assert all(res.coords["bands"] == data.coords["bands"])
        assert "x" in res.coords
        assert "y" in res.coords

    def test_resampler_can_take_random_dim_order(self):
        data = self.create_3d_rgb_src_data().transpose("x", "bands", "y")
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear').compute(scheduler='single-threaded')

        assert res.dims == data.dims

    def test_resampler_accepts_only_bilinear_or_nn(self):
        data = da.ones(self.src_area.shape, dtype=np.float64, chunks=40)
        self.resampler.precompute()
        with pytest.raises(ValueError):
            self.resampler.compute(data, method='bilinear_neighbour').compute(scheduler='single-threaded')

    def test_resample_area_to_area_2d(self):
        """Resample area to area, 2d."""
        data = self.create_2d_src_data()
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear').compute(scheduler='single-threaded')
        assert res.shape == self.dst_area.shape
        np.testing.assert_allclose(res, 1)

    def test_resample_area_to_area_2d_fill_value(self):
        """Resample area to area, 2d, use fill value."""
        data = self.create_2d_src_data()
        dst_area = AreaDefinition('outside', 'outside', None,
                                  {'proj': 'stere', 'lon_0': 180.0,
                                   'lat_0': 90.0, 'lat_ts': 60.0,
                                   'ellps': 'bessel'},
                                  102, 102,
                                  (-2717181.7304994687, -5571048.14031214,
                                   1378818.2695005313, -1475048.1403121399))
        self.resampler.target_geo_def = dst_area
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear',
            fill_value=2.0).compute(scheduler='single-threaded')
        assert res.shape == dst_area.shape
        np.testing.assert_allclose(res, 2.0)

    def test_resample_area_to_area_3d(self):
        """Resample area to area, 3d."""
        data = xr.DataArray(da.ones((3, ) + self.src_area.shape,
                                    dtype=np.float64) *
                            np.array([1, 2, 3])[:, np.newaxis, np.newaxis],
                            dims=['bands', 'y', 'x'])
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear').compute(scheduler='single-threaded')
        assert res.shape == (3, ) + self.dst_area.shape
        assert np.allclose(res[0, :, :], 1.0)
        assert np.allclose(res[1, :, :], 2.0)
        assert np.allclose(res[2, :, :], 3.0)

    def test_resample_area_to_area_does_not_flip_the_result(self):
        """Resample area to area, check that x and y aren't flipped."""
        data = xr.DataArray(da.arange(np.prod(self.src_area.shape), dtype=np.float64).reshape(self.src_area.shape),
                            dims=['y', 'x'])
        dst_area = create_area_def("epsg3035", "EPSG:3035", 10, 10,
                                   (2426378.0132, 1528101.2618,
                                    6293974.6215, 5446513.5222))

        self.resampler.target_geo_def = dst_area
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear',
            fill_value=2.0).compute(scheduler='single-threaded').values
        corners = (res[0, 0], res[0, -1], res[-1, -1], res[-1, 0])
        expected_corners = (9660.560479802409, 9548.105823664819, 8183.903753, 8285.489720486787)
        np.testing.assert_allclose(corners, expected_corners)
        assert res.shape == dst_area.shape

    def test_resample_area_to_area_bilinear(self):
        """Resample area to area and check result values for bilinear."""
        data = xr.DataArray(da.arange(np.prod(self.src_area.shape), dtype=np.float64).reshape(self.src_area.shape),
                            dims=['y', 'x'])
        dst_area = create_area_def("epsg3035", "EPSG:3035", 5, 5,
                                   (2426378.0132, 1528101.2618,
                                    6293974.6215, 5446513.5222))

        expected_resampled_data = [[9657.73659888, 9736.06994061, 9744.63765978, 9684.31222874, 9556.53097857],
                                   [9473.47091892, 9551.45304151, 9559.75772548, 9499.27398623, 9371.5132557],
                                   [9207.81468378, 9285.56859415, 9293.95955182, 9233.88183094, 9106.9076482],
                                   [8861.02653887, 8938.6220088, 8947.46145892, 8888.42994376, 8763.14315424],
                                   [8434.30749791, 8511.74525856, 8521.39324998, 8464.10968423, 8341.53220395]]

        self.resampler.target_geo_def = dst_area
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='bilinear',
            fill_value=2.0).compute(scheduler='single-threaded').values
        np.testing.assert_allclose(res, expected_resampled_data)
        assert res.shape == dst_area.shape

    def test_resample_area_to_area_nn(self):
        """Resample area to area and check result values for nn."""
        data = xr.DataArray(da.arange(np.prod(self.src_area.shape), dtype=np.float64).reshape(self.src_area.shape),
                            dims=['y', 'x'])
        dst_area = create_area_def("epsg3035", "EPSG:3035", 5, 5,
                                   (2426378.0132, 1528101.2618,
                                    6293974.6215, 5446513.5222))

        expected_resampled_data = [[9658., 9752., 9746., 9640., 9534.],
                                   [9457., 9551., 9545., 9539., 9333.],
                                   [9257., 9250., 9344., 9238., 9132.],
                                   [8856., 8949., 8943., 8936., 8730.],
                                   [8455., 8548., 8542., 8435., 8329.]]

        self.resampler.target_geo_def = dst_area
        self.resampler.precompute()
        res = self.resampler.compute(
            data, method='nn',
            fill_value=2.0).compute(scheduler='single-threaded').values
        np.testing.assert_allclose(res, expected_resampled_data)
        assert res.shape == dst_area.shape


class TestRBGradientSearchResamplerSwath2Area:
    """Test RBGradientSearchResampler for the Area to Swath case."""

    def setup_method(self):
        """Set up the test case."""
        lons, lats = np.meshgrid(np.linspace(0, 20, 100), np.linspace(45, 66, 100))
        self.src_swath = SwathDefinition(lons, lats, crs="WGS84")
        lons, lats = self.src_swath.get_lonlats(chunks=10)
        lons = xr.DataArray(lons, dims=["y", "x"])
        lats = xr.DataArray(lats, dims=["y", "x"])
        self.src_swath_dask = SwathDefinition(lons, lats)
        self.dst_area = AreaDefinition('euro40', 'euro40', None,
                                       {'proj': 'stere', 'lon_0': 14.0,
                                        'lat_0': 90.0, 'lat_ts': 60.0,
                                        'ellps': 'bessel'},
                                       102, 102,
                                       (-2717181.7304994687, -5571048.14031214,
                                        1378818.2695005313, -1475048.1403121399))

    @pytest.mark.parametrize("input_dtype", (np.float32, np.float64))
    def test_resample_swath_to_area_2d(self, input_dtype):
        """Resample swath to area, 2d."""
        swath_resampler = ResampleBlocksGradientSearchResampler(self.src_swath_dask, self.dst_area)

        data = xr.DataArray(da.ones(self.src_swath.shape, dtype=input_dtype),
                            dims=['y', 'x'])
        with np.errstate(invalid="ignore"):  # 'inf' space pixels cause runtime warnings
            swath_resampler.precompute()
            res_xr = swath_resampler.compute(data, method='bilinear')
            res_np = res_xr.compute(scheduler='single-threaded')

        assert res_xr.dtype == data.dtype
        assert res_np.dtype == data.dtype
        assert res_xr.shape == self.dst_area.shape
        assert res_np.shape == self.dst_area.shape
        assert type(res_xr) is type(data)
        assert type(res_xr.data) is type(data.data)
        assert not np.all(np.isnan(res_np))

    @pytest.mark.parametrize("input_dtype", (np.float32, np.float64))
    def test_resample_swath_to_area_3d(self, input_dtype):
        """Resample area to area, 3d."""
        swath_resampler = ResampleBlocksGradientSearchResampler(self.src_swath_dask, self.dst_area)

        data = xr.DataArray(da.ones((3, ) + self.src_swath.shape,
                                    dtype=input_dtype) *
                            np.array([1, 2, 3])[:, np.newaxis, np.newaxis],
                            dims=['bands', 'y', 'x'])
        with np.errstate(invalid="ignore"):  # 'inf' space pixels cause runtime warnings
            swath_resampler.precompute()
            res_xr = swath_resampler.compute(data, method='bilinear')
            res_np = res_xr.compute(scheduler='single-threaded')

        assert res_xr.dtype == data.dtype
        assert res_np.dtype == data.dtype
        assert res_xr.shape == (3, ) + self.dst_area.shape
        assert res_np.shape == (3, ) + self.dst_area.shape
        assert type(res_xr) is type(data)
        assert type(res_xr.data) is type(data.data)
        for i in range(res_np.shape[0]):
            arr = np.ravel(res_np[i, :, :])
            assert np.allclose(arr[np.isfinite(arr)], float(i + 1))


class TestRBGradientSearchResamplerArea2Swath:
    """Test RBGradientSearchResampler for the Area to Swath case."""

    def setup_method(self):
        """Set up the test case."""
        lons, lats = np.meshgrid(np.linspace(0, 20, 100), np.linspace(45, 66, 100))
        self.dst_swath = SwathDefinition(lons, lats, crs="WGS84")
        lons, lats = self.dst_swath.get_lonlats(chunks=10)
        lons = xr.DataArray(lons, dims=["y", "x"])
        lats = xr.DataArray(lats, dims=["y", "x"])
        self.dst_swath_dask = SwathDefinition(lons, lats)

        self.src_area = AreaDefinition('euro40', 'euro40', None,
                                       {'proj': 'stere', 'lon_0': 14.0,
                                        'lat_0': 90.0, 'lat_ts': 60.0,
                                        'ellps': 'bessel'},
                                       102, 102,
                                       (-2717181.7304994687, -5571048.14031214,
                                        1378818.2695005313, -1475048.1403121399))

    @pytest.mark.parametrize("input_dtype", (np.float32, np.float64))
    def test_resample_area_to_swath_2d(self, input_dtype):
        """Resample swath to area, 2d."""
        swath_resampler = create_gradient_search_resampler(self.src_area, self.dst_swath_dask)

        data = xr.DataArray(da.ones(self.src_area.shape, dtype=input_dtype),
                            dims=['y', 'x'])
        with np.errstate(invalid="ignore"):  # 'inf' space pixels cause runtime warnings
            swath_resampler.precompute()
            res_xr = swath_resampler.compute(data, method='bilinear')
            res_np = res_xr.compute(scheduler='single-threaded')

        assert res_xr.dtype == data.dtype
        assert res_np.dtype == data.dtype
        assert res_xr.shape == self.dst_swath.shape
        assert res_np.shape == self.dst_swath.shape
        assert type(res_xr) is type(data)
        assert type(res_xr.data) is type(data.data)
        assert not np.all(np.isnan(res_np))

    @pytest.mark.parametrize("input_dtype", (np.float32, np.float64))
    def test_resample_area_to_swath_3d(self, input_dtype):
        """Resample area to area, 3d."""
        swath_resampler = ResampleBlocksGradientSearchResampler(self.src_area, self.dst_swath_dask)

        data = xr.DataArray(da.ones((3, ) + self.src_area.shape,
                                    dtype=input_dtype) *
                            np.array([1, 2, 3])[:, np.newaxis, np.newaxis],
                            dims=['bands', 'y', 'x'])
        with np.errstate(invalid="ignore"):  # 'inf' space pixels cause runtime warnings
            swath_resampler.precompute()
            res_xr = swath_resampler.compute(data, method='bilinear')
            res_np = res_xr.compute(scheduler='single-threaded')

        assert res_xr.dtype == data.dtype
        assert res_np.dtype == data.dtype
        assert res_xr.shape == (3, ) + self.dst_swath.shape
        assert res_np.shape == (3, ) + self.dst_swath.shape
        assert type(res_xr) is type(data)
        assert type(res_xr.data) is type(data.data)
        for i in range(res_np.shape[0]):
            arr = np.ravel(res_np[i, :, :])
            assert np.allclose(arr[np.isfinite(arr)], float(i + 1))


class TestEnsureDataArray(unittest.TestCase):
    """Test the ensure_data_array decorator."""

    def test_decorator_converts_2d_array_to_dataarrays_if_needed(self):
        """Test that the decorator converts numpy or dask 2d arrays to dataarrays."""
        from pyresample.gradient import ensure_data_array
        data = da.ones((10, 10), dtype=np.float64, chunks=40)

        def fake_compute(arg1, data):
            assert isinstance(data, xr.DataArray)
            return data

        decorated = ensure_data_array(fake_compute)
        decorated('bla', data)

    def test_decorator_raises_exception_when_3d_array_is_passed(self):
        """Test that the decorator raises and exception when a 3d array is passed."""
        from pyresample.gradient import ensure_data_array
        data = da.ones((10, 10, 10), dtype=np.float64, chunks=40)

        def fake_compute(arg1, data):
            assert isinstance(data, xr.DataArray)
            return data

        decorated = ensure_data_array(fake_compute)
        with pytest.raises(TypeError):
            decorated('bla', data)

    def test_decorator_transposes_input_array(self):
        """Test that the decorator transposes dimensions to put y and x last."""
        from pyresample.gradient import ensure_data_array
        data = xr.DataArray(da.ones((10, 10, 10), dtype=np.float64, chunks=40),
                            dims=["x", "bands", "y"])

        def fake_compute(arg1, data):
            assert data.dims == ("bands", "y", "x")
            return data

        decorated = ensure_data_array(fake_compute)
        decorated('bla', data)


@mock.patch('pyresample.gradient.one_step_gradient_search')
def test_gradient_resample_data(one_step_gradient_search):
    """Test that one_step_gradient_search() is called with proper array shapes."""
    from pyresample.gradient import _gradient_resample_data

    ndim_3 = np.zeros((3, 3, 4))
    ndim_2a = np.zeros((3, 4))
    ndim_2b = np.zeros((8, 10))

    # One of the source arrays has wrong shape
    with pytest.raises(ValueError):
        _ = _gradient_resample_data(ndim_3, ndim_2a, ndim_2b, ndim_2a, ndim_2a,
                                    ndim_2a, ndim_2a, ndim_2b, ndim_2b)

    one_step_gradient_search.assert_not_called()

    # Data array has wrong shape
    with pytest.raises(ValueError):
        _ = _gradient_resample_data(ndim_2a, ndim_2a, ndim_2a, ndim_2a, ndim_2a,
                                    ndim_2a, ndim_2a, ndim_2b, ndim_2b)

    one_step_gradient_search.assert_not_called()

    # The destination x and y arrays have different shapes
    with pytest.raises(ValueError):
        _ = _gradient_resample_data(ndim_3, ndim_2a, ndim_2a, ndim_2a, ndim_2a,
                                    ndim_2a, ndim_2a, ndim_2b, ndim_2a)

    one_step_gradient_search.assert_not_called()

    # Correct shapes are given
    _ = _gradient_resample_data(ndim_3, ndim_2a, ndim_2a, ndim_2a, ndim_2a,
                                ndim_2a, ndim_2a, ndim_2b, ndim_2b)
    one_step_gradient_search.assert_called_once()


@mock.patch('pyresample.gradient.dask.delayed')
@mock.patch('pyresample.gradient._concatenate_chunks')
@mock.patch('pyresample.gradient.da')
def test_parallel_gradient_search(dask_da, _concatenate_chunks, delayed):
    """Test calling parallel_gradient_search()."""
    from pyresample.gradient import parallel_gradient_search

    def mock_cc(chunks):
        """Return the input."""
        return chunks

    _concatenate_chunks.side_effect = mock_cc

    # Mismatch in number of bands raises ValueError
    data = [np.zeros((1, 5, 5)), np.zeros((2, 5, 5))]
    try:
        parallel_gradient_search(data, None, None, None, None,
                                 None, None, None, None, None, None)
        raise
    except ValueError:
        pass

    data = [np.zeros((1, 5, 4)), np.ones((1, 5, 4)), None, None]
    src_x, src_y = [1, 2, 3, 4], [4, 5, 6, 4]
    # dst_x is used to check the target area shape, so needs "valid"
    # data.  The last values shouldn't matter as data[-2:] are None
    # and should be skipped.
    dst_x = [np.zeros((5, 5)), np.zeros((5, 5)), 'foo', 'bar']
    dst_y = [1, 2, 3, 4]
    src_gradient_xl, src_gradient_xp = [1, 2, None, None], [1, 2, None, None]
    src_gradient_yl, src_gradient_yp = [1, 2, None, None], [1, 2, None, None]
    # Destination slices are used only for padding, so the first two
    # None values shouldn't raise errors
    dst_slices = [None, None, [1, 2, 1, 3], [1, 3, 1, 4]]
    # The first two chunks have the same target location, same for the two last
    dst_mosaic_locations = [(0, 0), (0, 0), (0, 1), (0, 1)]

    res = parallel_gradient_search(data, src_x, src_y, dst_x, dst_y,
                                   src_gradient_xl, src_gradient_xp,
                                   src_gradient_yl, src_gradient_yp,
                                   dst_mosaic_locations, dst_slices,
                                   method='foo')
    assert len(res[(0, 0)]) == 2
    # The second padding shouldn't be in the chunks[(0, 1)] list
    assert len(res[(0, 1)]) == 1
    _concatenate_chunks.assert_called_with(res)
    # Two padding arrays
    assert dask_da.full.call_count == 2
    assert mock.call((1, 1, 2), np.nan) in dask_da.full.mock_calls
    assert mock.call((1, 2, 3), np.nan) in dask_da.full.mock_calls
    # Two resample calls
    assert dask_da.from_delayed.call_count == 2
    # The _gradient_resample_data() function has been delayed twice
    assert '_gradient_resample_data' in str(delayed.mock_calls[0])
    assert '_gradient_resample_data' in str(delayed.mock_calls[2])
    assert str(mock.call()(data[0],
                           src_x[0], src_y[0],
                           src_gradient_xl[0], src_gradient_xp[0],
                           src_gradient_yl[0], src_gradient_yp[0],
                           dst_x[0], dst_y[0],
                           method='foo')) == str(delayed.mock_calls[1])
    assert str(mock.call()(data[1],
                           src_x[1], src_y[1],
                           src_gradient_xl[1], src_gradient_xp[1],
                           src_gradient_yl[1], src_gradient_yp[1],
                           dst_x[1], dst_y[1],
                           method='foo')) == str(delayed.mock_calls[3])


def test_concatenate_chunks():
    """Test chunk concatenation for correct results."""
    from pyresample.gradient import _concatenate_chunks

    # 1-band image
    chunks = {(0, 0): [np.ones((1, 5, 4)), np.zeros((1, 5, 4))],
              (1, 0): [np.zeros((1, 5, 2))],
              (1, 1): [np.full((1, 3, 2), 0.5)],
              (0, 1): [np.full((1, 3, 4), -1)]}
    res = _concatenate_chunks(chunks).compute(scheduler='single-threaded')
    assert np.all(res[0, :5, :4] == 1.0)
    assert np.all(res[0, :5, 4:] == 0.0)
    assert np.all(res[0, 5:, :4] == -1.0)
    assert np.all(res[0, 5:, 4:] == 0.5)
    assert res.shape == (1, 8, 6)

    # 3-band image
    chunks = {(0, 0): [np.ones((3, 5, 4)), np.zeros((3, 5, 4))],
              (1, 0): [np.zeros((3, 5, 2))],
              (1, 1): [np.full((3, 3, 2), 0.5)],
              (0, 1): [np.full((3, 3, 4), -1)]}
    res = _concatenate_chunks(chunks).compute(scheduler='single-threaded')
    assert np.all(res[:, :5, :4] == 1.0)
    assert np.all(res[:, :5, 4:] == 0.0)
    assert np.all(res[:, 5:, :4] == -1.0)
    assert np.all(res[:, 5:, 4:] == 0.5)
    assert res.shape == (3, 8, 6)


class TestGradientCython():
    """Test the core gradient features."""

    def setup_method(self):
        """Set up the test case."""
        self.src_x, self.src_y = np.meshgrid(range(10), range(10))

        self.xl, self.xp = np.gradient(self.src_x)
        self.yl, self.yp = np.gradient(self.src_y)

        self.dst_x = np.array([[1.5, 1.99999, 2.7],
                               [1.6, 2.0, 2.8],
                               [1.7, 2.3, 2.9]]) + 5

        self.dst_y = np.array([[1.1, 1.3, 1.5],
                               [2.1, 2.3, 2.5],
                               [2.8, 2.9, 3.0]]) + 5

    def test_index_search_works(self):
        """Test that index search works."""
        from pyresample.gradient._gradient_search import one_step_gradient_indices
        res_x, res_y = one_step_gradient_indices(self.src_x.astype(float),
                                                 self.src_y.astype(float),
                                                 self.xl, self.xp, self.yl, self.yp,
                                                 self.dst_x, self.dst_y)
        np.testing.assert_allclose(res_x, self.dst_x)
        np.testing.assert_allclose(res_y, self.dst_y)

    def test_index_search_with_data_requested_outside_bottom_right_boundary(self):
        """Test index search with data requested outside bottom right boundary."""
        from pyresample.gradient._gradient_search import one_step_gradient_indices
        self.dst_x += 2
        self.dst_y += 2
        expected_x = np.full([3, 3], np.nan)
        expected_x[0, 0] = 8.5
        expected_x[0, 1] = 8.99999
        expected_y = np.full([3, 3], np.nan)
        expected_y[0, 0] = 8.1
        expected_y[0, 1] = 8.3
        res_x, res_y = one_step_gradient_indices(self.src_x.astype(float),
                                                 self.src_y.astype(float),
                                                 self.xl, self.xp, self.yl, self.yp,
                                                 self.dst_x, self.dst_y)
        np.testing.assert_allclose(res_x, expected_x)
        np.testing.assert_allclose(res_y, expected_y)

    def test_index_search_with_data_requested_outside_top_left_boundary(self):
        """Test index search with data requested outside top left boundary."""
        from pyresample.gradient._gradient_search import one_step_gradient_indices
        self.dst_x -= 7
        self.dst_y -= 7
        expected_x = np.copy(self.dst_x)
        expected_x[:, 0] = np.nan
        expected_x[0, :] = np.nan
        expected_y = np.copy(self.dst_y)
        expected_y[0, :] = np.nan
        expected_y[:, 0] = np.nan
        res_x, res_y = one_step_gradient_indices(self.src_x.astype(float),
                                                 self.src_y.astype(float),
                                                 self.xl, self.xp, self.yl, self.yp,
                                                 self.dst_x, self.dst_y)
        np.testing.assert_allclose(res_x, expected_x)
        np.testing.assert_allclose(res_y, expected_y)

    def test_index_search_accepts_read_only_broadcast_arrays(self):
        """Test that index search accepts read-only arrays with zero strides."""
        from pyresample.gradient._gradient_search import one_step_gradient_indices
        shape = self.src_x.shape
        src_x = np.broadcast_to(np.arange(10.0)[np.newaxis, :], shape)
        src_y = np.broadcast_to(np.arange(10.0)[:, np.newaxis], shape)
        zeros = np.broadcast_to(0.0, shape)
        ones = np.broadcast_to(1.0, shape)
        dst_x = self.dst_x.copy()
        dst_y = self.dst_y.copy()
        dst_x.flags.writeable = False
        dst_y.flags.writeable = False
        res_x, res_y = one_step_gradient_indices(src_x, src_y, zeros, ones, ones, zeros, dst_x, dst_y)
        np.testing.assert_allclose(res_x, self.dst_x)
        np.testing.assert_allclose(res_y, self.dst_y)


def test_area_source_coordinates_and_gradients_are_not_computed_in_2d(create_test_area):
    """Test that area source coordinates and gradients are identical to the full 2D computation, but not in 2D."""
    from pyresample.gradient import _get_coordinates_in_same_projection
    src_area = create_test_area({'ellps': 'WGS84', 'h': '35785831', 'proj': 'geos'},
                                50, 40, (5550000.0, 5550000.0, -5550000.0, -5550000.0))
    dst_area = create_test_area({'proj': 'stere', 'lon_0': 14.0, 'lat_0': 90.0, 'lat_ts': 60.0, 'ellps': 'bessel'},
                                20, 30, (-2717181.7304994687, -5571048.14031214,
                                         1378818.2695005313, -1475048.1403121399))

    _, src_gradients, src_coords = _get_coordinates_in_same_projection(src_area, dst_area)

    expected_x, expected_y = src_area.get_proj_coords()
    expected_xl, expected_xp = np.gradient(expected_x, axis=[0, 1])
    expected_yl, expected_yp = np.gradient(expected_y, axis=[0, 1])
    expected = (expected_x, expected_y, expected_xl, expected_xp, expected_yl, expected_yp)
    for res, exp in zip(src_coords + src_gradients, expected, strict=True):
        np.testing.assert_array_equal(res, exp)
        assert res.strides[0] == 0 or res.strides[1] == 0


def test_resampling_geos_edge_to_mercator():
    """Test that projecting the edges of geos onto a mercator area does not produce unnecessary NaNs."""
    source_area = AreaDefinition.from_extent(area_id="side",
                                             projection={'ellps': 'WGS84', 'h': '35786400', 'lon_0': '0',
                                                         'no_defs': 'None', 'proj': 'geos', 'type': 'crs',
                                                         'units': 'm', 'x_0': '0', 'y_0': '0'},
                                             area_extent=(-2483999.9974, 5121999.9947, -1739999.9982, 4809999.995),
                                             shape=(156, 372))
    dest_area = AreaDefinition.from_extent(area_id="dest",
                                           projection={'a': '6378137', 'b': '6378137', 'k': '1', 'lat_ts': '0',
                                                       'lon_0': '0', 'nadgrids': '@null', 'no_defs': 'None',
                                                       'proj': 'merc', 'type': 'crs', 'units': 'm', 'wktext': 'None',
                                                       'x_0': '0', 'y_0': '0'},
                                           area_extent=(-7800000.0, 8595618.56, -6073037.8378, 10321713.92),
                                           shape=(512, 512))

    res = gradient_resampler_indices(source_area, dest_area, fill_value=np.nan)
    assert not np.any(np.isnan(res[:, :, -1]))


class TestIndicesCaching:
    """Test the on-disk caching of the gradient search indices."""

    @pytest.fixture(autouse=True)
    def _small_chunks(self, monkeypatch):
        """Use small chunks so that the target is split in several blocks."""
        monkeypatch.setattr("pyresample.gradient.CHUNK_SIZE", 40)

    @pytest.fixture
    def src_area(self, create_test_area):
        """Create a geostationary source area."""
        return create_test_area({'ellps': 'WGS84', 'h': '35785831', 'proj': 'geos'},
                                100, 100, (5550000.0, 5550000.0, -5550000.0, -5550000.0))

    @pytest.fixture
    def dst_area(self, create_test_area):
        """Create a stereographic target area."""
        return create_test_area({'proj': 'stere', 'lon_0': 14.0, 'lat_0': 90.0, 'lat_ts': 60.0, 'ellps': 'bessel'},
                                102, 97, (-2717181.7304994687, -5571048.14031214,
                                          1378818.2695005313, -1475048.1403121399))

    @pytest.fixture
    def data(self, src_area):
        """Create source data."""
        return xr.DataArray(da.from_array(np.arange(np.prod(src_area.shape), dtype=np.float64).reshape(src_area.shape),
                                          chunks=40), dims=("y", "x"))

    @staticmethod
    def _cache_entries(cache_dir):
        return sorted(cache_dir.glob("resampling_luts/gradient_search_indices_v*/*.zarr"))

    @staticmethod
    def _resample(src_area, dst_area, data, **kwargs):
        resampler = create_gradient_search_resampler(src_area, dst_area)
        return resampler.resample(data, **kwargs).values

    def test_caching_is_disabled_by_default(self, src_area, dst_area, data, tmp_path):
        import pyresample

        with pyresample.config.set(cache_dir=tmp_path):
            self._resample(src_area, dst_area, data)

        assert not self._cache_entries(tmp_path)

    @pytest.mark.parametrize("method", ["bilinear", "nn"])
    def test_cached_results_equal_uncached(self, src_area, dst_area, data, tmp_path, method):
        import pyresample

        expected = self._resample(src_area, dst_area, data, method=method)
        with pyresample.config.set(cache_resampling_luts=True, cache_dir=tmp_path):
            cold = self._resample(src_area, dst_area, data, method=method)
            assert len(self._cache_entries(tmp_path)) == 1
            warm = self._resample(src_area, dst_area, data, method=method)

        assert not np.all(np.isnan(expected))
        np.testing.assert_array_equal(cold, expected)
        np.testing.assert_array_equal(warm, expected)

    def test_cached_indices_are_chunked_like_uncached(self, src_area, dst_area, tmp_path):
        import pyresample

        with pyresample.config.set(cache_resampling_luts=True, cache_dir=tmp_path):
            resampler = create_gradient_search_resampler(src_area, dst_area)
            resampler.precompute()

        assert resampler.indices_xy.chunks == ((2,), (40, 40, 17), (40, 40, 22))

    def test_warm_cache_is_read_lazily_without_searching(self, src_area, dst_area, tmp_path):
        import pyresample
        from pyresample.test.utils import assert_maximum_dask_computes

        with pyresample.config.set(cache_resampling_luts=True, cache_dir=tmp_path):
            create_gradient_search_resampler(src_area, dst_area).precompute()
            resampler = create_gradient_search_resampler(src_area, dst_area)
            with mock.patch("pyresample.gradient.gradient_resampler_indices") as search, \
                    assert_maximum_dask_computes(0):
                resampler.precompute()
            resampler.indices_xy.compute()

        search.assert_not_called()

    def test_each_source_resolution_and_extent_has_its_own_cache(self, src_area, dst_area, create_test_area,
                                                                  tmp_path):
        import pyresample

        high_res_src_area = create_test_area(src_area.crs, 200, 200, src_area.area_extent)
        with pyresample.config.set(cache_resampling_luts=True, cache_dir=tmp_path):
            create_gradient_search_resampler(src_area, dst_area).precompute()
            create_gradient_search_resampler(high_res_src_area, dst_area).precompute()
            create_gradient_search_resampler(src_area[10:60, 20:80], dst_area).precompute()
            create_gradient_search_resampler(src_area, dst_area).precompute()

        assert len(self._cache_entries(tmp_path)) == 3

    def test_cache_depends_on_chunk_size(self, src_area, dst_area, tmp_path, monkeypatch):
        import pyresample

        with pyresample.config.set(cache_resampling_luts=True, cache_dir=tmp_path):
            create_gradient_search_resampler(src_area, dst_area).precompute()
            monkeypatch.setattr("pyresample.gradient.CHUNK_SIZE", 50)
            create_gradient_search_resampler(src_area, dst_area).precompute()

        assert len(self._cache_entries(tmp_path)) == 2

    def test_cache_dir_kwarg_enables_caching(self, src_area, dst_area, data, tmp_path):
        expected = self._resample(src_area, dst_area, data)
        cold = self._resample(src_area, dst_area, data, cache_dir=tmp_path)
        assert len(self._cache_entries(tmp_path)) == 1
        warm = self._resample(src_area, dst_area, data, cache_dir=tmp_path)

        np.testing.assert_array_equal(cold, expected)
        np.testing.assert_array_equal(warm, expected)

    def test_cache_dir_kwarg_overrides_config(self, src_area, dst_area, data, tmp_path):
        import pyresample

        config_dir = tmp_path / "config"
        kwarg_dir = tmp_path / "kwarg"
        with pyresample.config.set(cache_resampling_luts=True, cache_dir=config_dir):
            self._resample(src_area, dst_area, data, cache_dir=kwarg_dir)

        assert len(self._cache_entries(kwarg_dir)) == 1
        assert not self._cache_entries(config_dir)

    @pytest.mark.parametrize("as_factory", [True, False])
    def test_cache_kwarg_enables_caching(self, src_area, dst_area, data, tmp_path, as_factory):
        from pyresample.cache import ZarrCacheFactory

        cache = ZarrCacheFactory(tmp_path) if as_factory else str(tmp_path)
        expected = self._resample(src_area, dst_area, data)
        cold = self._resample(src_area, dst_area, data, cache=cache)
        assert len(self._cache_entries(tmp_path)) == 1
        warm = self._resample(src_area, dst_area, data, cache=cache)

        np.testing.assert_array_equal(cold, expected)
        np.testing.assert_array_equal(warm, expected)

    def test_cache_dir_kwarg_overrides_cache_kwarg(self, src_area, dst_area, data, tmp_path):
        from pyresample.cache import ZarrCacheFactory

        factory_dir = tmp_path / "factory"
        kwarg_dir = tmp_path / "kwarg"
        self._resample(src_area, dst_area, data, cache=ZarrCacheFactory(factory_dir), cache_dir=kwarg_dir)

        assert len(self._cache_entries(kwarg_dir)) == 1
        assert not self._cache_entries(factory_dir)

    def test_custom_cache_implementing_the_protocols(self, src_area, dst_area, data):
        from pyresample.cache import CacheFactory, LUTCache

        class MemoryCache:
            def __init__(self, namespace, version):
                self.namespace = namespace
                self.version = version
                self.entries = {}

            def load(self, key, chunks=None):
                if key not in self.entries:
                    return None
                return {name: da.from_array(arr, chunks=chunks[name]) for name, arr in self.entries[key].items()}

            def save(self, key, arrays, description=None):
                self.entries[key] = {name: np.asarray(arr) for name, arr in arrays.items()}

            def location(self, key):
                return f"memory:{self.namespace}/{key}"

        class MemoryCacheFactory:
            def __init__(self):
                self.caches = {}

            def get_cache_namespace(self, namespace, version):
                return self.caches.setdefault((namespace, version), MemoryCache(namespace, version))

        factory = MemoryCacheFactory()
        assert isinstance(factory, CacheFactory)
        assert isinstance(MemoryCache("ns", "1"), LUTCache)

        expected = self._resample(src_area, dst_area, data)
        cold = self._resample(src_area, dst_area, data, cache=factory)
        resampler = create_gradient_search_resampler(src_area, dst_area)
        with mock.patch("pyresample.gradient.gradient_resampler_indices") as search:
            warm = resampler.resample(data, cache=factory).values

        search.assert_not_called()
        assert list(factory.caches) == [("gradient_search_indices", "1")]
        assert len(factory.caches[("gradient_search_indices", "1")].entries) == 1
        np.testing.assert_array_equal(cold, expected)
        np.testing.assert_array_equal(warm, expected)

    def test_unreadable_cache_falls_back_to_uncached_indices(self, src_area, dst_area, data, tmp_path, caplog):
        from pyresample._caching import ZarrCache
        from pyresample.gradient import ResampleBlocksGradientSearchResampler

        expected = self._resample(src_area, dst_area, data)
        get_indices = ResampleBlocksGradientSearchResampler._get_indices
        with mock.patch.object(ZarrCache, "load", return_value=None), \
                mock.patch.object(ResampleBlocksGradientSearchResampler, "_get_indices", autospec=True,
                                  side_effect=get_indices) as get_indices_mock, \
                caplog.at_level(logging.WARNING, logger="pyresample.gradient"):
            result = self._resample(src_area, dst_area, data, cache_dir=tmp_path)

        assert len(self._cache_entries(tmp_path)) == 1
        assert get_indices_mock.call_count == 1
        assert "using uncached indices" in caplog.text
        np.testing.assert_array_equal(result, expected)

    def test_cache_dir_kwarg_with_swath_source_is_not_cached(self, dst_area, tmp_path):
        lons, lats = np.meshgrid(np.linspace(0, 20, 50), np.linspace(45, 66, 50))
        src_swath = SwathDefinition(xr.DataArray(da.from_array(lons, chunks=25), dims=["y", "x"]),
                                    xr.DataArray(da.from_array(lats, chunks=25), dims=["y", "x"]))
        data = xr.DataArray(da.ones(src_swath.shape, chunks=25), dims=["y", "x"])
        with np.errstate(invalid="ignore"):
            self._resample(src_swath, dst_area, data, cache_dir=tmp_path)

        assert not self._cache_entries(tmp_path)

    def test_cache_entry_describes_its_inputs(self, src_area, dst_area, tmp_path):
        import pyresample
        from pyresample.cache import ZarrCacheFactory
        from pyresample.gradient import _CACHE_NAMESPACE, _CACHE_VERSION

        with pyresample.config.set(cache_resampling_luts=True, cache_dir=tmp_path):
            create_gradient_search_resampler(src_area, dst_area).precompute()
            key = self._cache_entries(tmp_path)[0].stem
            attrs = ZarrCacheFactory(tmp_path).get_cache_namespace(_CACHE_NAMESPACE, _CACHE_VERSION).get_attrs(key)

        assert attrs["namespace"] == "gradient_search_indices"
        assert attrs["version"] == _CACHE_VERSION
        assert attrs["pyresample_version"] == pyresample.__version__
        description = attrs["description"]
        assert description["source_area"]["shape"] == [100, 100]
        assert description["source_area"]["area_extent"] == list(src_area.area_extent)
        assert description["source_area"]["crs"] == src_area.crs.to_string()
        assert description["target_area"]["shape"] == [97, 102]
        assert description["target_area"]["crs"] == dst_area.crs.to_string()
        assert description["chunks"] == [[2], [40, 40, 17], [40, 40, 22]]

    def test_indices_are_pinned_to_cache_version(self, monkeypatch):
        """Test that the gradient search indices haven't changed without bumping the cache version.

        Cached indices are only invalidated by bumping ``_CACHE_VERSION`` in
        ``pyresample/gradient/__init__.py``. If this test fails because the gradient search now
        gives different indices, bump that version and add the new expected indices under the new
        version below. Otherwise stale indices would be used from existing caches.
        """
        from pyresample import create_area_def
        from pyresample.gradient import _CACHE_VERSION

        expected_indices_per_version = {
            "1": np.array([[[12.3748194529, 11.1028309224, np.nan, np.nan, 7.1510063214],
                          [11.944121804, 10.678033514, 9.3687647848, 8.053810989, 6.7713737086],
                          [11.493450681, 10.2511344912, 8.9715568874, 7.690574342, 6.4444497933],
                          [11.0427163576, 9.8401339011, 8.6065743979, 7.3753976172, 6.1801066105]],
                         [[18.4953867523, 18.8665297443, np.nan, np.nan, 18.892921385],
                          [18.0612871937, 18.4206117821, 18.608960181, 18.617187393, 18.4464114872],
                          [17.3830060182, 17.7219722328, 17.8999937032, 17.9086966039, 17.7491561407],
                          [16.5037174865, 16.8158806745, 16.9805534164, 16.9903349505, 16.8461785165]]]),
        }
        monkeypatch.setattr("pyresample.gradient.CHUNK_SIZE", 1024)
        src_area = create_area_def("src", {'ellps': 'WGS84', 'h': '35785831', 'proj': 'geos'}, shape=(20, 20),
                                   area_extent=(5550000.0, 5550000.0, -5550000.0, -5550000.0))
        dst_area = create_area_def("dst", {'proj': 'stere', 'lon_0': 14.0, 'lat_0': 90.0, 'lat_ts': 60.0,
                                           'ellps': 'bessel'},
                                   shape=(4, 5), area_extent=(-2717181.73, -5571048.14, 1378818.27, -1475048.14))
        resampler = create_gradient_search_resampler(src_area, dst_area)
        resampler.precompute()

        assert _CACHE_VERSION in expected_indices_per_version, \
            "Add the expected indices for the new cache version"
        np.testing.assert_allclose(resampler.indices_xy.compute(),
                                   expected_indices_per_version[_CACHE_VERSION], rtol=1e-6)

    def test_swath_source_is_not_cached(self, dst_area, tmp_path):
        import pyresample

        lons, lats = np.meshgrid(np.linspace(0, 20, 50), np.linspace(45, 66, 50))
        lons = xr.DataArray(da.from_array(lons, chunks=25), dims=["y", "x"])
        lats = xr.DataArray(da.from_array(lats, chunks=25), dims=["y", "x"])
        src_swath = SwathDefinition(lons, lats)
        data = xr.DataArray(da.ones(src_swath.shape, chunks=25), dims=["y", "x"])
        with pyresample.config.set(cache_resampling_luts=True, cache_dir=tmp_path), np.errstate(invalid="ignore"):
            self._resample(src_swath, dst_area, data)

        assert not self._cache_entries(tmp_path)
