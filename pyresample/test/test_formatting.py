#!/usr/bin/env python

# Copyright (C) 2010-2022 Pyresample developers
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
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""Test html formatting."""

import unittest.mock as mock
from unittest.mock import ANY

import pytest

import pyresample
from pyresample._formatting_html import area_repr, plot_area_def, swath_area_attrs_section

from .test_geometry.test_swath import _gen_swath_def_numpy, _gen_swath_def_xarray_dask


@pytest.mark.parametrize("format", ["svg", "png", None])
@pytest.mark.parametrize("features", [None, ("coastline",)])
def test_plot_area_def_w_area_def(area_def_stere_source, format, features):  # noqa F811
    """Test AreaDefinition plotting as svg/png."""
    area = area_def_stere_source

    with mock.patch('matplotlib.pyplot.savefig') as mock_savefig, \
            mock.patch('matplotlib.pyplot.show') as mock_show_plot:
        plot_area_def(area, fmt=format)
        if format is None:
            mock_show_plot.assert_called_once()
            mock_savefig.assert_not_called()
        else:
            mock_show_plot.assert_not_called()
            mock_savefig.asser_called_with(ANY, format=format, bbox_inches="tight")


def test_plot_area_def_w_swath_def(create_test_swath):
    """Test SwathDefinition plotting."""
    swath_def = _gen_swath_def_numpy(create_test_swath)

    with mock.patch('matplotlib.pyplot.savefig') as mock_savefig:
        plot_area_def(swath_def, fmt="svg")
        mock_savefig.assert_called_with(ANY, format="svg", bbox_inches="tight")


def test_area_def_cartopy_missing(monkeypatch, area_def_stere_source):  # noqa F811
    """Test missing cartopy installation."""
    with monkeypatch.context() as m:
        m.setattr(pyresample._formatting_html, "cartopy", None)

        area = area_def_stere_source
        assert "Note: If cartopy is installed a display of the area can be seen here" in area._repr_html_()


def test_area_def_cartopy_installed(area_def_stere_source):  # noqa F811
    """Test cartopy installed."""
    area = area_def_stere_source
    assert "Note: If cartopy is installed a display of the area can be seen here" not in area._repr_html_()


def test_area_repr_custom_map(area_def_stere_source):  # noqa F811
    """Test custom map section of area repr."""
    area = area_def_stere_source
    res = area_repr(area, include_header=False, include_static_files=False,
                    map_content="TEST")
    assert "TEST" in res


def test_area_repr_w_static_files(area_def_stere_source):  # noqa F811
    """Test area representation with static files (css/icons) included."""
    area_def = area_def_stere_source
    res = area_repr(area_def)
    assert "<style>" in res


def test_area_repr_wo_static_files(area_def_stere_source):  # noqa F811
    """Test area representation without static files (css/icons) included."""
    area_def = area_def_stere_source
    res = area_repr(area_def, include_static_files=False)
    assert "<style>" not in res


def test_swath_area_attrs_section_w_numpy(create_test_swath):
    """Test SwathDefinition attrs section with numpy lons/lats."""
    swath_def = _gen_swath_def_numpy(create_test_swath)
    res = swath_area_attrs_section(swath_def)
    assert "class=\'xr-text-repr-fallback\'" not in res


def test_swath_area_attrs_section_w_xarray(create_test_swath):
    """Test SwathDefinition attrs section with xarray lons/lats."""
    swath_def = _gen_swath_def_xarray_dask(create_test_swath)
    res = swath_area_attrs_section(swath_def)
    assert "class=\'xr-text-repr-fallback\'" in res


def test_area_repr_escapes_user_strings():
    """Test that area name, description, and projection are HTML-escaped."""
    from pyresample.geometry import AreaDefinition
    area_id = "<script>alert(1)</script>"
    description = "<img src=x onerror=alert(1)>"
    area_def = AreaDefinition(area_id, description, "",
                              {"proj": "merc", "lon_0": 0, "units": "m", "ellps": "WGS84"},
                              10, 10, (-1000.0, -1000.0, 1000.0, 1000.0))
    res = area_repr(area_def, include_static_files=False, map_content="")
    assert area_id not in res
    assert description not in res
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in res
    assert "&lt;img src=x onerror=alert(1)&gt;" in res


def test_swath_area_attrs_section_escapes_sensor(create_test_swath):
    """Test that the swath sensor name is HTML-escaped."""
    swath_def = _gen_swath_def_xarray_dask(create_test_swath)
    sensor = "<script>alert(1)</script>"
    swath_def.lons.attrs["sensor"] = sensor
    res = swath_area_attrs_section(swath_def)
    assert sensor not in res
    assert "&lt;script&gt;alert(1)&lt;/script&gt; Swath" in res
