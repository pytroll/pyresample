#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 Pyresample developers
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
"""Caches for the look-up tables (LUTs) of resamplers.

Pass a :class:`CacheFactory`, like :class:`ZarrCacheFactory`, as ``cache`` to a
resampler to cache the LUTs it computes from the source and target geometries.
Each resampler then gets a :class:`LUTCache` of its own namespace and version
from the factory. Other storage can be used by implementing these two
protocols.
"""

from pyresample._caching import CacheFactory, LUTCache, ZarrCache, ZarrCacheFactory

__all__ = ["CacheFactory", "LUTCache", "ZarrCache", "ZarrCacheFactory"]
