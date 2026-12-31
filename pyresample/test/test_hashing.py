"""Test that hashing works where hashlib is restricted to non-security use."""

import hashlib

import numpy as np
import pytest

from pyresample._caching import _hash_args
from pyresample.future.resamplers.resampler import hash_dict
from pyresample.geometry import AreaDefinition, SwathDefinition


@pytest.fixture
def restricted_sha1(monkeypatch):
    """Make sha1 fail unless it is flagged as not used for security."""
    real_sha1 = hashlib.sha1

    def _sha1(*args, usedforsecurity=True):
        if usedforsecurity:
            raise ValueError("sha1 is disabled for security purposes")
        return real_sha1(*args, usedforsecurity=False)

    monkeypatch.setattr(hashlib, "sha1", _sha1)


def _hash_area():
    area = AreaDefinition("area", "", "", "EPSG:4326", 10, 10, (-10, -10, 10, 10))
    return area.update_hash()


def _hash_swath():
    swath = SwathDefinition(np.zeros((2, 2)), np.zeros((2, 2)))
    return swath.update_hash()


@pytest.mark.parametrize(
    "hash_func",
    [
        _hash_area,
        _hash_swath,
        lambda: hash_dict({"a": 1}),
        lambda: _hash_args(("a",)),
    ],
    ids=["area", "swath", "resampler_kwargs", "cache_args"],
)
def test_sha1_not_used_for_security(restricted_sha1, hash_func):
    """Test that sha1 hashes are requested for non-security purposes."""
    assert hash_func()
