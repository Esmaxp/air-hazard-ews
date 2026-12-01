"""Tests for `airews.stream.zone.ZonePolygon`."""

from __future__ import annotations

import pytest

from airews.stream.zone import ZonePolygon


def test_empty_zone_is_falsy():
    z = ZonePolygon()
    assert not z
    assert z.to_point_list() == []


def test_valid_triangle():
    z = ZonePolygon(points_xy_px=((0, 0), (10, 0), (5, 10)))
    assert z
    assert len(z.points_xy_px) == 3
    assert z.to_point_list() == [(0, 0), (10, 0), (5, 10)]


def test_two_points_rejected():
    with pytest.raises(ValueError, match="at least 3"):
        ZonePolygon(points_xy_px=((0, 0), (1, 1)))


def test_contains_point_inside():
    z = ZonePolygon(points_xy_px=((0, 0), (10, 0), (10, 10), (0, 10)))
    assert z.contains_point(5, 5)


def test_contains_point_outside():
    z = ZonePolygon(points_xy_px=((0, 0), (10, 0), (10, 10), (0, 10)))
    assert not z.contains_point(15, 15)


def test_empty_zone_contains_nothing():
    z = ZonePolygon()
    assert not z.contains_point(5, 5)
