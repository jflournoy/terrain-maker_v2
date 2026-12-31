"""Driving times on a small made-up network."""

import numpy as np
import pyarrow as pa
import pytest
import shapely

from terrain_maker.terrain.driving import drive_routes, drive_times


def table(*roads):
    """Roads as (class, ((lon, lat), ...), {junction: how far along}), as Overture has them."""
    joints = pa.list_(pa.struct([("connector_id", pa.string()), ("at", pa.float64())]))
    return pa.table({
        "geometry": [shapely.to_wkb(shapely.LineString(points)) for _, points, _ in roads],
        "class": [kind for kind, _, _ in roads],
        "connectors": pa.array([[{"connector_id": k, "at": v} for k, v in at.items()] for *_, at in roads], joints)})


def hours_to(times, lon, lat):
    return float(times.hours[np.argmin(np.hypot(times.lon - lon, times.lat - lat))])


ROADS = (("motorway", ((0, 0), (2, 0)), {"a": 0, "b": .5, "c": 1}), ("primary", ((1, 0), (1, 1)), {"b": 0, "d": 1}),
         ("residential", ((0, 0), (1, 1)), {"a": 0, "d": 1}), ("primary", ((5, 5), (6, 5)), {"e": 0, "f": 1}))


def test_the_fastest_way_is_by_road_and_through_junctions_along_it():
    times = drive_times(table(*ROADS), (0, 0), {"motorway": 111.32, "primary": 55.3})
    assert hours_to(times, 0, 0) == 0
    assert hours_to(times, 1, 0) == pytest.approx(1, abs=.01)
    assert hours_to(times, 2, 0) == pytest.approx(2, abs=.01)
    assert hours_to(times, 1, 1) == pytest.approx(3, abs=.01)      # not by the residential street, which is shorter
    assert np.isinf(hours_to(times, 6, 5))


def test_the_faster_of_two_roads_between_the_same_junctions_counts():
    twice = table(*ROADS, ("motorway", ((1, 0), (1, 1)), {"b": 0, "d": 1}))
    assert hours_to(drive_times(twice, (0, 0), {"motorway": 111.32, "primary": 55.3}), 1, 1) == pytest.approx(2, abs=.02)


def test_no_roads_of_a_class_raise():
    with pytest.raises(ValueError, match="No roads"):
        drive_times(table(ROADS[2]), (0, 0))


def test_a_route_follows_the_roads_and_ends_on_the_one_beside_the_place():
    kmh = {"motorway": 111.32, "primary": 55.3}
    up, east = drive_routes(table(*ROADS), (0, 0), [(.5, 1.1), (0, 1.5)], kmh)
    assert shapely.get_coordinates(up.line)[[0, -1]] == pytest.approx(np.array([[0, 0], [1, .5]]), abs=.01)
    assert up.line.distance(shapely.Point(1, 0)) < 1e-9
    assert up.hours == pytest.approx(2, abs=.02)
    assert east.hours == pytest.approx(1.5, abs=.02)


def test_a_route_ends_on_the_nearest_road_that_can_be_reached():
    (drive,) = drive_routes(table(*ROADS), (0, 0), [(5, 5.5)], {"motorway": 111.32, "primary": 55.3})
    assert drive.line.coords[-1] == pytest.approx((1, 1), abs=.01)      # not on the road beside it, an island
