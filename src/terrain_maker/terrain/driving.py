"""Driving times from one place to everywhere else, on a road network from Overture Maps."""

from typing import Mapping, NamedTuple, Tuple

import numpy as np
import shapely
from pyproj import Geod
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

KMH = {"motorway": 112, "trunk": 95, "primary": 78, "secondary": 68}      # usual speeds, not limits


class DriveTimes(NamedTuple):
    """Hours to each junction, at lon and lat in degrees; inf where no road leads."""

    lon: np.ndarray
    lat: np.ndarray
    hours: np.ndarray


def drive_times(segments, start: Tuple[float, float], kmh: Mapping[str, float] = KMH) -> DriveTimes:
    """
    The time to drive from a place to every junction, by the fastest way.

    Every road can be driven both ways, and there are no turns, traffic, tolls or border checks.

    Args:
        segments: pyarrow Table from download_overture("transportation", "segment"), with the columns
            geometry, class and connectors.
        start: (latitude, longitude). The drive starts at the nearest junction.
        kmh: Speed on each class of road. Others are left out.

    Raises:
        ValueError: If there are no roads of these classes.
    """
    lines, hours, joints = _roads(segments, kmh)
    names, node = np.unique(joints.name, return_inverse=True)
    ends, times = _stretches(node, joints, hours)
    lon, lat = np.zeros((2, len(names)))
    lon[node], lat[node] = shapely.get_coordinates(
        shapely.line_interpolate_point(lines[joints.road], joints.along, normalized=True)).T
    network = coo_matrix((times, ends), (len(names),) * 2).tocsr()
    return DriveTimes(lon, lat, dijkstra(network, directed=False, indices=_nearest(lon, lat, start)))


class _Joints(NamedTuple):
    """Where roads meet others: one row for each time a road passes a junction, in order along each road."""

    name: np.ndarray      # of the junction
    road: np.ndarray      # its row
    along: np.ndarray     # how far along the road, 0-1


def _roads(segments, kmh):
    """The lines of the roads of these classes, the hours to drive each from end to end, and their joints."""
    kinds = segments["class"].to_numpy(zero_copy_only=False)
    drivable = np.nonzero(np.isin(kinds.astype(str), list(kmh)))[0]
    if not len(drivable):
        raise ValueError(f"No roads of the classes {', '.join(kmh)}")
    segments = segments.take(drivable)
    lines = shapely.from_wkb(segments["geometry"].to_numpy(zero_copy_only=False))
    hours = _kilometres(lines) / np.array([kmh[kind] for kind in kinds[drivable]])

    passed = segments["connectors"].combine_chunks()
    road = np.repeat(np.arange(len(lines)), np.diff(passed.offsets.to_numpy()))
    passed = passed.flatten()
    name, along = (passed.field(part).to_numpy(zero_copy_only=False) for part in ("connector_id", "at"))
    order = np.lexsort((along, road))
    return lines, hours, _Joints(name[order], road[order], along[order])


def _kilometres(lines):
    """Lengths on the ground of lines in degrees."""
    points, owner = shapely.get_coordinates(lines, return_index=True)
    steps = Geod(ellps="WGS84").inv(*points[:-1].T, *points[1:].T)[2] / 1000
    steps[owner[1:] != owner[:-1]] = 0
    return np.bincount(owner[1:], steps, minlength=len(lines))


def _stretches(node, joints, hours):
    """The road between each two junctions next to each other: the pairs of nodes, and the hours it takes."""
    same = joints.road[1:] == joints.road[:-1]
    times = (np.diff(joints.along) * hours[joints.road[1:]])[same]
    pairs = np.sort(np.stack([node[:-1][same], node[1:][same]]), axis=0)
    order = np.lexsort((times, *pairs))            # where two roads join the same junctions, keep the faster
    pairs, times = pairs[:, order], times[order]
    first = np.append(True, (np.diff(pairs) != 0).any(axis=0))
    return pairs[:, first], np.maximum(times[first], 1e-9)      # 0 would mean no road


def _nearest(lon, lat, place):
    """The junction nearest to a (latitude, longitude)."""
    narrow = np.cos(np.radians(place[0]))          # a degree of longitude, in degrees of latitude
    return cKDTree(np.stack([lon * narrow, lat], axis=1)).query((place[1] * narrow, place[0]))[1]
