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
    kinds = segments["class"].to_numpy(zero_copy_only=False)
    drivable = np.nonzero(np.isin(kinds.astype(str), list(kmh)))[0]
    if not len(drivable):
        raise ValueError(f"No roads of the classes {', '.join(kmh)}")
    segments, kinds = segments.take(drivable), kinds[drivable]
    lines = shapely.from_wkb(segments["geometry"].to_numpy(zero_copy_only=False))
    points, owner = shapely.get_coordinates(lines, return_index=True)
    steps = Geod(ellps="WGS84").inv(*points[:-1].T, *points[1:].T)[2] / 1000
    steps[owner[1:] != owner[:-1]] = 0
    km = np.bincount(owner[1:], steps, minlength=len(lines))

    joints = segments["connectors"].combine_chunks()
    counts = np.diff(joints.offsets.to_numpy())
    joints = joints.flatten()
    names, node = np.unique(joints.field("connector_id").to_numpy(zero_copy_only=False), return_inverse=True)
    along = joints.field("at").to_numpy(zero_copy_only=False)
    road = np.repeat(np.arange(len(lines)), counts)
    order = np.lexsort((along, road))
    node, along, road = node[order], along[order], road[order]
    joined = road[1:] == road[:-1]
    hours = (np.diff(along) * km[road[1:]] / np.array([kmh[kind] for kind in kinds])[road[1:]])[joined]

    lon, lat = np.zeros((2, len(names)))
    places = shapely.get_coordinates(shapely.line_interpolate_point(lines[road], along, normalized=True))
    lon[node], lat[node] = places.T
    here = cKDTree(np.stack([lon * np.cos(np.radians(start[0])), lat], axis=1)).query(
        (start[1] * np.cos(np.radians(start[0])), start[0]))[1]
    pairs = np.sort(np.stack([node[:-1][joined], node[1:][joined]]), axis=0)
    order = np.lexsort((hours, *pairs))            # where two roads join the same junctions, keep the faster
    pairs, hours = pairs[:, order], hours[order]
    first = np.append(True, (np.diff(pairs) != 0).any(axis=0))
    network = coo_matrix((np.maximum(hours[first], 1e-9), pairs[:, first]), (len(names),) * 2).tocsr()
    return DriveTimes(lon, lat, dijkstra(network, directed=False, indices=here))
