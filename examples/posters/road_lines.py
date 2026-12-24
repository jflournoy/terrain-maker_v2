"""The main roads around San Diego as lines, and tools that mend and join such lines.

A line is an (n, 2) array. road_m is the width at which roads are drawn, which sets what counts as near.
"""

import networkx as nx
import numpy as np
import shapely
import shapely.ops
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from region import DATA, MAIN_ROADS, UTM, overture, utm
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.road_styling import resample_line

BBOX = (32.52, -117.33, 33.54, -115.96)   # south, west, north, east
FOLDER = DATA / "san_diego_the_way_through"
SAME_WIDTHS = 2.0      # roads this near each other, in widths, count as the same


class RoadSystem:
    """Main roads, older roads and water, in UTM. A road's tags are its name and its "network|number"s.

    Attributes:
        lines, tags, classes: The main roads, piece by piece.
        old: {tag: lines} of the roads asked for as old. They survive as anything from highways to trails.
        water, still: Shapes of water, and whether each is a lake.
        rivers: {name: lines}.
    """

    def __init__(self, old_tags):
        self.lines, self.tags, self.classes, self.old = [], [], [], {tag: [] for tag in old_tags}
        table = overture(BBOX, "transportation", "segment", ["geometry", "class", "subclass", "routes", "names"],
                         FOLDER / "segment")
        for road in table.to_pylist():
            tags = {f"{r['network']}|{r['ref']}" for r in road["routes"] or []} | {(road["names"] or {}).get("primary")}
            main = road["class"] in MAIN_ROADS and road["subclass"] != "link"
            if not main and tags.isdisjoint(self.old):
                continue
            line = project_shapes(road["geometry"], UTM)
            for tag in tags & set(self.old):
                self.old[tag].append(line)
            if main:
                self.lines.append(line)
                self.tags.append(tags)
                self.classes.append(road["class"])
        self.index = shapely.STRtree(self.lines)
        self._read_water()

    def _read_water(self):
        self.water, self.still, self.rivers = [], [], {}
        for body in overture(BBOX, "base", "water", ["geometry", "subtype", "names"], FOLDER / "water").to_pylist():
            shape, kind = project_shapes(body["geometry"], UTM), body["subtype"]
            if "Polygon" in shape.geom_type:
                if kind in ("ocean", "lake", "reservoir", "river", "water"):
                    self.water.append(shape)
                    self.still.append(kind in ("lake", "reservoir"))
            elif body["names"]:
                self.rivers.setdefault(body["names"]["primary"], []).append(shape)
        self.water_index = shapely.STRtree(self.water)

    def whole(self, tag):
        """Every piece of a road."""
        return [shapely.get_coordinates(line) for line, tags in zip(self.lines, self.tags) if tag in tags]

    def route(self, tag, start, end):
        """One line along a road between two (lat, lon) places, with a point every 20 m."""
        graph = self._graph(tag)
        nodes = np.array(graph.nodes)
        first, last = (tuple(nodes[np.hypot(*(nodes - utm(*place)).T).argmin()]) for place in (start, end))
        path = nx.shortest_path(graph, first, last, weight="weight")
        pieces = []
        for a, b in zip(path[:-1], path[1:]):
            xy = graph[a][b]["xy"]
            forward = np.hypot(*(xy[0] - a)) < np.hypot(*(xy[-1] - a))
            pieces.append(xy if forward else xy[::-1])
        return resample_line(np.vstack(pieces), 20.0)

    def _graph(self, tag):
        """A road's pieces as a graph. Ends within 80 m are joined too, at a cost, to bridge gaps in the data."""
        graph = nx.Graph()
        for xy in self.whole(tag):
            a, b = (tuple(np.round(end)) for end in (xy[0], xy[-1]))
            length = shapely.LineString(xy).length
            if not graph.has_edge(a, b) or graph[a][b]["weight"] > length:
                graph.add_edge(a, b, weight=length, xy=xy)
        if not graph:
            raise RuntimeError(f"Overture has no road tagged {tag!r} here")
        nodes = np.array(graph.nodes)
        for i, j in cKDTree(nodes).query_pairs(80):
            a, b = tuple(nodes[i]), tuple(nodes[j])
            if not graph.has_edge(a, b):
                graph.add_edge(a, b, weight=300, xy=nodes[[i, j]])
        return graph


def union(lines):
    """Lines as one shape."""
    return shapely.union_all([shapely.LineString(xy) for xy in lines])


def merged(shape):
    """The lines in a shape, joined where just two of them meet, as LineStrings."""
    return [line for line in shapely.get_parts(shapely.line_merge(shape)) if line.length > 0]


def close_gaps(lines, longest):
    """The lines, with straight links from loose ends to the nearest line end that lies onward, if that near.

    Onward, because the end nearest to a one-way road's end is often that of its twin beside it.
    """
    ends = np.array([line[k] for line in lines for k in (0, -1)])
    onward = np.array([line[k] - line[inner] for line in lines
                       for k, inner in ((0, min(3, len(line) - 1)), (-1, -min(4, len(line))))])
    onward /= np.maximum(np.hypot(*onward.T), 1e-9)[:, None]
    step = ends[None] - ends[:, None]
    away = np.hypot(*np.moveaxis(step, 2, 0))
    ahead = (step * onward[:, None]).sum(axis=2) > 0.5 * away
    own = np.arange(len(ends)) // 2
    loose = ~((away == 0) & (own[:, None] != own[None])).any(axis=1)
    away[~ahead | (own[:, None] == own[None])] = np.inf
    return [*lines, *(ends[[i, j]] for i, j in enumerate(away.argmin(axis=1)) if loose[i] and away[i, j] <= longest)]


def carry_on(lines, roads, road_m, frame, longest=9.0):
    """The lines, with loose ends that stop up to longest widths short of roads carried on to them.

    Ends near the edge of the frame are left: there the road goes on.
    """
    target, out = union(roads), []
    for k, xy in enumerate(lines):
        others = union([other for j, other in enumerate(lines) if j != k])
        for _ in range(2):              # each end in turn
            end = shapely.Point(xy[-1])
            link = shapely.shortest_line(end, target)
            loose = others.is_empty or end.distance(others) > 1.0
            if loose and 0.5 * road_m < link.length <= longest * road_m and end.distance(frame.exterior) > 10 * road_m:
                xy = np.vstack([xy, shapely.get_coordinates(link.interpolate(link.length - 0.45 * road_m))])
            xy = xy[::-1]
        out.append(xy)
    return out


def one_line(old, today, road_m):
    """One unbroken line from end to end of an old road, along today's roads where nothing is left of it."""
    graph, points = nx.Graph(), []
    for lines, cost in ((old, 1.0), (today, 3.0)):
        for line in lines:
            xy = resample_line(line, road_m / 2)
            nodes = range(len(points), len(points) + len(xy))
            points.extend(xy)
            for i, j in zip(nodes[:-1], nodes[1:]):
                graph.add_edge(i, j, weight=cost * np.hypot(*(points[j] - points[i])), old=cost == 1.0)
    points = np.array(points)
    survives = nx.Graph((i, j) for i, j, is_old in graph.edges(data="old") if is_old)
    loose = {i for i in graph if graph.degree(i) == 1}
    # Short jumps join lines that meet; longer ones, from loose ends, cross gaps in the data
    for i, j in cKDTree(points).query_pairs(8 * road_m):
        gap = np.hypot(*(points[j] - points[i]))
        if not graph.has_edge(i, j) and (gap < 1.5 * road_m or i in loose or j in loose):
            graph.add_edge(i, j, weight=5 * gap + 0.1, old=False)
            if gap < 0.5 * road_m and i in survives and j in survives:
                survives.add_edge(i, j)
    ends = [i for part in nx.connected_components(survives) if len(part) > 8 for i in part]
    if not ends:
        return []
    first, last = farthest_apart(graph, points, ends)
    return [points[nx.shortest_path(graph, first, last, weight="weight")]]


def farthest_apart(graph, points, nodes):
    """The two of some nodes that are farthest apart along a graph."""
    apart = cdist(points[nodes], points[nodes])
    last = nodes[np.unravel_index(apart.argmax(), apart.shape)[0]]
    for _ in range(2):
        first = last
        away = nx.single_source_dijkstra_path_length(graph, first, weight="weight")
        last = max((i for i in nodes if i in away), key=away.get)
    return first, last


def smoothed(xy, points):
    """A line without its small kinks, and with its ends in place."""
    smooth = ndimage.gaussian_filter1d(xy, points, axis=0, mode="nearest")
    smooth[[0, -1]] = xy[[0, -1]]
    return smooth


def as_one(lines, road_m):
    """The pieces of a road joined and smoothed, with its two sides on one line where they are the same."""
    out = []
    for line in sorted(merged(union(lines)), key=lambda line: -line.length):
        xy = smoothed(resample_line(shapely.get_coordinates(line), road_m / 2), 1)
        if out:
            settled = shapely.LineString(settle(xy, out, road_m))
            apart = shapely.get_parts(shapely.difference(settled, union(out).buffer(0.15 * road_m)))
            out += [shapely.get_coordinates(part) for part in apart if part.length > 0.5 * road_m]
        else:
            out.append(xy)
    return close_gaps(out, 3 * road_m)


def settle(line, roads, road_m):
    """The line, laid exactly on the roads where it runs along them within SAME_WIDTHS, and eased on and off.

    It never moves farther than that, and where it merely crosses them it stays as it is.
    """
    xy = resample_line(line, road_m / 2)
    fine = [resample_line(road, road_m / 10) for road in roads]
    points = np.vstack(fine)
    tip = np.concatenate([np.isin(np.arange(len(road)), (0, len(road) - 1)) for road in fine])
    away, near = cKDTree(points).query(xy)
    beyond = ndimage.binary_opening(tip[near], iterations=1)      # the line goes on where the road has ended
    pad = 20      # so that the ends of the line count as going on
    along = np.pad((away < SAME_WIDTHS * road_m) & ~beyond, pad, mode="edge")
    along = ndimage.binary_opening(along, iterations=6)[pad:-pad]
    share = np.clip(2 * ndimage.gaussian_filter1d(along.astype(float), 5, mode="nearest"), 0, 1)
    share *= 1 - smoothstep((away / road_m - SAME_WIDTHS) / 2)      # nothing pulls it from farther off
    move = (points[near] - xy) * (share * np.minimum(1, SAME_WIDTHS * road_m / np.maximum(away, 1e-9)))[:, None]
    move = np.where(along[:, None], move, ndimage.gaussian_filter1d(move, 3, axis=0, mode="nearest"))
    return smoothed(xy + move, 1.5)


def branches(old, today, road_m):
    """The parts of settled old roads that leave today's, each starting and ending on it where it does."""
    today = union(today)
    parts = merged(shapely.difference(union(old), today.buffer(0.1 * road_m)))
    lines = [shapely.get_coordinates(part) for part in parts]
    return [line for line in lines if shapely.distance(shapely.points(line), today).max() > road_m]


def smoothstep(t):
    """From 0 to 1 with no corner at either end."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def stop_at(line, roads, road_m, frame):
    """The line, ending where it meets the roads instead of a little past them or along them.

    Ends near the edge of the frame are left: there the road goes on.
    """
    target = union(roads)
    for _ in range(2):                  # each end in turn
        path = shapely.LineString(line)
        if shapely.Point(line[-1]).distance(frame.exterior) > 5 * road_m:
            met = shapely.get_coordinates(shapely.intersection(path, target))
            crossed = shapely.line_locate_point(path, shapely.points(met)).max() - 0.45 * road_m if len(met) else 0
            apart = np.flatnonzero(shapely.distance(shapely.points(line), target) > 0.3 * road_m)
            along = shapely.line_locate_point(path, shapely.Point(line[apart[-1]])) if len(apart) else 0
            # Past the roads if its end is off them, along them if it is on them
            stop, longest = (crossed, 4) if len(apart) and apart[-1] == len(line) - 1 else (along, 12)
            if stop > road_m and path.length - stop < longest * road_m:
                line = shapely.get_coordinates(shapely.ops.substring(path, 0, stop))
        line = line[::-1]
    return line
