#!/usr/bin/env python
"""
The Way Through: how the land around San Diego shapes its roads, old and new.

Two pages. On each, a map shows the whole road system and picks out twelve stretches; each close-up is a tilted
block of terrain along one of them, turned so that the road runs across the picture. Where a
stretch replaced an older road, what is left of that one is laid over the picture as
unbroken black lines edged in white, moved aside where today's road took their place.

Requires bpy, networkx, pyarrow and a network connection the first time. Usage:
    python examples/san_diego_the_way_through.py
    python examples/san_diego_the_way_through.py --only s6 cp     # re-render some close-ups
    python examples/san_diego_the_way_through.py --compose-only
"""

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import networkx as nx
import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFilter
from pyproj import Transformer
from rasterio import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "examples"))

import san_diego_mountain_roads as roads_map  # noqa: E402
from poster_style import INK, MUTED, Page  # noqa: E402
from san_diego_drowned_coast import (  # noqa: E402
    MAIN_ROADS, OVERTURE_RELEASE, TILE_CACHE, UTM_CRS)
from terrain_maker.terrain.color_mapping import shoreline_colormap  # noqa: E402
from terrain_maker.terrain.elevation_tiles import bbox_tiles, tile_block, tile_dem  # noqa: E402
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask  # noqa: E402
from terrain_maker.terrain.map_render import (  # noqa: E402
    MapImage, cut_out, render_map, render_perspective, terrain_from_grid)
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.road_styling import grade_roads, resample_line, road_coverage  # noqa: E402

BBOX = (32.52, -117.33, 33.54, -115.96)   # south, west, north, east
DATA_DIR = project_root / "data" / "san_diego_the_way_through"
ELEV_SCALE = roads_map.ELEV_SCALE
EXAGGERATION = 3.6
GROUND_KEY = (164, 48, 104)   # the close-ups' ground, behind the roads in the key
WATER_RGB, RIVER_RGB, OTHER_RGB = (.15, .55, .70), (.15, .55, .70), (.3, .3, .32)
WATER_KEY, NEW_KEY, OLD_KEY = (70, 164, 200), (255, 253, 248), (14, 12, 16)
OLD_EDGE = (255, 253, 248)   # a thin white edge keeps the dark road clear of dark land
NEW_OPACITY, OLD_OPACITY, EDGE_OPACITY, THINNER = 0.72, 0.62, 0.7, 0.8   # roads on the close-ups
HIGHLIGHT_M, HIGHLIGHT_OPACITY = 520.0, 0.65   # the close-ups' stretches on the main map
FEATURED_M = 330.0   # width of the featured roads on the main map


class Stretch(NamedTuple):
    road: str                     # "network|number", or a street name
    start: Tuple[float, float]    # lat, lon
    end: Tuple[float, float]
    title: str
    note: str
    flip: Optional[bool] = None   # which side to look from; None: the lower side
    river: Optional[str] = None   # a river to draw as a line
    aspect: float = 0.776         # picture height / width; above 1 the sides are cropped
    pitch: float = 47.0           # how steeply the camera looks down
    old: Tuple[str, ...] = ()     # names or "network|number" of the road it replaced
    old_note: str = ""
    reach: Tuple[Tuple[float, float], ...] = ()   # more places (lat, lon) the picture must take in
    old_branches: bool = False    # draw every part of the old road as it is, instead of one line


STRETCHES = {
    "cp": Stretch("US:I|15", (33.390, -117.167), (33.482, -117.143), "Interstate 15",
                  "The gap that holds the Border Patrol checkpoint", flip=False,
                  pitch=64.0, old=("US:US:Historic|395", "Rainbow Valley Boulevard", "Rainbow Canyon Road"),
                  old_note="US 395 through Rainbow Canyon, until the late 1940s"),
    "mv": Stretch("US:I|8", (32.757, -117.225), (32.783, -117.085), "Interstate 8",
                  "Mission Valley, beside the San Diego River", river="San Diego River",
                  old=("US:US:Historic|80",), old_note="US 80 on the mesa, bypassed in 1953", old_branches=True),
    "mg": Stretch("Mission Gorge Road", (32.785, -117.095), (32.842, -117.01), "Mission Gorge Road",
                  "Through the hills with the San Diego River", river="San Diego River"),
    "tp": Stretch("North Torrey Pines Road", (32.9335, -117.2605), (32.893, -117.243), "N Torrey Pines Road",
                  "Over the lagoon and up to the mesa",
                  pitch=60.0, old=("Torrey Pines Park Road",), old_note="the 1915 coast highway, bypassed in 1933"),
    "sp": Stretch("US:CA|78", (33.09, -117.01), (33.045, -116.875), "Highway 78", "San Pasqual Valley to Ramona"),
    "s6": Stretch("US:CA:CR|S6", (33.283, -116.905), (33.325, -116.87), "South Grade Road, S6",
                  "Up Palomar Mountain", aspect=1.0),
    "s78": Stretch("US:CA|78", (33.0785, -116.602), (33.069, -116.543), "Highway 78",
                   "Banner Grade, Julian down to Banner", flip=True, pitch=66.0, aspect=0.9,
                   old=("Old Banner Toll Road Trail",), old_note="the 1870s toll road, now a trail"),
    "s22": Stretch("US:CA:CR|S22", (33.205, -116.515), (33.252, -116.375), "Montezuma Grade, S22",
                   "Ranchita to Borrego Springs"),
    "s1": Stretch("US:CA:CR|S1", (32.84, -116.49), (32.96, -116.50), "Sunrise Highway, S1", "Along the Laguna crest"),
    "s3": Stretch("US:CA:CR|S3", (33.115, -116.375), (33.22, -116.335), "Yaqui Pass Road, S3",
                  "Between two desert valleys"),
    "s2": Stretch("US:CA:CR|S2", (33.03, -116.43), (32.90, -116.26), "Great Southern Overland, S2",
                  "Box Canyon and the old stage route"),
    "i8e": Stretch("US:I|8", (32.617, -116.17), (32.742, -115.985), "Interstate 8",
                   "In-Ko-Pah Gorge, down to the desert",
                   pitch=62.0, old=("US:US:Historic|80", "Old Highway 80", "In-Ko-Pah Park Road", "Mountain Springs Road",
                        "Abandoned US 80"), old_note="what is left of US 80"),
    "i15h": Stretch("US:I|15", (32.885, -117.115), (33.08, -117.07), "Interstate 15", "Miramar to Lake Hodges",
                    pitch=62.0, reach=((32.925, -117.045),), old=("US:US:Historic|395",), old_note="US 395 by way of Poway"),
    "i15n": Stretch("US:I|15", (33.19, -117.115), (33.33, -117.16), "Interstate 15",
                    "Escondido to the San Luis Rey River", pitch=60.0, old=("US:US:Historic|395",),
                    old_note="US 395, the main road before it"),
    "deld": Stretch("Del Dios Highway", (33.035, -117.175), (33.09, -117.115), "Del Dios Highway",
                    "On the canyon wall below Lake Hodges"),
    "i5s": Stretch("US:I|5", (32.80, -117.21), (32.905, -117.225), "Interstate 5", "Rose Canyon, behind Mount Soledad",
                   pitch=62.0, old=("US:US:Historic|101",), old_note="US 101, the other way round the mountain", old_branches=True,
                   reach=((32.845, -117.288), (32.795, -117.262))),
    "sr163": Stretch("US:CA|163", (32.722, -117.155), (32.76, -117.163), "Highway 163", "Cabrillo Canyon, Balboa Park",
                     old=("Park Boulevard",), old_note="US 80 and 395 until the late 1940s"),
    "sr75": Stretch("US:CA|75", (32.585, -117.12), (32.685, -117.175), "Highway 75",
                    "The Silver Strand, between ocean and bay"),
    "sr67": Stretch("US:CA|67", (32.87, -116.93), (33.01, -116.92), "Highway 67", "Lakeside to Ramona",
                    pitch=62.0, old=("Mussey Grade Road",), old_note="Mussey Grade, cut off by the reservoir in the 1940s"),
    "sr76": Stretch("US:CA|76", (33.365, -117.07), (33.24, -116.77), "Highway 76", "Up the San Luis Rey River from Pala",
                    river="San Luis Rey River"),
    "i8a": Stretch("US:I|8", (32.836, -116.76), (32.832, -116.53), "Interstate 8", "Alpine to Pine Valley",
                   pitch=62.0, old=("US:US:Historic|80",), old_note="US 80 by Descanso, bypassed in the 1970s"),
    "sr94": Stretch("US:CA|94", (32.70, -116.86), (32.607, -116.61), "Campo Road, Highway 94",
                    "Jamul to the Tecate turnoff"),
    "sr78n": Stretch("US:CA|78", (33.10, -116.47), (33.135, -116.30), "Highway 78", "Sentenac Canyon and the Narrows"),
    "s22e": Stretch("US:CA:CR|S22", (33.27, -116.30), (33.29, -116.00), "Borrego Salton Seaway, S22",
                    "Along the edge of the badlands"),
}
PAGES = (list(STRETCHES)[:12], list(STRETCHES)[12:])

to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
to_lonlat = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True)


def utm(geometry):
    return shapely.transform(geometry, lambda a: np.column_stack(to_utm.transform(a[:, 0], a[:, 1])))


class Features:
    """Main roads, water and named rivers around the stretches, in UTM."""

    def __init__(self):
        def get(theme, kind, columns):
            return download_overture(BBOX, theme, kind, columns, OVERTURE_RELEASE,
                                     DATA_DIR / f"{kind}_{OVERTURE_RELEASE}.parquet")

        table = get("transportation", "segment", ["geometry", "class", "subclass", "routes", "names"])
        replaced = {tag for s in STRETCHES.values() for tag in s.old}
        self.lines, self.tags, self.classes, self.old = [], [], [], {tag: [] for tag in replaced}
        for road in table.select(["geometry", "class", "subclass", "routes", "names"]).to_pylist():
            tags = {f"{r['network']}|{r['ref']}" for r in road["routes"] or []} | {(road["names"] or {}).get("primary")}
            main = road["class"] in MAIN_ROADS and road["subclass"] != "link"
            if not main and not tags & replaced:
                continue
            line = utm(shapely.from_wkb(road["geometry"]))
            for tag in tags & replaced:   # old roads survive as anything from highways to trails
                self.old[tag].append(line)
            if main:
                self.lines.append(line)
                self.tags.append(tags)
                self.classes.append(road["class"])
        self.road_index = shapely.STRtree(self.lines)
        self.water, self.still, self.rivers = [], [], {}
        for body in get("base", "water", ["geometry", "subtype", "names"]).to_pylist():
            geometry = utm(shapely.from_wkb(body["geometry"]))
            if geometry.geom_type in ("Polygon", "MultiPolygon"):
                if body["subtype"] in ("ocean", "lake", "reservoir", "river", "water"):
                    self.water.append(geometry)
                    self.still.append(body["subtype"] in ("lake", "reservoir"))
            elif body["names"]:
                self.rivers.setdefault(body["names"]["primary"], []).append(geometry)
        self.water_index = shapely.STRtree(self.water)

    def route(self, stretch):
        """The road from start to end as an (n, 2) line, one point every 20 m.

        Overture splits roads where they meet others; ends within 80 m of each other are joined,
        at a cost, so that the shortest path uses such a jump only where there is a real gap.
        """
        graph = nx.Graph()
        for line, tags in zip(self.lines, self.tags):
            if stretch.road in tags:
                xy = shapely.get_coordinates(line)
                a, b = (tuple(np.round(p)) for p in (xy[0], xy[-1]))
                if not graph.has_edge(a, b) or graph[a][b]["weight"] > line.length:
                    graph.add_edge(a, b, weight=line.length, xy=xy)
        if not graph:
            raise RuntimeError(f"Overture {OVERTURE_RELEASE} has no road tagged {stretch.road!r} here")
        nodes = np.array(graph.nodes)
        for i, j in cKDTree(nodes).query_pairs(80):
            a, b = tuple(nodes[i]), tuple(nodes[j])
            if not graph.has_edge(a, b):
                graph.add_edge(a, b, weight=300, xy=nodes[[i, j]])
        ends = []
        for lat, lon in (stretch.start, stretch.end):
            away = np.hypot(*(nodes - to_utm.transform(lon, lat)).T)
            ends.append(tuple(nodes[away.argmin()]))
        path = nx.shortest_path(graph, *ends, weight="weight")
        parts = []
        for a, b in zip(path[:-1], path[1:]):
            xy = graph[a][b]["xy"]
            parts.append(xy if np.hypot(*(xy[0] - a)) < np.hypot(*(xy[-1] - a)) else xy[::-1])
        return resample_line(np.vstack(parts), 20.0)


def block_grid(route, cells, flip, reach=()):
    """Transform and shape of a grid along a route: x from its start to its end, or the reverse."""
    chord = np.hypot(*(route[-1] - route[0]))
    along = (route[-1] - route[0]) / chord * (-1 if flip else 1)
    across = np.array([-along[1], along[0]])
    held = np.vstack([route, *(to_utm.transform(lon, lat) for lat, lon in reach)]) - route[0]
    x, y = held @ along, held @ across
    x0, x1 = x.min() - 0.07 * chord, x.max() + 0.07 * chord
    depth = max(np.ptp(y) + 0.2 * chord, 0.58 * (x1 - x0))
    y1 = (y.min() + y.max() + depth) / 2
    cell = ((x1 - x0) * depth / cells) ** 0.5
    corner = route[0] + along * x0 + across * y1
    tf = Affine(along[0] * cell, -across[0] * cell, corner[0], along[1] * cell, -across[1] * cell, corner[1])
    return tf, (int(depth / cell), int((x1 - x0) / cell)), cell


def block_dem(tf, shape, cell):
    corners = np.array([tf * p for p in ((0, 0), (shape[1], 0), (shape[1], shape[0]), (0, shape[0]))])
    lon, lat = to_lonlat.transform(*corners.T)
    zoom = 12 if cell > 28 else 13 if cell > 14 else 14
    tiles = tile_block(zoom, *bbox_tiles((lat.min() - .01, lon.min() - .01, lat.max() + .01, lon.max() + .01), zoom),
                       TILE_CACHE)
    dem = np.full(shape, np.nan, np.float32)
    reproject(tiles.data, dem, src_transform=tiles.transform, src_crs=tiles.crs, dst_transform=tf, dst_crs=UTM_CRS,
              dst_nodata=np.nan, resampling=Resampling.average if cell > 20 else Resampling.bilinear)
    return dem, shapely.Polygon(corners)


def one_old_road(old, today, road_m):
    """One unbroken line from end to end of an old road.

    It takes the parts that survive, and follows today's road between them.
    """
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
    apart = cdist(points[ends], points[ends])
    last = ends[np.unravel_index(apart.argmax(), apart.shape)[0]]
    for _ in range(2):   # the two ends farthest apart along the road
        first = last
        away = nx.single_source_dijkstra_path_length(graph, first, weight="weight")
        last = max((i for i in ends if i in away), key=away.get)
    return [points[nx.shortest_path(graph, first, last, weight="weight")]]


def close_gaps(lines, longest):
    """lines, and straight links from each loose end to the nearest end of another line within reach."""
    lines = list(lines)
    ends = np.array([line[k] for line in lines for k in (0, -1)])
    away = cdist(ends, ends)
    own = np.arange(len(ends)) // 2
    away[own[:, None] == own[None]] = np.inf
    return lines + [ends[[i, j]] for i, j in enumerate(away.argmin(axis=1)) if 0 < away[i, j] <= longest]


def meet_today(old, today, road_m, frame, longest=9.0):
    """old, with each loose end that stops short of today's road, by up to longest widths, carried on to it.

    Ends near the edge of the frame are left: there the road goes on.
    """
    roads = shapely.union_all([shapely.LineString(xy) for xy in today])
    out = []
    for k, xy in enumerate(old):
        others = shapely.union_all([shapely.LineString(o) for j, o in enumerate(old) if j != k])
        for _ in range(2):              # each end in turn
            end = shapely.Point(xy[-1])
            link = shapely.shortest_line(end, roads)
            if 0.5 * road_m < link.length <= longest * road_m and (others.is_empty or end.distance(others) > 1.0) \
                    and end.distance(frame.exterior) > 10 * road_m:
                stop = shapely.get_coordinates(link.interpolate(link.length - 0.45 * road_m))
                xy = np.vstack([xy, stop])
            xy = xy[::-1]
        out.append(xy)
    return out


def beside_today(line, today, road_m):
    """line, moved sideways where it would touch today's road, so that both can be seen.

    It keeps to one side for as long as it can.
    """
    xy = resample_line(line, road_m / 2)
    points, across = [], []
    for road in today:
        road = resample_line(road if road[-1, 0] >= road[0, 0] else road[::-1], road_m / 4)
        along = np.gradient(ndimage.gaussian_filter1d(road, 4, axis=0), axis=0)
        points.append(road)
        across.append(np.column_stack([-along[:, 1], along[:, 0]]) / np.hypot(*along.T)[:, None])
    points, across = np.vstack(points), np.vstack(across)
    tree = cKDTree(points)
    _, near = tree.query(xy)
    offset = ((xy - points[near]) * across[near]).sum(axis=1)
    usual = ndimage.gaussian_filter1d(np.clip(offset, -3 * road_m, 3 * road_m), 25)
    side = np.where(np.abs(offset) > 2.5 * road_m, np.sign(offset), np.where(usual < 0, -1, 1))
    for _ in range(3):
        away, near = tree.query(xy)
        offset = side * ((xy - points[near]) * across[near]).sum(axis=1)
        push = np.where(away < 2.0 * road_m, np.maximum(2.0 * road_m - offset, 0), 0)
        # Ease in and out instead of stepping aside
        push = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(push, 5), 2) * (away < 4 * road_m)
        xy = xy + (push * side)[:, None] * across[near]
    smooth = ndimage.gaussian_filter1d(xy, 2, axis=0, mode="nearest")
    smooth[[0, -1]] = xy[[0, -1]]   # still meet the next line
    return smooth


def level_lakes(dem, tf, lakes):
    """Give each lake one height, that of its shore: the elevation data can be older than the lake."""
    dem = dem.copy()
    for lake in lakes:
        inside = rasterize([lake], out_shape=dem.shape, transform=tf).astype(bool)
        shore = ndimage.binary_dilation(inside, iterations=2) & ~inside
        if inside.any() and shore.any():
            dem[inside] = np.median(dem[shore])
    return dem


def paint(rgb, cover, color, opacity=1.0):
    part = opacity * np.clip(cover, 0, 1)[..., None]
    return rgb * (1 - part) + np.array(color) * part


def render_close_up(name, features, path, width, samples, cells):
    """Render one stretch and return its road and straight-line lengths in km."""
    stretch = STRETCHES[name]
    route = features.route(stretch)
    chord = np.hypot(*(route[-1] - route[0]))
    for flip in (False, True) if stretch.flip is None else (stretch.flip,):
        tf, shape, cell = block_grid(route, cells, flip, stretch.reach)
        dem, outline = block_dem(tf, shape, cell)
        if np.nanmean(dem[shape[0] // 2:]) <= np.nanmean(dem[:shape[0] // 2]):
            break   # the lower side is nearest the camera

    # From here on, a north-up grid with its own metres: the camera looks along its y axis
    local = Affine(cell, 0, 0, 0, -cell, shape[0] * cell)
    frame = shapely.box(3 * cell, 3 * cell, (shape[1] - 3) * cell, (shape[0] - 3) * cell)

    def to_local(geometry):
        def move(a):
            col, row = ~tf * a.T
            return np.column_stack(local * (col, row))
        return shapely.transform(geometry, move)

    def clip(line):
        part = shapely.intersection(to_local(line), frame)
        return [resample_line(shapely.get_coordinates(g), 20.0) for g in getattr(part, "geoms", [part]) if g.length > 40]

    main, others, split = clip(shapely.LineString(route)), [], []
    beyond = shapely.LineString(route).buffer(25)   # the route already draws the road's own pieces along it
    for i in features.road_index.query(outline):
        if stretch.road in features.tags[i]:
            split.append(shapely.difference(features.lines[i], beyond))
        else:
            others.extend(clip(features.lines[i]))
    river = [xy for line in features.rivers.get(stretch.river, []) for xy in clip(line)]
    if stretch.river and not river:
        raise RuntimeError(f"No {stretch.river} near {stretch.title}")
    road_m = max(chord / 130, 2.2 * cell)
    # Pieces of the same road off the route count where they are long, as the other side of a divided road
    # is, or carry the road on past the route's ends to the frame; the rest are scraps
    if split:
        whole = shapely.line_merge(shapely.union_all(split))
        split = [xy for g in getattr(whole, "geoms", [whole]) if not g.is_empty for xy in clip(g)]
        on = max((shapely.LineString(xy) for xy in main), key=lambda line: line.length)
        tips = [shapely.Point(on.coords[k]) for k in (0, -1)]

        # Pieces that touch are one group: past its end the road may fork into two sides
        groups = shapely.union_all([shapely.LineString(xy).buffer(0.5 * road_m) for xy in split])
        onward = [g for g in getattr(groups, "geoms", [groups]) if min(g.distance(tip) for tip in tips) < road_m
                  and g.distance(frame.exterior) < 3 * road_m]
        split = [xy for xy in split if shapely.length(shapely.LineString(xy)) > 18 * road_m
                 or any(g.contains(shapely.Point(xy[0])) for g in onward)]
        # Whichever side stops first is joined to the one that goes on
        joined = meet_today(split, main, road_m, frame)
        main = (meet_today(main, split, road_m, frame) if split else main) + joined
    # Ponds too small to read as water at this scale are left out
    near = [i for i in features.water_index.query(outline) if features.water[i].area > (3 * road_m) ** 2]
    water = [to_local(shapely.make_valid(features.water[i])) for i in near]
    dem = level_lakes(dem, local, [body for i, body in zip(near, water) if features.still[i]])
    # A road can carry several of the names
    old = {line.wkb: line for tag in stretch.old for line in features.old[tag]}.values()
    old = [xy for line in old for xy in clip(line)]
    if stretch.old_branches:
        whole = shapely.union_all([shapely.LineString(xy) for xy in close_gaps(old, 8 * road_m)])
        whole = shapely.line_merge(shapely.difference(whole, shapely.MultiLineString(main).buffer(1.2 * road_m)))
        parts = [g for g in getattr(whole, "geoms", [whole]) if g.length > 0]
        ends = np.array([np.round(g.coords[k], 1) for g in parts for k in (0, -1)])
        meets = [min((ends == np.round(g.coords[k], 1)).all(axis=1).sum() for k in (0, -1)) > 1 for g in parts]
        old = [shapely.get_coordinates(g) for g, joined in zip(parts, meets) if joined or g.length > 3 * road_m]
    elif old:
        old = [beside_today(xy, main, road_m) for xy in one_old_road(old, main, road_m)]
    old = meet_today(old, main, road_m, frame)
    if stretch.old and not old:
        raise RuntimeError(f"No {stretch.old} near {stretch.title}")

    def cover(lines, line_m):
        return road_coverage(lines, [line_m] * len(lines), local, shape)

    graded = grade_roads(dem, local, main, width_m=0.5 * road_m, shoulder_m=0.6 * road_m, max_cut_m=8)
    layers = {"water": (rasterize(water, out_shape=shape, transform=local) if water else np.zeros(shape)).astype(np.float32),
              "others": cover(others, 0.28 * road_m), "river": cover(river, 1.1 * road_m)}

    def colors(z, water, others, river):
        rgb = shoreline_colormap(z / ELEV_SCALE, np.zeros(z.shape), **roads_map.COLORS) / 255.0
        rgb = paint(paint(rgb, water, WATER_RGB), others, OTHER_RGB, 0.35)
        return (paint(rgb, river, RIVER_RGB) * 255).astype(np.uint8)

    terrain = terrain_from_grid(graded, local, UTM_CRS, colors, layers, target_vertices=int(1.1 * dem.size),
                                elevation_scale=ELEV_SCALE)
    # Aim at the middle of the block's surface rather than of its sea level
    lift, tilt, across = float(np.median(dem)) * EXAGGERATION, np.radians(stretch.pitch), shape[1] * cell
    view = render_perspective(terrain, path, width, round(width * stretch.aspect),
                       look_at=(across / 2, shape[0] * cell / 2 + lift / np.tan(tilt)), pitch=stretch.pitch,
                       distance=2.6 * across + lift / np.sin(tilt), focal_length=74,
                       height_scale=EXAGGERATION / (cell * 100 * ELEV_SCALE), samples=samples, sun_elevation=34,
                       sun_azimuth=300, sun_intensity=.10, sky_strength=.17, boundary_extension=True)
    today = shapely.line_merge(shapely.union_all([shapely.LineString(xy) for xy in close_gaps(main, 3 * road_m)]))
    today = [shapely.get_coordinates(g) for g in getattr(today, "geoms", [today]) if g.length > 0]
    lines = {}
    for kind, roads in (("old", old), ("today", today)):
        lines[kind], ground = [], []
        for xy in roads:
            xy = resample_line(xy, road_m / 2)
            col, row = ~local * xy.T
            height = ndimage.map_coordinates(graded, [row - 0.5, col - 0.5], order=1, mode="nearest") * ELEV_SCALE
            lines[kind].append(np.round(view.xyz(*xy.T, height), 1).tolist())
            ground.append(np.column_stack([xy, height]))
        if ground:
            seen = view.visible(*np.vstack(ground)[::4].T, graded * ELEV_SCALE, local, clearance=6 * ELEV_SCALE)
            print(f"  {name}: {1 - seen.mean():.0%} of the {kind} road is behind hills", flush=True)
    middle = view.xyz([across / 2, across / 2 + road_m], [shape[0] * cell / 2] * 2, [float(np.median(dem)) * ELEV_SCALE] * 2)
    path.with_suffix(".roads.json").write_text(json.dumps({"width": float(np.hypot(*(middle[1] - middle[0]))), **lines}))


def render_overview(features, path, width, samples):
    """The map of the whole road system. compose highlights the chosen stretches."""
    dem, tf, _ = tile_dem(BBOX, 12, UTM_CRS, 40.0, TILE_CACHE, resampling=Resampling.average,
                          path=DATA_DIR / "dem_40m.tif")
    sea = detect_ocean_mask(dem, 1.0, borders=("left",), min_island_cells=3000).astype(np.float32)
    routes = [features.route(s) for s in STRETCHES.values()]
    graded = grade_roads(np.where(sea > 0, 0, dem), tf, routes, width_m=300, shoulder_m=150, max_cut_m=30)
    drawn_m = {"motorway": 300.0, "trunk": 240.0, "primary": 170.0, "secondary": 110.0, "tertiary": 70.0}
    layers = {"system": road_coverage([shapely.get_coordinates(line) for line in features.lines],
                                      [drawn_m[c] for c in features.classes], tf, dem.shape),
              "sea": sea}

    def colors(z, system, sea):
        rgb = shoreline_colormap(z / ELEV_SCALE, sea, **roads_map.COLORS) / 255.0
        return (paint(rgb, system, roads_map.ROAD_RGB, 0.7) * 255).astype(np.uint8)

    terrain = terrain_from_grid(graded, tf, UTM_CRS, colors, layers, target_vertices=6_000_000, elevation_scale=ELEV_SCALE)
    render_map(terrain, path, width, round(width * dem.shape[0] / dem.shape[1]), height_scale=7.5, samples=samples,
               sun_elevation=42, sun_azimuth=315, sun_intensity=.09, sky_strength=.15)


def lay_bands(image, lines, width, opacity, shadow=0.0, color=(255, 255, 255), hollow=0.0):
    """Lay see-through bands with square ends along lines given in pixels.

    color is a color or an image; hollow is the width of a part left out along the middle.
    """
    fine = 4
    mask = Image.new("L", (image.width * fine, image.height * fine))
    d = ImageDraw.Draw(mask)
    for line in lines:
        line = shapely.LineString(np.array(line) * fine).simplify(0.8 * fine)
        band = line.buffer(width * fine / 2, cap_style="flat", join_style="mitre", mitre_limit=2)
        if hollow:
            band = band.difference(line.buffer(hollow * fine / 2, cap_style="flat", join_style="mitre", mitre_limit=2))
        if band.is_empty:   # shorter than a pixel
            continue
        for part in getattr(band, "geoms", [band]):
            d.polygon(shapely.get_coordinates(part.exterior).ravel().tolist(), fill=255)
            for hole in part.interiors:
                d.polygon(shapely.get_coordinates(hole).ravel().tolist(), fill=0)
    mask = mask.resize(image.size, Image.BOX)
    if shadow:
        image.paste((30, 12, 24), mask=mask.filter(ImageFilter.GaussianBlur(0.7 * width)).point(lambda v: round(v * shadow)))
    image.paste(color, mask=mask.point(lambda v: round(v * opacity)))


def finished_close_up(folder, name):
    """A close-up with its roads laid over it, cropped to the block."""
    image = Image.open(folder / f"{name}.png").convert("RGB")
    ground, (left, top) = cut_out(image)
    roads = json.loads((folder / f"{name}.roads.json").read_text())
    # See-through, and lit and shaded like the ground they lie on
    width = THINNER * roads["width"]
    light = ndimage.gaussian_filter(np.asarray(image.convert("L"), np.float32), 1.0) + 12
    relief = np.clip(light / ndimage.gaussian_filter(light, 7 * roads["width"]), 0.55, 1.2)[..., None]
    lit_new, lit_edge = (Image.fromarray(np.clip(np.array(c) * relief, 0, 255).astype(np.uint8)) for c in (NEW_KEY, OLD_EDGE))
    lay_bands(image, roads["today"], width, 0.0, shadow=0.5)   # its shadow only, under the old road
    lay_bands(image, roads["old"], 1.4 * width, EDGE_OPACITY, color=lit_edge, hollow=0.85 * width)
    lay_bands(image, roads["old"], 0.85 * width, OLD_OPACITY, color=OLD_KEY)
    lay_bands(image, roads["today"], 0.9 * width, NEW_OPACITY, color=lit_new)
    image = image.crop((left, top, left + ground.width, top + ground.height))
    image.putalpha(ground.getchannel("A"))
    return image


def road_swatch(size, old):
    """How a road looks on the close-ups, on a chip of their ground."""
    chip = Image.new("RGB", size, GROUND_KEY)
    d, middle, wide = ImageDraw.Draw(chip), size[1] / 2, size[1] * (0.34 if old else 0.26)
    if old:
        d.rectangle([0, middle - 0.72 * wide, size[0], middle + 0.72 * wide], fill=OLD_EDGE)
    d.rectangle([0, middle - wide / 2, size[0], middle + wide / 2], fill=OLD_KEY if old else NEW_KEY)
    return chip


def compose(folder, stretches, whole_roads, names, first=1, width=4500):
    """One page: title and overview on top, then the named close-ups three to a row, numbered from first."""
    margin, gap, columns, caption = round(width * Page.MARGIN / 1000), 60, 3, 310
    cell_w = (width - 2 * margin - (columns - 1) * gap) // columns
    blocks = []
    for name in names:
        image = finished_close_up(folder, name)
        image = image.resize((cell_w, round(image.height * cell_w / image.width)), Image.LANCZOS)
        blocks.append(image)
    # A very tall block would leave a hole beside it
    tallest = 1.35 * np.median([b.height for b in blocks])
    blocks = [b if b.height <= tallest else b.resize((round(b.width * tallest / b.height), round(tallest)), Image.LANCZOS)
              for b in blocks]
    overview = Image.open(folder / "overview.png").convert("RGB")
    ground = MapImage.load(folder / "overview.map.json")
    land = overview.copy()
    # The featured roads stand out from the others along their whole length
    roads = {STRETCHES[name].road for name in names}
    lay_bands(overview, [ground.xy(*np.array(line).T) for road in sorted(roads) for line in whole_roads[road]],
              FEATURED_M * ground.px_per_unit, 0.85, color=(12, 8, 16))
    # The close-ups' stretches: today's white, see-through, on the land itself rather than on the dark line
    shown = [ground.xy(*np.array(stretches[name]["route"]).T) for name in names]
    lay_bands(overview, shown, HIGHLIGHT_M * ground.px_per_unit, 0.0, shadow=0.7)
    lay_bands(overview, shown, HIGHLIGHT_M * ground.px_per_unit, 1.0, color=land)
    lay_bands(overview, shown, HIGHLIGHT_M * ground.px_per_unit, HIGHLIGHT_OPACITY, color=NEW_KEY)
    map_w = 2540
    k = map_w / overview.width
    overview = overview.resize((map_w, round(overview.height * k)), Image.LANCZOS)
    heights = [max(b.height for b in blocks[i:i + columns]) for i in range(0, len(blocks), columns)]
    map_x, map_y = width - margin - map_w, round(width * Page.MARGIN / 1000)
    top = map_y + overview.height + 80
    page = Page(width, Image.new("L", (width - 2 * margin, top + sum(heights) + len(heights) * caption - margin)))
    poster, d = page.image, page.draw
    poster.paste(overview, (map_x, map_y))
    veil = Image.new("RGBA", poster.size)
    pen = ImageDraw.Draw(veil)
    for i, name in enumerate(names, first):
        x, y = np.array(ground.lonlat(*to_lonlat.transform(*stretches[name]["middle"]))) * k + (map_x + 52, map_y - 40)
        pen.ellipse([x - 32, y - 32, x + 32, y + 32], fill=(13, 9, 17, 130))
        pen.text((x, y - 2), str(i), font=page.font(10.5, 500), fill=(255, 250, 242, 235), anchor="mm")
    poster.paste(veil, mask=veil)
    for i, word in enumerate(("The", "Way", "Through")):
        d.text((margin - 14, 400 + 360 * i), word, font=page.font(96, 500), fill=INK, anchor="ls")
    d.text((margin, 1300), "How the land around San Diego\nshapes its roads, old and new.", font=page.font(23), fill=INK, spacing=26)
    chip = (190, 64)
    for i, (key, text) in enumerate((("new", "The road today"), ("old", "The road before it"), ("water", "Water"))):
        y = map_y + overview.height - 264 + 100 * i
        poster.paste(Image.new("RGB", chip, WATER_KEY) if key == "water" else road_swatch(chip, key == "old"), (margin, y))
        d.text((margin + 235, y + 30), text, font=page.font(page.KEY), fill=INK, anchor="lm")
    y = top
    for row, height in enumerate(heights):
        for col in range(columns):
            i = row * columns + col
            name, block, x = names[i], blocks[i], margin + col * (cell_w + gap)
            s = STRETCHES[name]
            poster.paste(block, (x + (cell_w - block.width) // 2, y + height - block.height), block)
            base = y + height + 78
            d.text((x, base), str(i + first), font=page.font(17), fill=MUTED, anchor="ls")
            d.text((x + 116, base), s.title, font=page.font(17, 500), fill=INK, anchor="ls")
            d.text((x + 116, base + 66), s.note, font=page.font(12.5), fill=INK, anchor="ls")
            d.text((x + 116, base + 126), f"{stretches[name]['road_km']} km of road, {stretches[name]['line_km']} km in a "
                   "straight line", font=page.font(12.5), fill=MUTED, anchor="ls")
            if s.old_note:
                poster.paste(road_swatch((90, 34), True), (x + 116, base + 154))
                d.text((x + 226, base + 186), s.old_note[0].upper() + s.old_note[1:], font=page.font(11.8), fill=INK, anchor="ls")
        y += height + caption
    return page.finish(page.bottom, f"Close-ups face different ways; their heights are ×{EXAGGERATION}. Roads are drawn wider "
               "than life. Where today's road replaced the old one, they are drawn side by side. Data: Overture Maps, Terrain Tiles.")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_the_way_through")
    p.add_argument("--compose-only", action="store_true", help="Lay out the last renders again")
    p.add_argument("--only", nargs="+", choices=[*STRETCHES, "overview"], help="Render just these again")
    p.add_argument("--close-up-width", type=int, default=1700)
    p.add_argument("--overview-width", type=int, default=2400)
    p.add_argument("--cells", type=float, default=2.6e6, help="Grid cells in each close-up")
    p.add_argument("--samples", type=int, default=40)
    args = p.parse_args()
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    facts = folder / "stretches.json"
    stretches = json.loads(facts.read_text()) if facts.exists() else {}
    roads_file = folder / "whole_roads.json"
    whole_roads = json.loads(roads_file.read_text()) if roads_file.exists() else {}
    if not args.compose_only:
        features = Features()
        whole_roads = {road: [np.round(shapely.get_coordinates(line)).tolist()
                              for line, tags in zip(features.lines, features.tags) if road in tags]
                       for road in sorted({s.road for s in STRETCHES.values()})}
        roads_file.write_text(json.dumps(whole_roads))
        for name, stretch in STRETCHES.items():
            route = features.route(stretch)
            stretches[name] = {"middle": route[len(route) // 2].tolist(), "route": np.round(route).tolist(),
                               "road_km": round(20 * len(route) / 1000, 1),
                               "line_km": round(np.hypot(*(route[-1] - route[0])) / 1000, 1)}
        facts.write_text(json.dumps(stretches))
        for name in args.only or [*STRETCHES, "overview"]:
            if name == "overview":
                render_overview(features, folder / "overview.png", args.overview_width, args.samples)
                continue
            render_close_up(name, features, folder / f"{name}.png", args.close_up_width, args.samples, args.cells)
            print(f"  {name}: {stretches[name]['road_km']} km", flush=True)
    for page, names in enumerate(PAGES, 1):
        missing = [n for n in [*names, "overview"] if not (folder / f"{n}.png").exists()]
        if missing:
            print(f"Page {page} still needs: {missing}")
            continue
        poster = compose(folder, stretches, whole_roads, names, 1 + sum(map(len, PAGES[:page - 1])))
        out = folder / f"san_diego_the_way_through_{page}.png"
        poster.save(out)
        print(f"Page {page}: {out} {poster.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
