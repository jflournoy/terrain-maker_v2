"""The close-ups of The Way Through: tilted blocks of terrain, each along one stretch of road."""

import json
from typing import NamedTuple, Optional, Tuple

import numpy as np
import shapely
from PIL import Image
from rasterio import Affine
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from mountain_roads import COLORS
from poster_style import lay_shape
from region import HEIGHT_UNIT, TILE_CACHE, UTM, Grid, lonlat, utm
from road_lines import (SAME_WIDTHS, as_one, branches, carry_on, close_gaps, merged, one_line, settle, smoothstep,
                        stop_at, union)
from terrain_maker.terrain.color_mapping import paint, shoreline_colormap
from terrain_maker.terrain.elevation_tiles import bbox_tiles, tile_block
from terrain_maker.terrain.map_render import cut_out, render_perspective, terrain_from_grid
from terrain_maker.terrain.road_styling import grade_roads, resample_line

EXAGGERATION = 3.6
WATER_RGB, OTHER_RGB = (.15, .55, .70), (.3, .3, .32)
NEW_RGB, OLD_RGB = (255, 253, 248), (14, 12, 16)
NEW_OPACITY, OLD_OPACITY = 0.82, 0.76
NEW_WIDTH, OLD_WIDTH, OLD_EDGE_WIDTH = 0.76, 0.88, 1.12      # in road_m
EASE = 4      # how far, in road_m, an old road takes to come out from under today's


class Stretch(NamedTuple):
    road: str                     # its tag: "network|number", or a street name
    start: Tuple[float, float]    # latitude, longitude
    end: Tuple[float, float]
    title: str
    note: str
    flip: Optional[bool] = None   # which side to look from; None: the lower side
    river: Optional[str] = None   # a river to draw as a line
    aspect: float = 0.776         # picture height / width; above 1 the sides are cropped
    pitch: float = 47.0           # how steeply the camera looks down
    old: Tuple[str, ...] = ()     # tags of the road it replaced
    reach: Tuple[Tuple[float, float], ...] = ()   # more places the picture must take in
    old_branches: bool = False    # draw every part of the old road as it is, instead of one line


class Block:
    """The block of terrain along a route, turned so that the route runs across the picture.

    Attributes:
        dem, grid: Its heights, and a Grid with metres of its own: x along the route, y away from the camera.
        outline: Its outline in UTM.
        frame: The part of it, in its own metres, that lines are cut to.
        road_m: Width at which its roads are drawn.
    """

    def __init__(self, route, stretch, cells):
        for flip in (False, True) if stretch.flip is None else (stretch.flip,):
            self._lay_out(route, cells, flip, stretch.reach)
            self._read_heights()
            half = self.dem.shape[0] // 2
            if np.nanmean(self.dem[half:]) <= np.nanmean(self.dem[:half]):
                break             # the lower side is nearest the camera
        (rows, cols), cell = self.dem.shape, self.cell
        self.grid = Grid(Affine(cell, 0, 0, 0, -cell, rows * cell), self.dem.shape)
        self.width, self.depth = cols * cell, rows * cell
        self.frame = shapely.box(3 * cell, 3 * cell, (cols - 3) * cell, (rows - 3) * cell)
        self.road_m = max(np.hypot(*(route[-1] - route[0])) / 130, 2.2 * cell)

    def _lay_out(self, route, cells, flip, reach):
        chord = np.hypot(*(route[-1] - route[0]))
        along = (route[-1] - route[0]) / chord * (-1 if flip else 1)
        across = np.array([-along[1], along[0]])
        held = np.vstack([route, *(utm(*place) for place in reach)]) - route[0]
        x, y = held @ along, held @ across
        x0, x1 = x.min() - 0.07 * chord, x.max() + 0.07 * chord
        depth = max(np.ptp(y) + 0.2 * chord, 0.58 * (x1 - x0))
        self.cell = cell = ((x1 - x0) * depth / cells) ** 0.5
        corner = route[0] + along * x0 + across * (y.min() + y.max() + depth) / 2
        self.tf = Affine(along[0] * cell, -across[0] * cell, corner[0], along[1] * cell, -across[1] * cell, corner[1])
        self.shape = int(depth / cell), int((x1 - x0) / cell)

    def _read_heights(self):
        rows, cols = self.shape
        corners = np.array([self.tf * corner for corner in ((0, 0), (cols, 0), (cols, rows), (0, rows))])
        self.outline = shapely.Polygon(corners)
        lon, lat = lonlat(*corners.T)
        zoom = 12 if self.cell > 28 else 13 if self.cell > 14 else 14
        around = lat.min() - .01, lon.min() - .01, lat.max() + .01, lon.max() + .01
        tiles = tile_block(zoom, *bbox_tiles(around, zoom), TILE_CACHE)
        self.dem = np.full(self.shape, np.nan, np.float32)
        reproject(tiles.data, self.dem, src_transform=tiles.transform, src_crs=tiles.crs, dst_transform=self.tf,
                  dst_crs=UTM, dst_nodata=np.nan, resampling=Resampling.average if self.cell > 20 else Resampling.bilinear)

    def place(self, shape):
        """A UTM shape in the block's own metres."""
        return shapely.transform(shape, lambda xy: np.column_stack(self.grid.tf * (~self.tf * xy.T)))

    def clip(self, line):
        """The parts of a UTM line on the block, as lines in its own metres."""
        parts = shapely.get_parts(shapely.intersection(self.place(line), self.frame))
        return [resample_line(shapely.get_coordinates(part), 20.0) for part in parts if part.length > 40]

    def level_lakes(self, lakes):
        """Give each lake one height, that of its shore: the elevation data can be older than the lake."""
        dem = self.dem.copy()
        for lake in lakes:
            inside = self.grid.burn([lake])
            shore = ndimage.binary_dilation(inside, iterations=2) & ~inside
            if inside.any() and shore.any():
                dem[inside] = np.median(dem[shore])
        self.dem = dem


def render_close_up(stretch, system, path, width, samples, cells):
    """Render a stretch, and save where its roads run in the picture beside it, as .roads.json."""
    route = system.route(stretch.road, stretch.start, stretch.end)
    block = Block(route, stretch, cells)
    today, others = roads_today(block, route, stretch, system)
    drawn = as_one(today, block.road_m)
    old = road_before(block, drawn, stretch, system)
    layers = {**water_cover(block, stretch, system), "others": block.grid.lines(others, 0.28 * block.road_m)}
    ground = grade_roads(block.dem, block.grid.tf, today, width_m=0.5 * block.road_m, shoulder_m=0.6 * block.road_m,
                         max_cut_m=8)
    terrain = terrain_from_grid(ground, block.grid.tf, UTM, colors, layers, target_vertices=int(1.1 * ground.size))
    # Aim at the middle of the block's surface rather than of its sea level
    middle = float(np.median(block.dem))
    lift, tilt = middle * EXAGGERATION, np.radians(stretch.pitch)
    view = render_perspective(terrain, path, width, round(width * stretch.aspect), pitch=stretch.pitch,
                              look_at=(block.width / 2, block.depth / 2 + lift / np.tan(tilt)),
                              distance=2.6 * block.width + lift / np.sin(tilt), focal_length=74,
                              exaggeration=EXAGGERATION, samples=samples, sun_elevation=34, sun_azimuth=300,
                              sun_intensity=.10, sky_strength=.17, boundary_extension=True)
    x = np.array([block.width / 2, block.width / 2 + block.road_m])
    ends = view.xyz(x, [block.depth / 2] * 2, [middle * HEIGHT_UNIT] * 2)
    path.with_suffix(".roads.json").write_text(json.dumps({
        "width": float(np.hypot(*(ends[1] - ends[0]))), "same_within_m": SAME_WIDTHS * block.road_m,
        "old": in_picture(branches(old, drawn, block.road_m), view, ground, block),
        "today": in_picture(drawn, view, ground, block)}))


def roads_today(block, route, stretch, system):
    """The stretch's own road, and the other main roads on the block."""
    route = shapely.LineString(route)
    beside_route = route.buffer(25)      # the route already draws the road's own pieces along it
    others, split = [], []
    for i in system.index.query(block.outline):
        if stretch.road in system.tags[i]:
            split.append(shapely.difference(system.lines[i], beside_route))
        else:
            others += block.clip(system.lines[i])
    road = block.clip(route)
    split = [xy for line in merged(shapely.union_all(split)) for xy in block.clip(line)]
    split = worth_drawing(split, road, block)
    if split:
        # Whichever side stops first is joined to the one that goes on
        road, split = (carry_on(a, b, block.road_m, block.frame) for a, b in ((road, split), (split, road)))
    return road + split, others


def worth_drawing(split, road, block):
    """Which pieces of the road off the route to keep.

    They count where they are long, as the other side of a divided road is, or carry the road on past
    the route's ends to the frame. The rest are scraps.
    """
    longest = max((shapely.LineString(xy) for xy in road), key=lambda line: line.length)
    tips = [shapely.Point(longest.coords[k]) for k in (0, -1)]
    # Pieces that touch are one group: past its end the road may fork into two sides
    groups = shapely.get_parts(shapely.union_all([shapely.LineString(xy).buffer(0.5 * block.road_m) for xy in split]))
    onward = [group for group in groups if min(group.distance(tip) for tip in tips) < block.road_m
              and group.distance(block.frame.exterior) < 3 * block.road_m]
    return [xy for xy in split if shapely.LineString(xy).length > 18 * block.road_m
            or any(group.contains(shapely.Point(xy[0])) for group in onward)]


def road_before(block, today, stretch, system):
    """The road that the stretch replaced, where it ran."""
    if not stretch.old:
        return []
    road_m = block.road_m
    pieces = {line.wkb: line for tag in stretch.old for line in system.old[tag]}      # some carry several tags
    old = [xy for line in pieces.values() for xy in block.clip(line)]
    if stretch.old_branches:
        old = without_scraps(merged(union(as_one(close_gaps(old, 8 * road_m), road_m))), 3 * road_m)
    else:
        old = one_line(old, today, road_m)
    if not old:
        raise RuntimeError(f"No {stretch.old} near {stretch.title}")
    old = [stop_at(settle(xy, today, road_m), today, road_m, block.frame) for xy in old]
    return carry_on(old, today, road_m, block.frame)


def without_scraps(lines, shortest):
    """The lines, without those that touch no others and are short."""
    groups = shapely.get_parts(shapely.union_all(shapely.buffer(lines, 1.0)))
    large = [group for group in groups if np.hypot(*np.subtract(group.bounds[2:], group.bounds[:2])) > shortest]
    return [shapely.get_coordinates(line) for line in lines if any(group.intersects(line) for group in large)]


def water_cover(block, stretch, system):
    """Layers of water, and of the stretch's river. Also levels the block's lakes."""
    # Ponds too small to read as water at this scale are left out
    near = [i for i in system.water_index.query(block.outline) if system.water[i].area > (3 * block.road_m) ** 2]
    water = {i: block.place(shapely.make_valid(system.water[i])) for i in near}
    block.level_lakes([shape for i, shape in water.items() if system.still[i]])
    river = [xy for line in system.rivers.get(stretch.river, []) for xy in block.clip(line)]
    if stretch.river and not river:
        raise RuntimeError(f"No {stretch.river} near {stretch.title}")
    wet = block.grid.burn(water.values()) if water else np.zeros(block.shape)
    return {"water": wet.astype(np.float32), "river": block.grid.lines(river, 1.1 * block.road_m)}


def colors(z, water, river, others):
    rgb = shoreline_colormap(z, np.zeros(z.shape), **COLORS) / 255.0
    rgb = paint(paint(rgb, water, WATER_RGB), others, OTHER_RGB, 0.35)
    return (paint(rgb, river, WATER_RGB) * 255).astype(np.uint8)


def in_picture(lines, view, ground, block):
    """Lines on the ground as pixels of the render."""
    out = []
    for xy in lines:
        xy = resample_line(xy, block.road_m / 2)
        col, row = ~block.grid.tf * xy.T
        height = ndimage.map_coordinates(ground, [row - 0.5, col - 0.5], order=1, mode="nearest") * HEIGHT_UNIT
        out.append(np.round(view.xyz(*xy.T, height), 1).tolist())
    return out


def road_shapes(roads):
    """Today's roads, the dark of the old ones and the white around it, as three shapes that do not overlap."""
    px = roads["width"]
    today = shapely.union_all(shapely.buffer([shapely.LineString(line).simplify(0.8) for line in roads["today"]],
                                             NEW_WIDTH * px / 2))
    middle = shapely.MultiLineString(roads["today"])
    old, edge = (shapely.union_all([branch_band(shapely.LineString(line), width * px, middle, px) for line in roads["old"]])
                 for width in (OLD_WIDTH, OLD_EDGE_WIDTH))
    return today, shapely.difference(old, today), shapely.difference(edge, shapely.union(old, today))


def branch_band(path, width, today, px):
    """A band along an old road in pixels, narrow enough to hide under today's where it starts or ends on it."""
    path = path.simplify(0.3)
    along = np.linspace(0, path.length, max(int(path.length / px * 4), 2))
    points = shapely.line_interpolate_point(path, along)
    grown = np.ones(len(along))
    for end, distance in ((points[0], along), (points[-1], path.length - along)):
        if end.distance(today) < 0.25 * px:
            grown = np.minimum(grown, smoothstep(distance / min(EASE * px, path.length / 2)))
    narrow = 0.4 * px
    circles = shapely.buffer(points, (narrow + (width - narrow) * grown) / 2)
    return shapely.union_all([shapely.union(*pair).convex_hull for pair in zip(circles, circles[1:])])


def finished_close_up(path):
    """A close-up with its roads laid over it, see-through, and lit and shaded like the ground they lie on."""
    image = Image.open(path).convert("RGB")
    ground, (left, top) = cut_out(image)
    roads = json.loads(path.with_suffix(".roads.json").read_text())
    light = ndimage.gaussian_filter(np.asarray(image.convert("L"), np.float32), 1.0) + 12
    relief = np.clip(light / ndimage.gaussian_filter(light, 7 * roads["width"]), 0.7, 1.15)[..., None]

    def lit(color):
        return Image.fromarray(np.clip(np.array(color) * relief, 0, 255).astype(np.uint8))

    today, old, edge = road_shapes(roads)
    lay_shape(image, today, 0.0, shadow=0.5, blur=0.56 * roads["width"])
    lay_shape(image, shapely.union(today, edge), NEW_OPACITY, color=lit(NEW_RGB))
    lay_shape(image, old, OLD_OPACITY, color=OLD_RGB)
    image = image.crop((left, top, left + ground.width, top + ground.height))
    image.putalpha(ground.getchannel("A"))
    return image
