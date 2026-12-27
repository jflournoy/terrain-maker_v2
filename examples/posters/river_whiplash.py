#!/usr/bin/env python
"""
River Whiplash: where water goes when a dry region gets a big storm, and which of it people do not expect.

Seen from over the ocean: the rivers people know, FEMA's 100-year and 500-year flood zones, and
"hidden" channels, which carry a serious flow in a 100-year storm but are not on a named stream and lie
outside the 100-year zone. The name echoes "hydroclimate whiplash", the term of Daniel Swain and
colleagues for fast swings between very dry and very wet (https://doi.org/10.1038/s43017-024-00624-z).

This is not a hazard map. Hidden channels are modeled from the shape of the land, without storm drains
and dams, with the USGS regional equations for natural streams. FEMA's and USGS's data stop at the
border, so Mexico is dimmed.

    python examples/posters/river_whiplash.py
    python examples/posters/river_whiplash.py --width 1200 --samples 8 --target-vertices 3000000
    python examples/posters/river_whiplash.py --compose-only
"""

import json

import numpy as np
import pyarrow.compute as pc
import shapely
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFilter
from rasterio import Affine
from scipy import ndimage

from poster_style import INK, MUTED, TODAY, Page, poster_parser, rocks_of, save_print
from region import (
    DATA, HEIGHT_UNIT, MAIN_ROADS, SAN_DIEGO, UTM, Grid, elevation, north_of_border, on_structure, overture, utm)
from runoff import area_km2, storm_flow
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask
from terrain_maker.terrain.hydrology.drainage_tree import drain_to_water
from terrain_maker.terrain.map_render import ViewImage, cut_out, render_perspective, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.visualization.flow_lines import flow_lines
from terrain_maker.terrain.water_bodies import download_flood_zones, query_arcgis_layer

BBOX = (32.50, -117.30, 33.00, -116.80)   # south, west, north, east
CELL_M = 15.0
FOLDER = DATA / "san_diego_river_whiplash"
NHD_STREAMS = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6"
CREDIT = "Channels are modeled; this is not a hazard map. FEMA, USGS, PRISM, WorldClim, Overture Maps, Terrain Tiles."

STORM_YEARS, MIN_FLOW, MIN_KM2 = 100, 5.0, 0.4   # a channel counts from this many m3/s; streams are traced from this area
KNOWN_M, LAKE_M = 120.0, 250.0            # a hidden channel is this far from named streams, and from lakes and the sea
HIDDEN_KM = 0.8                           # and at least this long
NEAR_CHANNEL_M = 30.0                     # buildings this near a hidden channel are counted
TOWN_BUILDINGS = 8                        # in a square of 13 cells

LOOK_AT, HEADING, PITCH = (32.772, -117.075), 50.0, 44.0
DISTANCE_M, EXAGGERATION = 88_000.0, 4.0
FAR_M = 21_500.0                          # the land ends this far beyond LOOK_AT, just inside the frame
OPEN_SEA = (1300, 500)                    # cells of sea added west and south, to fill the frame
NAVAL_BASE = (32.722, -117.225, 32.685, -117.165)   # its ships stand up as spikes: north, west, south, east
HALOS_M, HALO, GLOW = (95.0, 360.0), 0.45, 0.25      # how far bright water shines on what is around it, and how much

LAND = LinearSegmentedColormap.from_list("land", ["#2a2422", "#3d332d", "#6b5747", "#a88f74"])
# Painted in this order: layer, color, opacity
PAINT = [("mexico", (.10, .09, .09), .6), ("roads", (.62, .55, .48), .35), ("buildings", (.66, .58, .50), .45),
         ("highways", (.80, .72, .62), .6), ("zone500", (.08, .36, .60), .9), ("zone100", (.05, .50, .90), .95),
         ("lakes", (.13, .24, .33), 1), ("known", (.80, .95, 1.), .9), ("buildings500", (.55, .85, 1.), .9),
         ("buildings100", (.95, 1., 1.), .95), ("hidden_wild", (.75, .36, .14), .7), ("hidden", (1., .42, .06), 1),
         ("buildings_hidden", (1., .88, .45), 1), ("wet_roads", (1., 1., 1.), .9), ("sea", (.012, .03, .06), 1)]

# Name, latitude, longitude, height (m), offset of the name in 1/4200ths of the width, anchor, size
STREAMS = [("San Diego River", 32.7713, -117.1510, 10, (230, 30), "ls", 18),
           ("Tijuana River", 32.5500, -117.0850, 5, (-330, 60), "rs", 15.3),
           ("El Cajon", 32.797, -116.962, 130, (250, -190), "ls", 18),
           ("Los Peñasquitos Creek", 32.9367, -117.1513, 60, (-70, -240), "ls", 15.3),
           ("Sweetwater River", 32.6582, -117.0453, 20, (190, -60), "ls", 15.3),
           ("Chollas Creek", 32.7211, -117.1008, 30, (-130, -190), "rs", 15.3),
           ("Rose Creek", 32.8325, -117.2303, 20, (-20, 215), "ms", 15.3)]
PLACES = [("Mission Bay", 32.780, -117.232), ("San Diego Bay", 32.672, -117.150), ("Coronado", 32.683, -117.180),
          ("Downtown", 32.716, -117.160), ("La Jolla", 32.846, -117.262), ("Pacific Ocean", 32.790, -117.285)]
CHALK, PLACE_RGB = (247, 243, 235), (184, 191, 201)


def main():
    args = poster_parser(__doc__, __file__, width=4200, samples=48, target_vertices=9_000_000).parse_args()
    path, counted = args.output_dir / "render.png", args.output_dir / "counts.json"
    if not args.compose_only:
        city = City()
        print(city.counts())
        render(path, city, args)
        counted.write_text(json.dumps(city.counts()))
    picture, view = Image.open(path).convert("RGB"), ViewImage.load(path.with_suffix(".view.json"))
    save_print(compose(picture, view, json.loads(counted.read_text())), args.output_dir / "river_whiplash.png")


class City:
    """What the storm meets, all as masks on one grid."""

    def __init__(self):
        dem, self.grid = elevation(BBOX, CELL_M, FOLDER / "dem_15m.tif", zoom=13)
        self.sea = detect_ocean_mask(dem, 1.0, borders=("left",), min_island_cells=2000)
        self.dem = np.where(self.sea, 0, dem).astype(np.float32)
        self.us = north_of_border(*self.grid.centers())
        self.zone100 = self.flood_zone("zone100") & ~self.sea
        self.zone500 = self.flood_zone("zone500", "ZONE_SUBTY LIKE '0.2 PCT%'") & ~self.zone100 & ~self.sea
        self.lakes = self.grid.burn(large_lakes())
        self.houses = self.count_buildings()
        self.channels = Channels(self)
        self.near_hidden = (self.grid.distance(self.channels.cells(self.channels.in_town)) <= NEAR_CHANNEL_M) & ~self.zone100

    def flood_zone(self, name, *subtype):
        shapes = saved_shapes(name, lambda: download_flood_zones(BBOX, *subtype))
        return self.grid.burn([shape for _, shape in shapes])

    def count_buildings(self):
        """Buildings by the middle of their bounding boxes, in each cell."""
        box = overture(BBOX, "buildings", "building", ["id"], FOLDER / "building")["bbox"]
        west, east, south, north = (pc.struct_field(box, side).to_numpy() for side in ("xmin", "xmax", "ymin", "ymax"))
        row, col, here = self.grid.locate(*utm((south + north) / 2, (west + east) / 2))
        houses = np.zeros(self.grid.shape, np.float32)
        np.add.at(houses, (row[here], col[here]), 1)
        return houses

    def counts(self):
        """Buildings on the US side: in the 100-year zone, in the 500-year zone, and beside hidden channels."""
        masks = {"zone100": self.zone100, "zone500": self.zone500, "hidden": self.near_hidden & ~self.zone500}
        return {name: int(self.houses[mask & self.us].sum()) for name, mask in masks.items()}

    def layers(self):
        """How much each thing in PAINT covers each cell, 0-1."""
        built, elsewhere = self.houses > 0, ~self.zone100 & ~self.zone500 & ~self.near_hidden
        layers = {"mexico": ~self.us & ~self.sea, "zone500": self.zone500 & self.us, "zone100": self.zone100 & self.us,
                  "lakes": self.lakes & ~self.sea, "sea": self.sea, "buildings100": built & self.zone100,
                  "buildings500": built & self.zone500, "buildings_hidden": built & self.near_hidden,
                  "buildings": built & elsewhere, **self.channels.layers(), **self.roads()}
        return {name: layer.astype(np.float32) for name, layer in layers.items()}

    def roads(self):
        """Main roads, and the stretches in the 100-year zone that are not on a bridge."""
        highways, roads, wet = [], [], []
        zone = ndimage.binary_erosion(self.zone100) & self.us
        table = overture(BBOX, "transportation", "segment", ["geometry", "class", "road_flags"], FOLDER / "segment")
        for road in table.to_pylist():
            if road["class"] not in MAIN_ROADS:
                continue
            line = project_shapes(road["geometry"], UTM)
            if road["class"] in ("motorway", "trunk"):
                highways.append(shapely.get_coordinates(line))
            elif road["class"] != "tertiary":
                roads.append(shapely.get_coordinates(line))
            wet += self.stretches_in(zone, line, road["road_flags"])
        cover = {"highways": (highways, 45.0), "roads": (roads, 24.0), "wet_roads": (wet, 50.0)}
        return {name: self.grid.lines(lines, width, supersample=2) for name, (lines, width) in cover.items()}

    def stretches_in(self, mask, line, flags):
        """The parts of a road on the ground inside a mask, as lines with a point every 10 m."""
        count = max(2, int(line.length / 10))
        along = np.linspace(0, 1, count)
        xy = shapely.get_coordinates(shapely.line_interpolate_point(line, along, normalized=True))
        row, col, inside = self.grid.locate(*xy.T)
        inside[inside] = mask[row[inside], col[inside]]
        inside &= ~on_structure(flags, along)
        runs = np.split(np.arange(count), np.flatnonzero(np.diff(inside)) + 1)
        return [xy[run] for run in runs if inside[run[0]] and len(run) > 3]


class Channels:
    """Every stream in the city, segment by segment, sorted into known and hidden ones.

    Attributes:
        known: Segments on a named stream.
        in_town, wild: Hidden ones, with and without buildings around them.
    """

    def __init__(self, city):
        self.grid, sea = city.grid, city.sea
        tree = drain_to_water(city.dem, sea)
        lines = flow_lines(tree, area_km2(tree, sea, CELL_M), MIN_KM2, city.dem)
        self.row, self.col = np.divmod(lines.cell, self.grid.shape[1])
        self.paths = np.stack(self.grid.tf * (lines.segments[..., 0], lines.segments[..., 1]), axis=-1)
        self.flow = storm_flow(tree, sea, self.grid, STORM_YEARS)[self.row, self.col]

        streams = saved_shapes("nhd_streams", lambda: query_arcgis_layer(NHD_STREAMS, BBOX, fields="gnis_name"))
        named = self.grid.burn([line.buffer(60) for properties, line in streams if properties.get("gnis_name")])
        serious = (self.flow >= MIN_FLOW) & self.on(city.us)
        self.known = serious & self.on(named & ~city.lakes)
        unmarked = (self.grid.distance(named) > KNOWN_M) & (self.grid.distance(city.lakes | sea) >= LAKE_M) & ~city.zone100
        hidden = self.long_ones(serious & self.on(unmarked))
        town = self.on(ndimage.uniform_filter(city.houses, 13) * 13 ** 2 >= TOWN_BUILDINGS)
        self.in_town, self.wild = hidden & town, hidden & ~town

    def on(self, mask):
        """Which segments start on a cell of a mask."""
        return mask[self.row, self.col]

    def cells(self, chosen):
        """Mask of the cells where chosen segments start."""
        mask = np.zeros(self.grid.shape, bool)
        mask[self.row[chosen], self.col[chosen]] = True
        return mask

    def long_ones(self, chosen):
        """The chosen segments that belong to channels longer than HIDDEN_KM in all."""
        km = np.hypot(*(self.paths[:, 1] - self.paths[:, 0]).T) / 1000
        channel = self.on(ndimage.label(ndimage.binary_dilation(self.cells(chosen), iterations=3))[0])
        return chosen & (np.bincount(channel[chosen], km[chosen], minlength=channel.max() + 1)[channel] > HIDDEN_KM)

    def layers(self):
        width = 34 * np.maximum(self.flow, MIN_FLOW) ** 0.28
        drawn = {"known": (self.known, 75.0), "hidden": (self.in_town, width[self.in_town]),
                 "hidden_wild": (self.wild, 0.6 * width[self.wild])}
        return {name: self.grid.lines(list(self.paths[chosen]), wide, supersample=2)
                for name, (chosen, wide) in drawn.items()}


def saved_shapes(name, download):
    """(properties, UTM shape) of GeoJSON features, downloaded once."""
    path = FOLDER / f"{name}.geojson"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(download()))
    features = [feature for feature in json.loads(path.read_text())["features"] if feature["geometry"]]
    shapes = project_shapes([shapely.geometry.shape(feature["geometry"]) for feature in features], UTM)
    return list(zip((feature["properties"] for feature in features), shapes))


def large_lakes(min_m2=2e4):
    table = overture(BBOX, "base", "water", ["geometry", "subtype"], FOLDER / "water")
    shapes = [row["geometry"] for row in table.to_pylist() if row["subtype"] in ("lake", "reservoir", "pond", "ocean")]
    return [shape for shape in project_shapes(shapes, UTM) if "Polygon" in shape.geom_type and shape.area > min_m2]


def render(path, city, args):
    dem = city.dem.copy()
    north, west, south, east = NAVAL_BASE
    (top, left), (bottom, right) = city.grid.at(north, west), city.grid.at(south, east)
    base = np.s_[int(top):int(bottom), int(left):int(right)]
    dem[base] = np.minimum(dem[base], 8)
    layers = {name: with_open_sea(layer, in_west=name == "sea", in_south=name in ("sea", "mexico"))
              for name, layer in city.layers().items()}
    grid = Grid(city.grid.tf * Affine.translation(-OPEN_SEA[0], 0), layers["sea"].shape)
    dem = with_open_sea(dem, False, True)
    rgb = LAND(np.clip(dem / 1000, 0, 1) ** 0.7)[..., :3].astype(np.float32)
    for name, color, opacity in PAINT:
        rgb = paint(rgb, layers[name], color, opacity).astype(np.float32)
    rgb, shine = shining(rgb, grid.cell)
    shown = dict(zip(("red", "green", "blue"), np.moveaxis(rgb, 2, 0))) | {"shine": shine}
    dem = np.where(beyond(grid) > FAR_M, np.nan, dem).astype(np.float32)
    terrain = terrain_from_grid(dem, grid.tf, UTM, colors, shown, target_vertices=args.target_vertices)
    render_perspective(terrain, path, args.width, round(args.width * 0.7333), look_at=utm(*LOOK_AT), heading=HEADING,
                       pitch=PITCH, distance=DISTANCE_M, focal_length=70, exaggeration=EXAGGERATION, samples=args.samples,
                       sun_elevation=30, sun_azimuth=330, sun_intensity=0.13, sky_strength=0.24, glow=GLOW)


def colors(z, red, green, blue, shine):
    """What shines has a low alpha."""
    return (255 * np.clip(np.stack([red, green, blue, 1 - shine], axis=-1), 0, 1)).astype(np.uint8)


def beyond(grid):
    """How far each cell is beyond LOOK_AT, in metres along the way the camera looks."""
    (x, y), (x0, y0), turn = grid.centers(), utm(*LOOK_AT), np.radians(HEADING)
    return (x - x0) * np.sin(turn) + (y - y0) * np.cos(turn)


def shining(rgb, cell):
    """The ground with bright, saturated water spilling light on what is around it, and how much each cell shines."""
    source = np.clip((rgb.max(axis=2) - rgb.min(axis=2) - 0.45) / 0.3, 0, 1)[..., None] * rgb
    halo = sum(HALO * ndimage.gaussian_filter(source, (reach / cell, reach / cell, 0)) for reach in HALOS_M)
    halo = np.clip(halo, 0, 1)
    return 1 - (1 - rgb) * (1 - halo), halo.max(axis=2)


def with_open_sea(grid, in_west, in_south):
    """A grid with OPEN_SEA around it: 1 or 0 to the west; to the south its last row goes on, or 0."""
    west, south = OPEN_SEA
    grid = np.pad(grid, ((0, south), (west, 0)), mode="edge")
    grid[:, :west] = in_west
    if not in_south:
        grid[-south:] = 0
    return grid


# Page ---------------------------------------------------------------------------------------------


def compose(picture, view, counts):
    ground, corner = cut_out(picture)
    page = Page((24, 20), ground, "River Whiplash", SAN_DIEGO, TODAY, below=0.95, corner=corner,
                rocks=rocks_of(BBOX))
    label(page, view, picture.width / 4200)
    legend(page, {name: int(float(f"{count:.2g}")) for name, count in counts.items()})
    return page.finish(CREDIT)


def label(page, view, k):
    """Names of streams, with leader lines, and of places. k is the picture's scale to 4200 pixels."""
    px = page.px
    marks = Image.new("RGBA", page.image.size)
    pen = ImageDraw.Draw(marks)
    words = []
    for name, lat, lon, height, (dx, dy), anchor, size in STREAMS:
        x, y = view.lonlat(lon, lat, height * HEIGHT_UNIT) + page.origin
        at = (x + dx * k, y + dy * k)
        side = {"l": 10, "r": -10, "m": 0}[anchor[0]]
        pen.line([x, y, at[0] + side * k, at[1] + (18 if dy < 0 else -3 * size) * k], fill=(*CHALK, 120), width=px(0.9))
        pen.ellipse([x - px(2), y - px(2), x + px(2), y + px(2)], fill=(*CHALK, 220))
        words.append((name, at, page.font(size, 600), CHALK, anchor))
    for name, lat, lon in PLACES:
        at = tuple(view.lonlat(lon, lat, 0) + page.origin)
        words.append((name, at, page.font(13.5, 500, italic=True), PLACE_RGB, "mm"))
    shadow = Image.new("L", page.image.size)
    for text, at, face, _, anchor in words:
        ImageDraw.Draw(shadow).text(at, text, font=face, fill=172, anchor=anchor, stroke_width=px(2.6))
    page.image.paste((8, 8, 10), mask=shadow.filter(ImageFilter.GaussianBlur(px(3))))
    page.image.paste(marks, mask=marks)
    for text, at, face, color, anchor in words:
        page.draw.text(at, text, font=face, fill=color, anchor=anchor)


def legend(page, counts):
    items = [((142, 205, 232), "Known rivers", "on the national stream map"),
             ((70, 150, 240), f"{counts['zone100']:,} buildings", "in the 100-year flood zone"),
             ((42, 92, 150), f"{counts['zone500']:,} more", "in the 500-year zone"),
             ((255, 122, 40), f"{counts['hidden']:,} more", "beside hidden storm channels")]
    inch, y = page.inch, page.floor - page.inch(1.05)
    for i, (color, head, note) in enumerate(items):
        x = page.margin + i * (page.image.width - 2 * page.margin) // len(items)
        page.draw.rounded_rectangle([x, y, x + inch(0.7), y + inch(0.08)], inch(0.04), fill=color)
        page.draw.text((x, y + inch(0.43)), head, font=page.type(0.34, 500), fill=INK, anchor="ls")
        page.draw.text((x, y + inch(0.73)), note, font=page.type(0.25), fill=MUTED, anchor="ls")


if __name__ == "__main__":
    main()
