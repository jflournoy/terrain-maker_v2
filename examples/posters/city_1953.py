#!/usr/bin/env python
"""
San Diego, 1953: the government survey of 1952-55, from the border to Poway, over today's ground.

It hangs beside city_1904.py, in its style and near its scale. Eleven USGS sheets have the line work
parted from their flat colors, which differ from sheet to sheet, and are printed again in one set of
colors: rose where the city is built up, green for the groves, blue for water. A dark outline shows
where today's shore runs through the water of that time.

    python examples/posters/city_1953.py
    python examples/posters/city_1953.py --width 1000 --cell 26 --samples 8
    python examples/posters/city_1953.py --compose-only
    python examples/posters/city_1953.py --overhead
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio.transform import Affine
from scipy import ndimage

from city_1904 import HERE, PAPER, close_seams, compose, shore_line, todays_sea, view_ground, window_of
from city_1904 import colors as printed_map
from poster_style import poster_parser, save_print
from region import UTM, Grid, lonlat, utm
from scans import scan
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.map_render import ViewImage, render_perspective, terrain_from_grid
from terrain_maker.terrain.road_styling import grade_roads, resample_line, stylize_network
from terrain_maker.terrain.scanned_maps import Sheet, load_sheets, split_tint

VIEW = (32.535, -117.315, 32.9975, -116.880)      # the border to Poway, the ocean to El Cajon
OVERHEAD = (VIEW[0], -117.352, *VIEW[2:])      # from straight above, with more of the ocean to fill the page
BBOX = (32.50, -117.38, 33.02, -116.84)
EXAGGERATION = 5.0             # more than 1904's, as this view is from higher up, which flattens the hills
CREDIT = ("USGS survey, 1952\N{EN DASH}55. Rose: built up. The dark outline is today's shore. Population: 1950 census. "
          "Terrain Tiles, Overture Maps.")

# First printings: later ones of the same edition add in purple what was built by the 1970s
SHEETS = {
    "CA_Del Mar_289829_1953_24000_geo.tif": (32.875, -117.283, 33.0, -117.125),
    "CA_Poway Valley_294368_1952_24000_geo.tif": (32.875, -117.125, 33.0, -117.0),
    "CA_San Vicente Reservoir_300212_1955_24000_geo.tif": (32.875, -117.0, 33.0, -116.875),
    "CA_La Jolla_291982_1953_24000_geo.tif": (32.75, -117.2915, 32.875, -117.125),
    "CA_La Mesa_465822_1953_24000_geo.tif": (32.75, -117.125, 32.875, -117.0),
    "CA_El Cajon_290224_1955_24000_geo.tif": (32.75, -117.0, 32.875, -116.875),
    "CA_Point Loma_294279_1953_24000_geo.tif": (32.625, -117.2583, 32.75, -117.125),
    "CA_National City_293429_1953_24000_geo.tif": (32.625, -117.125, 32.75, -117.0),
    "CA_Jamul Mountains_291670_1955_24000_geo.tif": (32.625, -117.0, 32.75, -116.875),
    "CA_San Ysidro_300216_1953_24000_geo.tif": (32.5, -117.138, 32.625, -117.0),
    "CA_Otay Mesa_293806_1955_24000_geo.tif": (32.5, -117.0, 32.625, -116.875)}
# This sheet is 8' wide, but its file is placed as if it were 7.5' like the others
SQUEEZED = {"CA_Point Loma_294279_1953_24000_geo.tif": 7.5 / 8}
PALE_SEA = (32.50, -117.38, 32.752, -117.125)     # the sea on that sheet is hardly darker than its paper
SALT_PONDS = (32.5870, -117.1215, 32.6065, -117.0950)
# Channels of the Tijuana and Sweetwater marshes: water then and still, though not on today's shore
MARSHES = [(32.530, -117.142, 32.580, -117.095), (32.632, -117.1135, 32.6475, -117.095)]
FINER = 4                      # cells of a scan to one of the map
BUILT, GROVES = np.array([.96, .78, .70]), np.array([.86, .94, .76])      # these multiply the paper
SPECK_M2 = 4e4                 # patches of color smaller than this are left out
LINE_M = 80.0                  # and strips narrower than this, which are lines
# Long curves on open ground, the bends that the land asks for kept, and never far from the printed road
ROUTE_STYLE = {"open_m": 5000.0, "dictated_m": 700.0, "round_m": 900.0, "exaggerate": 0.3,
               "max_shift_m": 180.0, "join_m": 100.0}
ROUTE_M, ROUTE_RGB, ROUTE_OPACITY = 170.0, (1.0, .99, .97), 0.66      # wide, with the map showing through


def main():
    parser = poster_parser(__doc__, __file__, width=4400, cell=13.0, samples=48)
    parser.add_argument("--light", nargs=3, type=float, action="append", default=[], metavar=("LAT", "LON", "SIZE"),
                        help="another point of light; one on pale land needs a size near 1.7 to look as bright")
    parser.add_argument("--routes", type=Path,
                        help="JSON list of routes to draw as roads, each a list of [latitude, longitude]; "
                             "put one that others branch from before them")
    parser.add_argument("--overhead", action="store_true", help="look straight down; high ground still leans out from the middle")
    args = parser.parse_args()
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args)
    dem, grid = view_ground(args.cell, OVERHEAD if args.overhead else VIEW, BBOX, "dem_1953")
    lights = [(lat, lon, *height_at(lat, lon, dem, grid), size) for lat, lon, size in args.light]
    page = compose(Image.open(path), ViewImage.load(path.with_suffix(".view.json")), (16, 20), 1953,
                   "1953, pop. 334,400", CREDIT, darkest=24,
                   lights=[(*HERE, 0, 1), *lights])
    save_print(page, args.output_dir / "city_1953.png")


def height_at(lat, lon, dem, grid):
    """Heights of the ground at places, in metres."""
    rows, cols, inside = grid.locate(*utm(np.atleast_1d(lat), np.atleast_1d(lon)))
    if not inside.all():
        raise ValueError(f"{(~inside).sum()} of the places are not on the map")
    return dem[rows, cols]


def as_roads(routes, dem, grid):
    """Routes styled as one network of roads, and the ground graded for them."""
    lines = [resample_line(np.column_stack(utm(*np.transpose(route))), 30.0) for route in routes]
    lines = [road["styled"] for road in stylize_network(lines, dem, grid.tf, **ROUTE_STYLE)]
    return lines, grade_roads(dem, grid.tf, lines)


def colors(z, *layers):
    """The printed map with the routes on it. Their soft dark edge parts them from pale ground."""
    *layers, edge, route = layers
    rgb = printed_map(z, *layers) / 255
    return (255 * paint(paint(rgb, edge, (.05, .05, .08), .4), route, ROUTE_RGB, ROUTE_OPACITY)).astype(np.uint8)


def render(path, args):
    view = OVERHEAD if args.overhead else VIEW
    dem, grid = view_ground(args.cell, view, BBOX, "dem_1953")
    lines, tints = survey_on(grid)
    empty = np.isnan(lines).any(axis=2)
    if (empty & (dem > 5)).any():
        raise RuntimeError(f"The sheets leave {(empty & (dem > 5)).sum()} cells of land empty")
    built, groves, water = (tidy(mask & ~empty, grid.cell) for mask in kinds(tints))
    now = grid.burn(todays_sea(BBOX, "water_1953"))
    open_sea = ndimage.binary_opening(now, iterations=round(100 / grid.cell))      # not the canals dug since
    water |= empty | (open_sea & within(PALE_SEA, grid))
    water &= ~(within(SALT_PONDS, grid) & (tints[..., 0] > 0.9))      # they are printed paler than the bay
    wide = round(60 / grid.cell)
    made = tidy(ndimage.binary_opening(water & ~now & (dem < 15), iterations=max(1, wide // 2)), grid.cell, 2.5e5)
    made &= ndimage.binary_dilation(now, iterations=round(1500 / grid.cell))      # a drained pond is not the shore
    for marsh in MARSHES:
        made &= ~within(marsh, grid)

    rgb = np.where(empty[..., None], 1, lines) * PAPER
    for mask, tint in ((built, BUILT), (groves, GROVES)):
        rgb = rgb * paint(np.ones(rgb.shape), soft(mask), tint)
    made, water = soft(made), soft(water)
    layers = {"red": rgb[..., 0], "green": rgb[..., 1], "blue": rgb[..., 2], "made": made, "water": water,
              "shore": shore_line(made, water, args.cell), "road": np.zeros(dem.shape, np.float32)}
    if args.routes:
        lines, dem = as_roads(json.loads(args.routes.read_text()), dem, grid)
        route = grid.lines(lines, ROUTE_M)
        edge = ndimage.gaussian_filter(grid.lines(lines, 1.5 * ROUTE_M), 0.2 * ROUTE_M / grid.cell) * (1 - route)
    else:
        edge = route = np.zeros(dem.shape, np.float32)
    layers |= {"edge": edge, "route": route}
    layers = {name: layer.astype(np.float32) for name, layer in layers.items()}
    terrain = terrain_from_grid(dem, grid.tf, UTM, colors, layers, target_vertices=int(1.05 * dem.size))
    (x0, y0), (x1, y1) = utm(*view[:2]), utm(*view[2:])
    tall = grid.shape[0] * grid.cell
    camera = (dict(pitch=89.9, distance=1.5 * tall, focal_length=47) if args.overhead else
              dict(pitch=69, distance=2.5 * tall, focal_length=74))
    render_perspective(terrain, path, args.width, round(args.width * 1.25), look_at=((x0 + x1) / 2, (y0 + y1) / 2),
                       samples=args.samples, sun_elevation=36, sun_azimuth=305, sun_intensity=.10, sky_strength=.17,
                       exaggeration=EXAGGERATION, boundary_extension=True, **camera)


def survey_on(grid):
    """The line work and the flat colors of all the sheets."""
    lines, tints = (np.full((*grid.shape, 3), np.nan, np.float32) for _ in range(2))

    def lay(item):
        rows, cols, ink, tint = part_sheet(*item, grid)
        here = np.isfinite(ink).all(axis=2)
        lines[rows, cols][here], tints[rows, cols][here] = ink[here], tint[here]

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lay, SHEETS.items()))
    return close_seams(lines, grid.cell), close_seams(tints, grid.cell)


def part_sheet(name, frame, grid):
    """Where a sheet lies on the grid, its line work, and its flat colors as shares of its own paper."""
    rows, cols = window_of([Sheet(name, frame)], grid, pad_m=100)
    part = grid.window(rows, cols)
    fine = Grid(part.tf * Affine.scale(1 / FINER), (part.shape[0] * FINER, part.shape[1] * FINER))
    south, west, north, east = frame
    squeeze = SQUEEZED.get(name, 1)
    move = None
    if squeeze != 1:
        x = fine.centers()[0]
        move = (x - utm(south, east)[0]) * (1 - squeeze), np.zeros(fine.shape)
    sheet = scan(name, (south, east - squeeze * (east - west), north, east))
    ink, tint = split_tint(load_sheets([sheet], fine.tf, fine.shape, UTM, move), FINER)
    # The dots that woods are printed in are too fine to part, so take out half of what they darken, and their color
    missing = np.isnan(ink)
    dots = ndimage.median_filter(np.where(missing, 1, ink), size=(9, 9, 1))
    ink = np.clip(ink * np.sqrt(dots.mean(axis=2, keepdims=True)) / dots, 0, 1)
    return rows, cols, ink, tint / np.nanpercentile(tint, 97, axis=(0, 1))


def kinds(tints):
    """Masks of what is built up, groves and water, from how much red, green and blue light the tint takes out."""
    red, green, blue = np.moveaxis(-np.log(np.clip(np.nan_to_num(tints, nan=1), 0.02, 1)), 2, 0)
    built = (green - red > 0.12) & (blue - green < 0.15)
    groves = (red - green > 0.12) & (blue - green > 0.6)
    water = (red > 0.035) & (red - green > 0.006) & (blue - red < 0.02)
    return built, groves, water


def tidy(mask, cell, smallest=SPECK_M2):
    """A mask without lines and specks."""
    r = max(1, round(LINE_M / 2 / cell))
    mask = ndimage.binary_opening(ndimage.binary_closing(mask, iterations=r), iterations=r)
    patches, _ = ndimage.label(mask)
    large = np.bincount(patches.ravel()) * cell ** 2 > smallest
    large[0] = False
    return large[patches]


def within(box, grid):
    """Mask of the cells in a (south, west, north, east) box."""
    (south, west, north, east), (lon, lat) = box, lonlat(*grid.centers())
    return (lat > south) & (lat < north) & (lon > west) & (lon < east)


def soft(mask):
    """A mask with soft edges."""
    return ndimage.gaussian_filter(mask.astype(np.float32), 0.7)


if __name__ == "__main__":
    main()
