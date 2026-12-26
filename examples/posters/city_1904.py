#!/usr/bin/env python
"""
San Diego, 1904: the government survey of 1901-02, laid over today's ground.

Four USGS sheets are moved into place by matching their contours to a modern elevation model,
joined, cleaned of their stains, and draped on the ground they drew. The road that US 395 came to
follow is drawn stronger, and a dark outline shows where today's shore runs through the old water.

    python examples/posters/city_1904.py
    python examples/posters/city_1904.py --width 1200 --cell 26 --samples 8
    python examples/posters/city_1904.py --compose-only
"""

import numpy as np
import shapely
from PIL import Image
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from poster_style import Page, lay_bands, poster_parser, save_print
from region import HEIGHT_UNIT, SAN_DIEGO, UTM, Grid, elevation, lonlat, overture, utm
from scans import SCAN_DIR, scan
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.map_render import ViewImage, cut_out, render_perspective, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.scanned_maps import (
    Shifts, contour_ink, fit_shift, follow_line, load_sheets, mapped_water, measure_shifts, paper_color, water_ink)

VIEW = (32.538, -117.338, 32.925, -116.826)   # the border to Miramar, the ocean to the hills past El Cajon
BBOX = (32.50, -117.38, 32.96, -116.74)       # everything the sheets need for matching
EXAGGERATION = 3.0
HERE = (32.71095, -117.16632)                 # 500 W Harbor Drive, where the map hangs: a small point of light
CREDIT = "USGS survey, 1901\N{EN DASH}02. The dark outline is today's shore. Terrain Tiles, Overture Maps."

# Early printings: later ones of the same edition add streets and buildings from 1930
# The frames are at 117.25 W, but the surveyors drew the coast on past them, to the edge of the paper
# Sheets that share a survey net are moved together. Later groups cover earlier ones where they overlap
SHEETS = [{"CA_Cuyamaca_299308_1903_125000_geo.tif": (32.50, -117.00, 32.80, -116.70)},
          {"CA_Elcajon_297402_1903_62500_geo.tif": (32.75, -117.00, 33.00, -116.75)},
          {"CA_La Jolla_297910_1903_62500_geo.tif": (32.75, -117.2885, 33.00, -117.00),
           "CA_San Diego_298878_1904_62500_geo.tif": (32.50, -117.2875, 32.75, -117.00)}]
COAST = 2                      # the group with the bays
FRAME_WEST = -117.249          # the printed frame of its sheets
BORDER = 32.545                # the paper is blank south of here, and the coast stops
MATCH_CELL_M = 8.0
STAINS_M = ((600.0, 5000.0), (240.0, 1250.0))   # windows to follow the paper's color over, this far in from its edges
SEAM_M = 150.0                 # gaps between moved sheets up to this wide are closed
FADE_M = 500.0                 # the scans fade into open ocean over this distance
TIDE_M = 2.3                   # marsh that is no higher than this today is still marsh
# Open water in 1904: the ocean, San Diego Bay (three places), False Bay on both sides of Crown Point,
# and Spanish Bight
WATER_SEEDS = [(32.655, -117.20), (32.72, -117.205), (32.7279, -117.1859), (32.6782, -117.1346),
               (32.7863, -117.2219), (32.7862, -117.2436), (32.6965, -117.1935)]
# The road from the city by the mission and Murphy Canyon to Poway
POWAY_ROAD = [
    (32.94872, -117.06245), (32.92789, -117.05396), (32.91648, -117.05137), (32.89663, -117.05865),
    (32.85095, -117.10799), (32.82167, -117.11853), (32.79737, -117.11321), (32.78645, -117.11320),
    (32.77991, -117.10109), (32.77238, -117.09662), (32.77040, -117.09028), (32.76762, -117.08440),
    (32.76217, -117.08263), (32.75840, -117.08028), (32.75601, -117.09167), (32.75520, -117.10494),
    (32.75519, -117.11844), (32.75518, -117.13371), (32.74871, -117.14897), (32.72738, -117.14658),
    (32.71993, -117.14774),
]
ROAD_M = 62.0
SHORE_M = 45.0

PAPER = np.array([.975, .885, .690])
WATER = np.array([.56, .77, .84])             # multiplies the paper
HEIGHTS_M = (0.0, 120.0, 350.0, 900.0)        # and so do these, at these heights
TINTS = np.array([(.86, .95, .88), (.95, .98, .88), (1.0, .96, .86), (1.0, .87, .81)])
ROAD_RGB, SHORE_RGB = np.array([92, 24, 26]) / 255, (.13, .10, .12)
LIGHT_RGB, LIGHT_R = (255, 252, 240), 3.2
ROUTE_PX, ROUTE_RGB, ROUTE_OPACITY = 17, (255, 253, 248), 0.62      # wide, with the hills showing through


def main():
    args = poster_parser(__doc__, __file__, width=5000, cell=13.0, samples=48).parse_args()
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args)
    save_print(compose(Image.open(path), ViewImage.load(path.with_suffix(".view.json"))),
               args.output_dir / "city_1904.png")


def render(path, args):
    groups = [[scan(*sheet) for sheet in group.items()] for group in SHEETS]
    shifts, made, water, coast = fit_survey(groups)
    dem, grid = view_ground(args.cell)
    rgb = survey_on(groups, shifts, grid)
    empty = np.isnan(rgb).any(axis=2)
    if (empty & (dem > 5)).any():
        raise RuntimeError(f"The sheets leave {(empty & (dem > 5)).sum()} cells of land empty")
    rgb = fade_into_ocean(clean_margin(rgb, dem, grid), empty, dem, grid)
    from_road = metres_from_road(rgb, grid)
    rgb = paint(rgb, np.clip((1.3 - from_road / ROAD_M) / 0.6, 0, 1), PAPER, 0.5)      # clear paper beside the road
    road = np.clip((ROAD_M / 2 - from_road) / grid.cell + 0.5, 0, 1).astype(np.float32)
    made, water = coast_mask(made, coast, grid), coast_mask(water, coast, grid)
    water = np.maximum(water, ndimage.gaussian_filter((empty & (dem <= 5)).astype(np.float32), 1.5))
    print(f"Land made since 1904: {(made * (dem > TIDE_M)).sum() * args.cell ** 2 / 1e6:.1f} km2")

    layers = {"red": rgb[..., 0], "green": rgb[..., 1], "blue": rgb[..., 2], "made": made, "water": water,
              "shore": shore_line(made, water, args.cell), "road": road}
    terrain = terrain_from_grid(dem, grid.tf, UTM, colors, layers, target_vertices=int(1.05 * dem.size))
    (x0, y0), (x1, y1) = utm(*VIEW[:2]), utm(*VIEW[2:])
    render_perspective(terrain, path, args.width, round(args.width * 0.8), look_at=((x0 + x1) / 2, (y0 + y1) / 2),
                       pitch=56, distance=2.35 * grid.shape[1] * grid.cell, focal_length=74, exaggeration=EXAGGERATION,
                       samples=args.samples, sun_elevation=36, sun_azimuth=305, sun_intensity=.10, sky_strength=.17,
                       boundary_extension=True)


def colors(z, red, green, blue, made, water, shore, road):
    """The printed map, tinted by height on land and blue on the water of 1904."""
    tint = np.stack([np.interp(z, HEIGHTS_M, band) for band in TINTS.T], axis=-1)
    dry = 1 - np.clip(np.maximum(water, made), 0, 1)
    wash = paint(np.ones((*z.shape, 3)), dry, tint)
    for wet in (water, made):
        wash = wash * paint(np.ones((*z.shape, 3)), wet, WATER)
    rgb = np.stack([red, green, blue], axis=-1) * wash
    rgb = paint(paint(rgb, shore, SHORE_RGB, 0.6), road, ROAD_RGB, 0.82)
    return (255 * np.clip(rgb, 0, 1)).astype(np.uint8)


# Fitting the survey to the ground -----------------------------------------------------------------


def fit_survey(groups):
    """Match the survey to today's ground.

    Returns:
        Each group's Shifts; masks of the land made since 1904 and of today's sea; and their Grid.
    """
    # This takes minutes, so it is kept until anything it depends on changes
    path, key = SCAN_DIR / "survey_fit.npz", repr((SHEETS, BBOX, MATCH_CELL_M, WATER_SEEDS, FRAME_WEST, BORDER))
    if path.exists():
        with np.load(path) as fit:
            if str(fit["key"]) == key:
                shifts = [Shifts(*fit[f"shifts{i}"]) for i in range(len(groups))]
                return shifts, fit["made"], fit["now"], Grid(Affine(*fit["tf"]), fit["made"].shape)
    dem, grid = elevation(BBOX, MATCH_CELL_M, SCAN_DIR / "match_dem_county.tif", zoom=13)
    shifts = [measure_group(group, dem, grid) for group in groups]
    rows, cols = window_of(groups[COAST], grid)
    coast = grid.window(rows, cols)
    made, now = made_land(groups[COAST], shifts[COAST], dem[rows, cols], coast)
    np.savez_compressed(path, key=key, made=made, now=now, tf=np.array(coast.tf[:6]),
                        **{f"shifts{i}": np.array(found) for i, found in enumerate(shifts)})
    return shifts, made, now, coast


def measure_group(group, dem, grid):
    """How far a group of sheets must move, window by window, for its contours to fit the ground."""
    rows, cols = window_of(group, grid)
    part = grid.window(rows, cols)
    rgb = load_sheets(group, part.tf, part.shape, UTM)
    shifts = measure_shifts(contour_ink(rgb, paper_color(rgb)), dem[rows, cols], part.tf)
    (east, north), rms = fit_shift(shifts, part.tf, part.shape)
    print(f"{group[0].path}: moved {east.mean():.0f} m east, {north.mean():.0f} m north; windows agree to {rms:.0f} m")
    return shifts


def made_land(group, shifts, dem, grid):
    """Masks of what was water or marsh on the survey and is land today, and of today's sea."""
    rgb = load_sheets(group, grid.tf, grid.shape, UTM, fit_shift(shifts, grid.tf, grid.shape)[0])
    # The printed frame has ink of its own. Past it the drawn coast has gaps, and nothing was filled there
    inside = ndimage.binary_erosion(np.isfinite(rgb).all(axis=2), iterations=3)
    lon, lat = lonlat(*grid.centers())
    inside &= (lon > FRAME_WEST) & (lat > BORDER)
    seeds = [tuple(int(v) for v in grid.at(*place)) for place in WATER_SEEDS]
    water, marsh = mapped_water(water_ink(rgb, paper_color(rgb)), seeds, MATCH_CELL_M, inside)
    now = grid.burn(todays_sea())
    # Slivers narrower than the survey's own error say nothing
    made = ndimage.binary_opening((water | (marsh & (dem < 10))) & ~now, iterations=round(40 / MATCH_CELL_M))
    made = ndimage.binary_closing(made, iterations=round(60 / MATCH_CELL_M)) & ~now
    patches, _ = ndimage.label(made)
    large = np.bincount(patches.ravel()) * MATCH_CELL_M ** 2 > 1e5      # 0.1 km2
    return made & large[patches], now


def todays_sea(bbox=BBOX, name="water_county"):
    """The ocean and the bays, as UTM shapes."""
    table = overture(bbox, "base", "water", ["geometry", "subtype"], SCAN_DIR / name)
    shapes = [shapely.from_wkb(row["geometry"]) for row in table.to_pylist() if row["subtype"] == "ocean"]
    return project_shapes(shapely.make_valid(shapes), UTM)


def window_of(group, grid, pad_m=600.0):
    """The rows and columns of a grid that hold a group of sheets."""
    south, west, north, east = np.array([sheet.bounds for sheet in group]).T
    south, west, north, east = south.min(), west.min(), north.max(), east.max()
    row, col = np.array([grid.at(lat, lon) for lat in (south, north) for lon in (west, east)]).T
    pad = pad_m / grid.cell
    return tuple(slice(max(0, int(at.min() - pad)), min(size, int(at.max() + pad)))
                 for at, size in ((row, grid.shape[0]), (col, grid.shape[1])))


# The survey as a picture --------------------------------------------------------------------------


def view_ground(cell, view=VIEW, bbox=BBOX, name="dem_county"):
    """Heights over a view, with the sea at 0, and their Grid."""
    dem, grid = elevation(bbox, cell, SCAN_DIR / f"{name}_{cell:g}m.tif")
    south, west, north, east = view
    (x0, y0), (x1, y1) = utm(south, west), utm(north, east)
    (left, top), (right, bottom) = (~grid.tf * corner for corner in ((x0, y1), (x1, y0)))
    rows, cols = slice(int(top), int(bottom)), slice(int(left), int(right))
    return np.maximum(dem[rows, cols], 0), grid.window(rows, cols)


def survey_on(groups, shifts, grid):
    """The groups, each moved into place and cleaned, then joined, as RGB; NaN where no sheet reaches."""
    out = np.full((*grid.shape, 3), np.nan, np.float32)
    for group, found in zip(groups, shifts):
        rows, cols = window_of(group, grid)
        part = grid.window(rows, cols)
        rgb = load_sheets(group, part.tf, part.shape, UTM, fit_shift(found, part.tf, part.shape)[0])
        rgb = np.clip(rgb / stained_paper(rgb, grid.cell), 0, 1)
        np.copyto(out[rows, cols], rgb, where=np.isfinite(rgb))
    return close_seams(out, grid.cell)


def stained_paper(rgb, cell):
    """The color of the bare paper, followed more closely along the yellowed edges of the sheets."""
    paper = paper_color(rgb, cells=round(3200 / cell))
    inside = np.pad(np.isfinite(rgb).all(axis=2), 1)
    from_edge = ndimage.distance_transform_edt(inside)[1:-1, 1:-1, None] * cell
    for window_m, reach_m in STAINS_M:
        close = paper_color(rgb, cells=round(window_m / cell), step=max(1, round(window_m / 8 / cell)))
        edge = np.clip(2 - 2 * from_edge / reach_m, 0, 1)
        paper = paper * (1 - edge) + close * edge
    return paper


def close_seams(rgb, cell):
    """Fill the narrow gaps between sheets from beside them."""
    missing = np.isnan(rgb).any(axis=2)
    away, near = ndimage.distance_transform_edt(missing, return_indices=True)
    n = round(SEAM_M / 2 / cell)
    closed = ndimage.binary_closing(np.pad(~missing, n, mode="edge"), iterations=n)[n:-n, n:-n]
    seam = closed & missing & (away * cell < SEAM_M)
    rgb[seam] = rgb[near[0][seam], near[1][seam]]
    return rgb


def clean_margin(rgb, dem, grid):
    """West of the frame the paper is stained in patches: over the sea there, take its color out closely."""
    x, _ = grid.centers()
    margin = np.clip((utm(VIEW[0], FRAME_WEST)[0] - x) / FADE_M, 0, 1)
    margin = (margin * ndimage.gaussian_filter((dem <= 0).astype(np.float32), 100 / grid.cell))[..., None]
    stains = paper_color(rgb, cells=round(500 / grid.cell), step=max(2, round(80 / grid.cell)))
    return np.clip(rgb / (1 - margin + stains * margin), 0, 1) ** 1.8


def fade_into_ocean(rgb, empty, dem, grid):
    """The scans on paper of one color, which goes on, blank, over the open ocean past their edge."""
    drawn = np.clip(ndimage.distance_transform_edt(~empty) * grid.cell / FADE_M, 0, 1)
    drawn = np.maximum(drawn, np.clip(dem, 0, 1) * ~empty)
    return paint(np.ones(rgb.shape), drawn, np.where(empty[..., None], 1, rgb)) * PAPER


def coast_mask(mask, coast, grid):
    """A mask from the fit's grid, with soft edges, on the picture's."""
    out = np.zeros(grid.shape, np.float32)
    reproject(ndimage.gaussian_filter(mask.astype(np.float32), 3), out, src_transform=coast.tf, src_crs=UTM,
              dst_transform=grid.tf, dst_crs=UTM, resampling=Resampling.bilinear)
    return np.clip(4 * out - 1.5, 0, 1)


def shore_line(made, water, cell):
    """Today's shore, where it runs through what was water."""
    near = ndimage.binary_dilation(made > 0.5, iterations=round(SHORE_M / cell))
    edge = np.abs(ndimage.gaussian_filter(water, 14 / cell) - 0.5) < 0.42
    return ndimage.gaussian_filter((near & edge).astype(np.float32), 0.6)


def metres_from_road(rgb, grid):
    """Distance from the road to Poway, following the line that the survey drew."""
    points = [tuple(int(v) for v in grid.at(*place)) for place in POWAY_ROAD]
    inside = [0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] for row, col in points]
    ink = np.clip((0.75 - rgb[..., 0] / PAPER[0]) / 0.5, 0, 1)
    line = follow_line(ink, [point for point, here in zip(points, inside) if here]).astype(float)
    line = ndimage.gaussian_filter1d(line, 25 / grid.cell, axis=0, mode="nearest")
    if not inside[0]:      # it goes on over the edge of the map
        line = np.vstack([points[inside.index(True) - 1], line])
    line = shapely.LineString([grid.tf * (col + 0.5, row + 0.5) for row, col in line])
    return grid.distance(grid.burn([line], all_touched=True))


def compose(picture, view, inches=(20, 16), year=1904, words="1904, pop. 17,700", credit=CREDIT, darkest=64,
            lights=((*HERE, 0, 1),), routes=()):
    """The page, with a small point of light at each (latitude, longitude, height in metres, size).

    Routes are lists of (latitude, longitude, height).
    """
    picture, corner = cut_out(picture, darkest)
    page = Page(inches, picture, "San Diego", SAN_DIEGO, year, words, corner=corner)
    if len(routes):
        lines = [view.lonlat(lon, lat, height * HEIGHT_UNIT) + page.origin
                 for lat, lon, height in map(np.transpose, routes)]
        lay_bands(page.image, lines, ROUTE_PX * picture.width / 4200, ROUTE_OPACITY, color=ROUTE_RGB, shadow=0.45,
                  round_ends=True)
    row, col = np.mgrid[:page.image.height, :page.image.width]
    for lat, lon, height, size in lights:
        x, y = view.lonlat(lon, lat, height * HEIGHT_UNIT) + page.origin
        away = np.hypot(col - x, row - y) / (size * picture.width / 4200)
        halo = 0.75 * np.exp(-(away / (2.2 * LIGHT_R)) ** 2) + 0.32 * np.exp(-(away / (6 * LIGHT_R)) ** 2)
        light = np.clip(np.maximum(halo, LIGHT_R + 0.5 - away), 0, 1)
        page.image.paste(LIGHT_RGB, mask=Image.fromarray((255 * light).astype(np.uint8)))
    return page.finish(credit)


if __name__ == "__main__":
    main()
