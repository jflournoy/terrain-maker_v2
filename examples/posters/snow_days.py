"""Snow days: where to sled and ski around the Great Lakes, within reach of Detroit, and when.

The big map is colored by the library's sledding score: snow times slope times how long the snow stays, so that
failing at any one of them sinks it. It is taken winter by winter, for 43 winters of NOAA's snow model, held against
100 weather stations; slopes are 27 metres long. A line shows how far four hours of driving reach. Below it there is
a map for every month, and under those runs every winter, day by day.

    python examples/posters/snow_days.py
"""

import calendar
import gzip
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import requests
import shapely
from matplotlib import colormaps
from PIL import Image
from rasterio import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from scipy.interpolate import griddata
from pyproj import Transformer
from skimage.measure import find_contours

import seaborn  # noqa: F401  (gives matplotlib mako)
from poster_style import INK, MUTED, Page, lay_bands, poster_parser, save_print
from region import DATA, OVERTURE_RELEASE, TILE_CACHE, Grid, flat
from terrain_maker.snow.water_model import MONTHS, SEASON, snow_days
from terrain_maker.terrain.driving import KMH, drive_times
from terrain_maker.terrain.elevation_tiles import TILE_CRS, TILE_PX, bbox_tiles, fetch_tile, tile_dem
from terrain_maker.terrain.map_render import MapImage, render_map, terrain_from_grid
from terrain_maker.terrain.overture import download_overture, project_shapes
from terrain_maker.terrain.scoring import compute_sledding_score, trapezoid_score

FOLDER = DATA / "snow_days"
CRS = "EPSG:3174"                              # an Albers projection made for the Great Lakes
VIEW = (-88.2, 40.75, -78.35, 46.75)           # west, south, east, north, each at the middle of its side
BBOX = (40.2, -89.4, 47.3, -77.4)              # south, west, north, east
INCHES, CELL = (20, 24), 250.0
BELOW = 5.0                                    # inches for the months
DETROIT, HOURS = (42.3314, -83.0458), 4
EXAGGERATION = 24.0
LIGHT = (1.30, 1.31, 1.56)              # how much brighter the sun and sky make red, green and blue on level ground
CREDIT = ("Snow: NOAA National Water Model 3.0, held against 100 weather stations in Michigan. Heights: USGS 3DEP "
          "and others. Depths: NOAA NCEI. Trails: OpenStreetMap. Roads, shores: Overture Maps.")

WINTERS = range(1980, 2023)
MODEL_SNOW_M, SNOW_IN = .05, 4.0       # as many days as the stations, of all 43 winters, had 4 inches on the ground
SLOPE = (1, 6, 12, 20)    # degrees: too flat, best from here, best to here, too steep; as in compute_sledding_score
BEST_SLOPE, PLAIN_M = 9.0, 3.0         # degrees; and a roughness that earns no bonus, as none is measured
SLOPE_ZOOM, BLOCK = 12, 8              # tiles with pixels of 27 m, and how many of them make a cell
HILL_BLUR_M = 400.0
GREAT, LIFT = .75, .6                  # the score at the top of the scale; and a power, to tell the low ones apart
RIDGE_LINE = (24, 12, 48)
LAND_SCALE = ("magma", .16, .97)
DEPTHS_M, LAKE_MAKO = (0, 25, 100, 250), (.80, .58, .36, .16)
SMALL_LAKE_M2, GREAT_LAKE_M2 = 4e5, 1e9
SURVEYS = ("michigan", "huron", "erie", "superior", "ontario")
SURVEY = "https://www.ngdc.noaa.gov/mgg/greatlakes/{0}/data/netcdf/{0}_lld.grd.gz"
SKIING = {        # latitude, longitude and the side of the name; places with ski trails on OpenStreetMap
    "Huron Meadows": (42.49, -83.77, "l"), "Stony Creek": (42.72, -83.12, "r"), "Willow": (42.13, -83.37, "l"),
    "Love Creek": (41.95, -86.30, "r"), "Pigeon Creek": (42.94, -86.09, "r"), "Muskegon": (43.26, -86.35, "r"),
    "Cadillac Pathway": (44.28, -85.34, "l"), "Vasa Pathway": (44.73, -85.48, "l"),
    "Forbush Corner": (44.78, -84.71, "r"), "Cross Country Ski Headquarters": (44.47, -84.66, "r"),
    "Pine Baron": (45.0, -84.74, "r"), "Boyne Mountain": (45.17, -84.94, "l"), "The Highlands": (45.48, -84.94, "r"),
    "Sand Dunes": (45.94, -84.91, "l"), "Rapid River": (46.0, -86.98, "l"), "Valley Spur": (46.36, -86.71, "r"),
    "Blueberry Ridge": (46.45, -87.41, "l"), "Hiawatha Highlands": (46.59, -84.28, "r"),
    "Scenic Caves": (44.49, -80.32, "l"), "Hardwood": (44.52, -79.60, "r")}


def main():
    args = poster_parser(__doc__, __file__, width=5600, samples=48).parse_args()
    grid, wet, great = ground()
    path = args.output_dir / "snow_days_render.png"
    seasons = snow_days(BBOX, WINTERS, MODEL_SNOW_M, FOLDER / "snow_days.npz")
    if not args.compose_only:
        rgb = paint(grid, wet, great, seasons)
        heights = level(tile_dem(BBOX, 10, CRS, CELL, TILE_CACHE, path=FOLDER / f"dem_{CELL:g}m.tif"), grid)
        heights = flat(heights, wet)
        layers = {band: rgb[..., i].astype(np.float32) for i, band in enumerate(("red", "green", "blue"))}
        terrain = terrain_from_grid(heights - heights.min(), grid.tf, CRS, colors, layers,
                                    target_vertices=int(1.05 * heights.size))
        render_map(terrain, path, args.width, round(args.width * grid.shape[0] / grid.shape[1]), samples=args.samples,
                   exaggeration=EXAGGERATION, sun_elevation=44, sun_azimuth=315, sun_intensity=.105, sky_strength=.22)
    picture, view = Image.open(path).convert("RGB"), MapImage.load(path.with_suffix(".map.json"))
    page = Page(INCHES, picture, "Snow days", DETROIT, (WINTERS[0], WINTERS[-1]),
                f"winters of {WINTERS[0]} to {WINTERS[-1]}", below=BELOW)
    draw_reach(page, view, grid, great)
    draw_places(page, view)
    draw_months(page, page.bottom + page.inch(.28), grid, wet, seasons)
    save_print(page.finish(CREDIT), args.output_dir / "snow_days.png")


def colors(z, red, green, blue):
    """The colors, darkened by as much as the light will brighten them, so that they print as they are here."""
    rgb = np.stack([red, green, blue], axis=-1) / np.power(LIGHT, 1 / 2.2)
    return (255 * np.clip(rgb, 0, 1)).astype(np.uint8)


def scale(score):
    """The color of a sledding score."""
    name, start, end = LAND_SCALE
    place = np.clip(np.asarray(score, float) / GREAT, 0, 1) ** LIFT
    return np.asarray(colormaps[name](start + (end - start) * place))[..., :3]


def snow_score(days):
    """The sledding score that so many days of snow give a hill of the best slope."""
    months = np.asarray(days, float) / 30
    same = np.ones_like(months)
    return compute_sledding_score(SNOW_IN * same, BEST_SLOPE * same, months, PLAIN_M * same)


# The map -----------------------------------------------------------------------------------------


def ground():
    """The grid of the map, and masks of all lakes and of the Great Lakes."""
    west, south, east, north = VIEW
    to_map = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    (left, _), (right, _) = to_map(west, (south + north) / 2), to_map(east, (south + north) / 2)
    (_, bottom), (_, top) = to_map((west + east) / 2, south), to_map((west + east) / 2, north)
    grid = Grid(Affine(CELL, 0, left, 0, -CELL, top), (int((top - bottom) / CELL), int((right - left) / CELL)))
    rows = download_overture(BBOX, "base", "water", ["geometry", "subtype"], OVERTURE_RELEASE,
                             FOLDER / "water.parquet", smallest=.012).to_pylist()
    lakes = shapely.make_valid(project_shapes(
        [row["geometry"] for row in rows if row["subtype"] in ("lake", "reservoir", "water")], CRS))
    lakes = lakes[shapely.area(lakes) > SMALL_LAKE_M2]
    great = [lake for lake in lakes if lake.area > GREAT_LAKE_M2]
    return grid, *(rasterize(list(shapes), out_shape=grid.shape, transform=grid.tf).astype(bool)
                   for shapes in (lakes, great))


def paint(grid, wet, great, seasons):
    """The colors of the map, as RGB from 0 to 1."""
    rgb = scale(sledding(grid, ~wet, seasons))
    rgb[wet] = colormaps["mako"](LAKE_MAKO[1])[:3]
    rgb[great] = colormaps["mako"](np.interp(lake_depths(grid, great)[great], DEPTHS_M, LAKE_MAKO))[:, :3]
    return rgb


def sledding(grid, dry, seasons):
    """The sledding score of the land: of its snow, averaged over the winters, times that of its slopes."""
    snow = np.where(seasons.valid, snow_score(seasons.days.sum(axis=1)).mean(axis=0), np.nan)
    snow = everywhere(on_map(snow, seasons.transform, seasons.crs, grid), dry)
    slope, tf = hills()
    slope = np.where(dry, np.nan_to_num(on_map(slope, tf, TILE_CRS, grid, Resampling.average)), 0)
    blur = HILL_BLUR_M / grid.cell
    slope = ndimage.gaussian_filter(slope, blur) / np.maximum(ndimage.gaussian_filter(dry.astype(float), blur), .05)
    return ndimage.gaussian_filter(snow, 750 / grid.cell) * slope


def everywhere(layer, dry):
    """A layer with what it says on land carried over the water and other gaps."""
    missing = ~np.isfinite(layer) | ~dry
    return layer[tuple(ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True))]


def on_map(layer, tf, crs, grid, how=Resampling.cubic):
    result = np.full(grid.shape, np.nan, np.float32)
    reproject(layer.astype(np.float32), result, src_transform=tf, src_crs=crs, dst_transform=grid.tf, dst_crs=CRS,
              src_nodata=np.nan, dst_nodata=np.nan, resampling=how)
    return result


def level(dem, grid):
    """Heights on the map's grid, with none missing."""
    heights = on_map(dem.data, dem.transform, CRS, grid, Resampling.bilinear)
    if np.isnan(heights).any():
        raise ValueError(f"BBOX {BBOX} does not cover the map")
    return heights


def hills():
    """How good the slopes are for a sled, 0-1, on a coarse Web Mercator grid, and its transform."""
    path = FOLDER / "hills.npz"
    x0, y0, x1, y1 = bbox_tiles(BBOX, SLOPE_ZOOM)
    side, tile_m = TILE_PX // BLOCK, 2 * 20037508.342789244 / 2 ** SLOPE_ZOOM
    if not path.exists():
        score = np.zeros(((y1 - y0 + 1) * side, (x1 - x0 + 1) * side), np.float32)

        def one(tile):
            x, y = tile
            north = np.pi * (1 - 2 * (y + .5) / 2 ** SLOPE_ZOOM)
            pixel = tile_m / TILE_PX / np.cosh(north)                # Web Mercator stretches with latitude
            slope = np.degrees(np.arctan(np.hypot(*np.gradient(fetch_tile(SLOPE_ZOOM, x, y, TILE_CACHE), pixel))))
            blocks = trapezoid_score(slope, *SLOPE).reshape(side, BLOCK, side, BLOCK).mean(axis=(1, 3))
            score[(y - y0) * side:(y - y0 + 1) * side, (x - x0) * side:(x - x0 + 1) * side] = blocks

        with ThreadPoolExecutor(12) as pool:
            list(pool.map(one, [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]))
        np.savez_compressed(path, score=score)
    half = 20037508.342789244
    return np.load(path)["score"], Affine(tile_m / side, 0, x0 * tile_m - half, 0, -tile_m / side, half - y0 * tile_m)


def lake_depths(grid, great):
    """Metres of water in the Great Lakes, from NOAA's surveys, 90 metres apart."""
    depth = np.full(grid.shape, np.nan, np.float32)
    for lake in SURVEYS:
        path = FOLDER / f"{lake}_lld.grd"
        if not path.exists():
            reply = requests.get(SURVEY.format(lake), timeout=900)
            reply.raise_for_status()
            path.write_bytes(gzip.decompress(reply.content))
        with rasterio.open(path) as source:
            depths = on_map(-source.read(1), source.transform, "EPSG:4326", grid, Resampling.average)
        found = depths > 0                                  # the surveys go on over land, below zero
        depth[found] = depths[found]
    known = np.isfinite(depth)                 # the shores of today reach a little past those of the surveys
    away, nearest = ndimage.distance_transform_edt(~known, return_indices=True)
    if (great & (away * grid.cell > 8000)).sum() * grid.cell ** 2 > 1e9:
        raise RuntimeError("The surveys leave a part of the lakes without depths")
    return np.where(known, depth, np.where(away * grid.cell < 8000, depth[tuple(nearest)], 0))


def reach(grid):
    """Hours of driving from Detroit to the middle of every 4 km."""
    roads = download_overture(BBOX, "transportation", "segment", ["geometry", "connectors"], OVERTURE_RELEASE,
                              FOLDER / "roads.parquet", only={"class": list(KMH)})
    lon, lat, hours = drive_times(roads, DETROIT)
    known = np.isfinite(hours)
    places = np.stack(Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(lon[known], lat[known]), axis=1)
    step = round(4000 / grid.cell)
    x, y = (at[step // 2::step, step // 2::step] for at in grid.centers())
    return griddata(places, hours[known], (x, y), method="linear"), x, y


# The page ----------------------------------------------------------------------------------------


def draw_reach(page, view, grid, great):
    """A line on land around everywhere that is HOURS from Detroit."""
    hours, x, y = reach(grid)
    hours = ndimage.gaussian_filter(np.where(np.isfinite(hours), hours, 99), 1.5)
    lines = []
    for line in find_contours(hours, HOURS):
        line = line_through(line)
        x_at, y_at = (ndimage.map_coordinates(axis, line.T, order=1) for axis in (x, y))
        col, row = ~grid.tf * (x_at, y_at)
        ashore = ~great[row.astype(int), col.astype(int)]
        for part in np.split(np.arange(len(line)), np.nonzero(np.diff(ashore))[0] + 1):
            if ashore[part[0]] and len(part) > 200:
                lines.append(view.xy(x_at[part], y_at[part]) + page.origin)
    lay_bands(page.image, lines, page.inch(.03), .85, color=(255, 255, 255), shadow=.35)


def line_through(points, each=20):
    """The same line with so many points for every one it had."""
    at = np.arange(0, len(points) - 1, 1 / each)
    return np.stack([np.interp(at, np.arange(len(points)), axis) for axis in points.T], axis=1)


def draw_places(page, view):
    """Detroit, and where there are ski trails."""
    for name, (lat, lon, side) in {"Detroit": (*DETROIT, "r"), **SKIING}.items():
        x, y = view.lonlat(lon, lat) + page.origin
        home = name == "Detroit"
        r = page.inch(.07 if home else .05)
        page.draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255), outline=(30, 28, 36),
                          width=max(1, page.inch(.012)))
        away = page.inch(.1) * (1 if side == "r" else -1)
        page.draw.text((x + away, y), name, font=page.type(.24 if home else .17, 500), fill=(255, 255, 255),
                       anchor="lm" if side == "r" else "rm", stroke_width=max(1, page.inch(.018)),
                       stroke_fill=(40, 26, 60))


def draw_months(page, y, grid, wet, seasons):
    """A map of each month's snow, and below it the days of that month in every winter."""
    inch, small = page.inch, page.type(.2)
    draw_key(page, y)
    across = (page.image.width - 2 * page.margin) / SEASON
    wide, top = inch(2.9), y + inch(.5)
    tall = round(wide * grid.shape[0] / grid.shape[1])
    lengths = [calendar.monthrange(2020, month)[1] for month in MONTHS]          # February with its 29th
    lakes = Image.fromarray(wet).resize((wide, tall), Image.BOX)
    base = page.line - inch(.25)
    for i, (month, length) in enumerate(zip(MONTHS, lengths)):
        left = page.left + across * sum(lengths[:i])
        share = np.where(seasons.valid, seasons.days[:, i].mean(axis=0) / length, np.nan)
        share = everywhere(on_map(share, seasons.transform, seasons.crs, grid), ~wet)
        share = np.asarray(Image.fromarray(share.clip(0, 1).astype(np.float32)).resize((wide, tall), Image.BOX))
        rgb = np.where(np.asarray(lakes)[..., None], colormaps["mako"](.36)[:3], shade(share))
        middle = left + across * length / 2
        page.image.paste(Image.fromarray((255 * rgb).astype(np.uint8)), (round(middle - wide / 2), top))
        page.draw.text((middle, top + tall + inch(.07)), calendar.month_name[month], font=small, fill=INK, anchor="mt")
    draw_winters(page, top + tall + inch(.25), base, seasons.share)


def shade(share):
    """The color of a share of days with snow, on the map's scale."""
    name, start, end = LAND_SCALE
    return np.asarray(colormaps[name](start + (end - start) * np.asarray(share)))[..., :3]


def draw_key(page, y):
    """What the colors mean, on the big map at the left and on the small ones at the right."""
    where = scale(GREAT * np.linspace(0, 1, 400) ** (1 / LIFT))
    draw_scale(page, page.left, y, "Where to go", where, "no snow, or no hills", "most snow, on good hills")
    draw_scale(page, page.left + page.inch(9.6), y, "When", shade(np.linspace(0, 1, 400)),
               "never 4 inches of snow", "every day")


def draw_scale(page, x, y, title, colors, low, high):
    """A title and then a strip of colors between the words for its ends, all on one line."""
    inch, middle = page.inch, y + page.inch(.12)
    heading, small = page.type(.28, 450, True), page.type(.19)
    page.draw.text((x, middle), title, font=heading, fill=INK, anchor="lm")
    x += heading.getlength(title) + inch(.3)
    page.draw.text((x, middle), low, font=small, fill=MUTED, anchor="lm")
    x += small.getlength(low) + inch(.1)
    strip = Image.fromarray((255 * np.broadcast_to(colors, (2, len(colors), 3))).astype(np.uint8))
    page.image.paste(strip.resize((inch(2.4), inch(.2)), Image.BICUBIC), (round(x), round(y + inch(.02))))
    page.draw.text((x + inch(2.5), middle), high, font=small, fill=MUTED, anchor="lm")


def draw_winters(page, top, base, share):
    """
    Every winter as a ridge, the first at the back.

    Each day stands as high as the part of the land that has snow, and has its color from the same scale.
    """
    fine, wide = 3, page.image.width - 2 * page.margin
    height, crest, line = (base - top) * fine, page.inch(.2) * fine, page.inch(.008) * fine
    canvas = np.zeros((height, wide * fine, 4), np.uint8)
    up = np.arange(height)[:, None]
    small = page.type(.16)
    for i, winter in enumerate(share):
        winter = ndimage.gaussian_filter1d(np.where(np.isfinite(winter), winter, winter[-2]), .7)
        winter = np.interp(np.linspace(0, len(winter) - 1, wide * fine), np.arange(len(winter)), winter)
        foot = crest + (height - crest) * (i + 1) / len(share)
        ridge = foot - crest * winter
        body = (up >= ridge) & (up < foot)
        canvas[body] = np.append(np.round(255 * shade(winter)), np.full((len(winter), 1), 255), axis=1)[
            np.nonzero(body)[1]]
        canvas[(up >= ridge) & (up < ridge + line)] = (*RIDGE_LINE, 255)
        if i in (0, len(share) - 1):
            page.draw.text((page.left - page.inch(.08), top + (foot / fine)), str(WINTERS[i]), font=small, fill=MUTED,
                           anchor="rs")
    picture = Image.fromarray(canvas).resize((wide, base - top), Image.BOX)
    page.image.paste(picture, (page.left, top), picture)


if __name__ == "__main__":
    main()
