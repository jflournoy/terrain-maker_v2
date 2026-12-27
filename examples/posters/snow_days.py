"""Snow days: where to sled and ski around the Great Lakes, within reach of Detroit, and when.

The big map is colored by the library's sledding score: snow times slope times how long the snow stays, so that
failing at any one of them sinks it. It is taken winter by winter, for 43 winters of NOAA's snow model, held against
100 weather stations; slopes are 27 metres long. Land more than four hours of driving away is dimmed. Dots are places
with trails for cross-country skiing, from ski_places.csv. Below there is a map for every month, and under those runs
every winter, day by day.

    python examples/posters/snow_days.py
"""

import calendar
import csv
import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
import shapely
from matplotlib import colormaps
from matplotlib.colors import to_rgb
from PIL import Image
from rasterio import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from scipy.interpolate import griddata
from pyproj import Transformer

import seaborn  # noqa: F401  (gives matplotlib mako)
from poster_style import INK, MUTED, Page, poster_parser, rocks_of, save_print
from region import DATA, OVERTURE_RELEASE, TILE_CACHE, Grid, flat
from terrain_maker.snow.water_model import MONTHS, SEASON, snow_days
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.driving import KMH, drive_times
from terrain_maker.terrain.elevation_tiles import TILE_CRS, TILE_PX, bbox_tiles, fetch_tile, tile_dem
from terrain_maker.terrain.map_render import OverheadImage, cut_out, render_overhead, terrain_from_grid
from terrain_maker.terrain.overture import download_overture, project_shapes
from terrain_maker.terrain.rock_ages import NORTH_AMERICA
from terrain_maker.terrain.scoring import compute_sledding_score, trapezoid_score

FOLDER = DATA / "snow_days"
CRS = "EPSG:3174"                              # an Albers projection made for the Great Lakes
VIEW = (-88.2, 40.75, -78.35, 46.75)           # west, south, east, north, each at the middle of its side
BBOX = (40.2, -89.4, 47.3, -77.4)              # south, west, north, east
INCHES, CELL = (20, 24), 250.0
BELOW = 5.0                                    # inches for the months
DETROIT, HOURS = (42.3314, -83.0458), 4
EXAGGERATION = 60.0
LIGHT = (1.30, 1.31, 1.56)              # how much brighter the sun and sky make red, green and blue on level ground
CREDIT = ("Snow: NOAA National Water Model 3.0, held against 100 weather stations in Michigan. Heights: USGS 3DEP "
          "and others. Depths: NOAA NCEI. Trails: OpenStreetMap. Roads, shores: Overture Maps.")

WINTERS = range(1980, 2023)
MODEL_SNOW_M, SNOW_IN = .05, 4.0       # as many days as the stations, of all 43 winters, had 4 inches on the ground
SLOPE = (1, 6, 12, 20)    # degrees: too flat, best from here, best to here, too steep; as in compute_sledding_score
BEST_SLOPE, PLAIN_M = 9.0, 3.0         # degrees; and a roughness that earns no bonus, as none is measured
HEIGHT_ZOOM = 11                       # up to 10, whole blocks by Lakes Erie and Ontario are at the level of Erie
SLOPE_ZOOM, BLOCK = 12, 8              # tiles with pixels of 27 m, and how many of them make a cell
HILL_BLUR_M = 400.0
GREAT, LIFT = .75, .6                  # the score at the top of the scale; and a power, to tell the low ones apart
DARK = (22, 26, 44)
GOLD = colormaps["cividis"](.97)[:3]    # of the dots; white ones looked like specks of snow
GLOW = 2.0                              # of the dots, which would be dark in the shadow of a hill
SNOW, STRENGTH = (.94, .98, .98), .75          # mako with some of its color taken out, turning to snow at its top
THIN, FULL = .06, .4                   # winters fade out as the part of the land with snow goes from FULL to THIN
SKI_PLACES = Path(__file__).with_name("ski_places.csv")
DEPTHS_M = (0, 25, 100, 250)
ICE = ("#edf4f6", "#c9d9e5", "#94afc9", "#54759f")            # the lakes, frozen, at those depths
SMALL_LAKE_M2, GREAT_LAKE_M2 = 1.5e7, 1e9
SURVEYS = ("michigan", "huron", "erie", "superior", "ontario")
SURVEY = "https://www.ngdc.noaa.gov/mgg/greatlakes/{0}/data/netcdf/{0}_lld.grd.gz"


def main():
    args = poster_parser(__doc__, __file__, width=5600, samples=48).parse_args()
    grid, wet, great = ground()
    path = args.output_dir / "snow_days_render.png"
    seasons = snow_days(BBOX, WINTERS, MODEL_SNOW_M, FOLDER / "snow_days.npz")
    if not args.compose_only:
        rgb, dot = lay_dots(map_colors(grid, wet, great, seasons), grid)
        heights = level(tile_dem(BBOX, HEIGHT_ZOOM, CRS, CELL, TILE_CACHE, path=FOLDER / "dem.tif"), grid)
        heights = level_dots(flat(heights, wet), grid)
        layers = {band: rgb[..., i].astype(np.float32) for i, band in enumerate(("red", "green", "blue"))}
        layers["dot"] = dot.astype(np.float32)
        terrain = terrain_from_grid(heights - heights.min(), grid.tf, CRS, colors, layers,
                                    target_vertices=int(1.05 * heights.size))
        render_overhead(terrain, path, args.width, samples=args.samples, exaggeration=EXAGGERATION,
                        sun_elevation=30, sun_azimuth=315, sun_intensity=.20, sky_strength=.225, glow=GLOW)
    (picture, corner), view = cut_out(Image.open(path)), OverheadImage.load(path.with_suffix(".overhead.npz"))
    west, south, east, north = VIEW
    page = Page(INCHES, picture, "Snow days", DETROIT, (WINTERS[0], WINTERS[-1]),
                f"winters of {WINTERS[0]} to {WINTERS[-1]}", below=BELOW, corner=corner,
                rocks=rocks_of((south, west, north, east), source=NORTH_AMERICA))
    draw_names(page, view)
    draw_months(page, page.bottom + page.inch(.28), grid, wet, seasons)
    save_print(page.finish(CREDIT), args.output_dir / "snow_days.png")


def colors(z, red, green, blue, dot):
    """The colors, darkened by as much as the light will brighten them, so that they print as they are here.

    Alpha is 0 on the dots, so that they glow.
    """
    dot = np.asarray(dot)[..., None]
    rgb = np.stack([red, green, blue], axis=-1) / (np.array(LIGHT) + GLOW * dot) ** (1 / 2.2)
    return (255 * np.clip(np.concatenate([rgb, 1 - dot], axis=-1), 0, 1)).astype(np.uint8)


def quiet(color, strength):
    """Colors with only so much of their strength, as light as before."""
    gray = (color @ np.array([.30, .59, .11]))[..., None]
    return gray + strength * (color - gray)


def shade(share):
    """The colors of the land, from nearly black at 0 to snow at 1."""
    share = np.clip(np.asarray(share, float), 0, 1)
    turned = .7 * share[..., None] ** 3
    mako = np.asarray(colormaps["mako"](.07 + .93 * share))[..., :3]
    return quiet(mako, STRENGTH) * (1 - turned) + np.array(SNOW) * turned


def ice(depth):
    """The color of a lake so many metres deep."""
    return np.stack([np.interp(depth, DEPTHS_M, band) for band in zip(*map(to_rgb, ICE))], axis=-1)


def scale(score):
    """The color of a sledding score."""
    return shade(np.clip(np.asarray(score, float) / GREAT, 0, 1) ** LIFT)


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


def map_colors(grid, wet, great, seasons):
    """The colors of the map, as RGB from 0 to 1. Land more than HOURS from Detroit is dimmed."""
    rgb = scale(sledding(grid, ~wet, seasons))
    far = .4 * np.clip((reach(grid) - HOURS + .2) / .4, 0, 1)[..., None]
    rgb = rgb * (1 - far) + shade(0) * far
    rgb[wet] = ice(DEPTHS_M[1])
    rgb[great] = ice(lake_depths(grid, great)[great])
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
    """Hours of driving from Detroit to every cell, worked out 4 km apart. What no road reaches is far."""
    roads = download_overture(BBOX, "transportation", "segment", ["geometry", "connectors"], OVERTURE_RELEASE,
                              FOLDER / "roads.parquet", only={"class": list(KMH)})
    lon, lat, hours = drive_times(roads, DETROIT)
    known = np.isfinite(hours)
    places = np.stack(Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(lon[known], lat[known]), axis=1)
    step = round(4000 / grid.cell)
    x, y = (at[step // 2::step, step // 2::step] for at in grid.centers())
    coarse = np.nan_to_num(griddata(places, hours[known], (x, y), method="linear"), nan=99.0)
    coarse = ndimage.gaussian_filter(np.minimum(coarse, 2 * HOURS), 1.5)
    return ndimage.map_coordinates(coarse, (np.indices(grid.shape) - step // 2) / step, order=1, mode="nearest")


# The page ----------------------------------------------------------------------------------------


def lay_dots(rgb, grid):
    """The colors with a white dot on Detroit and a gold one on each ski place, and how much of each cell is dot.

    The more trails, the larger the dot.
    """
    spots, across, rim = dots(grid)
    rgb = paint(rgb, grid.lines(spots, across + 2 * rim), np.array(DARK) / 255)
    dot = np.clip(grid.lines(spots, across), 0, 1)
    rgb = paint(rgb, dot, GOLD)
    return paint(rgb, grid.lines(spots[:1], across[:1]), (1, 1, 1)), dot


def level_dots(heights, grid):
    """The ground with a level pad under each dot, as high as the ground there gets, so that dots stay round and lit."""
    spots, across, rim = dots(grid)
    out = heights.copy()
    for (x, y), wide in zip((spot[0] for spot in spots), across + 2 * rim):
        row, col, inside = grid.locate(x, y)
        r = int(np.ceil(wide / 2 / grid.cell))
        if inside:
            near = tuple(slice(max(0, at - r), min(n, at + r + 1)) for at, n in zip((row, col), grid.shape))
            down, right = np.mgrid[near]
            pad = np.hypot(down - row, right - col) <= wide / 2 / grid.cell + .5
            out[near][pad] = heights[near][pad].max()
    return out


def dots(grid):
    """Where the dots of ski_places() lie on a grid, how wide they are, and how wide their rims, in metres."""
    inch = grid.shape[1] * grid.cell / (INCHES[0] - 2 * Page.MARGIN)
    to_map = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    places = ski_places()
    spots = [np.repeat([to_map(lon, lat)], 2, axis=0) for _, lat, lon, _, _ in places]
    across = np.array([2 * inch * (.075 if trails is None else .042 + .008 * np.log(trails))
                       for *_, trails, _ in places])
    # A dot that the edge of the map would cut is left out
    left, top, reach = grid.tf.c, grid.tf.f, across / 2 + .04 * inch
    x, y = np.array([spot[0] for spot in spots]).T
    whole = ((x - left > reach) & (left + grid.shape[1] * grid.cell - x > reach)
             & (top - y > reach) & (y - top + grid.shape[0] * grid.cell > reach))
    return [spot for spot, kept in zip(spots, whole) if kept], across[whole], .02 * inch


def ski_places():
    """Detroit, whose trails are None, and everywhere with trails for cross-country skiing."""
    with open(SKI_PLACES, newline="") as file:
        return [("Detroit", *DETROIT, None, "right"),
                *((row["name"], float(row["lat"]), float(row["lon"]), int(row["trails"]), row["side"])
                  for row in csv.DictReader(file))]


def draw_names(page, view):
    """The names of the larger ski places, each beside its dot."""
    for name, lat, lon, trails, side in reversed(ski_places()):
        x, y = view.lonlat(lon, lat) + page.origin
        if not (page.left < x < page.image.width - page.left and page.top < y < page.bottom):
            continue
        home = trails is None
        away = page.inch(.09) * (1 if side == "right" else -1)
        page.draw.text((x + away, y), name, font=page.type(.24 if home else .17, 500), fill=(255, 255, 255),
                       anchor="lm" if side == "right" else "rm", stroke_width=max(1, page.inch(.016)),
                       stroke_fill=DARK)


def draw_months(page, y, grid, wet, seasons):
    """A map of each month's snow, and below it the days of that month in every winter."""
    inch, small = page.inch, page.type(.2)
    draw_key(page, y)
    across = (page.image.width - 2 * page.margin) / SEASON
    wide, top = inch(2.9), y + inch(.5)
    tall = round(wide * grid.shape[0] / grid.shape[1])
    lengths = [calendar.monthrange(2020, month)[1] for month in MONTHS]          # February with its 29th
    lakes = Image.fromarray(wet).resize((wide, tall), Image.BOX)
    base = page.floor - inch(.25)
    for i, (month, length) in enumerate(zip(MONTHS, lengths)):
        left = page.left + across * sum(lengths[:i])
        share = np.where(seasons.valid, seasons.days[:, i].mean(axis=0) / length, np.nan)
        share = everywhere(on_map(share, seasons.transform, seasons.crs, grid), ~wet)
        share = np.asarray(Image.fromarray(share.clip(0, 1).astype(np.float32)).resize((wide, tall), Image.BOX))
        rgb = np.where(np.asarray(lakes)[..., None], ice(DEPTHS_M[2]), shade(share))
        middle = left + across * length / 2
        page.image.paste(Image.fromarray((255 * rgb).astype(np.uint8)), (round(middle - wide / 2), top))
        page.draw.text((middle, top + tall + inch(.07)), calendar.month_name[month], font=small, fill=INK, anchor="mt")
    draw_winters(page, top + tall + inch(.25), base, seasons.share)


def draw_key(page, y):
    """What the colors mean, on the big map at the left and on the small ones at the right."""
    where = scale(GREAT * np.linspace(0, 1, 400) ** (1 / LIFT))
    draw_scale(page, page.left, y, "Where to go", where, "no snow, or no hills",
               f"most snow, on good hills. Dimmer past {HOURS} hours from Detroit")
    draw_scale(page, page.left + page.inch(11.4), y, "When", shade(np.linspace(0, 1, 400)),
               "never 4 inches of snow", "every day")
    x, middle, size = page.left + page.inch(10.15), y + page.inch(.12), page.inch(.06)
    page.draw.ellipse([x - size, middle - size, x + size, middle + size], outline=DARK, width=page.inch(.02),
                      fill=tuple(int(255 * band) for band in GOLD))
    page.draw.text((x + page.inch(.12), middle), "ski trails", font=page.type(.19), fill=MUTED, anchor="lm")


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

    Each day stands as high as the part of the land that has snow, and has its color from the same scale. It fades into
    the paper where there is little snow.
    """
    fine, wide = 3, page.image.width - 2 * page.margin
    height, crest, line = (base - top) * fine, page.inch(.2) * fine, page.inch(.008) * fine
    canvas = np.zeros((height, wide * fine, 4), np.uint8)
    up = np.arange(height)[:, None]
    small = page.type(.16)
    for i, winter in enumerate(share):
        winter = ndimage.gaussian_filter1d(np.where(np.isfinite(winter), winter, winter[-2]), 1.2)
        winter = np.interp(np.linspace(0, len(winter) - 1, wide * fine), np.arange(len(winter)), winter)
        foot = crest + (height - crest) * (i + 1) / len(share)
        ridge = foot - crest * winter
        body = (up >= ridge) & (up < foot)
        clear = np.round(255 * np.clip((winter - THIN) / (FULL - THIN), 0, 1) ** 1.5)
        canvas[body] = np.column_stack([np.round(255 * shade(winter)), clear])[np.nonzero(body)[1]]
        crest_line = (up >= ridge) & (up < ridge + line)
        canvas[crest_line] = np.column_stack([np.tile(DARK, (len(winter), 1)), clear])[np.nonzero(crest_line)[1]]
        if i in (0, len(share) - 1):
            page.draw.text((page.left - page.inch(.08), top + (foot / fine)), str(WINTERS[i]), font=small, fill=MUTED,
                           anchor="rs")
    picture = Image.fromarray(canvas).resize((wide, base - top), Image.BOX)
    page.image.paste(picture, (page.left, top), picture)


if __name__ == "__main__":
    main()
