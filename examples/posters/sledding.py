"""Sledding in Michigan: how good each place is for a sled, by the library's sledding score.

The score is snow times slope times how long the snow stays, so that failing at any one of them sinks it. It is taken
winter by winter, for 43 winters of NOAA's snow model, held against 100 weather stations; slopes are 27 metres long.

    python examples/posters/sledding.py
"""

from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import requests
import shapely
from matplotlib import colormaps
from matplotlib.tri import LinearTriInterpolator, Triangulation
from PIL import Image, ImageFilter
from pyproj import Transformer
from rasterio import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage

import seaborn  # noqa: F401  (gives matplotlib mako)
from poster_style import INK, MUTED, PAPER, Page, poster_parser, save_print
from region import DATA, OVERTURE_RELEASE, TILE_CACHE, Grid, flat
from terrain_maker.snow.water_model import snow_days
from terrain_maker.terrain.elevation_tiles import TILE_CRS, TILE_PX, bbox_tiles, fetch_tile, tile_dem
from terrain_maker.terrain.map_render import render_map, terrain_from_grid
from terrain_maker.terrain.overture import download_overture, project_shapes
from terrain_maker.terrain.scoring import compute_sledding_score, trapezoid_score

FOLDER = DATA / "michigan_sledding"
CRS = "EPSG:3078"                              # Michigan's own projection
STATE, BBOX = "US-MI", (41.6, -90.5, 48.35, -82.3)
INCHES, CELL = (20, 24), 250.0
EXAGGERATION = 24.0
LIGHT = (1.30, 1.31, 1.56)              # how much brighter the sun and sky make red, green and blue on level ground
CREDIT = ("Snow: NOAA National Water Model 3.0, held against 100 weather stations (NOAA GHCN). "
          "Hills: USGS 3DEP. Depths: NOAA lake forecasts. Shores: Overture Maps.")

WINTERS = range(1980, 2023)
MODEL_SNOW_M, SNOW_IN = .05, 4.0       # as many days as the stations, of all 43 winters, had 4 inches on the ground
SLOPE = (1, 6, 12, 20)    # degrees: too flat, best from here, best to here, too steep; as in compute_sledding_score
BEST_SLOPE, PLAIN_M = 9.0, 3.0         # degrees; and a roughness that earns no bonus, as none is measured
SLOPE_ZOOM, BLOCK = 12, 8              # tiles with pixels of 27 m, and how many of them make a cell
HILL_BLUR_M = 400.0
GREAT, LIFT = .75, .6                  # the score at the top of the scale; and a power, to tell the low ones apart
LAND_SCALE = ("magma", .16, .97)
DEPTHS_M, LAKE_MAKO = (0, 25, 100, 250), (.80, .58, .36, .16)
SMALL_LAKE_M2, GREAT_LAKE_M2 = 4e5, 1e9
ROOM = 4                               # cells around the state
LAKE_MODELS = {"lsofs": "Superior", "lmhofs": "Michigan and Huron", "leofs": "Erie"}
LAKE_MODEL = "https://noaa-ofs-pds.s3.amazonaws.com/{0}.20261201/{0}.t00z.20261201.fields.f000.nc"


def main():
    args = poster_parser(__doc__, __file__, width=5400, samples=48).parse_args()
    grid, michigan, wet, great = ground()
    dry = michigan & ~wet
    path = args.output_dir / "sledding_render.png"
    seasons = snow_days(BBOX, WINTERS, MODEL_SNOW_M, FOLDER / "snow_days.npz")
    if not args.compose_only:
        rgb = paint(grid, dry, wet, great, seasons)
        heights = level(tile_dem(BBOX, 10, CRS, CELL, TILE_CACHE, path=FOLDER / f"dem_{CELL:g}m.tif"), grid)
        heights = np.where(michigan | great, flat(heights, wet), np.median(heights[great]))
        layers = {band: rgb[..., i].astype(np.float32) for i, band in enumerate(("red", "green", "blue"))}
        terrain = terrain_from_grid(heights - heights.min(), grid.tf, CRS, colors, layers,
                                    target_vertices=int(1.05 * heights.size))
        render_map(terrain, path, args.width, round(args.width * grid.shape[0] / grid.shape[1]), samples=args.samples,
                   exaggeration=EXAGGERATION, sun_elevation=44, sun_azimuth=315, sun_intensity=.105, sky_strength=.22)
    page = lay_map(Image.open(path).convert("RGB"), michigan | great)
    draw_key(page, page.left + page.inch(12.75), page.top + page.inch(.25))
    draw_winters(page, page.left, page.bottom - page.inch(.62), by_winter(seasons, dry, grid))
    save_print(page.finish(CREDIT), args.output_dir / "sledding.png")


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
    """The grid around the state, and masks of the state, of all lakes, and of the Great Lakes."""
    states = download_overture(BBOX, "divisions", "division_area", ["geometry", "subtype", "region"], OVERTURE_RELEASE,
                               FOLDER / "divisions.parquet").to_pylist()
    state = shapely.union_all([project_shapes(row["geometry"], CRS) for row in states
                               if row["subtype"] == "region" and row["region"] == STATE])
    rows = download_overture(BBOX, "base", "water", ["geometry", "subtype"], OVERTURE_RELEASE,
                             FOLDER / "water.parquet", smallest=.012).to_pylist()
    lakes = shapely.make_valid(project_shapes(
        [row["geometry"] for row in rows if row["subtype"] in ("lake", "reservoir", "water")], CRS))
    lakes = lakes[shapely.area(lakes) > SMALL_LAKE_M2]
    great = [lake for lake in lakes if lake.area > GREAT_LAKE_M2]
    left, bottom, right, top = shapely.bounds(state)
    grid = Grid(Affine(CELL, 0, left, 0, -CELL, top), (int((top - bottom) / CELL), int((right - left) / CELL)))
    masks = [rasterize(list(shapes), out_shape=grid.shape, transform=grid.tf).astype(bool)
             for shapes in ([state], lakes, great)]
    masks[0] &= ~masks[2]                      # the state's waters reach far out into the lakes
    rows, cols = (slice(max(at.min() - ROOM, 0), min(at.max() + ROOM + 1, size))
                  for at, size in zip(np.nonzero(masks[0]), grid.shape))
    return grid.window(rows, cols), *(mask[rows, cols] for mask in masks)


def paint(grid, dry, wet, great, seasons):
    """The colors of the map, as RGB from 0 to 1."""
    rgb = np.full((*grid.shape, 3), np.array(PAPER) / 255)
    rgb[dry] = scale(sledding(grid, dry, seasons))[dry]
    rgb[wet] = colormaps["mako"](LAKE_MAKO[1])[:3]
    rgb[great] = colormaps["mako"](np.interp(lake_depths(grid, great)[great], DEPTHS_M, LAKE_MAKO))[:, :3]
    return rgb


def sledding(grid, dry, seasons):
    """The sledding score of the land: of its snow, averaged over the winters, times that of its slopes."""
    snow = np.where(seasons.valid, snow_score(seasons.days).mean(axis=0), np.nan)
    snow = on_map(snow, seasons.transform, seasons.crs, grid)
    missing = ~np.isfinite(snow) | ~dry
    snow = snow[tuple(ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True))]
    slope, tf = hills()
    slope = np.where(dry, np.nan_to_num(on_map(slope, tf, TILE_CRS, grid, Resampling.average)), 0)
    blur = HILL_BLUR_M / grid.cell
    slope = ndimage.gaussian_filter(slope, blur) / np.maximum(ndimage.gaussian_filter(dry.astype(float), blur), .05)
    return ndimage.gaussian_filter(snow, 750 / grid.cell) * slope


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
    """Metres of water in the Great Lakes, from the grids that NOAA forecasts them on."""
    x, y = grid.centers()
    to_map, depth = Transformer.from_crs("EPSG:4326", CRS, always_xy=True), np.full(grid.shape, np.nan)
    for model in LAKE_MODELS:
        path = FOLDER / f"{model}.nc"
        if not path.exists():
            reply = requests.get(LAKE_MODEL.format(model), timeout=300)
            reply.raise_for_status()
            path.write_bytes(reply.content)
        with h5py.File(path) as lake:
            nodes = to_map.transform((lake["lon"][:] + 180) % 360 - 180, lake["lat"][:])
            beds = LinearTriInterpolator(Triangulation(*nodes, lake["nv"][:].T - 1), lake["h"][:])
        here = great & np.isnan(depth)
        depth[here] = np.ma.filled(beds(x[here], y[here]), np.nan)
    known = np.isfinite(depth)                 # the shores of today reach a little past the models' shores
    away, nearest = ndimage.distance_transform_edt(~known, return_indices=True)
    return np.where(away * grid.cell < 8000, depth[tuple(nearest)], 0)


def by_winter(seasons, dry, grid):
    """Days of snow in each winter, averaged over the state's land."""
    share = np.zeros(seasons.valid.shape, np.float32)
    reproject(dry.astype(np.float32), share, src_transform=grid.tf, src_crs=CRS, dst_transform=seasons.transform,
              dst_crs=seasons.crs, resampling=Resampling.average)
    share[~seasons.valid] = 0
    return (seasons.days * share).sum(axis=(1, 2)) / share.sum()


# The page ----------------------------------------------------------------------------------------


def lay_map(image, shown):
    """The page with the state and its lakes cut out."""
    cover = Image.fromarray((255 * shown).astype(np.uint8)).resize(image.size, Image.BICUBIC)
    cover = cover.filter(ImageFilter.GaussianBlur(image.width / shown.shape[1])).point(
        lambda v: max(0, min(255, (v - 90) * 3)))
    sheet = Image.new("RGB", image.size, PAPER)
    sheet.paste(image, (0, 0), cover)
    return Page(INCHES, sheet, "Sledding in Michigan", (44.3, -85.6), (WINTERS[0], WINTERS[-1]),
                f"winters of {WINTERS[0]} to {WINTERS[-1]}")


def draw_key(page, x, y):
    """The scale, from nothing to the best."""
    inch, wide, tall = page.inch, 3.6, .34
    strip = np.broadcast_to(scale(GREAT * np.linspace(0, 1, 400) ** (1 / LIFT)), (2, 400, 3))
    page.draw.text((x, y), "Sledding score: snow and a good slope", font=page.type(.25, 430, True), fill=INK,
                   anchor="lt")
    top = y + inch(.42)
    swatch = Image.fromarray((255 * strip).astype(np.uint8)).resize((inch(wide), inch(tall)), Image.BICUBIC)
    page.image.paste(swatch, (round(x), round(top)))
    small = page.type(.2)
    page.draw.text((x, top + inch(tall + .07)), "too flat, steep or bare", font=small, fill=INK, anchor="lt")
    page.draw.text((x + inch(wide), top + inch(tall + .07)), "best", font=small, fill=INK, anchor="rt")


def draw_winters(page, x, base, counts):
    """A bar for each winter, as tall as its days with snow."""
    inch, step, tall = page.inch, 4.5 / len(counts), 2.3 / max(counts)
    small, best, worst = page.type(.2), int(np.argmax(counts)), int(np.argmin(counts))
    page.draw.text((x, base - inch(3.1)), "Days with 4 inches of snow, each winter", font=page.type(.25, 430, True),
                   fill=INK, anchor="lt")
    for i, count in enumerate(counts):
        left = x + inch(step * i)
        page.draw.rectangle([left, base - inch(tall * count), left + inch(step * .74), base],
                            fill=INK if i in (best, worst) else MUTED)
    for i, year in enumerate(WINTERS):
        if i in (0, best, worst, len(counts) - 1):
            words = f"{year}\n{counts[i]:.0f} days" if i in (best, worst) else str(year)
            page.draw.multiline_text((x + inch(step * (i + .37)), base + inch(.05)), words, font=small, fill=MUTED,
                                     anchor={0: "la", len(counts) - 1: "ra"}.get(i, "ma"), align="center", spacing=0)


if __name__ == "__main__":
    main()
