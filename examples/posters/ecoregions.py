"""Ecoregions from the Mexican border to Menifee, colored by the environment that sets them apart.

Every cell has a climate, a soil, a terrain and a plant cover. Some of the ecoregions have a color of the viridis
family that says what they are, and each cell blends them by how much its environment is like theirs. The lines are
the finest ecoregions there are, EPA's Level IV, which experts drew.

    python examples/posters/ecoregions.py                 # the environment, cell by cell
    python examples/posters/ecoregions.py --flat 1        # each ecoregion in the color of its average
"""

import zipfile
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import rasterio
import requests
import shapely
from matplotlib import colormaps
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from scipy import ndimage

from poster_style import Page, poster_parser, save_print
from region import DATA, SAN_DIEGO, UTM, elevation, lonlat, north_of_border, overture, utm
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.map_render import render_map, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes

FOLDER = DATA / "ecoregions"
VIEW = (32.50, -117.80, 33.74, -115.70)      # south, west, north, east
BBOX = (32.40, -117.90, 33.84, -115.60)
EXAGGERATION = 9.0
CREDIT = ("Ecoregions: U.S. EPA, Level IV. Climate: PRISM 1991-2020. Soil: SoilGrids 2.0. Plants: ESA WorldCover, "
          "Sentinel-2, 2021. Heights: USGS 3DEP and others.")

EPA = "https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/ca/ca_eco_l4.zip"
PRISM = "https://ftp.prism.oregonstate.edu/normals/us/800m/{0}/monthly/prism_{0}_us_30s_{1}_avg_30y.zip"
CLIMATE = [("ppt", "2020"), ("ppt", "202008"), ("tmean", "2020"), ("tdmean", "2020"), ("tmax", "202008"),
           ("tmax", "202001"), ("tmin", "202001"), ("vpdmax", "202008")]
SOIL = ("clay", "sand", "phh2o", "soc", "cfvo", "cec")
SOILGRIDS = "/vsicurl/https://files.isric.org/soilgrids/latest/data/{0}/{0}_5-15cm_mean.vrt"
GREENNESS = ("/vsicurl/https://esa-worldcover-s2.s3.eu-central-1.amazonaws.com/ndvi/2021/N{0}/"
             "ESA_WorldCover_10m_2021_v200_N{0}W{1}_NDVI.tif")      # high, middle and low of the year
# The ecoregions that have a color of their own: a colormap, a place on it, and how much lighter to make it
NATURE = {"85e": ("viridis", .10, .16),       # coastal terraces: fog
          "85f": ("viridis", .20, .10),       # coastal hills: sage scrub
          "85g": ("viridis", .30, .02),       # granite foothills: chaparral
          "85k": ("cividis", .52, .06),       # inland valleys: dry grass
          "8e": ("viridis", .62, -.02),       # lower mountains: oak and shrub
          "8f": ("viridis", .50, -.08),       # high mountains: conifers
          "81b": ("viridis", .84, -.06),      # desert mountains: pinyon and juniper
          "81a": ("viridis", .93, -.06),      # desert mountains: bare
          "81c": ("cividis", .93, 0),         # desert basins: sand
          "81f": ("plasma", .84, .03),        # Salton trough: the hottest
          "farms": ("viridis", .76, 0)}       # and its greenest fifth, which is watered
COMPONENTS, BLEND = 6, 0.12    # principal components that likeness is measured in; how far a color reaches
LINE_M = 260.0                 # width of the lines between ecoregions
LAKE_M2 = 1.5e5                # smaller ones are left out
LINE_RGB, ABROAD = (.12, .10, .14), (.80, .79, .77)
SEA_DEPTHS_M, SEA_MAKO = (0, 60, 300, 1200), (.86, .62, .42, .20)


def main():
    parser = poster_parser(__doc__, __file__, width=4400, cell=60.0, samples=48, flat=0)
    args = parser.parse_args()
    name = "ecoregions_flat" if args.flat else "ecoregions"
    path = args.output_dir / f"{name}_render.png"
    if not args.compose_only:
        render(path, args)
    page = Page((20, 16), Image.open(path).convert("RGB"), "Ecoregions", SAN_DIEGO, None)
    save_print(page.finish(CREDIT), args.output_dir / f"{name}.png")


def render(path, args):
    heights, grid = elevation(BBOX, args.cell, FOLDER / f"dem_{args.cell:g}m.tif", zoom=12)
    left, top = ~grid.tf * utm(VIEW[2], VIEW[1])
    right, bottom = ~grid.tf * utm(VIEW[0], VIEW[3])
    rows, cols = slice(int(top), int(bottom)), slice(int(left), int(right))
    heights, grid = heights[rows, cols], grid.window(rows, cols)
    regions, codes = ecoregions(grid)
    shapes = waters()
    sea = grid.burn(shapes["ocean"])
    regions[sea] = 0
    abroad = (regions == 0) & ~sea & ~north_of_border(*grid.centers())
    missed = (regions == 0) & ~sea & ~abroad      # beside the lines that EPA drew for the shore and the border
    regions[missed] = filled(np.where(regions, regions, np.nan), missed)[missed]
    rgb = environment_colors(environment(heights, regions > 0, grid), regions, codes, args.flat)
    rgb[abroad] = ABROAD
    depths = -elevation(BBOX, args.cell, FOLDER / f"sea_{args.cell:g}m.tif", zoom=10)[0][rows, cols]
    rgb[sea] = colormaps["mako"](np.interp(depths[sea], SEA_DEPTHS_M, SEA_MAKO))[:, :3]
    rgb[grid.burn(shapes["lakes"]) & ~sea] = colormaps["mako"](SEA_MAKO[1])[:3]
    rgb = paint(rgb, borders(regions, grid.cell), LINE_RGB, 0.9)
    layers = {band: rgb[..., i].astype(np.float32) for i, band in enumerate(("red", "green", "blue"))}
    dem = np.where(sea, 0, np.maximum(heights, 0)).astype(np.float32)
    terrain = terrain_from_grid(dem, grid.tf, UTM, colors, layers, target_vertices=int(1.05 * dem.size))
    render_map(terrain, path, args.width, round(args.width * grid.shape[0] / grid.shape[1]), exaggeration=EXAGGERATION,
               samples=args.samples, sun_elevation=40, sun_azimuth=315, sun_intensity=.10, sky_strength=.17)


def colors(z, red, green, blue):
    return (255 * np.clip(np.stack([red, green, blue], axis=-1), 0, 1)).astype(np.uint8)


# The data ----------------------------------------------------------------------------------------


def fetched(url):
    """Folder with what is in a zip file on the web, downloaded once."""
    folder = FOLDER / url.rsplit("/", 1)[1].removesuffix(".zip")
    if not folder.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        reply = requests.get(url, timeout=300)
        reply.raise_for_status()
        path = folder.with_suffix(".zip")
        path.write_bytes(reply.content)
        with zipfile.ZipFile(path) as files:
            files.extractall(folder)
    return folder


def ecoregions(grid):
    """Number of the ecoregion in each cell, 0 where there is none, and the codes that 1, 2, ... stand for."""
    shapes = gpd.read_file(next(fetched(EPA).glob("*.shp"))).to_crs(UTM)
    codes = sorted(shapes.US_L4CODE.unique())
    numbers = shapes.US_L4CODE.map(codes.index) + 1
    return rasterize(zip(shapes.geometry, numbers), out_shape=grid.shape, transform=grid.tf, dtype="int32"), codes


def waters():
    """The ocean with its bays, and the lakes that hold water all year, as UTM shapes."""
    rows = overture(BBOX, "base", "water", ["geometry", "subtype", "is_intermittent"], FOLDER / "water").to_pylist()
    kinds = {"ocean": ("ocean",), "lakes": ("lake", "reservoir", "water")}
    found = {}
    for name, subtypes in kinds.items():
        shapes = [shapely.from_wkb(row["geometry"]) for row in rows
                  if row["subtype"] in subtypes and not row["is_intermittent"]]
        found[name] = [shape for shape in project_shapes(shapely.make_valid(shapes), UTM) if shape.area > LAKE_M2]
    return found


def on_grid(path, grid, how=Resampling.cubic_spline):
    """A raster's bands on the grid, NaN where it has no data."""
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=4), rasterio.open(path) as source:
        with WarpedVRT(source, crs=UTM, transform=grid.tf, width=grid.shape[1], height=grid.shape[0],
                       resampling=how) as warped:
            return warped.read(masked=True).astype(np.float32).filled(np.nan)


def environment(heights, land, grid):
    """What a place is like: {theme: list of arrays}, each filled from the nearest cell where data are missing."""
    path = FOLDER / f"environment_{grid.cell:g}m_{'_'.join(map(str, VIEW))}.npz"
    if not path.exists():
        with ThreadPoolExecutor(4) as pool:
            climate = pool.map(lambda item: on_grid(next(fetched(PRISM.format(*item)).glob("*.tif")), grid)[0], CLIMATE)
            soil = pool.map(lambda kind: on_grid(SOILGRIDS.format(kind), grid)[0], SOIL)
            tiles = [GREENNESS.format(lat, lon) for lat in (32, 33) for lon in (115, 116, 117, 118)]
            green = np.nanmax(list(pool.map(lambda tile: on_grid(tile, grid, Resampling.average), tiles)), axis=0)
            green[:, beside_tiles(grid)] = np.nan
            np.savez(path, climate=list(climate), soil=list(soil), plants=green)
    with np.load(path) as kept:
        rain, august, mean, dew, summer, winter, cold, dry_air = kept["climate"]
        soil, plants = list(kept["soil"]), list(kept["plants"])
    ground = np.maximum(heights, 0)
    slope = np.hypot(*np.gradient(ndimage.gaussian_filter(ground, 250 / grid.cell), grid.cell))
    themes = {"climate": [np.log(rain), np.log1p(august), mean, dew, cold, dry_air, summer - winter],
              "soil": soil, "terrain": [ground, np.sqrt(slope)], "plants": plants}
    return {theme: [filled(layer, land) for layer in layers] for theme, layers in themes.items()}


def beside_tiles(grid):
    """Mask of the cells that the greenness tiles, a degree on a side, cover only in part."""
    off = [np.abs(degrees - np.round(degrees)) for degrees in lonlat(*grid.centers())]
    return np.minimum(*off) * 111e3 < 1.5 * grid.cell


def filled(layer, land):
    """A layer with its gaps on land filled from the nearest cell."""
    missing = ~np.isfinite(layer)
    if missing[land].any():
        layer = layer[tuple(ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True))]
    return layer


# The colors --------------------------------------------------------------------------------------

LAB_TO_CONES = np.array([[1, 1, 1],
                         [.3963377774, -.1055613458, -.0894841775], [.2158037573, -.0638541728, -1.2914855480]])
CONES_TO_LIGHT = np.array([[4.0767416621, -1.2684380046, -.0041960863], [-3.3077115913, 2.6097574011, -.7034186147],
                           [.2309699292, -.3413193965, 1.7076147010]])


def environment_colors(themes, regions, codes, flat):
    """RGB blended from the colors of NATURE, with each theme given the same weight; NaN off land."""
    land = regions > 0
    parts = []
    for layers in themes.values():
        table = np.stack([layer[land] for layer in layers], axis=1).astype(np.float64)
        table = np.clip((table - table.mean(axis=0)) / table.std(axis=0), -4, 4)
        parts.append(table / np.sqrt(len(layers)))
    table = np.concatenate(parts, axis=1)
    table -= table.mean(axis=0)
    _, axes = np.linalg.eigh(table.T @ table)
    scores, numbers = table @ axes[:, -COMPONENTS:], regions[land]
    lab = np.array([to_oklab(colormaps[name](place)[:3]) + (lift, 0, 0) for name, place, lift in NATURE.values()])
    places = {code: numbers == codes.index(code) + 1 for code in NATURE if code != "farms"}
    green, trough = themes["plants"][0][land], places["81f"]
    places["farms"] = trough & (green > np.percentile(green[trough], 80))
    centers = np.array([scores[places[code]].mean(axis=0) for code in NATURE])
    apart = np.stack([((scores - center) ** 2).sum(axis=1) for center in centers], axis=1)
    alike = np.exp((apart.min(axis=1, keepdims=True) - apart) / (BLEND * np.median(apart)))
    lab = alike @ lab / alike.sum(axis=1, keepdims=True)
    if flat:
        count = np.maximum(np.bincount(numbers), 1)
        lab = np.stack([np.bincount(numbers, band) / count for band in lab.T], axis=1)[numbers]
    rgb = np.full((*regions.shape, 3), np.nan)
    rgb[land] = from_oklab(lab)
    return rgb


def to_oklab(rgb):
    """OKLab of one sRGB color, 0-1."""
    rgb = np.asarray(rgb)
    light = np.where(rgb < .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    cones = np.cbrt(light @ np.linalg.inv(CONES_TO_LIGHT))
    return cones @ np.linalg.inv(LAB_TO_CONES)


def from_oklab(lab):
    """sRGB, 0-1, of colors in OKLab, where equal steps look equal."""
    light = (lab @ LAB_TO_CONES) ** 3 @ CONES_TO_LIGHT
    light = np.clip(light, 0, 1)
    return np.where(light < .0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - .055)


def borders(regions, cell):
    """How much of each cell the lines between ecoregions cover."""
    edge = np.zeros(regions.shape, bool)
    for a, b in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])):
        edge[a] |= (regions[a] != regions[b]) & (regions[a] > 0) & (regions[b] > 0)
    away = ndimage.distance_transform_edt(~edge) * cell
    return np.clip((LINE_M / 2 - away) / cell + 0.5, 0, 1)


if __name__ == "__main__":
    main()
