"""Kinds of place in California, found by clustering its square kilometres and nothing else.

Every square is described by 27 numbers on its climate, soil, terrain, plants and rock, and each of the five
counts the same. Squares are joined to the 30 most like them, and the groups are the communities of that
network. Then a few of the numbers are picked, the ones that together tell the groups apart best.

    python examples/posters/kinds_of_place.py data/ecoregions/clusters.tif

This needs umap-learn, igraph and scikit-learn. The groups that the posters show are kept beside this file, in
kinds_of_place.tif and .json. Where UMAP puts each square on a flat sheet is in kinds_of_place_umap.npz. A new run
finds much the same groups but numbers them anew, and the names in the posters go with the numbers kept here. The
sheet for San Diego was laid out from its own squares alone, which lie far apart on the state's, with 60 neighbors
and a min_dist of .5.
"""

import argparse
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from math import factorial
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin
from rasterio.vrt import WarpedVRT
from scipy import ndimage
from scipy.stats import rankdata

from region import DATA, TILE_CACHE, Grid
from terrain_maker.terrain.elevation_tiles import tile_dem
from terrain_maker.terrain.water_bodies import query_arcgis_layer

FOLDER = DATA / "ecoregions"
KEPT = Path(__file__).with_suffix(".tif")
FACTS = Path(__file__).with_suffix(".json")
SHEET = Path(__file__).with_name("kinds_of_place_umap.npz")
CRS = "EPSG:3310"                          # California Albers, where a square kilometre is one
GRID = Grid(from_origin(-376000, 452000, 1000, 1000), (1060, 918))
BBOX = (32.3, -124.7, 42.2, -113.9)        # south, west, north, east
FINE = 8                                   # cells of the terrain in a kilometre
NEIGHBORS, RESOLUTION = 30, 4.0            # more resolution finds more and smaller groups
PROPERTIES = 10                            # how many numbers are picked to describe the groups

EPA = "https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/ca/ca_eco_l4.zip"
PRISM = "https://ftp.prism.oregonstate.edu/normals/us/800m/{0}/monthly/prism_{0}_us_30s_{1}_avg_30y.zip"
CLIMATE = {"ppt": ("ppt", "2020"), "ppt_aug": ("ppt", "202008"), "tmean": ("tmean", "2020"),
           "tdmean": ("tdmean", "2020"), "tmax_aug": ("tmax", "202008"), "tmax_jan": ("tmax", "202001"),
           "tmin_jan": ("tmin", "202001"), "vpdmax_aug": ("vpdmax", "202008")}
SOIL = ("clay", "sand", "phh2o", "soc", "cfvo", "cec")
SOILGRIDS = "/vsicurl/https://files.isric.org/soilgrids/latest/data/{0}/{0}_5-15cm_mean.vrt"
GREENNESS = ("/vsicurl/https://esa-worldcover-s2.s3.eu-central-1.amazonaws.com/ndvi/2021/N{0}/"
             "ESA_WorldCover_10m_2021_v200_N{0}W{1:03d}_NDVI.tif")      # high, middle and low of the year
GEOLOGY = ("https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services/SB_5888bf4fe4b05ccb964bab9d_"
           "USGS_SGMC_feature/FeatureServer/3")
# Kinds of rock, by what their name in the USGS map contains; the first that fits counts
ROCKS = [("water", None), ("ice", None), ("unconsolidated", 0), ("serpentinite", 5), ("ultramafic", 5), ("melange", 4),
         ("igneous, volcanic", 2), ("igneous, intrusive", 3), ("metamorphic", 6), ("sedimentary", 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="GeoTIFF for the groups; what tells them apart goes beside it")
    path = parser.parse_args().path
    land = rasterize(gpd.read_file(next(fetched(EPA).glob("*.shp"))).to_crs(CRS).geometry, GRID.shape,
                     transform=GRID.tf).astype(bool)
    names, themes, table = features(land)
    groups, places = communities(table)
    picked, share = tell_apart(table, groups, PROPERTIES)
    order = np.argsort(share)[::-1]
    picked, share = [picked[i] for i in order], share[order]
    middle, high = profiles(table[:, picked], [themes[i] == "rock" for i in picked], groups)
    kept = np.full(land.shape, 255, np.uint8)
    kept[land] = groups
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=land.shape[0], width=land.shape[1], count=1, dtype="uint8",
                       nodata=255, crs=CRS, transform=GRID.tf, compress="deflate") as target:
        target.write(kept, 1)
    places = (places - places.min(axis=0)) / np.ptp(places, axis=0).max()
    np.savez_compressed(path.with_name(f"{path.stem}_umap.npz"), places=np.round(8000 * places).astype(np.uint16))
    path.with_suffix(".json").write_text(json.dumps({
        "properties": {names[i]: round(s, 3) for i, s in zip(picked, share)},
        "profiles": np.stack([middle, high], axis=1).round(3).tolist()}))
    print(f"{groups.max() + 1} kinds of place, told apart best by {', '.join(names[i] for i in picked)}")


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


def on_grid(path, grid, crs, how=Resampling.average):
    """A raster's bands on the grid, NaN where it has no data."""
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=4), rasterio.open(path) as source:
        with WarpedVRT(source, crs=crs, transform=grid.tf, width=grid.shape[1], height=grid.shape[0],
                       resampling=how) as warped:
            return warped.read(masked=True).astype(np.float32).filled(np.nan)


def climate(grid, crs, how=Resampling.cubic_spline):
    """PRISM's normals of 1991-2020: {name in CLIMATE: layer}."""
    return {name: on_grid(next(fetched(PRISM.format(*of)).glob("*.tif")), grid, crs, how)[0]
            for name, of in CLIMATE.items()}


def soil(grid, crs, how=Resampling.average):
    """SoilGrids at 5-15 cm: {name in SOIL: layer}."""
    with ThreadPoolExecutor(3) as pool:
        return dict(zip(SOIL, pool.map(lambda name: on_grid(SOILGRIDS.format(name), grid, crs, how)[0], SOIL)))


def greenness(grid, crs, corners):
    """NDVI through 2021, three bands, from the one-degree tiles with these (south, west) corners."""
    with ThreadPoolExecutor(8) as pool:
        tiles = pool.map(lambda c: on_grid(GREENNESS.format(c[0], -c[1]), grid, crs), corners)
        return np.fmax.reduce(list(tiles))


def filled(layer, land):
    """A layer with its gaps on land filled from the nearest cell."""
    missing = ~np.isfinite(layer)
    if missing[land].any():
        layer = layer[tuple(ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True))]
    return layer


def features(land):
    """Names, themes and a (square, number) table in which every theme has the same spread."""
    air, ground = climate(GRID, CRS, Resampling.bilinear), soil(GRID, CRS)
    regions = gpd.read_file(next(fetched(EPA).glob("*.shp"))).to_crs(4326)
    degrees = np.array([(lat, lon) for lat in range(32, 43) for lon in range(-125, -113)])
    boxes = gpd.GeoSeries.from_wkt([f"POLYGON(({w} {s},{w + 1} {s},{w + 1} {s + 1},{w} {s + 1},{w} {s}))"
                                    for s, w in degrees], crs=4326)
    green = greenness(GRID, CRS, degrees[boxes.intersects(regions.union_all())].tolist())
    themes = {"climate": {"ppt": np.log(air["ppt"]), "ppt_aug": np.log1p(air["ppt_aug"]), "tmean": air["tmean"],
                          "tdmean": air["tdmean"], "tmin_jan": air["tmin_jan"], "vpdmax_aug": air["vpdmax_aug"],
                          "season": air["tmax_aug"] - air["tmax_jan"]},
              "soil": {**ground, "soc": np.log(np.maximum(ground["soc"], 1))},
              "terrain": terrain(land),
              "plants": dict(zip(("green_high", "green_mid", "green_low"), green)),
              "rock": {f"rock{i}": np.sqrt(share) for i, share in enumerate(rocks())}}
    parts = []
    for theme, layers in themes.items():
        table = np.stack([filled(layer, land)[land] for layer in layers.values()], axis=1).astype(np.float64)
        table -= table.mean(axis=0)
        if theme != "rock":
            table /= table.std(axis=0)
        table = np.clip(table, -4, 4)
        parts.append(table / np.sqrt((table ** 2).sum(axis=1).mean()))
    names = [name for layers in themes.values() for name in layers]
    return names, [theme for theme, layers in themes.items() for _ in layers], np.concatenate(parts, 1).astype("f4")


def terrain(land):
    """Height, slope, relief within 5 km, and height above the country around."""
    fine = Grid(GRID.tf * Affine.scale(1 / FINE), (GRID.shape[0] * FINE, GRID.shape[1] * FINE))
    dem, tf, _ = tile_dem(BBOX, 10, CRS, fine.cell, TILE_CACHE)
    top, left = round((fine.tf.f - tf.f) / -fine.cell), round((fine.tf.c - tf.c) / fine.cell)
    rows, cols = np.ogrid[top:top + fine.shape[0], left:left + fine.shape[1]]
    heights = dem[rows.clip(0, dem.shape[0] - 1), cols.clip(0, dem.shape[1] - 1)]

    def coarse(layer):
        return layer.reshape(GRID.shape[0], FINE, GRID.shape[1], FINE).mean(axis=(1, 3))

    slope = coarse(np.degrees(np.arctan(np.hypot(*np.gradient(heights, fine.cell)))))
    height = np.maximum(coarse(heights), -90)
    relief = (ndimage.maximum_filter(np.where(land, height, -9999), 5)
              - ndimage.minimum_filter(np.where(land, height, 9999), 5))
    around = (ndimage.gaussian_filter(np.where(land, height, 0.0), 10)
              / np.maximum(ndimage.gaussian_filter(land.astype(float), 10), 1e-3))
    return {"elev": height, "slope": slope, "relief": np.sqrt(relief.clip(0)), "position": height - around}


def rocks():
    """The share of each square that each kind of rock covers."""
    found = query_arcgis_layer(GEOLOGY, BBOX, "STATE='CA'", "GENERALIZED_LITH", page=500)
    shapes = gpd.GeoDataFrame.from_features(found["features"], crs=4326).dropna(subset="geometry").to_crs(CRS)
    kinds = [kind_of_rock(name) for name in shapes.GENERALIZED_LITH]
    fifths = rasterize([(shape, kind + 1) for shape, kind in zip(shapes.geometry, kinds) if kind is not None],
                       (GRID.shape[0] * 5, GRID.shape[1] * 5), transform=GRID.tf * Affine.scale(1 / 5))
    fifths = fifths.reshape(GRID.shape[0], 5, GRID.shape[1], 5)
    return [(fifths == kind + 1).mean(axis=(1, 3)) for kind in range(7)]


def kind_of_rock(name):
    for word, kind in ROCKS:
        if word in name.lower():
            return kind
    raise ValueError(f"No kind of rock for {name!r}; add it to ROCKS")


# The groups --------------------------------------------------------------------------------------


def communities(table):
    """A group for every row, 0 for the largest, and its place on a flat sheet where like rows lie together."""
    import igraph
    from scipy.sparse import triu
    from umap import UMAP

    model = UMAP(n_neighbors=NEIGHBORS, min_dist=.05, init="pca").fit(table)
    network = triu(model.graph_).tocoo()
    graph = igraph.Graph(n=len(table), edges=np.stack([network.row, network.col], axis=1))
    found = np.array(graph.community_leiden("modularity", weights=network.data.tolist(), resolution=RESOLUTION,
                                            n_iterations=3).membership)
    return np.argsort(np.argsort(-np.bincount(found)))[found], model.embedding_


def tell_apart(table, groups, count):
    """The numbers that together tell the groups apart best, and how much each one adds.

    What they explain is the share of the variation between groups that a regression on them gets. What one of
    them adds is its Shapley value: the gain from having it, averaged over every order of adding them.
    """
    table = table - table.mean(axis=0)
    sizes = np.bincount(groups)
    means = np.stack([np.bincount(groups, column) / sizes for column in table.T], axis=1)
    inner, outer = table.T @ table, table.T @ means[groups]
    outer, total = outer @ outer.T, (sizes[:, None] * means ** 2).sum()

    def explained(some):
        some = list(some)
        at = np.ix_(some, some)
        return np.trace(np.linalg.solve(inner[at], outer[at])) / total if some else 0.0

    every, picked = range(table.shape[1]), []
    while len(picked) < count:
        picked.append(max(set(every) - set(picked), key=lambda i: explained(picked + [i])))
    while True:                              # swap one for another for as long as it helps
        gain, out, into = max((explained([i for i in picked if i != out] + [into]), out, into)
                              for out in picked for into in set(every) - set(picked))
        if gain <= explained(picked) + 1e-9:
            break
        picked = [i for i in picked if i != out] + [into]
    adds = []
    for one in picked:
        rest = [i for i in picked if i != one]
        adds.append(sum(factorial(size) * factorial(count - size - 1) / factorial(count)
                        * (explained(some + (one,)) - explained(some))
                        for size in range(count) for some in combinations(rest, size)))
    return picked, np.array(adds) / sum(adds)


def profiles(table, is_rock, groups):
    """Where each group is on each number, from 0 for the least in the state to 1 for the most.

    Returns:
        The typical place of each group, and the place that a quarter of it is above.
    """
    middle, high = np.zeros((2, groups.max() + 1, table.shape[1]))
    for i, (column, rock) in enumerate(zip(table.T, is_rock)):
        place = (((column - column.min()) / np.ptp(column)) ** 2 if rock      # the share of the ground it covers
                 else (rankdata(column) - 1) / (len(column) - 1))
        for group in range(len(middle)):
            some = place[groups == group]
            middle[group, i] = some.mean() if rock else np.median(some)
            high[group, i] = max(middle[group, i], np.percentile(some, 75))
    return middle, high


if __name__ == "__main__":
    main()
