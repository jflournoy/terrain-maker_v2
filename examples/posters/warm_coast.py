#!/usr/bin/env python
"""
The Warm Coast: San Diego about 3 million years ago, when the sea stood higher and the land lower.

A companion to drowned_coast.py. The seabed of that time is now rock, the San Diego Formation, and lies
on land as far inland as Otay. The ground here is put back down by as much as it has risen since, and
the sea up by as much as it has fallen, until the coast is where those rocks end. The white line is
today's coast; faint lines are the coast at the low and the high end of the estimates.

It is a reconstruction. The canyons of today, mostly cut since, are filled before the coast is drawn. Uplift is
taken to be even, but for the southeast, where the old seabed now lies higher. Mount Soledad may have
risen since then on its own, and not have been the island that this makes it.

    python examples/posters/warm_coast.py
    python examples/posters/warm_coast.py --width 1200 --samples 8 --target-vertices 1000000
    python examples/posters/warm_coast.py --compose-only
"""

import json
from urllib.parse import urlencode

import numpy as np
from scipy import ndimage
from shapely.geometry import shape as as_shape

from climate import PLIOCENE
from drowned_coast import (PLACES, SEA, SEA_FLOOR_M, SOURCES, compose, crossing, dots, dotted, land_rgb,
                           render_coast)
from poster_style import TODAY, poster_parser, save_print
from region import DATA, Grid
from seafloor import BBOX, seafloor
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.data_loading import download_file
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask
from terrain_maker.terrain.map_render import terrain_from_grid
from terrain_maker.terrain.overture import project_shapes

AGE = 3_000_000
# How far the ground has risen since: about 95 m in a USGS report, about 155 m in Mueller et al. 2009
RISEN_M = {"low": 95.0, "best": 100.0, "high": 155.0}
SEA_M = {"low": PLIOCENE["low"], "best": (PLIOCENE["low"] + PLIOCENE["high"]) / 2, "high": PLIOCENE["high"]}
TILT = 0.015                 # how fast the extra uplift under high seabed fades away from it, in metres per metre
COARSE_M, CANYON_M = 96.0, 1500.0     # cells for the old surface, and half the width of the canyons filled in it
PEAK_M = 20.0                # narrow heights are lost in the old surface; those that stand out more are kept
LOWLAND_M = 2.0              # the floors of today's canyons stay this far above the old sea

# USGS State Geologic Map Compilation; "P" is marine rock of the Pliocene
ROCKS = ("https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services/"
         "SB_5888bf4fe4b05ccb964bab9d_USGS_SGMC_feature/FeatureServer")
ROCK_LAYER, SEABED = 3, "P"
UNDER_WATER = ("Oceanside", "Carlsbad", "Del Mar", "La Jolla", "San Diego", "Tijuana")
CREDIT = "White line: today's coast. Reconstructed from the seabed rocks of that time and the rise of the land. " + SOURCES


def main():
    args = poster_parser(__doc__, __file__, width=5200, samples=64, target_vertices=11_000_000).parse_args()
    path = args.output_dir / "render.png"
    if not args.compose_only:
        dem, tf, crs = seafloor()
        old, low, high = (old_ground(dem, Grid(tf, dem.shape), crs, name) for name in ("best", "low", "high"))
        layers = {"floor": dem, "old": old, "low": low, "high": high, **dots(list(places()), Grid(tf, dem.shape))}
        render_coast(path, args, terrain_from_grid(np.maximum(old, 0), tf, crs, dotted(colors), layers,
                                                   target_vertices=args.target_vertices))
    page = compose(path, "The Warm Coast", TODAY - AGE, "3 million years ago", places())
    save_print(page.finish(CREDIT), args.output_dir / "warm_coast.png")


def places():
    """The names of today's places, but for those of the seafloor."""
    for name, lat, lon, kind, stand in PLACES:
        if name in UNDER_WATER:
            yield name, lat, lon, "drowned city", (32.842, -117.345) if name == "La Jolla" else None
        elif name not in ("La Jolla Canyon", "Coronado Bank"):
            yield name, lat, lon, kind, stand


def old_ground(dem, grid, crs, estimate):
    """Heights above the sea of that time: today's ground, put back down."""
    step = round(COARSE_M / grid.cell)
    coarse = ndimage.uniform_filter(dem, step)[step // 2::step, step // 2::step]
    seabed = Grid(grid.tf * grid.tf.scale(step), coarse.shape).burn(seabed_rocks(crs)) > 0.5
    r = int(CANYON_M / (step * grid.cell))
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    surface = ndimage.gaussian_filter(ndimage.grey_closing(coarse, footprint=disk), r / 3)
    surface = np.maximum(surface, coarse - PEAK_M)
    level = sea_then(surface, seabed, RISEN_M[estimate] + SEA_M[estimate], step * grid.cell)
    zoom = [(np.arange(n) - step // 2) / step for n in dem.shape]
    surface, level = (ndimage.map_coordinates(part, np.meshgrid(*zoom, indexing="ij"), order=1, mode="nearest")
                      for part in (surface, level))
    sea = detect_ocean_mask(surface - level, borders=("top", "bottom", "left"))
    return np.where(sea, np.minimum(surface - level, -0.1), np.maximum(dem - level, LOWLAND_M)).astype(np.float32)


def sea_then(surface, seabed, height, cell):
    """Height on today's ground that the sea of that time reached: an even one, but higher where the seabed is."""
    if not seabed.any():
        raise RuntimeError("The map has no seabed of that time")
    extra = np.where(seabed, np.maximum(surface - height, 0), 0)
    r = int(np.ceil(extra.max() / TILT / cell))
    if r:
        cone = -TILT * cell * np.hypot(*np.mgrid[-r:r + 1:4, -r:r + 1:4])
        few = ndimage.maximum_filter(extra, 4)[::4, ::4]
        few = np.maximum(ndimage.grey_dilation(few, structure=cone, mode="nearest"), 0)
        extra = ndimage.map_coordinates(few, np.indices(extra.shape) / 4, order=1, mode="nearest")
    return height + extra


def seabed_rocks(crs):
    """Shapes of the rock that was seabed then."""
    south, west, north, east = BBOX
    query = urlencode({"where": f"ORIG_LABEL='{SEABED}'", "geometry": f"{west},{south},{east},{north}", "inSR": 4326,
                       "geometryType": "esriGeometryEnvelope", "outSR": 4326, "outFields": "ORIG_LABEL", "f": "geojson"})
    path = download_file(f"{ROCKS}/{ROCK_LAYER}/query?{query}", DATA / "san_diego_warm_coast" / "seabed.geojson")
    features = json.loads(path.read_text()).get("features")
    if not features:
        raise RuntimeError(f"No rocks came; see {path}")
    return [project_shapes(as_shape(feature["geometry"]), crs) for feature in features]


def colors(z, floor, old, low, high):
    """The land and sea of that time, with its coast and today's over them."""
    sea = old < 0
    rgb = land_rgb(np.where(sea, 0, z).astype(float))
    depth = np.clip(1 - old / SEA_FLOOR_M, 0, 1) ** 1.5
    rgb[sea] = SEA(depth[sea])[:, :3]
    k = max(1, round(floor.shape[0] / 2000))

    def line(mask, cells):
        return ndimage.binary_dilation(crossing(mask.astype(float), 0.5), iterations=cells)

    for other in (low, high):
        rgb = paint(rgb, line(other < 0, k), (0, 0, 0), 0.18)
    rgb = paint(rgb, line(sea, k), (0.99, 0.93, 0.78), 0.6)
    today = detect_ocean_mask(floor, np.nextafter(0, -1), borders=("top", "bottom", "left"))
    rgb = paint(rgb, line(today, k), (1, 1, 1), 0.6)
    return (255 * np.clip(rgb, 0, 1)).astype(np.uint8)


if __name__ == "__main__":
    main()
