#!/usr/bin/env python
"""
Write the data behind the 3D page in examples/web/mist_trail: the Mist Trail from Happy Isles to the top of Nevada Fall.

- heights.png: the ground, with the bed of the river in it.
- water.png: the height of the river's surface, and zero where it is dry.
- colors.jpg: what the ground is painted, the trail on it, twice as fine as the heights.
- trail.json: the size of the land, the trail with its measure, and the places it passes.

    python examples/posters/mist_trail_web.py
    python examples/posters/mist_trail_web.py --measure heart.csv      # metres along the trail and a measure
"""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import to_hex
from PIL import Image
from rasterio import Affine

import mist_trail as mist
from region import ROOT, UTM, Grid, utm
from terrain_maker.terrain.clear_water import fill_river
from terrain_maker.terrain.elevation_tiles import raster_dem
from terrain_maker.terrain.web_export import encode_terrarium

AROUND_M = 900                 # metres of land around the trail
FINE = 2                       # cells of color along each cell of height
STEP_M = 10                    # between the points of the trail that the page knows
FINEST = 1 / 16                # metres; finer heights are noise that makes the file larger
RAMP = 9                       # colors that carry the measure to the page


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "examples" / "web" / "mist_trail")
    parser.add_argument("--cell", type=float, default=2.5, help="metres between heights")
    parser.add_argument("--measure", type=Path, help="as in mist_trail.py")
    args = parser.parse_args()

    walk = mist.WALKS["nevada-fall"]
    way = mist.trail_through([mist.PLACES[stop] for stop in walk.stops])
    walked = np.append(0, np.hypot(*np.diff(way, axis=0).T).cumsum())
    fine = mist.grid_around(way, AROUND_M, args.cell / FINE)
    fine = Grid(fine.tf, tuple(size // FINE * FINE for size in fine.shape))
    grid = Grid(fine.tf * Affine.scale(FINE), tuple(size // FINE for size in fine.shape))
    ground = raster_dem(mist.LIDAR, *grid, UTM, path=mist.FOLDER / f"lidar_web_{args.cell:g}m.tif").data
    if not np.isfinite(ground).all():
        raise ValueError("The lidar does not cover all of the land")

    lines = mist.trail_cover(fine, way, mist.WAY_M, mist.EDGE_M)
    wet = mist.waters(fine, lines["edge"])
    measure = mist.read_measure(args.measure) if args.measure else None
    if measure:
        lines["measure"] = mist.beside(fine, way, walked, measure.along, measure.values)
    bed, water = fill_river(ground, blocks(wet["river"]) > .5, grid.tf)
    heights = np.asarray(Image.fromarray(ground.astype(np.float32)).resize(fine.shape[::-1], Image.BILINEAR))

    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    write_heights(bed, folder / "heights.png")
    write_heights(np.nan_to_num(water.surface), folder / "water.png")
    Image.fromarray(mist.painted(heights, **wet, **lines)).save(folder / "colors.jpg", quality=91, subsampling=0)
    (folder / "trail.json").write_text(json.dumps(trail_of(grid, ground, way, walked, measure, walk)))
    print(f"{folder}: {grid.shape[1]}x{grid.shape[0]} heights at {grid.cell:g} m, "
          f"{sum(file.stat().st_size for file in folder.iterdir()) / 1e6:.1f} MB")


def blocks(layer):
    """The mean of each block of FINE by FINE cells."""
    rows, cols = layer.shape
    return layer.reshape(rows // FINE, FINE, cols // FINE, FINE).mean(axis=(1, 3))


def write_heights(metres, path):
    Image.fromarray(encode_terrarium(np.round(metres / FINEST) * FINEST)).save(path, optimize=True)


def trail_of(grid, ground, way, walked, measure, walk):
    """What the page needs to know besides the pictures. Places are in metres east and south of the land's middle."""
    rows, cols = grid.shape
    middle = np.array(grid.tf * (cols / 2, rows / 2))

    def on_land(points):
        points = np.atleast_2d(points)
        row, col, _ = grid.locate(*points.T)
        return np.column_stack([points[:, 0] - middle[0], middle[1] - points[:, 1], ground[row, col]]).round(1).tolist()

    along = np.arange(0, walked[-1], STEP_M)
    points = np.column_stack([np.interp(along, walked, part) for part in way.T])
    known = {"cell": grid.cell, "step": STEP_M, "title": "The Mist Trail", "to": walk.stops[-1], "credit": mist.CREDIT,
             "trail": on_land(points),
             "places": [{"name": stop, "at": on_land(utm(*mist.PLACES[stop]))[0]} for stop in walk.stops]}
    if measure:
        low, _, high, *name = measure.words.split(maxsplit=3)
        values = np.interp(along, measure.along, measure.values)
        known["measure"] = {"name": name[0], "low": float(low), "high": float(high), "values": values.round(3).tolist(),
                            "ramp": [to_hex(mist.MEASURE(at)) for at in np.linspace(0, 1, RAMP)]}
    return known


if __name__ == "__main__":
    main()
