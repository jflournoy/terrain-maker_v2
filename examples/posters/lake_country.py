"""Hills, lakes, rivers and wetlands, for any place on Earth: the prints of lake country."""

from functools import partial
from typing import Callable, NamedTuple, Tuple

import numpy as np
import seaborn as sns
import shapely
from scipy import ndimage

from region import overture
from terrain_maker.terrain.color_mapping import michigan_cmap, paint
from terrain_maker.terrain.map_render import render_perspective, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes

MAKO = sns.color_palette("mako", as_cmap=True)


class Look(NamedTuple):
    """The colors of a map of lakes, from the viridis family or the library's own ramps."""

    land: Callable                      # colormap, low ground to high
    part: Tuple[float, float]           # of the colormap that is used
    curve: float                        # below 1 for more colors in low country
    lake: Tuple[float, float, float]
    wetland: Tuple[float, float, float]
    light: float                        # how bright the sun and sky are


LOOKS = {"autumn": Look(sns.color_palette("rocket", as_cmap=True), (.25, .85), 1.0, MAKO(.88)[:3], MAKO(.62)[:3], 1.0),
         "michigan": Look(michigan_cmap, (.33, 1.0), 0.7, (.13, .27, .39), (.27, .47, .50), 1.45)}
WETLAND_OPACITY, WETLAND_BLUR_M = 0.55, 12.0
RIVER_M, STREAM_M, STREAM_OPACITY = 45.0, 22.0, 0.4      # widths they are drawn at


def water(grid, crs, box, path):
    """How much of each cell is lake or sea, river and stream, in the order colors takes them.

    box is the (south, west, north, east) to download, and path the download's name.
    """
    lakes, rivers, streams = [], [], []
    for row in overture(box, "base", "water", ["geometry", "subtype"], path).to_pylist():
        shape = project_shapes(row["geometry"], crs)
        if row["subtype"] == "physical":
            continue                                   # bays, capes and falls: the names of parts of others
        if "Polygon" in shape.geom_type:
            lakes.append(shape)
        elif "Line" in shape.geom_type:
            parts = [shapely.get_coordinates(part) for part in shapely.get_parts(shape)]
            (rivers if row["subtype"] == "river" else streams).extend(parts)
    covered = grid.burn(lakes) if lakes else np.zeros(grid.shape)
    return {"lakes": ndimage.gaussian_filter(covered.astype(np.float32), 0.6),
            "rivers": grid.lines(rivers, max(RIVER_M, 1.3 * grid.cell)),
            "streams": STREAM_OPACITY * grid.lines(streams, max(STREAM_M, 1.3 * grid.cell))}


def wetlands(grid, crs, box, path):
    """How much to tint each cell as marsh, bog or swamp; box and path are as in water."""
    rows = overture(box, "base", "land", ["geometry", "subtype"], path).to_pylist()
    marshes = [project_shapes(row["geometry"], crs) for row in rows if row["subtype"] == "wetland"]
    marshes = [shape for shape in marshes if "Polygon" in shape.geom_type]
    covered = grid.burn(marshes) if marshes else np.zeros(grid.shape)
    return WETLAND_OPACITY * ndimage.gaussian_filter(covered.astype(np.float32), WETLAND_BLUR_M / grid.cell)


def colors(look, z, lakes, rivers, streams, wetlands=0.0):
    low, high = np.nanpercentile(z, [0.5, 99.8])
    start, end = look.part
    rgb = look.land(start + (end - start) * np.clip((z - low) / (high - low), 0, 1) ** look.curve)[..., :3]
    rgb = paint(rgb, wetlands * np.ones(z.shape), look.wetland)
    for cover in (streams, rivers, lakes):
        rgb = paint(rgb, cover, look.lake)
    return (255 * np.clip(rgb, 0, 1)).astype(np.uint8)


def render_block(path, ground, grid, crs, cover, *, width, exaggeration, look="autumn", samples=48):
    """The country as a block seen from the south, on black: cover is what water found, and maybe wetlands."""
    terrain = terrain_from_grid(ground, grid.tf, crs, partial(colors, LOOKS[look]), cover,
                                target_vertices=int(1.05 * ground.size))
    rows, cols = grid.shape
    return render_perspective(terrain, path, width, round(width * .95), look_at=grid.tf * (cols / 2, rows / 2),
                              pitch=56, distance=2.5 * max(rows, cols) * grid.cell, focal_length=74,
                              exaggeration=exaggeration, samples=samples, sun_elevation=34, sun_azimuth=305,
                              sun_intensity=.10 * LOOKS[look].light, sky_strength=.16 * LOOKS[look].light,
                              boundary_extension=True)
