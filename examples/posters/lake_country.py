"""Hills, lakes, rivers and wetlands, for any place on Earth: the prints of lake country."""

from typing import Callable, NamedTuple, Tuple

import matplotlib
import numpy as np
import seaborn as sns
import shapely
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

from region import overture
from terrain_maker.terrain.color_mapping import michigan_cmap, paint
from terrain_maker.terrain.map_render import render_perspective, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.water import toward_middle
from trips import BLUE, GOLD, NAVY

MAKO = sns.color_palette("mako", as_cmap=True)
OCTOBER = LinearSegmentedColormap.from_list("october", [(.27, .22, .12), (.58, .40, .11), (.88, .64, .20), (.97, .90, .70)])
CLEAR = LinearSegmentedColormap.from_list("clear", [
    (0, (.20, .40, .55)), (.3, (.13, .28, .43)), (.6, (.06, .14, .26)), (1, (.02, .04, .12))])


def mako(shore, deep, light=None):
    """Part of mako, from one place on it to another.

    light is how many times brighter the sun and sky make red, green and blue. Given it, the water is
    darkened by as much, and mako itself is what gets printed.
    """
    def color(depth):
        rgba = MAKO(shore + (deep - shore) * np.asarray(depth))
        return rgba if light is None else np.asarray(rgba)[..., :3] / np.power(light, 1 / 2.2)

    return color


class Look(NamedTuple):
    """The colors of a map of lakes, from the viridis family or the library's own ramps."""

    land: Callable                      # colormap, low ground to high
    part: Tuple[float, float]           # of the colormap that is used
    curve: float                        # below 1 for more colors in low country
    lakes: Callable                     # colormap of water: 0 at the shore, or of no known depth, and 1 at DEEP_M
    wetland: Tuple[float, float, float]
    light: float                        # how bright the sun and sky are
    way: Tuple[int, int, int]           # the line of a trip


ROCKET, MAGMA = sns.color_palette("rocket", as_cmap=True), matplotlib.colormaps["magma"]
CIVIDIS = matplotlib.colormaps["cividis"]
LOOKS = {"autumn": Look(ROCKET, (.25, .85), 1.0, mako(.88, .40), MAKO(.62)[:3], 1.0, BLUE),
         "michigan": Look(michigan_cmap, (.33, 1.0), 0.7, CLEAR, (.27, .47, .50), 1.45, GOLD),
         "october": Look(OCTOBER, (0, 1), 0.75, CLEAR, (.27, .36, .31), 1.35, GOLD),
         "cividis": Look(CIVIDIS, (.16, .97), 0.8, mako(.72, .04, (1.2, 1.11, 1.32)), CIVIDIS(.16)[:3],
                         1.25, GOLD),
         "dusk": Look(MAGMA, (.22, .98), 0.75, mako(.88, .30), MAKO(.60)[:3], 1.2, NAVY)}
DEEP_M = 15.0
GENTLE, WIDE_M = .35, 1200.0            # the shade of the middle of a lake this wide whose depth is not known
WETLAND_OPACITY, WETLAND_BLUR_M = 0.55, 12.0
RIVER_M, STREAM_M, STREAM_OPACITY = 45.0, 22.0, 0.4      # widths they are drawn at


def lake_shapes(crs, box, path):
    """The lakes and seas of today; box and path are as in water."""
    rows = overture(box, "base", "water", ["geometry", "subtype"], path).to_pylist()
    shapes = [project_shapes(row["geometry"], crs) for row in rows if row["subtype"] != "physical"]
    return [shape for shape in shapes if "Polygon" in shape.geom_type]


def water(grid, crs, box, path):
    """How much of each cell is lake or sea, river and stream, in the order colors takes them.

    box is the (south, west, north, east) to download, and path the download's name.
    """
    lakes, rivers, streams = lake_shapes(crs, box, path), [], []
    for row in overture(box, "base", "water", ["geometry", "subtype"], path).to_pylist():
        shape = project_shapes(row["geometry"], crs)
        if row["subtype"] == "physical":
            continue                                   # bays, capes and falls: the names of parts of others
        if "Line" in shape.geom_type:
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


def colors(look, z, lakes, rivers, streams, wetlands=0.0, depth=0.0, middle=0.0, way_edge=0.0, way=0.0):
    """Colors of the ground z, which has the beds of lakes in it where depth is not 0, and of a trip over it.

    Where no depth is known, lakes get a little darker toward the middle.
    """
    z = z + depth
    low, high = np.nanpercentile(z, [0.5, 99.8])
    start, end = look.part
    rgb = look.land(start + (end - start) * np.clip((z - low) / (high - low), 0, 1) ** look.curve)[..., :3]
    rgb = paint(rgb, wetlands * np.ones(z.shape), look.wetland)
    depth = depth * np.ones(z.shape)
    bed = look.lakes(np.where(depth > 0, np.clip(depth / DEEP_M, 0, 1) ** 0.6, GENTLE * middle))[..., :3]
    shore = look.lakes(0.0)[:3]
    for cover, color in ((streams, shore), (rivers, shore), (lakes, bed)):
        rgb = paint(rgb, cover, color)
    for cover, color in ((way_edge, (1, 1, 1)), (way, np.array(look.way) / 255)):
        rgb = paint(rgb, cover * np.ones(z.shape), color)
    return (255 * np.clip(rgb, 0, 1)).astype(np.uint8)


def render_block(path, ground, grid, crs, cover, *, width, exaggeration, look="autumn", samples=48):
    """The country as a block seen from the south, on black.

    cover is what water found, and maybe the wetlands, the depth of lakes to carve out of the ground, and
    the line of a trip.
    """
    cover = cover | {"middle": toward_middle(cover["lakes"] > 0.5, WIDE_M / grid.cell)}

    def in_look(z, *layers):
        return colors(LOOKS[look], z, **dict(zip(cover, layers)))

    terrain = terrain_from_grid(ground - cover.get("depth", 0), grid.tf, crs, in_look, cover,
                                target_vertices=int(1.05 * ground.size))
    rows, cols = grid.shape
    return render_perspective(terrain, path, width, round(width * .95), look_at=grid.tf * (cols / 2, rows / 2),
                              pitch=56, distance=2.5 * max(rows, cols) * grid.cell, focal_length=74,
                              exaggeration=exaggeration, samples=samples, sun_elevation=34, sun_azimuth=305,
                              sun_intensity=.10 * LOOKS[look].light, sky_strength=.16 * LOOKS[look].light,
                              boundary_extension=True)
