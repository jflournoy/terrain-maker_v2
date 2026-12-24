"""Autumn hills and pale water, for any place on Earth: the look of the prints of lakes."""

import numpy as np
import seaborn as sns
import shapely
from scipy import ndimage

from region import overture
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.map_render import render_perspective, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes

MAKO, LAND = sns.color_palette("mako", as_cmap=True), sns.color_palette("rocket", as_cmap=True)
LAKE_RGB, LAND_PART = MAKO(.88)[:3], (.25, .85)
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


def colors(z, lakes, rivers, streams):
    low, high = np.nanpercentile(z, [0.5, 99.8])
    start, end = LAND_PART
    rgb = LAND(start + (end - start) * np.clip((z - low) / (high - low), 0, 1))[..., :3]
    for cover in (streams, rivers, lakes):
        rgb = paint(rgb, cover, LAKE_RGB)
    return (255 * np.clip(rgb, 0, 1)).astype(np.uint8)


def render_block(path, ground, grid, crs, cover, *, width, exaggeration, samples=48):
    """The country as a block seen from the south, on black: cover is what water found."""
    terrain = terrain_from_grid(ground, grid.tf, crs, colors, cover, target_vertices=int(1.05 * ground.size))
    rows, cols = grid.shape
    return render_perspective(terrain, path, width, round(width * .95), look_at=grid.tf * (cols / 2, rows / 2),
                              pitch=56, distance=2.5 * max(rows, cols) * grid.cell, focal_length=74,
                              exaggeration=exaggeration, samples=samples, sun_elevation=34, sun_azimuth=305,
                              sun_intensity=.10, sky_strength=.16, boundary_extension=True)
