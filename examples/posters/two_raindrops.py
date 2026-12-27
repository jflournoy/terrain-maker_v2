#!/usr/bin/env python
"""
Two Raindrops: they land side by side on the crest near Mount Laguna, and end 200 km apart.

Every stream is colored by where its water ends up, the Pacific or the Salton Sea, and by how far it
still has to go. Runoff is modeled from bare terrain (AWS Terrain Tiles): see runoff.py.

    python examples/posters/two_raindrops.py
    python examples/posters/two_raindrops.py --width 1200 --samples 8
    python examples/posters/two_raindrops.py --compose-only
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from rasterio.transform import Affine
from scipy import ndimage

from poster_style import TODAY, Page, poster_parser, rocks_of, save_print
from region import UTM, Grid, lonlat
from runoff import VIEW, Runoff
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.map_render import OverheadImage, cut_out, render_overhead, terrain_from_grid
from terrain_maker.terrain.road_styling import grade_roads
from terrain_maker.terrain.visualization.flow_lines import flow_lines

CREST = (32.87, -116.42)     # near Mount Laguna
EXAGGERATION = 6.6
GLOW = 0.55                                  # of the routes, which would be dark in the gorges
TRIM = 0.07                  # share of the view left off in the north, so that the map fills the page
FINER = 1.5                  # cells of the mesh to one of the runoff, so that thin streams stay sharp
MIN_KM2 = 0.7                # the smallest streams drawn
FAR_KM = 160.0               # where the color ramps end
# Both ramps stay light enough to read on the dark relief, all the way to the crest
TO_PACIFIC = LinearSegmentedColormap.from_list("to_pacific", ["#a9dcf2", "#74c2ea", "#469fe0", "#2f7dd2"])
TO_DESERT = LinearSegmentedColormap.from_list("to_desert", ["#fbd48f", "#f7b566", "#ee8d45", "#dc6733"])
NIGHT, WHITE = (11, 15, 20), (255, 255, 250)
CREDIT = "Paths over bare terrain. Terrain Tiles."


def main():
    args = poster_parser(__doc__, __file__, width=5600, samples=40).parse_args()
    path = args.output_dir / "render.png"
    runoff = Runoff()
    routes = two_routes(runoff)
    lengths = [np.hypot(*np.diff(route, axis=0).T).sum() / 1000 for route in routes]
    landing = lonlat(*routes[0][0])[::-1]
    # The steps from cell to cell are smoothed away
    routes = [ndimage.gaussian_filter1d(route, 1.6, axis=0, mode="nearest") for route in routes]
    if not args.compose_only:
        render(path, runoff, routes, args)
    picture, corner = cut_out(Image.open(path), threshold=30)      # the sea is dark
    ground = OverheadImage.load(path.with_suffix(".overhead.npz"))
    routes = [ground.xy(*route.T) for route in routes]
    save_print(compose(picture, corner, routes, lengths, landing), args.output_dir / "two_raindrops.png")


def render(path, runoff, routes, args):
    """Plain gray relief with the streams and the two routes painted on it."""
    rows, cols = runoff.view()
    rows = slice(rows.start + round(TRIM * (rows.stop - rows.start)), rows.stop)
    part = runoff.grid.window(rows, cols)
    grid = Grid(part.tf * Affine.scale(1 / FINER), tuple(int(n * FINER) for n in part.shape))
    row, col = ((np.arange(n) + 0.5) / FINER - 0.5 for n in grid.shape)
    at = np.meshgrid(row, col, indexing="ij")
    wide = grid.shape[1] * grid.cell
    # The routes get beds as wide as their edges, so that no gorge hides them
    bedded = grade_roads(np.where(runoff.pacific, 0, runoff.dem), runoff.grid.tf, routes, width_m=wide / 246,
                         shoulder_m=wide / 246, max_cut_m=200)
    surface = ndimage.map_coordinates(bedded[rows, cols], at, order=1, mode="nearest")
    water = ndimage.map_coordinates(runoff.water[rows, cols].astype(np.float32), at, order=1, mode="nearest")
    streams, colors = stream_paint(runoff, grid)
    start = [routes[0][[0, 0]]]
    layers = {"water": water, "streams": streams, **dict(zip(("red", "green", "blue"), np.moveaxis(colors, 2, 0))),
              "edge": grid.lines(routes, wide / 246),
              "route": np.maximum(grid.lines(routes, wide / 460), grid.lines(start, wide / 135)),
              "rim": grid.lines(start, wide / 95)}
    terrain = terrain_from_grid(surface, grid.tf, UTM, relief_colors, layers, target_vertices=int(1.05 * surface.size))
    render_overhead(terrain, path, args.width, exaggeration=EXAGGERATION, samples=args.samples, sun_elevation=50,
                    sun_azimuth=315, sun_intensity=0.115, sky_strength=0.24, glow=GLOW)


def relief_colors(z, water, streams, red, green, blue, edge, route, rim):
    """Gray land, a little lighter with height, and what runs over it. Alpha is 0 on the routes, so that they glow."""
    rgb = np.array([0.30, 0.31, 0.32]) + 0.14 * np.clip(z / 2600, 0, 1)[..., None]
    rgb = paint(rgb, water, (0.07, 0.10, 0.14))
    rgb = paint(rgb, streams, np.stack([red, green, blue], axis=-1))
    rgb = paint(paint(rgb, edge, np.array(NIGHT) / 255, 0.47), rim, np.array(NIGHT) / 255)
    rgb = paint(rgb, route, np.array(WHITE) / 255, 0.92)
    return (255 * np.clip(np.dstack([rgb, 1 - route]), 0, 1)).astype(np.uint8)


def two_routes(runoff):
    """UTM lines of the two drops, from neighboring cells on the crest: first to the Pacific, then to the desert."""
    end, _ = runoff.ends()
    row, col = np.divmod(np.maximum(end, 0), end.shape[1])
    pacific = (end >= 0) & runoff.pacific[row, col]
    salton = (end >= 0) & runoff.salton[row, col]
    rows, cols = np.nonzero(pacific[:, :-1] & salton[:, 1:])
    crest = runoff.grid.at(*CREST)
    k = np.hypot(rows - crest[0], cols - crest[1]).argmin()
    return [route_from(runoff, rows[k], cols[k] + side) for side in (0, 1)]


def route_from(runoff, row, col):
    """The way downhill from a cell to the water."""
    wide = runoff.grid.shape[1]
    path = [row * wide + col]
    while runoff.tree.parent[path[-1]] >= 0:
        path.append(runoff.tree.parent[path[-1]])
    row, col = np.divmod(np.array(path), wide)
    return np.column_stack(runoff.grid.tf * (col + 0.5, row + 0.5))


def stream_paint(runoff, grid):
    """How much of each cell of a grid the streams cover, and the color of the stream nearest to it."""
    streams = flow_lines(runoff.tree, runoff.km2, MIN_KM2, runoff.dem)
    x, y = runoff.grid.tf * (streams.segments[..., 0], streams.segments[..., 1])
    row, col, inside = grid.locate(x.mean(axis=1), y.mean(axis=1))
    row, col, cell = row[inside], col[inside], streams.cell[inside]
    share = np.clip(runoff.km2.ravel()[cell] / 6000, 0, 1)
    widths = 2.08 * (0.44 + 8.4 * share ** 0.36) * grid.shape[1] * grid.cell / 3200
    cover = grid.lines(np.stack([x, y], axis=-1)[inside], widths)

    _, metres = runoff.ends()
    far = np.clip(metres.ravel()[cell] / 1000 / FAR_KM, 0, 1)
    colors = np.where(runoff.to_desert().ravel()[cell][:, None], TO_DESERT(far)[:, :3], TO_PACIFIC(far)[:, :3])
    owner = np.full(grid.shape, -1)
    owner[row, col] = np.arange(len(cell))
    nearest = ndimage.distance_transform_edt(owner < 0, return_distances=False, return_indices=True)
    return cover, colors[owner[tuple(nearest)]].astype(np.float32)


def compose(picture, corner, routes, lengths, where):
    page = Page((24, 20), picture, "Two Raindrops", where, TODAY, below=Page.KEY_ROOM, corner=corner,
                rocks=rocks_of(VIEW))
    px, pen = page.px, page.draw
    # How far along each route its label stands, and the offset that keeps it clear of the line
    spots = ((0.40, (px(10), 0), "the Pacific"), (0.26, (0, -px(18)), "the Salton Sea"))
    for route, km, (along, offset, sea) in zip(routes, lengths, spots):
        at = route[int(along * len(route))] + page.origin + offset
        pen.text(tuple(at), f"{km:.0f} km to {sea}", font=page.font(16, 500), fill="white", anchor="lm",
                 stroke_width=px(1.8), stroke_fill=NIGHT)
    page.keys([(ramp(page, TO_PACIFIC), "Drains to the Pacific"), (ramp(page, TO_DESERT), "Drains to the desert")])
    return page.finish(CREDIT)


def ramp(page, cmap):
    """A strip of a colormap, for the key."""
    strip = cmap(np.linspace(0, 1, page.inch(2)))[None, :, :3]
    return Image.fromarray((255 * strip).astype(np.uint8).repeat(page.inch(0.14), axis=0))


if __name__ == "__main__":
    main()
