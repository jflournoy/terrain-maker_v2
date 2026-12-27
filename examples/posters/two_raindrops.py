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
from scipy import ndimage

from poster_style import TODAY, Page, lay_bands, poster_parser, save_print
from region import UTM, lonlat
from runoff import Runoff
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.map_render import OverheadImage, cut_out, render_overhead, terrain_from_grid
from terrain_maker.terrain.visualization.flow_lines import draw_segments, flow_lines

CREST = (32.87, -116.42)     # near Mount Laguna
EXAGGERATION = 6.6
MIN_KM2 = 0.7                # the smallest streams drawn
FAR_KM = 160.0               # where the color ramps end
# Both ramps stay light enough to read on the dark relief, all the way to the crest
TO_PACIFIC = LinearSegmentedColormap.from_list("to_pacific", ["#a9dcf2", "#74c2ea", "#469fe0", "#2f7dd2"])
TO_DESERT = LinearSegmentedColormap.from_list("to_desert", ["#fbd48f", "#f7b566", "#ee8d45", "#dc6733"])
NIGHT, WHITE = (11, 15, 20), (255, 255, 250)
CREDIT = "Paths over bare terrain. Terrain Tiles."


def main():
    args = poster_parser(__doc__, __file__, width=5600, samples=40, target_vertices=5_500_000).parse_args()
    path = args.output_dir / "render.png"
    runoff = Runoff()
    if not args.compose_only:
        render(path, runoff, args)
    bare, ground = Image.open(path).convert("RGB"), OverheadImage.load(path.with_suffix(".overhead.npz"))
    routes = two_routes(runoff)
    lengths = [np.hypot(*np.diff(route, axis=0).T).sum() / 1000 for route in routes]
    landing = lonlat(*routes[0][0])[::-1]
    # The steps from cell to cell are smoothed away
    routes = [ground.xy(*ndimage.gaussian_filter1d(route, 1.6, axis=0, mode="nearest").T) for route in routes]
    picture = draw_streams(bare, ground, runoff)
    lay_bands(picture, routes, picture.width / 246, 0.47, color=NIGHT, round_ends=True)
    lay_bands(picture, routes, picture.width / 533, 0.92, color=WHITE, round_ends=True)
    picture, corner = cut_out(bare, drawn=picture)
    save_print(compose(picture, corner, routes, lengths, landing), args.output_dir / "two_raindrops.png")


def render(path, runoff, args):
    """Plain gray relief, so that the streams carry all the color."""
    rows, cols = runoff.view()
    grid = runoff.grid.window(rows, cols)
    surface = np.where(runoff.pacific, 0, runoff.dem)[rows, cols]
    water = runoff.water[rows, cols].astype(np.float32)
    terrain = terrain_from_grid(surface, grid.tf, UTM, relief_colors, {"water": water},
                                target_vertices=args.target_vertices)
    render_overhead(terrain, path, args.width, exaggeration=EXAGGERATION, samples=args.samples, sun_elevation=32,
                    sun_azimuth=315, sun_intensity=0.2, sky_strength=0.2)


def relief_colors(z, water):
    """Gray land, a little lighter with height."""
    land = np.array([0.30, 0.31, 0.32]) + 0.14 * np.clip(z / 2600, 0, 1)[..., None]
    return (255 * paint(land, water, (0.07, 0.10, 0.14))).astype(np.uint8)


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


def draw_streams(picture, ground, runoff):
    """The relief with every stream on it, lit like the ground it runs over."""
    streams = flow_lines(runoff.tree, runoff.km2, MIN_KM2, runoff.dem)
    _, metres = runoff.ends()
    far = np.clip(metres.ravel()[streams.cell] / 1000 / FAR_KM, 0, 1)
    desert = runoff.to_desert().ravel()[streams.cell]
    colors = np.where(desert[:, None], TO_DESERT(far)[:, :3], TO_PACIFIC(far)[:, :3])
    share = np.clip(runoff.km2.ravel()[streams.cell] / 6000, 0, 1)
    width = 2.08 * (0.44 + 8.4 * share ** 0.36) * picture.width / 3200
    segments = ground.cells(streams.segments[..., 0], streams.segments[..., 1], runoff.grid.tf)
    return draw_segments(picture, segments, width, colors, shade=0.38)


def compose(picture, corner, routes, lengths, where):
    page = Page((24, 20), picture, "Two Raindrops", where, TODAY, below=Page.KEY_ROOM, corner=corner)
    px, pen = page.px, page.draw
    x, y = routes[0][0] + page.origin
    r = px(3.8)
    pen.ellipse([x - r, y - r, x + r, y + r], fill="white", outline=NIGHT, width=px(1.2))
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
