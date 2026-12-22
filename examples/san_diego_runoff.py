#!/usr/bin/env python
"""
Three maps of where San Diego's rain goes.

trees:  every river and every ridgeline, as two branching trees that grow into each other.
        The ridges come from running the same drainage on the terrain upside down.
drops:  flow lines on plain relief, colored by where the water ends up (the Pacific or the
        Salton Sea) and how far it still has to go, with two raindrops that land side by
        side on the crest.
basins: ridgelines alone, drawn only where they part one river basin from the next.

Elevation: AWS Terrain Tiles, zoom 11, on a 60 m grid that reaches past the map so whole
drainage basins are inside it. Runoff is where water would run over bare ground: no dams,
pipes, evaporation or soaking in.

Requires bpy (for drops). Usage:
    python examples/san_diego_runoff.py trees
    python examples/san_diego_runoff.py drops
    python examples/san_diego_runoff.py basins
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.figure import Figure
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio import Affine
from rasterio.warp import Resampling
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "examples"))

import san_diego_mountain_roads as roads_map  # noqa: E402
from san_diego_drowned_coast import ELEV_SCALE, TILE_CACHE, UTM_CRS, _font  # noqa: E402
from terrain_maker.terrain.elevation_tiles import tile_dem  # noqa: E402
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask  # noqa: E402
from terrain_maker.terrain.hydrology.accumulation import accumulate  # noqa: E402
from terrain_maker.terrain.hydrology.drainage_tree import (  # noqa: E402
    basin_divides, downstream_path, drainage_tree)
from terrain_maker.terrain.map_render import MapImage, render_map, terrain_from_grid  # noqa: E402
from terrain_maker.terrain.visualization.flow_lines import draw_segments, flow_lines  # noqa: E402

FLOW_BBOX = (31.95, -117.65, 33.70, -115.30)   # south, west, north, east
VIEW_BBOX = (32.50, -117.60, 33.60, -115.90)
CELL_M = 60.0
DATA_DIR = project_root / "data" / "san_diego_roads"
PACIFIC, SALTON, OFF_MAP = 1, 2, 3
LAGUNA_CREST = (32.87, -116.42)

INK = (11, 15, 20)
PAPER = (236, 232, 222)
RIVER, RIDGE = "#58b9de", "#e9a854"


def load_dem():
    dem, tf, _ = tile_dem(FLOW_BBOX, 11, UTM_CRS, CELL_M, TILE_CACHE, resampling=Resampling.average,
                          path=DATA_DIR / f"dem_wide_{CELL_M:.0f}m.tif")
    return dem, tf


def water_bodies(dem):
    """Pacific and Salton Sea masks."""
    pacific = detect_ocean_mask(dem, 1.0, borders=("left",), min_island_cells=3000)
    low, _ = ndimage.label(dem < -68.0)
    size = np.bincount(low.ravel())
    size[0] = 0
    return pacific, low == size.argmax()


def line_width(area_km2, widest):
    """Line width in pixels on a 3200 px map."""
    return 2.08 * (0.44 + 2 * widest * np.clip(area_km2 / 6000, 0, 1) ** 0.36)


def edges(shape):
    m = np.zeros(shape, bool)
    m[[0, -1]] = True
    m[:, [0, -1]] = True
    return m


def river_tree(dem, pacific, salton):
    land = ~(pacific | salton)
    shore = (pacific | salton) & ndimage.binary_dilation(land, np.ones((3, 3)))
    return drainage_tree(dem, shore | (edges(dem.shape) & land), land | shore)


def drains_to_desert(dem, tf, tree, pacific, salton):
    """Mask of cells whose water ends in the Salton Sea rather than the Pacific.

    Water that leaves the grid counts by the side of the crest it leaves on.
    """
    root, _ = downstream_path(tree, CELL_M)
    end = np.maximum(root, 0)
    lon = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True).transform(
        *(tf * (end % dem.shape[1], end // dem.shape[1])))[0]
    inland = ~pacific.ravel()[end] & ~salton.ravel()[end] & (lon > -116.7)
    return (root >= 0) & (salton.ravel()[end] | inland)


def view_window(tf):
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    s, w, n, e = VIEW_BBOX
    c, r = ~tf * to_utm.transform(np.array([w, e, w, e]), np.array([n, n, s, s]))
    return slice(int(np.ceil(r[:2].max())), int(r[2:].min())), slice(int(np.ceil(c[[0, 2]].max())), int(c[[1, 3]].min()))


def trees(args):
    dem, tf = load_dem()
    pacific, salton = water_bodies(dem)
    land = ~(pacific | salton)
    km2 = land * (CELL_M ** 2 / 1e6)
    rivers = river_tree(dem, pacific, salton)
    river_area = accumulate(rivers.flow_direction(), km2)
    summit = np.zeros(dem.shape, bool)
    summit[np.unravel_index(np.where(land, dem, -np.inf).argmax(), dem.shape)] = True
    ridges = drainage_tree(-dem, summit, land)
    ridge_area = accumulate(ridges.flow_direction(), km2)

    rows, cols = view_window(tf)
    hill = LightSource(315, 40).hillshade(dem, vert_exag=2.5, dx=CELL_M, dy=CELL_M)
    margin, top, bottom = 200, 520, 420
    mw = args.width - 2 * margin
    mh = round(mw * (rows.stop - rows.start) / (cols.stop - cols.start))
    size = (args.width, mh + top + bottom)
    fig = Figure(figsize=(mw / 200, mh / 200), dpi=200)
    fig.patch.set_facecolor(np.array(INK) / 255)
    ax = fig.add_axes([0, 0, 1, 1])
    ground = np.array(INK) / 255 * (0.75 + 0.75 * hill[..., None])
    ground[~land] = np.array(INK) / 255 * 0.7
    ax.imshow(np.clip(ground, 0, 1), interpolation="bilinear")
    scale = mw / 3200
    for tree, area, color in ((ridges, ridge_area, RIDGE), (rivers, river_area, RIVER)):
        lines = flow_lines(tree, area, args.min_km2, dem)
        width = line_width(area.ravel()[lines.cell], 5.0)
        light = ndimage.gaussian_filter(hill, 3).ravel()[lines.cell]
        rgb = np.array([int(color[k:k + 2], 16) for k in (1, 3, 5)]) / 255
        # The hillshade falls on the lines too, so both trees keep the shape of the land
        rgb = np.clip(rgb * (0.55 + 0.6 * light[:, None]), 0, 1)
        order = np.argsort(width, kind="stable")
        ax.add_collection(LineCollection(lines.segments[order] - 0.5, linewidths=width[order] * scale * 0.36,
                                         colors=rgb[order], capstyle="round"))
        print(f"  {len(lines.cell):,} segments")
    ax.set_xlim(cols.start, cols.stop)
    ax.set_ylim(rows.stop, rows.start)
    ax.axis("off")
    map_path = args.output_dir / "trees_map.png"
    fig.savefig(map_path, facecolor=fig.get_facecolor())

    poster = Image.new("RGB", size, INK)
    poster.paste(Image.open(map_path).convert("RGB").resize((mw, mh)), (margin, top))
    d = ImageDraw.Draw(poster)
    muted = (165, 170, 176)
    d.text((margin, 150), "TWO TREES", font=_font("InterDisplay-Bold.otf", 150), fill=PAPER)
    light_font = _font("Inter-Light.otf", 58)
    x = margin
    for text, color in (("Every river", RIVER), (" and every ", PAPER), ("ridge", RIDGE), (" around San Diego", PAPER)):
        d.text((x, 335), text, font=light_font, fill=color)
        x += d.textlength(text, font=light_font)

    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)

    def place(text, lat, lon, color, dot=False, italic=False):
        c, r = ~tf * to_utm.transform(lon, lat)
        px = margin + (c - cols.start) / (cols.stop - cols.start) * mw
        py = top + (r - rows.start) / (rows.stop - rows.start) * mh
        if dot:
            d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=color, outline=INK, width=3)
            px += 22
        d.text((px, py), text, font=_font("Inter-Italic.otf" if italic else "Inter-SemiBold.otf", 38),
               fill=color, anchor="lm" if dot else "mm", stroke_width=6, stroke_fill=INK, align="center")

    place("Pacific Ocean", 32.86, -117.47, "#7f98a8", italic=True)
    place("Salton\nSea", 33.42, -115.985, "#7f98a8", italic=True)
    place("Toro Peak", 33.5236, -116.4253, PAPER, dot=True)
    place("San Diego", 32.716, -117.161, PAPER, dot=True)
    y = top + mh + 70
    body = _font("Inter-Regular.otf", 38)
    for line in ("Rivers gather downhill, toward the Pacific or the Salton Sea. Ridges gather uphill, crest to crest, "
                 "until they all meet at Toro Peak, the highest point here.",
                 "The heaviest gold line is the divide: rain on its west side runs to the ocean, and rain on its "
                 "east side runs into the desert."):
        d.text((margin, y), line, font=body, fill=PAPER)
        y += 58
    d.text((margin, y + 40), "Line weight shows the area gathered. Computed from bare terrain: no dams, pipes or "
           "soaking in. Elevation: AWS Terrain Tiles (USGS 3DEP, NASA SRTM). Made with terrain-maker.",
           font=_font("Inter-Regular.otf", 28), fill=muted)
    out = args.output_dir / "san_diego_two_trees.png"
    poster.save(out)
    print(f"Map: {out} {poster.size}")


# Basin name, and where it goes: latitude, longitude
BASINS = [("Santa Margarita", 33.45, -116.93), ("San Luis Rey", 33.315, -116.93), ("San Dieguito", 33.10, -116.84),
          ("San Diego River", 32.93, -116.80), ("Sweetwater", 32.79, -116.70), ("Otay", 32.655, -116.86),
          ("Tijuana", 32.62, -116.50), ("San Felipe Creek", 33.12, -116.30)]


def basins(args):
    """Ridgelines alone, drawn only where they part one basin from the next."""
    dem, tf = load_dem()
    pacific, salton = water_bodies(dem)
    sea = pacific | salton
    tree = river_tree(dem, pacific, salton)
    area = accumulate(tree.flow_direction(), ~sea * (CELL_M ** 2 / 1e6))
    lines, km2 = basin_divides(tree, area, 4.0)
    # On a flat valley floor a divide is an artifact of centimetres, unless it parts something large
    relief = ndimage.maximum_filter(dem, 11) - ndimage.minimum_filter(dem, 11)
    at = lines.mean(axis=1).astype(int)
    keep = (relief[np.minimum(at[:, 1], dem.shape[0] - 1), np.minimum(at[:, 0], dem.shape[1] - 1)] > 25) | (km2 > 60)
    rows, cols = view_window(tf)
    inside = ((lines > (cols.start, rows.start)) & (lines < (cols.stop, rows.stop))).all(axis=(1, 2))
    lines, km2 = lines[keep & inside], km2[keep & inside]
    margin, top, bottom = 200, 520, 330
    mw = args.width - 2 * margin
    mh = round(mw * (rows.stop - rows.start) / (cols.stop - cols.start))
    fig = Figure(figsize=(mw / 200, mh / 200), dpi=200, facecolor=np.array(INK) / 255)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.where(sea[..., None], np.array([19, 33, 43]) / 255, np.array(INK) / 255), interpolation="bilinear")
    rank = np.clip(np.log(km2 / 4) / np.log(1500 / 4), 0, 1)
    order = np.argsort(rank, kind="stable")
    ax.add_collection(LineCollection(lines[order] - 0.5, linewidths=(0.35 + 5.2 * rank ** 1.8)[order] * mw / 3200,
                                     colors=colormaps["inferno"](0.40 + 0.55 * rank)[order], capstyle="round"))
    ax.set_xlim(cols.start, cols.stop)
    ax.set_ylim(rows.stop, rows.start)
    ax.axis("off")
    map_path = args.output_dir / "basins_map.png"
    fig.savefig(map_path, facecolor=fig.get_facecolor())
    poster = Image.new("RGB", (args.width, mh + top + bottom), INK)
    poster.paste(Image.open(map_path).convert("RGB").resize((mw, mh)), (margin, top))
    d = ImageDraw.Draw(poster)
    d.text((margin, 150), "RIDGELINES", font=_font("InterDisplay-Bold.otf", 150), fill=PAPER)
    d.text((margin, 335), "Only the high ground that parts one river from the next. The dark between the lines is the basins.",
           font=_font("Inter-Light.otf", 58), fill=PAPER)
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    for text, lat, lon in (*BASINS, ("Pacific Ocean", 32.90, -117.47), ("Salton Sea", 33.36, -115.99)):
        c, r = ~tf * to_utm.transform(lon, lat)
        x, y = margin + (c - cols.start) / (cols.stop - cols.start) * mw, top + (r - rows.start) / (rows.stop - rows.start) * mh
        d.text((x, y), text, font=_font("Inter-SemiBold.otf", 40), fill=PAPER, anchor="mm", stroke_width=7, stroke_fill=INK)
    d.text((margin, top + mh + 70), "The thicker and brighter the line, the larger the basins it parts. The long bright line "
           "running north to south is the divide between the Pacific and the desert.", font=_font("Inter-Regular.otf", 38), fill=PAPER)
    d.text((margin, top + mh + 150), "Smallest basin outlined: 4 km². Elevation: AWS Terrain Tiles (USGS 3DEP, NASA SRTM). "
           "Made with terrain-maker.", font=_font("Inter-Regular.otf", 28), fill=(165, 170, 176))
    out = args.output_dir / "san_diego_ridgelines.png"
    poster.save(out)
    print(f"Map: {out} {poster.size}")


# Both ramps stay light enough to read on the dark relief, all the way to the crest
PACIFIC_CMAP = LinearSegmentedColormap.from_list("to_sea", ["#a9dcf2", "#74c2ea", "#469fe0", "#2f7dd2"])
DESERT_CMAP = LinearSegmentedColormap.from_list("to_desert", ["#fbd48f", "#f7b566", "#ee8d45", "#dc6733"])
FAR_KM = 160.0


def relief_colors(dem_scaled, sea):
    """Plain gray land, a little lighter with height, so the lines carry all the color."""
    t = np.clip(dem_scaled / ELEV_SCALE / 2600.0, 0, 1)[..., None]
    rgb = np.array([0.30, 0.31, 0.32]) + 0.14 * t
    a = np.clip(sea, 0, 1)[..., None]
    rgb = (1 - a) * rgb + a * np.array([0.07, 0.10, 0.14])
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def drops(args):
    dem, tf = load_dem()
    pacific, salton = water_bodies(dem)
    tree = river_tree(dem, pacific, salton)
    root, dist = downstream_path(tree, CELL_M)
    desert = drains_to_desert(dem, tf, tree, pacific, salton)
    end = np.maximum(root.ravel(), 0)
    kind = np.where(root.ravel() < 0, 0, np.where(pacific.ravel()[end], PACIFIC, np.where(
        salton.ravel()[end], SALTON, OFF_MAP))).reshape(dem.shape)
    rows, cols = view_window(tf)
    print("  view draining off the grid: "
          f"{(kind[rows, cols] == OFF_MAP).mean():.1%}, colored by the side it leaves on")

    # Two neighbouring cells on the crest near Mount Laguna that drain opposite ways
    c0, r0 = ~tf * Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True).transform(*LAGUNA_CREST[::-1])
    split = (kind[:, :-1] == PACIFIC) & (kind[:, 1:] == SALTON)
    r, c = np.nonzero(split)
    k = np.hypot(r - r0, c - c0).argmin()
    w = dem.shape[1]
    routes = []
    for cell in (r[k] * w + c[k], r[k] * w + c[k] + 1):
        km = dist.ravel()[cell] / 1000
        path = []
        while cell >= 0:
            path.append(cell)
            cell = tree.parent[cell]
        path = np.array(path)
        xy = np.column_stack(tf * (path % w + 0.5, path // w + 0.5))
        routes.append((km, ndimage.gaussian_filter1d(xy, 1.6, axis=0, mode="nearest")))
    print(f"  drops: {routes[0][0]:.0f} km to the Pacific, {routes[1][0]:.0f} km to the Salton Sea; "
          f"crest at {dem[r[k], c[k]]:.0f} m")

    window = (rows, cols)
    vtf = tf * Affine.translation(cols.start, rows.start)
    sea = pacific | salton
    surface = np.where(pacific, 0, dem)[window]
    layers = {"sea": sea[window].astype(np.float32)}
    args.height = round(args.width * surface.shape[0] / surface.shape[1])
    render = args.output_dir / "drops_render.png"
    if args.compose_only:
        ground = MapImage.load(render.with_suffix(".map.json"))
    else:
        terrain = terrain_from_grid(surface, vtf, UTM_CRS, relief_colors, layers,
                                    target_vertices=args.target_vertices, elevation_scale=roads_map.ELEV_SCALE)
        ground = render_map(terrain, render, args.width, args.height, **roads_map.light(args))
    relief = Image.open(render).convert("RGB")
    margin, top, bottom = 200, 520, 460
    poster = Image.new("RGB", (relief.width + 2 * margin, relief.height + top + bottom), INK)
    area = accumulate(tree.flow_direction(), ~sea * (CELL_M ** 2 / 1e6))
    streams = flow_lines(tree, area, args.min_km2, dem)
    far = np.clip(dist.ravel()[streams.cell] / 1000 / FAR_KM, 0, 1)
    colors = np.where(desert.ravel()[streams.cell][:, None], DESERT_CMAP(far)[:, :3], PACIFIC_CMAP(far)[:, :3])
    relief = draw_segments(relief, ground.cells(streams.segments[..., 0], streams.segments[..., 1], tf),
                           line_width(area.ravel()[streams.cell], 4.2) * relief.width / 3200, colors, shade=0.38)
    veil = Image.new("RGBA", relief.size, (0, 0, 0, 0))
    vd = ImageDraw.Draw(veil)
    lines = [[tuple(q) for q in ground.xy(*path.T)] for _, path in routes]
    for width, color in ((13, (*INK, 120)), (6, (255, 255, 250, 235))):
        for line in lines:
            vd.line(line, fill=color, width=width, joint="curve")
    relief.paste(veil, (0, 0), veil)
    poster.paste(relief, (margin, top))
    d = ImageDraw.Draw(poster)

    d.text((margin, 150), "TWO RAINDROPS", font=_font("InterDisplay-Bold.otf", 150), fill=PAPER)
    d.text((margin, 335), "They land side by side on the Laguna crest. One reaches the Pacific. The other never sees the ocean.",
           font=_font("Inter-Light.otf", 54), fill=PAPER)
    bold = _font("Inter-SemiBold.otf", 40)
    start = np.array(lines[0][0]) + (margin, top)
    d.ellipse([start[0] - 13, start[1] - 13, start[0] + 13, start[1] + 13], fill="white", outline=INK, width=4)
    # (share of the way along, offset) that keeps each label clear of its line and the frame
    places = ((0.40, (35, 0), "lm"), (0.26, (0, -60), "lm"))
    for (km, _), line, name, (at, off, anchor) in zip(routes, lines, ("the Pacific", "the Salton Sea"), places):
        x, y = np.array(line[int(at * len(line))]) + (margin, top) + off
        d.text((x, y), f"{km:.0f} km to {name}", font=bold, fill="white", anchor=anchor,
               stroke_width=6, stroke_fill=INK)
    y = top + relief.height + 80
    label = _font("Inter-Regular.otf", 36)
    for text, cmap in (("Water that reaches the Pacific", PACIFIC_CMAP), ("Water that ends in the desert", DESERT_CMAP)):
        ramp = (cmap(np.linspace(0, 1, 700))[None, :, :3] * 255).astype(np.uint8).repeat(34, axis=0)
        poster.paste(Image.fromarray(ramp), (margin, y))
        d.text((margin + 730, y + 17), text, font=label, fill=PAPER, anchor="lm")
        y += 62
    d.text((margin, y), "0", font=label, fill=(165, 170, 176))
    d.text((margin + 700, y), f"{FAR_KM:.0f} km still to go", font=label, fill=(165, 170, 176), anchor="ra")
    d.text((margin, y + 100), "Line weight shows the area gathered. Paths over bare terrain: no dams, pipes, evaporation or soaking in, so most real drops "
           "never finish the trip. Elevation: AWS Terrain Tiles (USGS 3DEP, NASA SRTM). Made with terrain-maker.",
           font=_font("Inter-Regular.otf", 28), fill=(165, 170, 176))
    out = args.output_dir / "san_diego_two_raindrops.png"
    poster.save(out)
    print(f"Map: {out} {poster.size}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("map", choices=("trees", "drops", "basins"))
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_runoff")
    p.add_argument("--width", type=int, default=3600)
    p.add_argument("--min-km2", type=float, default=0.7, help="trees: smallest area that gets a line")
    p.add_argument("--compose-only", action="store_true", help="drops: relabel the last render")
    p.add_argument("--target-vertices", type=float, default=5.5e6)
    p.add_argument("--height-scale", type=float, default=11.0)
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--sun-elevation", type=float, default=32.0)
    p.add_argument("--sun-azimuth", type=float, default=315.0)
    p.add_argument("--sun-intensity", type=float, default=0.2)
    p.add_argument("--sky-strength", type=float, default=0.2)
    args = p.parse_args()
    args.target_vertices = int(args.target_vertices)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    {"trees": trees, "drops": drops, "basins": basins}[args.map](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
