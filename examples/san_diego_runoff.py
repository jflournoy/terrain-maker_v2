#!/usr/bin/env python
"""
Two maps of where San Diego's rain goes.

trees:  every river and every ridgeline, as two branching trees that grow into each other.
        The ridges come from running the same drainage on the terrain upside down.
drops:  flow lines on plain relief, colored by where the water ends up (the Pacific or the
        Salton Sea) and how far it still has to go, with two raindrops that land side by
        side on the crest.

Elevation: AWS Terrain Tiles, zoom 11, on a 60 m grid that reaches past the map so whole
drainage basins are inside it. Runoff is where water would run over bare ground: no dams,
pipes, evaporation or soaking in.

Requires bpy (for drops). Usage:
    python examples/san_diego_runoff.py trees
    python examples/san_diego_runoff.py drops
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.figure import Figure
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio import Affine
from rasterio.warp import Resampling, reproject
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "examples"))

import san_diego_mountain_roads as roads_map  # noqa: E402
from san_diego_drowned_coast import (  # noqa: E402
    ELEV_SCALE, UTM_CRS, WEB_MERC_HALF, _bbox_grid_utm, _font, _image_affine, _lonlat_to_tile,
    _mosaic)
from terrain_maker.terrain.hydrology.drainage_tree import (  # noqa: E402
    downstream_path, drainage_tree, trace_channels, upstream_total)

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
    path = DATA_DIR / f"dem_wide_{CELL_M:.0f}m.tif"
    if not path.exists():
        s, w, n, e = FLOW_BBOX
        x0, y0 = _lonlat_to_tile(w, n, 11)
        x1, y1 = _lonlat_to_tile(e, s, 11)
        mosaic = _mosaic(11, x0, y0, x1, y1).astype(np.float32)
        tile = 2 * WEB_MERC_HALF / 2 ** 11
        src = Affine(tile / 256, 0, -WEB_MERC_HALF + x0 * tile, 0, -tile / 256, WEB_MERC_HALF - y0 * tile)
        tf, shape = _bbox_grid_utm(FLOW_BBOX, CELL_M)
        dem = np.zeros(shape, np.float32)
        reproject(mosaic, dem, src_transform=src, src_crs="EPSG:3857", dst_transform=tf,
                  dst_crs=UTM_CRS, resampling=Resampling.average)
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1], count=1,
                           dtype="float32", crs=UTM_CRS, transform=tf, compress="deflate") as dst:
            dst.write(dem, 1)
    with rasterio.open(path) as ds:
        return ds.read(1), ds.transform


def largest(mask, rows=slice(None), cols=slice(None)):
    """The connected part of mask with the most cells in the given window."""
    label, _ = ndimage.label(mask)
    count = np.bincount(label[rows, cols].ravel(), minlength=2)
    count[0] = 0
    if count.max() == 0:
        raise RuntimeError("Expected water here and found none")
    return label == count.argmax()


def water_bodies(dem):
    """Pacific and Salton Sea masks. The tiles' surf zone is speckled, so specks join the sea."""
    pacific = largest(dem <= 1.0, cols=slice(0, 1))
    salton = largest(dem < -68.0)
    land = ~(pacific | salton)
    label, _ = ndimage.label(land)
    size = np.bincount(label.ravel())
    pacific |= land & (size[label] < 3000)
    return pacific, salton


def edges(shape):
    m = np.zeros(shape, bool)
    m[[0, -1]] = True
    m[:, [0, -1]] = True
    return m


def river_tree(dem, pacific, salton):
    land = ~(pacific | salton)
    shore = (pacific | salton) & ndimage.binary_dilation(land, np.ones((3, 3)))
    return drainage_tree(dem, shore | (edges(dem.shape) & land), land | shore)


def view_window(tf):
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    s, w, n, e = VIEW_BBOX
    c, r = ~tf * to_utm.transform(np.array([w, e, w, e]), np.array([n, n, s, s]))
    return slice(int(np.ceil(r[:2].max())), int(r[2:].min())), slice(int(np.ceil(c[[0, 2]].max())), int(c[[1, 3]].min()))


def tree_strokes(tree, area_km2, dem, shade, min_km2, max_pt):
    """Smoothed line segments, their widths, the light on each, and the cell each leaves from."""
    w = tree.shape[1]
    rough = ndimage.maximum_filter(dem, 9) - ndimage.minimum_filter(dem, 9)
    # On flats, D8 paths run in straight parallel lines that mean nothing; ask more of them
    need = np.where(rough > 25, min_km2, np.where(rough > 10, 4 * min_km2, 20 * min_km2)).ravel()
    flat = area_km2.ravel()
    seg, width, light, cell = [], [], [], []
    for line in trace_channels(tree, area_km2, min_km2, 6):
        keep = flat[line] >= need[line]
        if not keep[1:].any():
            continue
        line = line[: len(line) - keep[::-1].argmax()]
        if len(line) < 5:
            continue
        xy = np.column_stack(np.divmod(line, w)[::-1]).astype(float)
        smooth = ndimage.gaussian_filter1d(xy, 1.6, axis=0, mode="nearest")
        smooth[0] = xy[0]
        seg.append(np.stack([smooth[:-1], smooth[1:]], axis=1))
        width.append(flat[line[1:]])
        cell.append(line[1:])
        light.append(ndimage.gaussian_filter1d(shade.ravel()[line], 10, mode="nearest")[1:])
    width = np.concatenate(width)
    cell = np.concatenate(cell)
    width = 0.22 + max_pt * np.clip(width / 6000, 0, 1) ** 0.36
    return np.concatenate(seg), width, np.concatenate(light), cell


def trees(args):
    dem, tf = load_dem()
    pacific, salton = water_bodies(dem)
    land = ~(pacific | salton)
    km2 = land * (CELL_M ** 2 / 1e6)
    rivers = river_tree(dem, pacific, salton)
    river_area = upstream_total(rivers, km2)
    summit = np.zeros(dem.shape, bool)
    summit[np.unravel_index(np.where(land, dem, -np.inf).argmax(), dem.shape)] = True
    ridges = drainage_tree(-dem, summit, land)
    ridge_area = upstream_total(ridges, km2)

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
        seg, width, light, _ = tree_strokes(tree, area, dem, hill, args.min_km2, 5.0)
        rgb = np.array([int(color[k:k + 2], 16) for k in (1, 3, 5)]) / 255
        # The hillshade falls on the lines too, so both trees keep the shape of the land
        rgb = np.clip(rgb * (0.55 + 0.6 * light[:, None]), 0, 1)
        big = np.argsort(width, kind="stable")
        ax.add_collection(LineCollection(seg[big], linewidths=width[big] * scale * 1.5, colors=rgb[big],
                                         capstyle="round"))
        print(f"  {len(seg):,} segments")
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


def draw_flow(relief, strokes, dist_km, desert, cell_px, line_scale):
    """Draw the flow lines over the relief, dimmed a little where the relief is in shade."""
    seg, width, _, cell = strokes
    t = np.clip(dist_km.ravel()[cell] / FAR_KM, 0, 1)
    rgb = np.where(desert.ravel()[cell][:, None], DESERT_CMAP(t)[:, :3], PACIFIC_CMAP(t)[:, :3])
    xy = cell_px(seg.reshape(-1, 2)).reshape(seg.shape)
    lum = ndimage.gaussian_filter(np.asarray(relief.convert("L")) / 255.0, 3)
    mid = xy.mean(axis=1)
    inside = ((mid >= 0) & (mid < np.array(relief.size) - 1)).all(axis=1)
    xy, width, rgb, mid = xy[inside], width[inside], rgb[inside], mid[inside].astype(int)
    light = np.clip(lum[mid[:, 1], mid[:, 0]] / np.median(lum[lum > 0.2]), 0, 1.2)
    rgb = np.clip(rgb * (0.62 + 0.38 * light[:, None]), 0, 1)
    fig = Figure(figsize=(relief.width / 200, relief.height / 200), dpi=200)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    big = np.argsort(width, kind="stable")
    ax.add_collection(LineCollection(xy[big], linewidths=width[big] * line_scale, colors=rgb[big],
                                     capstyle="round"))
    ax.set_xlim(0, relief.width)
    ax.set_ylim(relief.height, 0)
    ax.axis("off")
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    over = Image.fromarray(np.asarray(canvas.buffer_rgba())).resize(relief.size)
    return Image.alpha_composite(relief.convert("RGBA"), over).convert("RGB")


def drops(args):
    dem, tf = load_dem()
    pacific, salton = water_bodies(dem)
    tree = river_tree(dem, pacific, salton)
    root, dist = downstream_path(tree, CELL_M)
    end = np.maximum(root, 0)
    kind = np.where(pacific.ravel()[end], PACIFIC, np.where(salton.ravel()[end], SALTON, OFF_MAP))
    kind[root < 0] = 0
    rows, cols = view_window(tf)
    # Off the grid's edge: decided by which side of the crest the outlet is on
    print("  view draining off the grid: "
          f"{(kind[rows, cols] == OFF_MAP).mean():.1%}, colored by the side it leaves on")
    lon = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True).transform(
        *(tf * (end % dem.shape[1], end // dem.shape[1])))[0]
    desert = (kind == SALTON) | ((kind == OFF_MAP) & (lon > -116.7))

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
    if not args.compose_only:
        roads_map.render(surface, layers, vtf, args, relief_colors, VIEW_BBOX, "drops_render.png")
    relief = Image.open(args.output_dir / "drops_render.png").convert("RGB")
    geo_px, px_per_m = _image_affine(json.loads((args.output_dir / "anchors.json").read_text()))
    to_geo = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True)
    margin, top, bottom = 200, 520, 460
    poster = Image.new("RGB", (relief.width + 2 * margin, relief.height + top + bottom), INK)
    area = upstream_total(tree, ~sea * (CELL_M ** 2 / 1e6))
    strokes = tree_strokes(tree, area, dem, np.ones_like(dem), args.min_km2, 4.2)
    # Grid (col, row) -> render pixels, both maps being affine
    grid = np.array([[0, 0], [dem.shape[1], 0], [0, dem.shape[0]]], float)
    lon_lat = [to_geo.transform(*(tf * tuple(g + 0.5))) for g in grid]
    px = np.array([geo_px(la, lo) for lo, la in lon_lat])
    M = np.linalg.solve(np.column_stack([grid, np.ones(3)]), px)
    relief = draw_flow(relief, strokes, dist / 1000, desert, lambda g: g @ M[:2] + M[2],
                       1.5 * relief.width / 3200)
    veil = Image.new("RGBA", relief.size, (0, 0, 0, 0))
    vd = ImageDraw.Draw(veil)
    lines = []
    for _, path in routes:
        lon_lat = np.column_stack(to_geo.transform(path[:, 0], path[:, 1]))
        lines.append([tuple(geo_px(la, lo)) for lo, la in lon_lat])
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
    p.add_argument("map", choices=("trees", "drops"))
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
    (trees if args.map == "trees" else drops)(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
