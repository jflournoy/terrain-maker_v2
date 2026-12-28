#!/usr/bin/env python
"""
The Drowned Coast: San Diego 20,000 years ago, when the sea stood about 130 m lower.

So much water was locked in ice that the shore lay kilometres to the west, on what is now the
continental shelf. All the land of that time, then dry or still dry, is colored by height on one
ramp, against the sea of that time. The white line is today's coast, and faint lines are the coast at
a few times in between; light blue is where a sea 25 m higher, as warm times have had, would reach on
today's land. Below, the line of time goes back 3.3 million years, to the last time the air
held as much carbon dioxide as now, with carbon dioxide and the sea drawn over it.

The ages are approximate: the sea-level curve is global, and local uplift, sediment and the rebound of
the crust are left out. Sources are in seafloor.py and climate.py.

    python examples/posters/drowned_coast.py
    python examples/posters/drowned_coast.py --width 1200 --samples 8 --target-vertices 1000000
    python examples/posters/drowned_coast.py --compose-only
"""

import io

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from PIL import Image, ImageDraw
from scipy import ndimage

from climate import CO2_NOW, ICE_AGE_SEA_M, PLIOCENE, long_co2, long_sea_level, sea_level
from poster_style import (
    FONT_DIR, HAIRLINE, ICE_AGE, INK, PAPER, TODAY, Page, poster_parser, rocks_of, save_print, since)
from region import SAN_DIEGO, Grid, utm
from seafloor import BBOX, seafloor
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask
from terrain_maker.terrain.map_render import OverheadImage, cut_out, render_overhead, terrain_from_grid

PRINT, CHARTS = (20, 30), 3.55      # inches: the print, and the height kept for the charts
EVIDENCE = "#1f5c9e"
EXAGGERATION = 4.77
SOURCES = ("Pale curve: a model. Blue block: range of the evidence (IPCC). USGS CoNED, NOAA, Terrain Tiles; "
           "Lambeck 2014, Spratt 2016, Rohling 2021; Bereiter 2015, Berends 2021.")
CREDIT = "White line: today's coast. Light blue: a sea 25 m higher, as 3 million years ago, on today's land. " + SOURCES

# One ramp for all the land, dark copper to pale stone. Today's sea level is at SHORE on it
LAND = LinearSegmentedColormap.from_list("land", [
    (0.00, (0.55, 0.27, 0.12)),    # copper: the ice-age shore
    (0.36, (0.90, 0.62, 0.27)),    # amber: today's sea level
    (0.46, (0.82, 0.72, 0.48)),    # coastal mesas
    (0.72, (0.87, 0.81, 0.65)),    # foothills
    (1.00, (0.89, 0.86, 0.80))])   # granite peaks
SHORE, LAND_TOP_M = 0.36, 1600.0
SEA = LinearSegmentedColormap.from_list("sea", [(0.05, 0.12, 0.24), (0.16, 0.34, 0.52)])
SEA_FLOOR_M = -1000.0              # where the sea is darkest
WARM_SEA, WARM_SHORE = (0.30, 0.56, 0.82), (0.12, 0.36, 0.62)
COASTS_KA = (16.0, 14.0, 12.0, 10.0, 8.0)

CHALK, NIGHT, HALO = (247, 243, 235), (38, 40, 52), (12, 14, 20)
LETTERING = {                      # kind: size in thousandths of the width, weight, italic, color
    "city": (17, 500, False, NIGHT),
    "drowned city": (17, 500, False, CHALK),
    "peak": (13.5, 500, False, NIGHT),
    "feature": (13.5, 500, False, CHALK),
    "water": (13.5, 500, True, CHALK),
    "sea": (14.5, 500, True, (200, 214, 232))}
# Name, latitude, longitude, kind, and where the name stands if it would hide the place itself
PLACES = [
    ("Oceanside", 33.196, -117.380, "city", None),
    ("Carlsbad", 33.158, -117.350, "city", None),
    ("Escondido", 33.119, -117.086, "city", None),
    ("Del Mar", 32.959, -117.265, "city", None),
    ("La Jolla", 32.842, -117.274, "city", None),
    ("San Diego", 32.716, -117.150, "city", None),
    ("Tijuana", 32.515, -117.030, "city", None),
    ("Point Loma", 32.700, -117.243, "feature", (32.705, -117.335)),
    ("San Diego Bay", 32.660, -117.140, "water", None),
    ("Mission Bay", 32.785, -117.228, "water", (32.792, -117.325)),
    ("La Jolla Canyon", 32.872, -117.278, "sea", (32.905, -117.385)),
    ("Coronado Bank", 32.563, -117.353, "sea", (32.590, -117.470)),
    ("Islas Coronado", 32.418, -117.252, "sea", (32.440, -117.370)),
    ("Mt. Woodson", 33.009, -116.971, "peak", None)]


def main():
    args = poster_parser(__doc__, __file__, width=5200, samples=64, target_vertices=11_000_000).parse_args()
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args)
    page = compose(path, "The Drowned Coast", (TODAY - ICE_AGE, TODAY), f"{ICE_AGE:,} years ago")
    save_print(page.finish(CREDIT), args.output_dir / "drowned_coast.png")


def render(path, args):
    floor, tf, crs = seafloor()
    # The mesh is the world of the ice age: its sea lies flat, and hides the deeper floor
    layers = {"floor": floor, **dots(PLACES, Grid(tf, floor.shape))}
    render_coast(path, args, terrain_from_grid(np.maximum(floor, ICE_AGE_SEA_M), tf, crs, dotted(with_coasts), layers,
                                               target_vertices=args.target_vertices))


def render_coast(path, args, terrain):
    render_overhead(terrain, path, args.width, exaggeration=EXAGGERATION, samples=args.samples, sun_elevation=22,
                    sun_azimuth=300, sun_intensity=0.2, sky_strength=0.2)


def dots(places, grid):
    """How much of each cell the dots of the places cover, with and without their dark rims."""
    inch = grid.shape[1] * grid.cell / (PRINT[0] - 2 * Page.MARGIN)
    spots = [np.repeat([utm(lat, lon)], 2, axis=0) for _, lat, lon, kind, stand in places if has_dot(kind, stand)]
    return {"rims": grid.lines(spots, .125 * inch), "dots": grid.lines(spots, .080 * inch)}


def has_dot(kind, stand):
    return bool(stand) or "city" in kind


def dotted(colors):
    """A map's colors with the dots over them."""
    def with_dots(*layers):
        *layers, rims, dots = layers
        rgb = paint(colors(*layers) / 255, rims, np.array(HALO) / 255)
        return (255 * paint(rgb, dots, (1, 1, 1))).astype(np.uint8)

    return with_dots


# Color --------------------------------------------------------------------------------------------


def land_rgb(z):
    """Color of dry land at heights in metres, from the ice-age shore up, without a step at today's."""
    shelf = SHORE * np.clip(1 - z / ICE_AGE_SEA_M, 0, 1)
    hills = SHORE + (1 - SHORE) * np.clip(z / LAND_TOP_M, 0, 1) ** 0.6
    return LAND(np.where(z < 0, shelf, hills))[..., :3]


def ground_rgb(z, floor):
    """Land and ice-age sea as float RGB, with no coastline drawn. z is the mesh, floor today's true seafloor."""
    dry, drowned, sea = parts(floor)
    rgb = land_rgb(np.where(dry, z, floor).astype(float))
    depth = np.clip((floor - SEA_FLOOR_M) / (ICE_AGE_SEA_M - SEA_FLOOR_M), 0, 1) ** 1.5
    rgb[sea] = SEA(depth[sea])[:, :3]
    return rgb


def parts(floor):
    """Masks of the land that is dry today, the land the sea has drowned, and the sea of the ice age."""
    # The mesh's grid runs from south to north, and no open water enters it from the east
    ocean = detect_ocean_mask(floor, np.nextafter(0, -1), borders=("top", "bottom", "left"))
    drowned = ocean & (floor >= ICE_AGE_SEA_M)
    return ~ocean, drowned, ocean & ~drowned


def with_coasts(z, floor):
    """The ground, with the coasts of the past and today's over it."""
    rgb = ground_rgb(z, floor)
    dry, drowned, sea = parts(floor)
    k = max(1, round(floor.shape[0] / 2000))      # lines keep their share of the map on finer grids

    def widen(mask, cells):
        return ndimage.binary_dilation(mask, iterations=cells) if cells else mask

    for ka in COASTS_KA:
        rgb = paint(rgb, widen(crossing(floor, sea_level(ka)) & drowned, k - 1) & drowned, (0, 0, 0), 0.18)
    rgb = paint(rgb, widen(sea, k) & drowned, (0.99, 0.93, 0.78), 0.6)
    higher = ~detect_ocean_mask(floor, PLIOCENE["high"], borders=("top", "bottom", "left"))
    rgb = paint(rgb, dry & ~higher, WARM_SEA, 0.72)
    rgb = paint(rgb, widen(higher, 2 * k) & ~higher & dry, WARM_SHORE, 0.8)
    coast = widen(~dry, 3 * k) & dry
    rgb = paint(rgb, widen(coast, k) & ~coast, (0.08, 0.07, 0.06), 0.35)
    rgb = paint(rgb, coast, (1, 1, 1), 0.6)
    return (255 * np.clip(rgb, 0, 1)).astype(np.uint8)


def crossing(z, level):
    """Mask of the cells whose neighbor below or to the right is on the other side of a level."""
    above, edge = z >= level, np.zeros(z.shape, bool)
    edge[:-1] |= above[:-1] != above[1:]
    edge[:, :-1] |= above[:, :-1] != above[:, 1:]
    return edge


# Page ---------------------------------------------------------------------------------------------


def compose(path, title, when, words, places=PLACES):
    """The page of a render of the coast, with its charts, still without its credit."""
    picture, corner = cut_out(Image.open(path), threshold=45)      # the sea is dark
    ground = OverheadImage.load(path.with_suffix(".overhead.npz"))
    page = Page(PRINT, picture, title, SAN_DIEGO, when, words, below=CHARTS, corner=corner, rocks=rocks_of(BBOX))
    label_places(page, ground, places)
    scale_bar(page, ground)
    px = page.px
    drawn = charts(px(1000) - 2 * page.margin, page.inch(CHARTS - 0.45), px(1000) / 1000)
    top = page.bottom + page.inch(0.3)
    page.image.paste(drawn, (page.margin, top))
    # The curves start late, which leaves room for the key to the rock
    page.draw.text((page.margin, top + page.inch(0.3)), "Land by the age of its rock (USGS)", font=page.type(0.25),
                   fill=INK, anchor="ls")
    page.rock_key(page.margin, top + page.inch(0.68), 0.22, down=0.34)
    return page


def label_places(page, ground, places):
    pen, px = page.draw, page.px
    leaders, words = [], []
    for name, lat, lon, kind, stand in places:
        size, weight, italic, color = LETTERING[kind]
        face = page.font(size, weight, italic)
        place = at = ground.lonlat(lon, lat) + page.origin
        anchor = "mm"
        if stand:
            at = ground.lonlat(stand[1], stand[0]) + page.origin
            leaders.append([*edge_toward(pen.textbbox(tuple(at), name, font=face, anchor="mm"), at, place, px(3)), *place])
        elif "city" in kind:
            at, anchor = place + (px(6), 0), "lm"
        words.append((tuple(at), name, face, color, anchor))
    veil = Image.new("RGBA", page.image.size)
    for color, width in (((*HALO, 70), 2.2), ((*CHALK, 140), 1.1)):
        for line in leaders:
            ImageDraw.Draw(veil).line(line, fill=color, width=px(width))
    page.image.paste(veil, mask=veil)
    for at, name, face, color, anchor in words:
        pen.text(at, name, font=face, fill=color, anchor=anchor, stroke_width=px(0.8),
                 stroke_fill=(250, 238, 208) if color == NIGHT else HALO)


def edge_toward(box, middle, target, pad):
    """The point where a line from the middle of a text box to a target leaves the box."""
    half = np.array([box[2] - box[0], box[3] - box[1]]) / 2 + pad
    step = target - middle
    return middle + step * min(1, (half / np.maximum(np.abs(step), 1e-6)).min())


def scale_bar(page, ground, km=10):
    pen, px = page.draw, page.px
    x, y, long = page.left + px(16), page.bottom - px(18), 1000 * km * ground.px_per_unit
    pen.rectangle([x, y, x + long, y + px(3)], fill=CHALK)
    pen.text((x + long / 2, y - px(4)), f"{km} km", font=page.font(11.5, 500), fill=CHALK, anchor="mb")


def charts(width, height, unit):
    """Carbon dioxide and the sea, drawn over the line of time and to its scale."""
    paper, line, ink = ("#%02x%02x%02x" % color for color in (PAPER, HAIRLINE, INK))
    dpi = 72 * unit      # so that a point is a thousandth of the page's width
    font_manager.fontManager.addfont(FONT_DIR / "EBGaramond.ttf")
    with rc_context({"font.family": "EB Garamond"}):
        fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=paper)
        for foot, tall, name, draw in ((0.60, 0.31, "Carbon dioxide", chart_co2), (0.0, 0.48, "Sea level", chart_sea)):
            ax = fig.add_axes([0, foot, 1, tall], facecolor=paper)
            ax.spines[:].set_visible(False)
            draw(ax, ink, line)
            ax.set(xlim=(0, 1), xticks=[], yticks=[])
            ax.text(start() - 0.012, 0.6, name, transform=ax.transAxes, fontsize=13, color=ink, ha="right", va="center")
        out = io.BytesIO()
        fig.savefig(out, facecolor=paper)
    return Image.open(out).convert("RGB")


def along(ka):
    """Where a time stands on the line of time, from 0 at its start to 1 today."""
    return 1 - since(TODAY - 1000 * np.asarray(ka, dtype=float))


def start():
    """Where the longer of the two records starts on the line of time."""
    return along(long_sea_level()[0].max())


def pliocene(ax, low, high, words):
    """What the evidence says of the last time the air was like today's, beside the curve."""
    ax.fill_between(along([3300, 3000]), low, high, color=EVIDENCE, alpha=0.4, lw=0)
    ax.text(along(3000) + 0.007, (low + high) / 2, words, fontsize=10, color=EVIDENCE, va="center")


def chart_co2(ax, ink, line):
    now = CO2_NOW["ppm"]
    measured, modeled = long_co2(TODAY)
    ax.axhline(now, start(), color=line, lw=0.6, zorder=0)
    ax.plot(along(modeled[0]), modeled[1], color=ink, lw=0.8, alpha=0.45)
    ax.plot(along(measured[0]), measured[1], color=ink, lw=1.2)
    ax.text(1, now + 8, f"{now} ppm", ha="right", va="bottom", color=ink, fontsize=11)
    pliocene(ax, PLIOCENE["ppm_low"], PLIOCENE["ppm_high"], f"{PLIOCENE['ppm_low']}–{PLIOCENE['ppm_high']} ppm")
    ax.set_ylim(150, 450)


def chart_sea(ax, ink, line):
    """The curve is filled with the map's own colors: each depth drowned when the curve rose past it."""
    bottom, top = -142, 42
    ka, level = long_sea_level()
    x = along(ka)
    colors = ax.imshow(land_rgb(np.linspace(bottom, top, 400))[:, None], aspect="auto", extent=(0, 1, bottom, top),
                       origin="lower", interpolation="bilinear")
    under = Polygon(np.column_stack([np.r_[x, x[-1], x[0]], np.r_[level, bottom, bottom]]), closed=True,
                    transform=ax.transData, facecolor="none", edgecolor="none")
    ax.add_patch(under)
    colors.set_clip_path(under)
    ax.axhline(0, start(), color=line, lw=0.6, zorder=0)
    ax.plot(x, level, color=ink, lw=0.9)
    ax.text(along(27), -24, f"−{-ICE_AGE_SEA_M:.0f} m", ha="center", va="center", color=ink, fontsize=11)
    ax.text(1, 4, "today", ha="right", va="bottom", color=ink, fontsize=11)
    pliocene(ax, PLIOCENE["low"], PLIOCENE["high"], f"{PLIOCENE['low']:.0f}–{PLIOCENE['high']:.0f} m higher")
    ax.set_ylim(bottom, top)


if __name__ == "__main__":
    main()
