"""Ecoregions: the white lines are where scientists drew them, the colors are what clustering finds on its own.

The lines are EPA's Levels III and IV. The colors are the groups of kinds_of_place.py. Groups of one family share
a stretch of one color scale, all from the viridis family, and lie evenly along it.

    python examples/posters/ecoregions.py                      # San Diego to Menifee and the Salton Sea, 20 x 24
    python examples/posters/ecoregions.py --state 1            # all of California, 24 x 20
"""

import json

import cv2
import geopandas as gpd
import numpy as np
import rasterio
import seaborn  # noqa: F401  (gives matplotlib mako, rocket and crest)
import shapely
from matplotlib import colormaps
from PIL import Image, ImageDraw
from rasterio.features import rasterize
from scipy import ndimage

from kinds_of_place import CRS, EPA, FACTS, FOLDER, KEPT, SHEET, climate, fetched
from poster_style import INK, MUTED, PAPER, poster_parser
from terrain_maker.terrain.map_render import render_map, terrain_from_grid

SAMPLE = np.linspace(0, 1, 120)
STRAYS = .2                                                   # percent of the dots cut on each side
CASING = (30, 28, 36)
FINE_INCHES, BROAD_INCHES = (.0195, .0095), (.044, .028)      # widths of the dark edge and of the white line
FINE_OPACITY, BROAD_OPACITY = (.30, .88), (.42, .96)


def main():
    import ecoregions_california
    import ecoregions_san_diego

    parser = poster_parser(__doc__, __file__, width=5600, samples=48, state=0)
    args = parser.parse_args()
    (ecoregions_california if args.state else ecoregions_san_diego).make(args)


def facts(area):
    """What is known about the groups in "california" or "san_diego"; see kinds_of_place.py."""
    return json.loads(FACTS.read_text())[area]


def kept_groups():
    """The group of every square kilometre, -1 where there is none, and its rasterio transform."""
    with rasterio.open(KEPT) as source:
        groups = source.read(1).astype(int)
        return np.where(groups == source.nodata, -1, groups), source.transform


def likeness(area):
    """Where UMAP puts the square kilometres of "california" or "san_diego", and which of kept_groups() they are."""
    with np.load(SHEET) as kept:
        if area == "san_diego":
            return kept["san_diego"].astype(float), kept["san_diego_squares"]
        return kept["places"].astype(float), np.arange(len(kept["places"]))


def shades(families, scales):
    """{group: RGB}. families has the groups in the order of their shade, scales the (colormap, from, to) of each."""
    colors = {}
    for family, groups in families.items():
        name, start, end = scales[family]
        colors.update(zip(groups, colormaps[name](np.linspace(start, end, len(groups)))[:, :3]))
    return colors


# The map -----------------------------------------------------------------------------------------


def region_names(level):
    """{code: name} of the ecoregions of Level 3 or 4."""
    shapes = gpd.read_file(next(fetched(EPA).glob("*.shp")), ignore_geometry=True)
    return dict(zip(shapes[f"US_L{level}CODE"], shapes[f"US_L{level}NAME"]))


def ecoregions(grid, crs):
    """Number of the Level IV ecoregion in each cell, 0 where there is none, and the codes 1, 2, ... stand for."""
    shapes = gpd.read_file(next(fetched(EPA).glob("*.shp"))).to_crs(crs)
    codes = sorted(shapes.US_L4CODE.unique())
    numbers = shapes.US_L4CODE.map(codes.index) + 1
    return rasterize(zip(shapes.geometry, numbers), out_shape=grid.shape, transform=grid.tf, dtype="int32"), codes


def borders():
    """The lines between Level IV ecoregions, and between Level III ones, in CRS; not the edge of the state."""
    path = FOLDER / "borders.parquet"
    if not path.exists():
        shapes = gpd.read_file(next(fetched(EPA).glob("*.shp"))).to_crs(CRS)
        shapes["geometry"] = shapely.make_valid(shapes.geometry.values)
        broad = shapes.dissolve("US_L3CODE").geometry.buffer(0).boundary.union_all()
        edge = shapes.geometry.union_all().boundary.buffer(400)
        fine = shapes.geometry.boundary.union_all().difference(shapely.union(broad.buffer(150), edge))
        gpd.GeoDataFrame(geometry=[fine, broad.difference(edge)], crs=CRS).to_parquet(path)
    return list(gpd.read_parquet(path).geometry)


def draw_borders(image, lines, to_pixels, ppi):
    """The image with fine and broad white lines, each on a soft dark edge; to_pixels turns CRS points into pixels."""
    for shape, widths, opacities in zip(lines, (FINE_INCHES, BROAD_INCHES), (FINE_OPACITY, BROAD_OPACITY)):
        for inches, opacity, color in zip(widths, opacities, (CASING, (255, 255, 255))):
            image = _draw(image, shape, inches * ppi, opacity, color, to_pixels)
    return image


def _draw(image, shape, width, opacity, color, to_pixels):
    paths = []
    for line in shapely.get_parts(shapely.line_merge(shapely.simplify(shape, 60))):
        points = shapely.get_coordinates(line)
        for _ in range(2):                                  # cut the corners, twice
            a, b = points[:-1], points[1:]
            cut = np.stack([.75 * a + .25 * b, .25 * a + .75 * b], axis=1).reshape(-1, 2)
            points = np.vstack([points[:1], cut, points[-1:]])
        paths.append(np.round(to_pixels(points) * 2 * 16).astype(np.int32).reshape(-1, 1, 2))
    cover = np.zeros((image.height * 2, image.width * 2), np.uint8)
    cv2.polylines(cover, paths, False, 255, max(1, round(width * 2)), cv2.LINE_AA, 4)
    cover = Image.fromarray(cover).resize(image.size, Image.BOX).point(lambda v: int(v * opacity))
    return Image.composite(Image.new("RGB", image.size, color), image, cover)


def soft_majority(masks, shape):
    """The place in a list of the mask that is strongest in each cell; masks yields (rows and columns, strength)."""
    best, found = np.zeros(shape, np.float32), np.zeros(shape, np.uint8)
    for number, (at, strength) in enumerate(masks):
        wins = strength > best[at]
        best[at][wins] = strength[wins]
        found[at][wins] = number
    empty = best == 0
    if empty.any():
        found = found[tuple(ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True))]
    return found


def render(path, heights, tf, crs, rgb, width, samples, **light):
    layers = {band: rgb[..., i].astype(np.float32) for i, band in enumerate(("red", "green", "blue"))}
    terrain = terrain_from_grid(heights.astype(np.float32), tf, crs, _colors, layers,
                                target_vertices=int(1.05 * heights.size))
    render_map(terrain, path, width, round(width * heights.shape[0] / heights.shape[1]), samples=samples,
               sun_azimuth=315, **light)


def _colors(z, red, green, blue):
    return (255 * np.clip(np.stack([red, green, blue], axis=-1), 0, 1)).astype(np.uint8)


def rain_and_august(grid, crs):
    """Inches of rain a year, and the highs of August in Fahrenheit."""
    layers = climate(grid, crs)
    return layers["ppt"] / 25.4, layers["tmax_aug"] * 1.8 + 32


# The page ----------------------------------------------------------------------------------------


def pale(color, strength=.42):
    """A color let down with paper."""
    return tuple(int(p * (1 - strength) + c * strength) for p, c in zip(PAPER, color))


def ink(share, shares):
    """Black for the most important of the shares, gray for the least."""
    t = (share - min(shares)) / (max(shares) - min(shares))
    return tuple(round(gray * (1 - t)) for gray in (178, 180, 188))


def to_rgb(color):
    return tuple(int(255 * value) for value in color)


def line_sample(page, x, y, long, broad):
    """A wavy piece of one of the two kinds of line, on paper."""
    wave = [(x + long * t, y + page.inch(.045) * np.sin(t * 7 + (not broad))) for t in SAMPLE]
    widths = ((.075, (140, 140, 148)), (.046, (255, 255, 255))) if broad else (
        (.035, (150, 150, 156)), (.0145, (255, 255, 255)))
    for wide, color in widths:
        page.draw.line(wave, fill=color, width=page.inch(wide), joint="curve")


def number(page, x, y, words):
    """A number on the map, dark with a pale edge."""
    page.draw.text((x, y), words, font=page.type(.22, 500), fill=(25, 24, 34), anchor="mm",
                   stroke_width=max(1, page.inch(.024)), stroke_fill=(250, 248, 240))


def smooth_canvas(size, scale=4):
    """A sheet of paper to draw on at several times the size, and the pen for it."""
    image = Image.new("RGB", (round(size[0]) * scale, round(size[1]) * scale), PAPER)
    return image, ImageDraw.Draw(image)


def lay(page, canvas, at, scale=4):
    page.image.paste(canvas.resize((canvas.width // scale, canvas.height // scale), Image.LANCZOS),
                     (round(at[0]), round(at[1])))


def draw_likeness(page, x, y, size, places, colors, dot):
    """The squares as dots, like ones together, in a box of size inches; dot is their width. A few strays are cut."""
    low, high = np.percentile(places, [STRAYS, 100 - STRAYS], axis=0)
    inside = ((places >= low) & (places <= high)).all(axis=1)
    order = np.random.default_rng(0).permutation(np.nonzero(inside)[0])          # so that no color lies on top
    scale, side = 2, page.inch(size)
    fit = (side - 2 * page.inch(dot)) * scale / (high - low).max()
    at = (places - (low + high) / 2) * fit * (1, -1) + side * scale / 2
    at, radius = np.round(at * 16).astype(int).tolist(), round(page.inch(dot * 10) / 10 * scale * 8)
    canvas, inks = np.full((side * scale, side * scale, 3), PAPER, np.uint8), (255 * colors).astype(int).tolist()
    for i in order:
        cv2.circle(canvas, at[i], radius, inks[i], -1, cv2.LINE_AA, 4)
    lay(page, Image.fromarray(canvas), (x, y), scale)


def heading(page, x, y, words, size=.28):
    page.draw.multiline_text((x, y), words, font=page.type(size, 450, True), fill=INK, anchor="la",
                             spacing=-page.inch(.03))


def note(page, x, y, words, size=.18, anchor="lt", color=MUTED, **options):
    page.draw.multiline_text((x, y), words, font=page.type(size), fill=color, anchor=anchor, **options)


if __name__ == "__main__":
    main()
