"""Ecoregions of all of California: every one of the 186 kinds of place is a row in a table."""

import numpy as np
from PIL import Image
from rasterio.transform import Affine
from rasterio.warp import Resampling
from scipy import ndimage

from ecoregions import (borders, draw_likeness, ecoregions, facts, heading, ink, kept_groups, lay,
                        lay_borders, likeness, line_sample, note, number, pale, render, shades, smooth_canvas,
                        soft_majority, to_rgb)
from kinds_of_place import BBOX, CRS, FOLDER, GRID
from poster_style import INK, PAPER, Page, rocks_of, save_print
from region import TILE_CACHE, Grid
from terrain_maker.terrain.elevation_tiles import tile_dem
from terrain_maker.terrain.map_render import OverheadImage, cut_out

INCHES, FOOT = (20, 24), .2          # FOOT is the room under the map
TALL, WIDE = INCHES[1] - Page.FLOOR - FOOT - Page.TITLE_BASE - Page.GAP, INCHES[0] - 2 * Page.MARGIN     # of the map
SPLIT, SMOOTH, EDGE = 4, 2.2, 8      # cells of the map in a kilometre; blur of the groups; cells around the state
EXAGGERATION, DISTANCE = 10.0, .25      # DISTANCE in lengths of the state: near, so that the ranges lean out
CREDIT = ("Lines: U.S. EPA, Levels III and IV. Colors: clusters of 1 km squares by climate, soil, rock, terrain and "
          "plants. Climate: PRISM 1991-2020. Soil: SoilGrids 2.0. Rock: USGS. Plants: ESA WorldCover. "
          "Heights: USGS 3DEP and others.")
SCALES = {"wet coast ranges": ("mako", .25, .5), "northern forests and volcanoes": ("crest", .85, .12),
          "granite mountains": ("cividis", .04, .36), "mild coast and hills": ("magma", .44, .66),
          "valley floor": ("crest", .22, 0), "desert": ("cividis", .55, 1), "low, hot desert": ("rocket", .84, .97)}
FAMILIES = ("Wet coast\nranges", "Northern forests\nand volcanoes", "Granite\nmountains", "Mild coast\nand hills",
            "Valley floor", "Desert", "Low, hot\ndesert")
PROPERTIES = dict(ppt="yearly\nrain", tdmean="humid\nair", green_mid="leafy\ngreen", tmean="warm", clay="clay\nsoil",
                  rock0="loose\nsediment", rock1="sedi-\nmentary\nrock", rock3="granite", rock2="volcanic\nrock",
                  season="hot-cold\nswing")
# The broad ecoregions by EPA code: a short name, and where the code goes, in km right of and below the corner of GRID
REGIONS = {1: ("Redwood coast", 30, 205), 4: ("Cascades", 262, 169), 5: ("Sierra Nevada", 332, 322),
           6: ("Foothills and Coast Ranges", 293, 659), 7: ("Central Valley", 397, 633),
           8: ("Southern mountains", 456, 819), 9: ("Eastern Cascades", 309, 59),
           13: ("Great Basin", 519, 501), 14: ("Mojave Desert", 670, 744), 78: ("Klamath Mountains", 117, 108),
           80: ("Northern Basin", 360, 152), 81: ("Sonoran Desert", 790, 945),
           85: ("Southern coast", 614, 918)}


def make(args):
    grid = Grid(GRID.tf * Affine.scale(1 / SPLIT), (GRID.shape[0] * SPLIT, GRID.shape[1] * SPLIT))
    land = ecoregions(grid, CRS)[0] > 0
    rows, cols = (slice(at.min() - EDGE, at.max() + EDGE + 1) for at in np.nonzero(land))
    land, part = land[rows, cols], grid.window(rows, cols)
    known = facts("california")
    colors = shades(known["shades"], SCALES)
    table = np.array([colors[group] for group in range(len(colors))])
    path = args.output_dir / "ecoregions_california_render.png"
    if not args.compose_only:
        inch = max(land.shape[0] / TALL, land.shape[1] / WIDE) * part.cell
        rgb = lay_borders(table[groups_on_map(grid.shape)[rows, cols]], part, borders(), inch)
        relief = np.where(land, np.maximum(heights(grid)[rows, cols], 0), np.nan)
        render(path, relief, part.tf, CRS, rgb, args.width, args.samples, exaggeration=EXAGGERATION, distance=DISTANCE,
               sun_elevation=46, sun_intensity=.092, sky_strength=.20)
    page = lay_map(path)
    draw_table(page, page.image.width - page.margin - page.inch(6.95), page.inch(11.6), table, known)
    draw_key(page, page.left + page.inch(7.95), page.top)
    corner = page.left, page.floor - page.inch(6.1)
    heading(page, *corner, "Every square kilometer, near those most like it", .25)
    groups, _ = kept_groups()
    draw_likeness(page, corner[0], corner[1] + page.inch(.4), 5.4, likeness("california")[0],
                  table[groups[groups >= 0]], .009)
    save_print(page.finish(CREDIT), args.output_dir / "ecoregions_california.png")


def groups_on_map(shape):
    """The groups on the finer grid of the map, with smooth edges."""
    groups, _ = kept_groups()

    def masks():
        for group in range(groups.max() + 1):
            at = tuple(slice(max(where.min() - 3, 0), where.max() + 4) for where in np.nonzero(groups == group))
            here = (groups[at] == group).astype(np.float32)
            fine = np.repeat(np.repeat(here, SPLIT, axis=0), SPLIT, axis=1)
            yield (tuple(slice(cut.start * SPLIT, cut.start * SPLIT + size) for cut, size in zip(at, fine.shape)),
                   ndimage.gaussian_filter(fine, SMOOTH))

    return soft_majority(masks(), shape)


def heights(grid):
    """Metres on the map's grid, 0 beyond the box that was downloaded."""
    dem, tf, _ = tile_dem(BBOX, 10, CRS, grid.cell, TILE_CACHE, resampling=Resampling.average,
                          path=FOLDER / f"california_{grid.cell:g}m.tif")
    row, col = round((grid.tf.f - tf.f) / -grid.cell), round((grid.tf.c - tf.c) / grid.cell)
    rows, cols = np.ogrid[row:row + grid.shape[0], col:col + grid.shape[1]]
    inside = (rows >= 0) & (rows < dem.shape[0]) & (cols >= 0) & (cols < dem.shape[1])
    return np.where(inside, dem[rows.clip(0, dem.shape[0] - 1), cols.clip(0, dem.shape[1] - 1)], 0)


def lay_map(path):
    """The page with the state cut out."""
    image, view = Image.open(path).convert("RGB"), OverheadImage.load(path.with_suffix(".overhead.npz"))
    state, corner = cut_out(image, islands=True, holes=True)
    ppi = max(image.height / TALL, image.width / WIDE)
    sheet = Image.new("RGB", (round(ppi * WIDE), state.height), PAPER)
    sheet.paste(state, (0, 0), state)
    page = Page(INCHES, sheet, "California", (37.2, -119.3), None, corner=corner,
                rocks=rocks_of(BBOX, where="STATE='CA'"))
    for code, (_, right, down) in REGIONS.items():
        number(page, *view.xy(*(GRID.tf * (right, down))) + page.origin, str(code))
    return page


def draw_table(page, x, bottom, colors, known):
    """A row for every group and a column for every property, most important first."""
    inch, shares = page.inch, list(known["properties"].values())
    profiles = np.array(known["profiles"])
    left, right, top = x + inch(1.6), page.image.width - page.margin, page.top + inch(.5)
    column, gap = (right - left) / len(shares), inch(.07)
    bar, scale = column * .86, 4
    row = (bottom - top - gap * (len(FAMILIES) - 1)) / len(colors)
    canvas, pen = smooth_canvas((right - left, bottom + inch(.1) - top), scale)
    y = 0.0
    for name, groups in zip(FAMILIES, known["families"].values()):
        foot = y + row * len(groups)
        for i in range(len(shares)):
            pen.rectangle([i * column * scale, y * scale, (i * column + bar) * scale, foot * scale - 1],
                          fill=(243, 242, 236))
        page.draw.multiline_text((x + inch(.1), top + (y + foot) / 2), name, font=page.type(.21), fill=INK, anchor="lm",
                                 spacing=-inch(.02))
        for group in groups:
            color = to_rgb(colors[group])
            for i, (middle, high) in enumerate(profiles[group].T):
                for value, fill in ((high, pale(color)), (middle, color)):
                    end = i * column + max(value * bar, inch(.012))
                    pen.rectangle([i * column * scale, round(y * scale), end * scale, round((y + row) * scale) - 1],
                                  fill=fill)
            y += row
        y += gap
    lay(page, canvas, (left, top), scale)
    for i, (name, share) in enumerate(known["properties"].items()):
        page.draw.multiline_text((left + i * column, top - inch(.08)), PROPERTIES[name], font=page.type(.143, 450),
                                 fill=ink(share, shares), anchor="ld", spacing=-inch(.02))


def draw_key(page, x, y):
    """How to read it all, in the corner that Nevada leaves."""
    inch, draw = page.inch, page.draw
    heading(page, x, y, "Colors: 186 kinds of place,\nfound in the data")
    note(page, x, y + inch(.78), "Each is a row in the table.\nRows run in families, wettest to driest.\n"
                                 "Columns run from the most important\nto the least.", .185, "la", spacing=inch(.02))
    long, thick, top, gray = inch(1.7), inch(.2), y + inch(1.9), (120, 124, 140)
    for part, color in ((1, (240, 239, 233)), (.74, pale(gray)), (.55, gray)):
        draw.rectangle([x, top, x + long * part, top + thick], fill=color)
    note(page, x, top + thick + inch(.07), "least", .185)
    note(page, x + long, top + thick + inch(.07), "most", .185, "rt")
    note(page, x + long + inch(.2), top + thick / 2,
         "solid: typical\npale: how far it varies", .185, "lm", spacing=inch(.01))
    heading(page, x, y + inch(2.75), "Lines: ecoregions,\nas scientists draw them")
    for i, words in enumerate(("13 broad", "180 fine")):
        line_sample(page, x + inch(1.9) * i, y + inch(3.65), inch(.65), broad=i == 0)
        note(page, x + inch(1.9) * i + inch(.78), y + inch(3.65), words, .2, "lm", INK)
    for i, (code, (name, *_)) in enumerate(REGIONS.items()):
        line = y + inch(4.0 + .225 * i)
        note(page, x + inch(.2), line, str(code), .2, "rm", INK)
        note(page, x + inch(.3), line, name, .2, "lm", INK)
