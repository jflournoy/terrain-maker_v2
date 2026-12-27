#!/usr/bin/env python
"""
Ridgelines: only the ones that part one river basin from the next.

The heavier the line, the larger the basins on its two sides. The basins are modeled from bare
terrain (AWS Terrain Tiles): see runoff.py. Nothing is rendered in 3D.

    python examples/posters/ridgelines.py
"""

import io

import numpy as np
from matplotlib import colormaps
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from PIL import Image
from scipy import ndimage

from poster_style import INK, PAPER, Page, poster_parser, rocks_of, save_print
from runoff import VIEW, Runoff
from terrain_maker.terrain.hydrology.drainage_tree import basin_divides

PRINT = (24, 20)          # inches
MIN_KM2 = 4.0             # basins smaller than this are not parted
FLAT_M, LARGE_KM2 = 25.0, 60.0
SEA = (221, 227, 233)
CREDIT = "The heavier the line, the larger the basins it parts. Terrain Tiles."
BASINS = [("Santa Margarita", 33.45, -116.93), ("San Luis Rey", 33.315, -116.93), ("San Dieguito", 33.10, -116.84),
          ("San Diego River", 32.93, -116.80), ("Sweetwater", 32.79, -116.70), ("Otay", 32.655, -116.86),
          ("Tijuana", 32.62, -116.50), ("San Felipe Creek", 33.12, -116.30)]
WATERS = [("Pacific Ocean", 32.90, -117.47), ("Salton Sea", 33.36, -115.99)]


def main():
    args = poster_parser(__doc__, __file__, width=6000).parse_args()
    runoff = Runoff()
    rows, cols = runoff.view()
    picture = draw(runoff, *ridges(runoff), round(args.width * (1 - 2 * Page.MARGIN / PRINT[0])))
    south, west, north, east = VIEW
    page = Page(PRINT, picture, "Ridgelines", ((south + north) / 2, (west + east) / 2), None, fill=True,
                rocks=rocks_of((south, west, north, east)))
    per_cell = picture.width / (cols.stop - cols.start)
    for places, weight, halo in ((BASINS, 500, PAPER), (WATERS, 400, SEA)):
        for name, lat, lon in places:
            row, col = runoff.grid.at(lat, lon)
            at = page.origin + np.array([col - cols.start, row - rows.start]) * per_cell
            page.draw.text(tuple(at), name, font=page.font(14.5, weight, italic=places is WATERS), fill=INK, anchor="mm",
                           stroke_width=page.px(2.4), stroke_fill=halo)
    save_print(page.finish(CREDIT), args.output_dir / "ridgelines.png")


def ridges(runoff):
    """Segments, in cells, along the ridges between basins, and the km2 of the smaller basin at each."""
    lines, km2 = basin_divides(runoff.tree, runoff.km2, MIN_KM2)
    # On a flat valley floor a divide is an artifact of centimetres, unless it parts something large
    relief = ndimage.maximum_filter(runoff.dem, 11) - ndimage.minimum_filter(runoff.dem, 11)
    row, col = np.minimum(lines.mean(axis=1).astype(int)[:, ::-1], np.array(runoff.dem.shape) - 1).T
    real = (relief[row, col] > FLAT_M) | (km2 > LARGE_KM2)
    rows, cols = runoff.view()
    seen = ((lines > (cols.start, rows.start)) & (lines < (cols.stop, rows.stop))).all(axis=(1, 2))
    return lines[real & seen], km2[real & seen]


def draw(runoff, lines, km2, width):
    """The ridges in inferno, pale and thin to dark and heavy, on the paper's own color."""
    rows, cols = runoff.view()
    height = round(width * (rows.stop - rows.start) / (cols.stop - cols.start))
    paper, sea = np.array(PAPER) / 255, np.array(SEA) / 255
    fig = Figure(figsize=(width / 200, height / 200), dpi=200, facecolor=paper)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.where(runoff.water[..., None], sea, paper), interpolation="bilinear")
    rank = np.clip(np.log(km2 / MIN_KM2) / np.log(1500 / MIN_KM2), 0, 1)
    order = np.argsort(rank, kind="stable")      # the heaviest on top
    lines, rank = lines[order], rank[order]
    ax.add_collection(LineCollection(lines - 0.5, linewidths=(0.35 + 5.2 * rank ** 1.8) * width / 3200,
                                     colors=colormaps["inferno"](0.80 - 0.62 * rank), capstyle="round"))
    ax.set(xlim=(cols.start, cols.stop), ylim=(rows.stop, rows.start))
    ax.axis("off")
    out = io.BytesIO()
    fig.savefig(out, facecolor=paper)
    return Image.open(out).convert("RGB").resize((width, height))


if __name__ == "__main__":
    main()
