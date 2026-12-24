#!/usr/bin/env python
"""
The Way Through: how the land around San Diego shapes its roads, old and new.

A map of the whole road system picks out 24 stretches of road. Each has a close-up: a tilted block of
terrain, turned so that the road runs across it. Where the stretch replaced an older road, that one is
drawn too, wherever it left today's road by more than a tolerance.

    python examples/posters/the_way_through.py
    python examples/posters/the_way_through.py --only s6 cp      # render some pictures again
    python examples/posters/the_way_through.py --compose-only
"""

import json

import numpy as np
import shapely
from PIL import Image, ImageDraw
from rasterio.warp import Resampling

from close_ups import (EXAGGERATION, NEW_RGB, NEW_WIDTH, OLD_EDGE_WIDTH, OLD_RGB, OLD_WIDTH, Stretch, finished_close_up,
                       render_close_up)
from mountain_roads import COLORS, ROAD_RGB
from poster_style import INK, MUTED, Sheet, font, lay_bands, poster_parser, save_print
from region import UTM, elevation, lonlat
from road_lines import BBOX, FOLDER, RoadSystem
from terrain_maker.terrain.color_mapping import paint, shoreline_colormap
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask
from terrain_maker.terrain.map_render import MapImage, render_map, terrain_from_grid
from terrain_maker.terrain.road_styling import grade_roads

STRETCHES = {
    "cp": Stretch("US:I|15", (33.390, -117.167), (33.482, -117.143), "Interstate 15",
                  "The gap that holds the Border Patrol checkpoint", flip=False,
                  pitch=64.0, old=("US:US:Historic|395", "Rainbow Valley Boulevard", "Rainbow Canyon Road")),
    "mv": Stretch("US:I|8", (32.757, -117.225), (32.783, -117.085), "Interstate 8",
                  "Mission Valley, beside the San Diego River", river="San Diego River",
                  old=("US:US:Historic|80",), old_branches=True),
    "mg": Stretch("Mission Gorge Road", (32.785, -117.095), (32.842, -117.01), "Mission Gorge Road",
                  "Through the hills with the San Diego River", river="San Diego River"),
    "tp": Stretch("North Torrey Pines Road", (32.9335, -117.2605), (32.893, -117.243), "N Torrey Pines Road",
                  "Over the lagoon and up to the mesa",
                  pitch=60.0, old=("Torrey Pines Park Road",)),
    "sp": Stretch("US:CA|78", (33.09, -117.01), (33.045, -116.875), "Highway 78", "San Pasqual Valley to Ramona"),
    "s6": Stretch("US:CA:CR|S6", (33.283, -116.905), (33.325, -116.87), "South Grade Road, S6",
                  "Up Palomar Mountain", aspect=1.0),
    "s78": Stretch("US:CA|78", (33.0785, -116.602), (33.069, -116.543), "Highway 78",
                   "Banner Grade, Julian down to Banner", flip=True, pitch=66.0, aspect=0.9,
                   old=("Old Banner Toll Road Trail",)),
    "s22": Stretch("US:CA:CR|S22", (33.205, -116.515), (33.252, -116.375), "Montezuma Grade, S22",
                   "Ranchita to Borrego Springs"),
    "s1": Stretch("US:CA:CR|S1", (32.84, -116.49), (32.96, -116.50), "Sunrise Highway, S1", "Along the Laguna crest"),
    "s3": Stretch("US:CA:CR|S3", (33.115, -116.375), (33.22, -116.335), "Yaqui Pass Road, S3",
                  "Between two desert valleys"),
    "s2": Stretch("US:CA:CR|S2", (33.03, -116.43), (32.90, -116.26), "Great Southern Overland, S2",
                  "Box Canyon and the old stage route"),
    "i8e": Stretch("US:I|8", (32.617, -116.17), (32.742, -115.985), "Interstate 8",
                   "In-Ko-Pah Gorge, down to the desert",
                   pitch=62.0, old=("US:US:Historic|80", "Old Highway 80", "In-Ko-Pah Park Road", "Mountain Springs Road",
                                    "Abandoned US 80")),
    "i15h": Stretch("US:I|15", (32.885, -117.115), (33.08, -117.07), "Interstate 15", "Miramar to Lake Hodges",
                    pitch=62.0, reach=((32.925, -117.045),), old=("US:US:Historic|395",)),
    "i15n": Stretch("US:I|15", (33.19, -117.115), (33.33, -117.16), "Interstate 15",
                    "Escondido to the San Luis Rey River", pitch=60.0, old=("US:US:Historic|395",)),
    "deld": Stretch("Del Dios Highway", (33.035, -117.175), (33.09, -117.115), "Del Dios Highway",
                    "On the canyon wall below Lake Hodges"),
    "i5s": Stretch("US:I|5", (32.80, -117.21), (32.905, -117.225), "Interstate 5", "Rose Canyon, behind Mount Soledad",
                   pitch=62.0, old=("US:US:Historic|101",), old_branches=True,
                   reach=((32.845, -117.288), (32.795, -117.262))),
    "sr163": Stretch("US:CA|163", (32.722, -117.155), (32.76, -117.163), "Highway 163", "Cabrillo Canyon, Balboa Park",
                     old=("Park Boulevard",)),
    "sr75": Stretch("US:CA|75", (32.585, -117.12), (32.685, -117.175), "Highway 75",
                    "The Silver Strand, between ocean and bay"),
    "sr67": Stretch("US:CA|67", (32.87, -116.93), (33.01, -116.92), "Highway 67", "Lakeside to Ramona",
                    pitch=62.0, old=("Mussey Grade Road",)),
    "sr76": Stretch("US:CA|76", (33.365, -117.07), (33.24, -116.77), "Highway 76", "Up the San Luis Rey River from Pala",
                    river="San Luis Rey River"),
    "i8a": Stretch("US:I|8", (32.836, -116.76), (32.832, -116.53), "Interstate 8", "Alpine to Pine Valley",
                   pitch=62.0, old=("US:US:Historic|80",)),
    "sr94": Stretch("US:CA|94", (32.70, -116.86), (32.607, -116.61), "Campo Road, Highway 94",
                    "Jamul to the Tecate turnoff"),
    "sr78n": Stretch("US:CA|78", (33.10, -116.47), (33.135, -116.30), "Highway 78", "Sentenac Canyon and the Narrows"),
    "s22e": Stretch("US:CA:CR|S22", (33.27, -116.30), (33.29, -116.00), "Borrego Salton Seaway, S22",
                    "Along the edge of the badlands"),
}

ROAD_WIDTHS_M = {"motorway": 300.0, "trunk": 240.0, "primary": 170.0, "secondary": 110.0, "tertiary": 70.0}
FEATURED_M, FEATURED_RGB = 330.0, (12, 8, 16)     # the featured roads on the main map, along their whole length
HIGHLIGHT_M, HIGHLIGHT_OPACITY = 520.0, 0.65      # and the stretches of the close-ups
OVERVIEW_EXAGGERATION = 3.7
KEY_GROUND = (164, 48, 104)                       # the close-ups' ground, behind the roads in the key
COLUMNS = 4


def main():
    parser = poster_parser(__doc__, __file__, close_up_width=1700, overview_width=2400, cells=2.6e6, samples=40)
    parser.add_argument("--only", nargs="+", choices=[*STRETCHES, "overview"], default=[*STRETCHES, "overview"],
                        help="render just these again")
    args = parser.parse_args()
    if not args.compose_only:
        render(args)
    missing = [name for name in [*STRETCHES, "overview"] if not (args.output_dir / f"{name}.png").exists()]
    if missing:
        raise SystemExit(f"The panel still needs these pictures: {' '.join(missing)}")
    save_print(compose(args.output_dir), args.output_dir / "the_way_through.png")


def render(args):
    system = RoadSystem({tag for stretch in STRETCHES.values() for tag in stretch.old})
    routes = {name: system.route(s.road, s.start, s.end) for name, s in STRETCHES.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "roads.json").write_text(json.dumps({
        "stretches": {name: np.round(route).tolist() for name, route in routes.items()},
        "middles": {name: route[len(route) // 2].tolist() for name, route in routes.items()},
        "featured": [np.round(line).tolist() for road in sorted({s.road for s in STRETCHES.values()})
                     for line in system.whole(road)]}))
    for name in args.only:
        path = args.output_dir / f"{name}.png"
        if name == "overview":
            render_overview(system, list(routes.values()), path, args.overview_width, args.samples)
        else:
            render_close_up(STRETCHES[name], system, path, args.close_up_width, args.samples, args.cells)
        print(f"  {name}", flush=True)


def render_overview(system, routes, path, width, samples):
    dem, grid = elevation(BBOX, 40.0, FOLDER / "dem_40m.tif", zoom=12, resampling=Resampling.average)
    sea = detect_ocean_mask(dem, 1.0, borders=("left",), min_island_cells=3000).astype(np.float32)
    ground = grade_roads(np.where(sea > 0, 0, dem), grid.tf, routes, width_m=300, shoulder_m=150, max_cut_m=30)
    roads = grid.lines([shapely.get_coordinates(line) for line in system.lines],
                       [ROAD_WIDTHS_M[kind] for kind in system.classes])

    def colors(z, roads, sea):
        rgb = shoreline_colormap(z, sea, **COLORS) / 255.0
        return (paint(rgb, roads, ROAD_RGB, 0.7) * 255).astype(np.uint8)

    terrain = terrain_from_grid(ground, grid.tf, UTM, colors, {"roads": roads, "sea": sea}, target_vertices=6_000_000)
    render_map(terrain, path, width, round(width * dem.shape[0] / dem.shape[1]), exaggeration=OVERVIEW_EXAGGERATION,
               samples=samples, sun_elevation=42, sun_azimuth=315, sun_intensity=.09, sky_strength=.15)


# Page ---------------------------------------------------------------------------------------------


def compose(folder):
    """One 24x36 panel: the title beside the main map, then every close-up, four to a row."""
    page = Sheet((24, 36), 6.0)
    px, gap = page.px, page.px(13)
    wide = (page.image.width - 2 * page.margin - (COLUMNS - 1) * gap) // COLUMNS
    blocks = [fit(finished_close_up(folder / f"{name}.png"), wide) for name in STRETCHES]
    # A very tall block would leave a hole beside it
    tallest = 1.35 * np.median([block.height for block in blocks])
    blocks = [block if block.height <= tallest else fit(block, round(block.width * tallest / block.height), round(tallest))
              for block in blocks]
    rows = [range(i, min(i + COLUMNS, len(blocks))) for i in range(0, len(blocks), COLUMNS)]
    heights = [max(blocks[i].height for i in row) for row in rows]

    # The main map takes all the height that the close-ups leave
    caption, between = px(31), px(9)
    foot = page.image.height - page.margin - px(1.6 * page.CREDIT)
    left, bottom = lay_overview(page, folder, foot - page.margin - sum(heights) - len(rows) * (caption + between))
    heading(page, left)
    key(page, bottom)
    y = bottom + between
    for row, height in zip(rows, heights):
        for col, i in enumerate(row):
            x = page.margin + col * (wide + gap)
            page.image.paste(blocks[i], (x + (wide - blocks[i].width) // 2, y + height - blocks[i].height), blocks[i])
            describe(page, x, y + height + px(13.5), i + 1, list(STRETCHES.values())[i])
        y += height + caption + between
    return page.finish(f"Old roads within {tolerance(folder)} of today's, depending on scale, are drawn as one with it. "
                       f"Heights \N{MULTIPLICATION SIGN}{EXAGGERATION}. Overture Maps, Terrain Tiles.")


def fit(image, width, height=None):
    return image.resize((width, height or round(image.height * width / image.width)), Image.LANCZOS)


def lay_overview(page, folder, height):
    """Put the main map, numbered, in the top right corner. Returns its left and bottom."""
    picture, ground = Image.open(folder / "overview.png").convert("RGB"), MapImage.load(folder / "overview.map.json")
    roads = json.loads((folder / "roads.json").read_text())
    land, scale = picture.copy(), ground.px_per_unit
    featured, stretches = ([ground.xy(*np.array(line).T) for line in lines]
                           for lines in (roads["featured"], roads["stretches"].values()))
    lay_bands(picture, featured, FEATURED_M * scale, 0.85, color=FEATURED_RGB)
    # The stretches are see-through white, on the land itself rather than on the dark line
    lay_bands(picture, stretches, HIGHLIGHT_M * scale, 0.0, shadow=0.7)
    lay_bands(picture, stretches, HIGHLIGHT_M * scale, 1.0, color=land)
    lay_bands(picture, stretches, HIGHLIGHT_M * scale, HIGHLIGHT_OPACITY, color=NEW_RGB)
    width = round(picture.width * height / picture.height)
    left, top = page.image.width - page.margin - width, page.margin
    page.image.paste(fit(picture, width, height), (left, top))
    middles = np.array([ground.lonlat(*lonlat(*middle)) for middle in roads["middles"].values()])
    number(page, middles * width / picture.width + (left + page.px(9), top - page.px(7)))
    return left, top + height


def number(page, spots):
    """Number places from 1, in small see-through discs. Discs that touch move apart."""
    r, veil = page.px(6.2), Image.new("RGBA", page.image.size)
    pen = ImageDraw.Draw(veil)
    for _ in range(50):
        apart = spots[:, None] - spots[None]
        far = np.hypot(*np.moveaxis(apart, 2, 0)) + np.eye(len(spots)) * 9 * r
        spots = spots + (apart / far[..., None] * np.clip(2.2 * r - far, 0, None)[..., None] / 2).sum(axis=1)
    for i, (x, y) in enumerate(spots, 1):
        pen.ellipse([x - r, y - r, x + r, y + r], fill=(13, 9, 17, 130))
        pen.text((x, y - page.px(0.5)), str(i), font=page.font(9, 500), fill=(255, 250, 242, 235), anchor="mm")
    page.image.paste(veil, mask=veil)


def heading(page, right):
    """The title in three lines, as wide as the space left of the main map."""
    size = 0.93 * (right - page.margin) / font(1000, 500).getlength("Through") * 1000
    for i, word in enumerate(("The", "Way", "Through")):
        page.draw.text((page.margin - page.px(3), page.margin + (0.66 + 0.8 * i) * size), word, font=font(size, 500),
                       fill=INK, anchor="ls")


def key(page, bottom):
    px = page.px
    today = [(NEW_WIDTH, NEW_RGB)]
    old = [(OLD_EDGE_WIDTH, NEW_RGB), (OLD_WIDTH, OLD_RGB)]
    for up, words, bands in (21, "The road today", today), (0, "The road before it, where it left this one", old):
        y = bottom - px(12) - px(up)
        page.image.paste(road_swatch((px(34), px(12)), bands), (page.margin, y))
        page.draw.text((page.margin + px(42), y + px(6)), words, font=page.font(page.KEY), fill=INK, anchor="lm")


def road_swatch(size, bands):
    """How a road looks on the close-ups, on a chip of their ground."""
    chip = Image.new("RGB", size, KEY_GROUND)
    pen, middle = ImageDraw.Draw(chip), size[1] / 2
    for width, color in bands:
        half = 0.23 * width * size[1]
        pen.rectangle([0, middle - half, size[0], middle + half], fill=color)
    return chip


def tolerance(folder):
    """How near today's road an old one counts as the same: it differs with the scale of the pictures."""
    within = [json.loads((folder / f"{name}.roads.json").read_text())["same_within_m"]
              for name, stretch in STRETCHES.items() if stretch.old]
    return f"{round(min(within), -1):.0f}\N{EN DASH}{round(max(within), -1):.0f} m"


def describe(page, x, y, i, stretch):
    """The number, title and note under a close-up."""
    indent = x + page.px(17)
    page.draw.text((x, y), str(i), font=page.font(12), fill=MUTED, anchor="ls")
    page.draw.text((indent, y), stretch.title, font=page.font(12, 500), fill=INK, anchor="ls")
    page.draw.text((indent, y + page.px(12)), stretch.note, font=page.font(9.5), fill=MUTED, anchor="ls")


if __name__ == "__main__":
    main()
