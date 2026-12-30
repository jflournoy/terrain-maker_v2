"""Ecoregions from the Mexican border to Menifee and the Salton Sea, with a small radar chart for each kind of place."""

import numpy as np
import shapely
from matplotlib import colormaps
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy import ndimage

from ecoregions import (borders, draw_likeness, ecoregions, facts, heading, ink, kept_groups, lay, lay_borders,
                        likeness, line_sample, note, number, pale, rain_and_august, region_names, render, shades,
                        smooth_canvas, soft_majority, to_rgb)
from kinds_of_place import CRS, FOLDER, SOIL, climate, filled, greenness, soil
from poster_style import INK, MUTED, PAPER, Page, rocks_of, save_print
from region import SAN_DIEGO, UTM, elevation, flat, north_of_border, overture, utm
from seafloor import seafloor
from terrain_maker.terrain.map_render import OverheadImage, cut_out
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.water import toward_middle

VIEW = (32.50, -117.60, 33.74, -115.70)      # south, west, north, east
BBOX = (32.40, -117.90, 33.84, -115.60)
INCHES = (20, 24)
BOLDER = 1.35                                # than California's lines, for steeper slopes with more shade
CELL, COARSE = 45.0, 150.0                   # metres: of the map, and of the grid that groups are worked out on
EXAGGERATION = 9.0
SEA_DEPTHS_M, SEA_MAKO, LAKE_MAKO = (0, 60, 300, 1200), (.86, .62, .42, .20), (.78, .50)
WIDE_LAKE_M = 6000.0                         # lakes as wide as this get the darker LAKE_MAKO in the middle
LAKE_M2, LEAST_KM2 = 1.5e5, 20               # lakes and groups smaller than this are left out
CORNER = (2.75, 3.4)                         # inches of ocean given to the dots
SEA_RELIEF, SEA_EDGE_M = .3, 9000.0          # how tall the seafloor is beside the land; it is flat at the map's edge
ABROAD = (.80, .79, .77)
CREDIT = ("Lines: U.S. EPA, Levels III and IV. Colors: clusters of 1 km squares by climate, soil, rock, terrain and "
          "plants. Climate: PRISM 1991-2020. Soil: SoilGrids 2.0. Plants: ESA WorldCover. "
          "Heights: USGS 3DEP and others. Seafloor: USGS CoNED.")
# The groups of kinds_of_place.tif, dark to light in each family
FAMILIES = {"coast": (140, 130, 45, 146), "foothills": (109,), "mountains": (15, 171, 158, 178, 133),
            "inland": (170, 169), "farms": (173, 180), "lake beds": (177,),
            "desert": (147, 120, 172, 155, 128, 174, 121, 176, 175, 179)}
# Families that touch on the map stay apart for color-blind eyes too: green mountains looked like the orange valleys
SCALES = {"coast": ("magma", .16, .42), "foothills": ("cividis", .44, .44), "mountains": ("mako", .18, .60),
          "inland": ("rocket", .86, .96), "farms": ("crest", .08, 0), "lake beds": ("cividis", .42, .42),
          "desert": ("cividis", .55, 1)}
# Radar charts, by row and column. The two directions are the first two principal components of the charts:
# hard rock is at the top and loose sediment at the bottom, and to the right it gets hotter, colder and stonier
CHARTS = [[(130, "Santa Ana\nMountains"), (133, "Chaparral\nmountains"), (171, "Oak and pine\nmountains"),
           (15, "Steep\nescarpments"), (158, "Juniper slopes"), (176, "Stony far\nranges")],
          [(140, "Coastal hills"), (109, "Chaparral\nfoothills"), (170, "Dry inland hills"),
           (172, "Rocky desert\nslopes"), (174, "Badlands and\ngravel fans"), (120, "Far desert\nranges")],
          [(169, "Dry inland\nvalleys"), (178, "High valleys"), (177, "Old lake beds"), (175, "Stony desert\nflats")],
          [(45, "Built-up coast"), (180, "Imperial farms"), (173, "Coachella farms"), (179, "Desert basins")]]
PROPERTIES = dict(ppt="yearly rain", ppt_aug="summer rain", season="hot-cold\nswing", soc="rich soil",
                  cfvo="stony\nsoil", rock0="loose\nsediment", rock1="sedimentary\nrock", rock6="metamor-\nphic rock")
CENTER = .2                                  # where "least" is on a spoke, so that no chart shrinks to a point


def make(args):
    path = args.output_dir / "ecoregions_san_diego_render.png"
    coarse, *_ = window(COARSE)
    groups, regions, dry = coarse_map()
    colors = shades(FAMILIES, SCALES)
    if not args.compose_only:
        render_map(path, groups, dry, coarse, colors, args)
    page, view = lay_map(path)
    table = describe(groups, regions, dry, coarse)
    y = page.bottom + page.inch(.42)
    mark_regions(page, view, coarse, table)
    draw_regions(page, y, table, colors)
    draw_charts(page, page.left + page.inch(10.95), y, colors)
    kept, tf = kept_groups()
    places, squares = likeness("san_diego")
    rows, cols = (at[squares] for at in np.nonzero(kept >= 0))
    at = Transformer.from_crs(CRS, UTM, always_xy=True).transform(*(tf * (cols + .5, rows + .5)))
    draw_squares(page, places, at, groups, dry, coarse, colors, "Every square kilometer,\nnear those most like it")
    save_print(page.finish(CREDIT), args.output_dir / "ecoregions_san_diego.png")


def render_map(path, groups, dry, coarse, colors, args):
    """The land in the colors of its groups, which lie on the coarse grid, with the water and the borders."""
    grid, rows, cols = window(CELL)
    numbers = list(colors)
    around = filled(np.where(dry, groups, np.nan).astype(float), np.ones(dry.shape, bool))
    x, y = grid.centers()
    at = np.stack([(coarse.tf.f - y) / coarse.cell - .5, (x - coarse.tf.c) / coarse.cell - .5]).astype(np.float32)
    everywhere = np.s_[:, :]
    found = soft_majority(((everywhere, ndimage.map_coordinates(
        ndimage.gaussian_filter((around == group).astype(np.float32), .8), at, order=1, mode="nearest"))
        for group in numbers), grid.shape)
    rgb = np.array([colors[group] for group in numbers])[found]
    sea, lakes = (grid.burn(shapes) for shapes in waters())
    rgb[(ecoregions(grid, UTM)[0] == 0) & ~sea & ~north_of_border(x, y)] = ABROAD
    floor, floor_tf, _ = seafloor(BBOX, CELL, FOLDER / "seafloor" / f"{CELL:g}m.tif")
    if not floor_tf.translation(cols.start, rows.start).almost_equals(~floor_tf * grid.tf):
        raise RuntimeError("The seafloor lies on another grid than the map")
    floor = np.minimum(floor[rows, cols], 0)
    middle = toward_middle(lakes, WIDE_LAKE_M / CELL)[lakes]
    rgb[lakes] = colormaps["mako"](np.interp(middle, (0, 1), LAKE_MAKO))[:, :3]
    rgb[sea] = colormaps["mako"](np.interp(-floor[sea], SEA_DEPTHS_M, SEA_MAKO))[:, :3]
    to_map = Transformer.from_crs(CRS, UTM, always_xy=True).transform
    box = shapely.box(130000, -640000, 420000, -440000)              # around VIEW, in CRS
    lines = [shapely.transform(shapely.intersection(shape, box), lambda xy: np.column_stack(to_map(*xy.T)))
             for shape in borders()]
    rgb = lay_borders(rgb, grid, lines, BOLDER * grid.shape[1] * grid.cell / (INCHES[0] - 2 * Page.MARGIN))
    heights = elevation(BBOX, CELL, FOLDER / f"dem_{CELL:g}m.tif", zoom=12)[0][rows, cols]
    relief = np.where(sea, sea_relief(floor), np.maximum(flat(heights, lakes), 0))
    render(path, relief, grid.tf, UTM, rgb, args.width, args.samples,
           exaggeration=EXAGGERATION, sun_elevation=42, sun_intensity=.10, sky_strength=.19)


def sea_relief(floor):
    """The seafloor for the mesh, at part of its depth. It rises to sea level at the map's edge, to keep that straight."""
    from_edge = np.minimum.outer(*(np.minimum(np.arange(n), np.arange(n)[::-1]) for n in floor.shape)) * CELL
    t = np.clip(from_edge / SEA_EDGE_M, 0, 1)
    return SEA_RELIEF * floor * t * t * (3 - 2 * t)


def window(cell):
    """The grid of the map, and its rows and columns in what elevation() returns for BBOX."""
    _, grid = elevation(BBOX, cell, FOLDER / f"dem_{cell:g}m.tif", zoom=12)
    left, top = ~grid.tf * utm(VIEW[2], VIEW[1])
    right, bottom = ~grid.tf * utm(VIEW[0], VIEW[3])
    rows, cols = slice(int(top), int(bottom)), slice(int(left), int(right))
    return grid.window(rows, cols), rows, cols


def waters():
    """The ocean with its bays, and the lakes that hold water all year, as UTM shapes."""
    rows = overture(BBOX, "base", "water", ["geometry", "subtype", "is_intermittent"], FOLDER / "water").to_pylist()
    for subtypes in (("ocean",), ("lake", "reservoir", "water")):
        shapes = [shapely.from_wkb(row["geometry"]) for row in rows
                  if row["subtype"] in subtypes and not row["is_intermittent"]]
        yield [shape for shape in project_shapes(shapely.make_valid(shapes), UTM) if shape.area > LAKE_M2]


# The groups on a finer grid ----------------------------------------------------------------------


def coarse_map():
    """Group and Level IV ecoregion of every COARSE cell, and where there is land that no lake covers."""
    path = FOLDER / f"groups_{COARSE:g}m_{'_'.join(map(str, VIEW))}.npz"
    if not path.exists():
        grid, rows, cols = window(COARSE)
        heights = elevation(BBOX, COARSE, FOLDER / f"dem_{COARSE:g}m.tif", zoom=12)[0][rows, cols]
        sea, lakes = (grid.burn(shapes) for shapes in waters())
        regions, _ = ecoregions(grid, UTM)
        regions[sea] = 0
        missed = (regions == 0) & ~sea & north_of_border(*grid.centers())      # by the lines EPA drew for the shore
        regions[missed] = filled(np.where(regions, regions, np.nan), missed)[missed]
        land = regions > 0
        groups = refine(environment(heights, land, grid), land, grid)
        dry = land & ~lakes
        some, cells = np.unique(groups[dry], return_counts=True)
        big = land & np.isin(groups, some[cells * (COARSE / 1000) ** 2 >= LEAST_KM2])
        groups = np.where(land, filled(np.where(big, groups, np.nan), land), -1).astype(int)
        np.savez(path, groups=groups, regions=regions, dry=dry)
    with np.load(path) as kept:
        return kept["groups"], kept["regions"], kept["dry"]


def environment(heights, land, grid):
    """What each land cell is like: a table in which climate, soil, terrain and plants count the same."""
    air, ground = climate(grid, UTM), soil(grid, UTM)
    green = greenness(grid, UTM, [(lat, lon) for lat in (32, 33) for lon in range(-118, -114)])
    ground_level = np.maximum(heights, 0)
    slope = np.hypot(*np.gradient(ndimage.gaussian_filter(ground_level, 250 / grid.cell), grid.cell))
    themes = [[np.log(air["ppt"]), np.log1p(air["ppt_aug"]), air["tmean"], air["tdmean"], air["tmin_jan"],
               air["vpdmax_aug"], air["tmax_aug"] - air["tmax_jan"]],
              [ground[name] for name in SOIL], [ground_level, np.sqrt(slope)], list(green)]
    parts = []
    for layers in themes:
        table = np.stack([filled(layer, land)[land] for layer in layers], axis=1).astype(np.float32)
        parts.append(np.clip((table - table.mean(axis=0)) / table.std(axis=0), -4, 4) / np.sqrt(len(layers)))
    return np.concatenate(parts, axis=1)


def refine(table, land, grid):
    """The group of each small cell: that of the kept 1 km square most like it, among those within 2 km."""
    kept, tf = kept_groups()
    x, y = Transformer.from_crs(UTM, CRS, always_xy=True).transform(*(v[land] for v in grid.centers()))
    u, v = (at - .5 for at in ~tf * (x, y))
    cols, rows = np.round(u).astype(int), np.round(v).astype(int)
    top, left = rows.min() - 3, cols.min() - 3
    shape = (rows.max() - top + 4, cols.max() - left + 4)
    square = (rows - top) * shape[1] + cols - left
    count = np.bincount(square, minlength=shape[0] * shape[1])
    means = np.stack([np.bincount(square, column, len(count)) / np.maximum(count, 1) for column in table.T], axis=1)
    groups = kept[top:top + shape[0], left:left + shape[1]].ravel()
    known = (count > 8) & (groups >= 0)
    near = 1.6 * np.median(((table - means[square]) ** 2).sum(axis=1)[known[square]])     # what a kilometre costs
    best, found = np.full(len(table), np.inf), np.full(len(table), np.nan)
    for down in range(-2, 3):
        for right in range(-2, 3):
            other = (rows + down - top) * shape[1] + cols + right - left
            far = (u - cols - right) ** 2 + (v - rows - down) ** 2
            unlike = ((table - means[other]) ** 2).sum(axis=1) + near * far
            wins = known[other] & (unlike < best)
            best[wins], found[wins] = unlike[wins], groups[other][wins]
    fine = np.full(land.shape, np.nan)
    fine[land] = found
    fine = filled(fine, land)
    numbers = np.unique(fine[land]).astype(int)
    everywhere = np.s_[:, :]
    votes = ((everywhere, ndimage.gaussian_filter(((fine == group) & land).astype(np.float32), 1.3))
             for group in numbers)
    return numbers[soft_majority(votes, land.shape)]


def describe(groups, regions, dry, grid):
    """One record for each ecoregion: its code, name, climate, size, groups, and spots for the code.
    The major ones, which the digits of a code stand for, go from west to east, and those in each by letter."""
    codes, names = ecoregions(grid, UTM)[1], region_names(4)
    rain, august = rain_and_august(grid, UTM)
    cell_km2, table = (grid.cell / 1000) ** 2, []
    for region in np.unique(regions[dry]):
        here = (regions == region) & dry
        parts, count = ndimage.label(regions == region)
        sizes = ndimage.sum(parts > 0, parts, range(1, count + 1)) * cell_km2
        spots = []
        for part in np.argsort(-sizes)[:6]:
            if part == sizes.argmax() or sizes[part] >= 90:
                room = ndimage.distance_transform_edt(np.pad((parts == part + 1) & dry, 1))[1:-1, 1:-1]
                row, col = np.unravel_index(room.argmax(), room.shape)
                spots.append((col / dry.shape[1], row / dry.shape[0]))
        some, cells = np.unique(groups[here], return_counts=True)
        code = codes[region - 1]
        table.append(dict(code=code, major=code[:-1], name=names[code],
                          rain=rain[here].mean(), august=np.nanmean(august[here]),
                          size=here.sum(), east=np.nonzero(here)[1].mean(), spots=spots, mix=dict(zip(some, cells))))
    east = {major: np.average([record["east"] for record in table if record["major"] == major],
                              weights=[record["size"] for record in table if record["major"] == major])
            for major in {record["major"] for record in table}}
    return sorted(table, key=lambda record: (east[record["major"]], record["code"]))


# The page ----------------------------------------------------------------------------------------


def lay_map(path):
    """The page with the map across its top, and the view that says where places lie on it."""
    image, view = Image.open(path).convert("RGB"), OverheadImage.load(path.with_suffix(".overhead.npz"))
    picture, corner = cut_out(image)
    wide = INCHES[0] - 2 * Page.MARGIN
    below = INCHES[1] - Page.FLOOR - 2 * Page.GAP - Page.TITLE_BASE - wide * picture.height / picture.width
    return Page(INCHES, picture, "Ecoregions", SAN_DIEGO, None, below=below, corner=corner, rocks=rocks_of(VIEW)), view


def draw_squares(page, places, at, groups, dry, grid, colors, words):
    """The square kilometres of the map as dots, like ones together, on a corner cut out of the ocean.

    places is where each dot goes, at the UTM x and y of the square it stands for, and words the heading.
    """
    down, across, inside = grid.locate(*at)
    if not inside.all() or not dry[down, across].all():
        raise ValueError("The squares that UMAP laid out are not those of the map; see kinds_of_place.py")
    inks = np.array([colors[group] for group in groups[down, across]])
    wide, tall, inch = *CORNER, page.inch
    x, y = page.left, page.bottom - inch(tall)
    page.draw.rectangle([x, y, x + inch(wide), page.bottom], fill=PAPER)
    heading(page, x, y + inch(.16), words, .22)
    draw_likeness(page, x, page.bottom - inch(wide - .12), wide - .12, places, inks, .017)


def mark_regions(page, view, grid, table):
    for record in table:
        for right, down in record["spots"]:
            at = view.cells(right * grid.shape[1], down * grid.shape[0], grid.tf) + page.origin
            number(page, *at, record["code"])


def draw_regions(page, y, table, colors):
    """The ecoregions, each with its climate and a bar of the kinds of place that it holds."""
    inch, x, draw = page.inch, page.left, page.draw
    heading(page, x, y, "Lines: ecoregions, as scientists draw them")
    for i, words in enumerate(("major", "fine")):
        line_sample(page, x + inch(5.75 + 1.45 * i), y + inch(.16), inch(.6), broad=i == 0)
        note(page, x + inch(6.42 + 1.45 * i), y + inch(.16), words, .2, "lm", INK)
    climate_at = (x + inch(9.62), x + inch(10.4))
    for at, words in zip(climate_at, ("rain, in.", "Aug, °F")):
        note(page, at, y + inch(.56), words, .2, "rs")
    step = (page.floor - inch(.5) - y - inch(.62)) / len(table)
    most = max(record["size"] for record in table)
    sizes = {group: [record["mix"].get(group, 0) for record in table] for group in colors}
    order = sorted(colors, key=lambda group: np.average(range(len(table)), weights=sizes[group]))
    for i, record in enumerate(table):
        line = y + inch(.62) + step * (i + .5)
        draw.text((x + inch(.36), line), record["code"], font=page.type(.2, 500), fill=INK, anchor="rm")
        note(page, x + inch(.48), line, record["name"], .22, "lm", INK)
        for at, value in zip(climate_at, (record["rain"], record["august"])):
            note(page, at, line, f"{value:.0f}", .225, "rm", INK)
        left = x + inch(5.75)
        for group in order:
            wide = inch(3.35) * record["mix"].get(group, 0) / most
            if wide:
                draw.rectangle([round(left), line - step * .33, max(round(left), round(left + wide) - 1),
                                line + step * .33], fill=to_rgb(colors[group]))
            left += wide


def draw_charts(page, x, y, colors):
    """A radar chart for each kind of place, and one of the whole map to explain them."""
    inch, known = page.inch, facts("san_diego")
    right = page.image.width - page.margin
    heading(page, x, y, "Colors: kinds of place, found in the data")
    top = y + inch(.55)
    column, row, scale = (right - x) / 6, (page.floor - inch(.3) - top) / 4, 4
    radius = min(column * .44, row * .32)
    canvas, pen = smooth_canvas((right - x + inch(.4), row * 4), scale)
    corner = np.array([x - inch(.1), top])

    def radar(center, size, shape, color):
        _radar(pen, (np.array(center) - corner) * scale, size * scale, shape, color, inch(.007) * scale)

    names = []
    for i, charts in enumerate(CHARTS):
        for j, (group, name) in enumerate(charts):
            center = x + column * (j + .5), top + row * i + radius + inch(.05)
            radar(center, radius, known["profiles"][str(group)], to_rgb(colors[group]))
            names.append((center, name))
    middle, size = (x + column * 5.08, top + row * 2.68), column * .4
    radar(middle, size, known["whole"], (158, 160, 172))
    lay(page, canvas, corner, scale)
    for center, name in names:
        page.draw.multiline_text((center[0], center[1] + radius + inch(.06)), name, font=page.type(.18, 430, True),
                                 fill=INK, anchor="ma", align="center", spacing=-inch(.02))
    shares = list(known["properties"].values())
    for (name, share), angle in zip(known["properties"].items(), spokes(len(shares))):
        across, down = np.cos(angle), np.sin(angle)
        anchor = "m" if abs(across) < .1 else "l" if across > 0 else "r"
        page.draw.multiline_text((middle[0] + (size + inch(.07)) * across, middle[1] + (size + inch(.07)) * down),
                                 PROPERTIES[name], font=page.type(.19, 450), fill=ink(share, shares),
                                 spacing=-inch(.02), align={"m": "center", "l": "left", "r": "right"}[anchor],
                                 anchor=anchor + ("m" if abs(down) < .9 else "d" if down < 0 else "a"))
    note(page, middle[0], middle[1] + size + inch(.44), "gray: the whole map\ninner ring: least, edge: most\n"
         "solid: typical, pale: how far it varies\nclockwise from the top:\nmost to least important",
         .17, "ma", align="center", spacing=0)
    for at, words, anchor in ((x + inch(.04), "milder", "ld"), (right - inch(.04), "hotter and colder, stonier", "rd")):
        page.draw.text((at, top), words, font=page.type(.18, 400, True), fill=MUTED, anchor=anchor)
    for down, words in ((.45, "hard rock"), (3.45, "loose sediment")):
        write_upward(page, x - inch(.12), top + row * down, words)


def spokes(count):
    """Angles, clockwise from the top."""
    return -np.pi / 2 + np.arange(count) * 2 * np.pi / count


def _radar(pen, center, size, shape, color, hair):
    middle, high = np.array(shape)
    rays = np.stack([np.cos(spokes(len(middle))), np.sin(spokes(len(middle)))], axis=1)

    def ring(radius, **options):
        pen.ellipse([*(center - radius), *(center + radius)], **options)

    def outline(values):
        return [tuple(point) for point in center + size * (CENTER + (1 - CENTER) * values)[:, None] * rays]

    ring(size, fill=(243, 242, 236))
    pen.polygon(outline(high), fill=pale(color))
    pen.polygon(outline(middle), fill=color)
    for ray in rays:
        pen.line([*center, *(center + size * ray)], fill=(205, 204, 200), width=hair)
    for radius in (CENTER, (1 + CENTER) / 2):
        ring(size * radius, outline=(205, 204, 200), width=hair)
    ring(size, outline=(190, 190, 192), width=hair)
    edge = outline(middle)
    pen.line(edge + edge[:2], fill=tuple(int(v * .62) for v in color), width=2 * hair, joint="curve")


def write_upward(page, x, y, words):
    face = page.type(.18, 400, True)
    _, _, wide, tall = face.getbbox(words)
    ink_on = Image.new("L", (wide + 8, tall + 8), 0)
    ImageDraw.Draw(ink_on).text((4, 2), words, font=face, fill=255)
    ink_on = ink_on.rotate(90, expand=True)
    page.image.paste(Image.new("RGB", ink_on.size, MUTED), (round(x - ink_on.width / 2), round(y - ink_on.height / 2)),
                     ink_on)
