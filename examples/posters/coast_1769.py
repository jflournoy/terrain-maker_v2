#!/usr/bin/env python
"""
San Diego, 1769: the coast before the dams, the fill and the streets.

An approximation. The valleys under today's reservoirs are rebuilt from the contours of surveys of
1901-03, made before most of the dams. The bays, marshes and the river's mouth are those of the survey
of 1851-52 (see coast_survey.py), over the seafloor of today's sonar. The grading of today's streets is
smoothed away. Faint outlines show today's reservoirs and filled shore.

    python examples/posters/coast_1769.py
    python examples/posters/coast_1769.py --width 1700 --cell 28 --samples 8
    python examples/posters/coast_1769.py --compose-only
"""

import numpy as np
import seaborn as sns
import shapely
from matplotlib import colormaps
from PIL import Image
from scipy import ndimage

from coast_survey import RIVER_OPACITY, SURVEY_DIR, CoastSurvey, stream_cover
from poster_style import Page, poster_parser, save_print
from region import SAN_DIEGO, UTM, elevation, lonlat, overture, utm
from scans import scan
from seafloor import seafloor_on
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.hydrology.drained_lakes import drain_lake
from terrain_maker.terrain.map_render import cut_out, render_perspective, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.scanned_maps import contour_ink, load_sheets, paper_color, water_ink

VIEW = (32.535, -117.50, 32.985, -116.945)     # the border to San Dieguito Lagoon, and the canyons offshore
DATA_BOX = (32.53, -117.46, 33.08, -116.45)    # what is downloaded: rivers and reservoirs reach past the view
EXAGGERATION = 3.0
CREDIT = ("An approximation. Faint outlines: today's shore and reservoirs. U.S. Coast Survey 1851\N{EN DASH}52 "
          "(SFEI, SCCWRP, CSUN), USGS, Overture Maps, Terrain Tiles.")

# Surveys from before most dams: frame, and the shift (east, north, m) that fits them to today's ground
SURVEYS = {
    "CA_Elcajon_297402_1903_62500_geo.tif": ((32.75, -117.00, 33.00, -116.75), (137.0, 152.0)),
    "CA_La Jolla_297910_1903_62500_geo.tif": ((32.75, -117.25, 33.00, -117.00), (185.0, 189.0)),
    "CA_Escondido_297427_1901_62500_geo.tif": ((33.00, -117.25, 33.25, -117.00), (160.0, 170.0)),
    "CA_Cuyamaca_299308_1903_125000_geo.tif": ((32.50, -117.00, 33.00, -116.50), (132.0, 169.0))}
RESERVOIR_KM2 = 0.1               # smaller ones are left as they are
AROUND_LAKE_M = 1800.0

STREETS = ("motorway", "trunk", "primary", "secondary", "tertiary", "residential", "living_street", "unclassified")
STREET_REACH_M, GRADING_M = 120.0, 90.0   # ground this near streets is smoothed over this distance
FILL_ABOVE_M = 2.3                # old water and marsh higher than any tide is taken as filled
TIDAL_BELOW_M = 10.0              # nothing the tide reached is under ground higher than this

# Where jetties, dredging and a sewer outfall have changed the seafloor (south, west, north, east), and
# the distance (m) it is smoothed over there
REWORKED = {(32.615, -117.250, 32.690, -117.185): 700, (32.745, -117.285, 32.770, -117.245): 700,
            (32.659, -117.332, 32.683, -117.258): 220}
SPECKLED_BELOW_M = 750.0          # the sonar is noisy on the deepest floor
BAY_HALF_M, BAY_DEEP_M = 2600.0, 9.0   # water with no open circle this wide is bay, this deep at the most

# Mako for water, lightest at the shore; cividis for land; and the marshes as a soft edge between them
MAKO, LAND = sns.color_palette("mako", as_cmap=True), colormaps["cividis"]
SHALLOW, PALEST = MAKO(.64)[:3], MAKO(.95)[:3]
SAND = 0.6 * np.array(LAND(1.0)[:3]) + 0.4
LAND_TOP_M, SEA_DEEP_M = 620.0, 1150.0
RIVER_M, STREAM_OPACITY = 60.0, 0.45
TRACE_RGB, TRACE_OPACITY, VEIL_OPACITY = (1.0, .97, .88), 0.45, 0.06


def main():
    parser = poster_parser(__doc__, __file__, width=5300, cell=17.0, samples=48)
    parser.add_argument("--resin", action="store_true", help="fill the sea with clear resin")
    args = parser.parse_args()
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args)
    picture, _ = cut_out(Image.open(path))
    page = Page((24, 20), picture, "San Diego", SAN_DIEGO, 1769, "1769")
    save_print(page.finish(CREDIT), args.output_dir / "coast_1769.png")


def render(path, args):
    cell = args.cell
    dem, grid = elevation(VIEW, cell, SURVEY_DIR / f"dem_shore_{cell:g}m.tif", zoom=14 if cell < 16 else 13)
    survey = CoastSurvey(grid, dem)
    water, lakes, rivers = water_today(grid)
    ground, beds = without_dams(dem, lakes, grid)
    ground = without_streets(ground, grid)
    # Bays and marshes lie low, and what is high there was built. Creeks up the hillsides keep the ground's height
    covered = np.logical_or.reduce(list(survey.masks.values()))
    tidal = (dem < TIDAL_BELOW_M) | opened(covered, 60 / cell)
    ground = survey.shape_ground(ground, tidal)
    lines = old_rivers(survey, rivers, beds)
    river = grid.lines(lines, max(RIVER_M, 1.3 * cell))
    depth = depths(survey.masks["water"], grid)
    wet = join_creeks(survey, ground, river, tidal)

    filled = opened(filled_since(survey, dem, water), 40 / cell)
    layers = survey.layers() | {
        "streams": np.maximum(STREAM_OPACITY * stream_cover(ground, wet, river, grid), .8 * RIVER_OPACITY * river * ~wet),
        "rivers": river * wet, "depth": depth, "gone": ndimage.gaussian_filter((lakes | filled).astype(np.float32), 1.0)}
    ground = np.where(survey.masks["water"] & tidal, np.minimum(ground, -depth), ground).astype(np.float32)
    terrain = terrain_from_grid(ground, grid.tf, UTM, colors, layers, target_vertices=int(1.05 * dem.size))
    rows, cols = grid.shape
    render_perspective(terrain, path, args.width, round(args.width * .95), look_at=grid.tf * (cols / 2, rows / 2),
                       pitch=56, distance=2.42 * cols * cell, focal_length=74, exaggeration=EXAGGERATION,
                       samples=args.samples, sun_elevation=34, sun_azimuth=305, sun_intensity=.10, sky_strength=.16,
                       boundary_extension=True, resin_level=0.0 if args.resin else None)


def colors(z, water, flat, marsh, sand, channel, creeks, streams, rivers, depth, gone):
    rgb = LAND(.42 + .55 * np.clip(z / LAND_TOP_M, 0, 1) ** 0.7)[..., :3]
    sea = MAKO(.86 - .73 * np.clip(depth / SEA_DEEP_M, 0, 1) ** 0.45)[..., :3]
    for cover, color in ((0.5 * marsh, PALEST), (flat, PALEST), (sand, SAND), (streams, SHALLOW),
                         (np.maximum(water, channel), sea), (0.5 * creeks, SHALLOW), (rivers * (1 - water), SHALLOW)):
        rgb = paint(rgb, cover, color)
    outline = np.clip(4 * gone * (1 - gone), 0, 1) ** 2
    rgb = paint(rgb, np.maximum(TRACE_OPACITY * outline, VEIL_OPACITY * gone), TRACE_RGB)
    return (255 * np.clip(rgb, 0, 1)).astype(np.uint8)


def opened(mask, cells):
    """A mask without its parts narrower than about twice this many cells."""
    return ndimage.binary_opening(mask, iterations=max(1, round(cells)))


# Taking today away --------------------------------------------------------------------------------


def water_today(grid):
    """Masks of all water today and of the reservoirs, and the rivers as (name, UTM line)."""
    water, lakes, rivers = [], [], []
    table = overture(DATA_BOX, "base", "water", ["geometry", "subtype", "class", "names"], SURVEY_DIR / "water_wide")
    for row in table.to_pylist():
        name, shape = (row["names"] or {}).get("primary"), project_shapes(row["geometry"], UTM)
        if "Polygon" in shape.geom_type:
            water.append(shape)
            kept = row["subtype"] in ("reservoir", "lake") and row["class"] != "basin"
            if name and kept and shape.area > RESERVOIR_KM2 * 1e6:
                lakes.append(shape)
        elif "Line" in shape.geom_type and row["subtype"] == "river":
            rivers.append((name, shape))
    if not lakes or not rivers:
        raise RuntimeError("Overture has no reservoirs or no rivers here")
    return grid.burn(water), grid.burn(lakes), rivers


def without_dams(dem, lakes, grid):
    """The ground with its valleys back, and the river beds in them as UTM lines."""
    ground, beds = dem.copy(), []
    bodies, _ = ndimage.label(lakes, np.ones((3, 3)))
    pad = round(AROUND_LAKE_M / grid.cell)
    for k, box in enumerate(ndimage.find_objects(bodies), 1):
        if (bodies[box] == k).sum() * grid.cell ** 2 < RESERVOIR_KM2 * 1e6 / 2:
            continue
        rows, cols = (slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip(box, dem.shape))
        lake, part = bodies[rows, cols] == k, grid.window(rows, cols)
        row, col = ndimage.center_of_mass(lake)
        lon, lat = lonlat(*(part.tf * (col, row)))
        contours, streams = survey_ink(part, lat, lon)
        try:
            valley = drain_lake(ground[rows, cols], lake, grid.cell, contours, streams)
        except ValueError as error:
            print(f"Left as it is: the lake at {lat:.3f}, {lon:.3f}. {error}")
            continue
        ground[rows, cols] = valley.dem
        beds += [np.column_stack(part.tf * (bed[:, 1] + .5, bed[:, 0] + .5)) for bed in valley.beds if len(bed) > 3]
        print(f"Drained {lat:.3f}, {lon:.3f}: {valley.level - valley.foot:.0f} m deep, "
              f"{'no survey' if contours is None else 'from the survey'}")
    return ground, beds


def survey_ink(grid, lat, lon):
    """Contour and river ink from the old sheet that covers a place; (None, None) where there is none."""
    for name, (bounds, (east, north)) in SURVEYS.items():
        if bounds[0] <= lat < bounds[2] and bounds[1] <= lon < bounds[3]:
            shift = np.full(grid.shape, east), np.full(grid.shape, north)
            rgb = load_sheets([scan(name, bounds)], grid.tf, grid.shape, UTM, shift)
            paper = paper_color(rgb)
            return 3 * contour_ink(rgb, paper), 3 * water_ink(rgb, paper)
    return None, None


def without_streets(ground, grid):
    """The ground, smoothed where it was graded for streets."""
    table = overture(DATA_BOX, "transportation", "segment", ["geometry", "subtype", "class"], SURVEY_DIR / "streets_wide")
    chosen = np.isin(np.array(table["class"].to_pylist(), dtype=object), STREETS)
    lines = project_shapes(np.array(table["geometry"].to_pylist(), dtype=object)[chosen], UTM)
    near = ndimage.gaussian_filter(grid.burn(lines).astype(np.float32), STREET_REACH_M / grid.cell)
    built = np.clip(3 * near, 0, 1)
    return ground * (1 - built) + ndimage.gaussian_filter(ground, GRADING_M / grid.cell) * built


def filled_since(survey, dem, water):
    """Old water and marsh that stands too high today for any tide."""
    masks = survey.masks
    return (masks["water"] | masks["flat"] | masks["marsh"]) & ~water & (dem > FILL_ABOVE_M)


# Water of 1769 ------------------------------------------------------------------------------------


def old_rivers(survey, rivers, beds):
    """Today's rivers, with the beds of the drained valleys, and the San Diego River at its own mouth."""
    drained = shapely.union_all([shapely.LineString(bed).buffer(400) for bed in beds])
    lines = [survey.mouth, *beds]
    for name, line in rivers:
        if name == "San Diego River":
            line = survey.turned_to_mouth(line)
        parts = shapely.get_parts(shapely.difference(line, drained))
        lines += [shapely.get_coordinates(part) for part in parts if part.length > 0]
    return lines


def join_creeks(survey, ground, river, tidal):
    """Join up creeks that are narrower than the grid, so that they came out as loose cells.

    The river's own line needs no such cells: there they are taken away, and the dents they left in
    the ground are filled. Changes survey and ground, and returns the mask of all that is wet.
    """
    channel, water = survey.masks["channel"], survey.masks["water"]
    joined = ndimage.binary_closing(np.pad(channel, 2), np.ones((3, 3)), iterations=2)[2:-2, 2:-2]
    broad = ndimage.binary_opening(channel, np.ones((3, 3)))
    channel = survey.masks["channel"] = np.where(river > 0, broad, channel | joined & ~water)
    wet = survey.wet
    wet |= (river > 0) & ~channel & ndimage.binary_dilation(wet, iterations=2)
    ground[(river > 0) & wet & tidal & ~water & ~channel] = 0.4
    return wet


def depths(water, grid):
    """Depth of the water in metres: the surveyed floor of the ocean, and a gentle bowl in the bays.

    The bays have been dredged, so their floor today says little about 1769.
    """
    floor = seafloor_on(grid)
    if np.isnan(floor[water]).any():
        raise RuntimeError(f"The seafloor grid leaves {np.isnan(floor[water]).sum()} cells of water empty")
    floor = np.nan_to_num(floor)

    def smooth(metres):
        # From the water alone, so that the shore does not pull the floor up
        share = ndimage.gaussian_filter(water.astype(np.float32), metres / grid.cell)
        return ndimage.gaussian_filter(np.where(water, floor, 0), metres / grid.cell) / np.maximum(share, 1e-3)

    for (south, west, north, east), metres in REWORKED.items():
        box = grid.burn([shapely.box(*utm(south, west), *utm(north, east))])
        part = ndimage.gaussian_filter(box.astype(np.float32), 250 / grid.cell)
        floor = floor * (1 - part) + smooth(metres) * part
    calm = smooth(300)
    deep = np.clip((-calm - SPECKLED_BELOW_M) / 150, 0, 1)
    floor = floor * (1 - deep) + calm * deep
    # Open ocean is water that a circle of BAY_HALF_M fits in
    shore = ndimage.distance_transform_edt(np.pad(water, 1, mode="edge")).astype(np.float32)[1:-1, 1:-1] * grid.cell
    ocean = grid.distance(shore >= BAY_HALF_M) <= BAY_HALF_M
    ocean = ndimage.gaussian_filter(ocean.astype(np.float32), 200 / grid.cell)
    bay = BAY_DEEP_M * np.clip(shore / 600, 0, 1) ** 0.7
    return np.where(water, np.maximum(ocean * -floor + (1 - ocean) * bay, 0.3), 0).astype(np.float32)


if __name__ == "__main__":
    main()
