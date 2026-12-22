#!/usr/bin/env python
"""
No Other Way: twelve stretches of road around San Diego whose route the land decides.

A small map shows where they are; each close-up is a tilted block of terrain along one stretch,
turned so that the road runs across the picture.

Requires bpy, networkx, pyarrow and a network connection the first time. Usage:
    python examples/san_diego_no_other_way.py
    python examples/san_diego_no_other_way.py --only s6 cp     # re-render some close-ups
    python examples/san_diego_no_other_way.py --compose-only
"""

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import networkx as nx
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import shapely
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy.spatial import cKDTree

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "examples"))

import san_diego_mountain_roads as roads_map  # noqa: E402
from san_diego_drowned_coast import (  # noqa: E402
    MAIN_ROADS, OVERTURE_RELEASE, TILE_CACHE, UTM_CRS, _font)
from terrain_maker.terrain.color_mapping import shoreline_colormap  # noqa: E402
from terrain_maker.terrain.elevation_tiles import bbox_tiles, tile_block, tile_dem  # noqa: E402
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask  # noqa: E402
from terrain_maker.terrain.map_render import (  # noqa: E402
    MapImage, render_map, render_perspective, terrain_from_grid)
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.road_styling import grade_roads, resample_line, road_coverage  # noqa: E402

BBOX = (32.52, -117.33, 33.54, -115.96)   # south, west, north, east
DATA_DIR = project_root / "data" / "san_diego_no_other_way"
ELEV_SCALE = roads_map.ELEV_SCALE
EXAGGERATION = 3.6
PITCH = 47.0
BG, PAPER, MUTED = (13, 9, 17), (250, 240, 228), (184, 166, 174)
ROAD_RGB, WATER_RGB, RIVER_RGB, OTHER_RGB = (.08, .08, .10), (.36, .76, .72), (.45, .85, .80), (.3, .3, .32)


class Stretch(NamedTuple):
    road: str                     # "network|number", or a street name
    start: Tuple[float, float]    # lat, lon
    end: Tuple[float, float]
    title: str
    note: str
    flip: Optional[bool] = None   # which side to look from; None: the lower side
    river: Optional[str] = None   # a river to draw as a line
    aspect: float = 0.776         # picture height / width; above 1 the sides are cropped


STRETCHES = {
    "cp": Stretch("US:I|15", (33.405, -117.158), (33.482, -117.143), "Interstate 15",
                  "The gap that holds the Border Patrol checkpoint", flip=False),
    "mv": Stretch("US:I|8", (32.757, -117.225), (32.783, -117.085), "Interstate 8",
                  "Mission Valley, beside the San Diego River", river="San Diego River"),
    "mg": Stretch("Mission Gorge Road", (32.785, -117.095), (32.842, -117.01), "Mission Gorge Road",
                  "Through the hills with the San Diego River", river="San Diego River"),
    "tp": Stretch("North Torrey Pines Road", (32.9335, -117.2605), (32.893, -117.243), "N Torrey Pines Road",
                  "Over the lagoon and up to the mesa"),
    "sp": Stretch("US:CA|78", (33.09, -117.01), (33.045, -116.875), "Highway 78", "San Pasqual Valley to Ramona"),
    "s6": Stretch("US:CA:CR|S6", (33.283, -116.905), (33.325, -116.87), "South Grade Road, S6",
                  "Up Palomar Mountain", aspect=1.0),
    "s78": Stretch("US:CA|78", (33.0785, -116.602), (33.098, -116.475), "Highway 78",
                   "Banner Grade, Julian to the desert floor", flip=False),
    "s22": Stretch("US:CA:CR|S22", (33.205, -116.515), (33.252, -116.375), "Montezuma Grade, S22",
                   "Ranchita to Borrego Springs"),
    "s1": Stretch("US:CA:CR|S1", (32.84, -116.49), (32.96, -116.50), "Sunrise Highway, S1", "Along the Laguna crest"),
    "s3": Stretch("US:CA:CR|S3", (33.115, -116.375), (33.22, -116.335), "Yaqui Pass Road, S3",
                  "Between two desert valleys"),
    "s2": Stretch("US:CA:CR|S2", (33.03, -116.43), (32.90, -116.26), "Great Southern Overland, S2",
                  "Box Canyon and the old stage route"),
    "i8e": Stretch("US:I|8", (32.617, -116.17), (32.742, -115.985), "Interstate 8",
                   "In-Ko-Pah Gorge, down to the desert"),
}

to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
to_lonlat = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True)


def utm(geometry):
    return shapely.transform(geometry, lambda a: np.column_stack(to_utm.transform(a[:, 0], a[:, 1])))


class Features:
    """Main roads, water and named rivers around the stretches, in UTM."""

    def __init__(self):
        def get(theme, kind, columns):
            return download_overture(BBOX, theme, kind, columns, OVERTURE_RELEASE,
                                     DATA_DIR / f"{kind}_{OVERTURE_RELEASE}.parquet")

        table = get("transportation", "segment", ["geometry", "class", "subclass", "routes", "names"])
        self.lines, self.tags = [], []
        for road in table.filter(pc.is_in(table["class"], value_set=pa.array(MAIN_ROADS))).to_pylist():
            if road["subclass"] == "link":
                continue
            self.lines.append(utm(shapely.from_wkb(road["geometry"])))
            self.tags.append({f"{r['network']}|{r['ref']}" for r in road["routes"] or []}
                             | {(road["names"] or {}).get("primary")})
        self.road_index = shapely.STRtree(self.lines)
        self.water, self.rivers = [], {}
        for body in get("base", "water", ["geometry", "subtype", "names"]).to_pylist():
            geometry = utm(shapely.from_wkb(body["geometry"]))
            if geometry.geom_type in ("Polygon", "MultiPolygon"):
                if body["subtype"] in ("ocean", "lake", "reservoir", "river", "water"):
                    self.water.append(geometry)
            elif body["names"]:
                self.rivers.setdefault(body["names"]["primary"], []).append(geometry)
        self.water_index = shapely.STRtree(self.water)

    def route(self, stretch):
        """The road from start to end as an (n, 2) line, one point every 20 m.

        Overture splits roads where they meet others; ends within 80 m of each other are joined,
        at a cost, so that the shortest path uses such a jump only where there is a real gap.
        """
        graph = nx.Graph()
        for line, tags in zip(self.lines, self.tags):
            if stretch.road in tags:
                xy = shapely.get_coordinates(line)
                a, b = (tuple(np.round(p)) for p in (xy[0], xy[-1]))
                if not graph.has_edge(a, b) or graph[a][b]["weight"] > line.length:
                    graph.add_edge(a, b, weight=line.length, xy=xy)
        if not graph:
            raise RuntimeError(f"Overture {OVERTURE_RELEASE} has no road tagged {stretch.road!r} here")
        nodes = np.array(graph.nodes)
        for i, j in cKDTree(nodes).query_pairs(80):
            a, b = tuple(nodes[i]), tuple(nodes[j])
            if not graph.has_edge(a, b):
                graph.add_edge(a, b, weight=300, xy=nodes[[i, j]])
        ends = []
        for lat, lon in (stretch.start, stretch.end):
            away = np.hypot(*(nodes - to_utm.transform(lon, lat)).T)
            ends.append(tuple(nodes[away.argmin()]))
        path = nx.shortest_path(graph, *ends, weight="weight")
        parts = []
        for a, b in zip(path[:-1], path[1:]):
            xy = graph[a][b]["xy"]
            parts.append(xy if np.hypot(*(xy[0] - a)) < np.hypot(*(xy[-1] - a)) else xy[::-1])
        return resample_line(np.vstack(parts), 20.0)


def block_grid(route, cells, flip):
    """Transform and shape of a grid along a route: x from its start to its end, or the reverse."""
    chord = np.hypot(*(route[-1] - route[0]))
    along = (route[-1] - route[0]) / chord * (-1 if flip else 1)
    across = np.array([-along[1], along[0]])
    x, y = (route - route[0]) @ along, (route - route[0]) @ across
    x0, x1 = x.min() - 0.07 * chord, x.max() + 0.07 * chord
    depth = max(np.ptp(y) + 0.2 * chord, 0.58 * (x1 - x0))
    y1 = (y.min() + y.max() + depth) / 2
    cell = ((x1 - x0) * depth / cells) ** 0.5
    corner = route[0] + along * x0 + across * y1
    tf = Affine(along[0] * cell, -across[0] * cell, corner[0], along[1] * cell, -across[1] * cell, corner[1])
    return tf, (int(depth / cell), int((x1 - x0) / cell)), cell


def block_dem(tf, shape, cell):
    corners = np.array([tf * p for p in ((0, 0), (shape[1], 0), (shape[1], shape[0]), (0, shape[0]))])
    lon, lat = to_lonlat.transform(*corners.T)
    zoom = 12 if cell > 28 else 13 if cell > 14 else 14
    tiles = tile_block(zoom, *bbox_tiles((lat.min() - .01, lon.min() - .01, lat.max() + .01, lon.max() + .01), zoom),
                       TILE_CACHE)
    dem = np.full(shape, np.nan, np.float32)
    reproject(tiles.data, dem, src_transform=tiles.transform, src_crs=tiles.crs, dst_transform=tf, dst_crs=UTM_CRS,
              dst_nodata=np.nan, resampling=Resampling.average if cell > 20 else Resampling.bilinear)
    return dem, shapely.Polygon(corners)


def paint(rgb, cover, color, opacity=1.0):
    part = opacity * np.clip(cover, 0, 1)[..., None]
    return rgb * (1 - part) + np.array(color) * part


def render_close_up(name, features, path, width, samples, cells):
    """Render one stretch and return its road and straight-line lengths in km."""
    stretch = STRETCHES[name]
    route = features.route(stretch)
    chord = np.hypot(*(route[-1] - route[0]))
    for flip in (False, True) if stretch.flip is None else (stretch.flip,):
        tf, shape, cell = block_grid(route, cells, flip)
        dem, outline = block_dem(tf, shape, cell)
        if np.nanmean(dem[shape[0] // 2:]) <= np.nanmean(dem[:shape[0] // 2]):
            break   # the lower side is nearest the camera

    # From here on, a north-up grid with its own metres: the camera looks along its y axis
    local = Affine(cell, 0, 0, 0, -cell, shape[0] * cell)
    frame = shapely.box(3 * cell, 3 * cell, (shape[1] - 3) * cell, (shape[0] - 3) * cell)

    def to_local(geometry):
        def move(a):
            col, row = ~tf * a.T
            return np.column_stack(local * (col, row))
        return shapely.transform(geometry, move)

    def clip(line):
        part = shapely.intersection(to_local(line), frame)
        return [resample_line(shapely.get_coordinates(g), 20.0) for g in getattr(part, "geoms", [part]) if g.length > 40]

    main, others = clip(shapely.LineString(route)), []
    for i in features.road_index.query(outline):
        (main if stretch.road in features.tags[i] else others).extend(clip(features.lines[i]))
    river = [xy for line in features.rivers.get(stretch.river, []) for xy in clip(line)]
    if stretch.river and not river:
        raise RuntimeError(f"No {stretch.river} near {stretch.title}")
    water = [to_local(shapely.make_valid(features.water[i])) for i in features.water_index.query(outline)]
    road_m = max(chord / 130, 2.2 * cell)

    def cover(lines, line_m):
        return road_coverage(lines, [line_m] * len(lines), local, shape)

    graded = grade_roads(dem, local, main, width_m=road_m, shoulder_m=road_m, max_cut_m=25)
    layers = {"water": (rasterize(water, out_shape=shape, transform=local) if water else np.zeros(shape)).astype(np.float32),
              "others": cover(others, 0.28 * road_m), "river": cover(river, 0.9 * road_m), "main": cover(main, road_m)}

    def colors(z, water, others, river, main):
        rgb = shoreline_colormap(z / ELEV_SCALE, np.zeros(z.shape), **roads_map.COLORS) / 255.0
        rgb = paint(paint(rgb, water, WATER_RGB), others, OTHER_RGB, 0.35)
        return (paint(paint(rgb, river, RIVER_RGB), main, ROAD_RGB) * 255).astype(np.uint8)

    terrain = terrain_from_grid(graded, local, UTM_CRS, colors, layers, target_vertices=int(1.1 * dem.size),
                                elevation_scale=ELEV_SCALE)
    # Aim at the middle of the block's surface rather than of its sea level
    lift, tilt, across = float(np.median(dem)) * EXAGGERATION, np.radians(PITCH), shape[1] * cell
    render_perspective(terrain, path, width, round(width * stretch.aspect),
                       look_at=(across / 2, shape[0] * cell / 2 + lift / np.tan(tilt)), pitch=PITCH,
                       distance=2.6 * across + lift / np.sin(tilt), focal_length=74,
                       height_scale=EXAGGERATION / (cell * 100 * ELEV_SCALE), samples=samples, sun_elevation=34,
                       sun_azimuth=300, sun_intensity=.10, sky_strength=.17, boundary_extension=True)
    return {"road_km": round(20 * len(route) / 1000, 1), "line_km": round(chord / 1000, 1)}


def render_overview(features, path, width, samples):
    """The small map, with nothing on it but the chosen stretches."""
    dem, tf, _ = tile_dem(BBOX, 12, UTM_CRS, 40.0, TILE_CACHE, resampling=Resampling.average,
                          path=DATA_DIR / "dem_40m.tif")
    sea = detect_ocean_mask(dem, 1.0, borders=("left",), min_island_cells=3000).astype(np.float32)
    routes = [features.route(s) for s in STRETCHES.values()]
    graded = grade_roads(np.where(sea > 0, 0, dem), tf, routes, width_m=300, shoulder_m=150, max_cut_m=30)
    layers = {"roads": road_coverage(routes, [520.0] * len(routes), tf, dem.shape), "sea": sea}

    def colors(z, roads, sea):
        return (paint(shoreline_colormap(z / ELEV_SCALE, sea, **roads_map.COLORS) / 255.0, roads, (.07, .06, .09))
                * 255).astype(np.uint8)

    terrain = terrain_from_grid(graded, tf, UTM_CRS, colors, layers, target_vertices=6_000_000, elevation_scale=ELEV_SCALE)
    render_map(terrain, path, width, round(width * dem.shape[0] / dem.shape[1]), height_scale=7.5, samples=samples,
               sun_elevation=42, sun_azimuth=315, sun_intensity=.09, sky_strength=.15)


def compose(folder, stretches, width=4500):
    """Title and overview on top, then the close-ups three to a row."""
    margin, gap, columns, caption = 170, 90, 3, 300
    cell_w = (width - 2 * margin - (columns - 1) * gap) // columns
    blocks = []
    for name in STRETCHES:
        image = np.asarray(Image.open(folder / f"{name}.png").convert("RGB"))
        rows, cols = np.nonzero(image.max(axis=2) > 14)
        image = Image.fromarray(image[rows.min():rows.max() + 1, cols.min():cols.max() + 1])
        image = image.resize((cell_w, round(image.height * cell_w / image.width)), Image.LANCZOS)
        blocks.append((image, Image.fromarray((np.asarray(image).max(axis=2) > 14).astype(np.uint8) * 255)))
    overview = Image.open(folder / "overview.png").convert("RGB")
    ground = MapImage.load(folder / "overview.map.json")
    map_w = 2350
    k = map_w / overview.width
    overview = overview.resize((map_w, round(overview.height * k)), Image.LANCZOS)
    heights = [max(b.height for b, _ in blocks[i:i + columns]) for i in range(0, len(blocks), columns)]
    map_x, map_y = width - margin - map_w, 170
    top = map_y + overview.height + 140
    poster = Image.new("RGB", (width, top + sum(heights) + len(heights) * caption + 170), BG)
    poster.paste(overview, (map_x, map_y))

    def font(name, size):
        return _font(f"Inter{name}.otf", size)

    veil = Image.new("RGBA", poster.size)
    d = ImageDraw.Draw(veil)
    for i, name in enumerate(STRETCHES):
        x, y = np.array(ground.lonlat(*to_lonlat.transform(*stretches[name]["middle"]))) * k + (map_x + 52, map_y - 40)
        d.ellipse([x - 30, y - 30, x + 30, y + 30], fill=(*BG, 120))
        d.text((x, y), str(i + 1), font=font("-SemiBold", 38), fill=(*PAPER, 215), anchor="mm")
    poster.paste(veil, mask=veil)
    d = ImageDraw.Draw(poster)
    d.text((margin, 150), "NO\nOTHER\nWAY", font=font("Display-Bold", 430), fill=PAPER, spacing=10)
    d.text((margin + 8, 1650), "Around San Diego, the land\ndecides where the road goes.", font=font("-Light", 92),
           fill=PAPER, spacing=26)
    y = top
    for row, height in enumerate(heights):
        for col in range(columns):
            i = row * columns + col
            (name, s), (block, mask), x = list(STRETCHES.items())[i], blocks[i], margin + col * (cell_w + gap)
            poster.paste(block, (x, y + height - block.height), mask)
            base = y + height + 34
            d.text((x, base), str(i + 1), font=font("-Light", 66), fill=MUTED)
            d.text((x + 100, base), s.title, font=font("-SemiBold", 58), fill=PAPER)
            d.text((x + 100, base + 76), s.note, font=font("-Regular", 44), fill=PAPER)
            d.text((x + 100, base + 134), f"{stretches[name]['road_km']} km of road, {stretches[name]['line_km']} km in a "
                   "straight line", font=font("-Light", 44), fill=MUTED)
        y += height + caption
    d.text((margin, poster.height - 130), f"Close-ups face different ways; their heights are ×{EXAGGERATION}. Roads are drawn "
           "wider than life. Data: Overture Maps, Terrain Tiles.", font=font("-Regular", 38), fill=MUTED)
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_no_other_way")
    p.add_argument("--compose-only", action="store_true", help="Lay out the last renders again")
    p.add_argument("--only", nargs="+", choices=[*STRETCHES, "overview"], help="Render just these again")
    p.add_argument("--close-up-width", type=int, default=1700)
    p.add_argument("--overview-width", type=int, default=2400)
    p.add_argument("--cells", type=float, default=2.6e6, help="Grid cells in each close-up")
    p.add_argument("--samples", type=int, default=40)
    args = p.parse_args()
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    facts = folder / "stretches.json"
    stretches = json.loads(facts.read_text()) if facts.exists() else {}
    if not args.compose_only:
        features = Features()
        for name in args.only or [*STRETCHES, "overview"]:
            if name == "overview":
                render_overview(features, folder / "overview.png", args.overview_width, args.samples)
                continue
            route = features.route(STRETCHES[name])
            stretches[name] = {"middle": route[len(route) // 2].tolist(), **render_close_up(
                name, features, folder / f"{name}.png", args.close_up_width, args.samples, args.cells)}
            facts.write_text(json.dumps(stretches, indent=1))
            print(f"  {name}: {stretches[name]}", flush=True)
    missing = [n for n in [*STRETCHES, "overview"] if not (folder / f"{n}.png").exists()]
    if missing:
        print(f"Still to render before the poster can be laid out: {missing}")
        return 0
    poster = compose(folder, stretches)
    out = folder / "san_diego_no_other_way.png"
    poster.save(out)
    print(f"Poster: {out} {poster.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
