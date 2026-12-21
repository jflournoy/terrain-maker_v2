#!/usr/bin/env python
"""
San Diego's mountain roads, drawn the way the terrain shaped them.

Surveyed road lines look jittery at map scale. This map smooths each road by an amount set
by the ground: long calm curves across open country, true bends (slightly exaggerated)
where a canyon, hillside or pass dictated the line. See terrain_maker.terrain.road_styling.

Data (downloaded and cached):
- Elevation: AWS Terrain Tiles, zoom 12.
- Roads: Overture Maps transportation theme, derived from OpenStreetMap (ODbL).
  Needs pyarrow (``uv pip install "pyarrow<20"`` while the project is on NumPy 1).

Requires bpy. Usage:
    python examples/san_diego_mountain_roads.py
    python examples/san_diego_mountain_roads.py --no-render      # roads on a 2D hillshade
    python examples/san_diego_mountain_roads.py --compose-only   # redraw roads on the last render
"""

import argparse
import json
import sys
from pathlib import Path

import bpy  # noqa: F401
import numpy as np
import rasterio
import shapely
from matplotlib.colors import LightSource, LinearSegmentedColormap
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio import Affine
from rasterio.warp import Resampling, reproject
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "examples"))

from san_diego_drowned_coast import (  # noqa: E402
    ELEV_SCALE, MESH_SCALE_FACTOR, UTM_CRS, WEB_MERC_HALF, _bbox_grid_utm, _font,
    _image_affine, _lonlat_to_tile, _mosaic, geo_to_image)
from terrain_maker.terrain.core import (  # noqa: E402
    Terrain, clear_scene, flip_raster, render_scene_to_file, scale_elevation,
    setup_hdri_lighting, setup_render_settings)
from terrain_maker.terrain.materials import apply_colormap_material  # noqa: E402
from terrain_maker.terrain.road_styling import (  # noqa: E402
    find_passes, resample_line, route_centerlines, stylize_network)
from terrain_maker.terrain.scene_setup import (  # noqa: E402
    create_background_plane, frame_camera_to_objects)

BBOX = (32.52, -117.30, 33.22, -115.96)  # south, west, north, east
TILE_ZOOM = 12
CELL_M = 30.0
EDGE_M = 1300.0   # roads stop this far inside the DEM, so their side profiles stay on it
DATA_DIR = project_root / "data" / "san_diego_roads"

OVERTURE_RELEASE = "2026-12-16.0"
OVERTURE_ROOT = f"overturemaps-us-west-2/release/{OVERTURE_RELEASE}/theme=transportation/type=segment"
ROAD_CLASSES = ("motorway", "trunk", "primary", "secondary")

# Most important first: later roads are pinned to earlier ones where they meet
ROUTES = ([("US:I", r) for r in ("8", "5", "15", "805")]
          + [("US:CA", r) for r in ("78", "79", "94", "67", "52", "56", "125", "163", "54", "905",
                                    "75", "76", "188", "15")]
          + [("US:CA:CR", r) for r in ("S2", "S1", "S6", "S22", "S3")])

# Lightness rises steadily with height; hue stays muted so the roads own the warm colors
LAND_CMAP = LinearSegmentedColormap.from_list("backcountry", [
    (0.00, (0.17, 0.25, 0.27)), (0.35, (0.31, 0.38, 0.35)),
    (0.70, (0.55, 0.56, 0.47)), (1.00, (0.84, 0.81, 0.71))])
INTERSTATE_RGB = (255, 176, 74)
ROAD_RGB = (255, 232, 184)
CASING_RGB = (22, 18, 16)


def load_dem():
    """Elevation in metres on a north-up UTM grid, cached."""
    path = DATA_DIR / f"dem_z{TILE_ZOOM}_{CELL_M:.0f}m.tif"
    if not path.exists():
        s, w, n, e = BBOX
        x0, y0 = _lonlat_to_tile(w, n, TILE_ZOOM)
        x1, y1 = _lonlat_to_tile(e, s, TILE_ZOOM)
        mosaic = _mosaic(TILE_ZOOM, x0, y0, x1, y1).astype(np.float32)
        tile_m = 2 * WEB_MERC_HALF / 2 ** TILE_ZOOM
        src = Affine(tile_m / 256, 0, -WEB_MERC_HALF + x0 * tile_m,
                     0, -tile_m / 256, WEB_MERC_HALF - y0 * tile_m)
        tf, shape = _bbox_grid_utm(BBOX, CELL_M)
        dem = np.zeros(shape, np.float32)
        reproject(mosaic, dem, src_transform=src, src_crs="EPSG:3857",
                  dst_transform=tf, dst_crs=UTM_CRS, resampling=Resampling.bilinear)
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1], count=1,
                           dtype="float32", crs=UTM_CRS, transform=tf, compress="deflate") as dst:
            dst.write(dem, 1)
    with rasterio.open(path) as ds:
        return ds.read(1), ds.transform


def fetch_routes():
    """Numbered-route segments from Overture as {"network|ref": [[[lon, lat], ...], ...]}, cached."""
    path = DATA_DIR / f"routes_{OVERTURE_RELEASE}.json"
    if path.exists():
        return json.loads(path.read_text())
    import os
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from pyarrow import fs

    net = {"proxy_options": os.environ["HTTPS_PROXY"]} if "HTTPS_PROXY" in os.environ else {}
    s3 = fs.S3FileSystem(anonymous=True, region="us-west-2", **net)
    south, west, north, east = BBOX
    limits = {"xmin": (0, east), "xmax": (1, west), "ymin": (0, north), "ymax": (1, south)}

    def hits(info):
        md = pq.ParquetFile(s3.open_input_file(info.path)).metadata
        keep = []
        for g in range(md.num_row_groups):
            col = {md.row_group(g).column(i).path_in_schema: md.row_group(g).column(i).statistics
                   for i in range(md.num_columns)}
            if all(col[f"bbox.{k}"].max > v if low else col[f"bbox.{k}"].min < v
                   for k, (low, v) in limits.items()):
                keep.append(g)
        return info.path, keep

    print(f"  Reading Overture {OVERTURE_RELEASE} roads...")
    with ThreadPoolExecutor(16) as pool:
        found = [h for h in pool.map(hits, s3.get_file_info(fs.FileSelector(OVERTURE_ROOT))) if h[1]]
    wanted, routes = set(ROUTES), {}
    for file, groups in found:
        tb = pq.ParquetFile(s3.open_input_file(file)).read_row_groups(
            groups, columns=["geometry", "bbox", "class", "subclass", "routes"])
        keep = pc.is_in(tb["class"], pa.array(ROAD_CLASSES))
        for k, (low, v) in limits.items():
            f = pc.struct_field(tb["bbox"], k)
            keep = pc.and_(keep, pc.greater(f, v) if low else pc.less(f, v))
        for row in tb.filter(keep).to_pylist():
            if row["subclass"] == "link":
                continue
            for key in {(r["network"], r["ref"]) for r in row["routes"] or []} & wanted:
                routes.setdefault("|".join(key), []).append(
                    list(shapely.from_wkb(row["geometry"]).coords))
    missing = [r for r in ROUTES if "|".join(r) not in routes]
    if missing:
        raise RuntimeError(f"Overture {OVERTURE_RELEASE} has no segments here for {missing}")
    path.write_text(json.dumps(routes))
    return routes


def style_roads(dem, tf):
    """Centerlines for every route, styled as one network, with the passes on them."""
    routes = fetch_routes()
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    left, top = tf * (0, 0)
    right, bottom = tf * (dem.shape[1], dem.shape[0])
    frame = shapely.box(left + EDGE_M, bottom + EDGE_M, right - EDGE_M, top - EDGE_M)
    keys, lines = [], []
    for key in ROUTES:
        segs = [np.column_stack(to_utm.transform(*np.array(g).T)) for g in routes["|".join(key)]]
        clipped = shapely.intersection(shapely.union_all([shapely.LineString(g) for g in segs]), frame)
        parts = [np.array(p.coords) for p in getattr(clipped, "geoms", [clipped]) if p.length > 0]
        if not parts:
            continue
        for line in route_centerlines(parts, merge_m=70, min_length_m=3000):
            edge = shapely.LineString(line).distance(frame.exterior) < 200
            if edge and len(line) * 20 < 10_000:
                continue  # a stub that only clips the frame
            keys.append(key)
            lines.append(resample_line(line, 50))
    roads = stylize_network(lines, dem, tf)
    for key, road in zip(keys, roads):
        road["key"] = key
        road["passes"] = find_passes(road["surveyed"], dem, tf)
    return roads


def draw_roads(image, roads, to_xy, px_per_m, which="styled"):
    """Roads over a relief image, shaded by it so they sit in the ground rather than on it."""
    ss = 3
    w, h = image.size
    unit = 75 * px_per_m * ss   # one unit of line weight: 75 m on the ground
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    lum = ndimage.gaussian_filter(base.mean(axis=2), 1.5)
    local = lum / np.maximum(ndimage.gaussian_filter(lum, 60), 1)

    def layer(weights, pick):
        m = Image.new("L", (w * ss, h * ss))
        for road in roads:
            if not pick(road):
                continue
            stroke = shapely.LineString(np.asarray(to_xy(road[which])) * ss).buffer(weights(road) / 2)
            for part in getattr(stroke, "geoms", [stroke]):
                holes = Image.new("L", m.size)
                h_draw = ImageDraw.Draw(holes)
                h_draw.polygon(list(part.exterior.coords), fill=255)
                for ring in part.interiors:
                    h_draw.polygon(list(ring.coords), fill=0)
                m.paste(255, (0, 0), holes)
        return np.asarray(m.resize((w, h), Image.LANCZOS)).astype(np.float32)[..., None] / 255

    interstate = lambda r: r["key"][0] == "US:I"
    weight = lambda r: (5.2 if interstate(r) else 3.0) * unit
    shadow = layer(lambda r: weight(r) + 3.5 * unit, lambda r: True)
    shadow = ndimage.gaussian_filter(shadow, (2.5, 2.5, 0))
    out = base * (1 - 0.55 * shadow)
    casing = layer(lambda r: weight(r) + 1.8 * unit, lambda r: True)
    out = out * (1 - 0.8 * casing) + np.array(CASING_RGB) * 0.8 * casing
    shade = np.clip(0.55 + 0.45 * local, 0.72, 1.0)[..., None]
    for pick, rgb in ((lambda r: not interstate(r), ROAD_RGB), (interstate, INTERSTATE_RGB)):
        core = layer(weight, pick)
        out = out * (1 - core) + np.array(rgb) * shade * core
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def draw_passes(image, roads, to_xy, px_per_m):
    """The mapmaker's pass mark: two arcs facing across the road, with the elevation."""
    d = ImageDraw.Draw(image)
    size = 700 * px_per_m
    font = _font("Inter-Medium.otf", max(14, round(720 * px_per_m)))
    seen = []
    for road in roads:
        line = np.asarray(to_xy(road["styled"]))
        for p in road["passes"]:
            i = p["index"]
            c = line[i]
            if any(np.hypot(*(c - s)) < 4 * size for s in seen):
                continue
            seen.append(c)
            t = line[min(i + 8, len(line) - 1)] - line[max(i - 8, 0)]
            t = t / np.hypot(*t)
            n = np.array([-t[1], t[0]])
            u = np.linspace(-1, 1, 15)
            for side in (1, -1):
                arc = c + side * n * size * (0.55 + 0.5 * u[:, None] ** 2) + t * size * u[:, None]
                pts = [tuple(q) for q in arc]
                d.line(pts, fill=CASING_RGB, width=round(0.42 * size), joint="curve")
                d.line(pts, fill=(255, 255, 255), width=max(2, round(0.2 * size)), joint="curve")
            side = n if n[0] > 0 else -n
            d.text(tuple(c + side * size * 1.9), f"{p['elevation_m']:,.0f} m", font=font, fill="white",
                   anchor="lm", stroke_width=3, stroke_fill=CASING_RGB)


def land_colors(dem_scaled):
    t = np.clip(dem_scaled / ELEV_SCALE / 1900.0, 0, 1) ** 0.8
    return (LAND_CMAP(t)[..., :3] * 255).astype(np.uint8)


def render(dem, tf, args):
    terrain = Terrain(dem, tf, dem_crs=UTM_CRS)
    terrain.configure_for_target_vertices(args.target_vertices, method="average")
    terrain.add_transform(flip_raster(axis="horizontal"))
    terrain.add_transform(scale_elevation(scale_factor=ELEV_SCALE))
    terrain.apply_transforms()
    terrain.set_color_mapping(land_colors, source_layers=["dem"])
    clear_scene()
    mesh = terrain.create_mesh(scale_factor=MESH_SCALE_FACTOR, height_scale=args.height_scale,
                               center_model=True, boundary_extension=False)
    apply_colormap_material(mesh.data.materials[0], terrain_material="eggshell")
    camera = frame_camera_to_objects([mesh], width=args.width, height=args.height, padding=1.0)
    create_background_plane(camera, [mesh], color="#0B0F17", flat_color=True)
    setup_hdri_lighting(sun_elevation=args.sun_elevation, sun_rotation=args.sun_azimuth,
                        sun_intensity=args.sun_intensity, sky_strength=args.sky_strength, air_density=0.3)
    setup_render_settings(use_gpu=False, samples=args.samples, use_denoising=True,
                          denoiser="OPENIMAGEDENOISE")
    render_scene_to_file(output_path=args.output_dir / "roads_render.png", width=args.width,
                         height=args.height, file_format="PNG", color_mode="RGB", save_blend_file=False)
    s, w, n, e = BBOX
    anchors = []
    for lat in np.linspace(s + 0.1, n - 0.1, 3):
        for lon in np.linspace(w + 0.1, e - 0.1, 4):
            x, y = geo_to_image(terrain, mesh, camera, lat, lon)
            anchors.append({"lat": lat, "lon": lon, "x": x * args.width, "y": y * args.height})
    (args.output_dir / "anchors.json").write_text(json.dumps(anchors))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_roads")
    p.add_argument("--no-render", action="store_true", help="Draw on a 2D hillshade, without Blender")
    p.add_argument("--compose-only", action="store_true", help="Redraw the roads on the last render")
    p.add_argument("--target-vertices", type=float, default=3e6)
    p.add_argument("--height-scale", type=float, default=10.0)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--width", type=int, default=3200)
    p.add_argument("--height", type=int, default=1984)
    p.add_argument("--sun-elevation", type=float, default=32.0)
    p.add_argument("--sun-intensity", type=float, default=0.2)
    p.add_argument("--sky-strength", type=float, default=0.2)
    p.add_argument("--sun-azimuth", type=float, default=315.0)
    args = p.parse_args()
    args.target_vertices = int(args.target_vertices)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dem, tf = load_dem()
    roads = style_roads(dem, tf)
    for r in roads:
        shift = np.hypot(*(r["styled"] - r["surveyed"]).T)
        print(f"  {r['key'][1]:>4}  {50 * len(shift) / 1000:4.0f} km  dictated {r['control'].mean():4.0%}  "
              f"moved {np.median(shift):3.0f} m median, {shift.max():3.0f} m max  "
              f"passes {[round(q['elevation_m']) for q in r['passes']]}")

    if args.no_render:
        shade = LightSource(315, 35).hillshade(dem, vert_exag=2.5, dx=CELL_M, dy=CELL_M)
        rgb = land_colors(dem * ELEV_SCALE) * (0.35 + 0.8 * shade[..., None])
        relief = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        px_per_m = args.width / (dem.shape[1] * CELL_M)
        relief = relief.resize((args.width, round(dem.shape[0] * CELL_M * px_per_m)), Image.LANCZOS)
        inverse = ~tf

        def to_xy(xy):
            c, r = inverse * (xy[:, 0], xy[:, 1])
            return np.column_stack([c, r]) * CELL_M * px_per_m
    else:
        if not args.compose_only:
            render(dem, tf, args)
        relief = Image.open(args.output_dir / "roads_render.png").convert("RGB")
        geo_px, px_per_m = _image_affine(json.loads((args.output_dir / "anchors.json").read_text()))
        to_geo = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True)

        def to_xy(xy):
            lon, lat = to_geo.transform(xy[:, 0], xy[:, 1])
            return np.array([geo_px(a, o) for a, o in zip(lat, lon)])

    before = draw_roads(relief, roads, to_xy, px_per_m, which="surveyed")
    before.save(args.output_dir / "roads_surveyed.png")
    after = draw_roads(relief, roads, to_xy, px_per_m)
    draw_passes(after, roads, to_xy, px_per_m)
    after.save(args.output_dir / "roads_styled.png")
    print(f"Map: {args.output_dir / 'roads_styled.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
