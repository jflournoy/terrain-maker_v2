#!/usr/bin/env python
"""
San Diego's mountain roads, drawn the way the terrain shaped them.

Surveyed road lines look jittery at map scale. This map smooths each road by an amount set
by the ground: long calm curves across open country, true bends (slightly exaggerated)
where a canyon, hillside or pass dictated the line, and nearly the surveyed line where a
road winds up a grade. Roads are graded into the terrain and colored on the mesh, so the
render's light falls on them. See terrain_maker.terrain.road_styling.

Data (downloaded and cached):
- Elevation: AWS Terrain Tiles, zoom 12.
- Roads: Overture Maps transportation theme, derived from OpenStreetMap (ODbL).
  Needs pyarrow (``uv pip install "pyarrow<20"`` while the project is on NumPy 1).

Requires bpy. Usage:
    python examples/san_diego_mountain_roads.py
    python examples/san_diego_mountain_roads.py --no-render      # roads on a 2D hillshade
    python examples/san_diego_mountain_roads.py --compose-only   # redraw the summit labels on the last render
"""

import argparse
import json
import sys
from pathlib import Path

import bpy  # noqa: F401
import numpy as np
import rasterio
from scipy import ndimage
import shapely
from matplotlib.colors import LightSource, LinearSegmentedColormap
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio import Affine
from rasterio.warp import Resampling, reproject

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
    find_passes, grade_roads, resample_line, road_coverage, route_centerlines, stylize_network)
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

# Half the carriageway gap to close, by class. Two-lane roads need little, and a larger
# value would fuse their switchbacks.
MERGE_M = {"motorway": 70.0, "trunk": 70.0, "primary": 25.0, "secondary": 25.0}
SPACING_M = 25.0
STYLE = {"open_m": 5000.0, "round_m": 1000.0, "exaggerate": 0.25}

# Most important first: later roads are pinned to earlier ones where they meet
ROUTES = ([("US:I", r) for r in ("8", "5", "15", "805")]
          + [("US:CA", r) for r in ("78", "79", "94", "67", "52", "56", "125", "163", "54", "905",
                                    "75", "76", "188", "15")]
          + [("US:CA:CR", r) for r in ("S2", "S1", "S6", "S22", "S3")])

# The landscape is the subject. Lightness rises steadily with height, while hue runs from
# pale sage at the shore through gold to warm cream peaks. All land is bright and only the
# sea is dark; the roads are a quiet gray.
LAND_CMAP = LinearSegmentedColormap.from_list("backcountry", [
    (0.00, (0.50, 0.68, 0.56)), (0.20, (0.62, 0.74, 0.54)), (0.42, (0.80, 0.78, 0.52)),
    (0.65, (0.92, 0.78, 0.54)), (0.82, (0.96, 0.84, 0.68)), (1.00, (0.99, 0.95, 0.88))])
SEA_RGB = (0.07, 0.20, 0.30)
INTERSTATE_RGB = (0.36, 0.36, 0.37)
ROAD_RGB = (0.42, 0.42, 0.43)
ROAD_ALPHA = 0.85
INTERSTATE_M, ROAD_M = 170.0, 105.0   # drawn widths on the ground
HALO_RGB = (22, 18, 16)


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
    """Numbered-route segments from Overture, cached.

    Returns {"network|ref": [{"class": str, "line": [[lon, lat], ...]}, ...]}.
    """
    path = DATA_DIR / f"segments_{OVERTURE_RELEASE}.json"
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
                    {"class": row["class"], "line": list(shapely.from_wkb(row["geometry"]).coords)})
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
        parts, merge = [], []
        for seg in routes["|".join(key)]:
            line = shapely.LineString(np.column_stack(to_utm.transform(*np.array(seg["line"]).T)))
            clipped = shapely.intersection(line, frame)
            for p in getattr(clipped, "geoms", [clipped]):
                if p.length > 0:
                    parts.append(np.array(p.coords))
                    merge.append(MERGE_M[seg["class"]])
        if not parts:
            continue
        for line in route_centerlines(parts, merge_m=merge, cell_m=10.0, min_length_m=3000):
            edge = shapely.LineString(line).distance(frame.exterior) < 200
            if edge and shapely.LineString(line).length < 10_000:
                continue  # a stub that only clips the frame
            keys.append(key)
            lines.append(resample_line(line, SPACING_M))
    roads = stylize_network(lines, dem, tf, **STYLE)
    for key, road in zip(keys, roads):
        road["key"] = key
        road["passes"] = find_passes(road["surveyed"], dem, tf)
    return roads


def road_layers(roads, dem, tf, which):
    """The DEM with roads graded into it, and how much of each cell minor and major roads cover."""
    lines = [r[which] for r in roads]
    graded = grade_roads(dem, tf, lines, width_m=ROAD_M, shoulder_m=110.0, max_cut_m=35.0)
    cover = {}
    for name, major in (("minor", False), ("major", True)):
        chosen = [r for r in roads if (r["key"][0] == "US:I") == major]
        # Thinner on winding climbs, so close switchbacks stay apart
        width = [(INTERSTATE_M if major else ROAD_M) * (1 - 0.3 * r["winding"]) for r in chosen]
        cover[name] = road_coverage([r[which] for r in chosen], width, tf, dem.shape)
    # The desert floor dips below sea level too, so the sea is what joins the west edge
    water, _ = ndimage.label(dem <= 1.0)
    edge = np.unique(water[:, 0])
    sea = np.isin(water, edge[edge > 0])
    # The surf zone in the tiles is speckled; specks of "land" under 2 km2 join the sea
    land, _ = ndimage.label(~sea)
    sea |= (np.bincount(land.ravel())[land] * CELL_M ** 2 < 2e6)
    cover["sea"] = sea.astype(np.float32)
    return graded, cover


def map_colors(dem_scaled, minor, major, sea):
    """Land by elevation, with roads as a gray tint of the ground they cross."""
    t = np.clip(dem_scaled / ELEV_SCALE / 1900.0, 0, 1) ** 0.8
    rgb = LAND_CMAP(t)[..., :3]
    a = np.clip(sea, 0, 1)[..., None]
    rgb = rgb * (1 - a) + np.array(SEA_RGB) * a
    for cover, tint in ((minor, ROAD_RGB), (major, INTERSTATE_RGB)):
        a = ROAD_ALPHA * np.clip(cover, 0, 1)[..., None]
        rgb = rgb * (1 - a) + np.array(tint) * a
    return (rgb * 255).astype(np.uint8)


def draw_summits(image, roads, to_xy, px_per_m):
    """A small dot and the elevation where a road tops a pass."""
    veil = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(veil)
    r = 130 * px_per_m
    font = _font("Inter-Medium.otf", max(13, round(560 * px_per_m)))
    seen = []
    for road in roads:
        line = np.asarray(to_xy(road["styled"]))
        for p in road["passes"]:
            i = p["index"]
            c = line[i]
            if any(np.hypot(*(c - s)) < 3000 * px_per_m for s in seen):
                continue
            seen.append(c)
            t = line[min(i + 16, len(line) - 1)] - line[max(i - 16, 0)]
            n = np.array([-t[1], t[0]]) / np.hypot(*t)
            n = n if n[0] > 0 else -n
            d.ellipse([*(c - r), *(c + r)], fill=(255, 250, 240, 235), outline=(*HALO_RGB, 160))
            d.text(tuple(c + n * 420 * px_per_m), f"{p['elevation_m']:,.0f} m", font=font,
                   fill=(255, 250, 240, 215), anchor="lm", stroke_width=2, stroke_fill=(*HALO_RGB, 120))
    image.paste(veil, (0, 0), veil)


def render(dem, layers, tf, args, color_func=map_colors, bbox=BBOX, name="roads_render.png"):
    """Render dem from above, colored by color_func(dem, *layers), and save label anchors."""
    terrain = Terrain(dem, tf, dem_crs=UTM_CRS)
    terrain.configure_for_target_vertices(args.target_vertices, method="average")
    terrain.add_transform(flip_raster(axis="horizontal"))
    terrain.add_transform(scale_elevation(scale_factor=ELEV_SCALE))
    terrain.apply_transforms()
    for key, layer in layers.items():
        terrain.add_data_layer(key, layer, tf, crs=UTM_CRS, target_layer="dem")
    terrain.set_color_mapping(color_func, source_layers=["dem", *layers])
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
    render_scene_to_file(output_path=args.output_dir / name, width=args.width,
                         height=args.height, file_format="PNG", color_mode="RGB", save_blend_file=False)
    s, w, n, e = bbox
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
    p.add_argument("--compose-only", action="store_true", help="Redraw the summit labels on the last render")
    p.add_argument("--target-vertices", type=float, default=6e6)
    p.add_argument("--height-scale", type=float, default=10.0)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--width", type=int, default=3200)
    p.add_argument("--height", type=int, default=1984)
    p.add_argument("--sun-elevation", type=float, default=42.0)
    p.add_argument("--sun-intensity", type=float, default=0.12)
    p.add_argument("--sky-strength", type=float, default=0.2)
    p.add_argument("--sun-azimuth", type=float, default=315.0)
    args = p.parse_args()
    args.target_vertices = int(args.target_vertices)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dem, tf = load_dem()
    roads = style_roads(dem, tf)
    for r in roads:
        shift = np.hypot(*(r["styled"] - r["surveyed"]).T)
        print(f"  {r['key'][1]:>4}  {SPACING_M * len(shift) / 1000:4.0f} km  dictated {r['control'].mean():4.0%}  "
              f"moved {np.median(shift):3.0f} m median, {shift.max():3.0f} m max  "
              f"passes {[round(q['elevation_m']) for q in r['passes']]}")

    def finish(relief, to_xy, px_per_m, name):
        draw_summits(relief, roads, to_xy, px_per_m)
        relief.save(args.output_dir / name)
        print(f"Map: {args.output_dir / name}")

    if args.no_render:
        px_per_m = args.width / (dem.shape[1] * CELL_M)
        inverse = ~tf

        def to_xy(xy):
            c, r = inverse * (xy[:, 0], xy[:, 1])
            return np.column_stack([c, r]) * CELL_M * px_per_m

        for which in ("surveyed", "styled"):
            graded, cover = road_layers(roads, dem, tf, which)
            shade = LightSource(300, 30).hillshade(graded, vert_exag=3, dx=CELL_M, dy=CELL_M)
            rgb = map_colors(graded * ELEV_SCALE, cover["minor"], cover["major"], cover["sea"]) * (0.35 + 0.8 * shade[..., None])
            relief = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
            relief = relief.resize((args.width, round(dem.shape[0] * CELL_M * px_per_m)), Image.LANCZOS)
            finish(relief, to_xy, px_per_m, f"preview_{which}.png")
        return 0

    if not args.compose_only:
        graded, cover = road_layers(roads, dem, tf, "styled")
        render(graded, cover, tf, args)
    relief = Image.open(args.output_dir / "roads_render.png").convert("RGB")
    geo_px, px_per_m = _image_affine(json.loads((args.output_dir / "anchors.json").read_text()))
    to_geo = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True)

    def to_xy(xy):
        lon, lat = to_geo.transform(xy[:, 0], xy[:, 1])
        return np.array([geo_px(a, o) for a, o in zip(lat, lon)])

    finish(relief, to_xy, px_per_m, "roads_map.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
