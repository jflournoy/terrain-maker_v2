# Drowned coast WebGL viewer

A three.js page that shows the San Diego topo-bathymetry in 3D with a shoreline
that moves along the global sea-level curve as a time slider runs from 21,000 years ago to
today. The ground colors never change.

The terrain is not a fixed mesh. The page loads the elevation as an image and builds the
mesh on the GPU every frame: a quadtree of 32×32 patches, finer near the camera, whose
vertices are raised from the height texture in the vertex shader. Lighting is computed per
pixel from the full-resolution heights, so detail holds up however close you zoom.
Needs WebGL 2.

Generate the images and metadata beside the page, then serve the folder:

```bash
uv run python examples/san_diego_drowned_coast.py --heightmap-dir examples/web/drowned_coast
uv run python -m http.server -d examples/web/drowned_coast 8000
```

Files written by `Terrain.export_heightmap` (see `terrain_maker.terrain.web_export`):

- `heightmap.png`: heights in metres, terrarium-encoded (elev = R·256 + G + B/256 − 32768),
  north-up.
- `heightmap_color.png`: the color mapping at the same size.
- `heightmap.json`: size, CRS, transform and bounds.

The script adds `meta.json` with label positions (as fractions of the image), the sea-level
curve and the metres per pixel. All four files are generated, so they are not committed.
