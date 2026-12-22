# Drowned coast WebGL viewer

A three.js page that shows the San Diego topo-bathymetry in 3D with a shoreline
that moves along the global sea-level curve as a time slider runs from 21,000 years ago to
today, then on to 2150 along San Diego's own IPCC projections, one per CO₂ path. A
last button shows the sea three million years ago, when CO₂ was near today's. The ground colors never
change. Each moment shows its CO₂, and a chart puts CO₂ and sea level side by side.

Tap the land to follow a drop of rain downhill to the sea, or press Rain for 500 at once.
With the sea lowered, the drops carry on across the exposed shelf.

"Compare futures" puts four CO₂ paths side by side for 2050, 2100 or 2150: flood maps of the coast from Oceanside to the border, the
buildings and main roads an average high tide reaches, San Diego's own rainfall and heat
projections, and the warming at which global tipping points could be crossed.

"Hundred-year storm" fills the dry channels with their estimated 1-in-100-year peak flow, small
creeks first. It needs `storm.png`, written after the heightmap by
`python examples/san_diego_river_whiplash.py --storm-dir examples/web/drowned_coast`.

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

The script adds three more:

- `meta.json`: label positions (as fractions of the image), metres per pixel, the sea-level
  and CO₂ curves, and the projections with their ranges. Sources are beside the constants
  in the script. Also what each 0.1 m of sea level rise reaches, counted from Overture Maps buildings
  and roads on the US side (needs pyarrow).
- `flow.png`: which neighbour rain runs to from each cell, from least-cost drainage on the
  same heights. Bare terrain only: no dams, pipes or soaking in.

- `barrier.png`: how much higher than a cell the sea must stand to get in, so low ground
  behind a levee or dune stays dry until the water can reach it.

Levels are changes from today's mean sea level, which is 0.76 m above the height data's zero
(NAVD88) at San Diego. From today on, shorelines are drawn at daily high tide unless you
untick it. Heights are good to about a metre and storms and waves are not included, so the 2100 shorelines are only a rough guide.

All these files are generated, so they are not committed.
