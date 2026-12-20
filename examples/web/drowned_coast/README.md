# Drowned coast WebGL viewer

A three.js page that shows the San Diego topo-bathymetry in 3D with a sea surface that
rises along the global sea-level curve as a time slider moves from 21,000 years ago to
today.

Generate the model and metadata beside the page, then serve the folder:

```bash
uv run python examples/san_diego_drowned_coast.py --web-dir examples/web/drowned_coast
uv run python -m http.server -d examples/web/drowned_coast 8000
```

`terrain.glb` is written by `Terrain.export_glb`'s building blocks (`build_mesh` and
`web_export.mesh_to_glb`) at true vertical scale; the page applies vertical exaggeration
by scaling the model's y axis. `meta.json` holds the metres-to-model mapping, label
positions in glTF coordinates and the sea-level curve. Both are generated, so they are
not committed.
