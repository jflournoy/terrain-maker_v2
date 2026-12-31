# The Mist Trail in 3D

A three.js page of the trail from Happy Isles to the top of Nevada Fall. The trail is painted on the ground, the river is
a translucent sheet over its bed, and the strip below shows the climb: drag along it, or press Walk, to fly up the trail.

Write the data beside the page, then serve the folder:

```bash
uv run python examples/posters/mist_trail_web.py
uv run python -m http.server -d examples/web/mist_trail 8000
```

`--measure heart.csv` colors the trail by a CSV of metres along it and a measure, such as heart rate. The data files are
generated, so they are not committed.
