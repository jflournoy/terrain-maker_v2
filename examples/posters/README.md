# San Diego in eight prints

Each script makes one print, at a standard size, in a shared look. They need `bpy` and `pyarrow`, and
download their data the first time. A full render takes many minutes; every script's `--help` shows a
quick draft.

The maps are seen from straight above, but from a camera, as in an aerial photograph: high ground leans
outward and spills over the edges. That is the library's `render_overhead`.
Roads, rivers, borders and routes are painted into the mesh with `road_coverage`, so they take the light
and the shape of the ground. Points of light glow in the mesh as well. Only words and
signs are added to the finished image.

Every map is one more look at the same ground at another time. So every sheet has one line of time at
its foot, from 500 million years ago to today, with a mark where that map belongs. The shape on it is
the land by the age of its rock, in one color for each kind of rock. The line is at the same height
on every size: hang the prints with their bottoms level, and it goes on from one to the next.

**New here? Start with [`place_to_print.py`](place_to_print.py)**, which takes any place on Earth from
its edges to a finished print, lakes and rivers included, in one short page of code:

```bash
python examples/posters/place_to_print.py "Grand Canyon" 35.95 -112.29 36.36 -111.7
```

![Grand Canyon](../../docs/images/posters/grand_canyon.jpg)

| | |
|:---:|:---:|
| ![](../../docs/images/posters/drowned_coast.jpg)<br>[`drowned_coast.py`](drowned_coast.py)<br>The coast of 20,000 years ago, from sonar | ![](../../docs/images/posters/the_way_through.jpg)<br>[`the_way_through.py`](the_way_through.py)<br>How the land shapes 24 stretches of road |
| ![](../../docs/images/posters/two_raindrops.jpg)<br>[`two_raindrops.py`](two_raindrops.py)<br>Two drops land side by side and end far apart | ![](../../docs/images/posters/river_whiplash.jpg)<br>[`river_whiplash.py`](river_whiplash.py)<br>Where a big storm's water goes |
| ![](../../docs/images/posters/coast_1769.jpg)<br>[`coast_1769.py`](coast_1769.py)<br>The land before dams, fill and streets | ![](../../docs/images/posters/wetlands_1769.jpg)<br>[`wetlands_1769.py`](wetlands_1769.py)<br>Its bays, tidal flats and marshes |
| ![](../../docs/images/posters/city_1904.jpg)<br>[`city_1904.py`](city_1904.py)<br>An old survey draped on today's ground | ![](../../docs/images/posters/city_1953.jpg)<br>[`city_1953.py`](city_1953.py)<br>The survey of 1952–55, with the city in rose |

[`warm_coast.py`](warm_coast.py) is a companion to The Drowned Coast: the coast of 3 million years ago,
reconstructed from the seabed rocks of that time and the rise of the land since.

![The Warm Coast](../../docs/images/posters/warm_coast.jpg)

[`mist_trail.py`](mist_trail.py) unrolls a walk, from Happy Isles to the top of Half Dome, or to Nevada Fall with
`--to nevada-fall`. `--keep` sets how much the trail still wanders: only its long, slow turns are taken out. The land
is cut out as a solid block and seen from a little to the right, so that its wall shows the height.

[`mist_trail_back.py`](mist_trail_back.py) looks back down it from over Nevada Fall, and
[`mist_trail_web.py`](mist_trail_web.py) writes the data of a [3D page](../web/mist_trail) of it.

![The Mist Trail](../../docs/images/posters/mist_trail.jpg)

[`ecoregions.py`](ecoregions.py) lays the ecoregions that scientists drew, in white, over kinds of place that
clustering found on its own: 186 of them in California, from 27 measures of climate, soil, terrain, plants and rock.
The colors are all from the viridis family, one stretch of a scale for each family of places. `--state 1` makes the
map of the whole state.

| | |
|:---:|:---:|
| ![](../../docs/images/posters/ecoregions.jpg)<br>San Diego to the Salton Sea | ![](../../docs/images/posters/ecoregions_california.jpg)<br>California |

[`snow_days.py`](snow_days.py) shows where to sled and ski within four hours of Detroit, and when. The big map is
the library's sledding score: snow times slope times how long the snow stays, so that failing at any one of them sinks
it. Below are the days with snow in each month, and each of 43 winters day by day, from NOAA's model.

![Snow Days](../../docs/images/posters/snow_days.jpg)

And one from Ontario, [`canoe_lake.py`](canoe_lake.py): the lakes of Algonquin Park, on Canada's lidar.

![Canoe Lake](../../docs/images/posters/canoe_lake.jpg)

[`mountain_roads.py`](mountain_roads.py) is a plain map that shows off the library's road styling, and
[`web_viewer.py`](web_viewer.py) writes the data for the
[3D viewer in the browser](../web/drowned_coast/README.md).

The rest is shared:

| File | What it holds |
|---|---|
| `kinds_of_place.py`, `.tif`, `.json`, `_umap.npz` | The clustering behind the ecoregions, and the groups that it found |
| `ecoregions_san_diego.py`, `ecoregions_california.py` | The pages of the two ecoregion maps |
| `poster_style.py` | Paper, type, the line of time, page layout, saving a print |
| `ski_places.csv` | The 100 places around the Great Lakes with trails for cross-country skiing on OpenStreetMap |
| `lake_country.py` | Hills, lakes, rivers and wetlands, for any place |
| `michigan_lakes.py` | The beds of lakes that the State of Michigan has surveyed |
| `trips.py` | A trip of your own as a line, and signs for camps and cabins |
| `region.py` | The map grid and settings for San Diego |
| `seafloor.py`, `climate.py`, `runoff.py` | Sonar and lidar; sea level and CO₂; rain and rivers |
| `coast_survey.py`, `scans.py` | The survey of 1851, and scans of old USGS maps |
| `road_lines.py`, `close_ups.py` | Roads as lines, and the blocks of terrain in The Way Through |
