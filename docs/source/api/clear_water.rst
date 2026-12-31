Clear Water Module
==================

A river as a translucent sheet of its own, over a bed dug into the ground.

.. code-block:: python

    bed, water = fill_river(dem, wet, transform)
    terrain = terrain_from_grid(bed, transform, crs, color, target_vertices=2_000_000)
    render_overhead(terrain, "river.png", 3000, exaggeration=1.0, water=water)

.. automodule:: terrain_maker.terrain.clear_water
   :members:
