Unroll Module
=============

Lay a winding path out straight, such as a hike, a road or a river, with the land on both sides of it.

.. code-block:: python

    strip = unroll_path(dem, transform, path, half_width=400, smooth=25, layers={"water": water})
    terrain = terrain_from_grid(strip.dem, strip.transform, crs, color, strip.layers, target_vertices=2_000_000)

.. automodule:: terrain_maker.terrain.unroll
   :members:
