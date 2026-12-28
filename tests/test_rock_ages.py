"""Tests for terrain_maker.terrain.rock_ages: the ages of rock, and their place on a scale of time."""

import json

import numpy as np
import pytest

from terrain_maker.terrain import rock_ages as module
from terrain_maker.terrain.rock_ages import AGES, NORTH_AMERICA, Rock, age_span, rock_ages, rock_kind, share_by_age


@pytest.mark.parametrize("name, span", [
    ("Phanerozoic - Mesozoic - Cretaceous - Late-Cretaceous", (66, 100.5)),
    ("Phanerozoic - Cenozoic - Tertiary-Neogene", (2.58, 23.03)),
    ("Phanerozoic - Cenozoic - Quaternary - Holocene", (0, .0117)),
    ("Upper Cretaceous", (66, 100.5)),
    ("Middle Proterozoic", (1000, 1600)),
    ("Lower Devonian", (393.3, 419.2)),
    ("Phanerozoic - Paleozoic - Carboniferous - Late-Mississippian - Serpukhovian", (323.2, 330.9)),
    ("Phanerozoic - Paleozoic - Permian - Cisuralian - Kungurian", (273.01, 283.5)),
    ("Phanerozoic - Paleozoic - Cambrian - Middle-Cambrian", (497, 509)),
    ("Phanerozoic - Paleozoic - Cambrian - Early-Cambrian", (509, 538.8)),
    ("Phanerozoic - Paleozoic - Silurian - Llandovery - Rhuddanian", (440.8, 443.8)),
    ("preCambrian-Proterozoic - Neoproterozoic - Ediacaran", (538.8, 635)),
    ("preCambrian-Archean - Neoarchean", (2500, 2800)),
    ("Middle Cretaceous", (89.8, 113)),
    ("Pre-Cenozoic undivided", (66, 4567)),
    ("preCambrian-Proterozoic - Paleoproterozoic - Statherian", (1600, 1800))])
def test_names_of_both_maps_have_ages(name, span):
    assert age_span(name) == span


def test_every_age_ends_after_it_begins_and_unknown_names_raise():
    assert all(0 <= end < began for end, began in AGES.values())
    with pytest.raises(ValueError, match="Atlantean"):
        age_span("Phanerozoic - Atlantean")


def test_shares_follow_the_area_and_old_rock_piles_up_at_the_end():
    rocks = [Rock(*rock, "plutonic") for rock in ((0, 10, 1), (40, 50, 2), (300, 900, 5))]
    shares = share_by_age(rocks, lambda age: age / 100, 10)
    np.testing.assert_allclose(shares, [1 / 8, 0, 0, 0, 2 / 8, 0, 0, 0, 0, 5 / 8], atol=1e-12)


def test_rock_that_reaches_past_the_scale_is_split():
    np.testing.assert_allclose(share_by_age([Rock(50, 150, 1, "volcanic")], lambda age: age / 100, 2), [0, 1])
    np.testing.assert_allclose(share_by_age([Rock(0, 200, 1, "volcanic")], lambda age: age / 100, 2), [.25, .75])


@pytest.mark.parametrize("name, kind", [
    ("Igneous, intrusive", "plutonic"), ("Igneous, volcanic", "volcanic"), ("Metamorphic, volcanic", "metamorphic"),
    ("Igneous and Metamorphic, undifferentiated", "metamorphic"), ("Unconsolidated, undifferentiated", "sedimentary"),
    ("Igneous and Sedimentary, undifferentiated", "volcanic"), ("Melange", "metamorphic"),
    ("Metamorphic and undivided crystalline", "metamorphic"), ("Plutonic", "plutonic"), ("Volcanic", "volcanic"),
    ("Sedimentary, carbonate", "sedimentary")])
def test_names_of_both_maps_have_kinds(name, kind):
    assert rock_kind(name) == kind


def test_an_unknown_kind_raises():
    with pytest.raises(ValueError, match="Cheese"):
        rock_kind("Cheese")


def square(west, east, young, old, kind="Sedimentary"):
    ring = [[west, 0], [east, 0], [east, 1], [west, 1], [west, 0]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"MIN_AGE": young, "MAX_AGE": old, "ROCKTYPE": kind}}


def test_areas_are_cut_to_the_box_and_water_is_left_out(tmp_path, monkeypatch):
    units = [square(-1, 1, "Upper Cretaceous", "Jurassic"), square(1, 2, "Miocene", "Miocene", "Volcanic"),
             square(2, 3, None, None), square(3, 3.5, "Age unknown", "Age unknown"),
             square(3.5, 3.8, "Undetermined", "Undetermined"), square(3.8, 4, "Holocene", "Holocene", "Ice")]
    monkeypatch.setattr(module, "query_arcgis_layer", lambda *a, **k: {"features": units})
    path = tmp_path / "rocks.json"
    rocks = rock_ages((0, 0, 1, 4), path, NORTH_AMERICA)
    by_age = {(rock.youngest, rock.oldest): rock.km2 for rock in rocks}
    assert set(by_age) == {(66, 201.4), (5.333, 23.03)}
    assert by_age[66, 201.4] == pytest.approx(by_age[5.333, 23.03], rel=1e-6) == pytest.approx(12309, rel=.01)
    assert [rock.kind for rock in sorted(rocks)] == ["volcanic", "sedimentary"]
    assert len(json.loads(path.read_text())) == 2
    monkeypatch.setattr(module, "query_arcgis_layer", None)
    assert rock_ages((0, 0, 1, 4), path, NORTH_AMERICA) == rocks


def test_no_rock_raises_and_keeps_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "query_arcgis_layer", lambda *a, **k: {"features": [square(0, 1, "", "")]})
    with pytest.raises(ValueError, match="no rock"):
        rock_ages((0, 0, 1, 1), tmp_path / "rocks.json", NORTH_AMERICA)
    assert not (tmp_path / "rocks.json").exists()
