"""Regression checks for the CARLA 1.0 GT scene's IDs and dense rows."""

from pathlib import Path

import pytest
import yaml


def gt_actors():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "opencda/scenario_testing/config_yaml/gt_check.yaml").read_text())
    entries = config["scenario"]["single_cav_list"] + config["scenario"]["custom_actor_list"]
    return {entry["name"]: entry for entry in entries}


def test_gt_check_retains_actors_and_uses_verified_walker_ids():
    # These IDs spawned successfully in the CARLA 1.0 GT integration check.
    available = {f"walker.pedestrian.{number:04}" for number in range(15, 53) if number != 44}
    actors = gt_actors()
    assert len(actors) == 95
    walkers = [actor for actor in actors.values() if actor.get("model", "").startswith("walker.")]
    assert len(walkers) == 52
    assert all(actor["model"] in available for actor in walkers)


@pytest.mark.parametrize(
    "first,second",
    [
        ("car11", "car12"),
        ("car28", "car29"),
        ("car29", "car30"),
        ("car30", "car31"),
        ("car31", "car32"),
        ("car32", "car34"),
        ("car34", "car35"),
        ("car35", "car36"),
        ("car15", "car42"),
        ("car42", "car43"),
    ],
)
def test_gt_check_dense_row_spacing_uses_measured_release_extents(first, second):
    # Local X half-extents measured on CARLA 1.0; native spawn validation checks mesh clearance too.
    extents = {
        "vehicle.dodgecop.charger": 2.6183807849884033,
        "vehicle.nissan.patrol": 2.795581817626953,
        "vehicle.ue4.audi.tt": 2.0906052589416504,
        "vehicle.kia.niro": 2.226614475250244,
        "vehicle.carlacola.actors": 4.001836776733398,
        "vehicle.tesla.model3": 2.3469998836517334,
        "vehicle.mini.cooper": 2.276275634765625,
        "vehicle.yamaha.yzf": 1.095384120941162,
        "vehicle.ue4.ford.mustang": 2.358762502670288,
        "vehicle.vespa.zx125": 0.9085533022880554,
    }
    actors = gt_actors()
    a, b = actors[first], actors[second]
    assert a["spawn_position"][4] % 180 == b["spawn_position"][4] % 180 == 0
    center_spacing = abs(a["spawn_position"][0] - b["spawn_position"][0])
    assert center_spacing - extents[a["model"]] - extents[b["model"]] >= 0.25
