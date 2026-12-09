"""Traffic sampling and shipped scenarios against the CARLA 1.0 catalogue."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from test.release_vehicle_catalogue import RELEASE_CLASSES
from opencda.scenario_testing.utils.sim_api import ScenarioManager


class ReleaseLibrary:
    def __init__(self, ids):
        self.blueprints = [SimpleNamespace(id=model) for model in ids]
        self.filter = Mock(return_value=self.blueprints)

    def find(self, model):
        for blueprint in self.blueprints:
            if blueprint.id == model:
                return blueprint
        raise IndexError(model)


def manager_with_catalogue():
    library = ReleaseLibrary(RELEASE_CLASSES)
    manager = ScenarioManager.__new__(ScenarioManager)
    manager.world = Mock()
    manager.world.get_blueprint_library.return_value = library
    manager.use_multi_class_bp = True
    manager.bp_meta = {model: {"class": classes[0]} for model, classes in RELEASE_CLASSES.items()}
    manager.bp_class_sample_prob = {"car": 0.5, "truck": 0.5}
    manager._traffic_blueprint_pools = None
    return manager, library


@pytest.mark.parametrize("method,key", [("spawn_vehicles_by_list", "vehicle_list"), ("spawn_vehicle_by_range", "range")])
def test_random_traffic_uses_the_full_installed_pool(method, key):
    manager, library = manager_with_catalogue()
    manager.use_multi_class_bp = False
    manager.cav_world = Mock()
    assert getattr(manager, method)(Mock(), {"random": True, key: []}, []) == []
    library.filter.assert_called_once_with("vehicle.*")
    assert len(library.filter.return_value) == 25
    assert "vehicle.bh.crossbike" in {blueprint.id for blueprint in library.filter.return_value}


def test_weighted_pools_are_shared_between_list_and_range_spawning():
    manager, library = manager_with_catalogue()
    manager.cav_world = Mock()
    manager.spawn_vehicles_by_list(Mock(), {"random": True, "vehicle_list": []}, [])
    first_pools = manager._traffic_blueprint_pools
    manager.spawn_vehicle_by_range(Mock(), {"random": True, "range": []}, [])
    assert manager._traffic_blueprint_pools is first_pools
    assert {bp.id for bp in first_pools["truck"]} == {"vehicle.ambulance.ford", "vehicle.carlacola.actors", "vehicle.firetruck.actors"}
    assert all(manager.bp_meta[bp.id]["class"] == label for label, pool in first_pools.items() for bp in pool)
    library.filter.assert_called_once_with("vehicle.*")


@pytest.mark.parametrize("method", ["spawn_vehicles_by_list", "spawn_vehicle_by_range"])
def test_missing_positive_weight_class_fails_before_spawning(method):
    manager, library = manager_with_catalogue()
    manager.bp_class_sample_prob = {"car": 0.9, "hovercraft": 0.1}
    with pytest.raises(ValueError, match="traffic class 'hovercraft'"):
        getattr(manager, method)(Mock(), {"random": True}, [])
    manager.world.spawn_actor.assert_not_called()
    manager.world.try_spawn_actor.assert_not_called()
    assert manager._traffic_blueprint_pools is None


def test_absent_zero_weight_class_is_not_required():
    manager, _ = manager_with_catalogue()
    manager.bp_class_sample_prob = {"car": 1.0, "hovercraft": 0.0}
    assert list(manager._get_traffic_blueprint_pools()) == ["car"]


@pytest.mark.parametrize("model", ["vehicle.lincoln.mkz", "vehicle.fuso.mitsubishi"])
def test_release_default_and_explicit_bus_are_resolved_directly(model):
    manager, library = manager_with_catalogue()
    assert manager.prepare_actor_blueprint({"model": model}, "vehicle.lincoln.mkz", library).id == model


def test_unknown_user_model_keeps_the_library_error():
    manager, library = manager_with_catalogue()
    with pytest.raises(IndexError, match="vehicle.unknown"):
        manager.prepare_actor_blueprint({"model": "vehicle.unknown"}, "vehicle.lincoln.mkz", library)


def test_shipped_scenarios_use_release_maps_models_and_metadata():
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((root / "opencda/assets/blueprint_meta/bbx_stats_1_0.json").read_text())
    assert {key: value["class"] for key, value in metadata.items()} == {key: value[0] for key, value in RELEASE_CLASSES.items()}
    available_maps = {"Town10HD_Opt", "EmptyMap", "Town12", "Town15", *(f"Town{n:02}_Opt" for n in range(1, 8))}

    def check_models(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "model" and isinstance(item, str) and item.startswith("vehicle."):
                    assert item in RELEASE_CLASSES
                if key == "bp_meta_path":
                    assert item == "opencda/assets/blueprint_meta/bbx_stats_1_0.json"
                    assert (root / item).is_file()
                check_models(item)
        elif isinstance(value, list):
            for item in value:
                check_models(item)

    for path in (root / "opencda/scenario_testing/config_yaml").rglob("*.yaml"):
        config = yaml.safe_load(path.read_text())
        if config.get("world", {}).get("town"):
            assert config["world"]["town"] in available_maps, path.name
        check_models(config)
