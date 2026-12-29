"""End-to-end validation of passive command evidence."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test.test_controller_decisions import controls_fixture as controls_fixture
from test.test_scenario_finalize import _scenario

from opencda.core.application.behavior import Capability
from opencda.core.attack.adversary_framework import (
    Attack,
    AttackManager,
    AttackSpec,
    RuntimeStatus,
    Status,
)
from opencda.scenario_testing.types import (
    NodeSnapshot,
    SimulationSnapshot,
)


def _passive_spec():
    source = {
        "kind": "snapshot",
        "node_type": "vehicle",
        "field": "node_id",
    }

    rule = {
        "stage_id": "passive_observer",
        "metric": "accepted",
        "verb": "gte",
        "value": 2,
    }

    spec = AttackSpec.from_dict(
        {
            "name": "passive_evidence_validation",
            "start_trigger": {
                "source": source,
                "verb": "exists",
            },
            "targets": {
                "kind": "service_state_field",
                "source": source,
                "resolve_to": {
                    "node_type": "vehicle",
                    "service_type": "movement_controller",
                },
            },
            "stages": [
                {
                    "id": "passive_observer",
                    "type": "sniffer",
                    "capabilities": [
                        Capability.COMMAND_OBSERVE.value,
                    ],
                }
            ],
            "success_conditions": [rule],
        }
    )

    return spec, rule


@pytest.mark.parametrize(
    ("ticks", "expected_result"),
    [
        ((), "inconclusive"),
        ((9,), "unsatisfied"),
        ((9, 10), "satisfied"),
    ],
)
def test_passive_evidence_end_to_end(
    controls,
    tmp_path,
    ticks,
    expected_result,
):
    owner, controller, _, _ = controls

    spec, rule = _passive_spec()
    attack = Attack.from_spec(spec)

    scenario = _scenario()
    scenario.attacks = [attack]
    scenario.attack_manager = AttackManager()

    evaluation = Mock()
    evaluation.eval_save_path = str(tmp_path)
    scenario.eval_manager = evaluation

    snapshot = SimulationSnapshot(
        tick=8,
        vehicle_nodes=(NodeSnapshot(owner.id, "vehicle"),),
    )

    def resolve(node_id, service_type):
        if node_id == owner.id and service_type == "movement_controller":
            return (controller,)
        return ()

    try:
        (result,) = scenario.attack_manager.evaluate(
            scenario.attacks,
            snapshot,
            service_resolver=resolve,
        )

        assert result.status == Status.SUCCESS
        assert attack.status == RuntimeStatus.ACTIVE

        # Advance the simulated clock before ordinary processing.
        for tick in ticks:
            attack.history.tick = tick
            owner.update_behavior_services(())

        assert owner.agent.control.call_count == len(ticks)

    finally:
        scenario.finalize(SimpleNamespace(record=False))

    evaluation.evaluate.assert_called_once()
    scenario.scenario_manager.close.assert_called_once()

    assert attack.status == RuntimeStatus.STOPPED

    destination = tmp_path / "attack_evidence" / "evidence.json"

    assert destination.is_file()

    document = json.loads(destination.read_text(encoding="utf-8"))

    assert document["attack_name"] == spec.name
    assert document["activation_count"] == 1

    sequences = [event["sequence"] for event in document["events"]]

    assert sequences == [event.sequence for event in attack.history.events]
    assert sequences == sorted(set(sequences))

    assert document["lifecycle_status_at_export"] == RuntimeStatus.STOPPED.value

    events = [event for event in document["events"] if event["kind"] == "command_batch"]

    assert len(events) == len(ticks)
    assert [event["tick"] for event in events] == list(ticks)

    for event in events:
        assert event["activation"] == 1
        assert event["stage_id"] == "passive_observer"
        assert event["stage_type"] == "sniffer"

        command = event["command"]

        assert command["owner_id"] == owner.id
        assert command["selected_source"] == "default_movement_request"
        assert command["outcome"] == "returned"

        counts = command["counts"]

        assert counts["observed"] == 1
        assert counts["matched"] == 1
        assert counts["modified"] == 0
        assert counts["accepted"] == 1
        assert counts["accepted_modified"] == 0
        assert counts["unknown_acceptance"] == 0

    report = document["activations"][0]

    assert report["activation"] == 1

    assert report["condition_counts"]["total"] == 1
    assert report["condition_counts"][expected_result] == 1

    condition = report["conditions"][0]

    assert condition["condition"] == rule

    if ticks:
        assert condition["actual"] == len(ticks)

        totals = report["stage_counts"]["passive_observer"]

        assert totals["observed"] == len(ticks)
        assert totals["accepted"] == len(ticks)
        assert totals["modified"] == 0
    else:
        assert condition["actual"] is None

    assert (report["verdict"] == "met") == (len(ticks) >= 2)

    print("\nProcessed ticks:", ticks)
    print("Recorded command events:", len(events))
    print("Measured acceptance:", condition["actual"])
    print("Condition verdict:", condition["verdict"])
    print("Overall verdict:", report["verdict"])
    print("Lifecycle status:", document["lifecycle_status_at_export"])


def test_passive_observer_preserves_selection(
    controls,
    tmp_path,
):
    owner, controller, default, aim = controls

    spec, _ = _passive_spec()
    attack = Attack.from_spec(spec)

    batches = (
        (default, aim),
        (aim, default),
    )

    control = owner.agent.control

    def run_pair(first_tick):
        for tick, batch in enumerate(
            batches,
            start=first_tick,
        ):
            attack.history.tick = tick

            chosen = batch[-1].payload

            assert controller.process(batch) == ()

            control.assert_called_with(
                target_speed=chosen.target_speed,
                target_location=chosen.target_location,
            )

            assert controller.get_state().target_position == chosen.target_location

    # Establish the original controller behavior.
    run_pair(6)

    baseline = list(control.call_args_list)

    assert len(baseline) == 2
    assert baseline[0] != baseline[1]

    print("\nBaseline control calls:", len(baseline))

    def resolve(node_id, service_type):
        assert node_id == owner.id
        assert service_type == controller.service_type
        return (controller,)

    scenario = _scenario()
    scenario.attacks = [attack]
    scenario.attack_manager = AttackManager()

    scenario.eval_manager = Mock(eval_save_path=str(tmp_path))

    snapshot = SimulationSnapshot(
        tick=8,
        vehicle_nodes=(NodeSnapshot(owner.id, "vehicle"),),
    )

    try:
        (result,) = scenario.attack_manager.evaluate(
            [attack],
            snapshot,
            service_resolver=resolve,
        )

        assert result.status == Status.SUCCESS
        assert attack.status == RuntimeStatus.ACTIVE

        run_pair(9)

        assert control.call_args_list == baseline * 2

        print("Controller behavior preserved during observation")

    finally:
        attack.history.tick = 11
        scenario.finalize(SimpleNamespace(record=False))

    assert attack.status == RuntimeStatus.STOPPED

    stopped = attack.history.events

    run_pair(12)

    assert control.call_args_list == baseline * 3
    assert attack.history.events == stopped

    print("Controller behavior preserved after cleanup")
    print("No additional history after cleanup")

    path = tmp_path / "attack_evidence" / "evidence.json"

    doc = json.loads(path.read_text(encoding="utf-8"))

    events = [event for event in doc["events"] if event["kind"] == "command_batch"]

    assert [event["tick"] for event in events] == [9, 10]

    for event, batch in zip(events, batches, strict=True):
        command = event["command"]

        assert event["activation"] == 1
        assert command["selected_slot"] == 1

        assert command["selected_source"] == batch[-1].src_service_type

        assert command["outcome"] == "returned"

        print(
            "Tick",
            event["tick"],
            "selected",
            command["selected_source"],
        )

    (report,) = doc["activations"]

    counts = report["stage_counts"]["passive_observer"]

    print("Totals:", counts)

    assert counts == {
        "observed": 4,
        "matched": 4,
        "modified": 0,
        "accepted": 2,
        "accepted_modified": 0,
        "unknown_acceptance": 0,
    }

    assert report["verdict"] == "met"

    print("Evidence verdict:", report["verdict"])
