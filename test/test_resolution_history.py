"""Check the history of a start attempt with no resolved service."""

import json

import pytest

from opencda.core.application.behavior import Capability
from opencda.core.attack.adversary_framework import (
    Attack,
    AttackManager,
    AttackSpec,
    RuntimeStatus,
    Status,
)
from opencda.core.attack.adversary_framework.evidence_export import export_evidence
from opencda.scenario_testing.types import NodeSnapshot, SimulationSnapshot


@pytest.mark.parametrize(
    "previous",
    [False, True],
    ids=["first-start", "after-stop"],
)
def test_unresolved_start_keeps_failure_outside_activation(
    previous,
    tmp_path,
):
    source = {
        "kind": "snapshot",
        "node_type": "vehicle",
        "field": "node_id",
    }

    spec = AttackSpec.from_dict(
        {
            "name": "resolution_history",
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
                    "id": "observer",
                    "type": "sniffer",
                    "capabilities": [Capability.COMMAND_OBSERVE.value],
                }
            ],
        }
    )

    attack = Attack.from_spec(spec)

    if previous:
        attack.history.tick = 6
        attack.mark_started()

        attack.history.tick = 7
        attack.mark_stopped()

    before = attack.history.events

    snapshot = SimulationSnapshot(
        tick=8,
        vehicle_nodes=(NodeSnapshot("node-1", "vehicle"),),
    )

    (result,) = AttackManager().evaluate(
        [attack],
        snapshot,
        service_resolver=lambda *_args, **_kwargs: (),
    )

    assert result.status == Status.FAIL
    assert attack.status != RuntimeStatus.ACTIVE
    assert attack.history.activation == int(previous)

    assert attack.history.events[: len(before)] == before

    added = attack.history.events[len(before) :]

    print("\nPrevious activation:", previous)
    print("Manager result:", result.status.value)
    print("Failure reason:", result.reason)
    print("New history events:", len(added))
    print("Activation count:", attack.history.activation)

    if not added:
        pytest.fail("MISSING_RESOLUTION_HISTORY")

    (event,) = added

    assert event.kind == "target_resolution"
    assert event.tick == 8
    assert event.status == result.status.value
    assert event.reason == result.reason
    assert event.activation is None
    assert event.stage_id is None
    assert event.command is None

    destination = tmp_path / "evidence.json"

    export_evidence(attack, destination)

    doc = json.loads(destination.read_text(encoding="utf-8"))

    assert doc["activation_count"] == int(previous)
    assert doc["event_count"] == len(before) + 1

    saved = doc["events"][-1]

    assert saved["kind"] == event.kind
    assert saved["tick"] == 8
    assert saved["activation"] is None
    assert saved["status"] == result.status.value
    assert saved["reason"] == result.reason

    print("Exported failure evidence verified")
