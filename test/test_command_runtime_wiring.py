"""End-to-end passive command observation for Issue #213."""

from test.test_controller_decisions import controls_fixture as controls_fixture

from opencda.core.application.behavior import Capability

from opencda.core.attack.adversary_framework import (
    Attack,
    AttackManager,
    AttackSpec,
    ConditionSpec,
    RuntimeStatus,
    StageSpec,
    Status,
    TargetSpec,
    TriggerSourceSpec,
)

from opencda.scenario_testing.types import (
    NodeSnapshot,
    SimulationSnapshot,
)


def test_normal_processing_records_controller_evidence(controls):
    owner, controller, _, _ = controls

    source = TriggerSourceSpec(
        kind="snapshot",
        node_type="vehicle",
        field="node_id",
    )

    spec = AttackSpec(
        name="passive_measurement",
        start_trigger=ConditionSpec(
            source=source,
            verb="exists",
        ),
        targets=TargetSpec(
            "service_state_field",
            source,
            "vehicle",
            "movement_controller",
        ),
        stages=(
            StageSpec(
                id="passive_observer",
                type="sniffer",
                capabilities=(Capability.COMMAND_OBSERVE,),
            ),
        ),
    )

    attack = Attack.from_spec(spec)
    manager = AttackManager()

    snapshot = SimulationSnapshot(
        tick=8,
        vehicle_nodes=(NodeSnapshot(owner.id, "vehicle"),),
    )

    def resolve(node_id, service_type):
        if node_id == owner.id and service_type == "movement_controller":
            return (controller,)
        return ()

    try:
        (result,) = manager.evaluate(
            [attack],
            snapshot,
            service_resolver=resolve,
        )

        assert result.status == Status.SUCCESS
        assert attack.status == RuntimeStatus.ACTIVE

        print("\nObserver installation successful")

        attack.history.tick = 9

        # Ordinary OpenCDA service processing.
        owner.update_behavior_services(())

        owner.agent.control.assert_called_once_with(
            target_speed=None,
            target_location=None,
        )

        print("Fallback command executed")

        observer = attack.stages[0]

        assert len(observer.observed_outputs) == 1

        print("Passive observer received the command batch")

        events = [event for event in attack.history.events if event.kind == "command_batch"]

        print("Automatically recorded command events:", len(events))

        assert len(events) == 1, "Automatic receiver evidence is missing."

        event = events[0]

        assert event.tick == 9
        assert event.activation == 1
        assert event.stage_id == "passive_observer"
        assert event.command is not None

        counts = event.command.counts()

        assert counts.observed == 1
        assert counts.matched == 1
        assert counts.modified == 0
        assert counts.accepted == 1
        assert counts.accepted_modified == 0
        assert counts.unknown_acceptance == 0

    finally:
        attack.mark_stopped()
