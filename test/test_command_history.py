"""Command evidence attribution tests for Issue #213."""

from unittest.mock import Mock

from opencda.core.attack.adversary_framework.history import (
    ExecutionHistory,
)
from opencda.core.attack.adversary_framework.models import (
    StageRuntime,
    StageSpec,
)
from opencda.core.attack.adversary_framework.command_accounting import (
    CommandBatch,
    CommandCounts,
)


def _stage():
    return StageRuntime(
        spec=StageSpec(
            id="measurement_stage",
            type="observer",
        ),
        stage=Mock(),
    )


def _batch():
    return CommandBatch(
        owner_id="node-1",
        observed=2,
        matched_slots=(1,),
        modified_slots=(1,),
        selected_slot=1,
        selected_source="aim_client",
        outcome="returned",
        error_type=None,
        missing_reason=None,
    )


def test_command_event_metadata():
    history = ExecutionHistory("measurement")
    history.start_activation()
    history.tick = 9

    batch = _batch()

    event = history.record_command(
        _stage(),
        batch,
        tick=history.tick,
        activation=history.activation,
    )

    assert event.sequence == 1
    assert event.tick == 9
    assert event.activation == 1
    assert event.attack_name == "measurement"
    assert event.stage_id == "measurement_stage"
    assert event.stage_type == "observer"
    assert event.kind == "command_batch"
    assert event.status == "returned"
    assert event.command == batch


def test_command_counters_reconstructable():
    history = ExecutionHistory("measurement")
    history.start_activation()

    history.record_command(
        _stage(),
        _batch(),
        tick=12,
        activation=history.activation,
    )

    event = history.events[0]

    assert event.command is not None

    assert event.command.counts() == CommandCounts(
        observed=2,
        matched=1,
        modified=1,
        accepted=1,
        accepted_modified=1,
        unknown_acceptance=0,
    )


def test_command_history_survives_restart():
    history = ExecutionHistory("measurement")
    history.start_activation()

    history.record_command(
        _stage(),
        _batch(),
        tick=8,
        activation=history.activation,
    )

    history.start_activation()

    history.record_command(
        _stage(),
        _batch(),
        tick=20,
        activation=history.activation,
    )

    assert len(history.events) == 2

    assert [event.activation for event in history.events] == [1, 2]

    assert [event.tick for event in history.events] == [8, 20]

    assert [event.sequence for event in history.events] == [1, 2]


def test_lifecycle_and_command_events_coexist():
    history = ExecutionHistory("measurement")
    history.start_activation()

    history.tick = 8
    history.record("attack_status", "STARTED")

    history.tick = 9
    history.record_command(
        _stage(),
        _batch(),
        tick=history.tick,
        activation=history.activation,
    )

    history.tick = 10
    history.record("attack_status", "stopped")

    assert len(history.events) == 3

    assert history.events[0].command is None
    assert history.events[1].command is not None
    assert history.events[2].command is None

    assert [event.tick for event in history.events] == [8, 9, 10]
