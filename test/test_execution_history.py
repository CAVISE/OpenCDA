"""Unit tests for execution history introduced in Issue #213."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import pytest

from opencda.core.attack.adversary_framework.history import (
    ExecutionHistory,
)
from opencda.core.attack.adversary_framework.models import (
    StageRuntime,
    StageSpec,
)


def test_history_starts_empty():
    history = ExecutionHistory("test_attack")

    assert history.events == ()
    assert history.activation == 0
    assert history.next_sequence == 1
    assert history.tick is None


def test_event_order_and_ticks():
    history = ExecutionHistory("test_attack")
    history.start_activation()

    history.tick = 8
    history.record("attack_status", "STARTED")
    history.record("stage_result", "success")

    history.tick = 9
    history.record("stage_status", "active")

    events = history.events

    assert len(events) == 3
    assert [e.sequence for e in events] == [1, 2, 3]
    assert [e.tick for e in events] == [8, 8, 9]
    assert all(e.activation == 1 for e in events)
    assert all(e.attack_name == "test_attack" for e in events)


def test_history_survives_reactivation():
    history = ExecutionHistory("test_attack")

    history.start_activation()
    history.tick = 5
    history.record("attack_status", "STARTED")

    history.tick = 15
    history.record("attack_status", "stopped")

    previous_events = history.events

    history.start_activation()
    history.tick = 25
    history.record("attack_status", "STARTED")

    assert history.activation == 2
    assert len(history.events) == 3
    assert len(previous_events) == 2
    assert history.events[:2] == previous_events
    assert history.events[2].activation == 2


def test_recorded_events_are_immutable():
    history = ExecutionHistory("test_attack")
    history.start_activation()
    history.tick = 10

    history.record("stage_result", "success")

    event = history.events[0]

    with pytest.raises(FrozenInstanceError):
        event.status = "fail"

    assert history.events[0].status == "success"


def test_stage_metadata_is_preserved():
    history = ExecutionHistory("test_attack")
    history.start_activation()
    history.tick = 12

    stage = StageRuntime(
        spec=StageSpec(id="observation_stage", type="observer"),
        stage=Mock(),
    )

    history.record(
        "stage_result",
        "success",
        stage,
        reason="Observer initialized successfully.",
    )

    event = history.events[0]

    assert event.stage_id == "observation_stage"
    assert event.stage_type == "observer"
    assert event.tick == 12
    assert event.status == "success"
    assert event.reason == "Observer initialized successfully."
