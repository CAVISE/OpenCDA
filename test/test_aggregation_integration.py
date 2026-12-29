"""Integration tests for command history and evidence aggregation."""

from unittest.mock import Mock

import pytest

from test.test_controller_decisions import capture_decisions
from test.test_controller_decisions import controls_fixture as controls_fixture

from opencda.core.attack.adversary_framework.history import (
    ExecutionHistory,
)
from opencda.core.attack.adversary_framework.command_accounting import (
    measure_commands,
)
from opencda.core.attack.adversary_framework.command_aggregation import (
    aggregate_command_counts,
    evaluate_activation,
)
from opencda.core.attack.adversary_framework.evidence_evaluator import (
    EvidenceVerdict,
)
from opencda.core.attack.adversary_framework.models.success_condition import (
    SuccessConditionSpec,
)


@pytest.fixture(name="recording")
def recording_fixture(controls):
    owner, controller, _, aim = controls

    history = ExecutionHistory("integration_test")
    history.start_activation()

    def record(tick, stage_id="observer", missing=False):
        history.tick = tick

        messages = (aim,)

        with capture_decisions(controller) as receipts:
            controller.process(messages)

        assert len(receipts) == 1

        batch = measure_commands(
            owner_id=owner.id,
            inputs=messages,
            outputs=messages,
            matched_slots=(0,),
            receipts=[] if missing else receipts,
        )

        stage = Mock()
        stage.spec.id = stage_id
        stage.spec.type = "passive_observer"

        history.record_command(
            stage,
            batch,
            tick=tick,
            activation=history.activation,
        )

    return history, record


def test_real_history_aggregation(recording):
    history, record = recording

    record(10)

    totals = aggregate_command_counts(
        history,
        activation=1,
    )

    assert totals["observer"].observed == 1
    assert totals["observer"].matched == 1
    assert totals["observer"].accepted == 1
    assert totals["observer"].modified == 0
    assert totals["observer"].unknown_acceptance == 0


def test_multiple_simulation_ticks(recording):
    history, record = recording

    for tick in range(10, 15):
        record(tick)

    totals = aggregate_command_counts(
        history,
        activation=1,
    )

    assert totals["observer"].observed == 5
    assert totals["observer"].accepted == 5

    ticks = [event.tick for event in history.events if event.kind == "command_batch"]

    assert ticks == [10, 11, 12, 13, 14]


def test_activation_history_isolation(recording):
    history, record = recording

    record(10)
    record(11)

    first_events = history.events

    history.start_activation()

    record(20)

    first = aggregate_command_counts(
        history,
        activation=1,
    )

    second = aggregate_command_counts(
        history,
        activation=2,
    )

    assert first["observer"].observed == 2
    assert second["observer"].observed == 1

    assert history.events[: len(first_events)] == first_events


def test_separate_stage_accounting(recording):
    history, record = recording

    record(10, "first")
    record(11, "first")
    record(12, "second")

    totals = aggregate_command_counts(
        history,
        activation=1,
    )

    assert totals["first"].observed == 2
    assert totals["second"].observed == 1
    assert totals["first"].accepted == 2
    assert totals["second"].accepted == 1


def test_incomplete_receiver_history(recording):
    history, record = recording

    record(10)
    record(11, missing=True)

    conditions = (
        SuccessConditionSpec(
            stage_id="observer",
            metric="observed",
            verb="eq",
            value=2,
        ),
        SuccessConditionSpec(
            stage_id="observer",
            metric="accepted",
            verb="eq",
            value=1,
        ),
    )

    results = evaluate_activation(
        history,
        conditions,
        activation=1,
    )

    assert results[0].verdict == EvidenceVerdict.MET

    assert results[1].verdict == EvidenceVerdict.INCONCLUSIVE
    assert results[1].reason == "incomplete_receiver_evidence"
