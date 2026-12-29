"""Tests for isolated execution history aggregation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from opencda.core.attack.adversary_framework.command_accounting import (
    CommandCounts,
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


def counts(observed=1, accepted=1, unknown=0):
    return CommandCounts(
        observed=observed,
        matched=observed,
        modified=0,
        accepted=accepted,
        accepted_modified=0,
        unknown_acceptance=unknown,
    )


def event(stage="observer", activation=1, evidence=None):
    batch = Mock()
    batch.counts.return_value = evidence if evidence is not None else counts()

    return SimpleNamespace(
        kind="command_batch",
        activation=activation,
        stage_id=stage,
        command=batch,
    )


def history(*events):
    return SimpleNamespace(events=events)


def condition(stage="observer", metric="observed", value=1):
    return SuccessConditionSpec(
        stage_id=stage,
        metric=metric,
        verb="eq",
        value=value,
    )


def test_empty_history():
    result = aggregate_command_counts(
        history(),
        activation=1,
    )

    assert result == {}


def test_single_batch():
    result = aggregate_command_counts(
        history(event()),
        activation=1,
    )

    assert result["observer"].observed == 1
    assert result["observer"].accepted == 1


def test_multiple_batches():
    result = aggregate_command_counts(
        history(event(), event(), event()),
        activation=1,
    )

    assert result["observer"].observed == 3
    assert result["observer"].accepted == 3


def test_stage_isolation():
    result = aggregate_command_counts(
        history(event("first"), event("second"), event("first")),
        activation=1,
    )

    assert result["first"].observed == 2
    assert result["second"].observed == 1


def test_activation_isolation():
    records = history(
        event(activation=1),
        event(activation=1),
        event(activation=2),
    )

    first = aggregate_command_counts(records, activation=1)
    second = aggregate_command_counts(records, activation=2)

    assert first["observer"].observed == 2
    assert second["observer"].observed == 1


def test_lifecycle_events_are_ignored():
    lifecycle = SimpleNamespace(
        kind="attack_status",
        activation=1,
    )

    result = aggregate_command_counts(
        history(lifecycle, event()),
        activation=1,
    )

    assert result["observer"].observed == 1


def test_missing_evidence_is_inconclusive():
    results = evaluate_activation(
        history(),
        [condition(value=0)],
        activation=1,
    )

    assert results[0].verdict == EvidenceVerdict.INCONCLUSIVE


def test_measured_zero_is_valid():
    records = history(event(evidence=counts(observed=0, accepted=0)))

    results = evaluate_activation(
        records,
        [condition(value=0)],
        activation=1,
    )

    assert results[0].verdict == EvidenceVerdict.MET


def test_incomplete_receiver_evidence():
    records = history(event(evidence=counts(accepted=0, unknown=1)))

    results = evaluate_activation(
        records,
        [condition(metric="accepted", value=0)],
        activation=1,
    )

    assert results[0].verdict == EvidenceVerdict.INCONCLUSIVE


def test_condition_order_preserved():
    results = evaluate_activation(
        history(event()),
        [
            condition(value=1),
            condition(value=5),
            condition(stage="missing"),
        ],
        activation=1,
    )

    assert [item.verdict for item in results] == [
        EvidenceVerdict.MET,
        EvidenceVerdict.NOT_MET,
        EvidenceVerdict.INCONCLUSIVE,
    ]


def test_missing_batch_prevents_partial_assessment():
    missing = SimpleNamespace(
        kind="command_batch",
        activation=1,
        stage_id="observer",
        command=None,
    )

    results = evaluate_activation(
        history(event(), missing),
        [condition()],
        activation=1,
    )

    assert results[0].verdict == EvidenceVerdict.INCONCLUSIVE


def test_no_conditions():
    results = evaluate_activation(
        history(event()),
        [],
        activation=1,
    )

    assert results == ()


@pytest.mark.parametrize("activation", [0, -1, True, 1.5])
def test_invalid_activation(activation):
    with pytest.raises(ValueError):
        aggregate_command_counts(
            history(event()),
            activation=activation,
        )
