"""Unit tests for offline evidence evaluation."""

from dataclasses import FrozenInstanceError, replace

import pytest

from opencda.core.attack.adversary_framework.command_accounting import (
    CommandCounts,
)
from opencda.core.attack.adversary_framework.evidence_evaluator import (
    EvidenceVerdict,
    evaluate_command_condition,
)
from opencda.core.attack.adversary_framework.models.success_condition import (
    SuccessConditionSpec,
)


COUNTS = CommandCounts(
    observed=4,
    matched=3,
    modified=2,
    accepted=1,
    accepted_modified=0,
    unknown_acceptance=0,
)


def condition(metric="observed", verb="eq", value=4):
    return SuccessConditionSpec(
        stage_id="observer",
        metric=metric,
        verb=verb,
        value=value,
    )


def evaluate(spec, counts=COUNTS):
    return evaluate_command_condition(
        spec,
        stage_id="observer",
        counts=counts,
    )


@pytest.mark.parametrize(
    "verb,threshold,expected",
    [
        ("eq", 4, True),
        ("eq", 3, False),
        ("gt", 3, True),
        ("gt", 4, False),
        ("gte", 4, True),
        ("gte", 5, False),
        ("lt", 5, True),
        ("lt", 4, False),
        ("lte", 4, True),
        ("lte", 3, False),
    ],
)
def test_numeric_comparisons(verb, threshold, expected):
    result = evaluate(condition("observed", verb, threshold))

    expected_verdict = EvidenceVerdict.MET if expected else EvidenceVerdict.NOT_MET

    assert result.verdict == expected_verdict
    assert result.actual == 4


@pytest.mark.parametrize(
    "metric,value",
    [
        ("observed", 4),
        ("matched", 3),
        ("modified", 2),
        ("accepted", 1),
        ("accepted_modified", 0),
    ],
)
def test_metric_selection(metric, value):
    result = evaluate(condition(metric, "eq", value))

    assert result.verdict == EvidenceVerdict.MET
    assert result.actual == value


def test_missing_evidence():
    result = evaluate(condition(), counts=None)

    assert result.verdict == EvidenceVerdict.INCONCLUSIVE
    assert result.actual is None
    assert result.reason == "missing_evidence"


def test_missing_evidence_cannot_satisfy_zero():
    result = evaluate(
        condition("observed", "eq", 0),
        counts=None,
    )

    assert result.verdict == EvidenceVerdict.INCONCLUSIVE


def test_measured_zero_is_valid():
    result = evaluate(condition("accepted_modified", "eq", 0))

    assert result.verdict == EvidenceVerdict.MET
    assert result.actual == 0


def test_wrong_stage():
    result = evaluate_command_condition(
        condition(),
        stage_id="another_stage",
        counts=COUNTS,
    )

    assert result.verdict == EvidenceVerdict.INCONCLUSIVE
    assert result.reason == "stage_mismatch"


@pytest.mark.parametrize(
    "metric",
    ["accepted", "accepted_modified"],
)
def test_unknown_receiver_evidence(metric):
    counts = replace(COUNTS, unknown_acceptance=1)

    result = evaluate(
        condition(metric, "gte", 0),
        counts,
    )

    assert result.verdict == EvidenceVerdict.INCONCLUSIVE
    assert result.actual is None


def test_observation_independent_of_receiver_evidence():
    counts = replace(COUNTS, unknown_acceptance=1)

    result = evaluate(condition(), counts)

    assert result.verdict == EvidenceVerdict.MET


def test_result_is_immutable():
    result = evaluate(condition())

    with pytest.raises(FrozenInstanceError):
        setattr(result, "actual", 999)


def test_condition_is_preserved():
    spec = condition()
    result = evaluate(spec)

    assert result.condition == spec
