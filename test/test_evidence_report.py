"""Unit and integration tests for consolidated evidence reporting."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from test.test_controller_decisions import controls_fixture as controls_fixture
from test.test_aggregation_integration import recording_fixture as recording_fixture

from opencda.core.attack.adversary_framework.evidence_report import (
    OverallVerdict,
    build_activation_report,
)

from opencda.core.attack.adversary_framework.models.attack_runtime import (
    RuntimeStatus,
)

from opencda.core.attack.adversary_framework.models.success_condition import (
    SuccessConditionSpec,
)


OBSERVED = SuccessConditionSpec("observer", "observed", "eq", 1)

ACCEPTED = SuccessConditionSpec("observer", "accepted", "eq", 1)

UNSATISFIED = SuccessConditionSpec("observer", "observed", "eq", 2)


def make_subject(history, conditions):
    """Create a passive reporting fixture."""

    return SimpleNamespace(
        history=history,
        status=RuntimeStatus.SUCCESS,
        spec=SimpleNamespace(
            name="integration_test",
            success_conditions=conditions,
        ),
    )


@pytest.mark.parametrize(
    "conditions,missing,expected,breakdown",
    [
        (
            (),
            False,
            OverallVerdict.NOT_CONFIGURED,
            (0, 0, 0),
        ),
        (
            (OBSERVED, ACCEPTED),
            False,
            OverallVerdict.MET,
            (2, 0, 0),
        ),
        (
            (UNSATISFIED,),
            False,
            OverallVerdict.NOT_MET,
            (0, 1, 0),
        ),
        (
            (OBSERVED, UNSATISFIED),
            False,
            OverallVerdict.NOT_MET,
            (1, 1, 0),
        ),
        (
            (ACCEPTED,),
            True,
            OverallVerdict.INCONCLUSIVE,
            (0, 0, 1),
        ),
        (
            (OBSERVED, ACCEPTED),
            True,
            OverallVerdict.INCONCLUSIVE,
            (1, 0, 1),
        ),
        (
            (UNSATISFIED, ACCEPTED),
            True,
            OverallVerdict.INCONCLUSIVE,
            (0, 1, 1),
        ),
        (
            (ACCEPTED, UNSATISFIED),
            True,
            OverallVerdict.INCONCLUSIVE,
            (0, 1, 1),
        ),
    ],
)
def test_overall_verdict(
    recording,
    conditions,
    missing,
    expected,
    breakdown,
):
    history, record = recording

    record(10, missing=missing)

    subject = make_subject(history, conditions)

    report = build_activation_report(
        subject,
        activation=1,
    )

    assert report.attack_name == "integration_test"
    assert report.activation == 1
    assert report.verdict == expected

    assert report.total_conditions == len(conditions)

    assert (
        report.satisfied_conditions,
        report.unsatisfied_conditions,
        report.inconclusive_conditions,
    ) == breakdown

    assert tuple(result.condition for result in report.conditions) == conditions

    assert subject.status == RuntimeStatus.SUCCESS


def test_missing_history_is_inconclusive(recording):
    history, _ = recording

    condition = SuccessConditionSpec("observer", "observed", "eq", 0)

    subject = make_subject(history, (condition,))

    report = build_activation_report(
        subject,
        activation=1,
    )

    assert report.verdict == OverallVerdict.INCONCLUSIVE
    assert report.inconclusive_conditions == 1


def test_historical_activation_reports(recording):
    history, record = recording

    record(10)
    record(11)

    history.start_activation()

    record(20)

    subject = make_subject(history, (UNSATISFIED,))

    original_events = history.events

    first = build_activation_report(
        subject,
        activation=1,
    )

    second = build_activation_report(
        subject,
        activation=2,
    )

    assert first.activation == 1
    assert second.activation == 2

    assert first.verdict == OverallVerdict.MET
    assert second.verdict == OverallVerdict.NOT_MET

    assert first.conditions[0].actual == 2
    assert second.conditions[0].actual == 1

    assert history.events == original_events
    assert history.activation == 2


def test_report_is_immutable(recording):
    history, record = recording

    record(10)

    subject = make_subject(history, (OBSERVED,))

    report = build_activation_report(
        subject,
        activation=1,
    )

    with pytest.raises(FrozenInstanceError):
        setattr(report, "activation", 999)


@pytest.mark.parametrize(
    "activation",
    [0, -1, True, 1.5],
)
def test_invalid_report_activation(recording, activation):
    history, record = recording

    record(10)

    subject = make_subject(history, (OBSERVED,))

    with pytest.raises(ValueError):
        build_activation_report(
            subject,
            activation=activation,
        )
