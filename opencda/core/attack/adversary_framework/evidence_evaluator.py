"""Evaluate recorded command evidence independently of execution status."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import operator

from .command_accounting import CommandCounts
from .models.success_condition import SuccessConditionSpec


class EvidenceVerdict(str, Enum):
    """Outcome of an evidence condition."""

    MET = "met"
    NOT_MET = "not_met"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class ConditionResult:
    """Immutable result of evaluating one evidence condition."""

    condition: SuccessConditionSpec
    actual: int | None
    verdict: EvidenceVerdict
    reason: str


_COMPARISONS = {
    "eq": operator.eq,
    "gt": operator.gt,
    "gte": operator.ge,
    "lt": operator.lt,
    "lte": operator.le,
}


_RECEIVER_METRICS = frozenset(
    {
        "accepted",
        "accepted_modified",
    }
)


def evaluate_command_condition(
    condition: SuccessConditionSpec,
    *,
    stage_id: str,
    counts: CommandCounts | None,
) -> ConditionResult:
    """Evaluate recorded counts for one stage and observation period."""

    if condition.stage_id != stage_id:
        return ConditionResult(
            condition=condition,
            actual=None,
            verdict=EvidenceVerdict.INCONCLUSIVE,
            reason="stage_mismatch",
        )

    if counts is None:
        return ConditionResult(
            condition=condition,
            actual=None,
            verdict=EvidenceVerdict.INCONCLUSIVE,
            reason="missing_evidence",
        )

    if condition.metric in _RECEIVER_METRICS and counts.unknown_acceptance > 0:
        return ConditionResult(
            condition=condition,
            actual=None,
            verdict=EvidenceVerdict.INCONCLUSIVE,
            reason="incomplete_receiver_evidence",
        )

    actual = getattr(counts, condition.metric)

    if type(actual) is not int or actual < 0:
        return ConditionResult(
            condition=condition,
            actual=None,
            verdict=EvidenceVerdict.INCONCLUSIVE,
            reason="invalid_measurement",
        )

    comparison = _COMPARISONS[condition.verb]
    satisfied = comparison(actual, condition.value)

    return ConditionResult(
        condition=condition,
        actual=actual,
        verdict=(EvidenceVerdict.MET if satisfied else EvidenceVerdict.NOT_MET),
        reason=("condition_satisfied" if satisfied else "condition_not_satisfied"),
    )
