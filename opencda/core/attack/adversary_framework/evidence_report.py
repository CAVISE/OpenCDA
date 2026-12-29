"""Consolidated reporting for recorded simulation evidence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from .command_aggregation import evaluate_activation
from .evidence_evaluator import ConditionResult, EvidenceVerdict

if TYPE_CHECKING:
    from .attack import Attack


class OverallVerdict(str, Enum):
    """Overall assessment of configured evidence conditions."""

    NOT_CONFIGURED = "not_configured"
    MET = "met"
    NOT_MET = "not_met"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class ActivationReport:
    """Immutable evidence assessment for one activation."""

    attack_name: str
    activation: int
    verdict: OverallVerdict
    conditions: tuple[ConditionResult, ...]

    @property
    def total_conditions(self) -> int:
        return len(self.conditions)

    @property
    def satisfied_conditions(self) -> int:
        return sum(result.verdict == EvidenceVerdict.MET for result in self.conditions)

    @property
    def unsatisfied_conditions(self) -> int:
        return sum(result.verdict == EvidenceVerdict.NOT_MET for result in self.conditions)

    @property
    def inconclusive_conditions(self) -> int:
        return sum(result.verdict == EvidenceVerdict.INCONCLUSIVE for result in self.conditions)


def summarize_conditions(
    results: tuple[ConditionResult, ...],
) -> OverallVerdict:
    """Combine individual results using conservative evidence rules."""

    if not results:
        return OverallVerdict.NOT_CONFIGURED

    if any(result.verdict == EvidenceVerdict.INCONCLUSIVE for result in results):
        return OverallVerdict.INCONCLUSIVE

    if any(result.verdict == EvidenceVerdict.NOT_MET for result in results):
        return OverallVerdict.NOT_MET

    return OverallVerdict.MET


def build_activation_report(
    attack: Attack,
    *,
    activation: int,
) -> ActivationReport:
    """Build an assessment without modifying execution state."""

    results = evaluate_activation(
        attack.history,
        attack.spec.success_conditions,
        activation=activation,
    )

    return ActivationReport(
        attack_name=attack.spec.name,
        activation=activation,
        verdict=summarize_conditions(results),
        conditions=results,
    )
