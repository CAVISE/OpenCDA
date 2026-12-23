"""Aggregate recorded command evidence by stage and activation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict

from .command_accounting import CommandCounts, ReplayCommandBatch
from .evidence_evaluator import (
    ConditionResult,
    EvidenceVerdict,
    evaluate_command_condition,
)
from .history import ExecutionHistory
from .models.success_condition import SuccessConditionSpec


def aggregate_command_counts(
    history: ExecutionHistory,
    *,
    activation: int,
) -> dict[str, CommandCounts]:
    """Aggregate recorded command batches within one activation."""

    if type(activation) is not int or activation < 1:
        raise ValueError("Activation must be a positive integer.")

    totals: dict[str, Counter[str]] = {}
    incomplete: set[str] = set()

    for event in history.events:
        if event.kind not in ("command_batch", "command_evidence_gap"):
            continue

        if event.activation != activation:
            continue

        stage_id = event.stage_id

        if not stage_id:
            raise ValueError("A command event has no stage ID.")

        if event.command is None:
            incomplete.add(stage_id)
            continue

        counts = event.command.counts()
        values = asdict(counts)

        if any(type(value) is not int or value < 0 for value in values.values()):
            incomplete.add(stage_id)
            continue

        totals.setdefault(stage_id, Counter()).update(values)

    return {stage_id: CommandCounts(**values) for stage_id, values in totals.items() if stage_id not in incomplete}


def evaluate_activation(
    history: ExecutionHistory,
    conditions: Sequence[SuccessConditionSpec],
    *,
    activation: int,
) -> tuple[ConditionResult, ...]:
    """Evaluate configured conditions against one activation."""

    totals = aggregate_command_counts(
        history,
        activation=activation,
    )

    # A receiver selection can be known without a comparable input slot.
    # A scheduler tick with no output has no released commands to compare.
    unpaired_reasons = {
        event.stage_id: "unpaired_schedule" if event.command.replayed is None else "unpaired_replay"
        for event in history.events
        if event.kind == "command_batch"
        and event.activation == activation
        and isinstance(event.command, ReplayCommandBatch)
        and event.command.unpaired
        and (event.command.replayed is not None or event.command.output_count)
    }

    return tuple(
        ConditionResult(condition, None, EvidenceVerdict.INCONCLUSIVE, unpaired_reasons[condition.stage_id])
        if condition.stage_id in unpaired_reasons and condition.metric in ("modified", "accepted_modified")
        else evaluate_command_condition(
            condition,
            stage_id=condition.stage_id,
            counts=totals.get(condition.stage_id),
        )
        for condition in conditions
    )
