"""Structured JSON export of recorded simulation evidence."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, TYPE_CHECKING

from .command_aggregation import aggregate_command_counts
from .evidence_report import build_activation_report
from .history import ExecutionEvent

if TYPE_CHECKING:
    from .attack import Attack


SCHEMA_VERSION = "1.0"


def serialize_event(event: ExecutionEvent) -> dict[str, Any]:
    """Serialize one immutable history event."""

    data = asdict(event)

    if event.command is not None:
        data["command"]["counts"] = asdict(event.command.counts())

    return data


def serialize_activation(
    attack: Attack,
    *,
    activation: int,
) -> dict[str, Any]:
    """Serialize condition assessments and stage counters."""

    report = build_activation_report(
        attack,
        activation=activation,
    )

    totals = aggregate_command_counts(
        attack.history,
        activation=activation,
    )

    data = asdict(report)

    data["condition_counts"] = {
        "total": report.total_conditions,
        "satisfied": report.satisfied_conditions,
        "unsatisfied": report.unsatisfied_conditions,
        "inconclusive": report.inconclusive_conditions,
    }

    data["stage_counts"] = {stage_id: asdict(counts) for stage_id, counts in sorted(totals.items())}

    return data


def build_evidence_document(
    attack: Attack,
) -> dict[str, Any]:
    """Build a complete evidence document from recorded history."""

    history = attack.history

    return {
        "schema_version": SCHEMA_VERSION,
        "attack_name": attack.spec.name,
        "lifecycle_status_at_export": attack.status.value,
        "activation_count": history.activation,
        "event_count": len(history.events),
        "events": [serialize_event(event) for event in history.events],
        "activations": [
            serialize_activation(
                attack,
                activation=activation,
            )
            for activation in range(
                1,
                history.activation + 1,
            )
        ],
    }


def evidence_json(attack: Attack) -> str:
    """Produce deterministic, standards-compliant JSON."""

    return (
        json.dumps(
            build_evidence_document(attack),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )


def export_evidence(
    attack: Attack,
    destination: str | Path,
) -> Path:
    """Save recorded evidence without overwriting existing files."""

    path = Path(destination)

    content = evidence_json(attack)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)

    return path
