"""Chronological execution history for attack instances."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .command_accounting import CommandBatch
    from .models import StageRuntime


@dataclass(frozen=True, slots=True)
class ExecutionEvent:
    """Immutable record of a lifecycle event."""

    sequence: int  # noqa: DC06
    tick: int | None
    attack_name: str
    activation: int | None
    kind: str
    status: str
    stage_id: str | None
    stage_type: str | None  # noqa: DC06
    reason: str
    command: CommandBatch | None = None


class ExecutionHistory:
    """Preserve execution events across attack activations."""

    def __init__(self, attack_name: str) -> None:
        self._attack_name = attack_name
        self._events: list[ExecutionEvent] = []
        self.tick: int | None = None
        self._activation = 0

    @property
    def next_sequence(self) -> int:
        return len(self._events) + 1

    @property
    def activation(self) -> int:
        return self._activation

    def start_activation(self) -> None:
        """Begin a new activation without deleting past events."""
        self._activation += 1

    def record(
        self,
        kind: str,
        status: str,
        stage: StageRuntime | None = None,
        *,
        reason: str = "",
        outside_activation: bool = False,
    ) -> None:
        """Append a lifecycle observation."""
        self._events.append(
            ExecutionEvent(
                sequence=self.next_sequence,
                tick=self.tick,
                attack_name=self._attack_name,
                activation=(None if outside_activation else self._activation or None),
                kind=kind,
                status=status,
                stage_id=stage.spec.id if stage else None,
                stage_type=stage.spec.type if stage else None,
                reason=reason,
            )
        )

    def record_command_gap(
        self,
        stage: StageRuntime,
        *,
        tick: int | None,
        activation: int,
        reason: str,
    ) -> None:
        """Keep an incomplete observation scoped to the original stage and activation."""
        self._events.append(
            ExecutionEvent(
                sequence=self.next_sequence,
                tick=tick,
                attack_name=self._attack_name,
                activation=activation,
                kind="command_evidence_gap",
                status="unknown",
                stage_id=stage.spec.id,
                stage_type=stage.spec.type,
                reason=reason,
            )
        )

    def record_command(
        self,
        stage: StageRuntime,
        batch: CommandBatch,
        *,
        tick: int,
        activation: int,
    ) -> ExecutionEvent:
        """Preserve receiver evidence and its original context."""

        event = ExecutionEvent(
            sequence=self.next_sequence,
            tick=tick,
            attack_name=self._attack_name,
            activation=activation,
            kind="command_batch",
            status=batch.outcome,
            stage_id=stage.spec.id,
            stage_type=stage.spec.type,
            reason=batch.missing_reason or batch.error_type or "",
            command=batch,
        )

        self._events.append(event)

        return event

    @property
    def events(self) -> tuple[ExecutionEvent, ...]:
        """Return a stable snapshot of recorded events."""
        return tuple(self._events)
