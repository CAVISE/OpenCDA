"""Passive movement command accounting for Issue #213."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from opencda.core.application.behavior.transport_message import (
        TransportMessage,
    )
    from opencda.core.application.behavior.services.movement_controller import (
        MovementControllerRequestMessage,
    )
    from opencda.core.application.behavior.services.movement_controller.decision import (
        CommandDecision,
    )

    Command = TransportMessage[MovementControllerRequestMessage]


@dataclass(frozen=True, slots=True)
class CommandCounts:
    """Immutable message accounting summary."""

    observed: int
    matched: int
    modified: int
    accepted: int
    accepted_modified: int
    unknown_acceptance: int


@dataclass(frozen=True, slots=True)
class CommandBatch:
    """Evidence for one ordered command batch."""

    owner_id: str
    observed: int
    matched_slots: tuple[int, ...]
    modified_slots: tuple[int, ...]
    selected_slot: int | None
    selected_source: str | None  # noqa: DC06
    outcome: str
    error_type: str | None
    missing_reason: str | None

    def counts(self) -> CommandCounts:
        """Derive counters from recorded evidence."""

        accepted = self.selected_slot in self.matched_slots
        accepted_modified = self.selected_slot in self.modified_slots

        return CommandCounts(
            observed=self.observed,
            matched=len(self.matched_slots),
            modified=len(self.modified_slots),
            accepted=int(accepted),
            accepted_modified=int(accepted_modified),
            unknown_acceptance=(len(self.matched_slots) if self.missing_reason is not None else 0),
        )


@dataclass(frozen=True, slots=True)
class FilteredCommandBatch(CommandBatch):
    """All positions refer to the original inputs, including selected_slot."""

    dropped_slots: tuple[int, ...]

    def counts(self) -> CommandCounts:
        counts = CommandBatch.counts(self)
        if self.missing_reason is None:
            return counts
        # A removed occurrence never reached this receiver.
        return replace(counts, unknown_acceptance=counts.matched - len(self.dropped_slots))


@dataclass(frozen=True, slots=True)
class ReplayOrigin:
    """A scheduled batch has no single origin. Filtered replay retains the exact reused slots."""

    replayed: bool | None
    source_tick: int | None
    replayed_slots: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class ReplayCommandBatch(CommandBatch):
    """Scheduled batches cannot be paired by position, even when their lengths agree.

    selected_output_slot always indexes the emitted batch. selected_slot can
    identify a current input position only when a comparison exists.
    """

    replayed: bool | None
    source_tick: int | None
    output_count: int
    unpaired: bool
    selected_output_slot: int | None

    def counts(self) -> CommandCounts:
        counts = CommandBatch.counts(self)
        if not self.unpaired:
            return counts
        return replace(
            counts,
            accepted=int(self.selected_output_slot is not None),
            unknown_acceptance=self.output_count if self.missing_reason is not None else 0,
        )


@dataclass(frozen=True, slots=True)
class FilteredReplayCommandBatch(ReplayCommandBatch):
    """source_tick refers only to the reused slots when a batch mixes old and current messages."""

    replayed_slots: tuple[int, ...]


def measure_replay(
    *,
    owner_id: str,
    inputs: tuple[Command, ...],
    outputs: tuple[Command, ...],
    receipts: list[CommandDecision],
    origin: ReplayOrigin,
    matched_slots: tuple[int, ...] | None = None,
) -> ReplayCommandBatch:
    """Validate selection against the emitted objects, including empty output."""
    all_inputs = tuple(range(len(inputs)))
    matched = all_inputs if matched_slots is None else matched_slots
    unpaired = origin.replayed is None or len(inputs) != len(outputs)
    if origin.replayed_slots is None:
        if matched != all_inputs:
            raise ValueError("Whole-batch replay requires all input positions.")
    elif unpaired or origin.replayed_slots != matched[: len(origin.replayed_slots)] or bool(origin.replayed_slots) != origin.replayed:
        raise ValueError("Invalid filtered replay positions.")
    if origin.replayed is False and (unpaired or any(a is not b for a, b in zip(inputs, outputs, strict=True))):
        raise ValueError("An initial pass-through must preserve each occurrence.")

    # Without a pairing validate only the output and receipt. There is
    # no input pairing, so a selection cannot establish a modification.
    receipt = _measure_paired_commands(
        owner_id=owner_id,
        inputs=outputs if unpaired else inputs,
        outputs=outputs,
        matched_slots=tuple(range(len(outputs))) if unpaired else matched,
        receipts=receipts,
    )
    batch = ReplayCommandBatch(
        owner_id=owner_id,
        observed=len(inputs),
        matched_slots=matched,
        modified_slots=() if unpaired else receipt.modified_slots,
        selected_slot=None if unpaired else receipt.selected_slot,
        selected_source=receipt.selected_source,
        outcome=receipt.outcome,
        error_type=receipt.error_type,
        missing_reason=receipt.missing_reason,
        replayed=origin.replayed,
        source_tick=origin.source_tick,
        output_count=len(outputs),
        unpaired=unpaired,
        selected_output_slot=receipt.selected_slot,
    )
    if origin.replayed_slots is not None:
        return FilteredReplayCommandBatch(**asdict(batch), replayed_slots=origin.replayed_slots)
    return batch


def measure_commands(
    *,
    owner_id: str,
    inputs: tuple[Command, ...],
    outputs: tuple[Command, ...],
    matched_slots: tuple[int, ...],
    receipts: list[CommandDecision],
    dropped_slots: tuple[int, ...] = (),
) -> CommandBatch:
    """Accept paired batches or explicit, order-preserving removals."""
    if not dropped_slots:
        return _measure_paired_commands(owner_id=owner_id, inputs=inputs, outputs=outputs, matched_slots=matched_slots, receipts=receipts)

    if any(type(i) is not int or not 0 <= i < len(inputs) for i in (*matched_slots, *dropped_slots)):
        raise ValueError("Invalid original command slot.")
    matched = set(matched_slots)
    dropped = set(dropped_slots)
    if len(dropped) != len(dropped_slots) or not dropped.issubset(matched):
        raise ValueError("Each removed command must identify a unique matched slot.")

    kept = tuple(i for i in range(len(inputs)) if i not in dropped)
    if len(kept) != len(outputs) or any(inputs[i] is not out for i, out in zip(kept, outputs, strict=True)):
        raise ValueError("Survivors must be the exact original occurrences in order.")

    # Validate the receiver against its actual batch. Map its decision back once.
    receipt = _measure_paired_commands(
        owner_id=owner_id,
        inputs=tuple(inputs[i] for i in kept),
        outputs=outputs,
        matched_slots=tuple(j for j, i in enumerate(kept) if i in matched),
        receipts=receipts,
    )
    return FilteredCommandBatch(
        owner_id=owner_id,
        observed=len(inputs),
        matched_slots=tuple(sorted(matched)),
        dropped_slots=tuple(sorted(dropped)),
        modified_slots=(),
        selected_slot=kept[receipt.selected_slot] if receipt.selected_slot is not None else None,
        selected_source=receipt.selected_source,
        outcome=receipt.outcome,
        error_type=receipt.error_type,
        missing_reason=receipt.missing_reason,
    )


def _measure_paired_commands(
    *,
    owner_id: str,
    inputs: tuple[Command, ...],
    outputs: tuple[Command, ...],
    matched_slots: tuple[int, ...],
    receipts: list[CommandDecision],
) -> CommandBatch:
    """Measure a paired, order-preserving command batch."""

    if len(inputs) != len(outputs):
        raise ValueError("Expected exactly one output per input.")

    if any(type(i) is not int or not 0 <= i < len(inputs) for i in matched_slots):
        raise ValueError("Invalid matched command slot.")

    matched = tuple(sorted(set(matched_slots)))

    modified = tuple(i for i, (before, after) in enumerate(zip(inputs, outputs, strict=True)) if before != after)

    if not set(modified).issubset(matched):
        raise ValueError("A changed command has no matching stage slot.")

    selected = None
    source = None
    outcome = "unknown"
    error = None
    missing = None

    if not receipts:
        missing = "missing_decision"

    elif len(receipts) != 1:
        missing = "multiple_decisions"

    elif receipts[0].owner_id != owner_id:
        missing = "different_receiver"

    elif len({id(item) for item in outputs}) != len(outputs):
        missing = "ambiguous_occurrence"

    elif len(receipts[0].commands) != len(outputs):
        missing = "unlinked_batch"

    elif any(
        actual is not expected
        for actual, expected in zip(
            receipts[0].commands,
            outputs,
            strict=True,
        )
    ):
        missing = "unlinked_batch"

    else:
        receipt = receipts[0]
        index = receipt.selected_index

        if receipt.outcome == "empty":
            if outputs or index is not None:
                missing = "inconsistent_decision"
            else:
                outcome = "empty"

        elif receipt.outcome not in ("returned", "raised") or type(index) is not int or not 0 <= index < len(outputs):
            missing = "invalid_selection"

        else:
            selected = index
            source = outputs[index].src_service_type
            outcome = receipt.outcome
            error = receipt.error_type

    return CommandBatch(
        owner_id=owner_id,
        observed=len(inputs),
        matched_slots=matched,
        modified_slots=modified,
        selected_slot=selected,
        selected_source=source,
        outcome=outcome,
        error_type=error,
        missing_reason=missing,
    )
