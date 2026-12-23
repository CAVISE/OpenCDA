"""Synchronous command evidence collection for Issue #213."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING
import logging

from .command_accounting import CommandBatch, ReplayCommandBatch, ReplayOrigin, measure_commands, measure_replay
from .models import RuntimeStatus

if TYPE_CHECKING:
    from opencda.core.application.behavior.services.movement_controller.decision import (
        CommandDecision,
    )
    from .attack import Attack

    from opencda.core.application.behavior.transport_message import (
        TransportMessage,
    )

    from opencda.core.application.behavior.services.movement_controller import (
        MovementController,
        MovementControllerRequestMessage,
    )

    Command = TransportMessage[MovementControllerRequestMessage]


logger = logging.getLogger(__name__)


def prepare_command_recording(
    attack: Attack,
    stage_id: str,
    *,
    owner_id: str,
    inputs: tuple[Command, ...],
    outputs: tuple[Command, ...],
    matched_slots: tuple[int, ...],
    dropped_slots: tuple[int, ...] = (),
    replay: ReplayOrigin | None = None,
) -> Callable[[list[CommandDecision]], None] | None:
    """Prepare evidence collection for one command batch."""

    history = attack.history
    stage = attack.get_stage_runtime(stage_id)

    tick = history.tick
    activation = history.activation

    if activation == 0 or stage.status != RuntimeStatus.ACTIVE:
        return None
    if tick is None:
        history.record_command_gap(stage, tick=None, activation=activation, reason="missing_tick")
        return None

    def record(receipts: list[CommandDecision]) -> None:
        try:
            batch: CommandBatch
            if replay is None:
                batch = measure_commands(
                    owner_id=owner_id,
                    inputs=inputs,
                    outputs=outputs,
                    matched_slots=matched_slots,
                    receipts=receipts,
                    dropped_slots=dropped_slots,
                )
            else:
                if dropped_slots:
                    raise ValueError("Replay evidence cannot declare dropped slots.")
                batch = measure_replay(
                    owner_id=owner_id, inputs=inputs, outputs=outputs, receipts=receipts, origin=replay, matched_slots=matched_slots
                )

            if history.tick != tick or history.activation != activation or stage.status != RuntimeStatus.ACTIVE:
                if isinstance(batch, ReplayCommandBatch):
                    batch = replace(batch, selected_output_slot=None)
                batch = replace(
                    batch,
                    selected_slot=None,
                    selected_source=None,
                    outcome="unknown",
                    error_type=None,
                    missing_reason="scope_changed",
                )

            history.record_command(
                stage,
                batch,
                tick=tick,
                activation=activation,
            )

        except Exception:
            history.record_command_gap(stage, tick=tick, activation=activation, reason="collection_failed")
            logger.exception(
                "Command evidence collection failed for stage %s at tick %s.",
                stage_id,
                tick,
            )

    return record


def _register_decision(
    attack: Attack,
    stage_id: str,
    controller: MovementController,
    inputs: tuple[Command, ...],
    outputs: tuple[Command, ...],
    *,
    matched_slots: tuple[int, ...] | None = None,
    dropped_slots: tuple[int, ...] = (),
    replay: ReplayOrigin | None = None,
) -> None:
    """Register once per invocation, retaining any setup failure in the evidence."""
    history = attack.history
    tick, activation = history.tick, history.activation
    try:
        owner_id = controller.get_state().owner_id
        if owner_id is None:
            stage = attack.get_stage_runtime(stage_id)
            if activation and stage.status == RuntimeStatus.ACTIVE:
                history.record_command_gap(stage, tick=tick, activation=activation, reason="missing_owner_id")
            return

        record = prepare_command_recording(
            attack,
            stage_id,
            owner_id=owner_id,
            inputs=inputs,
            outputs=outputs,
            matched_slots=tuple(range(len(inputs))) if matched_slots is None else matched_slots,
            dropped_slots=dropped_slots,
            replay=replay,
        )
        if record is not None:
            controller.on_current_decision(
                lambda decision: record([decision]),
                on_filter_error=lambda: history.record_command_gap(
                    attack.get_stage_runtime(stage_id), tick=tick, activation=activation, reason="filter_failed"
                ),
            )
    except Exception:
        stage = attack.get_stage_runtime(stage_id)
        if activation and stage.status == RuntimeStatus.ACTIVE:
            history.record_command_gap(stage, tick=tick, activation=activation, reason="registration_failed")
        # The stage logs observer failures without interrupting control.
        raise


def bind_command_observers(attack: Attack) -> None:
    """Connect command batches and their stage-specific matches to receiver decisions."""
    from weakref import ref

    from opencda.core.application.behavior.capability import Capability
    from .stages.dropper.stage import DropperStage
    from .stages.replayer.stage import ReplayerStage
    from .stages.sniffer.stage import SnifferStage
    from .stages.spoofer.stage import SpooferStage

    attack_ref = ref(attack)
    for runtime in attack.stage_runtimes:
        observer = runtime.stage

        if not isinstance(observer, (SnifferStage, DropperStage, SpooferStage, ReplayerStage)):
            continue

        if Capability.COMMAND_OBSERVE not in observer.capabilities:
            continue

        if isinstance(observer, ReplayerStage):

            def observed_replay(
                controller: MovementController,
                inputs: tuple[Command, ...],
                outputs: tuple[Command, ...],
                origin: ReplayOrigin,
                matched_slots: tuple[int, ...] | None,
                *,
                stage_id: str = runtime.spec.id,
            ) -> int | None:
                current = attack_ref()
                if current is None or controller.service_type != "movement_controller":
                    return None

                tick = current.history.tick
                _register_decision(
                    current,
                    stage_id,
                    controller,
                    inputs,
                    outputs,
                    matched_slots=matched_slots,
                    replay=replace(origin, source_tick=tick) if origin.replayed is False else origin,
                )
                return tick

            observer.command_observer = observed_replay
            continue

        def observed(
            controller: MovementController,
            output: tuple[Command, ...],
            survivors: tuple[Command, ...] | None = None,
            dropped_slots: tuple[int, ...] = (),
            matched_slots: tuple[int, ...] | None = None,
            *,
            stage_id: str = runtime.spec.id,
        ) -> None:
            current = attack_ref()

            if current is None:
                return

            if controller.service_type != "movement_controller":
                return

            commands = tuple(output)

            _register_decision(
                current,
                stage_id,
                controller,
                commands,
                commands if survivors is None else survivors,
                dropped_slots=dropped_slots,
                matched_slots=matched_slots,
            )

        observer.command_observer = observed
