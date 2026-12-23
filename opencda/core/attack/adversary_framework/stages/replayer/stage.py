"""Replay previous outputs or schedule complete messages by simulation tick."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
import logging
from typing import Any

from opencda.core.application.behavior.behavior_service_protocol import BehaviorService
from opencda.core.application.behavior.capability import Capability
from opencda.core.application.behavior.transport_message import TransportMessage
from opencda.core.attack.adversary_framework.command_accounting import ReplayOrigin
from opencda.core.attack.adversary_framework.message_filter import FilterTrace, MessageFilter
from opencda.core.attack.adversary_framework.models import AttackStageResult, Status
from opencda.core.attack.adversary_framework.stage_registry import AttackStageRegistry
from opencda.core.attack.adversary_framework.utils import RestoreCallback, install_output_interceptor, log_stage_object_transition, safe_clone

from .config import SchedulerConfig
from .scheduler import MessageScheduler

logger = logging.getLogger("cavise.opencda.opencda.core.attack.adversary_framework.stages.replayer")


@AttackStageRegistry.register
class ReplayerStage:
    """Replay previous batches, or schedule messages when params are supplied."""

    persistent_effect = True
    command_observer: Callable[[Any, tuple[Any, ...], tuple[Any, ...], ReplayOrigin, tuple[int, ...] | None], int | None] | None = None
    stage_name = "replayer"
    supported_capabilities = (
        Capability.REQUEST_OBSERVE,
        Capability.REQUEST_SUBMIT,
        Capability.RESPONSE_OBSERVE,
        Capability.RESPONSE_SUBMIT,
        Capability.COMMAND_OBSERVE,
        Capability.COMMAND_SUBMIT,
    )
    default_capabilities = (Capability.RESPONSE_SUBMIT,)
    description = "Replays previous outputs or schedules messages by simulation tick."  # noqa: DC01

    def __init__(self, capabilities: Sequence[Capability], params: Mapping[str, Any] | None = None) -> None:
        self.capabilities = tuple(capabilities)
        self._message_filter = MessageFilter.from_params(params)
        self._config: SchedulerConfig | None = None
        if self._message_filter is not None:
            if params is not None and len(params) > 1:
                raise ValueError("'params.message_filter' cannot be combined with scheduler settings.")
        elif params is not None:
            self._config = SchedulerConfig.parse(params)
        self._tick: int | None = None
        self._schedulers: dict[tuple[int, Capability], MessageScheduler] = {}
        self._restore_callbacks: list[RestoreCallback] = []
        self._command_ticks: dict[tuple[int, Capability], int] = {}
        self._previous_outputs_by_binding: dict[tuple[int, Capability], Any] = {}

    def set_simulation_tick(self, tick: int) -> None:
        """Receive the current tick before handlers run; never infer time from calls."""
        if type(tick) is not int or tick < 0:
            raise ValueError("Simulation tick must be a non-negative integer.")
        if self._schedulers and self._tick is not None and tick < self._tick:
            self.deactivate()
            raise ValueError("Simulation tick cannot go backwards while a replayer is active.")
        self._tick = tick

    def execute(self, services: Sequence[BehaviorService[Any, Any]]) -> AttackStageResult:
        self.deactivate()

        if not services:
            return AttackStageResult(
                stage_name=self.stage_name,
                status=Status.FAIL,
                reason="ReplayerStage received no target services.",
            )

        try:
            for service in services:
                for capability in self.capabilities:
                    key = (id(service), capability)
                    if self._config is not None:
                        if self._tick is None:
                            raise RuntimeError("Scheduled replayer requires a simulation tick before activation.")
                        if key in self._schedulers:
                            continue
                        self._schedulers[key] = MessageScheduler(self._config, self._tick)
                    restore_callback = install_output_interceptor(
                        service,
                        capability,
                        rewrite_result=partial(self._replay_output, service, capability),
                    )
                    self._restore_callbacks.append(restore_callback)
        except Exception:
            self.deactivate()
            raise

        return AttackStageResult(
            stage_name=self.stage_name,
            status=Status.SUCCESS,
            reason=f"Installed replayers for {len(self.capabilities)} capability handler(s) on {len(services)} service(s).",
        )

    def deactivate(self) -> None:
        """Remove active interceptors and clear replay history."""
        while self._restore_callbacks:
            restore_callback = self._restore_callbacks.pop()
            restore_callback()

        self._previous_outputs_by_binding.clear()
        self._command_ticks.clear()
        for scheduler in self._schedulers.values():
            scheduler.clear()
        self._schedulers.clear()

    def _replay_output(
        self,
        service: BehaviorService[Any, Any],
        capability: Capability,
        output: Any,
    ) -> Any:
        binding_key = (id(service), capability)
        observer = self.command_observer if capability == Capability.COMMAND_OBSERVE else None
        trace = FilterTrace() if observer is not None and self._message_filter is not None else None
        previous_output = self._previous_outputs_by_binding.get(binding_key)
        if self._config is not None:
            try:
                replayed_output = self._schedule_output(service, capability, output)
            except Exception:
                self.deactivate()
                raise
        else:
            if self._message_filter is None:
                self._previous_outputs_by_binding[binding_key] = safe_clone(output)
                replayed_output = output if previous_output is None else safe_clone(previous_output)
            else:
                replayed_output = self._replay_filtered_output(binding_key, output, self._message_filter, trace)

            log_stage_object_transition(
                logger,
                stage_name=self.stage_name,
                action="replayed",
                service=service,
                capability=capability,
                before=output,
                after=replayed_output,
            )

        if capability == Capability.COMMAND_OBSERVE:
            # Only a stored batch replaces its clock. A filter miss retains the previous match.
            stored = self._config is None and (
                self._message_filter is None or self._previous_outputs_by_binding.get(binding_key) is not previous_output
            )
            previous_tick = self._command_ticks.pop(binding_key, None) if stored else None
            if observer is not None and isinstance(output, tuple) and isinstance(replayed_output, tuple):
                try:
                    matched = None
                    if self._config is not None:
                        # Delayed or reordered output has no single input clock or safe positional pairing.
                        origin = ReplayOrigin(None, None)
                    elif trace is not None:
                        matched = tuple(trace.matched)
                        reused = matched[: len(previous_output)] if previous_output is not None else ()
                        origin = ReplayOrigin(bool(reused), previous_tick, reused)
                    else:
                        origin = ReplayOrigin(previous_output is not None, previous_tick)
                    tick = observer(service, output, replayed_output, origin, matched)
                    if stored and tick is not None:
                        self._command_ticks[binding_key] = tick
                except Exception:
                    logger.exception("Could not record command replay evidence.")
        return replayed_output

    def _schedule_output(self, service: BehaviorService[Any, Any], capability: Capability, output: Any) -> Any:
        scheduler = self._schedulers[(id(service), capability)]
        assert self._tick is not None
        is_aim_response = service.service_type == "aim_client" and capability == Capability.RESPONSE_OBSERVE
        # This binding returns (AIM message batch, current self-informer data).
        messages = output[0] if is_aim_response else output
        scheduled = scheduler.process(messages, self._tick)
        result = (scheduled, output[1]) if is_aim_response else scheduled
        log_stage_object_transition(
            logger,
            stage_name=self.stage_name,
            action="scheduled",
            service=service,
            capability=capability,
            before=output,
            after=result,
        )
        return result

    def _replay_filtered_output(
        self, binding_key: tuple[int, Capability], output: Any, message_filter: MessageFilter, trace: FilterTrace | None = None
    ) -> Any:
        previous_messages = iter(self._previous_outputs_by_binding.get(binding_key, ()))
        current_messages: list[TransportMessage[Any]] = []

        def replay_message(message: TransportMessage[Any]) -> TransportMessage[Any]:
            current_messages.append(safe_clone(message))
            previous_message = next(previous_messages, None)
            return message if previous_message is None else safe_clone(previous_message)

        # Replace matching slots in traversal order. Keep the most recent batch
        # containing a match, including when unrelated traffic arrives in between.
        result = message_filter.transform_output(output, replay_message, trace=trace)
        if current_messages:
            self._previous_outputs_by_binding[binding_key] = tuple(current_messages)
        return result
