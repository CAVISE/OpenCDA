"""Replay previous outputs or schedule complete messages by simulation tick."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
import logging
from typing import Any

from opencda.core.application.behavior.behavior_service_protocol import BehaviorService
from opencda.core.application.behavior.capability import Capability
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
        self._config = SchedulerConfig.parse(params) if params is not None else None
        self._tick: int | None = None
        self._schedulers: dict[tuple[int, Capability], MessageScheduler] = {}
        self._restore_callbacks: list[RestoreCallback] = []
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
        for scheduler in self._schedulers.values():
            scheduler.clear()
        self._schedulers.clear()

    def _replay_output(
        self,
        service: BehaviorService[Any, Any],
        capability: Capability,
        output: Any,
    ) -> Any:
        if self._config is not None:
            try:
                return self._schedule_output(service, capability, output)
            except Exception:
                self.deactivate()
                raise
        binding_key = (id(service), capability)
        previous_output = self._previous_outputs_by_binding.get(binding_key)
        self._previous_outputs_by_binding[binding_key] = safe_clone(output)

        if previous_output is None:
            replayed_output = output
        else:
            replayed_output = safe_clone(previous_output)

        log_stage_object_transition(
            logger,
            stage_name=self.stage_name,
            action="replayed",
            service=service,
            capability=capability,
            before=output,
            after=replayed_output,
        )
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
