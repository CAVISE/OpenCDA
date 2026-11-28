"""Replay previously observed service outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
import logging
from typing import Any

from opencda.core.application.behavior.behavior_service_protocol import BehaviorService
from opencda.core.application.behavior.capability import Capability
from opencda.core.application.behavior.transport_message import TransportMessage
from opencda.core.attack.adversary_framework.message_filter import MessageFilter
from opencda.core.attack.adversary_framework.models import AttackStageResult, Status
from opencda.core.attack.adversary_framework.stage_registry import AttackStageRegistry
from opencda.core.attack.adversary_framework.utils import RestoreCallback, install_output_interceptor, log_stage_object_transition, safe_clone

logger = logging.getLogger("cavise.opencda.opencda.core.attack.adversary_framework.stages.replayer")


@AttackStageRegistry.register
class ReplayerStage:
    """Replay the previous outputs produced by the configured capability handlers."""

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
    description = "Replays the previous output observed on the configured capability handlers."  # noqa: DC01

    def __init__(self, capabilities: Sequence[Capability], params: Mapping[str, Any] | None = None) -> None:
        self.capabilities = tuple(capabilities)
        self._restore_callbacks: list[RestoreCallback] = []
        self._message_filter = MessageFilter.from_params(params)
        self._previous_outputs_by_binding: dict[tuple[int, Capability], Any] = {}

    def execute(self, services: Sequence[BehaviorService[Any, Any]]) -> AttackStageResult:
        self.deactivate()

        if not services:
            return AttackStageResult(
                stage_name=self.stage_name,
                status=Status.FAIL,
                reason="ReplayerStage received no target services.",
            )

        for service in services:
            for capability in self.capabilities:
                restore_callback = install_output_interceptor(
                    service,
                    capability,
                    rewrite_result=partial(self._replay_output, service, capability),
                )
                self._restore_callbacks.append(restore_callback)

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

    def _replay_output(
        self,
        service: BehaviorService[Any, Any],
        capability: Capability,
        output: Any,
    ) -> Any:
        binding_key = (id(service), capability)
        if self._message_filter is None:
            previous_output = self._previous_outputs_by_binding.get(binding_key)
            self._previous_outputs_by_binding[binding_key] = safe_clone(output)
            replayed_output = output if previous_output is None else safe_clone(previous_output)
        else:
            replayed_output = self._replay_filtered_output(binding_key, output, self._message_filter)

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

    def _replay_filtered_output(
        self, binding_key: tuple[int, Capability], output: Any, message_filter: MessageFilter
    ) -> Any:
        previous_messages = iter(self._previous_outputs_by_binding.get(binding_key, ()))
        current_messages: list[TransportMessage[Any]] = []

        def replay_message(message: TransportMessage[Any]) -> TransportMessage[Any]:
            current_messages.append(safe_clone(message))
            previous_message = next(previous_messages, None)
            return message if previous_message is None else safe_clone(previous_message)

        # Replace matching slots in traversal order. Keep the most recent batch
        # containing a match, including when unrelated traffic arrives in between.
        result = message_filter.transform_output(output, replay_message)
        if current_messages:
            self._previous_outputs_by_binding[binding_key] = tuple(current_messages)
        return result
