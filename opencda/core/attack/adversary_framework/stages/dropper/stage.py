"""Drop service outputs produced by configured capability handlers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
import logging
import random
from typing import Any

from opencda.core.application.behavior.behavior_service_protocol import BehaviorService
from opencda.core.application.behavior.capability import Capability
from opencda.core.application.behavior.transport_message import TransportMessage
from opencda.core.attack.adversary_framework.message_filter import FilterTrace, MessageFilter
from opencda.core.attack.adversary_framework.models import AttackStageResult, Status
from opencda.core.attack.adversary_framework.models.config_error import ConfigError, at_config_path, check_config_keys
from opencda.core.attack.adversary_framework.stage_registry import AttackStageRegistry
from opencda.core.attack.adversary_framework.utils import RestoreCallback, install_output_interceptor, log_stage_object_transition

logger = logging.getLogger("cavise.opencda.opencda.core.attack.adversary_framework.stages.dropper")


@AttackStageRegistry.register
class DropperStage:
    """Replace selected message-producing outputs with an empty batch."""

    persistent_effect = True
    command_observer: Callable[[Any, tuple[Any, ...], tuple[Any, ...], tuple[int, ...], tuple[int, ...]], None] | None = None
    stage_name = "dropper"
    supported_capabilities = (
        Capability.REQUEST_OBSERVE,
        Capability.REQUEST_SUBMIT,
        Capability.RESPONSE_OBSERVE,
        Capability.RESPONSE_SUBMIT,
        Capability.COMMAND_OBSERVE,
        Capability.COMMAND_SUBMIT,
    )
    default_capabilities = (Capability.RESPONSE_SUBMIT,)
    description = "Drops outputs returned by the configured message capability handlers."  # noqa: DC01
    _default_drop_rate = 1.0

    def __init__(self, capabilities: Sequence[Capability], params: Mapping[str, Any] | None = None) -> None:
        if params is not None:
            check_config_keys(params, {"drop_rate", "seed", "message_filter"})
        self.capabilities = tuple(capabilities)
        self._restore_callbacks: list[RestoreCallback] = []
        self._drop_rate = self._parse_drop_rate(params)
        self._message_filter = MessageFilter.from_params(params)

        seed = None if params is None else params.get("seed", None)
        with at_config_path("seed"):
            self._rng = random.Random(seed)

    def execute(self, services: Sequence[BehaviorService[Any, Any]]) -> AttackStageResult:
        self.deactivate()

        if not services:
            return AttackStageResult(
                stage_name=self.stage_name,
                status=Status.FAIL,
                reason="DropperStage received no target services.",
            )

        for service in services:
            for capability in self.capabilities:
                restore_callback = install_output_interceptor(
                    service,
                    capability,
                    rewrite_result=partial(self._drop_output, service, capability),
                )
                self._restore_callbacks.append(restore_callback)

        return AttackStageResult(
            stage_name=self.stage_name,
            status=Status.SUCCESS,
            reason=(
                f"Installed droppers for {len(self.capabilities)} capability handler(s) on "
                f"{len(services)} service(s) with drop_rate={self._drop_rate}."
            ),
        )

    def deactivate(self) -> None:
        """Remove all active interceptors installed by this stage."""
        while self._restore_callbacks:
            restore_callback = self._restore_callbacks.pop()
            restore_callback()

    def _drop_output(
        self,
        service: BehaviorService[Any, Any],
        capability: Capability,
        output: Any,
    ) -> Any:
        observer = self.command_observer if capability == Capability.COMMAND_OBSERVE else None
        if observer is not None and isinstance(output, tuple) and all(isinstance(item, TransportMessage) for item in output):
            trace = FilterTrace()
            message_filter = self._message_filter or MessageFilter()
            dropped_output = message_filter.transform_output(output, self._drop_matching_message, trace=trace)
            try:
                observer(service, output, dropped_output, tuple(trace.removed), tuple(trace.matched))
            except Exception:
                logger.exception("Could not record filtered command evidence.")
        elif self._message_filter is None:
            dropped_output = self._drop_output_value(output)
        else:
            batch = tuple(output) if self._is_batch_output(output) and not isinstance(output, (tuple, list)) else output
            dropped_output = self._message_filter.transform_output(batch, self._drop_matching_message)
        log_stage_object_transition(
            logger,
            stage_name=self.stage_name,
            action="dropped",
            service=service,
            capability=capability,
            before=output,
            after=dropped_output,
        )
        return dropped_output

    def _drop_matching_message(self, message: TransportMessage[Any]) -> TransportMessage[Any] | None:
        if self._drop_rate >= 1.0 or (self._drop_rate > 0.0 and self._should_drop()):
            return None
        return message

    def _drop_output_value(self, output: Any) -> Any:
        is_batch_output = self._is_batch_output(output)
        if self._drop_rate <= 0.0:
            if is_batch_output:
                return tuple(output)
            return output
        if self._drop_rate >= 1.0:
            return ()
        if is_batch_output:
            return tuple(item for item in output if not self._should_drop())
        if self._should_drop():
            return ()
        return output

    @staticmethod
    def _is_batch_output(output: Any) -> bool:
        return isinstance(output, Iterable) and not isinstance(output, (str, bytes, bytearray, Mapping))

    def _should_drop(self) -> bool:
        return self._rng.random() < self._drop_rate

    @classmethod
    def _parse_drop_rate(cls, params: Mapping[str, Any] | None) -> float:
        if params is None:
            return cls._default_drop_rate

        raw_drop_rate = params.get("drop_rate", cls._default_drop_rate)
        if not isinstance(raw_drop_rate, float):
            raise ConfigError("drop_rate", "Expected a float from 0.0 to 1.0.")

        drop_rate = float(raw_drop_rate)
        if not 0.0 <= drop_rate <= 1.0:
            raise ConfigError("drop_rate", "Expected a value between 0.0 and 1.0.")
        return drop_rate
