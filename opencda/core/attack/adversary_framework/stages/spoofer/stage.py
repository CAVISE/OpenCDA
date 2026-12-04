"""Spoof selected fields inside TransportMessage outputs."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, MutableSequence, Sequence
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
import logging
import re
from typing import Any

from opencda.core.application.behavior.behavior_service_protocol import BehaviorService
from opencda.core.application.behavior.capability import Capability
from opencda.core.application.behavior.transport_message import TransportMessage
from opencda.core.attack.adversary_framework.models import AttackStageResult, Status
from opencda.core.attack.adversary_framework.models.config_error import ConfigError, check_config_keys
from opencda.core.attack.adversary_framework.stage_registry import AttackStageRegistry
from opencda.core.attack.adversary_framework.utils import RestoreCallback, install_output_interceptor, log_stage_object_transition, safe_clone

logger = logging.getLogger("cavise.opencda.opencda.core.attack.adversary_framework.stages.spoofer")

_BRACKET_INDEX_PATTERN = re.compile(r"\[(\d+)\]")
_ENVELOPE_FIELDS = {field.name: field.type for field in fields(TransportMessage)}
_MISSING_REASONS = {
    IndexError: "index is out of range",
    KeyError: "mapping key is absent",
    AttributeError: "field is absent",
}


@dataclass(frozen=True, slots=True)
class RewriteRule:
    """Single message rewrite rule configured through stage params."""

    path: tuple[str, ...]
    operation: str
    value: Any


@AttackStageRegistry.register
class SpooferStage:
    """Rewrite configured fields on TransportMessage envelopes and payloads."""

    persistent_effect = True
    stage_name = "spoofer"
    supported_capabilities = (
        Capability.REQUEST_SUBMIT,
        Capability.RESPONSE_SUBMIT,
        Capability.COMMAND_OBSERVE,
        Capability.COMMAND_SUBMIT,
    )
    default_capabilities = (Capability.REQUEST_SUBMIT,)
    description = "Spoofs TransportMessage envelope or payload fields according to configured rewrite rules."  # noqa: DC01
    _supported_operations = frozenset({"set", "add", "multiply"})

    def __init__(self, capabilities: Sequence[Capability], params: Mapping[str, Any] | None = None) -> None:
        self.capabilities = tuple(capabilities)
        self._restore_callbacks: list[RestoreCallback] = []
        self.rewrite_rules = self._parse_rewrite_rules(params)
        self.config_path = self.stage_name
        self._reported_missing: set[tuple[int, str]] = set()

    def execute(self, services: Sequence[BehaviorService[Any, Any]]) -> AttackStageResult:
        self.deactivate()

        if not services:
            return AttackStageResult(
                stage_name=self.stage_name,
                status=Status.FAIL,
                reason="SpooferStage received no target services.",
            )

        for service in services:
            for capability in self.capabilities:
                restore_callback = install_output_interceptor(
                    service,
                    capability,
                    rewrite_result=partial(self._spoof_output, service, capability),
                )
                self._restore_callbacks.append(restore_callback)

        return AttackStageResult(
            stage_name=self.stage_name,
            status=Status.SUCCESS,
            reason=f"Installed spoofers for {len(self.capabilities)} capability handler(s) on {len(services)} service(s).",
        )

    def deactivate(self) -> None:
        """Remove all active interceptors installed by this stage."""
        while self._restore_callbacks:
            restore_callback = self._restore_callbacks.pop()
            restore_callback()

    def _spoof_output(
        self,
        service: BehaviorService[Any, Any],
        capability: Capability,
        output: Any,
    ) -> Any:
        spoofed_output = self._spoof_output_value(output)
        log_stage_object_transition(
            logger,
            stage_name=self.stage_name,
            action="spoofed",
            service=service,
            capability=capability,
            before=output,
            after=spoofed_output,
        )
        return spoofed_output

    def _spoof_output_value(self, output: Any) -> Any:
        if isinstance(output, TransportMessage):
            return self._spoof_message(output)
        if isinstance(output, tuple):
            return tuple(self._spoof_output_value(item) for item in output)
        if isinstance(output, list):
            return [self._spoof_output_value(item) for item in output]
        return output

    def _spoof_message(self, message: TransportMessage[Any]) -> TransportMessage[Any]:
        rewritten_message: TransportMessage[Any] = message
        has_changes = False

        for index, rewrite_rule in enumerate(self.rewrite_rules):
            try:
                current_value = self._resolve_path_value(rewritten_message, rewrite_rule.path)
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                reason = _MISSING_REASONS.get(type(exc), "value cannot be traversed")
                if (index, reason) not in self._reported_missing:
                    logger.warning(
                        "%s.params.rewrites[%d].path: skipping rule for '%s' because %s.",
                        self.config_path,
                        index,
                        ".".join(rewrite_rule.path),
                        reason,
                    )
                    self._reported_missing.add((index, reason))
                continue

            if not has_changes:
                rewritten_message = safe_clone(message)
                has_changes = True
                current_value = self._resolve_path_value(rewritten_message, rewrite_rule.path)

            try:
                spoofed_value = self._apply_operation(current_value, rewrite_rule)
            except (TypeError, ValueError, OverflowError) as exc:
                raise TypeError(f"{self.config_path}.params.rewrites[{index}].value: {exc}") from exc
            try:
                self._assign_path_value(rewritten_message, rewrite_rule.path, spoofed_value)
            except (TypeError, ValueError, AttributeError, IndexError, KeyError) as exc:
                raise TypeError(f"{self.config_path}.params.rewrites[{index}].path: {exc}") from exc

        return rewritten_message

    @classmethod
    def _parse_rewrite_rules(cls, params: Mapping[str, Any] | None) -> tuple[RewriteRule, ...]:
        if params is not None:
            check_config_keys(params, {"rewrites"})
        raw_rewrites = params.get("rewrites") if params is not None else None
        if not isinstance(raw_rewrites, Sequence) or isinstance(raw_rewrites, (str, bytes, bytearray)):
            raise ConfigError("rewrites", "Expected a list of rewrite rules.")
        if not raw_rewrites:
            raise ConfigError("rewrites", "Expected at least one rewrite rule.")

        rewrite_rules: list[RewriteRule] = []
        for index, raw_rewrite in enumerate(raw_rewrites):
            location = f"rewrites[{index}]"
            if not isinstance(raw_rewrite, Mapping):
                raise ConfigError(location, "Expected a mapping.")
            check_config_keys(raw_rewrite, {"path", "operation", "value"}, prefix=f"{location}.")

            raw_path = raw_rewrite.get("path")
            if not isinstance(raw_path, str) or not raw_path:
                raise ConfigError(f"{location}.path", "Expected a non-empty string.")

            try:
                path = cls._tokenize_path(raw_path)
            except ValueError as exc:
                raise ConfigError(f"{location}.path", f"Invalid path '{raw_path}': {exc}") from exc

            if path[0] not in _ENVELOPE_FIELDS:
                raise ConfigError(f"{location}.path", f"Unknown transport message field '{path[0]}'.")
            if _ENVELOPE_FIELDS[path[0]] is str and len(path) > 1:
                raise ConfigError(f"{location}.path", f"Transport message field '{path[0]}' is a string and has no nested message fields.")

            operation = str(raw_rewrite.get("operation", "set"))
            if operation not in cls._supported_operations:
                supported = ", ".join(sorted(cls._supported_operations))
                raise ConfigError(f"{location}.operation", f"Unsupported operation '{operation}'. Supported operations: [{supported}].")

            if "value" not in raw_rewrite:
                raise ConfigError(f"{location}.value", "Required field is missing.")

            rewrite_rules.append(
                RewriteRule(
                    path=path,
                    operation=operation,
                    value=raw_rewrite["value"],
                )
            )

        return tuple(rewrite_rules)

    @staticmethod
    def _tokenize_path(raw_path: str) -> tuple[str, ...]:
        """Split a dotted path with optional ``[N]`` index segments into atomic segments."""
        converted = _BRACKET_INDEX_PATTERN.sub(r".\1", raw_path)
        if "[" in converted or "]" in converted:
            raise ValueError("brackets must enclose a non-negative integer index")
        segments = converted.split(".")
        if segments and segments[0] == "":
            segments = segments[1:]
        if not segments or any(not segment for segment in segments):
            raise ValueError("empty path segment")
        return tuple(segments)

    @staticmethod
    def _resolve_path_value(root: Any, path: tuple[str, ...]) -> Any:
        current = root
        for segment in path:
            current = SpooferStage._read_child(current, segment)
        return current

    @staticmethod
    def _assign_path_value(root: Any, path: tuple[str, ...], value: Any) -> None:
        parent = root
        for segment in path[:-1]:
            parent = SpooferStage._read_child(parent, segment)
        SpooferStage._write_child(parent, path[-1], value)

    @staticmethod
    def _read_child(parent: Any, segment: str) -> Any:
        if isinstance(parent, Mapping):
            return parent[segment]
        if SpooferStage._is_sequence_index(segment) and isinstance(parent, Sequence) and not isinstance(parent, (str, bytes, bytearray)):
            return parent[int(segment)]
        return getattr(parent, segment)

    @staticmethod
    def _write_child(parent: Any, segment: str, value: Any) -> None:
        if isinstance(parent, MutableMapping):
            parent[segment] = value
            return
        if SpooferStage._is_sequence_index(segment):
            if isinstance(parent, MutableSequence):
                parent[int(segment)] = value
                return
            raise TypeError("SpooferStage does not support indexed writes to immutable sequences.")
        if is_dataclass(parent):
            object.__setattr__(parent, segment, value)
            return
        setattr(parent, segment, value)

    @staticmethod
    def _is_sequence_index(segment: str) -> bool:
        return segment.isdigit()

    @staticmethod
    def _apply_operation(current_value: Any, rewrite_rule: RewriteRule) -> Any:
        if rewrite_rule.operation == "set":
            return safe_clone(rewrite_rule.value)
        if rewrite_rule.operation == "add":
            return current_value + rewrite_rule.value
        if rewrite_rule.operation == "multiply":
            return current_value * rewrite_rule.value
        raise ValueError(f"Unsupported rewrite operation '{rewrite_rule.operation}'.")
