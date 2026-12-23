"""Select messages produced by simulated behavior services."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any

from opencda.core.application.behavior.transport_message import TransportMessage

_MISSING = object()
_FILTER_KEYS = {"sender_id", "recipient_id", "payload_type", "payload_fields"}
_BRACKET_INDEX_PATTERN = re.compile(r"\[(\d+)\]")


def tokenize_message_path(raw_path: str) -> tuple[str, ...]:
    """Split a dotted path with optional non-negative list indices."""
    converted = _BRACKET_INDEX_PATTERN.sub(r".\1", raw_path)
    if "[" in converted or "]" in converted:
        raise ValueError("brackets must enclose a non-negative integer index")
    segments = converted.split(".")
    if segments and segments[0] == "":
        segments = segments[1:]
    if not segments or any(not segment for segment in segments):
        raise ValueError("empty path segment")
    return tuple(segments)


def read_message_field(parent: Any, segment: str) -> Any:
    """Read a mapping key, sequence index, or object attribute."""
    if isinstance(parent, Mapping):
        return parent[segment]
    if segment.isdigit() and isinstance(parent, Sequence) and not isinstance(parent, (str, bytes, bytearray)):
        return parent[int(segment)]
    return getattr(parent, segment)


@dataclass(slots=True)
class FilterTrace:
    """Original positions recorded in the same pass as filtering a flat batch."""

    matched: list[int] = field(default_factory=list)
    removed: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class MessageFilter:
    """Match all configured conditions against a simulation message."""

    sender_id: str | None = None
    recipient_id: str | None = None
    payload_type: str | None = None
    payload_fields: tuple[tuple[tuple[str, ...], Any], ...] = ()

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | None) -> MessageFilter | None:
        """Parse the optional stage parameter during stage construction."""
        if params is None or "message_filter" not in params:
            return None

        raw = params["message_filter"]
        if not isinstance(raw, Mapping) or not raw:
            raise ValueError("'params.message_filter' must be a non-empty mapping.")
        for key in raw:
            if key not in _FILTER_KEYS:
                raise ValueError(f"Unknown 'params.message_filter' key {key!r}.")

        for key in ("sender_id", "recipient_id", "payload_type"):
            if key in raw and (not isinstance(raw[key], str) or not raw[key].strip()):
                raise ValueError(f"'params.message_filter.{key}' must be a non-empty string.")

        raw_fields = raw.get("payload_fields", {})
        if not isinstance(raw_fields, Mapping) or ("payload_fields" in raw and not raw_fields):
            raise ValueError("'params.message_filter.payload_fields' must be a non-empty mapping.")

        payload_fields: list[tuple[tuple[str, ...], Any]] = []
        for path, expected in raw_fields.items():
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"Invalid payload field path {path!r} in 'params.message_filter.payload_fields'.")
            try:
                segments = tokenize_message_path(path)
            except ValueError as exc:
                raise ValueError(f"Invalid payload field path {path!r} in 'params.message_filter.payload_fields': {exc}.") from exc
            if expected is not None and not isinstance(expected, (str, int, float, bool)):
                raise ValueError(f"Expected a scalar value for payload field {path!r} in 'params.message_filter.payload_fields'.")
            payload_fields.append((segments, expected))

        return cls(
            sender_id=raw.get("sender_id"),
            recipient_id=raw.get("recipient_id"),
            payload_type=raw.get("payload_type"),
            payload_fields=tuple(payload_fields),
        )

    def matches(self, message: TransportMessage[Any]) -> bool:
        """Check envelope fields and payload fields against the filter."""
        if self.sender_id is not None and message.src_owner_id != self.sender_id:
            return False
        if self.recipient_id is not None and message.dst_owner_id != self.recipient_id:
            return False
        if self.payload_type is not None and type(message.payload).__name__ != self.payload_type:
            return False
        return all(self._field_matches(message.payload, path, expected) for path, expected in self.payload_fields)

    @staticmethod
    def _field_matches(payload: Any, path: tuple[str, ...], expected: Any) -> bool:
        value = payload
        try:
            for segment in path:
                value = read_message_field(value, segment)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return False
        # Match scalar values only. In particular, a boolean is distinct from 0 or 1.
        if isinstance(value, bool) != isinstance(expected, bool):
            return False
        if value is not None and not isinstance(value, (str, int, float, bool)):
            return False
        return value == expected

    def transform_output(
        self,
        output: Any,
        transform: Callable[[TransportMessage[Any]], TransportMessage[Any] | None],
        *,
        trace: FilterTrace | None = None,
    ) -> Any:
        """Transform matching messages in a single output or nested list/tuple batches."""
        result = self._transform_output(output, transform, trace)
        return () if result is _MISSING else result

    def _transform_output(
        self,
        output: Any,
        transform: Callable[[TransportMessage[Any]], TransportMessage[Any] | None],
        trace: FilterTrace | None = None,
        slot: int | None = None,
    ) -> Any:
        if isinstance(output, TransportMessage):
            if not self.matches(output):
                return output
            result = transform(output)
            if trace is not None and slot is not None:
                trace.matched.append(slot)
                if result is None:
                    trace.removed.append(slot)
            return _MISSING if result is None else result
        if not isinstance(output, (tuple, list)):
            return output

        retained = []
        changed = False
        for index, item in enumerate(output):
            result = self._transform_output(item, transform, trace if slot is None else None, index)
            changed |= result is not item
            if result is not _MISSING:
                retained.append(result)
        if not changed:
            return output
        return tuple(retained) if isinstance(output, tuple) else retained
