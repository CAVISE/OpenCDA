"""Declarative conditions for evaluating recorded receiver evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .config_error import at_config_path


SUPPORTED_METRICS = frozenset(
    {
        "observed",
        "matched",
        "modified",
        "accepted",
        "accepted_modified",
    }
)

SUPPORTED_VERBS = frozenset(
    {
        "eq",
        "gt",
        "gte",
        "lt",
        "lte",
    }
)


@dataclass(frozen=True, slots=True)
class SuccessConditionSpec:
    """One condition evaluated against recorded command evidence."""

    stage_id: str
    metric: str
    verb: str
    value: int

    def __post_init__(self) -> None:
        if not isinstance(self.stage_id, str) or not self.stage_id.strip():
            raise ValueError("stage_id must be a non-empty string.")

        if not isinstance(self.metric, str) or self.metric not in SUPPORTED_METRICS:
            raise ValueError(f"Unsupported evidence metric: {self.metric!r}")

        if not isinstance(self.verb, str) or self.verb not in SUPPORTED_VERBS:
            raise ValueError(f"Unsupported comparison verb: {self.verb!r}")

        if type(self.value) is not int or self.value < 0:
            raise ValueError("Condition value must be a non-negative integer.")

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> SuccessConditionSpec:
        if not isinstance(data, Mapping):
            raise ValueError("A success condition must be a mapping.")

        required = {"stage_id", "metric", "verb", "value"}

        if set(data) != required:
            raise ValueError("Expected exactly stage_id, metric, verb and value.")

        stage_id = data["stage_id"]
        metric = data["metric"]
        verb = data["verb"]
        value = data["value"]

        if not isinstance(stage_id, str):
            raise ValueError("Invalid stage_id.")
        if not isinstance(metric, str):
            raise ValueError("Invalid metric.")
        if not isinstance(verb, str):
            raise ValueError("Invalid comparison verb.")
        if type(value) is not int:
            raise ValueError("Invalid condition value.")

        return cls(stage_id, metric, verb, value)


def parse_success_conditions(
    raw: object,
) -> tuple[SuccessConditionSpec, ...]:
    """Parse an optional sequence of evidence conditions."""

    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise ValueError("success_conditions must be a sequence.")

    conditions = []
    for index, item in enumerate(raw):
        with at_config_path(f"[{index}]"):
            conditions.append(SuccessConditionSpec.from_dict(item))
    return tuple(conditions)
