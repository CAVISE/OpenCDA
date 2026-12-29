"""Validated settings for simulation-tick message scheduling."""

from collections.abc import Mapping
from dataclasses import dataclass
import random
from typing import Any


def _mapping(value: Any, path: str, allowed: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping.")
    unknown = value.keys() - allowed
    if unknown:
        raise ValueError(f"{path} contains unknown settings: {', '.join(sorted(map(str, unknown)))}.")
    return value


def _integer(value: Any, path: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{path} must be an integer >= {minimum}.")
    return value


def _choice(value: Any, path: str, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise ValueError(f"{path} must be one of {choices}.")
    return value


@dataclass(frozen=True)
class IntRange:
    """An inclusive integer range; fixed values do not consume randomness."""

    minimum: int
    maximum: int

    @classmethod
    def parse(cls, value: Any, path: str, minimum: int) -> "IntRange":
        if isinstance(value, Mapping):
            value = _mapping(value, path, {"min", "max"})
            low = _integer(value.get("min"), f"{path}.min", minimum)
            high = _integer(value.get("max"), f"{path}.max", minimum)
            if high < low:
                raise ValueError(f"{path}.max must be >= min.")
            return cls(low, high)
        fixed = _integer(value, path, minimum)
        return cls(fixed, fixed)

    def sample(self, rng: random.Random) -> int:
        return self.minimum if self.minimum == self.maximum else rng.randint(self.minimum, self.maximum)

    @property
    def random(self) -> bool:
        return self.minimum != self.maximum


@dataclass(frozen=True)
class SchedulerConfig:
    """All capacities are per service instance and capability."""

    capacity: int
    overflow: str
    delay: IntRange
    seed: int | None
    replay_interval: IntRange | None
    selection: str
    history_capacity: int
    history_overflow: str
    probability: float
    extra_copies: IntRange
    reorder: str

    @classmethod
    def parse(cls, params: Mapping[str, Any]) -> "SchedulerConfig":
        params = _mapping(params, "params", {"seed", "delay_ticks", "queue", "replay", "duplication", "reorder"})
        queue = _mapping(params.get("queue", {}), "queue", {"capacity", "overflow"})
        capacity = _integer(queue.get("capacity"), "queue.capacity", 1)
        overflow = _choice(queue.get("overflow", "drop_newest"), "queue.overflow", ("drop_newest", "drop_oldest"))
        delay = IntRange.parse(params.get("delay_ticks", 0), "delay_ticks", 0)
        reorder = _choice(params.get("reorder", "none"), "reorder", ("none", "reverse", "shuffle"))

        replay = _mapping(params.get("replay", {}), "replay", {"enabled", "interval_ticks", "selection", "history"})
        enabled = replay.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError("replay.enabled must be a boolean.")
        interval = None
        history_capacity = 0
        selection, history_overflow = "newest", "drop_oldest"
        if enabled:
            interval = IntRange.parse(replay.get("interval_ticks"), "replay.interval_ticks", 1)
            selection = _choice(replay.get("selection", "newest"), "replay.selection", ("oldest", "newest", "random"))
            history = _mapping(replay.get("history", {}), "replay.history", {"capacity", "overflow"})
            history_capacity = _integer(history.get("capacity"), "replay.history.capacity", 1)
            history_overflow = _choice(history.get("overflow", "drop_oldest"), "replay.history.overflow", ("drop_oldest", "drop_newest"))
        elif replay.keys() - {"enabled"}:
            raise ValueError("Replay settings require replay.enabled: true.")

        duplication = _mapping(params.get("duplication", {}), "duplication", {"probability", "extra_copies"})
        probability = duplication.get("probability", 0)
        if type(probability) not in (int, float) or not 0 <= probability <= 1:
            raise ValueError("duplication.probability must be a number between 0 and 1.")
        if "extra_copies" in duplication and "probability" not in duplication:
            raise ValueError("duplication.extra_copies requires duplication.probability.")
        copies = IntRange.parse(duplication.get("extra_copies", None if probability > 0 else 1), "duplication.extra_copies", 1)
        seed = params.get("seed")
        if "seed" in params and type(seed) is not int:
            raise ValueError("seed must be an integer.")
        random_used = (
            delay.random
            or reorder == "shuffle"
            or (interval is not None and (interval.random or selection == "random"))
            or 0 < probability < 1
            or (probability > 0 and copies.random)
        )
        if random_used and seed is None:
            raise ValueError("seed is required for random scheduling settings.")
        return cls(capacity, overflow, delay, seed, interval, selection, history_capacity, history_overflow, float(probability), copies, reorder)
