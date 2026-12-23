"""Bounded, synchronous scheduler for one service/capability binding."""

from collections.abc import Sequence
from dataclasses import dataclass
import random
from typing import Any

from opencda.core.application.behavior.transport_message import TransportMessage
from opencda.core.attack.adversary_framework.utils import safe_clone

from .config import SchedulerConfig


@dataclass
class PendingMessage:
    release_tick: int
    sequence: int
    message: TransportMessage[Any]
    original: bool


class MessageScheduler:
    """Keep independent queue, history and random stream for a single binding."""

    def __init__(self, config: SchedulerConfig, activation_tick: int) -> None:
        self.config = config
        self.rng = random.Random(config.seed)
        self.queue: list[PendingMessage] = []
        self.history: list[TransportMessage[Any]] = []
        self.sequence = 0
        self.last_tick = activation_tick
        self.next_replay_tick = activation_tick + config.replay_interval.sample(self.rng) if config.replay_interval else None

    def process(self, messages: Sequence[TransportMessage[Any]], tick: int) -> tuple[TransportMessage[Any], ...]:
        """Release due entries, accept inputs and replay, then publish history."""
        if tick < self.last_tick:
            raise ValueError("Simulation tick cannot go backwards while a replayer is active.")
        self.last_tick = tick
        ready = self._take_ready(tick)
        for message in messages:
            if not isinstance(message, TransportMessage):
                raise TypeError("Scheduled replayer handlers must return TransportMessage batches.")
            self._enqueue(message, tick, original=True)
            probability = self.config.probability
            if probability == 1 or (probability > 0 and self.rng.random() < probability):
                for _ in range(self.config.extra_copies.sample(self.rng)):
                    self._enqueue(message, tick, original=False)

        # Only history from earlier calls is eligible, including when an old
        # queued original becomes due in this call. Missed attempts coalesce.
        interval = self.config.replay_interval
        if interval is not None and self.next_replay_tick is not None and tick >= self.next_replay_tick:
            if self.history:
                if self.config.selection == "random":
                    selected = self.rng.choice(self.history)
                else:
                    selected = self.history[0 if self.config.selection == "oldest" else -1]
                self._enqueue(selected, tick, original=False)
            self.next_replay_tick = tick + interval.sample(self.rng)

        ready.extend(self._take_ready(tick))
        ready.sort(key=lambda entry: (entry.release_tick, entry.sequence))
        if self.config.reorder == "reverse":
            ready.reverse()
        elif self.config.reorder == "shuffle" and len(ready) > 1:
            previous_order = [entry.sequence for entry in ready]
            self.rng.shuffle(ready)
            if previous_order == [entry.sequence for entry in ready]:
                ready.append(ready.pop(0))

        for entry in ready:
            if entry.original:
                self._remember(entry.message)
        return tuple(entry.message for entry in ready)

    def _enqueue(self, message: TransportMessage[Any], tick: int, *, original: bool) -> None:
        release_tick = tick + self.config.delay.sample(self.rng)
        if len(self.queue) >= self.config.capacity:
            if self.config.overflow == "drop_newest":
                return
            # The queue retains insertion order, independently of due times.
            self.queue.pop(0)
        self.queue.append(PendingMessage(release_tick, self.sequence, safe_clone(message), original))
        self.sequence += 1

    def _take_ready(self, tick: int) -> list[PendingMessage]:
        ready = [entry for entry in self.queue if entry.release_tick <= tick]
        self.queue = [entry for entry in self.queue if entry.release_tick > tick]
        return ready

    def _remember(self, message: TransportMessage[Any]) -> None:
        if not self.config.history_capacity:
            return
        if len(self.history) >= self.config.history_capacity:
            if self.config.history_overflow == "drop_newest":
                return
            self.history.pop(0)
        self.history.append(safe_clone(message))

    def clear(self) -> None:
        """Discard queued messages and history without releasing either."""
        self.queue.clear()
        self.history.clear()
