"""Interface contracts for behavior services."""

from __future__ import annotations

from typing import Any, Protocol, Sequence, TypeVar, runtime_checkable

from .capability import CapabilityBindings
from .transport_message import TransportMessage

BehaviorServiceRequestT = TypeVar("BehaviorServiceRequestT", contravariant=True)
BehaviorServiceResponseT = TypeVar("BehaviorServiceResponseT", covariant=True)


@runtime_checkable
class BehaviorService(Protocol[BehaviorServiceRequestT, BehaviorServiceResponseT]):
    """Protocol implemented by any behavior service attached to a participant."""

    service_type: str
    priority: int = 100  # Less is better

    @property
    def capability_bindings(self) -> CapabilityBindings:
        """Return capability-to-callable bindings exposed by the service.

        Message handlers must run every simulation tick during normal service
        processing, even with an empty input/output batch. Scheduled interceptors
        rely on these calls to release due messages without fresh input. Each
        handler returns complete TransportMessages; AIMClient response.observe
        additionally returns current self-informer data as a second group.
        """

    def on_attach(self, owner: Any) -> None:
        """Initialize the service for a particular participant instance."""

    def get_state(self) -> Any:
        """Return an immutable snapshot of the current service state."""

    def process(
        self,
        messages: Sequence[TransportMessage[BehaviorServiceRequestT]],
    ) -> tuple[TransportMessage[BehaviorServiceResponseT], ...]:
        """Process typed input messages and return a typed result."""

    def on_detach(self) -> None:
        """Release service resources before the participant is destroyed."""
