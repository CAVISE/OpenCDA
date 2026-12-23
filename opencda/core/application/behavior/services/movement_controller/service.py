"""Movement-command selection and execution behavior service."""

from __future__ import annotations

from collections.abc import Callable
import weakref
import logging
from typing import Any, Sequence, TYPE_CHECKING, cast

from opencda.core.application.behavior.capability import Capability, CapabilityBindings, CapabilityPayloads
from opencda.core.application.behavior.registry import BehaviorServiceRegistry
from opencda.core.application.behavior.transport_message import TransportMessage, BROADCAST_SERVICE_TYPE
from opencda.core.application.behavior.types import Location
from .decision import CommandDecision
from .messages import MovementControllerRequestMessage
from .types import MovementControllerState


if TYPE_CHECKING:
    from opencda.core.common.agent_manager import AgentManager
    from opencda.core.application.behavior.services.self_informer import SelfInformerResponse


logger = logging.getLogger("cavise.opencda.opencda.core.application.behavior.services.aim_client")

_DecisionListener = tuple[Callable[[CommandDecision], None], Callable[[], None] | None]


@BehaviorServiceRegistry.register
class MovementController:
    """Apply the last accepted movement command after capability interception."""

    service_type = "movement_controller"
    priority = 100

    capability_payloads: CapabilityPayloads = {
        Capability.COMMAND_OBSERVE: MovementControllerRequestMessage,
    }

    @property
    def capability_bindings(self) -> CapabilityBindings:
        return {
            Capability.COMMAND_OBSERVE: self._filter_messages,
        }

    def __init__(self, priority: int = 100) -> None:
        """
        Initialize the AIM-backed behavior service.
        """
        self.priority = priority
        self._owner_ref: weakref.ReferenceType[AgentManager] | None = None
        self._target_location: Location | None = None
        self._decision_listeners: list[_DecisionListener] | None = None

    def _get_owner(self) -> AgentManager:
        owner_ref = self._owner_ref
        if owner_ref is None:
            raise RuntimeError("AIM server is not attached to an owner.")

        owner = owner_ref()
        if owner is None:
            raise RuntimeError("AIM server owner is no longer available.")

        return owner

    def on_attach(self, owner: AgentManager) -> None:
        """Initialize the service for a particular participant instance."""
        self._owner_ref = weakref.ref(owner)

    def get_state(self) -> MovementControllerState:
        owner = self._get_owner()
        return MovementControllerState(
            service_type=self.service_type,
            owner_id=owner.id,
            target_position=self._target_location,
        )

    def on_detach(self) -> None:
        """Release service resources before the participant is destroyed."""
        self._owner_ref = None
        self._target_location = None

    def _filter_messages(
        self, messages: Sequence[TransportMessage[MovementControllerRequestMessage | SelfInformerResponse]]
    ) -> tuple[TransportMessage[MovementControllerRequestMessage], ...]:
        """Return accepted complete messages in input order before selection and control.

        Interceptors may rewrite, suppress, or replay this batch. An empty batch
        results in no new control call.
        """
        owner = self._get_owner()
        valid_messages: list[TransportMessage[MovementControllerRequestMessage]] = []
        for message in messages:
            if (
                message.dst_owner_id == owner.id
                and message.src_owner_id == owner.id
                and message.dst_service_type in (self.service_type, BROADCAST_SERVICE_TYPE)
                and isinstance(message.payload, MovementControllerRequestMessage)
            ):
                valid_messages.append(cast(TransportMessage[MovementControllerRequestMessage], message))
        return tuple(valid_messages)

    def on_current_decision(
        self,
        listener: Callable[[CommandDecision], None],
        *,
        on_filter_error: Callable[[], None] | None = None,
    ) -> None:
        """Report this call's decision or, optionally, a failure before selection."""
        if self._decision_listeners is not None:
            self._decision_listeners.append((listener, on_filter_error))

    def _publish_decision(
        self,
        listeners: list[_DecisionListener],
        decision: CommandDecision | None,
    ) -> None:
        """A failed filter produces no decision, even for an empty input."""
        for listener, on_filter_error in listeners:
            try:
                if decision is not None:
                    listener(decision)
                elif on_filter_error is not None:
                    on_filter_error()
            except Exception:
                logger.exception("Decision listener failed.")

    def process(
        self, messages: Sequence[TransportMessage[MovementControllerRequestMessage | SelfInformerResponse]]
    ) -> tuple[TransportMessage[Any], ...]:
        owner = self._get_owner()
        listeners: list[_DecisionListener] = []
        previous = self._decision_listeners
        self._decision_listeners = listeners

        try:
            try:
                valid_messages = self._filter_messages(messages)
            finally:
                self._decision_listeners = previous
        except Exception:
            self._publish_decision(listeners, None)
            raise
        self._target_location = None

        if len(valid_messages) > 0:
            # TODO: think what to do if multiple messages with different target positions are received - for now we just take the last one
            selected_index = len(valid_messages) - 1
            request = valid_messages[selected_index].payload

            self._target_location = request.target_location

            try:
                owner.agent.control(
                    target_speed=request.target_speed,
                    target_location=request.target_location,
                )

            except Exception as exc:
                if listeners:
                    self._publish_decision(
                        listeners,
                        CommandDecision(
                            owner.id,
                            valid_messages,
                            selected_index,
                            "raised",
                            type(exc).__name__,
                        ),
                    )
                raise

            if listeners:
                self._publish_decision(
                    listeners,
                    CommandDecision(
                        owner.id,
                        valid_messages,
                        selected_index,
                        "returned",
                    ),
                )

        elif listeners:
            self._publish_decision(
                listeners,
                CommandDecision(
                    owner.id,
                    valid_messages,
                    None,
                    "empty",
                ),
            )

        return ()
