"""Receipts for movement controller decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from opencda.core.application.behavior.transport_message import TransportMessage
    from .messages import MovementControllerRequestMessage


@dataclass(frozen=True, slots=True)
class CommandDecision:
    """Record the selected command and control outcome."""

    owner_id: str

    commands: tuple[TransportMessage[MovementControllerRequestMessage], ...]

    selected_index: int | None

    outcome: Literal["empty", "returned", "raised"]

    error_type: str | None = None
