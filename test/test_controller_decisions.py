"""Receiver confirmation tests for Issue #213."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest

from opencda.core.application.behavior import TransportMessage
from opencda.core.application.behavior.services.default_movement_request import (
    DefaultMovementRequest,
)
from opencda.core.application.behavior.services.movement_controller import (
    MovementController,
    MovementControllerRequestMessage,
)
from opencda.core.application.behavior.types import Location
from opencda.core.common.agent_manager import AgentManager


@contextmanager
def capture_decisions(controller):
    """Collect receipts through the controller's per-call listener."""
    receipts = []
    original_filter = controller._filter_messages

    def observe_filter(*args, **kwargs):
        messages = original_filter(*args, **kwargs)
        controller.on_current_decision(receipts.append)
        return messages

    with patch.object(controller, "_filter_messages", observe_filter):
        yield receipts


@pytest.fixture(name="controls")
def controls_fixture():
    controller = MovementController()
    fallback = DefaultMovementRequest()

    agent = Mock(use_carla_autopilot=False)

    owner = AgentManager(
        agent,
        "node-1",
        behavior_services=(fallback, controller),
    )

    (default,) = fallback.process(())

    aim = TransportMessage(
        src_owner_id=owner.id,
        src_service_type="aim_client",
        dst_owner_id=owner.id,
        dst_service_type="movement_controller",
        payload=MovementControllerRequestMessage(
            target_speed=10.0,
            target_location=Location(x=1.0),
        ),
    )

    return owner, controller, default, aim


@pytest.mark.parametrize("reverse", [False, True])
def test_command_selection_order(controls, reverse):
    owner, controller, default, aim = controls

    commands = (aim, default) if reverse else (default, aim)

    expected = default if reverse else aim

    with capture_decisions(controller) as receipts:
        result = controller.process(commands)

    assert result == ()
    assert len(receipts) == 1

    receipt = receipts[0]

    assert receipt.owner_id == owner.id
    assert receipt.selected_index == 1
    assert receipt.outcome == "returned"
    assert receipt.error_type is None

    selected = receipt.commands[receipt.selected_index]

    assert selected is expected

    owner.agent.control.assert_called_once_with(
        target_speed=expected.payload.target_speed,
        target_location=expected.payload.target_location,
    )


def test_empty_input(controls):
    owner, controller, _, _ = controls

    with capture_decisions(controller) as receipts:
        controller.process(())

    assert len(receipts) == 1

    receipt = receipts[0]

    assert receipt.commands == ()
    assert receipt.selected_index is None
    assert receipt.outcome == "empty"

    owner.agent.control.assert_not_called()


def test_fallback_only(controls):
    owner, controller, default, _ = controls

    with capture_decisions(controller) as receipts:
        controller.process((default,))

    receipt = receipts[0]

    assert receipt.selected_index == 0
    assert receipt.outcome == "returned"

    selected = receipt.commands[0]

    assert selected.src_service_type == "default_movement_request"

    owner.agent.control.assert_called_once_with(
        target_speed=None,
        target_location=None,
    )


def test_invalid_recipient_is_filtered(controls):
    owner, controller, _, aim = controls

    invalid = replace(
        aim,
        dst_owner_id="other-node",
    )

    with capture_decisions(controller) as receipts:
        controller.process((aim, invalid))

    receipt = receipts[0]

    assert len(receipt.commands) == 1
    assert receipt.commands[0] is aim
    assert receipt.selected_index == 0

    owner.agent.control.assert_called_once()


def test_equal_commands_remain_distinct(controls):
    owner, controller, _, aim = controls

    duplicate = replace(aim)

    assert duplicate == aim
    assert duplicate is not aim

    with capture_decisions(controller) as receipts:
        controller.process((aim, duplicate))

    receipt = receipts[0]

    assert receipt.selected_index == 1
    assert receipt.commands[1] is duplicate
    assert receipt.commands[0] is aim

    owner.agent.control.assert_called_once()


def test_control_exception_is_preserved(controls):
    owner, controller, _, aim = controls

    failure = RuntimeError("Mock control failure")

    owner.agent.control.side_effect = failure

    with pytest.raises(RuntimeError) as error:
        with capture_decisions(controller) as receipts:
            controller.process((aim,))

    assert error.value is failure

    receipt = receipts[0]

    assert receipt.selected_index == 0
    assert receipt.outcome == "raised"
    assert receipt.error_type == "RuntimeError"

    owner.agent.control.side_effect = None

    with capture_decisions(controller) as fresh:
        controller.process((aim,))

    assert len(fresh) == 1
    assert fresh[0].outcome == "returned"


def test_recording_stops_after_scope(controls):
    owner, controller, _, aim = controls

    with capture_decisions(controller) as receipts:
        controller.process((aim,))

    assert len(receipts) == 1

    controller.process((aim,))

    assert len(receipts) == 1
    assert owner.agent.control.call_count == 2
