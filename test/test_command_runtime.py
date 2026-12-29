"""Runtime evidence integration tests for Issue #213."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from test.test_controller_decisions import capture_decisions
from test.test_controller_decisions import controls_fixture as controls_fixture
from test.test_history_integration import _runtime, _evaluate

from opencda.core.attack.adversary_framework import AttackManager

from opencda.core.attack.adversary_framework.command_runtime import prepare_command_recording

if TYPE_CHECKING:
    from opencda.core.application.behavior.services.movement_controller import MovementController
    from opencda.core.attack.adversary_framework import Attack
    from opencda.core.attack.adversary_framework.command_runtime import Command


@contextmanager
def _observe_command_delivery(
    attack: Attack,
    stage_id: str,
    controller: MovementController,
    *,
    owner_id: str,
    inputs: tuple[Command, ...],
    outputs: tuple[Command, ...],
    matched_slots: tuple[int, ...],
) -> Iterator[None]:
    """Collect a receiver decision and link it to its stage."""

    record = prepare_command_recording(
        attack,
        stage_id,
        owner_id=owner_id,
        inputs=inputs,
        outputs=outputs,
        matched_slots=matched_slots,
    )

    if record is None:
        yield
        return

    with capture_decisions(controller) as receipts:
        try:
            yield
        finally:
            record(receipts)


def _active_runtime():
    attack = _runtime()
    manager = AttackManager()

    _evaluate(manager, attack, 8)
    _evaluate(manager, attack, 9)

    return attack


@pytest.mark.parametrize("reverse", [False, True])
def test_automatic_command_recording(controls, reverse):
    owner, controller, default, aim = controls

    attack = _active_runtime()

    revised = replace(
        aim,
        payload=replace(
            aim.payload,
            target_speed=12.0,
        ),
    )

    inputs = (aim, default) if reverse else (default, aim)

    outputs = (revised, default) if reverse else (default, revised)

    with _observe_command_delivery(
        attack,
        "capture",
        controller,
        owner_id=owner.id,
        inputs=inputs,
        outputs=outputs,
        matched_slots=(0 if reverse else 1,),
    ):
        controller.process(outputs)

    event = attack.history.events[-1]

    assert event.kind == "command_batch"
    assert event.tick == 9
    assert event.activation == 1
    assert event.stage_id == "capture"

    assert event.command is not None
    assert event.command.owner_id == owner.id

    counts = event.command.counts()

    assert counts.observed == 2
    assert counts.matched == 1
    assert counts.modified == 1
    assert counts.accepted == int(not reverse)
    assert counts.accepted_modified == int(not reverse)
    assert counts.unknown_acceptance == 0

    owner.agent.control.assert_called_once()


def test_missing_decision_is_recorded(controls):
    owner, controller, _, aim = controls

    attack = _active_runtime()

    with _observe_command_delivery(
        attack,
        "capture",
        controller,
        owner_id=owner.id,
        inputs=(aim,),
        outputs=(aim,),
        matched_slots=(0,),
    ):
        pass

    event = attack.history.events[-1]

    assert event.command is not None
    assert event.command.missing_reason == "missing_decision"
    assert event.command.counts().unknown_acceptance == 1

    owner.agent.control.assert_not_called()


def test_control_error_is_recorded(controls):
    owner, controller, _, aim = controls

    attack = _active_runtime()

    failure = RuntimeError("Mock control failure")
    owner.agent.control.side_effect = failure

    with pytest.raises(RuntimeError) as error:
        with _observe_command_delivery(
            attack,
            "capture",
            controller,
            owner_id=owner.id,
            inputs=(aim,),
            outputs=(aim,),
            matched_slots=(0,),
        ):
            controller.process((aim,))

    assert error.value is failure

    event = attack.history.events[-1]

    assert event.command is not None
    assert event.command.outcome == "raised"
    assert event.command.error_type == "RuntimeError"
    assert event.command.counts().accepted == 1


def test_changed_tick_prevents_attribution(controls):
    owner, controller, _, aim = controls

    attack = _active_runtime()

    with _observe_command_delivery(
        attack,
        "capture",
        controller,
        owner_id=owner.id,
        inputs=(aim,),
        outputs=(aim,),
        matched_slots=(0,),
    ):
        attack.history.tick = 10
        controller.process((aim,))

    event = attack.history.events[-1]

    assert event.tick == 9
    assert event.command is not None
    assert event.command.missing_reason == "scope_changed"
    assert event.command.counts().unknown_acceptance == 1


def test_inactive_stage_does_not_record(controls):
    owner, controller, _, aim = controls

    attack = _runtime()

    previous = attack.history.events

    with _observe_command_delivery(
        attack,
        "capture",
        controller,
        owner_id=owner.id,
        inputs=(aim,),
        outputs=(aim,),
        matched_slots=(0,),
    ):
        controller.process((aim,))

    assert attack.history.events == previous

    owner.agent.control.assert_called_once()
