"""Receipt accounting for synthetic labels on a mock command receiver."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from unittest.mock import Mock, patch

import pytest

from opencda.core.application.behavior import Capability
from opencda.core.application.behavior.services.movement_controller import MovementController, MovementControllerRequestMessage
from opencda.core.attack.adversary_framework import Attack, AttackSpec, Status, install_output_interceptor
from opencda.core.attack.adversary_framework.command_accounting import CommandCounts
from opencda.core.common.agent_manager import AgentManager
from opencda.scenario_testing.types import SimulationSnapshot
from test.test_automatic_removal_evidence import _batches, _one, _sample


@dataclass(frozen=True)
class _LabelledRequest(MovementControllerRequestMessage):
    audit_label: str = "original"


def _envelope(label):
    if label is None:
        return _sample("plain")
    return replace(_sample("labelled"), payload=_LabelledRequest(None, None, label))


@contextmanager
def _scenario(*labels, conditions=()):
    controller = MovementController()
    owner = AgentManager(Mock(use_carla_autopilot=False), "fixture", behavior_services=(controller,))
    stage = dict(
        id="probe",
        type="spoofer",
        capabilities=[Capability.COMMAND_OBSERVE.value],
        params=dict(rewrites=[dict(path="payload.audit_label", value=value) for value in labels]),
    )
    data = dict(name="label_audit", stages=[stage])
    if conditions:
        data["success_conditions"] = list(conditions)
    attack = Attack.from_spec(AttackSpec.from_dict(data))
    try:
        attack.mark_started()
        (result,) = attack.run_stage_lifecycle(None, SimulationSnapshot(tick=0), (controller,))
        assert result.status == Status.SUCCESS
        attack.mark_active()
        attack.history.tick = 1
        yield attack, controller, owner
    finally:
        attack.mark_stopped()


def test_changed_label_has_automatic_evidence():
    with _scenario("final") as (attack, controller, owner):
        message = _envelope("initial")
        assert controller.process((message,)) == ()
        assert message.payload.audit_label == "initial"
        owner.agent.control.assert_called_once_with(target_speed=None, target_location=None)
        batch = _one(attack)
        assert batch.counts() == CommandCounts(1, 1, 1, 1, 1, 0)
        assert batch.selected_source == "labelled"
        assert _batches(attack)[0].stage_type == "spoofer"


@pytest.mark.parametrize(
    ("inputs", "matching", "changed", "accepted", "accepted_changed"),
    [
        ((), (), (), 0, 0),
        ((None,), (), (), 0, 0),
        (("final",), (0,), (), 1, 0),
        (("initial", None), (0,), (0,), 0, 0),
        ((None, "initial"), (1,), (1,), 1, 1),
        (("initial", "final"), (0, 1), (0,), 1, 0),
        (("final", "initial"), (0, 1), (1,), 1, 1),
        (("alpha", "beta"), (0, 1), (0, 1), 1, 1),
        ((None, None), (), (), 0, 0),
    ],
)
def test_receipt_and_original_positions(inputs, matching, changed, accepted, accepted_changed):
    with _scenario("final") as (attack, controller, owner):
        controller.process(tuple(map(_envelope, inputs)))
        batch = _one(attack)
        assert batch.matched_slots == matching
        assert batch.modified_slots == changed
        assert batch.selected_slot == (len(inputs) - 1 if inputs else None)
        assert batch.counts() == CommandCounts(len(inputs), len(matching), len(changed), accepted, accepted_changed, 0)
        assert batch.outcome == ("returned" if inputs else "empty")
        assert batch.missing_reason is None
        assert owner.agent.control.call_count == int(bool(inputs))


@pytest.mark.parametrize(("last", "modified"), [("initial", 0), ("final", 1)])
def test_multiple_rules_count_the_final_difference_once(last, modified):
    with _scenario("temporary", last) as (attack, controller, _):
        stage = attack.get_stage_runtime("probe").stage
        with patch.object(stage, "_apply_operation", wraps=stage._apply_operation) as apply_rule:
            controller.process((_envelope("initial"),))
        assert apply_rule.call_count == 2
        assert _one(attack).counts() == CommandCounts(1, 1, modified, 1, modified, 0)


def test_unknown_receipt_when_another_observer_replaces_occurrences():
    with _scenario("final") as (attack, controller, _):
        restore = install_output_interceptor(
            controller, Capability.COMMAND_OBSERVE, rewrite_result=lambda result: tuple(replace(item) for item in result)
        )
        try:
            controller.process((_envelope("initial"), _envelope(None)))
        finally:
            restore()
        batch = _one(attack)
        assert batch.missing_reason == "unlinked_batch"
        assert batch.selected_slot is None
        assert batch.counts() == CommandCounts(2, 1, 1, 0, 0, 1)


def test_scope_change_does_not_attribute_a_selection_to_another_tick():
    with _scenario("final") as (attack, controller, owner):
        owner.agent.control.side_effect = lambda **kwargs: setattr(attack.history, "tick", 2)
        controller.process((_envelope("initial"),))
        batch = _one(attack)
        assert batch.missing_reason == "scope_changed"
        assert batch.counts() == CommandCounts(1, 1, 1, 0, 0, 1)


def test_receiver_error_is_still_raised():
    with _scenario("final") as (attack, controller, owner):
        failure = RuntimeError("mock receiver failure")
        owner.agent.control.side_effect = failure
        with pytest.raises(RuntimeError) as caught:
            controller.process((_envelope("initial"),))
        assert caught.value is failure
        batch = _one(attack)
        assert (batch.outcome, batch.error_type) == ("raised", "RuntimeError")


def test_observation_failure_does_not_change_output_or_control(caplog):
    with _scenario("final") as (attack, controller, owner):
        seen = []
        stage = attack.get_stage_runtime("probe").stage

        def save(result):
            seen.extend(result)
            return result

        restore = install_output_interceptor(controller, Capability.COMMAND_OBSERVE, rewrite_result=save)
        try:
            with patch.object(stage, "command_observer", side_effect=RuntimeError("mock observation failure")):
                controller.process((_envelope("initial"),))
        finally:
            restore()
        assert "Could not record command rewrite evidence." in caplog.text
        assert not _batches(attack)
        assert seen == [_envelope("final")]
        owner.agent.control.assert_called_once_with(target_speed=None, target_location=None)


def test_cleanup_stops_recording():
    with _scenario("final") as (attack, controller, owner):
        controller.process((_envelope("initial"),))
        assert _one(attack).modified_slots == (0,)
    before = attack.history.events
    controller.process((_envelope("initial"),))
    assert owner.agent.control.call_count == 2
    assert attack.history.events == before
