"""Check automatic receipt capture using only local envelopes and a mock receiver."""

from contextlib import contextmanager
from dataclasses import asdict, replace
from itertools import product
from unittest.mock import Mock, patch

import pytest

from opencda.core.application.behavior import Capability, TransportMessage
from opencda.core.application.behavior.services.movement_controller import MovementController, MovementControllerRequestMessage
from opencda.core.attack.adversary_framework import Attack, AttackSpec, Status, install_output_interceptor
from opencda.core.attack.adversary_framework.command_accounting import CommandCounts
from opencda.core.common.agent_manager import AgentManager
from opencda.scenario_testing.types import SimulationSnapshot


def _sample(label):
    return TransportMessage("fixture", label, "fixture", "movement_controller", MovementControllerRequestMessage(None, None))


@contextmanager
def _active(rate=0.5, *, kind="dropper", conditions=()):
    ctrl = MovementController()
    owner = AgentManager(Mock(use_carla_autopilot=False), "fixture", behavior_services=(ctrl,))
    stage = dict(id="probe", type=kind, capabilities=[Capability.COMMAND_OBSERVE.value])
    if kind == "dropper":
        stage["params"] = dict(drop_rate=rate, seed=11)
    data = dict(name="removal_audit", stages=[stage])
    if conditions:
        data["success_conditions"] = list(conditions)
    attack = Attack.from_spec(AttackSpec.from_dict(data))
    try:
        attack.mark_started()
        (result,) = attack.run_stage_lifecycle(None, SimulationSnapshot(tick=0), (ctrl,))
        assert result.status == Status.SUCCESS
        attack.mark_active()
        attack.history.tick = 1
        yield attack, ctrl, owner
    finally:
        attack.mark_stopped()


def _batches(attack):
    return [event for event in attack.history.events if event.kind == "command_batch"]


def _one(attack):
    events = _batches(attack)
    assert len(events) == 1, f"Expected one automatic batch, got {len(events)}"
    event = events[0]
    assert (event.stage_id, event.activation, event.tick) == ("probe", 1, 1)
    assert event.command is not None and event.command.owner_id == "fixture"
    return event.command


def test_automatic_full_removal():
    with _active(1.0) as (attack, ctrl, owner):
        assert ctrl.process((_sample("A"),)) == ()
        owner.agent.control.assert_not_called()
        batch = _one(attack)
        assert batch.dropped_slots == (0,)
        assert batch.selected_slot is None and batch.selected_source is None
        assert batch.outcome == "empty" and batch.missing_reason is None
        assert batch.counts() == CommandCounts(1, 1, 0, 0, 0, 0)


@pytest.mark.parametrize("mask", list(product((False, True), repeat=3)))
def test_every_three_input_pattern(mask):
    with _active() as (attack, ctrl, owner):
        messages = tuple(map(_sample, "ABC"))
        stage = attack.get_stage_runtime("probe").stage
        with patch.object(stage, "_should_drop", side_effect=mask) as choose:
            ctrl.process(messages)
        assert choose.call_count == len(messages)
        removed = tuple(i for i, flag in enumerate(mask) if flag)
        kept = [i for i, flag in enumerate(mask) if not flag]
        final = kept[-1] if kept else None
        batch = _one(attack)
        assert getattr(batch, "dropped_slots", ()) == removed
        assert batch.matched_slots == (0, 1, 2)
        assert batch.modified_slots == ()
        assert batch.selected_slot == final
        assert batch.selected_source == (messages[final].src_service_type if kept else None)
        assert batch.outcome == ("returned" if kept else "empty")
        assert batch.missing_reason is None
        assert batch.counts() == CommandCounts(3, 3, 0, int(bool(kept)), 0, 0)
        assert owner.agent.control.call_count == int(bool(kept))


@pytest.mark.parametrize("removed", [0, 1])
def test_identical_reference_twice(removed):
    with _active() as (attack, ctrl, owner):
        same = _sample("equal")
        stage = attack.get_stage_runtime("probe").stage
        with patch.object(stage, "_should_drop", side_effect=[removed == 0, removed == 1]):
            ctrl.process((same, same))
        batch = _one(attack)
        assert batch.dropped_slots == (removed,)
        assert batch.selected_slot == 1 - removed
        owner.agent.control.assert_called_once()


def test_empty_input_and_ordinary_batch_use_original_fields():
    with _active(0.0) as (attack, ctrl, owner):
        ctrl.process(())
        first = _one(attack)
        assert "dropped_slots" not in asdict(first)
        assert first.counts() == CommandCounts(0, 0, 0, 0, 0, 0)
        attack.history.tick = 2
        ctrl.process((_sample("A"), _sample("B")))
        first_event, second_event = _batches(attack)
        assert first_event.tick == 1 and second_event.tick == 2
        assert "dropped_slots" not in asdict(second_event.command)
        assert second_event.command.selected_slot == 1
        assert second_event.command.counts() == CommandCounts(2, 2, 0, 1, 0, 0)
        owner.agent.control.assert_called_once()


def test_controller_exception_is_preserved():
    with _active() as (attack, ctrl, owner):
        error = RuntimeError("receiver failure")
        owner.agent.control.side_effect = error
        stage = attack.get_stage_runtime("probe").stage
        with patch.object(stage, "_should_drop", side_effect=[True, False]):
            with pytest.raises(RuntimeError) as caught:
                ctrl.process((_sample("A"), _sample("B")))
        assert caught.value is error
        batch = _one(attack)
        assert (batch.outcome, batch.error_type, batch.selected_slot) == ("raised", "RuntimeError", 1)
        assert batch.dropped_slots == (0,)


def test_receipt_from_different_occurrence_is_unknown():
    with _active() as (attack, ctrl, owner):
        stage = attack.get_stage_runtime("probe").stage
        remove = install_output_interceptor(ctrl, Capability.COMMAND_OBSERVE, rewrite_result=lambda out: tuple(replace(msg) for msg in out))
        try:
            with patch.object(stage, "_should_drop", side_effect=[True, False]):
                ctrl.process((_sample("A"), _sample("B")))
        finally:
            remove()
        batch = _one(attack)
        assert batch.missing_reason == "unlinked_batch"
        assert batch.selected_slot is None and batch.dropped_slots == (0,)
        assert batch.counts() == CommandCounts(2, 2, 0, 0, 0, 1)
        owner.agent.control.assert_called_once()


def test_observer_error_does_not_change_execution(caplog):
    with _active() as (attack, ctrl, owner):
        stage = attack.get_stage_runtime("probe").stage
        with patch.object(stage, "_should_drop", side_effect=[True, False]) as choose:
            with patch.object(stage, "command_observer", side_effect=RuntimeError("observation failed")):
                ctrl.process((_sample("A"), _sample("B")))
        assert "Could not record filtered command evidence." in caplog.text
        assert choose.call_count == 2 and not _batches(attack)
        owner.agent.control.assert_called_once()


def test_stop_removes_automatic_observation():
    with _active(1.0) as (attack, ctrl, owner):
        ctrl.process((_sample("A"),))
        assert _one(attack).outcome == "empty"
    events = attack.history.events
    ctrl.process((_sample("B"),))
    owner.agent.control.assert_called_once()
    assert attack.history.events == events


def test_sniffer_format_preserved():
    with _active(kind="sniffer") as (attack, ctrl, owner):
        ctrl.process((_sample("A"), _sample("B")))
        batch = _one(attack)
        assert batch.selected_slot == 1
        assert batch.counts() == CommandCounts(2, 2, 0, 1, 0, 0)
        assert "dropped_slots" not in asdict(batch)
        owner.agent.control.assert_called_once()


def test_seeded_decisions_match_unobserved_stage():
    def run(observe):
        with _active() as (attack, ctrl, owner):
            stage = attack.get_stage_runtime("probe").stage
            if not observe:
                stage.command_observer = None
            outputs = []

            def save(batch):
                outputs.append([item.src_service_type for item in batch])
                return batch

            remove = install_output_interceptor(ctrl, Capability.COMMAND_OBSERVE, rewrite_result=save)
            try:
                for tick in range(1, 13):
                    attack.history.tick = tick
                    ctrl.process(tuple(map(_sample, "ABC")))
            finally:
                remove()
            assert len(_batches(attack)) == (12 if observe else 0)
            return outputs, stage._rng.getstate(), owner.agent.control.call_args_list

    assert run(True) == run(False)
