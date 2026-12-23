"""Replay accounting with synthetic labels and a mock receiver."""

from dataclasses import asdict, replace
import json
from unittest.mock import Mock, patch

import pytest

from opencda.core.application.behavior import Capability
from opencda.core.application.behavior.services.movement_controller import MovementController
from opencda.core.application.behavior.services.movement_controller.decision import CommandDecision
from opencda.core.attack.adversary_framework import Status, install_output_interceptor
from opencda.core.attack.adversary_framework.command_accounting import CommandCounts, measure_commands
from opencda.core.attack.adversary_framework.evidence_export import evidence_json
from opencda.core.common.agent_manager import AgentManager
from opencda.scenario_testing.types import SimulationSnapshot
from test.test_automatic_removal_evidence import _active, _batches, _one, _sample


def _process(attack, controller, tick, labels):
    attack.history.tick = tick
    assert controller.process(tuple(map(_sample, labels))) == ()


def test_first_batch_has_a_receipt_without_replay_credit():
    with _active(kind="replayer") as (attack, controller, owner):
        _process(attack, controller, 1, "AB")
        batch = _one(attack)
        assert not batch.replayed and batch.source_tick == 1
        assert batch.selected_slot == batch.selected_output_slot == 1
        assert batch.selected_source == "B"
        assert batch.counts() == CommandCounts(2, 2, 0, 1, 0, 0)
        owner.agent.control.assert_called_once_with(target_speed=None, target_location=None)


@pytest.mark.parametrize(
    "previous,current,changed",
    [
        ("", "", ()),
        ("A", "A", ()),
        ("A", "B", (0,)),
        ("AA", "AA", ()),
        ("AB", "CB", (0,)),
        ("AB", "AC", (1,)),
        ("AB", "BA", (0, 1)),
        ("", "A", ()),
        ("A", "", ()),
        ("AB", "", ()),
        ("", "AB", ()),
        ("AB", "C", ()),
        ("A", "BC", ()),
        ("AAA", "AA", ()),
    ],
)
def test_receiver_uses_the_emitted_positions(previous, current, changed):
    with _active(kind="replayer") as (attack, controller, owner):
        _process(attack, controller, 0, previous)
        _process(attack, controller, 8, current)
        first, event = _batches(attack)
        assert first.sequence < event.sequence
        assert (event.tick, event.stage_type, event.stage_id, event.activation) == (8, "replayer", "probe", 1)
        batch = event.command
        paired = len(previous) == len(current)
        index = len(previous) - 1 if previous else None
        assert batch.replayed and batch.source_tick == 0
        assert batch.unpaired is (not paired)
        assert batch.output_count == len(previous)
        assert batch.matched_slots == tuple(range(len(current)))
        assert batch.modified_slots == changed
        assert batch.selected_output_slot == index
        assert batch.selected_slot == (index if paired else None)
        assert batch.selected_source == (previous[-1] if previous else None)
        assert batch.missing_reason is None
        assert batch.outcome == ("returned" if previous else "empty")
        assert batch.counts() == CommandCounts(len(current), len(current), len(changed), int(bool(previous)), int(index in changed), 0)
        assert owner.agent.control.call_count == 2 * int(bool(previous))


def test_previous_invocation_can_share_the_same_tick():
    with _active(kind="replayer") as (attack, controller, _):
        for tick, labels in [(3, "A"), (3, "B"), (30, "C"), (33, "")]:
            _process(attack, controller, tick, labels)
        events = _batches(attack)
        assert len({e.sequence for e in events}) == 4
        assert [(e.command.replayed, e.command.source_tick, e.command.selected_source) for e in events] == [
            (False, 3, "A"),
            (True, 3, "A"),
            (True, 3, "B"),
            (True, 30, "C"),
        ]


def test_reactivation_and_cleanup_are_independent():
    with _active(kind="replayer") as (attack, controller, owner):
        _process(attack, controller, 6, "AB")
        attack.mark_stopped()
        _process(attack, controller, 7, "C")
        assert len(_batches(attack)) == 1
        attack.mark_started()
        (result,) = attack.run_stage_lifecycle(None, SimulationSnapshot(tick=9), (controller,))
        assert result.status == Status.SUCCESS
        attack.mark_active()
        _process(attack, controller, 10, "D")
        _process(attack, controller, 11, "E")
        assert [(e.activation, e.command.replayed, e.command.source_tick, e.command.selected_source) for e in _batches(attack)] == [
            (1, False, 6, "B"),
            (2, False, 10, "D"),
            (2, True, 10, "D"),
        ]
    history = attack.history.events
    controller.process((_sample("F"),))
    assert attack.history.events == history
    assert owner.agent.control.call_count == 5


def test_binding_clocks_are_independent():
    with _active(kind="replayer") as (attack, first, owner):
        second = MovementController()
        other = AgentManager(Mock(use_carla_autopilot=False), "other", behavior_services=(second,))
        attack.mark_stopped()
        attack.mark_started()
        (result,) = attack.run_stage_lifecycle(None, SimulationSnapshot(tick=1), (first, second))
        assert result.status == Status.SUCCESS
        attack.mark_active()
        for tick, ctrl, key, label in [(2, first, owner.id, "A"), (5, second, other.id, "B"), (9, first, owner.id, "C"), (15, second, other.id, "D")]:
            attack.history.tick = tick
            ctrl.process((replace(_sample(label), src_owner_id=key, dst_owner_id=key),))
        assert [(e.command.owner_id, e.command.source_tick, e.command.selected_source) for e in _batches(attack)] == [
            ("fixture", 2, "A"),
            ("other", 5, "B"),
            ("fixture", 2, "A"),
            ("other", 5, "B"),
        ]


@pytest.mark.parametrize("current", ["", "X", "XY"])
def test_unlinked_outputs_count_only_emitted_occurrences(current):
    with _active(kind="replayer") as (attack, controller, _):
        _process(attack, controller, 1, "AB")
        restore = install_output_interceptor(controller, Capability.COMMAND_OBSERVE, rewrite_result=lambda out: tuple(map(replace, out)))
        try:
            _process(attack, controller, 2, current)
        finally:
            restore()
        first, event = _batches(attack)
        batch = event.command
        assert batch.missing_reason == "unlinked_batch"
        assert batch.selected_source is batch.selected_slot is batch.selected_output_slot is None
        assert batch.counts().accepted == batch.counts().accepted_modified == 0
        assert batch.counts().unknown_acceptance == 2


def test_scope_change_clears_output_selection_too():
    with _active(kind="replayer") as (attack, controller, owner):
        _process(attack, controller, 1, "AB")
        owner.agent.control.side_effect = lambda **kwargs: setattr(attack.history, "tick", 11)
        _process(attack, controller, 9, "")
        first, event = _batches(attack)
        assert event.tick == 9 and event.command.source_tick == 1
        assert event.command.missing_reason == "scope_changed"
        assert event.command.selected_output_slot is event.command.selected_slot is event.command.selected_source is None
        assert event.command.counts() == CommandCounts(0, 0, 0, 0, 0, 2)


def test_receiver_failure_retains_selection_and_propagates():
    with _active(kind="replayer") as (attack, controller, owner):
        _process(attack, controller, 1, "AB")
        failure = RuntimeError("fixture failure")
        owner.agent.control.side_effect = failure
        with pytest.raises(RuntimeError) as error:
            _process(attack, controller, 3, "")
        assert error.value is failure
        first, event = _batches(attack)
        batch = event.command
        assert (batch.outcome, batch.error_type, batch.selected_output_slot) == ("raised", "RuntimeError", 1)
        assert batch.counts() == CommandCounts(0, 0, 0, 1, 0, 0)


@pytest.mark.parametrize("disabled", [False, True])
def test_observation_gap_cannot_reuse_an_older_clock(disabled, caplog):
    with _active(kind="replayer") as (attack, controller, owner):
        _process(attack, controller, 1, "A")
        stage = attack.get_stage_runtime("probe").stage
        callback = None if disabled else Mock(side_effect=RuntimeError("fixture observer failed"))
        with patch.object(stage, "command_observer", callback):
            _process(attack, controller, 2, "B")
        if not disabled:
            assert "Could not record command replay evidence." in caplog.text
        _process(attack, controller, 3, "C")
        _process(attack, controller, 4, "D")
        first, gap, final = _batches(attack)
        assert gap.command.replayed and gap.command.source_tick is None
        assert gap.command.selected_source == "B"
        assert final.command.source_tick == 3 and final.command.selected_source == "C"
        assert owner.agent.control.call_count == 4


def test_unknown_initial_tick_is_preserved():
    with _active(kind="replayer") as (attack, controller, _):
        _process(attack, controller, None, "A")
        _process(attack, controller, 13, "B")
        (event,) = _batches(attack)
        assert event.command.replayed and event.command.source_tick is None
        assert event.command.selected_source == "A"


def test_equal_references_in_initial_batch_are_ambiguous():
    with _active(kind="replayer") as (attack, controller, _):
        same = _sample("A")
        controller.process((same, same))
        batch = _one(attack)
        assert batch.missing_reason == "ambiguous_occurrence"
        assert batch.counts() == CommandCounts(2, 2, 0, 0, 0, 2)


def test_ordinary_accounting_still_rejects_an_extra_output():
    item = _sample("A")
    with pytest.raises(ValueError, match="exactly one output"):
        measure_commands(
            owner_id="fixture", inputs=(), outputs=(item,), matched_slots=(), receipts=[CommandDecision("fixture", (item,), 0, "returned")]
        )


def test_sniffer_has_no_replay_fields():
    with _active(kind="sniffer") as (attack, controller, _):
        _process(attack, controller, 1, "A")
        assert not {"source_tick", "replayed", "output_count", "unpaired", "selected_output_slot"}.intersection(asdict(_one(attack)))


def _equals(metric, value):
    return dict(stage_id="probe", metric=metric, verb="eq", value=value)


@pytest.mark.parametrize(("previous", "current"), [("A", "BC"), ("AB", "C"), ("A", ""), ("", "B")])
def test_unpaired_replay_does_not_prove_zero_modifications(previous, current):
    observed = len(previous) + len(current)
    accepted = 2 if previous else 0
    conditions = [
        _equals("observed", observed),
        _equals("matched", observed),
        _equals("accepted", accepted),
        _equals("modified", 0),
        _equals("accepted_modified", 0),
    ]
    with _active(kind="replayer", conditions=conditions) as (attack, controller, owner):
        _process(attack, controller, 1, previous)
        _process(attack, controller, 2, current)
        assert owner.agent.control.call_count == accepted
        batch = _batches(attack)[-1].command
        assert batch.unpaired and batch.replayed
        assert batch.selected_source == (previous[-1] if previous else None)
    report = json.loads(evidence_json(attack))["activations"][0]
    results = report["conditions"]
    assert [(r["actual"], r["verdict"]) for r in results[:3]] == [(observed, "met"), (observed, "met"), (accepted, "met")]
    assert [(r["actual"], r["verdict"], r["reason"]) for r in results[3:]] == [(None, "inconclusive", "unpaired_replay")] * 2
    assert report["verdict"] == "inconclusive"


@pytest.mark.parametrize(("previous", "current", "expected"), [("A", "A", 0), ("A", "B", 1), ("", "", 0)])
def test_paired_replay_still_reports_exact_modifications(previous, current, expected):
    conditions = [_equals(metric, expected) for metric in ("modified", "accepted_modified")]
    with _active(kind="replayer", conditions=conditions) as (attack, controller, _):
        _process(attack, controller, 1, previous)
        _process(attack, controller, 2, current)
    report = json.loads(evidence_json(attack))["activations"][0]
    assert [(r["actual"], r["verdict"]) for r in report["conditions"]] == [(expected, "met")] * 2


def test_unpaired_replay_only_affects_its_own_activation():
    conditions = [_equals(metric, 1) for metric in ("modified", "accepted_modified")]
    with _active(kind="replayer", conditions=conditions) as (attack, controller, _):
        _process(attack, controller, 1, "A")
        _process(attack, controller, 2, "B")
        _process(attack, controller, 3, "CD")
        attack.mark_stopped()
        attack.mark_started()
        (result,) = attack.run_stage_lifecycle(None, SimulationSnapshot(tick=4), (controller,))
        assert result.status == Status.SUCCESS
        attack.mark_active()
        _process(attack, controller, 5, "A")
        _process(attack, controller, 6, "B")
    first, second = json.loads(evidence_json(attack))["activations"]
    assert first["stage_counts"]["probe"]["modified"] == 1
    assert [(r["actual"], r["verdict"]) for r in first["conditions"]] == [(None, "inconclusive")] * 2
    assert [(r["actual"], r["verdict"]) for r in second["conditions"]] == [(1, "met")] * 2
