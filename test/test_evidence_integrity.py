"""Regression checks for per-stage command evidence and activation boundaries."""

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest

from test.test_automatic_removal_evidence import _active, _sample
from test.test_history_integration import _evaluate, _runtime

from opencda.core.application.behavior import Capability
from opencda.core.application.behavior.services.movement_controller import MovementController
from opencda.core.attack.adversary_framework import Attack, AttackManager, AttackSpec, Status, command_runtime, install_output_interceptor
from opencda.core.attack.adversary_framework.evidence_export import build_evidence_document
from opencda.core.common.agent_manager import AgentManager
from opencda.scenario_testing.types import SimulationSnapshot


def _sniffer(stage_id):
    return {"type": "sniffer", "id": stage_id, "capabilities": [Capability.COMMAND_OBSERVE.value]}


def _condition(stage_id, value, verb="eq"):
    return {"stage_id": stage_id, "metric": "accepted", "verb": verb, "value": value}


def test_duplicate_capability_is_rejected_before_installation():
    stage = _sniffer("probe")
    stage["capabilities"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        AttackSpec.from_dict({"name": "audit", "stages": [stage]})


@pytest.mark.parametrize("stage_id", ["", "   ", None])
def test_missing_stage_name_is_rejected_before_collection(stage_id):
    with pytest.raises(ValueError, match="id"):
        AttackSpec.from_dict({"name": "audit", "stages": [_sniffer(stage_id)]})


@pytest.mark.parametrize(
    ("services", "stages", "calls"),
    [(2, ("left",), 1), (1, ("left", "right"), 1), (1, ("left",), 2)],
    ids=["repeated-target", "distinct-stages", "same-tick"],
)
def test_one_credit_per_controller_call_and_stage(services, stages, calls):
    ctrl = MovementController()
    owner = AgentManager(Mock(use_carla_autopilot=False), "fixture", behavior_services=(ctrl,))
    spec = AttackSpec.from_dict(
        {
            "name": "audit",
            "stages": [_sniffer(stage) for stage in stages],
            "success_conditions": [_condition(stage, 2, "gte") for stage in stages],
        }
    )
    attack = Attack.from_spec(spec)
    try:
        attack.mark_started()
        results = attack.run_stage_lifecycle(None, SimulationSnapshot(tick=0), (ctrl,) * services)
        assert len(results) == len(stages) and all(result.status == Status.SUCCESS for result in results)
        attack.mark_active()
        attack.history.tick = 1
        for _ in range(calls):
            ctrl.process((_sample("A"),))
    finally:
        attack.mark_stopped()
    assert owner.agent.control.call_count == calls
    report = build_evidence_document(attack)["activations"][0]
    counts = report["stage_counts"]
    assert {k: v["accepted"] for k, v in counts.items()} == dict.fromkeys(stages, calls)
    assert report["verdict"] == ("met" if calls == 2 else "not_met")


@pytest.mark.parametrize(
    ("kind", "method"),
    [
        ("sniffer", "measure_commands"),
        ("sniffer", "get_state"),
        ("sniffer", "on_current_decision"),
        ("replayer", "measure_replay"),
        ("replayer", "on_current_decision"),
    ],
)
def test_partial_observation_cannot_prove_an_exact_count(kind, method):
    with _active(kind=kind, conditions=[_condition("probe", 1)]) as (attack, ctrl, owner):
        ctrl.process((_sample("A"),))
        attack.history.tick = 2
        target = command_runtime if method.startswith("measure") else ctrl
        with patch.object(target, method, side_effect=ValueError("lost observation")):
            ctrl.process((_sample("B"),))
        assert owner.agent.control.call_count == 2

    doc = build_evidence_document(attack)
    report = doc["activations"][0]
    assert report["verdict"] == "inconclusive"
    assert report["conditions"][0]["actual"] is None
    assert "probe" not in report["stage_counts"]
    gaps = [e for e in doc["events"] if e["kind"] == "command_evidence_gap"]
    assert [(e["activation"], e["tick"], e["stage_id"]) for e in gaps] == [(1, 2, "probe")]


def test_missing_clock_does_not_poison_the_next_activation():
    with _active(kind="sniffer", conditions=[_condition("probe", 1)]) as (attack, ctrl, owner):
        ctrl.process((_sample("A"),))
        attack.history.tick = None
        ctrl.process((_sample("B"),))
        attack.mark_stopped()
        attack.history.tick = 3
        attack.mark_started()
        attack.run_stage_lifecycle(None, SimulationSnapshot(tick=3), (ctrl,))
        attack.mark_active()
        ctrl.process((_sample("C"),))
        assert owner.agent.control.call_count == 3

    first, second = build_evidence_document(attack)["activations"]
    assert (first["verdict"], second["verdict"]) == ("inconclusive", "met")


def test_restart_does_not_extend_the_completed_activation():
    manager, attack = AttackManager(), _runtime()
    try:
        _evaluate(manager, attack, 8)
        _evaluate(manager, attack, 10, stop=True)
        previous = tuple(e for e in attack.history.events if e.activation == 1)
        assert previous[-1].status == "stopped"
        _evaluate(manager, attack, 11)
        assert attack.history.activation == 2
        assert tuple(e for e in attack.history.events if e.activation == 1) == previous
    finally:
        attack.mark_stopped()


@pytest.mark.parametrize("kind", ["sniffer", "replayer"])
def test_missing_owner_cannot_produce_a_complete_count(kind):
    conditions = [_condition("probe", 3), {**_condition("probe", 3), "metric": "observed"}]
    with _active(kind=kind, conditions=conditions) as (attack, ctrl, owner):
        ctrl.process((_sample("A"),))
        attack.history.tick = 2
        state = replace(ctrl.get_state(), owner_id=None)
        with patch.object(ctrl, "get_state", return_value=state) as read_state:
            ctrl.process((_sample("B"),))
        read_state.assert_called_once_with()
        attack.history.tick = 3
        ctrl.process((_sample("C"),))
        assert owner.agent.control.call_count == 3

    doc = build_evidence_document(attack)
    report = doc["activations"][0]
    assert report["verdict"] == "inconclusive"
    assert [item["actual"] for item in report["conditions"]] == [None, None]
    assert "probe" not in report["stage_counts"]
    batches = [e for e in doc["events"] if e["kind"] == "command_batch"]
    assert [(e["tick"], e["command"]["owner_id"]) for e in batches] == [(1, owner.id), (3, owner.id)]
    (gap,) = [e for e in doc["events"] if e["kind"] == "command_evidence_gap"]
    assert (gap["stage_id"], gap["activation"], gap["tick"], gap["reason"]) == ("probe", 1, 2, "missing_owner_id")


@pytest.mark.parametrize("kind", ["sniffer", "dropper", "replayer"])
def test_filter_error_invalidates_only_the_incomplete_activation(kind):
    conditions = [{**_condition("probe", 1), "metric": metric} for metric in ("observed", "matched")]
    with _active(rate=0.0, kind=kind, conditions=conditions) as (attack, ctrl, owner):
        ctrl.process((_sample("A"),))
        attack.history.tick = 2
        failure = RuntimeError("later interceptor failed")
        restore = install_output_interceptor(ctrl, Capability.COMMAND_OBSERVE, rewrite_result=Mock(side_effect=failure))
        try:
            with pytest.raises(RuntimeError) as caught:
                ctrl.process((_sample("B"),))
        finally:
            restore()
        assert caught.value is failure
        owner.agent.control.assert_called_once()
        attack.mark_stopped()
        attack.mark_started()
        attack.run_stage_lifecycle(None, SimulationSnapshot(tick=3), (ctrl,))
        attack.mark_active()
        ctrl.process((_sample("C"),))
        assert owner.agent.control.call_count == 2

    doc = build_evidence_document(attack)
    first, second = doc["activations"]
    assert (first["verdict"], second["verdict"]) == ("inconclusive", "met")
    assert [c["actual"] for c in first["conditions"]] == [None, None]
    assert "probe" not in first["stage_counts"]
    assert [e["tick"] for e in doc["events"] if e["kind"] == "command_batch"] == [1, 3]
    (gap,) = [e for e in doc["events"] if e["kind"] == "command_evidence_gap"]
    assert (gap["stage_id"], gap["activation"], gap["tick"], gap["reason"]) == ("probe", 1, 2, "filter_failed")


def test_filter_error_records_each_registered_stage_and_preserves_the_exception():
    ctrl = MovementController()
    owner = AgentManager(Mock(use_carla_autopilot=False), "fixture", behavior_services=(ctrl,))
    attack = Attack.from_spec(AttackSpec.from_dict({"name": "audit", "stages": [_sniffer("left"), _sniffer("right")]}))
    failure = ValueError("filter failed")
    try:
        attack.mark_started()
        attack.run_stage_lifecycle(None, SimulationSnapshot(tick=0), (ctrl,))
        attack.mark_active()
        attack.history.tick = 4

        def fail_after_registration(output):
            attack.history.tick = 5
            raise failure

        restore = install_output_interceptor(ctrl, Capability.COMMAND_OBSERVE, rewrite_result=fail_after_registration)
        try:
            with pytest.raises(ValueError) as caught:
                ctrl.process((_sample("A"),))
        finally:
            restore()
        assert caught.value is failure
        owner.agent.control.assert_not_called()
        ctrl.process((_sample("B"),))
        owner.agent.control.assert_called_once()
    finally:
        attack.mark_stopped()

    gaps = [(e.stage_id, e.tick) for e in attack.history.events if e.kind == "command_evidence_gap"]
    assert sorted(gaps) == [("left", 4), ("right", 4)]
    batches = [(e.stage_id, e.tick) for e in attack.history.events if e.kind == "command_batch"]
    assert sorted(batches) == [("left", 5), ("right", 5)]


def test_filter_error_during_a_later_rewrite_leaves_the_sniffer_inconclusive():
    ctrl = MovementController()
    owner = AgentManager(Mock(use_carla_autopilot=False), "fixture", behavior_services=(ctrl,))
    rewrite = {
        "id": "rewrite",
        "type": "spoofer",
        "capabilities": [Capability.COMMAND_OBSERVE.value],
        "params": {"rewrites": [{"path": "payload.target_speed", "operation": "add", "value": 0.0}]},
    }
    spec = AttackSpec.from_dict(
        {
            "name": "audit",
            "stages": [_sniffer("probe"), rewrite],
            "success_conditions": [{**_condition("probe", 1), "metric": "observed"}],
        }
    )
    attack = Attack.from_spec(spec)
    try:
        attack.mark_started()
        results = attack.run_stage_lifecycle(None, SimulationSnapshot(tick=0), (ctrl,))
        assert len(results) == 2 and all(result.status == Status.SUCCESS for result in results)
        attack.mark_active()
        message = _sample("A")
        attack.history.tick = 1
        ctrl.process((replace(message, payload=replace(message.payload, target_speed=1.0)),))
        attack.history.tick = 2
        with pytest.raises(TypeError):
            ctrl.process((message,))
        owner.agent.control.assert_called_once_with(target_speed=1.0, target_location=None)
    finally:
        attack.mark_stopped()

    doc = build_evidence_document(attack)
    assert doc["activations"][0]["verdict"] == "inconclusive"
    (gap,) = [e for e in doc["events"] if e["kind"] == "command_evidence_gap" and e["stage_id"] == "probe"]
    assert (gap["tick"], gap["reason"]) == (2, "filter_failed")


def test_filter_error_callback_failure_does_not_mask_the_original_or_skip_other_listeners():
    ctrl = MovementController()
    owner = AgentManager(Mock(use_carla_autopilot=False), "fixture", behavior_services=(ctrl,))
    failure = ValueError("filter failed")
    decision, notified = Mock(), Mock()

    def fail_filter(messages):
        ctrl.on_current_decision(decision)
        ctrl.on_current_decision(decision, on_filter_error=Mock(side_effect=RuntimeError("listener failed")))
        ctrl.on_current_decision(decision, on_filter_error=notified)
        raise failure

    with patch.object(ctrl, "_filter_messages", fail_filter):
        with pytest.raises(ValueError) as caught:
            ctrl.process(())
    assert caught.value is failure
    decision.assert_not_called()
    notified.assert_called_once_with()
    owner.agent.control.assert_not_called()
