"""Verify controller receipts when message selection and scheduling are enabled."""

from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest

from opencda.core.application.behavior import Capability
from opencda.core.application.behavior.services.movement_controller import MovementController
from opencda.core.attack.adversary_framework import Attack, AttackSpec, Status, install_output_interceptor
from opencda.core.attack.adversary_framework.evidence_export import build_evidence_document
from opencda.core.common.agent_manager import AgentManager
from opencda.scenario_testing.types import SimulationSnapshot
from test.test_attack_config_validation import _prepare
from test.test_automatic_removal_evidence import _batches, _one, _sample
from test.test_command_rewrite_evidence import _envelope


def _condition(metric, value):
    return dict(stage_id="probe", metric=metric, verb="eq", value=value)


def _stage(kind, **params):
    return dict(id="probe", type=kind, capabilities=[Capability.COMMAND_OBSERVE.value], params=params)


def test_preflight_accepts_conditions_with_message_filters():
    stage = _stage("dropper", drop_rate=0.5, message_filter={"sender_id": "fixture"})
    attack = _prepare([stage], success_conditions=[_condition("accepted", 1)])
    assert attack.spec.success_conditions[0].stage_id == "probe"


@pytest.mark.parametrize(
    ("options", "path"),
    [
        ({"success_condition": []}, "success_condition"),
        ({"success_conditions": [dict(_condition("observed", 0), stage_id="absent")]}, "success_conditions[0].stage_id"),
        ({"success_conditions": [_condition("observed", 1), _condition("unknown", 1)]}, "success_conditions[1]"),
    ],
)
def test_preflight_reports_condition_location(options, path):
    with pytest.raises(ValueError) as error:
        _prepare([_stage("sniffer")], **options)
    assert str(error.value).startswith(f"example.yaml: attack.{path}:")


@contextmanager
def _fixture(stage, *, conditions=(), observe=True):
    controller = MovementController()
    owner = AgentManager(Mock(use_carla_autopilot=False), "fixture", behavior_services=(controller,))
    spec = AttackSpec.from_dict(dict(name="audit", stages=[stage], success_conditions=list(conditions)))
    attack = Attack.from_spec(spec)
    if not observe:
        attack.stages[0].command_observer = None
    try:
        attack.mark_started()
        (result,) = attack.run_stage_lifecycle(None, SimulationSnapshot(tick=0), (controller,))
        assert result.status == Status.SUCCESS
        attack.mark_active()
        attack.set_simulation_tick(1)
        yield attack, controller, owner
    finally:
        attack.mark_stopped()


def _filtered(kind, **params):
    return _stage(kind, message_filter={"payload_type": "_LabelledRequest"}, **params)


def test_filtered_removal_preserves_original_positions_and_draw_count():
    duplicate = _envelope("X")
    with _fixture(_filtered("dropper", drop_rate=0.5)) as (attack, ctrl, owner):
        with patch.object(attack.stages[0], "_should_drop", side_effect=[True, False]) as draw:
            ctrl.process((duplicate, _sample("plain"), duplicate))
        assert draw.call_count == 2
        owner.agent.control.assert_called_once()
        batch = _one(attack)
        assert batch.matched_slots == (0, 2) and batch.dropped_slots == (0,)
        assert batch.selected_slot == 2 and batch.counts().accepted == 1


@pytest.mark.parametrize(("labels", "matched", "credit"), [(("A", None), (0,), 0), ((None, "B"), (1,), 1), ((None,), (), 0)])
def test_filtered_rewrite_counts_only_applicable_slots(labels, matched, credit):
    stage = _filtered("spoofer", rewrites=[dict(path="payload.audit_label", value="fresh")])
    with _fixture(stage) as (attack, ctrl, owner):
        ctrl.process(tuple(map(_envelope, labels)))
        owner.agent.control.assert_called_once()
        batch = _one(attack)
        assert batch.matched_slots == batch.modified_slots == matched
        assert batch.counts().accepted_modified == credit


def test_filter_miss_keeps_the_clock_of_the_last_matching_batch():
    with _fixture(_filtered("replayer")) as (attack, ctrl, owner):
        ctrl.process((_envelope("old"),))
        attack.set_simulation_tick(2)
        ctrl.process((_sample("other"),))
        attack.set_simulation_tick(5)
        ctrl.process((_sample("other"), _envelope("new"), _envelope("extra")))
        assert owner.agent.control.call_count == 3
        initial, miss, mixed = (event.command for event in _batches(attack))
        assert initial.source_tick == 1 and initial.replayed_slots == ()
        assert miss.matched_slots == () and miss.counts().accepted == 0
        assert mixed.matched_slots == (1, 2) and mixed.replayed_slots == (1,)
        assert mixed.modified_slots == (1,) and mixed.source_tick == 1
        assert mixed.selected_slot == 2 and mixed.counts().accepted_modified == 0


def _scheduled():
    return _stage("replayer", queue={"capacity": 4}, delay_ticks=1)


def test_delayed_selection_is_preserved_without_claiming_an_input_pair():
    conditions = [_condition("accepted", 2), _condition("modified", 0), _condition("accepted_modified", 0)]
    with _fixture(_scheduled(), conditions=conditions) as (attack, ctrl, owner):
        for tick, commands in enumerate([(_sample("first"),), (_sample("second"),), ()], 1):
            attack.set_simulation_tick(tick)
            ctrl.process(commands)
        assert owner.agent.control.call_count == 2
        first, second, last = (event.command for event in _batches(attack))
        assert first.outcome == "empty"
        assert second.unpaired and second.selected_output_slot == 0 and second.selected_slot is None
        assert second.source_tick is None and second.selected_source == "first"
        assert last.observed == 0 and last.selected_source == "second"
    assert not attack.stages[0]._schedulers and not attack.stages[0]._command_ticks
    report = build_evidence_document(attack)["activations"][0]
    assert [(r["actual"], r["verdict"]) for r in report["conditions"]] == [(2, "met"), (None, "inconclusive"), (None, "inconclusive")]


@pytest.mark.parametrize(
    "stage",
    [
        _filtered("dropper", drop_rate=0.5, seed=11),
        _filtered("spoofer", rewrites=[dict(path="payload.audit_label", value="fresh")]),
        _filtered("replayer"),
        _scheduled(),
    ],
    ids=["filtered-removal", "filtered-rewrite", "filtered-replay", "scheduler"],
)
def test_recording_preserves_outputs_and_calls(stage):
    def run(observe):
        outputs = []

        def capture(messages):
            outputs.append(messages)
            return messages

        with _fixture(stage, observe=observe) as (attack, ctrl, owner):
            restore = install_output_interceptor(ctrl, Capability.COMMAND_OBSERVE, rewrite_result=capture)
            try:
                for tick, labels in enumerate([("A", None), (None,), ("B", "C"), ()], 1):
                    attack.set_simulation_tick(tick)
                    ctrl.process(tuple(map(_envelope, labels)))
            finally:
                restore()
            assert len(outputs) == 4
            assert len(_batches(attack)) == (4 if observe else 0)
            return outputs, owner.agent.control.call_args_list

    assert run(False) == run(True)
