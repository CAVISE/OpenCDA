"""Integration tests for Issue #213 execution history."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from opencda.core.application.behavior import Capability
from opencda.core.attack.adversary_framework import (
    Attack,
    AttackManager,
    AttackSpec,
    AttackStageResult,
    ConditionSpec,
    RuntimeStatus,
    StageSpec,
    Status,
    TargetSpec,
    TriggerSourceSpec,
)
from opencda.scenario_testing.scenario import Scenario
from opencda.scenario_testing.types import (
    NodeSnapshot,
    SimulationSnapshot,
)


def _runtime():
    stage = Mock(
        stage_name="observer",
        persistent_effect=True,
        capabilities=(Capability.COMMAND_OBSERVE,),
    )

    stage.execute.return_value = AttackStageResult(
        stage_name="observer",
        status=Status.SUCCESS,
        reason="Observer installed",
    )

    stage_spec = StageSpec(
        id="capture",
        type="observer",
    )

    source = TriggerSourceSpec(
        kind="snapshot",
        node_type="vehicle",
        field="node_id",
    )

    spec = AttackSpec(
        name="measurement",
        stages=(stage_spec,),
        start_trigger=ConditionSpec(
            source=source,
            verb="exists",
        ),
        targets=TargetSpec(
            "service_state_field",
            source,
            "vehicle",
            "movement_controller",
        ),
        stop_trigger=ConditionSpec(
            source=TriggerSourceSpec(
                kind="snapshot",
                node_type="rsu",
            ),
            verb="exists",
        ),
    )

    return Attack(spec, (stage,))


def _evaluate(manager, attack, tick, stop=False):
    snapshot = SimulationSnapshot(
        tick=tick,
        vehicle_nodes=(NodeSnapshot("node-1", "vehicle"),),
        rsu_nodes=((NodeSnapshot("stop", "rsu"),) if stop else ()),
    )

    service = Mock(capability_bindings={Capability.COMMAND_OBSERVE: Mock()})

    return manager.evaluate(
        [attack],
        snapshot,
        service_resolver=Mock(return_value=(service,)),
    )


def test_history_survives_real_lifecycle():
    manager = AttackManager()
    attack = _runtime()

    (result,) = _evaluate(manager, attack, 8)

    assert result.status == Status.SUCCESS
    assert attack.status == RuntimeStatus.ACTIVE

    first = attack.history.events

    assert len(first) == 4
    assert all(e.tick == 8 for e in first)
    assert all(e.activation == 1 for e in first)

    assert [e.kind for e in first] == [
        "attack_status",
        "stage_result",
        "stage_status",
        "attack_status",
    ]

    (stopped,) = _evaluate(manager, attack, 10, stop=True)

    assert stopped.status == Status.STOP
    assert attack.get_stage_history() == ()

    assert any(e.tick == 10 and e.kind == "attack_status" and e.status == "stopped" for e in attack.history.events)

    _evaluate(manager, attack, 11)

    events = attack.history.events

    assert events[: len(first)] == first
    assert attack.history.activation == 2

    assert [e.sequence for e in events] == list(range(1, len(events) + 1))

    assert [(e.tick, e.activation) for e in events if e.kind == "stage_result"] == [(8, 1), (11, 2)]


def test_stage_receives_simulation_tick():
    attack = _runtime()
    attack.mark_started()

    service = Mock(capability_bindings={Capability.COMMAND_OBSERVE: Mock()})

    attack.run_stage_lifecycle(
        None,
        SimulationSnapshot(tick=37),
        (service,),
    )

    results = [e for e in attack.history.events if e.kind == "stage_result"]

    assert len(results) == 1
    assert results[0].tick == 37
    assert results[0].stage_id == "capture"
    assert results[0].status == "success"
    assert results[0].reason == "Observer installed"

    attack.mark_stopped()


@pytest.mark.parametrize(
    "loop",
    ["default_loop", "capi_loop"],
)
def test_clock_before_service_processing(loop):
    scenario = Scenario.__new__(Scenario)

    attack = _runtime()

    scenario.attacks = [attack]
    scenario.runtime_stats = {}
    scenario.attack_manager = AttackManager()

    scenario.cav_world = Mock()
    scenario.cav_world.resolve_behavior_services.return_value = ()

    scenario.scenario_manager = Mock()
    scenario.coperception_model_manager = None

    scenario.payload_handler = Mock()
    scenario.payload_handler.make_opencda_message.return_value.ByteSize.return_value = 0

    scenario.communication_manager = Mock()
    scenario.communication_manager.receive_message.return_value.ByteSize.return_value = 0

    scenario.scenario_metrics_collector = Mock()
    scenario._build_scenario_metric_context = Mock(return_value={})

    vehicle = Mock(
        id="node-1",
        behavior_service_states={},
    )

    seen_ticks = []

    def observe(messages):
        seen_ticks.append(attack.history.tick)
        return [], {}

    vehicle.update_behavior_services.side_effect = observe

    scenario.single_cav_list = [vehicle]
    scenario.platoon_list = []
    scenario.rsu_list = []
    scenario.messages = []

    options = SimpleNamespace(
        ticks=2,
        free_spectator=True,
    )

    getattr(scenario, loop)(options)

    assert seen_ticks == [0, 1, 2]
    assert attack.history.tick == 2
