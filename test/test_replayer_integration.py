"""Scheduling through real behavior services and both scenario loops."""

import importlib
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from opencda.core.application.behavior import Capability, TransportMessage
from opencda.core.application.behavior.services.default_movement_request import DefaultMovementRequest
from opencda.core.application.behavior.services.movement_controller import MovementController
from opencda.core.application.behavior.services.self_informer import SelfInformer, SelfInformerResponse
from opencda.core.application.behavior.types import Location, Transform
from opencda.core.attack.adversary_framework import (
    Attack,
    AttackManager,
    AttackSpec,
    ConditionSpec,
    StageSpec,
    TriggerSourceSpec,
    install_output_interceptor,
)
from opencda.core.attack.adversary_framework.stages.replayer.stage import ReplayerStage
from opencda.core.common.agent_manager import AgentManager
from opencda.core.sensing.localization import LocalizationSource, LocalizationState
from opencda.scenario_testing.scenario import Scenario
from opencda.scenario_testing.types import SimulationSnapshot


@pytest.fixture
def aim_types(monkeypatch):
    # Exercise real AIM services without loading neural-network models/weights.
    monkeypatch.setitem(sys.modules, "AIM.models", ModuleType("AIM.models"))
    client = importlib.import_module("opencda.core.application.behavior.services.aim_client")
    server = importlib.import_module("opencda.core.application.behavior.services.aim_server")
    monkeypatch.setattr(importlib.import_module("opencda.core.application.behavior.services.aim_server.service"), "get_model", Mock())
    return client.AIMClient, server.AIMServer, server.AIMServerResponse


def localization(tick):
    return LocalizationState(transform=Transform(location=Location(x=tick)), speed_kmh=10, source=LocalizationSource.GT, frame=tick)


@pytest.mark.parametrize("params", [{"queue": {"capacity": 4}, "delay_ticks": 2}, None])
def test_aim_response_group_is_scheduled_but_self_informer_stays_current(aim_types, request, params):
    client_type, _, response_type = aim_types
    client = client_type()
    owner = AgentManager(SimpleNamespace(use_carla_autopilot=False), "car-1", (client,))
    stage = ReplayerStage((Capability.RESPONSE_OBSERVE,), params)
    request.addfinalizer(stage.deactivate)
    stage.set_simulation_tick(10)
    stage.execute((client,))
    response = TransportMessage("rsu-1", "aim_server", owner.id, "aim_client", response_type([Location(x=1), Location(x=2)]))
    observed = []
    for tick in range(10, 13):
        stage.set_simulation_tick(tick)
        info = SelfInformerResponse(localization(tick))
        info_message = TransportMessage(owner.id, "self_informer", owner.id, "broadcast", info)
        observed.append(client._observe_aim_responses((response, info_message) if tick == 10 else (info_message,)))
        assert len(observed[-1]) == 2
        if params is not None:
            assert observed[-1][1][0] is info
    if params is not None:
        assert [len(groups[0]) for groups in observed] == [0, 0, 1]
        assert observed[2][0] == (response,)
    else:
        assert [len(groups[0]) for groups in observed] == [1, 1, 0]
        assert [groups[1][0].localization.frame for groups in observed] == [10, 10, 11]


def test_real_vehicle_and_rsu_call_every_message_binding_each_tick(aim_types, request):
    client_type, server_type, _ = aim_types
    client, server = client_type(), server_type()
    server.aim_model_manager = Mock()
    server.aim_model_manager.process.return_value = ()
    server.aim_model_manager.get_state_snapshot.return_value = None
    vehicle_agent = SimpleNamespace(use_carla_autopilot=False, localizer=Mock(), behavior_agent=Mock(), control=Mock())
    vehicle_agent.behavior_agent.get_local_planner.return_value.get_waypoint_buffer.return_value = []
    rsu_agent = SimpleNamespace(use_carla_autopilot=False, localizer=Mock())
    vehicle = AgentManager(vehicle_agent, "car-1", (SelfInformer(), DefaultMovementRequest(), client, MovementController()))
    rsu = AgentManager(rsu_agent, "rsu-1", (SelfInformer(), server))
    calls = {}
    for owner in (vehicle, rsu):
        for service in owner.behavior_services:
            for capability in service.capability_bindings:
                if capability == Capability.STATE_OBSERVE:
                    continue
                key = (owner.id, service.service_type, capability)
                calls[key] = []

                def observe(output, key=key):
                    calls[key].append(output)
                    return output

                request.addfinalizer(install_output_interceptor(service, capability, rewrite_result=observe))
    stage = ReplayerStage((Capability.RESPONSE_OBSERVE,), {"queue": {"capacity": 2}, "delay_ticks": 3})
    request.addfinalizer(stage.deactivate)
    stage.set_simulation_tick(0)
    stage.execute((client,))
    for tick in range(3):
        vehicle_agent.localizer.get_state.return_value = localization(tick)
        rsu_agent.localizer.get_state.return_value = localization(tick)
        stage.set_simulation_tick(tick)
        vehicle.update_behavior_services(())
        rsu.update_behavior_services(())
        assert client._self_informer_data.localization.frame == tick
    assert len(calls) == 9
    assert all(len(outputs) == 3 for outputs in calls.values())
    assert calls[("rsu-1", "aim_server", Capability.REQUEST_OBSERVE)] == [(), (), ()]
    assert calls[("rsu-1", "aim_server", Capability.RESPONSE_SUBMIT)] == [(), (), ()]
    assert calls[("car-1", "aim_client", Capability.COMMAND_SUBMIT)] == [(), (), ()]


class TickService:
    """One output on tick 1, followed by empty batches."""

    service_type = "tick_service"
    priority = 1

    @property
    def capability_bindings(self):
        return {Capability.RESPONSE_SUBMIT: self.output}

    def on_attach(self, owner):
        self.owner = owner

    def on_detach(self):
        pass

    def get_state(self):
        return None

    def output(self):
        if self.owner.agent.tick == 1:
            return (TransportMessage(self.owner.id, self.service_type, "peer", "peer_service", "A"),)
        return ()

    def process(self, messages):
        result = self.output()
        self.owner.agent.outputs.append((self.owner.agent.tick, result))
        return result


def make_scenario(monkeypatch):
    scenario = Scenario.__new__(Scenario)
    services, managers = [], []
    for name in ("car-1", "rsu-1"):
        agent = SimpleNamespace(use_carla_autopilot=False, tick=-1, outputs=[], finish_step=Mock(), stop_runtime_sensors=Mock(), destroy=Mock())
        agent.update = lambda frame, agent=agent: setattr(agent, "tick", frame)
        service = TickService()
        managers.append(AgentManager(agent, name, (service,)))
        services.append(service)
    scenario.single_cav_list, scenario.rsu_list = [managers[0]], [managers[1]]
    scenario.platoon_list, scenario.bg_veh_list = [], []
    scenario.coperception_model_manager = None
    scenario.eval_manager = None
    scenario.cav_world = Mock()
    scenario.scenario_metrics_collector = Mock()
    scenario.scenario_manager = Mock()
    scenario.scenario_manager.tick.side_effect = iter(range(10))
    scenario.scenario_manager.capture_world_frame.side_effect = lambda frame: frame
    scenario.communication_manager = Mock()
    scenario.communication_manager.receive_message.return_value.ByteSize.return_value = 0
    scenario.payload_handler = Mock()
    scenario.payload_handler.make_opencda_message.return_value.ByteSize.return_value = 0
    scenario.messages, scenario.runtime_stats = [], {}
    scenario.simulation_snapshot = SimulationSnapshot(tick=-1)
    scenario._build_simulation_snapshot = lambda tick: SimulationSnapshot(tick=tick)
    scenario._collect_identity_claims = Mock(return_value=())
    scenario._build_scenario_metric_context = Mock(return_value={})
    scenario.attack_manager = AttackManager()
    attack = Attack.from_spec(
        AttackSpec(name="test", stages=(StageSpec(id="scheduled", type="replayer", params={"queue": {"capacity": 3}, "delay_ticks": 2}),))
    )
    monkeypatch.setattr(attack, "should_start", lambda previous, current: current.tick == 0)
    monkeypatch.setattr(attack, "resolve_targets", lambda snapshot, resolver: tuple(services))
    scenario.attacks = [attack]
    return scenario, attack, managers


@pytest.mark.parametrize("loop", ["default_loop", "capi_loop"])
def test_both_loops_publish_time_before_vehicle_and_rsu_handlers(monkeypatch, loop):
    scenario, attack, managers = make_scenario(monkeypatch)
    try:
        getattr(scenario, loop)(SimpleNamespace(ticks=3, free_spectator=True))
        for manager in managers:
            assert [tick for tick, output in manager.agent.outputs] == [0, 1, 2, 3]
            assert [(tick, [msg.payload for msg in output]) for tick, output in manager.agent.outputs] == [(0, []), (1, []), (2, []), (3, ["A"])]
        assert scenario.attack_manager.previous_snapshot.tick == 3
    finally:
        attack.mark_stopped()


@pytest.mark.parametrize("fail", [False, True])
def test_finalize_discards_pending_messages_after_normal_or_failed_run(monkeypatch, fail):
    scenario, attack, managers = make_scenario(monkeypatch)
    module = importlib.import_module("opencda.scenario_testing.scenario")
    monkeypatch.setattr(module, "Scenario", lambda *args, **kwargs: scenario)
    stage = attack.stages[0]
    states = []

    def run(opt):
        scenario.default_loop(opt)
        states.extend(stage._schedulers.values())
        assert all(state.queue for state in states)
        if fail:
            raise RuntimeError("handler failed")

    scenario.run = run
    opt = SimpleNamespace(ticks=1, free_spectator=True, record=False)
    if fail:
        with pytest.raises(RuntimeError, match="handler failed"):
            module.run_scenario(opt, {})
    else:
        module.run_scenario(opt, {})
    assert not stage._schedulers
    assert all(not state.queue and not state.history for state in states)
    assert all("output" not in vars(manager.behavior_services[0]) for manager in managers)


def test_stage_stop_trigger_discards_pending_messages(monkeypatch):
    scenario, attack, _ = make_scenario(monkeypatch)
    scenario.default_loop(SimpleNamespace(ticks=1, free_spectator=True))
    stage = attack.stages[0]
    assert stage._schedulers
    # Drive the actual lifecycle stop branch after a queued message exists.
    spec = attack.stage_runtimes[0].spec
    attack.stage_runtimes[0].spec = replace(spec, stage_stop_trigger=ConditionSpec(source=TriggerSourceSpec(kind="snapshot"), verb="exists"))
    monkeypatch.setattr(attack, "_evaluate_condition", lambda *args: True)
    attack.run_stage_lifecycle(None, SimulationSnapshot(tick=2), ())
    assert not stage._schedulers
    assert not attack.is_active
