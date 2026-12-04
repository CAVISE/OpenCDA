"""Exact-tick scheduling, bounded stores, reproducibility and stage lifecycle."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from opencda.core.application.behavior import Capability, TransportMessage
from opencda.core.attack.adversary_framework import Attack, AttackSpec, StageSpec, Status, install_output_interceptor
from opencda.core.attack.adversary_framework.stages.replayer.config import SchedulerConfig
from opencda.core.attack.adversary_framework.stages.replayer.scheduler import MessageScheduler
from opencda.core.attack.adversary_framework.stages.replayer.stage import ReplayerStage
from opencda.core.attack.adversary_framework.utils import safe_clone
from opencda.scenario_testing.types import SimulationSnapshot


def message(value="A", recipient="car-1"):
    return TransportMessage("rsu-1", "aim_server", recipient, "aim_client", value)


def scheduler(**params):
    return MessageScheduler(SchedulerConfig.parse({"queue": {"capacity": 100}, **params}), activation_tick=10)


def replay(**settings):
    return {"enabled": True, "interval_ticks": 5, "history": {"capacity": 10}, **settings}


def values(messages):
    return [msg.payload for msg in messages]


class Service:
    service_type = "test"

    @property
    def capability_bindings(self):
        return {Capability.RESPONSE_SUBMIT: self.output, Capability.REQUEST_OBSERVE: self.observe}

    def output(self, messages=()):
        return messages

    def observe(self, messages=()):
        return messages


@pytest.fixture
def installed(request):
    def create(params=None, services=None, capabilities=(Capability.RESPONSE_SUBMIT,)):
        services = (Service(),) if services is None else services
        stage = ReplayerStage(capabilities, params)
        request.addfinalizer(stage.deactivate)
        stage.set_simulation_tick(10)
        assert stage.execute(services).status == Status.SUCCESS
        return stage, services[0]

    return create


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_exact_release_tick_and_no_repeat_on_same_tick(delay):
    state = scheduler(delay_ticks=delay)
    first = state.process((message(),), 10)
    assert values(first) == (["A"] if delay == 0 else [])
    assert state.process((), 10) == ()
    for tick in range(11, 10 + delay):
        assert state.process((), tick) == ()
    if delay:
        assert values(state.process((), 10 + delay)) == ["A"]
        assert state.process((), 10 + delay) == ()


def test_late_call_releases_all_due_in_deadline_then_insertion_order():
    state = scheduler(delay_ticks={"min": 1, "max": 3}, seed=5)
    assert state.process(tuple(message(v) for v in "ABC"), 10) == ()
    # Random(5) yields delays 3, 2, 3.
    assert values(state.process((), 30)) == ["B", "A", "C"]


@pytest.mark.parametrize("overflow, expected", [("drop_newest", "A"), ("drop_oldest", "B")])
def test_queue_overflow_does_not_bypass_delay(overflow, expected):
    state = scheduler(queue={"capacity": 1, "overflow": overflow}, delay_ticks=2)
    assert state.process((message("A"), message("B")), 10) == ()
    assert len(state.queue) == 1
    assert values(state.process((), 12)) == [expected]


def test_drop_oldest_evicts_by_insertion_not_release_deadline():
    state = scheduler(queue={"capacity": 2, "overflow": "drop_oldest"}, delay_ticks={"min": 1, "max": 3}, seed=5)
    state.process(tuple(message(v) for v in "ABC"), 10)
    assert values(state.process((), 13)) == ["B", "C"]


def test_due_messages_free_capacity_before_accepting_new_batch():
    state = scheduler(queue={"capacity": 1}, delay_ticks=2)
    assert state.process((message("A"),), 10) == ()
    assert values(state.process((message("B"),), 12)) == ["A"]
    assert values(state.process((), 14)) == ["B"]


def test_zero_delay_still_obeys_capacity():
    state = scheduler(queue={"capacity": 1})
    assert values(state.process((message("A"), message("B")), 10)) == ["A"]


@pytest.mark.parametrize("selection, expected", [("oldest", "A"), ("newest", "B"), ("random", "B")])
def test_replay_selects_one_without_consuming_history(selection, expected):
    state = scheduler(replay=replay(selection=selection), seed=0)
    assert values(state.process((message("A"), message("B")), 10)) == ["A", "B"]
    assert state.process((), 14) == ()
    assert values(state.process((message("C"),), 15)) == ["C", expected]
    assert state.process((), 15) == ()
    assert values(state.history) == ["A", "B", "C"]


def test_replay_delays_from_attempt_and_uses_only_previously_published_history():
    state = scheduler(delay_ticks=5, replay=replay())
    state.process((message("A"),), 10)
    assert values(state.process((), 15)) == ["A"]  # First attempt sees empty history.
    assert state.process((), 20) == ()
    assert values(state.process((), 25)) == ["A"]
    assert values(state.history) == ["A"]


def test_missed_attempts_coalesce_and_empty_attempt_schedules_next_interval():
    state = scheduler(replay=replay())
    assert state.process((message("A"),), 27) == (message("A"),)
    assert state.next_replay_tick == 32
    assert state.process((), 27) == ()
    assert state.process((), 31) == ()
    assert values(state.process((), 32)) == ["A"]
    assert values(state.process((), 60)) == ["A"]
    assert state.next_replay_tick == 65


def test_random_intervals_are_sampled_after_each_attempt():
    state = scheduler(replay=replay(interval_ticks={"min": 2, "max": 4}), seed=5)
    state.process((message(),), 10)
    outputs = [tick for tick in range(11, 23) if state.process((), tick)]
    assert outputs == [14, 17, 21]


@pytest.mark.parametrize("overflow, expected", [("drop_oldest", ["B", "C"]), ("drop_newest", ["A", "B"])])
def test_history_capacity_only_affects_future_replay(overflow, expected):
    state = scheduler(replay=replay(history={"capacity": 2, "overflow": overflow}))
    assert values(state.process(tuple(message(v) for v in "ABC"), 10)) == list("ABC")
    assert values(state.history) == expected


def test_history_and_copies_do_not_alias_original_or_returned_payload():
    state = scheduler(delay_ticks=1, replay=replay(), duplication={"probability": 1, "extra_copies": 1})
    original = message({"trajectory": [1, 2, 3]})
    state.process((original,), 10)
    original.payload["trajectory"].clear()
    first, duplicate = state.process((), 11)
    assert first.payload == {"trajectory": [1, 2, 3]}
    first.payload["trajectory"].clear()
    assert duplicate.payload == {"trajectory": [1, 2, 3]}
    assert state.history[0].payload == {"trajectory": [1, 2, 3]}


def test_safe_clone_bytearray_preserves_type_and_isolates_mutations():
    original = bytearray(b"AB")
    cloned = safe_clone(original)
    assert type(cloned) is bytearray
    assert cloned == original
    assert cloned is not original

    original[0] = ord("X")
    assert cloned == bytearray(b"AB")
    cloned[1] = ord("Y")
    assert original == bytearray(b"XB")


def test_nested_bytearray_is_isolated_in_queue_duplicates_history_and_replay():
    state = scheduler(delay_ticks=1, replay=replay(), duplication={"probability": 1, "extra_copies": 1})
    original = message({"data": [bytearray(b"A")]})
    assert state.process((original,), 10) == ()
    original.payload["data"][0][0] = ord("B")

    first, duplicate = state.process((), 11)
    assert first.payload == {"data": [bytearray(b"A")]}
    first.payload["data"][0][0] = ord("C")
    assert duplicate.payload == {"data": [bytearray(b"A")]}
    duplicate.payload["data"][0][0] = ord("D")
    assert state.history[0].payload == {"data": [bytearray(b"A")]}

    assert state.process((), 15) == ()
    (replayed,) = state.process((), 16)
    assert replayed.payload == {"data": [bytearray(b"A")]}
    replayed.payload["data"][0][0] = ord("E")
    assert state.history[0].payload == {"data": [bytearray(b"A")]}


def test_duplication_and_replay_never_reenter_history_or_duplicate_again():
    state = scheduler(replay=replay(interval_ticks=1), duplication={"probability": 1, "extra_copies": 2})
    assert values(state.process((message(),), 10)) == ["A", "A", "A"]
    for tick in range(11, 16):
        assert values(state.process((), tick)) == ["A"]
        assert values(state.history) == ["A"]


def test_each_copy_has_independent_delay_and_can_precede_original():
    state = scheduler(delay_ticks={"min": 1, "max": 3}, seed=5, duplication={"probability": 1, "extra_copies": 2})
    state.process((message(),), 10)
    assert [(entry.release_tick, entry.original) for entry in state.queue] == [(13, True), (12, False), (13, False)]
    assert len(state.process((), 12)) == 1
    assert len(state.process((), 13)) == 2


def test_probability_is_per_original_and_copy_count_is_inclusive():
    state = scheduler(seed=1, duplication={"probability": 0.5, "extra_copies": {"min": 1, "max": 2}})
    assert values(state.process(tuple(message(v) for v in "ABC"), 10)) == ["A", "A", "B", "B", "B", "C"]


@pytest.mark.parametrize("overflow, expected", [("drop_newest", ["B"]), ("drop_oldest", ["A"])])
def test_replay_uses_same_capacity_and_arrives_after_new_inputs(overflow, expected):
    state = scheduler(queue={"capacity": 1, "overflow": overflow}, replay=replay())
    state.process((message(),), 10)
    assert values(state.process((message("B"),), 15)) == expected


@pytest.mark.parametrize("overflow, history_size", [("drop_newest", 1), ("drop_oldest", 0)])
def test_duplicate_occupies_queue_slot_and_may_evict_original(overflow, history_size):
    state = scheduler(queue={"capacity": 1, "overflow": overflow}, replay=replay(), duplication={"probability": 1, "extra_copies": 2})
    assert values(state.process((message(),), 10)) == ["A"]
    assert len(state.history) == history_size


@pytest.mark.parametrize("mode, expected", [("none", list("ABC")), ("reverse", list("CBA"))])
def test_reorder_combines_old_due_and_new_zero_delay_messages(mode, expected):
    state = scheduler(delay_ticks=2, reorder=mode)
    state.process((message("A"),), 10)
    state.config = replace(state.config, delay=replace(state.config.delay, minimum=0, maximum=0))
    assert values(state.process((message("B"), message("C")), 12)) == expected


def test_shuffle_guarantees_changed_instance_order_even_if_rng_keeps_order():
    state = scheduler(seed=42, reorder="shuffle", delay_ticks=1)
    state.rng.shuffle = lambda entries: None
    state.process(tuple(message(v) for v in "ABC"), 10)
    state.process((message("D"),), 10)
    assert values(state.process((), 11)) == list("BCDA")
    assert values(state.process((message("E"),), 11)) == []
    assert values(state.process((), 12)) == ["E"]


def test_reverse_does_not_release_future_messages():
    state = scheduler(delay_ticks=2, reorder="reverse")
    state.process((message("A"), message("B")), 10)
    state.process((message("C"),), 11)
    assert values(state.process((), 12)) == ["B", "A"]
    assert values(state.process((), 13)) == ["C"]


def test_restart_resets_seed_queue_history_and_replay_deadline(installed):
    params = {
        "queue": {"capacity": 5},
        "seed": 7,
        "delay_ticks": {"min": 0, "max": 3},
        "reorder": "shuffle",
        "replay": replay(interval_ticks={"min": 1, "max": 3}, selection="random"),
        "duplication": {"probability": 0.5, "extra_copies": {"min": 1, "max": 2}},
    }
    stage, service = installed(params)

    def run():
        output = []
        for tick in range(10, 25):
            stage.set_simulation_tick(tick)
            output.append(service.output((message(str(tick)),)))
        return output

    first = run()
    stage.deactivate()
    stage.set_simulation_tick(10)
    stage.execute((service,))
    assert run() == first


def test_services_capabilities_and_rng_streams_are_independent(installed):
    first, second = Service(), Service()
    stage, _ = installed(
        {"queue": {"capacity": 1}, "seed": 5, "delay_ticks": {"min": 1, "max": 3}},
        (first, second),
        (Capability.RESPONSE_SUBMIT, Capability.REQUEST_OBSERVE),
    )
    first.output((message("A"),))
    first.output((message("discarded"),))  # Must not consume randomness in other bindings.
    first.observe((message("B"),))
    second.output((message("C"),))
    second.observe((message("D"),))
    stage.set_simulation_tick(12)
    assert first.observe() == second.output() == second.observe() == ()
    stage.set_simulation_tick(13)
    assert values(first.output()) == ["A"]
    assert values(first.observe()) == ["B"]
    assert values(second.output()) == ["C"]
    assert values(second.observe()) == ["D"]


def test_different_recipients_share_capacity(installed):
    _, service = installed({"queue": {"capacity": 1}})
    assert service.output((message("A", "car-1"), message("B", "car-2"))) == (message("A", "car-1"),)


@pytest.mark.parametrize("terminal", ["deactivate", "mark_stopped", "mark_failed", "mark_succeeded", "reset_runtime"])
def test_attack_terminal_states_clear_pending_and_history(installed, terminal):
    stage, service = installed({"queue": {"capacity": 2}, "replay": replay()})
    attack = Attack(AttackSpec(name="scheduled", stages=(StageSpec(id="s", type="replayer"),)), (stage,))
    service.output((message(),))
    state = next(iter(stage._schedulers.values()))
    state.config = replace(state.config, delay=replace(state.config.delay, minimum=5, maximum=5))
    service.output((message("pending"),))
    assert state.queue and state.history
    getattr(attack, terminal)()
    assert not state.queue and not state.history and not stage._schedulers
    assert service.output((message("B"),)) == (message("B"),)


def test_partial_installation_error_removes_already_installed_handlers(installed):
    stage, service = installed({"queue": {"capacity": 1}})
    with pytest.raises(RuntimeError, match="does not expose"):
        stage.execute((service, Mock(service_type="broken", capability_bindings={})))
    assert "output" not in vars(service)
    assert not stage._schedulers


def test_rewrite_error_clears_all_state_and_preserves_other_interceptors(installed):
    stage, service = installed({"queue": {"capacity": 1}, "delay_ticks": 3})
    remove = install_output_interceptor(service, Capability.RESPONSE_SUBMIT, rewrite_result=lambda value: (*value, message("other")))
    try:
        service.output((message(),))
        with pytest.raises(TypeError, match="TransportMessage"):
            service.output((123,))
        assert not stage._schedulers
        assert values(service.output((message("B"),))) == ["B", "other"]
    finally:
        remove()


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_overlapping_schedulers_stop_independently(installed, order):
    first, service = installed({"queue": {"capacity": 2}, "delay_ticks": 1})
    second, _ = installed({"queue": {"capacity": 2}, "delay_ticks": 1}, (service,))
    stages = (first, second)
    service.output((message(),))
    stages[order[0]].deactivate()
    assert service.output((message("B"),)) == ()
    stages[order[1]].deactivate()
    assert values(service.output((message("C"),))) == ["C"]


def test_activation_requires_explicit_tick_and_rejects_backwards_time():
    stage = ReplayerStage((Capability.RESPONSE_SUBMIT,), {"queue": {"capacity": 1}})
    service = Service()
    with pytest.raises(RuntimeError, match="tick before activation"):
        stage.execute((service,))
    stage.set_simulation_tick(10)
    stage.execute((service,))
    with pytest.raises(ValueError, match="backwards"):
        stage.set_simulation_tick(9)
    assert not stage._schedulers and "output" not in vars(service)


@pytest.mark.parametrize("params", [None, "absent"])
def test_legacy_spec_keeps_previous_batch_behavior_without_clock(params):
    stage_data = {"id": "legacy", "type": "replayer"}
    if params != "absent":
        stage_data["params"] = params
    attack = Attack.from_spec(AttackSpec.from_dict({"name": "legacy", "stages": [stage_data]}))
    stage = attack.stages[0]
    service = Service()
    try:
        stage.execute((service,))
        assert [values(service.output((message(v),))) for v in "ABC"] == [["A"], ["A"], ["B"]]
    finally:
        attack.deactivate()


@pytest.mark.parametrize(
    "params, error",
    [
        ({}, "queue.capacity"),
        ({"queue": {"capacity": True}}, "queue.capacity"),
        ({"queue": {"capacity": 0}}, "queue.capacity"),
        ({"delay_ticks": -1}, "delay_ticks"),
        ({"delay_ticks": 1.5}, "delay_ticks"),
        ({"delay_ticks": {"min": 3, "max": 1}}, "max"),
        ({"delay_ticks": {"min": 1}}, "max"),
        ({"delay_ticks": {"min": 0, "max": 2}}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": None}, "seed"),
        ({"reorder": "shuffle"}, "seed"),
        ({"reorder": "invalid"}, "reorder"),
        ({"queue": {"capacity": 1, "overflow": "invalid"}}, "overflow"),
        ({"replay": {"enabled": True}}, "interval_ticks"),
        ({"replay": replay(interval_ticks=0)}, "interval_ticks"),
        ({"replay": replay(history={})}, "history.capacity"),
        ({"replay": replay(selection="random")}, "seed"),
        ({"replay": replay(selection="invalid")}, "selection"),
        ({"replay": {"interval_ticks": 3}}, "enabled"),
        ({"replay": {"enabled": 1}}, "enabled"),
        ({"replay": None}, "mapping"),
        ({"duplication": {"probability": True}}, "probability"),
        ({"duplication": {"probability": 1.1}}, "probability"),
        ({"duplication": {"probability": float("nan")}}, "probability"),
        ({"duplication": {"probability": 1}}, "extra_copies"),
        ({"duplication": {"probability": 1, "extra_copies": 0}}, "extra_copies"),
        ({"duplication": {"extra_copies": 1}}, "probability"),
        ({"duplication": {"probability": 0.5, "extra_copies": 1}}, "seed"),
        ({"mode": "scheduled"}, "unknown"),
    ],
)
def test_invalid_config_is_rejected_before_installation(params, error):
    config = {"queue": {"capacity": 1}, **params} if params else {}
    spec = AttackSpec.from_dict({"name": "bad", "stages": [{"id": "s", "type": "replayer", "params": config}]})
    with pytest.raises(ValueError, match=error):
        Attack.from_spec(spec)


def test_minimal_defaults_and_fixed_ranges_need_no_seed():
    state = scheduler(delay_ticks={"min": 0, "max": 0})
    assert values(state.process((message(),), 10)) == ["A"]
    assert state.process((), 100) == ()
    assert not state.history


def test_existing_attack_yaml_still_constructs():
    for path in Path("opencda/core/attack/adversary_framework/attacks").glob("*/config.yaml"):
        Attack.from_spec(AttackSpec.from_dict(yaml.safe_load(path.read_text())["attack"]))


def test_lifecycle_sets_activation_tick_before_installation():
    attack = Attack.from_spec(
        AttackSpec(name="s", stages=(StageSpec(id="s", type="replayer", params={"queue": {"capacity": 2}, "replay": replay()}),))
    )
    service = Service()
    try:
        attack.mark_started()
        attack.run_stage_lifecycle(None, SimulationSnapshot(tick=10), (service,))
        assert values(service.output((message(),))) == ["A"]
        attack.set_simulation_tick(15)
        assert values(service.output()) == ["A"]
    finally:
        attack.deactivate()
