"""Offline receiver accounting for explicit, order-preserving removals."""

from dataclasses import asdict, replace

import pytest

from opencda.core.application.behavior import TransportMessage
from opencda.core.application.behavior.services.movement_controller import MovementController, MovementControllerRequestMessage
from opencda.core.application.behavior.services.movement_controller.decision import CommandDecision
from opencda.core.attack.adversary_framework import Attack, AttackSpec, Status
from opencda.core.attack.adversary_framework.command_accounting import CommandCounts, measure_commands
from opencda.core.attack.adversary_framework.command_runtime import prepare_command_recording
from opencda.scenario_testing.types import SimulationSnapshot


def sample(label):
    return TransportMessage("fixture", label, "fixture", "movement_controller", MovementControllerRequestMessage(None, None))


A, B, C = (sample(label) for label in "ABC")


def decision(outputs):
    return CommandDecision("fixture", outputs, len(outputs) - 1 if outputs else None, "returned" if outputs else "empty")


def measure(inputs, outputs, dropped, *, matched=None, receipts=None):
    return measure_commands(
        owner_id="fixture",
        inputs=inputs,
        outputs=outputs,
        matched_slots=tuple(range(len(inputs))) if matched is None else matched,
        dropped_slots=dropped,
        receipts=[decision(outputs)] if receipts is None else receipts,
    )


def test_all_removed():
    batch = measure((A,), (), (0,))
    assert batch.counts() == CommandCounts(1, 1, 0, 0, 0, 0)
    assert batch.selected_slot is None and batch.selected_source is None
    assert batch.outcome == "empty" and batch.missing_reason is None
    assert asdict(batch)["dropped_slots"] == (0,)


def test_positions_and_equal_values():
    other = replace(A)
    assert other == A and other is not A
    batch = measure((A, other), (other,), (0,))
    assert batch.selected_slot == 1
    assert batch.dropped_slots == (0,)
    assert batch.counts() == CommandCounts(2, 2, 0, 1, 0, 0)


def test_unmatched_survivor():
    batch = measure((A, B), (B,), (0,), matched=(0,))
    assert batch.selected_slot == 1 and batch.selected_source == "B"
    assert batch.counts() == CommandCounts(2, 1, 0, 0, 0, 0)


def test_multiple_removals_and_matches():
    batch = measure((A, B, C), (B,), (2, 0), matched=(1, 0, 1, 2))
    assert batch.dropped_slots == (0, 2)
    assert batch.selected_slot == 1
    assert batch.counts() == CommandCounts(3, 3, 0, 1, 0, 0)


@pytest.mark.parametrize(
    ("receipts", "reason"),
    [
        ([], "missing_decision"),
        ([decision((replace(B),))], "unlinked_batch"),
        ([replace(decision((B,)), owner_id="other")], "different_receiver"),
        ([decision((B,)), decision((B,))], "multiple_decisions"),
        ([replace(decision((B,)), selected_index=1)], "invalid_selection"),
    ],
)
def test_unknown_only_for_surviving_matches(receipts, reason):
    batch = measure((A, B), (B,), (0,), receipts=receipts)
    assert batch.missing_reason == reason
    assert batch.selected_slot is None
    assert batch.counts() == CommandCounts(2, 2, 0, 0, 0, 1)


def test_missing_receipt_still_marked():
    batch = measure((A,), (), (0,), receipts=[])
    assert batch.missing_reason == "missing_decision"
    assert batch.outcome == "unknown"
    assert batch.counts().unknown_acceptance == 0


def test_unexplained_loss_stays_invalid():
    with pytest.raises(ValueError, match="one output per input"):
        measure_commands(owner_id="fixture", inputs=(A,), outputs=(), matched_slots=(0,), receipts=[decision(())])


@pytest.mark.parametrize(
    ("outputs", "dropped", "matched"),
    [
        ((B, C), (0,), (1, 2)),
        ((B,), (0, 0), (0, 1, 2)),
        ((B, C), (False,), (0, 1, 2)),
        ((B, C), (-1,), (0, 1, 2)),
        ((B, C), (3,), (0, 1, 2)),
        ((B, C), (0,), (False, 1, 2)),
        ((C, B), (0,), (0, 1, 2)),
        ((replace(B), C), (0,), (0, 1, 2)),
        ((B,), (0,), (0, 1, 2)),
        ((A, B, C), (0,), (0, 1, 2)),
    ],
)
def test_reject_invalid_removal_claims(outputs, dropped, matched):
    with pytest.raises(ValueError):
        measure((A, B, C), outputs, dropped, matched=matched)


def test_no_removal_preserves_legacy_shape():
    plain = measure_commands(owner_id="fixture", inputs=(A,), outputs=(B,), matched_slots=(0,), receipts=[decision((B,))])
    assert "dropped_slots" not in asdict(plain)
    assert plain.counts() == CommandCounts(1, 1, 1, 1, 1, 0)


def test_history_records_removals_and_keeps_original_scope():
    spec = AttackSpec.from_dict({"name": "audit", "stages": [{"id": "probe", "type": "sniffer", "capabilities": ["command.observe"]}]})
    attack = Attack.from_spec(spec)
    controller = MovementController()
    try:
        attack.mark_started()
        (result,) = attack.run_stage_lifecycle(None, SimulationSnapshot(tick=0), (controller,))
        assert result.status == Status.SUCCESS
        attack.mark_active()
        cases = [
            ((A,), (), (0,), (0,)),
            ((A, B), (B,), (0,), (0,)),
            ((A, B), (B,), (0, 1), (0,)),
            ((A, B), (B,), (0, 1), (0,)),
        ]
        for tick, (inputs, outputs, matched, removed) in enumerate(cases, 1):
            attack.history.tick = tick
            start = len(attack.history.events)
            record = prepare_command_recording(
                attack, "probe", owner_id="fixture", inputs=inputs, outputs=outputs, matched_slots=matched, dropped_slots=removed
            )
            assert record is not None
            if tick == 4:
                attack.history.tick += 1
            record([decision(outputs)])
            (event,) = attack.history.events[start:]
            assert (event.kind, event.tick, event.activation, event.stage_id) == ("command_batch", tick, 1, "probe")
            batch = event.command
            assert batch is not None and batch.dropped_slots == (0,)
            assert batch.selected_slot == (1 if tick in (2, 3) else None)
            assert batch.missing_reason == ("scope_changed" if tick == 4 else None)
            assert batch.counts() == CommandCounts(len(inputs), len(matched), 0, int(tick == 3), 0, int(tick == 4))
            print("Tick", tick, "dropped", batch.dropped_slots, "selected", batch.selected_slot, asdict(batch.counts()), batch.missing_reason)
    finally:
        attack.mark_stopped()
