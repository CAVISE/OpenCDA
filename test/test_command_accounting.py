"""Message accounting validation for Issue #213."""

from dataclasses import replace

import pytest

from test.test_controller_decisions import capture_decisions
from test.test_controller_decisions import controls_fixture as controls_fixture

from opencda.core.attack.adversary_framework.command_accounting import (
    CommandCounts,
    measure_commands,
)


@pytest.mark.parametrize("reverse", [False, True])
def test_accounting_selection_order(controls, reverse):
    owner, controller, default, aim = controls

    revised = replace(
        aim,
        payload=replace(
            aim.payload,
            target_speed=12.0,
        ),
    )

    inputs = (aim, default) if reverse else (default, aim)

    outputs = (revised, default) if reverse else (default, revised)

    with capture_decisions(controller) as receipts:
        controller.process(outputs)

    batch = measure_commands(
        owner_id=owner.id,
        inputs=inputs,
        outputs=outputs,
        matched_slots=(0 if reverse else 1,),
        receipts=receipts,
    )

    counts = batch.counts()

    assert counts.observed == 2
    assert counts.matched == 1
    assert counts.modified == 1
    assert counts.accepted == int(not reverse)
    assert counts.accepted_modified == int(not reverse)
    assert counts.unknown_acceptance == 0


def test_unchanged_message(controls):
    owner, controller, _, aim = controls

    with capture_decisions(controller) as receipts:
        controller.process((aim,))

    batch = measure_commands(
        owner_id=owner.id,
        inputs=(aim,),
        outputs=(aim,),
        matched_slots=(0,),
        receipts=receipts,
    )

    assert batch.counts() == CommandCounts(
        observed=1,
        matched=1,
        modified=0,
        accepted=1,
        accepted_modified=0,
        unknown_acceptance=0,
    )


def test_empty_batch(controls):
    owner, controller, _, _ = controls

    with capture_decisions(controller) as receipts:
        controller.process(())

    batch = measure_commands(
        owner_id=owner.id,
        inputs=(),
        outputs=(),
        matched_slots=(),
        receipts=receipts,
    )

    assert batch.counts() == CommandCounts(0, 0, 0, 0, 0, 0)
    assert batch.outcome == "empty"


def test_missing_receiver_evidence(controls):
    owner, _, _, aim = controls

    batch = measure_commands(
        owner_id=owner.id,
        inputs=(aim,),
        outputs=(aim,),
        matched_slots=(0,),
        receipts=[],
    )

    assert batch.counts().unknown_acceptance == 1
    assert batch.counts().accepted == 0
    assert batch.missing_reason == "missing_decision"


def test_duplicate_matches_count_once(controls):
    owner, controller, _, aim = controls

    with capture_decisions(controller) as receipts:
        controller.process((aim,))

    batch = measure_commands(
        owner_id=owner.id,
        inputs=(aim,),
        outputs=(aim,),
        matched_slots=(0, 0, 0),
        receipts=receipts,
    )

    assert batch.counts().matched == 1
    assert batch.counts().accepted == 1


def test_invalid_match_slot(controls):
    owner, _, _, aim = controls

    with pytest.raises(ValueError, match="Invalid matched"):
        measure_commands(
            owner_id=owner.id,
            inputs=(aim,),
            outputs=(aim,),
            matched_slots=(5,),
            receipts=[],
        )


def test_unpaired_outputs(controls):
    owner, _, _, aim = controls

    with pytest.raises(ValueError, match="one output"):
        measure_commands(
            owner_id=owner.id,
            inputs=(aim,),
            outputs=(),
            matched_slots=(0,),
            receipts=[],
        )
