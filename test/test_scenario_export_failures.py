"""Fault tolerance tests for automatic evidence reporting."""

import json
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from test.test_scenario_finalize import _scenario
from test.test_evidence_report import make_subject

from opencda.core.attack.adversary_framework.history import (
    ExecutionHistory,
)
from opencda.core.attack.adversary_framework.evidence_export import (
    export_evidence,
)
from opencda.core.attack.adversary_framework.models.attack_runtime import (
    RuntimeStatus,
)


EXPORT_FUNCTION = "opencda.scenario_testing.scenario.export_evidence"


def make_recording(name):
    history = ExecutionHistory(name)
    history.start_activation()
    history.tick = 10

    subject = make_subject(history, ())
    subject.attack_name = name
    subject.spec.name = name

    def stop():
        subject.status = RuntimeStatus.STOPPED

    subject.mark_stopped = Mock(side_effect=stop)

    return subject


def make_scenario(tmp_path, names):
    scenario = _scenario()

    scenario.eval_manager = Mock()
    scenario.eval_manager.eval_save_path = str(tmp_path)

    scenario.attacks = [make_recording(name) for name in names]

    return scenario


def test_multiple_evidence_files(tmp_path):
    scenario = make_scenario(
        tmp_path,
        ["first", "second", "third"],
    )

    scenario.finalize(SimpleNamespace(record=False))

    directory = tmp_path / "attack_evidence"

    files = sorted(directory.glob("*.json"))

    assert len(files) == 3

    assert [path.name for path in files] == [
        "evidence_001.json",
        "evidence_002.json",
        "evidence_003.json",
    ]

    documents = [json.loads(path.read_text(encoding="utf-8")) for path in files]

    assert [document["attack_name"] for document in documents] == ["first", "second", "third"]

    for document in documents:
        assert document["lifecycle_status_at_export"] == "stopped"


def test_existing_evidence_preserved(tmp_path):
    scenario = make_scenario(
        tmp_path,
        ["first", "second"],
    )

    directory = tmp_path / "attack_evidence"
    directory.mkdir()

    existing = directory / "evidence_001.json"
    existing.write_text("original", encoding="utf-8")

    scenario.finalize(SimpleNamespace(record=False))

    assert existing.read_text(encoding="utf-8") == "original"
    assert (directory / "evidence_002.json").exists()

    scenario.scenario_manager.close.assert_called_once_with()


def test_failed_export_does_not_block_next_file(tmp_path):
    scenario = make_scenario(
        tmp_path,
        ["first", "second"],
    )

    def export_with_failure(subject, destination):
        if subject.attack_name == "first":
            raise PermissionError("Simulated permission failure")

        return export_evidence(subject, destination)

    with patch(
        EXPORT_FUNCTION,
        side_effect=export_with_failure,
    ) as writer:
        scenario.finalize(SimpleNamespace(record=False))

    assert writer.call_count == 2

    directory = tmp_path / "attack_evidence"

    assert not (directory / "evidence_001.json").exists()
    assert (directory / "evidence_002.json").exists()

    scenario.scenario_manager.close.assert_called_once_with()


@pytest.mark.parametrize(
    "fail_evaluation,fail_cleanup,fail_export",
    list(product([False, True], repeat=3)),
)
def test_exception_priority(
    tmp_path,
    fail_evaluation,
    fail_cleanup,
    fail_export,
):
    scenario = make_scenario(tmp_path, ["observer"])

    manager = scenario.scenario_manager
    evaluation = scenario.eval_manager
    subject = scenario.attacks[0]

    evaluation_error = RuntimeError("evaluation failed")
    cleanup_error = RuntimeError("cleanup failed")

    if fail_evaluation:
        evaluation.evaluate.side_effect = evaluation_error

    if fail_cleanup:
        manager.close.side_effect = cleanup_error

    with patch(
        EXPORT_FUNCTION,
        wraps=export_evidence,
    ) as writer:
        if fail_export:
            writer.side_effect = PermissionError("export failed")

        if fail_evaluation or fail_cleanup:
            with pytest.raises(RuntimeError) as captured:
                scenario.finalize(SimpleNamespace(record=False))

            expected = evaluation_error if fail_evaluation else cleanup_error

            assert captured.value is expected

        else:
            scenario.finalize(SimpleNamespace(record=False))

        writer.assert_called_once()

    manager.close.assert_called_once_with()
    subject.mark_stopped.assert_called_once_with()

    evidence = tmp_path / "attack_evidence" / "evidence.json"

    assert evidence.exists() == (not fail_export)


@pytest.mark.parametrize(
    "problem",
    ["missing_manager", "invalid_path"],
)
def test_invalid_export_configuration(tmp_path, problem):
    scenario = make_scenario(tmp_path, ["observer"])

    if problem == "missing_manager":
        scenario.eval_manager = None
    else:
        scenario.eval_manager.eval_save_path = object()

    with patch(EXPORT_FUNCTION) as writer:
        scenario.finalize(SimpleNamespace(record=False))

    writer.assert_not_called()

    scenario.scenario_manager.close.assert_called_once_with()

    assert not (tmp_path / "attack_evidence").exists()
