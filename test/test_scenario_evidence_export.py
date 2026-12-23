"""Integration tests for automatic scenario evidence export."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from test.test_scenario_finalize import _scenario
from test.test_controller_decisions import controls_fixture as controls_fixture
from test.test_aggregation_integration import recording_fixture as recording_fixture

from test.test_evidence_report import (
    make_subject,
    OBSERVED,
    ACCEPTED,
)


def test_finalize_automatically_exports_evidence(
    recording,
    tmp_path,
):
    history, record = recording

    record(10)

    subject = make_subject(
        history,
        (OBSERVED, ACCEPTED),
    )

    subject.attack_name = subject.spec.name
    subject.mark_stopped = Mock()

    scenario = _scenario()
    scenario.attacks = [subject]

    evaluation = Mock()
    evaluation.eval_save_path = str(tmp_path)

    scenario.eval_manager = evaluation

    existing_report = tmp_path / "report.json"

    existing_report.write_text(
        '{"original": true}',
        encoding="utf-8",
    )

    scenario.finalize(SimpleNamespace(record=False))

    evaluation.evaluate.assert_called_once()
    subject.mark_stopped.assert_called_once()
    scenario.scenario_manager.close.assert_called_once()

    print("Existing finalization completed successfully")

    evidence_dir = tmp_path / "attack_evidence"

    files = list(evidence_dir.glob("*.json"))

    print("Automatically exported evidence files:", len(files))

    assert len(files) == 1, "Automatic evidence export is missing."

    data = json.loads(files[0].read_text(encoding="utf-8"))

    assert data["attack_name"] == "integration_test"
    assert data["activation_count"] == 1
    assert data["activations"][0]["verdict"] == "met"

    assert json.loads(existing_report.read_text(encoding="utf-8")) == {"original": True}


def test_finalize_without_attacks(tmp_path):
    scenario = _scenario()
    scenario.attacks = []

    evaluation = Mock()
    evaluation.eval_save_path = str(tmp_path)

    scenario.eval_manager = evaluation

    scenario.finalize(SimpleNamespace(record=False))

    evaluation.evaluate.assert_called_once()
    scenario.scenario_manager.close.assert_called_once()

    assert not (tmp_path / "attack_evidence").exists()
