"""Integration tests for structured JSON evidence export."""

import json

import pytest

from test.test_controller_decisions import controls_fixture as controls_fixture
from test.test_aggregation_integration import recording_fixture as recording_fixture
from test.test_evidence_report import (
    ACCEPTED,
    OBSERVED,
    make_subject,
)

from opencda.core.attack.adversary_framework.evidence_export import (
    SCHEMA_VERSION,
    evidence_json,
    export_evidence,
)


def test_export_structure(recording):
    history, record = recording

    record(10)

    subject = make_subject(
        history,
        (OBSERVED, ACCEPTED),
    )

    data = json.loads(evidence_json(subject))

    assert data["schema_version"] == SCHEMA_VERSION
    assert data["attack_name"] == "integration_test"
    assert data["lifecycle_status_at_export"] == "success"
    assert data["activation_count"] == 1
    assert data["event_count"] == len(history.events)

    report = data["activations"][0]

    assert report["verdict"] == "met"
    assert report["condition_counts"]["total"] == 2
    assert report["condition_counts"]["satisfied"] == 2
    assert report["stage_counts"]["observer"]["accepted"] == 1


def test_tick_preservation(recording):
    history, record = recording

    record(10)
    record(11)
    record(12)

    subject = make_subject(history, (OBSERVED,))

    data = json.loads(evidence_json(subject))

    ticks = [event["tick"] for event in data["events"] if event["kind"] == "command_batch"]

    assert ticks == [10, 11, 12]


def test_missing_evidence_export(recording):
    history, record = recording

    record(10, missing=True)

    subject = make_subject(history, (ACCEPTED,))

    data = json.loads(evidence_json(subject))

    report = data["activations"][0]

    assert report["verdict"] == "inconclusive"
    assert report["conditions"][0]["actual"] is None

    assert report["conditions"][0]["reason"] == "incomplete_receiver_evidence"


def test_multiple_activation_export(recording):
    history, record = recording

    record(10)
    record(11)

    history.start_activation()

    record(20)

    subject = make_subject(history, (OBSERVED,))

    data = json.loads(evidence_json(subject))

    assert data["activation_count"] == 2

    first, second = data["activations"]

    assert first["activation"] == 1
    assert second["activation"] == 2

    assert first["stage_counts"]["observer"]["observed"] == 2
    assert second["stage_counts"]["observer"]["observed"] == 1


def test_unconfigured_export(recording):
    history, record = recording

    record(10)

    subject = make_subject(history, ())

    data = json.loads(evidence_json(subject))

    report = data["activations"][0]

    assert report["verdict"] == "not_configured"
    assert report["condition_counts"]["total"] == 0


def test_deterministic_export(recording):
    history, record = recording

    record(10)

    subject = make_subject(history, (OBSERVED,))

    original_events = history.events
    original_status = subject.status

    first = evidence_json(subject)
    second = evidence_json(subject)

    assert first == second
    assert history.events == original_events
    assert subject.status == original_status


def test_file_export(recording, tmp_path):
    history, record = recording

    record(10)

    subject = make_subject(
        history,
        (OBSERVED, ACCEPTED),
    )

    destination = tmp_path / "example_evidence.json"

    result = export_evidence(subject, destination)

    assert result == destination
    assert destination.exists()

    data = json.loads(destination.read_text(encoding="utf-8"))

    assert data["schema_version"] == SCHEMA_VERSION
    assert data["activations"][0]["verdict"] == "met"


def test_existing_evidence_is_preserved(recording, tmp_path):
    history, record = recording

    record(10)

    subject = make_subject(history, (OBSERVED,))

    destination = tmp_path / "existing.json"

    destination.write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError):
        export_evidence(subject, destination)

    assert destination.read_text(encoding="utf-8") == "original"
