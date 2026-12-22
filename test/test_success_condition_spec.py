"""Configuration validation tests for Issue #213."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from opencda.core.attack.adversary_framework.models.attack_spec import (
    AttackSpec,
)
from opencda.core.attack.adversary_framework.models.success_condition import (
    SuccessConditionSpec,
    parse_success_conditions,
)


def valid_condition():
    return {
        "stage_id": "observer",
        "metric": "accepted",
        "verb": "gte",
        "value": 1,
    }


def valid_stage():
    return {
        "id": "observer",
        "type": "sniffer",
        "capabilities": ["command.observe"],
    }


def test_legacy_configuration():
    spec = AttackSpec.from_dict({"name": "legacy"})

    assert spec.success_conditions == ()


def test_empty_conditions():
    assert parse_success_conditions([]) == ()


def test_valid_condition():
    condition = SuccessConditionSpec.from_dict(valid_condition())

    assert condition.stage_id == "observer"
    assert condition.metric == "accepted"
    assert condition.verb == "gte"
    assert condition.value == 1


def test_multiple_conditions_preserve_order():
    first = valid_condition()
    second = valid_condition()
    second["metric"] = "observed"

    conditions = parse_success_conditions([first, second])

    assert len(conditions) == 2
    assert conditions[0].metric == "accepted"
    assert conditions[1].metric == "observed"


def test_condition_is_immutable():
    condition = SuccessConditionSpec.from_dict(valid_condition())

    with pytest.raises(FrozenInstanceError):
        setattr(condition, "value", 100)


def test_configuration_is_independent_of_input():
    raw = valid_condition()
    condition = SuccessConditionSpec.from_dict(raw)

    raw["value"] = 999

    assert condition.value == 1


@pytest.mark.parametrize(
    "metric",
    [
        "observed",
        "matched",
        "modified",
        "accepted",
        "accepted_modified",
    ],
)
def test_supported_metrics(metric):
    raw = valid_condition()
    raw["metric"] = metric

    assert SuccessConditionSpec.from_dict(raw).metric == metric


@pytest.mark.parametrize(
    "verb",
    ["eq", "gt", "gte", "lt", "lte"],
)
def test_supported_comparisons(verb):
    raw = valid_condition()
    raw["verb"] = verb

    assert SuccessConditionSpec.from_dict(raw).verb == verb


@pytest.mark.parametrize(
    "field,value",
    [
        ("stage_id", ""),
        ("stage_id", "   "),
        ("stage_id", None),
        ("metric", "unknown_metric"),
        ("verb", "invalid_operator"),
        ("value", -1),
        ("value", True),
        ("value", False),
        ("value", 1.5),
        ("value", "10"),
        ("value", None),
    ],
)
def test_invalid_condition_values(field, value):
    raw = valid_condition()
    raw[field] = value

    with pytest.raises(ValueError):
        SuccessConditionSpec.from_dict(raw)


def test_zero_threshold_is_valid():
    raw = valid_condition()
    raw["value"] = 0

    assert SuccessConditionSpec.from_dict(raw).value == 0


def test_missing_required_field():
    raw = valid_condition()
    del raw["metric"]

    with pytest.raises(ValueError):
        SuccessConditionSpec.from_dict(raw)


def test_unknown_configuration_field():
    raw = valid_condition()
    raw["unexpected"] = True

    with pytest.raises(ValueError):
        SuccessConditionSpec.from_dict(raw)


@pytest.mark.parametrize(
    "raw",
    [None, True, 42, "invalid", {}, [None]],
)
def test_invalid_condition_containers(raw):
    with pytest.raises(ValueError):
        parse_success_conditions(raw)


def test_condition_references_existing_stage():
    spec = AttackSpec.from_dict(
        {
            "name": "receiver_evidence",
            "stages": [valid_stage()],
            "success_conditions": [valid_condition()],
        }
    )

    assert len(spec.success_conditions) == 1
    assert spec.success_conditions[0].stage_id == "observer"


def test_missing_stage_reference():
    with pytest.raises(ValueError, match="exactly one"):
        AttackSpec.from_dict(
            {
                "name": "missing_stage",
                "stages": [],
                "success_conditions": [valid_condition()],
            }
        )


def test_duplicate_stage_reference():
    with pytest.raises(ValueError, match="exactly one"):
        AttackSpec.from_dict(
            {
                "name": "ambiguous_stage",
                "stages": [valid_stage(), valid_stage()],
                "success_conditions": [valid_condition()],
            }
        )


def test_existing_yaml_configurations_remain_compatible():
    root = Path(__file__).resolve().parents[1]

    directory = root / "opencda/core/attack/adversary_framework/attacks"

    checked = 0

    for path in sorted(directory.glob("*/config.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))["attack"]

        if "success_conditions" in data:
            continue

        spec = AttackSpec.from_dict(data)

        assert spec.success_conditions == (), str(path)

        checked += 1

    print(f"Existing configurations checked: {checked}")

    assert checked > 0
