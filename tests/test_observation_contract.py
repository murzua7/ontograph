"""Regression checks for evidence-bearing simulator responses."""
import copy
import json

import pytest

from ontograph.falsify import FalsifyReport, falsify
from ontograph.models import Entity, KnowledgeGraph, Relation


def observation(value=1.0, **changes):
    result = {
        "status": "measured", "probe_ran": True, "value": value,
        "applicable": True, "applicability_basis": "Manufactured test contract",
        "conditions": [], "quantity": "test target flow",
        "units": "target units / source unit", "measure": "directional_derivative",
        "intervention": "increase the source at step zero", "window": [0, 2],
        "tolerance": 0.01, "tolerance_units": "target units / source unit",
        "tolerance_basis": "Declared resolution of this manufactured measurement",
        "timing": {"lag": "Q+1", "kind": "first_response", "basis": "Per-step readings"},
        "provenance": {"evidence": "manufactured fixture", "code": "fixture"},
    }
    result.update(changes)
    return result


class Adapter:
    def __init__(self, result):
        self.result = result
        self.context = None

    def edge_observation(self, source, target, *, context):
        self.context = context
        return copy.deepcopy(self.result)

    def edge_sign(self, source, target):
        value = self.result.get("value") if isinstance(self.result, dict) else None
        return "0" if value == 0 else "+"

    def edge_lag(self, source, target):
        return "unknown"


def check(result, sign="+", lag="unknown", metadata=None, conditions=None):
    kg = KnowledgeGraph()
    for name in ("source", "target"):
        kg.add_entity(Entity(name=name, entity_type="mechanism"))
    kg.add_relation(Relation(source="source", target="target", relation_type="causes",
                             edge_class="mechanism", sign=sign, lag=lag,
                             metadata=metadata or {}, conditional_on=conditions or []))
    adapter = Adapter(result)
    report = falsify(kg, adapter)
    entries = report.confirmed + report.flipped + report.unknown
    assert len(entries) == 1
    return report, entries[0], adapter


@pytest.mark.parametrize("sign,value,outcome", [
    ("+", 1, "agrees"), ("-", -1, "agrees"), ("+", -1, "flipped"),
    ("-", 1, "flipped"), ("+", 0, "no_response"), ("-", 0.001, "no_response"),
    ("0", 0, "agrees"), ("0", -0.001, "agrees"), ("0", 1, "flipped"),
])
def test_sign_and_explicit_null_contract(sign, value, outcome):
    report, entry, _ = check(observation(value), sign=sign)
    assert entry["outcome"] == outcome
    assert bool(report.confirmed) == (outcome == "agrees")
    assert bool(report.flipped) == (outcome == "flipped")


@pytest.mark.parametrize("changes,reason", [
    ({"value": None}, "missing_value"),
    ({"value": float("nan")}, "nonfinite"),
    ({"value": float("inf")}, "nonfinite"),
    ({"probe_ran": False}, "not_run"),
    ({"status": "unsupported", "reason": "ambiguous_quantity"}, "ambiguous_quantity"),
    ({"status": "failed", "reason": "probe_failed"}, "probe_failed"),
    ({"applicable": False}, "inapplicable"),
    ({"tolerance": -1}, "invalid_tolerance"),
    ({"tolerance": float("inf")}, "invalid_tolerance"),
    ({"tolerance_basis": ""}, "missing_tolerance_basis"),
    ({"tolerance_units": "other units"}, "tolerance_units_mismatch"),
    ({"window": []}, "missing_measurement_scope"),
])
def test_unavailable_observation_never_confirms_or_contradicts(changes, reason):
    report, entry, _ = check(observation(**changes))
    assert not report.confirmed and not report.flipped
    assert entry["outcome"] == "unknown"
    assert entry["reason"] == reason
    json.loads(report.to_json(), parse_constant=lambda x: pytest.fail(x))


def test_condition_context_is_preserved_and_must_match():
    report, entry, adapter = check(observation(), conditions=["credit constrained"])
    assert entry["reason"] == "condition_mismatch"
    assert not report.confirmed
    assert adapter.context["conditional_on"] == ["credit constrained"]


@pytest.mark.parametrize("sign", ["±", "unknown", "invalid"])
def test_unresolved_prediction_is_not_agreement(sign):
    report, entry, _ = check(observation(), sign=sign)
    assert not report.confirmed and not report.flipped
    assert entry["reason"] == "unresolved_prediction"


def test_unavailable_timing_cannot_confirm_timing_prediction():
    report, entry, _ = check(observation(timing=None), lag="Q+1",
                             metadata={"simulator": {"timing_kind": "first_response"}})
    assert not report.confirmed
    assert entry["sign_status"] == "agrees"
    assert entry["timing_status"] == "unknown"


def test_timing_contradiction_is_separate_from_sign():
    report, entry, _ = check(observation(), lag="Q+2",
                             metadata={"simulator": {"timing_kind": "first_response"}})
    assert report.flipped and entry["sign_status"] == "agrees"
    assert entry["timing_status"] == "flipped"


def test_cumulative_horizon_is_not_a_first_response_lag():
    report, entry, _ = check(observation(timing={"lag": "Q+1", "kind": "cumulative", "basis": "sum"}),
                             lag="Q+1", metadata={"simulator": {"timing_kind": "first_response"}})
    assert not report.confirmed and not report.flipped
    assert entry["reason"] == "timing_kind_mismatch"


def test_valid_timing_and_schema_roundtrip():
    report, entry, _ = check(observation(), lag="Q+1",
                             metadata={"simulator": {"timing_kind": "first_response"}})
    assert report.confirmed and entry["timing_status"] == "agrees"
    loaded = FalsifyReport.from_json(report.to_json())
    assert loaded.confirmed == report.confirmed
    assert loaded.schema_version == 2
    assert loaded.outcome_counts == {"agrees": 1, "flipped": 0, "no_response": 0, "unknown": 0}


@pytest.mark.parametrize("lag", ["banana", "Q+-1", "Q+0", "Q+1.5"])
def test_invalid_timing_notation_cannot_confirm(lag):
    report, entry, _ = check(observation(timing={"lag": lag, "kind": "first_response", "basis": "fixture"}),
                             lag=lag, metadata={"simulator": {"timing_kind": "first_response"}})
    assert not report.confirmed
    assert entry["reason"] == "invalid_timing"


def test_legacy_report_preserves_buckets_without_upgrading_provenance():
    original = {"confirmed": [{"source": "old"}], "total": 1, "examined": 1}
    loaded = FalsifyReport.from_json(json.dumps(original))
    assert loaded.confirmed == original["confirmed"]
    assert loaded.schema_version == 1
    assert loaded.provenance == "legacy_unverified"
