"""Compare scoped simulator observations with reviewed graph predictions.

The outcome vocabulary follows the existing simulator harvest: agrees, flipped,
no_response, unknown. Legacy buckets remain readable. Agreement is conditional
on the declared measurement and tolerance, never statistical significance.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

from .models import KnowledgeGraph


class SimulatorAdapter(Protocol):
    """Return measurement evidence for this particular prediction context.

    A measured observation declares probe_ran, value, quantity, units, measure,
    intervention, window, applicable, applicability_basis, conditions, tolerance,
    tolerance_units, tolerance_basis and provenance. Optional timing declares a
    measured lag, its kind and basis. Missing support returns a status and reason.
    Legacy sign/lag-only adapters are callable but cannot certify observations.
    """

    def edge_observation(self, source: str, target: str, *, context: dict) -> dict:
        """Return evidence, including unavailable reasons, without inventing values."""


@dataclass
class FalsifyReport:
    confirmed: list[dict[str, Any]] = field(default_factory=list)
    flipped: list[dict[str, Any]] = field(default_factory=list)
    unknown: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0
    examined: int = 0
    schema_version: int = 2
    provenance: str = "observation_contract"

    @property
    def outcome_counts(self) -> dict[str, int]:
        entries = self.confirmed + self.flipped + self.unknown
        if self.schema_version == 1:
            return {"legacy_unverified": len(entries)}
        counts = dict.fromkeys(("agrees", "flipped", "no_response", "unknown"), 0)
        for entry in entries:
            outcome = entry.get("outcome")
            counts[outcome if outcome in counts else "unknown"] += 1
        return counts

    @property
    def reason_counts(self) -> dict[str, int]:
        if self.schema_version == 1:
            return {"legacy_unverified": len(self.confirmed + self.flipped + self.unknown)}
        return dict(Counter(str(e["reason"]) for e in self.confirmed + self.flipped + self.unknown
                            if e.get("reason")))

    def to_json(self) -> str:
        return json.dumps({**vars(self), "outcome_counts": self.outcome_counts,
                           "reason_counts": self.reason_counts},
                          indent=2, allow_nan=False)

    @classmethod
    def from_json(cls, payload: str | dict) -> FalsifyReport:
        raw = json.loads(payload) if isinstance(payload, str) else payload
        if not isinstance(raw, dict):
            raise ValueError("Falsification report must be an object")
        version = raw.get("schema_version", 1)
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported falsification report version")
        buckets = {key: raw.get(key, []) for key in ("confirmed", "flipped", "unknown")}
        if any(not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows)
               for rows in buckets.values()):
            raise ValueError("Report buckets must contain objects")
        return cls(**buckets, total=int(raw.get("total", 0)),
                   examined=int(raw.get("examined", 0)), schema_version=version,
                   provenance=("legacy_unverified" if version == 1
                               else raw.get("provenance", "observation_contract")))


def _json_evidence(value):
    """Retain unavailable evidence in strict JSON, with the verdict's reason."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_evidence(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_evidence(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"unsupported_type": type(value).__name__}


def _read_observation(adapter, rel):
    method = getattr(adapter, "edge_observation", None)
    if not callable(method):
        return {"status": "unknown", "reason": "legacy_unverified", "probe_ran": None}
    try:
        return method(rel.source, rel.target, context={
            "sign": rel.sign, "lag": rel.lag, "metadata": rel.metadata,
            "conditional_on": list(rel.conditional_on),
        })
    except Exception as exc:
        # The adapter is an external execution boundary. Preserve failure explicitly.
        return {"status": "failed", "reason": "probe_failed",
                "error_type": type(exc).__name__, "probe_ran": None}


def _observation_problem(obs, rel) -> str | None:
    if not isinstance(obs, dict):
        return "missing_observation" if obs is None else "malformed_observation"
    if obs.get("status") != "measured":
        return str(obs.get("reason") or obs.get("status") or "missing_observation")
    if obs.get("probe_ran") is not True:
        return "not_run"
    if obs.get("value") is None:
        return "missing_value"
    if type(obs["value"]) not in (int, float):
        return "invalid_value"
    if not math.isfinite(obs["value"]):
        return "nonfinite"
    if obs.get("applicable") is not True:
        return "inapplicable"
    if not obs.get("applicability_basis"):
        return "unreviewed_applicability"
    if obs.get("conditions") != list(rel.conditional_on):
        return "condition_mismatch"
    tol = obs.get("tolerance")
    if type(tol) not in (int, float) or not math.isfinite(tol) or tol < 0:
        return "invalid_tolerance"
    if not obs.get("tolerance_basis"):
        return "missing_tolerance_basis"
    if obs.get("tolerance_units") != obs.get("units"):
        return "tolerance_units_mismatch"
    if any(not isinstance(obs.get(k), str) or not obs[k].strip()
           for k in ("quantity", "units", "measure", "intervention")):
        return "missing_measurement_scope"
    window = obs.get("window")
    if (not isinstance(window, list) or len(window) != 2
            or any(type(v) is not int for v in window) or not 0 <= window[0] < window[1]):
        return "missing_measurement_scope"
    if not isinstance(obs.get("provenance"), dict) or not obs["provenance"].get("evidence"):
        return "missing_provenance"
    return None


def _timing_status(obs, rel):
    if rel.lag in (None, "", "unknown"):
        return "not_requested", None
    timing = obs.get("timing")
    if not isinstance(timing, dict) or timing.get("lag") in (None, "", "unknown"):
        return "unknown", "unknown_timing"
    contract = rel.metadata.get("simulator", {})
    kind = contract.get("timing_kind") if isinstance(contract, dict) else None
    if kind not in ("first_response", "within_step", "across_step"):
        return "unknown", "unspecified_timing_kind"
    if timing.get("kind") != kind:
        return "unknown", "timing_kind_mismatch"
    if not timing.get("basis"):
        return "unknown", "unverified_timing"
    if kind == "first_response":
        valid = all(isinstance(lag, str) and re.fullmatch(r"Q\+[1-9][0-9]*", lag)
                    for lag in (rel.lag, timing["lag"]))
    else:
        valid = rel.lag in ("within_step", "across_step") and timing["lag"] in ("within_step", "across_step")
    if not valid:
        return "unknown", "invalid_timing"
    return ("agrees", None) if timing["lag"] == rel.lag else ("flipped", "timing_mismatch")


def assess_observation(rel, obs):
    """Reassess evidence against a current relation, including after report loading."""
    entry = {
        "source": rel.source, "target": rel.target, "relation_type": rel.relation_type,
        "edge_class": rel.edge_class, "kg_sign": rel.sign, "kg_lag": rel.lag,
        "conditional_on": list(rel.conditional_on), "sim_sign": "unknown", "sim_lag": "unknown",
        "prediction_metadata": _json_evidence(rel.metadata),
        "prediction_passages": [p.passage for p in rel.provenance],
        "sign_status": "unknown", "timing_status": "unknown", "outcome": "unknown",
        "reason": None, "observation": _json_evidence(obs),
    }
    problem = _observation_problem(obs, rel)
    if problem:
        entry["reason"] = problem
        return entry
    if rel.sign not in ("+", "-", "0"):
        entry["reason"] = "unresolved_prediction"
        return entry
    value, tol = obs["value"], obs["tolerance"]
    # Retain the harvest's strict threshold boundary, with an explicit exact-zero case.
    sign = "0" if value == 0 or abs(value) < tol else ("+" if value > 0 else "-")
    entry["sim_sign"] = sign
    timing_status, timing_reason = _timing_status(obs, rel)
    entry["timing_status"] = timing_status
    if isinstance(obs.get("timing"), dict):
        entry["sim_lag"] = obs["timing"].get("lag") or "unknown"
    if sign == "0" and rel.sign != "0":
        entry.update(sign_status="no_response", outcome="no_response", reason="below_resolution")
    elif sign != rel.sign:
        entry.update(sign_status="flipped", outcome="flipped", reason="sign_mismatch")
    else:
        entry["sign_status"] = "agrees"
        entry["outcome"] = "agrees" if timing_status == "not_requested" else timing_status
        entry["reason"] = timing_reason
    return entry


def falsify(kg: KnowledgeGraph, adapter: SimulatorAdapter, *, subset: str = "mechanism") -> FalsifyReport:
    """Judge only scoped observations; unavailable evidence is never confirmation.

    The historical bucket names survive for readers. New outcome/reason fields
    distinguish no response from unavailable evidence and measured contradictions.
    No previous report or graph is modified by this operation.
    """
    if subset not in {"mechanism", "all"}:
        raise ValueError(f"subset must be 'mechanism' or 'all'; got {subset!r}")
    report = FalsifyReport(total=len(kg.relations))
    for rel in kg.relations:
        if subset == "mechanism" and rel.edge_class != "mechanism":
            continue
        report.examined += 1
        entry = assess_observation(rel, _read_observation(adapter, rel))
        bucket = {"agrees": report.confirmed, "flipped": report.flipped}.get(entry["outcome"], report.unknown)
        bucket.append(entry)
    return report
