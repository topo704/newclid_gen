"""Deduplicated persistence for compute-candidate evidence.

Compute planning deliberately keeps rich event objects in memory: they carry
the formula application, DDAR proof bundle, and replay boundary needed by the
teaching renderer.  Persisting the same event under ``action_events``,
``explanation_events`` and every state-tree step, for every candidate, makes a
single geometry problem unnecessarily large.  This module stores each exact
event/formula once per log directory and replaces repeated occurrences with a
stable reference.  Hydration is lossless and keeps legacy (inline) payloads
working unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


_SCHEMA_VERSION = 1
_REF_KEY = "$evidence_ref"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


class EvidenceCatalog:
    """A run-local, content-addressed store for immutable evidence objects."""

    def __init__(self, *, path: Path, entries: Mapping[str, Any] | None = None) -> None:
        self.path = path
        self.entries: dict[str, Any] = {
            str(key): value for key, value in (entries or {}).items()
        }

    @classmethod
    def load(cls, path: Path) -> "EvidenceCatalog":
        if not path.is_file():
            return cls(path=path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls(path=path)
        entries = payload.get("entries") if isinstance(payload, Mapping) else {}
        return cls(path=path, entries=entries if isinstance(entries, Mapping) else {})

    def reference(self, kind: str, value: Mapping[str, Any]) -> dict[str, str]:
        canonical = _canonical_bytes(value)
        digest = hashlib.sha256(canonical).hexdigest()[:24]
        key = f"{kind}:{digest}"
        self.entries.setdefault(key, copy.deepcopy(dict(value)))
        return {_REF_KEY: key}

    def resolve(self, value: Any) -> Any:
        if not isinstance(value, Mapping) or set(value) != {_REF_KEY}:
            return value
        target = self.entries.get(str(value.get(_REF_KEY) or ""))
        return copy.deepcopy(target) if target is not None else value

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "description": "Content-addressed compute event/formula evidence.",
            "entries": self.entries,
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )


def _compact_event_list(value: Any, catalog: EvidenceCatalog) -> Any:
    if not isinstance(value, list):
        return value
    return [
        catalog.reference("event", item) if isinstance(item, Mapping) else item
        for item in value
    ]


def _hydrate_event_list(value: Any, catalog: EvidenceCatalog) -> Any:
    if not isinstance(value, list):
        return value
    return [catalog.resolve(item) for item in value]


def compact_compute_candidate_payload(
    payload: Mapping[str, Any],
    *,
    catalog: EvidenceCatalog,
    catalog_hint: str,
) -> dict[str, Any]:
    """Return a lossless compact version of ``ComputeCandidate.to_dict()``."""

    result = copy.deepcopy(dict(payload))
    debug = result.get("discovery_debug")
    if not isinstance(debug, Mapping):
        return result
    debug = dict(debug)
    # These two keys describe the persistence encoding, not the candidate's
    # semantic trace.  Removing them makes hydrate(compact(x)) exactly equal
    # to the original in-memory payload.
    debug.pop("evidence_catalog", None)
    debug.pop("evidence_schema_version", None)
    target = debug.get("target_event")
    if isinstance(target, Mapping):
        debug["target_event"] = catalog.reference("event", target)
    for key in ("action_events", "explanation_events"):
        debug[key] = _compact_event_list(debug.get(key), catalog)
    formula = debug.get("core_formula")
    if isinstance(formula, Mapping):
        debug["core_formula"] = catalog.reference("formula", formula)
    certificates = debug.get("base_direct_certificates")
    if isinstance(certificates, list):
        compact_certificates: list[Any] = []
        for certificate in certificates:
            if not isinstance(certificate, Mapping):
                compact_certificates.append(certificate)
                continue
            row = dict(certificate)
            event = row.get("event")
            if isinstance(event, Mapping):
                row["event"] = catalog.reference("event", event)
            teaching_formula = row.get("teaching_formula")
            if isinstance(teaching_formula, Mapping):
                row["teaching_formula"] = catalog.reference("formula", teaching_formula)
            teaching_formula_bundle = row.get("teaching_formula_bundle")
            if isinstance(teaching_formula_bundle, list):
                row["teaching_formula_bundle"] = [
                    catalog.reference("formula", item)
                    if isinstance(item, Mapping)
                    else item
                    for item in teaching_formula_bundle
                ]
            compact_certificates.append(row)
        debug["base_direct_certificates"] = compact_certificates
    plan = debug.get("state_tree_plan")
    if isinstance(plan, Mapping):
        compact_plan = dict(plan)
        compact_steps: list[Any] = []
        for raw_step in plan.get("steps") or ():
            if not isinstance(raw_step, Mapping):
                compact_steps.append(raw_step)
                continue
            step = dict(raw_step)
            for key in ("a_event",):
                event = step.get(key)
                if isinstance(event, Mapping):
                    step[key] = catalog.reference("event", event)
            step["b_events"] = _compact_event_list(step.get("b_events"), catalog)
            formula = step.get("core_formula")
            if isinstance(formula, Mapping):
                step["core_formula"] = catalog.reference("formula", formula)
            compact_steps.append(step)
        compact_plan["steps"] = compact_steps
        # Expanded steps duplicate the same events/formulas and are only a
        # presentation view of ``steps``.  Keep the chain display/actions,
        # but reference the shared evidence in the expanded copy as well.
        compact_expanded: list[Any] = []
        for raw_step in plan.get("expanded_steps") or ():
            if not isinstance(raw_step, Mapping):
                compact_expanded.append(raw_step)
                continue
            step = dict(raw_step)
            event = step.get("a_event")
            if isinstance(event, Mapping):
                step["a_event"] = catalog.reference("event", event)
            step["b_events"] = _compact_event_list(step.get("b_events"), catalog)
            formula = step.get("core_formula")
            if isinstance(formula, Mapping):
                step["core_formula"] = catalog.reference("formula", formula)
            compact_expanded.append(step)
        if compact_expanded:
            compact_plan["expanded_steps"] = compact_expanded
        debug["state_tree_plan"] = compact_plan
    debug["evidence_catalog"] = catalog_hint
    debug["evidence_schema_version"] = _SCHEMA_VERSION
    result["discovery_debug"] = debug
    return result


def hydrate_compute_candidate_payload(
    payload: Mapping[str, Any],
    *,
    catalog: EvidenceCatalog | None,
) -> dict[str, Any]:
    """Resolve compact evidence references; inline legacy payloads pass through."""

    result = copy.deepcopy(dict(payload))
    if catalog is None:
        return result
    debug = result.get("discovery_debug")
    if not isinstance(debug, Mapping):
        return result
    debug = dict(debug)
    debug.pop("evidence_catalog", None)
    debug.pop("evidence_schema_version", None)
    if "target_event" in debug:
        debug["target_event"] = catalog.resolve(debug.get("target_event"))
    for key in ("action_events", "explanation_events"):
        if key in debug:
            debug[key] = _hydrate_event_list(debug.get(key), catalog)
    if "core_formula" in debug:
        debug["core_formula"] = catalog.resolve(debug.get("core_formula"))
    certificates = debug.get("base_direct_certificates")
    if isinstance(certificates, list):
        hydrated_certificates: list[Any] = []
        for certificate in certificates:
            if not isinstance(certificate, Mapping):
                hydrated_certificates.append(certificate)
                continue
            row = dict(certificate)
            if "event" in row:
                row["event"] = catalog.resolve(row.get("event"))
            if "teaching_formula" in row:
                row["teaching_formula"] = catalog.resolve(row.get("teaching_formula"))
            if isinstance(row.get("teaching_formula_bundle"), list):
                row["teaching_formula_bundle"] = [
                    catalog.resolve(item)
                    for item in row["teaching_formula_bundle"]
                ]
            hydrated_certificates.append(row)
        debug["base_direct_certificates"] = hydrated_certificates
    plan = debug.get("state_tree_plan")
    if isinstance(plan, Mapping):
        hydrated_plan = dict(plan)
        for plan_key in ("steps", "expanded_steps"):
            hydrated_steps: list[Any] = []
            for raw_step in plan.get(plan_key) or ():
                if not isinstance(raw_step, Mapping):
                    hydrated_steps.append(raw_step)
                    continue
                step = dict(raw_step)
                if "a_event" in step:
                    step["a_event"] = catalog.resolve(step.get("a_event"))
                if "b_events" in step:
                    step["b_events"] = _hydrate_event_list(step.get("b_events"), catalog)
                if "core_formula" in step:
                    step["core_formula"] = catalog.resolve(step.get("core_formula"))
                hydrated_steps.append(step)
            if hydrated_steps or plan_key in plan:
                hydrated_plan[plan_key] = hydrated_steps
        debug["state_tree_plan"] = hydrated_plan
    result["discovery_debug"] = debug
    return result
