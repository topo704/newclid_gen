"""Branch-isolated prove tree with node-local delta compute discovery."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Callable, Iterable as IterableABC
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from newclid.agent.ddarn import DDARN
from newclid.data_generation.compute_closure import build_angle_formula_pool
from newclid.data_generation.candidate_probe import (
    CandidateProbeResult,
    CandidateStatus,
    ProbeEquationContext,
    enumerate_generation_candidates,
    probe_candidate,
)
from newclid.data_generation.compute_closure import discover_compute_closure_candidates
from newclid.data_generation.compute_delta import (
    build_formula_snapshot,
    candidate_formula_ancestors,
    compute_candidate_key,
    diff_formula_snapshots,
    filter_delta_compute_candidates,
)
from newclid.data_generation.evidence_catalog import (
    EvidenceCatalog,
    compact_compute_candidate_payload,
    hydrate_compute_candidate_payload,
)
from newclid.data_generation.compute_intervention import (
    _canonicalize_candidate,
    _trig_lift_map,
    discover_compute_candidates,
)
from newclid.data_generation.compute_pipeline import (
    _filtered_visual_payload,
    _strip_dsl_comments,
)
from newclid.data_generation.compute_state import build_compute_discovery_state
from newclid.data_generation.compute_replay import (
    DEFAULT_BASE_ROOT,
    DEFAULT_BASE_SCRIPT,
    validate_compute_candidate,
)
from newclid.data_generation.compute_types import split_problem_dsl
from newclid.data_generation.compute_types import (
    ComputeCandidate,
    ComputeGoalSpec,
    ConstantEvent,
)
from newclid.data_generation.compute_symbol_map import symbol_name
from newclid.data_generation.cong_pipeline import (
    DEFAULT_OUTPUT_ROOT,
    _build_solver,
)
from newclid.data_generation.cong_rounds import (
    GEN_B_REASON,
    _collect_derived_a,
    _commit_proved_candidates,
)
from newclid.data_generation.hybrid_types import (
    FormulaSnapshot,
    HybridGenerationResult,
    HybridStateNode,
    ProveTransition,
)
from newclid.data_generation.state_fingerprint import proof_state_fingerprint
from newclid.data_generation.visual_hints import (
    augment_visual_hints_from_problem,
    augment_render_visual_hints_from_problem,
    canonicalize_visual_hints,
    load_visual_hints,
)
from newclid.dependencies.dependency import Dependency
from newclid.dependencies.symbols import Point
from newclid.predicates.angle_bridge import resolve_eqangle_to_angle3_relation
from newclid.predicates.line_relation_alias import get_line_relation_index
from newclid.statement import Statement

try:
    import sympy as _sp
except Exception:  # pragma: no cover
    _sp = None


DEFAULT_HYBRID_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT / "tests" / "hybrid"
STATE_DIR_NAME = "s"
SPECIAL_ACTION_DIR_NAME = "p"
ROOT_NODE_ID = "r"
COMPUTE_EVIDENCE_CATALOG_NAME = "evidence_catalog.json"
FINAL_EVIDENCE_CATALOG_NAME = "final_evidence_catalog.json"


@dataclass(frozen=True)
class _MaterializedState:
    solver: Any
    last_committed: tuple[dict[str, Any], ...]
    last_derived_a: tuple[dict[str, Any], ...]
    ddar_runs: tuple[dict[str, Any], ...]
    state_semantics: str
    initial_ddar_timed_out: bool
    ddar_timeout_count: int


@dataclass(frozen=True)
class _BSetExploration:
    action_group: tuple[tuple[str, ...], ...]
    materialized: _MaterializedState
    derived_a: tuple[dict[str, Any], ...]
    committed: tuple[dict[str, Any], ...]


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    text = json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True)
    # Explorer cleanup may race with persistence of a special-action subtree.
    # Keep retrying long enough for the owner to finish its cleanup cycle.
    for attempt in range(100):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return
        except FileNotFoundError:
            if attempt == 99:
                raise
            time.sleep(0.05)


def _set_run_phase(run_dir: Path, phase: str) -> None:
    """Publish the current phase so the batch watchdog can exclude rendering time."""

    _write_json(
        run_dir / "run_phase.json",
        {
            "phase": phase,
            "updated_at": time.time(),
        },
    )


def _write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    payload = "".join(
        json.dumps(_jsonable(row), ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    )
    for attempt in range(20):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload, encoding="utf-8")
            return
        except FileNotFoundError:
            # Metric/solver cleanup can briefly remove an exploration subtree
            # while the parent process persists a dependency snapshot.
            if attempt == 19:
                raise
            time.sleep(0.05)


def _compact_candidate_rows_for_persistence(
    candidates: Iterable[ComputeCandidate],
    *,
    catalog_path: Path,
    catalog_hint: str,
) -> list[dict[str, Any]]:
    """Serialize candidates with shared event/formula evidence stored once."""

    catalog = EvidenceCatalog.load(catalog_path)
    rows = [
        compact_compute_candidate_payload(
            candidate.to_dict(),
            catalog=catalog,
            catalog_hint=catalog_hint,
        )
        for candidate in candidates
    ]
    catalog.write()
    return rows


def _compact_intervention_payload(
    intervention: Any,
    *,
    catalog_path: Path,
    catalog_hint: str,
) -> dict[str, Any]:
    """Persist the diagnostic intervention without repeating candidate evidence."""

    payload = intervention.to_dict()
    catalog = EvidenceCatalog.load(catalog_path)
    raw_candidates = payload.get("candidates") if isinstance(payload, Mapping) else None
    if isinstance(raw_candidates, list):
        payload["candidates"] = [
            compact_compute_candidate_payload(
                row,
                catalog=catalog,
                catalog_hint=catalog_hint,
            )
            for row in raw_candidates
            if isinstance(row, Mapping)
        ]
    # Keep one complete audit copy of every propagation event in the catalog;
    # branch result rows and base-direct certificates then point to that copy
    # instead of embedding the same DDAR tree again.
    for result_key in ("baseline",):
        result = payload.get(result_key)
        if isinstance(result, Mapping) and isinstance(result.get("events"), list):
            compact_result = dict(result)
            compact_result["events"] = [
                catalog.reference("event", item) if isinstance(item, Mapping) else item
                for item in result["events"]
            ]
            payload[result_key] = compact_result
    branches = payload.get("branches")
    if isinstance(branches, Mapping):
        compact_branches: dict[str, Any] = {}
        for key, result in branches.items():
            if not isinstance(result, Mapping) or not isinstance(result.get("events"), list):
                compact_branches[str(key)] = result
                continue
            compact_result = dict(result)
            compact_result["events"] = [
                catalog.reference("event", item) if isinstance(item, Mapping) else item
                for item in result["events"]
            ]
            compact_branches[str(key)] = compact_result
        payload["branches"] = compact_branches
    certificates = payload.get("base_direct_certificates")
    if isinstance(certificates, list):
        compact_certificates: list[Any] = []
        for raw_certificate in certificates:
            if not isinstance(raw_certificate, Mapping):
                compact_certificates.append(raw_certificate)
                continue
            certificate = dict(raw_certificate)
            event = certificate.get("event")
            if isinstance(event, Mapping):
                certificate["event"] = catalog.reference("event", event)
            compact_certificates.append(certificate)
        payload["base_direct_certificates"] = compact_certificates
    payload["evidence_catalog"] = catalog_hint
    payload["evidence_schema_version"] = 1
    catalog.write()
    return payload


def _hydrate_intervention_payload(
    payload: Mapping[str, Any],
    *,
    intervention_path: Path,
) -> dict[str, Any]:
    """Resolve a compact intervention before downstream final reconstruction."""

    result = dict(payload)
    hint = str(result.get("evidence_catalog") or "")
    catalog_path = intervention_path.parent / (hint or COMPUTE_EVIDENCE_CATALOG_NAME)
    if not catalog_path.is_file():
        return result
    catalog = EvidenceCatalog.load(catalog_path)
    for result_key in ("baseline",):
        branch = result.get(result_key)
        if isinstance(branch, Mapping) and isinstance(branch.get("events"), list):
            hydrated = dict(branch)
            hydrated["events"] = [catalog.resolve(item) for item in branch["events"]]
            result[result_key] = hydrated
    branches = result.get("branches")
    if isinstance(branches, Mapping):
        hydrated_branches: dict[str, Any] = {}
        for key, branch in branches.items():
            if not isinstance(branch, Mapping) or not isinstance(branch.get("events"), list):
                hydrated_branches[str(key)] = branch
                continue
            hydrated = dict(branch)
            hydrated["events"] = [catalog.resolve(item) for item in branch["events"]]
            hydrated_branches[str(key)] = hydrated
        result["branches"] = hydrated_branches
    certificates = result.get("base_direct_certificates")
    if isinstance(certificates, list):
        hydrated_certificates: list[Any] = []
        for raw_certificate in certificates:
            if not isinstance(raw_certificate, Mapping):
                hydrated_certificates.append(raw_certificate)
                continue
            certificate = dict(raw_certificate)
            if "event" in certificate:
                certificate["event"] = catalog.resolve(certificate["event"])
            hydrated_certificates.append(certificate)
        result["base_direct_certificates"] = hydrated_certificates
    return result


def _compact_suppressed_candidate_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    catalog_path: Path,
    catalog_hint: str,
) -> list[dict[str, Any]]:
    """Compact diagnostic rows that nest a rejected candidate payload."""

    catalog = EvidenceCatalog.load(catalog_path)
    compacted: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        candidate = row.get("candidate")
        if isinstance(candidate, Mapping):
            row["candidate"] = compact_compute_candidate_payload(
                candidate,
                catalog=catalog,
                catalog_hint=catalog_hint,
            )
        compacted.append(row)
    catalog.write()
    return compacted


def _hydrate_candidate_row_from_path(
    payload: Mapping[str, Any],
    *,
    candidate_path: Path,
) -> dict[str, Any]:
    """Resolve a persisted candidate's evidence references before reuse."""

    debug = payload.get("discovery_debug")
    hint = (
        str(debug.get("evidence_catalog") or "")
        if isinstance(debug, Mapping)
        else ""
    )
    catalog_path = candidate_path.parent / (hint or COMPUTE_EVIDENCE_CATALOG_NAME)
    catalog = EvidenceCatalog.load(catalog_path) if catalog_path.is_file() else None
    return hydrate_compute_candidate_payload(payload, catalog=catalog)


def _compact_final_dataset_payload(
    payload: Mapping[str, Any],
    *,
    run_dir: Path,
) -> dict[str, Any]:
    """Compact final samples after reasoning/SFT fields have been produced.

    The compacting happens last: all in-process reasoning still sees the full
    trace, while the persisted final dataset remains self-contained through a
    run-level catalog reference.
    """

    result = dict(payload)
    catalog = EvidenceCatalog.load(run_dir / FINAL_EVIDENCE_CATALOG_NAME)
    samples: list[Any] = []
    for raw_sample in payload.get("samples") or ():
        if not isinstance(raw_sample, Mapping):
            samples.append(raw_sample)
            continue
        sample = dict(raw_sample)
        raw_candidate = sample.get("raw_candidate")
        if isinstance(raw_candidate, Mapping):
            sample["raw_candidate"] = compact_compute_candidate_payload(
                raw_candidate,
                catalog=catalog,
                catalog_hint=FINAL_EVIDENCE_CATALOG_NAME,
            )
        context = sample.get("_final_event_context")
        if isinstance(context, Mapping) and isinstance(context.get("events"), list):
            compact_context = dict(context)
            compact_context["events"] = [
                catalog.reference("event", item)
                if isinstance(item, Mapping) else item
                for item in context["events"]
            ]
            sample["_final_event_context"] = compact_context
        samples.append(sample)
    result["samples"] = samples
    result["evidence_catalog"] = FINAL_EVIDENCE_CATALOG_NAME
    result["evidence_schema_version"] = 1
    catalog.write()
    return result


def _append_jsonl(path: Path, row: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(row), ensure_ascii=False, sort_keys=True) + "\n")


def _dependency_trace_row(
    dependency: Dependency,
    *,
    phase: str,
    action_group_index: int | None,
    is_new_statement: bool,
) -> dict[str, Any]:
    """Serialize the concrete DDAR dependency behind one materialized fact."""

    statement = dependency.statement
    return {
        "phase": phase,
        "action_group_index": action_group_index,
        "is_new_statement": is_new_statement,
        "statement": statement.to_str(),
        "statement_repr": repr(statement),
        "predicate": statement.predicate.NAME,
        "reason": dependency.reason,
        "premises": [premise.to_str() for premise in dependency.why],
        "premise_repr": [repr(premise) for premise in dependency.why],
    }


def _write_dependency_trace(
    path: Path,
    proof: Any,
    *,
    phase: str,
    action_group_index: int | None,
    statements: Iterable[Statement] | None = None,
) -> None:
    """Write exact conclusion/premise/reason records for a proof-graph snapshot."""

    path.parent.mkdir(parents=True, exist_ok=True)
    graph = proof.dep_graph.hyper_graph
    selected = statements if statements is not None else graph.keys()
    rows = []
    for statement in selected:
        dependency = graph.get(statement)
        if dependency is None:
            continue
        rows.append(
            _dependency_trace_row(
                dependency,
                phase=phase,
                action_group_index=action_group_index,
                is_new_statement=statements is not None,
            )
        )
    rows.sort(key=lambda row: (row["statement"], row["reason"], row["premises"]))
    try:
        _write_jsonl(path, rows)
    except OSError as exc:
        # Dependency traces are diagnostic artifacts. A solver/precompiler
        # cleanup race must not discard an otherwise valid B-set state.
        fallback = path.parent.parent / "dependency_trace_write_errors.jsonl"
        try:
            _append_jsonl(
                fallback,
                {
                    "path": str(path),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "phase": phase,
                    "action_group_index": action_group_index,
                },
            )
        except OSError:
            pass


_PROBE_PREDICATE_PRIORITY = {
    "perp": 0,
    "cong": 1,
    "angle3_eq": 2,
    "eqratio": 3,
}


def _probe_candidate_priority_key(tokens: Iterable[str]) -> tuple[int, tuple[str, ...]]:
    candidate = tuple(str(token) for token in tokens)
    predicate = candidate[0] if candidate else ""
    return (_PROBE_PREDICATE_PRIORITY.get(predicate, 100), candidate)


def _segment_key(a: Any, b: Any) -> tuple[str, str]:
    left, right = str(a), str(b)
    first, second = sorted((left, right))
    return first, second


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[Any, Any] = {}

    def find(self, item: Any) -> Any:
        if item not in self.parent:
            self.parent[item] = item
            return item
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: Any, right: Any) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        self.parent[max(left_root, right_root)] = min(left_root, right_root)


class _SegmentCongruenceIndex:
    def __init__(self, proof: Any) -> None:
        self.uf = _UnionFind()
        for statement in proof.dep_graph.hyper_graph:
            if getattr(statement.predicate, "NAME", "") != "cong" or len(statement.args) < 4:
                continue
            a, b, c, d = statement.args[:4]
            self.add_cong(a.name, b.name, c.name, d.name)

    def add_cong(self, a: Any, b: Any, c: Any, d: Any) -> None:
        first = _segment_key(a, b)
        second = _segment_key(c, d)
        if first[0] == first[1] or second[0] == second[1]:
            return
        self.uf.union(first, second)

    def segment_class(self, a: Any, b: Any) -> tuple[str, str]:
        return self.uf.find(_segment_key(a, b))

    def eqratio_relation_key(self, tokens: tuple[str, ...]) -> tuple[Any, ...] | None:
        if len(tokens) != 9 or tokens[0] != "eqratio":
            return None
        s1 = self.segment_class(tokens[1], tokens[2])
        s2 = self.segment_class(tokens[3], tokens[4])
        s3 = self.segment_class(tokens[5], tokens[6])
        s4 = self.segment_class(tokens[7], tokens[8])

        # Ratios that collapse to a segment congruence should be handled by the
        # higher-priority cong probe rather than by a more expensive eqratio probe.
        if s1 == s2 or s3 == s4 or s1 == s3 or s2 == s4:
            return None
        left = (s1, s2)
        right = (s3, s4)
        variants = (
            (left, right),
            (right, left),
            ((left[1], left[0]), (right[1], right[0])),
            ((right[1], right[0]), (left[1], left[0])),
        )
        return min(variants)


class _AngleAliasIndex:
    def __init__(self, proof: Any) -> None:
        self.proof = proof
        self.same_ray = _UnionFind()
        self.equal_angles = _UnionFind()
        self._seed_from_known_topology()
        self._seed_from_known_angle_equalities()

    def _ray_item(self, endpoint: Any, vertex: Any) -> tuple[str, str]:
        return (str(vertex), str(endpoint))

    def _same_ray_union(self, a: Any, o: Any, b: Any) -> None:
        if getattr(a, "name", None) is None or getattr(o, "name", None) is None or getattr(b, "name", None) is None:
            return
        self.same_ray.union(self._ray_item(a.name, o.name), self._ray_item(b.name, o.name))

    def _seed_from_known_topology(self) -> None:
        for statement in self.proof.dep_graph.hyper_graph:
            name = getattr(statement.predicate, "NAME", "")
            if len(statement.args) < 3:
                continue
            a, b, c = statement.args[:3]
            if name == "same_ray":
                self._same_ray_union(a, b, c)
            elif name == "between":
                self._same_ray_union(b, a, c)
                self._same_ray_union(a, c, b)
            elif name == "coll":
                for x, o, y in ((a, b, c), (b, a, c), (a, c, b)):
                    try:
                        dot = (x.num - o.num).dot(y.num - o.num)
                    except Exception:
                        continue
                    if dot > 0:
                        self._same_ray_union(x, o, y)

    def _seed_from_known_angle_equalities(self) -> None:
        for statement in self.proof.dep_graph.hyper_graph:
            if getattr(statement.predicate, "NAME", "") != "angle3_eq" or len(statement.args) < 6:
                continue
            a, b, c, d, e, f = statement.args[:6]
            self.add_angle_eq(a.name, b.name, c.name, d.name, e.name, f.name)

    def angle_key(self, a: Any, b: Any, c: Any) -> tuple[Any, ...]:
        angle_system = self.proof.dep_graph.ar.angle3_system
        ca, cb, cc = angle_system.canonical_names(str(a), str(b), str(c))
        left_ray = self.same_ray.find(self._ray_item(ca, cb))
        right_ray = self.same_ray.find(self._ray_item(cc, cb))
        return (cb, tuple(sorted((left_ray, right_ray))))

    def angle_class(self, a: Any, b: Any, c: Any) -> Any:
        return self.equal_angles.find(self.angle_key(a, b, c))

    def add_angle_eq(self, a: Any, b: Any, c: Any, d: Any, e: Any, f: Any) -> None:
        self.equal_angles.union(self.angle_key(a, b, c), self.angle_key(d, e, f))

    def angle_eq_relation_key(self, tokens: tuple[str, ...]) -> tuple[Any, Any] | None:
        if len(tokens) != 7 or tokens[0] != "angle3_eq":
            return None
        left = self.angle_class(tokens[1], tokens[2], tokens[3])
        right = self.angle_class(tokens[4], tokens[5], tokens[6])
        if left == right:
            return None
        return tuple(sorted((left, right)))

    def angle_eq_prefilter_key(
        self,
        tokens: tuple[str, ...],
    ) -> tuple[str, tuple[Any, Any]] | None:
        if len(tokens) != 7 or tokens[0] != "angle3_eq":
            return None
        left_key = self.angle_key(tokens[1], tokens[2], tokens[3])
        right_key = self.angle_key(tokens[4], tokens[5], tokens[6])
        pair_key = tuple(sorted((left_key, right_key)))
        if left_key == right_key:
            return ("same_alias_angle", pair_key)
        left_class = self.equal_angles.find(left_key)
        right_class = self.equal_angles.find(right_key)
        if left_class == right_class:
            return ("known_equal_angle", pair_key)
        return ("new_angle_relation", tuple(sorted((left_class, right_class))))

    def statement_semantically_known(self, statement: Statement) -> bool:
        if getattr(statement.predicate, "NAME", "") != "angle3_eq" or len(statement.args) < 6:
            return False
        tokens = ("angle3_eq", *(point.name for point in statement.args[:6]))
        prefilter_key = self.angle_eq_prefilter_key(tokens)
        return prefilter_key is not None and prefilter_key[0] in {
            "same_alias_angle",
            "known_equal_angle",
        }


class _PerpLineIndex:
    def __init__(self, proof: Any) -> None:
        self.proof = proof
        self.dep_graph = proof.dep_graph
        self.index = get_line_relation_index(self.dep_graph)
        self.known_perp_keys: set[tuple[Any, Any]] = {
            self._relation_pair_key(record.left_names, record.right_names)
            for record in self.index.relation_records.get("perp", ())
        }

    def _point(self, value: Any) -> Point | None:
        if isinstance(value, Point):
            return value
        name = str(value).split("@", 1)[0]
        point = self.dep_graph.symbols_graph.name2node.get(name)
        return point if isinstance(point, Point) else None

    def _line_key_for_points(self, a: Point, b: Point) -> tuple[str, ...] | None:
        if a.name == b.name:
            return None
        support_names = self.index.support_names(self.dep_graph, a, b)
        if len(support_names) < 2:
            return None
        return tuple(sorted(support_names))

    def line_key(self, a: Any, b: Any) -> tuple[str, ...] | None:
        left = self._point(a)
        right = self._point(b)
        if left is None or right is None:
            return None
        return self._line_key_for_points(left, right)

    def _relation_pair_key(
        self,
        first: Iterable[str],
        second: Iterable[str],
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        left = tuple(sorted(str(name) for name in first))
        right = tuple(sorted(str(name) for name in second))
        if right < left:
            left, right = right, left
        return left, right

    def relation_key_from_names(self, a: Any, b: Any, c: Any, d: Any) -> tuple[Any, Any] | None:
        first = self.line_key(a, b)
        second = self.line_key(c, d)
        if first is None or second is None or first == second:
            return None
        return self._relation_pair_key(first, second)

    def perp_relation_key(self, tokens: tuple[str, ...]) -> tuple[Any, Any] | None:
        if len(tokens) != 5 or tokens[0] != "perp":
            return None
        return self.relation_key_from_names(tokens[1], tokens[2], tokens[3], tokens[4])

    def add_perp(self, a: Any, b: Any, c: Any, d: Any) -> None:
        relation_key = self.relation_key_from_names(a, b, c, d)
        if relation_key is not None:
            self.known_perp_keys.add(relation_key)


class _SemanticKnownBeforeIndex:
    def __init__(self, proof: Any) -> None:
        self.exact_statements = set(proof.dep_graph.hyper_graph)
        self.segment_index = _SegmentCongruenceIndex(proof)
        self.angle_index = _AngleAliasIndex(proof)
        self.perp_index = _PerpLineIndex(proof)

    def contains(self, statement: Statement) -> bool:
        if statement in self.exact_statements:
            return True
        name = getattr(statement.predicate, "NAME", "")
        args = statement.args
        if name == "angle3_eq" and len(args) >= 6:
            return self.angle_index.statement_semantically_known(statement)
        if name == "cong" and len(args) >= 4:
            a, b, c, d = args[:4]
            return self.segment_index.segment_class(a.name, b.name) == self.segment_index.segment_class(c.name, d.name)
        if name == "perp" and len(args) >= 4:
            a, b, c, d = args[:4]
            relation_key = self.perp_index.relation_key_from_names(a.name, b.name, c.name, d.name)
            return relation_key is not None and relation_key in self.perp_index.known_perp_keys
        return False


def _skipped_probe_result(
    *,
    tokens: tuple[str, ...],
    fingerprint: str,
    reason: str,
    extra_debug: Mapping[str, Any] | None = None,
) -> CandidateProbeResult:
    debug = {
        "candidate_status": CandidateStatus.INVALID.value,
        "skip_reason": reason,
        "prefiltered_redundant_candidate": True,
    }
    if extra_debug:
        debug.update(dict(extra_debug))
    return CandidateProbeResult(
        candidate_tokens=tokens,
        status=CandidateStatus.INVALID,
        target_expr=None,
        state_fingerprint_before=fingerprint,
        state_fingerprint_after=fingerprint,
        debug=debug,
    )


def _materializable_known_probe_result(
    *,
    tokens: tuple[str, ...],
    fingerprint: str,
    reason: str,
    extra_debug: Mapping[str, Any] | None = None,
) -> CandidateProbeResult:
    debug = {
        "candidate_status": CandidateStatus.PROVED.value,
        "known_fact_materialization": True,
        "probe_skipped": True,
        "materialization_reason": reason,
    }
    if extra_debug:
        debug.update(dict(extra_debug))
    return CandidateProbeResult(
        candidate_tokens=tokens,
        status=CandidateStatus.PROVED,
        target_expr=None,
        state_fingerprint_before=fingerprint,
        state_fingerprint_after=fingerprint,
        debug=debug,
    )


def _duplicate_probe_result(
    *,
    tokens: tuple[str, ...],
    fingerprint: str,
    statement_text: str | None,
) -> CandidateProbeResult:
    return CandidateProbeResult(
        candidate_tokens=tokens,
        status=CandidateStatus.DUPLICATE,
        target_expr=None,
        state_fingerprint_before=fingerprint,
        state_fingerprint_after=fingerprint,
        debug={
            "candidate_status": CandidateStatus.DUPLICATE.value,
            "duplicate_reason": "candidate_already_in_dependency_graph_prefilter",
            "prefiltered_known_fact": True,
            "statement": statement_text,
        },
    )


def _redundant_probe_result(
    *,
    tokens: tuple[str, ...],
    fingerprint: str,
    segment_index: _SegmentCongruenceIndex,
    angle_index: _AngleAliasIndex,
    perp_index: _PerpLineIndex,
    seen_eqratio_keys: set[tuple[Any, ...]],
    seen_angle_keys: set[tuple[Any, ...]],
    seen_perp_keys: set[tuple[Any, ...]],
) -> CandidateProbeResult | None:
    if not tokens:
        return _skipped_probe_result(tokens=tokens, fingerprint=fingerprint, reason="empty_candidate_tokens")
    if tokens[0] == "perp":
        relation_key = perp_index.perp_relation_key(tokens)
        if relation_key is None:
            return _skipped_probe_result(
                tokens=tokens,
                fingerprint=fingerprint,
                reason="redundant_perp_same_line_or_degenerate",
            )
        if relation_key in perp_index.known_perp_keys:
            return _skipped_probe_result(
                tokens=tokens,
                fingerprint=fingerprint,
                reason="redundant_perp_known_by_line_class",
            )
        if relation_key in seen_perp_keys:
            return _skipped_probe_result(
                tokens=tokens,
                fingerprint=fingerprint,
                reason="redundant_perp_relation_already_queued",
            )
        seen_perp_keys.add(relation_key)
    elif tokens[0] == "angle3_eq":
        key_kind_pair = angle_index.angle_eq_prefilter_key(tokens)
        if key_kind_pair is None:
            return _skipped_probe_result(
                tokens=tokens,
                fingerprint=fingerprint,
                reason="invalid_angle3_eq_tokens",
            )
        key_kind, relation_key = key_kind_pair
        if key_kind == "same_alias_angle":
            return _skipped_probe_result(
                tokens=tokens,
                fingerprint=fingerprint,
                reason="redundant_angle3_eq_same_alias_class",
            )
        if key_kind == "known_equal_angle":
            seen_key = ("materializable_known_angle3_eq", relation_key)
            if seen_key in seen_angle_keys:
                return _skipped_probe_result(
                    tokens=tokens,
                    fingerprint=fingerprint,
                    reason="redundant_angle3_eq_known_relation_already_queued",
                )
            seen_angle_keys.add(seen_key)
            # Equality classes are only a candidate de-duplication aid.  They
            # are not a proof certificate: continue into the frozen symbolic
            # probe so a structural action carries its actual equations.
            return None
        if relation_key in seen_angle_keys:
            return _skipped_probe_result(
                tokens=tokens,
                fingerprint=fingerprint,
                reason="redundant_angle3_eq_relation_already_queued",
            )
        seen_angle_keys.add(relation_key)
    elif tokens[0] == "eqratio":
        relation_key = segment_index.eqratio_relation_key(tokens)
        if relation_key is None:
            return _skipped_probe_result(
                tokens=tokens,
                fingerprint=fingerprint,
                reason="redundant_eqratio_by_congruence_class",
            )
        if relation_key in seen_eqratio_keys:
            return _skipped_probe_result(
                tokens=tokens,
                fingerprint=fingerprint,
                reason="redundant_eqratio_relation_already_queued",
            )
        seen_eqratio_keys.add(relation_key)
    return None


def _mapping_or_attr(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _constant_goal_and_symbol(value: Any) -> tuple[str | None, str | None]:
    constant = _mapping_or_attr(value, "constant", value)
    goal = _mapping_or_attr(constant, "compute_goal")
    symbol = _mapping_or_attr(constant, "symbol")
    goal_text = str(goal) if goal else None
    symbol_text = None
    if symbol:
        try:
            symbol_text = symbol_name(symbol)
        except Exception:
            symbol_text = str(symbol)
    return goal_text, symbol_text


def _baseline_known_from_intervention(
    intervention: Any,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    baseline = _mapping_or_attr(intervention, "baseline")
    if baseline is None:
        return (), ()

    symbols: set[str] = set()
    goals: set[str] = set()
    for collection_name in ("known_constants", "events"):
        collection = _mapping_or_attr(baseline, collection_name, ()) or ()
        values = collection.values() if isinstance(collection, Mapping) else collection
        for item in values:
            goal, symbol = _constant_goal_and_symbol(item)
            if goal:
                goals.add(goal)
            if symbol:
                symbols.add(symbol)
    return tuple(sorted(symbols)), tuple(sorted(goals))


def _candidate_with_mounted_known(
    candidate: ComputeCandidate,
    *,
    mounted_known_symbols: Iterable[str],
    mounted_known_goals: Iterable[str],
) -> ComputeCandidate:
    debug = dict(candidate.discovery_debug or {})
    debug["mounted_known_symbols"] = list(mounted_known_symbols)
    debug["mounted_known_goals"] = list(mounted_known_goals)
    return replace(candidate, discovery_debug=debug)


def _candidate_with_base_direct_certificates(
    candidate: ComputeCandidate,
    *,
    intervention: Any,
) -> ComputeCandidate:
    """Persist direct-base provenance for final teaching-DAG reconstruction."""

    certificates = _mapping_or_attr(intervention, "base_direct_certificates", ()) or ()
    if not certificates:
        return candidate

    def compact_formula_evidence(value: Any) -> dict[str, Any] | None:
        """Retain a formula edge without duplicating its DDAR proof forest."""

        def compact_structural_proof(bundle: Mapping[str, Any]) -> tuple[list[dict[str, str]], str]:
            """Keep only the formal facts needed to teach a triangle proof."""

            facts: list[dict[str, str]] = []
            seen: set[tuple[str, str]] = set()
            unsafe = False

            def visit(node: Any) -> None:
                nonlocal unsafe
                if not isinstance(node, Mapping):
                    return
                statement = " ".join(str(node.get("statement") or "").split())
                reason = str(node.get("reason") or "")
                if reason == "Numerical Check":
                    unsafe = True
                if statement and (statement, reason) not in seen:
                    seen.add((statement, reason))
                    facts.append({"statement": statement, "reason": reason})
                for premise in node.get("premises") or ():
                    visit(premise)

            for root in bundle.get("roots") or ():
                visit(root)
            status = "numerical_checked" if unsafe else (
                "ddar_complete" if bundle.get("complete") else "unverified"
            )
            return facts, status

        if not isinstance(value, Mapping):
            return None
        formula_name = str(value.get("formula_name") or "")
        if not formula_name or formula_name in {
            "minimal_equation_system",
            "length_affine_linearization",
        }:
            return None
        compact = {
            key: value[key]
            for key in (
                "evidence_type",
                "formula_id",
                "formula_name",
                "formula_domain",
                "allowed_output_domains",
                "equation",
                "symbols",
                "source_statements",
                "structural_dependencies",
            )
            if key in value
        }
        metadata = value.get("metadata")
        if isinstance(metadata, Mapping):
            compact_metadata = {
                key: metadata[key]
                for key in (
                    "semantic_origin",
                    "triangle",
                    "variant",
                    "right_vertex",
                    "acute_vertex",
                    "midpoint",
                    "left",
                    "right",
                    "half_segment",
                    "whole_segment",
                    "visible_edges",
                )
                if key in metadata
            }
            # Similarity/congruence is not merely a label on a length
            # equation: its DDAR proof becomes an explicit teaching node.
            # Keep this bounded, content-addressed bundle so AA/SAS/HL can be
            # rendered later without cloning it into every candidate file.
            if formula_name in {
                "global_simtri", "global_simtrir", "global_contri", "global_contrir",
            } and isinstance(metadata.get("ddar_proof_bundle"), Mapping):
                proof_facts, proof_status = compact_structural_proof(
                    metadata["ddar_proof_bundle"]
                )
                compact_metadata["teaching_proof_facts"] = proof_facts
                compact_metadata["teaching_proof_status"] = proof_status
            if compact_metadata:
                compact["metadata"] = compact_metadata
        return compact or None

    def compact_certificate(item: Mapping[str, Any]) -> dict[str, Any]:
        """Keep the teaching boundary, not a duplicate DDAR proof forest.

        Each candidate receives this list for final graph normalization.  The
        old shallow copy embedded every ``presentation_evidence`` tree once
        per candidate; a single AA-similarity proof then inflated geoqa_2340's
        intervention output beyond 100MB and prevented final SFT export.  The
        selected action event remains fully persisted elsewhere in the
        candidate plan, so rendering retains its auditable local evidence.
        """

        event = item.get("event")
        compact_event: dict[str, Any] | None = None
        if isinstance(event, Mapping):
            compact_event = {
                key: event[key]
                for key in (
                    "event_id",
                    "constant",
                    "branch",
                    "round_index",
                    "witness_formula_id",
                    "support_event_ids",
                    "support_formula_ids",
                    "known_names_before",
                    "effective_input_symbols",
                    "materialization_input_symbols",
                    "teaching_input_symbols",
                    "semantic_steps",
                )
                if key in event
            }
            formulas = [
                compact_formula_evidence(evidence)
                for evidence in event.get("presentation_evidence") or ()
            ]
            formulas = [formula for formula in formulas if formula is not None]
            if formulas:
                compact_event["presentation_evidence"] = formulas
        compact = {
            key: item[key]
            for key in (
                "target_symbol",
                "compute_goal",
                "event_id",
                "witness_formula_id",
                "effective_input_symbols",
                "teaching_input_symbols",
                "support_event_ids",
                "source",
                "capability_kind",
                "replay_scope",
                "semantic_dependency_certificate",
            )
            if key in item
        }
        if compact_event is not None:
            compact["event"] = compact_event
            formulas = compact_event.get("presentation_evidence") or ()
            if formulas:
                # A base-direct affine value can require a *joint* geometric
                # system (e.g. collinear split + similar-triangle ratio).
                # Keep the legacy first formula for old readers, but make the
                # complete teaching bundle authoritative for new DAG export.
                compact["teaching_formula"] = dict(formulas[0])
                compact["teaching_formula_bundle"] = [dict(formula) for formula in formulas]
        return compact

    debug = dict(candidate.discovery_debug or {})
    debug["base_direct_certificates"] = [
        compact_certificate(item) for item in certificates if isinstance(item, Mapping)
    ]
    return replace(candidate, discovery_debug=debug)


def _candidate_with_complete_event_certificate(
    candidate: ComputeCandidate,
    *,
    intervention: Any,
) -> ComputeCandidate:
    """Persist the selected target event's complete direct ancestry.

    ``action_events`` intentionally records only the compact replay B-set.
    That is not sufficient for teaching: an area formula may consume a
    trigonometric value that was already available when the action set was
    chosen.  Without the trig event (and its angle parent), the final graph
    has a dangling ``sin/cos/tan`` node.  Keep a separate immutable
    certificate for presentation/audit, without changing candidate scoring,
    replay actions, or B-goals.
    """

    debug = dict(candidate.discovery_debug or {})
    target = debug.get("target_event")
    if not isinstance(target, Mapping):
        return candidate

    event_versions: dict[str, list[ConstantEvent]] = {}
    baseline = getattr(intervention, "baseline", None)
    if baseline is not None:
        for event in tuple(getattr(baseline, "events", ()) or ()):
            event_versions.setdefault(event.event_id, []).append(event)
    for result in (getattr(intervention, "branch_results", {}) or {}).values():
        for event in tuple(getattr(result, "events", ()) or ()):
            event_versions.setdefault(event.event_id, []).append(event)

    target_source = str(
        _mapping_or_attr(_mapping_or_attr(target, "constant", {}), "source", "")
        or ""
    )

    def choose(event_id: str, preferred_source: str) -> ConstantEvent | None:
        options = event_versions.get(event_id, ())
        if not options:
            return None
        return min(
            options,
            key=lambda event: (
                0 if str(event.constant.source) == preferred_source else 1,
                0 if str(event.constant.source) == "discovery" else 1,
                int(event.round_index),
                event.event_id,
            ),
        )

    certificate: list[ConstantEvent] = []
    visited: set[tuple[str, str, str]] = set()

    def visit(event_id: str, preferred_source: str) -> None:
        event = choose(event_id, preferred_source)
        if event is None:
            return
        key = (event.event_id, str(event.constant.source), str(event.constant.value))
        if key in visited:
            return
        visited.add(key)
        for support_id in event.support_event_ids:
            visit(str(support_id), str(event.constant.source))
        certificate.append(event)

    for support_id in target.get("support_event_ids") or ():
        visit(str(support_id), target_source)
    # An area/semantic candidate can have an empty target support list while
    # its compact action set already contains a trig event.  Expand those
    # action events as well, otherwise the trig event is present but its
    # angle-producing parent remains absent from the certificate.
    for action in debug.get("action_events") or ():
        if not isinstance(action, Mapping):
            continue
        event_id = str(action.get("event_id") or "")
        constant = action.get("constant")
        source = (
            str(constant.get("source") or "")
            if isinstance(constant, Mapping)
            else ""
        )
        if event_id:
            visit(event_id, source or target_source)

    existing = [
        item for item in debug.get("explanation_events") or ()
        if isinstance(item, Mapping)
    ]
    combined = [*existing, *(event.to_dict() for event in certificate)]
    dedup: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for item in combined:
        constant = item.get("constant") if isinstance(item, Mapping) else None
        key = (
            str(item.get("event_id") or ""),
            str(constant.get("source") or "") if isinstance(constant, Mapping) else "",
            str(constant.get("value") or "") if isinstance(constant, Mapping) else "",
        )
        dedup.setdefault(key, item)
    debug["explanation_events"] = list(dedup.values())
    debug["teaching_certificate_event_ids"] = [
        str(item.get("event_id") or "") for item in debug["explanation_events"]
    ]
    return replace(candidate, discovery_debug=debug)


@lru_cache(maxsize=1024)
def _initial_compute_goals_from_run(run_dir_text: str) -> tuple[str, ...]:
    """Extract only explicitly stated numeric compute facts from the DSL."""

    run_dir = Path(run_dir_text)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return ()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dsl_path = Path(str(manifest.get("dsl_path") or ""))
        if not dsl_path.is_file():
            return ()
        construction_dsl, _ = split_problem_dsl(
            _strip_dsl_comments(dsl_path.read_text(encoding="utf-8-sig"))
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return ()

    goals: set[str] = set()
    for raw_statement in construction_dsl.split(";"):
        tokens = raw_statement.strip().split()
        if tokens and tokens[0] == "assume":
            tokens = tokens[1:]
        if not tokens:
            continue
        predicate = tokens[0]
        args = tokens[1:]
        if predicate in {"lconst", "l2const"} and len(args) >= 2:
            goals.add(f"lcompute {args[0]} {args[1]}")
        elif predicate in {"angle3_const", "angle3_value"} and len(args) >= 3:
            goals.add(f"angle3_compute {' '.join(args[:3])}")
        elif predicate in {"sinconst", "cosconst", "tanconst"} and len(args) >= 3:
            goals.add(f"{predicate[:-5]}_compute {' '.join(args[:3])}")
        elif predicate == "sconst" and len(args) >= 4 and args[0] == "triangle":
            goals.add(f"scompute triangle {' '.join(args[1:4])}")
    return tuple(sorted(goals))


def _safe_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.")
    return safe or "hybrid_generation"


def _prepare_run_dir(output_root: Path, run_id: str | None) -> Path:
    fixed_root = DEFAULT_OUTPUT_ROOT.resolve()
    root = output_root.resolve()
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    run_dir = (root / _safe_name(run_id or f"hybrid_{timestamp}")).resolve()
    if root != run_dir and root not in run_dir.parents:
        raise ValueError(f"unsafe hybrid run directory: {run_dir}")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"hybrid run directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _formula_instances_for_state(compute_state: Any) -> tuple[Any, ...]:
    angle_pool = build_angle_formula_pool(compute_state.angle_records)
    return tuple(
        sorted(
            (
                *compute_state.length_pool.instances.values(),
                *angle_pool.instances.values(),
                *compute_state.cross_domain_pool.instances.values(),
            ),
            key=lambda item: item.formula_id,
        )
    )


def _formula_rows_depending_on_statement(
    compute_state: Any,
    statement_text: str,
) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for formula in _formula_instances_for_state(compute_state):
        if statement_text not in set(formula.source_statements):
            continue
        rows.append(formula.to_dict())
    return tuple(rows)


def _safe_action_dir_name(tokens: Iterable[str]) -> str:
    # Tokens remain in summary.json; the physical directory only needs a
    # stable collision-resistant key.  This keeps deep state-tree paths below
    # Windows' traditional MAX_PATH limit.
    encoded = "\x1f".join(str(token) for token in tokens)
    return f"a_{hashlib.sha256(encoded.encode('utf-8')).hexdigest()[:10]}"


def _normalize_action_group(action: Any) -> tuple[tuple[str, ...], ...]:
    if isinstance(action, (str, bytes)):
        tokens = tuple(str(action).split())
        return (tokens,) if tokens else ()
    if not isinstance(action, IterableABC):
        return ()
    raw_items = list(action)
    if not raw_items:
        return ()
    if all(
        isinstance(item, IterableABC) and not isinstance(item, (str, bytes))
        for item in raw_items
    ):
        return tuple(
            tuple(str(token) for token in item)
            for item in raw_items
            if tuple(str(token) for token in item)
        )
    tokens = tuple(str(token) for token in raw_items)
    return (tokens,) if tokens else ()


def _normalize_action_log(action_log: Iterable[Any]) -> tuple[tuple[tuple[str, ...], ...], ...]:
    return tuple(
        group for action in action_log for group in (_normalize_action_group(action),) if group
    )


def _flatten_action_log(action_log: Iterable[Any]) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tokens
        for group in _normalize_action_log(action_log)
        for tokens in group
    )


def _action_group_key(action_group: Iterable[Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    return tuple(sorted(tuple(str(token) for token in action) for action in action_group))


def _action_tokens_text(tokens: Iterable[str]) -> str:
    return " ".join(str(token) for token in tokens)


def _action_group_text(action_group: Iterable[Iterable[str]]) -> str:
    goals = [_action_tokens_text(tokens) for tokens in action_group]
    if len(goals) == 1:
        return goals[0]
    return "{" + ", ".join(goals) + "}"


def _prove_transition_display(
    action_group: Iterable[Iterable[str]],
    derived_a_statement: str | None,
) -> str:
    left = _action_group_text(action_group)
    if derived_a_statement:
        return f"{left} -> {derived_a_statement}"
    return left


def _statement_text_for_tokens(proof: Any, tokens: Iterable[str]) -> str | None:
    statement = _statement_for_tokens(proof, tokens)
    return statement.to_str() if statement is not None else None


def _statement_for_tokens(proof: Any, tokens: Iterable[str]) -> Statement | None:
    return Statement.from_tokens(tuple(str(token) for token in tokens), proof.dep_graph)


def _probe_result_statement_text(proof: Any, result: CandidateProbeResult) -> str | None:
    return _statement_text_for_tokens(proof, result.candidate_tokens)


def _source_action_group_for_derived_a(
    *,
    proof: Any,
    derived: dict[str, Any],
    result_by_statement: dict[str, CandidateProbeResult],
) -> tuple[tuple[str, ...], ...]:
    source_statements = tuple(str(item) for item in derived.get("source_b") or ())
    actions: list[tuple[str, ...]] = []
    for statement_text in source_statements:
        result = result_by_statement.get(statement_text)
        if result is None:
            continue
        actions.append(tuple(str(token) for token in result.candidate_tokens))
    if actions:
        return _action_group_key(actions)
    # Fall back to the derived statement itself only for traceability; this path
    # should be rare because _collect_derived_a records source_b for generated A.
    statement_text = str(derived.get("statement") or "")
    if statement_text:
        result = result_by_statement.get(statement_text)
        if result is not None:
            return _action_group_key((result.candidate_tokens,))
    return ()


def _prove_trace_statement_display(statement: Any) -> str:
    """Render one prove-trace statement for the human-facing teaching chain."""

    normalized = " ".join(str(statement or "").strip().split())
    tokens = normalized.split()
    if len(tokens) == 7 and tokens[0] == "angle3_eq":
        left = "∠" + "".join(item.upper() for item in tokens[1:4])
        right = "∠" + "".join(item.upper() for item in tokens[4:7])
        return f"{left} = {right}"
    if len(tokens) == 7 and tokens[0] == "contri":
        left = "".join(item.upper() for item in tokens[1:4])
        right = "".join(item.upper() for item in tokens[4:7])
        return f"△{left}≅△{right}"
    if len(tokens) == 5 and tokens[0] == "cong":
        return f"{tokens[1].upper()}{tokens[2].upper()} = {tokens[3].upper()}{tokens[4].upper()}"
    return normalized


def _direct_prove_dependency_record(
    proof: Any,
    statement_text: str,
) -> dict[str, Any]:
    """Persist the direct DDAR certificate for one intermediate prove fact.

    The full solver proof graph is intentionally not copied into every final
    sample. For a teaching proof, the theorem, its direct premises, and the
    selected B certificates are the auditable boundary we need.
    """

    normalized = " ".join(str(statement_text or "").strip().split())
    statement = _statement_for_tokens(proof, normalized.split())
    if statement is None:
        return {
            "statement": normalized,
            "status": "missing",
            "premises": [],
        }
    dependency = proof.dep_graph.hyper_graph.get(statement)
    if dependency is None:
        return {
            "statement": statement.to_str(),
            "predicate": statement.predicate.NAME,
            "status": "missing",
            "premises": [],
        }
    return {
        "statement": statement.to_str(),
        "predicate": statement.predicate.NAME,
        "reason": dependency.reason,
        "premises": [premise.to_str() for premise in dependency.why],
        "status": "proved",
    }


def _build_teaching_proof_trace(
    *,
    derived: Mapping[str, Any],
    source_b: Iterable[str],
    result_by_statement: Mapping[str, CandidateProbeResult],
    child_proof: Any,
    action_group: Iterable[Iterable[str]],
) -> dict[str, Any]:
    """Build the explicit B1/B2/ASA/corresponding-side teaching trace.

    ``action_group`` remains grouped for solver replay. The returned trace is
    a presentation certificate and deliberately expands the proof into the
    logical order expected by SFT data.
    """

    b_steps: list[dict[str, Any]] = []
    normalized_source_b = [str(item) for item in source_b if str(item)]
    for statement_text in normalized_source_b:
        result = result_by_statement.get(statement_text)
        if result is None:
            b_steps.append({"statement": statement_text, "status": "missing"})
            continue
        row = result.to_dict()
        b_steps.append(
            {
                "statement": statement_text,
                "candidate_tokens": list(result.candidate_tokens),
                "status": row.get("status"),
                "support_dependencies": list(result.support_dependencies),
                "support_equations": list(result.support_equations),
                "support_equation_metadata": row.get("debug", {}).get(
                    "support_equation_metadata", []
                ),
            }
        )

    intermediate_steps: list[dict[str, Any]] = []
    for dependency_text in derived.get("immediate_dependencies") or ():
        dependency_text = str(dependency_text)
        parts = dependency_text.split()
        if not parts or parts[0] not in {"contri", "contrir"}:
            continue
        intermediate_steps.append(
            _direct_prove_dependency_record(child_proof, dependency_text)
        )

    final_statement = str(derived.get("statement") or "")
    final_step = {
        "statement": final_statement,
        "predicate": str(derived.get("predicate") or ""),
        "reason": str(derived.get("reason") or ""),
        "premises": [
            str(item) for item in derived.get("immediate_dependencies") or ()
        ],
        "status": "proved" if final_statement else "missing",
    }
    return {
        "schema_version": "prove_teaching_trace_v1",
        "execution_action_group": [
            [str(token) for token in action]
            for action in action_group
        ],
        "b_steps": b_steps,
        "intermediate_steps": intermediate_steps,
        "final_step": final_step,
    }


def _commit_special_perp_if_needed(
    proof: Any,
    result: CandidateProbeResult,
) -> tuple[Statement | None, dict[str, Any]]:
    tokens = tuple(result.candidate_tokens)
    if not tokens or tokens[0] != "perp":
        return None, {"status": "not_perp"}
    statement = Statement.from_tokens(tokens, proof.dep_graph)
    if statement is None:
        return None, {"status": "parse_failed"}
    existed = statement in proof.dep_graph.hyper_graph
    if not existed:
        index = {item.to_str(): item for item in proof.dep_graph.hyper_graph}
        support = tuple(
            index[text]
            for text in result.support_dependencies
            if text in index
        )
        Dependency.mk(statement, GEN_B_REASON, support).add()
        proof.dep_graph.mark_metric_verified_perp(statement)
    return statement, {
        "status": "materialized",
        "statement": statement.to_str(),
        "already_in_graph": existed,
        "commit_reason": "existing" if existed else GEN_B_REASON,
    }


def _events_from_intervention(intervention: Any) -> tuple[ConstantEvent, ...]:
    events: list[ConstantEvent] = []
    baseline = getattr(intervention, "baseline", None)
    if baseline is not None:
        events.extend(tuple(getattr(baseline, "events", ()) or ()))
    for result in (getattr(intervention, "branch_results", {}) or {}).values():
        events.extend(tuple(getattr(result, "events", ()) or ()))
    dedup: dict[str, ConstantEvent] = {}
    for event in events:
        dedup.setdefault(event.event_id, event)
    return tuple(dedup.values())


def _special_linearization_candidates(
    *,
    intervention: Any,
    formula_ids: Iterable[str],
    construction_dsl: str,
    visual_hints_json: str,
    source_problem: str,
    action_tokens: tuple[str, ...],
    formula_symbol_names: Iterable[str] = (),
    max_b_goals: int = 16,
) -> tuple[ComputeCandidate, ...]:
    formula_delta = set(str(item) for item in formula_ids)
    if not formula_delta:
        return ()
    events = _events_from_intervention(intervention)
    event_by_id = {event.event_id: event for event in events}
    raw_preferred_symbol_names = {
        str(name)
        for name in formula_symbol_names
        if not str(name).startswith("LEN__")
    }
    candidates: dict[str, ComputeCandidate] = {}
    for target in events:
        if target.witness_formula_id != "length_affine_linearization":
            continue
        if not target.constant.compute_goal or target.constant.source != "discovery":
            continue
        support_formula_ids = set(str(item) for item in target.support_formula_ids)
        if not (support_formula_ids & formula_delta):
            continue
        if target.constant.domain == "length":
            preferred_symbol_names = {
                name
                for name in raw_preferred_symbol_names
                if name.startswith(("SIN__", "COS__", "TAN__", "ANG3__", "ANGLE3__"))
            }
        else:
            preferred_symbol_names = set(raw_preferred_symbol_names)
        preferred_events = {
            symbol_name(event.constant.symbol): event
            for event in events
            if symbol_name(event.constant.symbol) in preferred_symbol_names
            and event.constant.compute_goal
        }
        actions: list[ConstantEvent] = []
        seen_goals: set[str] = set()
        support_event_ids = tuple(target.support_event_ids)
        ordered_supports: list[ConstantEvent] = []
        for name in sorted(preferred_symbol_names):
            event = preferred_events.get(name)
            if event is not None:
                ordered_supports.append(event)
        for event_id in support_event_ids:
            support = event_by_id.get(event_id)
            if (
                preferred_symbol_names
                and support is not None
                and symbol_name(support.constant.symbol) not in preferred_symbol_names
            ):
                continue
            if support is not None:
                ordered_supports.append(support)
        if not ordered_supports and preferred_symbol_names:
            ordered_supports = list(preferred_events.values())
        for support in ordered_supports:
            if support is None or not support.constant.compute_goal:
                continue
            if support.event_id == target.event_id:
                continue
            goal = support.constant.compute_goal
            if goal == target.constant.compute_goal or goal in seen_goals:
                continue
            actions.append(support)
            seen_goals.add(goal)
        if not actions or len(actions) > max_b_goals:
            continue
        support_domains = {event.constant.domain for event in actions}
        route = "angle_to_length" if support_domains & {"angle3", "trig"} else "local_compute"
        action_goals = tuple(event.constant.compute_goal for event in actions)
        structural_action_log = (action_tokens,)
        typed_action_chain = (
            {
                "type": "prove",
                "tokens": list(action_tokens),
                "goal": _action_tokens_text(action_tokens),
            },
            *(
                {
                    "type": "compute",
                    "tokens": tuple(str(goal).split()),
                    "goal": goal,
                }
                for goal in action_goals
            ),
            {
                "type": "compute",
                "tokens": tuple(str(target.constant.compute_goal).split()),
                "goal": target.constant.compute_goal,
            },
        )
        candidate = ComputeCandidate.create(
            construction_dsl=construction_dsl,
            a_goal=target.constant.compute_goal,
            b_goals=action_goals,
            route=route,  # type: ignore[arg-type]
            visual_hints_json=visual_hints_json,
            source_problem=source_problem,
            witness_formula_ids=tuple(
                sorted(("length_affine_linearization", *(support_formula_ids & formula_delta)))
            ),
            support_constants=tuple(symbol_name(event.constant.symbol) for event in actions),
            support_statements=(" ".join(action_tokens),),
            action_log=(*action_goals, target.constant.compute_goal),
            discovery_debug={
                "candidate_role": "special_perp_length_affine_linearization",
                "special_perp_action": list(action_tokens),
                "target_event": target.to_dict(),
                "action_events": [event.to_dict() for event in actions],
                "formula_delta_ids": sorted(formula_delta),
                "matched_support_formula_ids": sorted(support_formula_ids & formula_delta),
                "hybrid_origin": {
                    "candidate_formula_ancestors": sorted(
                        ("length_affine_linearization", *(support_formula_ids & formula_delta))
                    ),
                    "compute_action_count": len(action_goals) + 1,
                    "delta_formula_ids": sorted(formula_delta),
                    "novelty": "new",
                    "origin_state_id": "special_perp_formula_action",
                    "structural_action_count": 1,
                    "structural_action_log": [list(action_tokens)],
                    "total_chain_depth": len(action_goals) + 1,
                    "typed_action_chain": typed_action_chain,
                    "typed_action_display": " -> ".join(
                        (
                            f"prove {_action_tokens_text(action_tokens)}",
                            *action_goals,
                            target.constant.compute_goal,
                        )
                    ),
                },
                "state_tree_plan": {
                    "planning_mode": "special_perp_formula_action_linearization",
                    "candidate_role": "special_perp_length_affine_linearization",
                    "structural_prove_actions": [list(action_tokens)],
                    "hybrid_chain_depth": len(action_goals) + 1,
                    "hybrid_typed_action_chain": typed_action_chain,
                    "hybrid_typed_action_display": " -> ".join(
                        (
                            f"prove {_action_tokens_text(action_tokens)}",
                            *action_goals,
                            target.constant.compute_goal,
                        )
                    ),
                    "expanded_replay_actions": [*action_goals, target.constant.compute_goal],
                    "steps": [
                        {
                            "a_event": target.to_dict(),
                            "a_goal": target.constant.compute_goal,
                            "b_events": [event.to_dict() for event in actions],
                            "b_goals": [event.constant.compute_goal for event in actions],
                        }
                    ],
                },
            },
        )
        candidates[candidate.candidate_id] = candidate
    return tuple(candidates[key] for key in sorted(candidates))


def _is_duplicate_special_perp_summary(summary: Mapping[str, Any]) -> bool:
    return (
        str(summary.get("probe_status") or "").lower()
        == CandidateStatus.DUPLICATE.value
    )


def _event_formula_ids(event: ConstantEvent) -> frozenset[str]:
    values = []
    if event.witness_formula_id:
        values.append(str(event.witness_formula_id))
    values.extend(str(item) for item in event.support_formula_ids)
    return frozenset(values)


def _structural_compute_route(event: ConstantEvent) -> str:
    formula_ids = _event_formula_ids(event)
    goal = event.constant.compute_goal or ""
    if goal.startswith(("scompute ", "areacompute ")):
        return "length_angle_to_area"
    if event.constant.domain == "length" and any(
        formula_id.startswith(
            (
                "right_triangle_",
                "law_of_sines:",
                "law_of_cosines:",
                "triangle_area_",
            )
        )
        for formula_id in formula_ids
    ):
        return "angle_to_length"
    return "local_compute"


def _structural_compute_candidates_from_intervention(
    *,
    intervention: Any,
    delta_formula_ids: Iterable[str],
    construction_dsl: str,
    visual_hints_json: str,
    source_problem: str,
    structural_action_log: Iterable[Any],
) -> tuple[ComputeCandidate, ...]:
    """Expose compute constants from structural or root-state formula deltas.

    The fixed-state compute planner normally emits A/B pairs where B is another
    compute query.  A prove child can instead add a formula that immediately
    solves a new constant, such as ``prove perp`` adding right-triangle
    equations.  These are still valid hybrid chain steps, with the structural
    prove action as the prerequisite rather than a compute B-goal.  At the root
    state there is no structural action; those candidates remain valid global
    compute candidates but must not be labeled as prove-derived.
    """

    delta = frozenset(str(item) for item in delta_formula_ids)
    if not delta:
        return ()
    structural_actions = _flatten_action_log(structural_action_log)
    structural_text = tuple(_action_tokens_text(tokens) for tokens in structural_actions)
    candidate_role = (
        "structural_prove_to_compute"
        if structural_actions
        else "global_compute_candidate"
    )
    planning_mode = (
        "structural_prove_to_compute"
        if structural_actions
        else "global_compute_candidate"
    )
    events = tuple(_events_from_intervention(intervention))
    # Structural-delta candidates are assembled here rather than by the
    # closure planner, so they must receive the same special-trig
    # representation lift (e.g. tan(π/6) -> angle3) before entering the final
    # candidate pool.  Without this, the identical closure event could be
    # exposed as a raw trig A while the closure path is canonicalised.
    trig_replacements, lifted_angle_values = _trig_lift_map(events)
    event_by_id = {event.event_id: event for event in events}
    event_by_symbol = {
        symbol_name(event.constant.symbol): event
        for event in events
    }
    base_angle_compute_goals = {
        str(goal)
        for goal in (_mapping_or_attr(intervention, "base_angle_compute_goals", ()) or ())
        if goal
    }
    base_direct_a_forbidden_symbols = {
        str(item.get("target_symbol"))
        for item in (
            _mapping_or_attr(intervention, "base_direct_certificates", ()) or ()
        )
        if isinstance(item, Mapping) and item.get("target_symbol")
    }

    def symbol_domain(name: str) -> str | None:
        prefix = name.split("__", 1)[0]
        if prefix == "LEN":
            return "length"
        if prefix == "ANG3":
            return "angle3"
        if prefix in {"SIN", "COS", "TAN"}:
            return "trig"
        if prefix.startswith("AREA"):
            return "area"
        return None

    def semantic_formula_options(event: ConstantEvent) -> tuple[dict[str, Any], ...]:
        """Return geometry-level formula options for one materialized event.

        A length affine closure may solve a whole component in one operation.
        Its residual is excellent execution evidence, but it cannot decide
        which *geometric* route should be taught.  Formula presentation
        evidence retains those alternatives; expose only formulas that really
        contain the current output symbol and retain their direct symbols as
        semantic inputs.
        """

        target_symbol = symbol_name(event.constant.symbol)
        options: dict[str, dict[str, Any]] = {}
        for evidence in event.presentation_evidence:
            if not isinstance(evidence, Mapping):
                continue
            formula_name = str(evidence.get("formula_name") or "")
            formula_id = str(evidence.get("formula_id") or "")
            if not formula_name or formula_name in {
                "minimal_equation_system",
                "length_affine_linearization",
                "length_affine",
            }:
                continue
            symbols = tuple(str(item) for item in evidence.get("symbols") or ())
            equation = str(evidence.get("equation") or "")
            if target_symbol not in symbols and target_symbol not in equation:
                continue
            payload = dict(evidence)
            payload["symbols"] = list(symbols)
            payload["input_symbols"] = [
                name for name in symbols if name != target_symbol
            ]
            options.setdefault(formula_id or f"{formula_name}:{equation}", payload)

        # Direct angle values are frequently represented by a lone
        # ``angle3_const`` record.  It is a valid zero-input teaching leaf.
        if not options and event.constant.domain == "angle3":
            for evidence in event.presentation_evidence:
                if not isinstance(evidence, Mapping):
                    continue
                if str(evidence.get("formula_name") or "") not in {
                    "angle3_const", "angle3_value"
                }:
                    continue
                payload = dict(evidence)
                payload["input_symbols"] = []
                options.setdefault(
                    str(payload.get("formula_id") or event.event_id), payload
                )

        def formula_rank(item: Mapping[str, Any]) -> tuple[int, int, str]:
            name = str(item.get("formula_name") or "")
            rank = {
                "angle3_const": 0,
                "angle3_value": 0,
                "angle_to_trig": 0,
                "global_circle_radius": 0,
                "global_coll_between_numeric": 0,
                "angle3_eq": 1,
                "angle3_supp": 1,
                "triangle_sum": 2,
                "right_triangle_sin": 3,
                "right_triangle_cos": 3,
                "right_triangle_tan": 3,
                "pythagorean": 3,
                "law_of_sines": 5,
                "law_of_cosines": 5,
            }.get(name, 4)
            return (rank, len(item.get("input_symbols") or ()), str(item.get("formula_id") or ""))

        return tuple(sorted(options.values(), key=formula_rank))

    def semantic_route_for(event: ConstantEvent) -> tuple[dict[str, Any], ...] | None:
        """Build the shortest auditable formula DAG for a global event.

        This route is intentionally separate from numeric residual selection.
        It includes same-domain intermediate conclusions when they express a
        meaningful geometric transfer (for example BO=CO), but cross-domain
        inputs are always expanded into explicit earlier compute goals.
        """

        cache: dict[str, tuple[tuple[Any, ...], tuple[dict[str, Any], ...]] | None] = {}

        def visit(current: ConstantEvent, stack: tuple[str, ...] = ()) -> tuple[tuple[Any, ...], tuple[dict[str, Any], ...]] | None:
            target_name = symbol_name(current.constant.symbol)
            if target_name in stack:
                return None
            if target_name in cache:
                return cache[target_name]
            candidates: list[tuple[tuple[Any, ...], tuple[dict[str, Any], ...]]] = []
            for formula in semantic_formula_options(current):
                child_events: list[ConstantEvent] = []
                child_steps: list[dict[str, Any]] = []
                valid = True
                for input_name in formula.get("input_symbols") or ():
                    parent = event_by_symbol.get(str(input_name))
                    if parent is None or not parent.constant.compute_goal:
                        # Premise constants remain available from the DSL.
                        continue
                    child = visit(parent, (*stack, target_name))
                    if child is None:
                        valid = False
                        break
                    child_steps.extend(child[1])
                    child_events.append(parent)
                if not valid:
                    continue
                dedup_steps: dict[str, dict[str, Any]] = {}
                for step in child_steps:
                    dedup_steps.setdefault(str(step.get("a_symbol") or step.get("a_goal")), step)
                step = {
                    "a_event": current.to_dict(),
                    "a_goal": current.constant.compute_goal,
                    "a_symbol": target_name,
                    "a_domain": current.constant.domain,
                    "b_events": [item.to_dict() for item in child_events],
                    "b_goals": [item.constant.compute_goal for item in child_events],
                    "new_input_symbols": list(formula.get("input_symbols") or ()),
                    "static_materializability": "semantic_formula_route",
                    "core_formula": dict(formula),
                }
                dedup_steps.setdefault(target_name, step)
                route = tuple(dedup_steps.values())
                cross_inputs = sum(
                    1
                    for item in child_events
                    if item.constant.domain != current.constant.domain
                )
                score = (
                    len(route),
                    cross_inputs,
                    len(child_events),
                    str(formula.get("formula_id") or ""),
                )
                candidates.append((score, route))
            result = min(candidates, key=lambda item: item[0]) if candidates else None
            cache[target_name] = result
            return result

        result = visit(event)
        return result[1] if result is not None else None

    def ancestors_for(event: ConstantEvent) -> tuple[ConstantEvent, ...]:
        visited: set[str] = set()
        ordered: list[ConstantEvent] = []

        def visit(event_id: str) -> None:
            if event_id in visited:
                return
            parent = event_by_id.get(event_id)
            if parent is None:
                return
            visited.add(event_id)
            for next_id in parent.support_event_ids:
                visit(next_id)
            ordered.append(parent)

        for support_id in event.support_event_ids:
            visit(support_id)
        return tuple(ordered)

    def compute_actions_for(event: ConstantEvent) -> tuple[ConstantEvent, ...]:
        ancestors = ancestors_for(event)

        def direct_dependencies(current: ConstantEvent) -> tuple[ConstantEvent, ...]:
            out: dict[str, ConstantEvent] = {}
            for support_id in current.support_event_ids:
                parent = event_by_id.get(support_id)
                if parent is not None:
                    out[parent.event_id] = parent
            for input_symbol in (
                current.materialization_input_symbols
                or current.effective_input_symbols
            ):
                parent = event_by_symbol.get(str(input_symbol))
                if parent is not None:
                    out[parent.event_id] = parent
            return tuple(out.values())

        target_domain = event.constant.domain
        selected: dict[str, ConstantEvent] = {}
        visited: set[str] = set()

        def visit(current: ConstantEvent) -> None:
            if current.event_id in visited:
                return
            visited.add(current.event_id)
            goal = current.constant.compute_goal
            if goal in base_angle_compute_goals:
                # An initial angle-system fact is already available to any
                # same-domain query.  It must not become a redundant B node.
                return
            input_domains = {
                symbol_domain(str(symbol))
                for symbol in (
                    current.materialization_input_symbols
                    or current.effective_input_symbols
                )
            }
            crosses_domain = any(
                domain is not None and domain != current.constant.domain
                for domain in input_domains
            )
            if current.constant.domain != target_domain or crosses_domain:
                if goal and goal != event.constant.compute_goal:
                    selected.setdefault(goal, current)
                return
            for parent in direct_dependencies(current):
                visit(parent)

        for parent in direct_dependencies(event):
            visit(parent)
        # Some closure events have a same-domain support chain whose only
        # non-initial leaf is a cross-domain materialization.  That leaf is
        # the real B boundary (e.g. cos∠ACB -> ∠ACB -> ∠ACD), whereas the
        # intervening angle aliases are solvable inside the angle system.
        if not selected:
            for ancestor in ancestors:
                visit(ancestor)

        dedup = selected
        return tuple(dedup.values())

    candidates: dict[str, ComputeCandidate] = {}
    for event in events:
        if event.constant.source != "discovery" or not event.constant.compute_goal:
            continue
        ancestor_events = ancestors_for(event)
        formula_ids = frozenset().union(
            _event_formula_ids(event),
            *(_event_formula_ids(ancestor) for ancestor in ancestor_events),
        )
        if any("global_angle_split_numeric" in formula_id for formula_id in formula_ids):
            # Visual/metric angle splitting has no equivalent certified
            # replay rule in the inference solver, so it cannot support an
            # A/B teaching candidate or one of its descendants.
            continue
        if not (formula_ids & delta):
            continue
        goal = event.constant.compute_goal
        if (
            symbol_name(event.constant.symbol) in base_direct_a_forbidden_symbols
            and event.constant.compute_goal not in trig_replacements
        ):
            # A direct-base value remains available as an expandable B node,
            # but a structural delta must not resurrect it as a new A target.
            continue
        if goal in base_angle_compute_goals:
            # A root-state angle affine result is a mounted base fact.  It may
            # explain another candidate, but it must not become a new A merely
            # because a trig/length structural event can present it again.
            continue
        action_events = compute_actions_for(event)
        action_goals = tuple(
            ancestor.constant.compute_goal
            for ancestor in action_events
            if ancestor.constant.compute_goal
        )
        expanded_actions = tuple((*action_goals, goal))
        display = " -> ".join(
            (
                *(
                    f"prove {_action_tokens_text(tokens)}"
                    for tokens in structural_actions
                ),
                *action_goals,
                goal,
            )
        )
        candidate = ComputeCandidate.create(
            construction_dsl=construction_dsl,
            a_goal=goal,
            b_goals=action_goals,
            route=_structural_compute_route(event),  # type: ignore[arg-type]
            visual_hints_json=visual_hints_json,
            source_problem=source_problem,
            witness_formula_ids=tuple(sorted(formula_ids & delta)),
            support_constants=tuple(
                sorted(
                    {
                        symbol_name(symbol)
                        for source_event in (event, *action_events)
                        for symbol in (
                            source_event.materialization_input_symbols
                            or source_event.effective_input_symbols
                        )
                    }
                )
            ),
            support_statements=structural_text,
            action_log=expanded_actions,
            discovery_debug={
                "closure_mode": "multi_round_fixed_state",
                "candidate_role": candidate_role,
                "base_angle_compute_goals": sorted(base_angle_compute_goals),
                "target_event": event.to_dict(),
                "action_events": [ancestor.to_dict() for ancestor in action_events],
                # ``action_events`` is deliberately a compact replay B-set.
                # It can omit a value that was already available when the
                # formula fired (for example sin∠ABD in the sine rule).  The
                # teaching graph still needs that value's exact event and its
                # angle parent, so persist the complete selected ancestor
                # certificate separately.  It is audit/presentation data,
                # never an extra replay action or an A/B candidate input.
                "explanation_events": [
                    ancestor.to_dict() for ancestor in ancestor_events
                ],
                "minimal_support_event_ids": list(event.support_event_ids),
                "minimal_support_symbols": [
                    symbol_name(symbol)
                    for symbol in (
                        event.materialization_input_symbols
                        or event.effective_input_symbols
                    )
                ],
                "ancestor_event_ids": [ancestor.event_id for ancestor in ancestor_events],
                "structural_prove_actions": [list(tokens) for tokens in structural_actions],
                "formula_delta_ids": sorted(delta),
                "matched_delta_formula_ids": sorted(formula_ids & delta),
                "state_tree_plan": {
                    "planning_mode": planning_mode,
                    "candidate_role": candidate_role,
                    "structural_prove_actions": [list(tokens) for tokens in structural_actions],
                    "display": display,
                    "expanded_display": display,
                    "expanded_replay_actions": list(expanded_actions),
                    "steps": [
                        {
                            "a_event": event.to_dict(),
                            "a_goal": goal,
                            "a_symbol": symbol_name(event.constant.symbol),
                            "a_domain": event.constant.domain,
                            "b_events": [ancestor.to_dict() for ancestor in action_events],
                            "b_goals": list(action_goals),
                            "structural_b_goals": list(structural_text),
                            "new_input_symbols": [
                                symbol_name(symbol)
                                for symbol in (
                                    event.materialization_input_symbols
                                    or event.effective_input_symbols
                                )
                            ],
                            "static_materializability": "structural_formula_delta",
                            "matched_delta_formula_ids": sorted(formula_ids & delta),
                        }
                    ],
                },
            },
        )
        candidate = _canonicalize_candidate(
            candidate,
            trig_replacements=trig_replacements,
            lifted_angle_values=lifted_angle_values,
        )
        candidates[candidate.candidate_id] = candidate

        # The affine closure can expose a target through a compact residual
        # even when a shorter geometry-level chain exists.  Add that semantic
        # alternative beside—not instead of—the numerical candidate.  The
        # final selector prefers it only after its complete cross-domain
        # materialization path has been persisted.
        if (
            not structural_actions
            and event.constant.domain == "length"
            and event.witness_formula_id == "length_affine_linearization"
        ):
            semantic_steps = semantic_route_for(event)
            if semantic_steps and len(semantic_steps) >= 2:
                root_step = semantic_steps[-1]
                root_b_events = [
                    item for item in root_step.get("b_events") or ()
                    if isinstance(item, Mapping)
                ]
                root_b_goals = tuple(
                    str(item.get("constant", {}).get("compute_goal") or "")
                    for item in root_b_events
                    if isinstance(item.get("constant"), Mapping)
                    and item.get("constant", {}).get("compute_goal")
                )
                route_actions = tuple(
                    str(step.get("a_goal") or "")
                    for step in semantic_steps
                    if step.get("a_goal")
                )
                has_cross = any(
                    any(
                        symbol_domain(str(symbol)) not in {None, str(step.get("a_domain") or "")}
                        for symbol in step.get("new_input_symbols") or ()
                    )
                    for step in semantic_steps
                )
                if root_b_goals and has_cross and route_actions:
                    semantic_debug = dict(candidate.discovery_debug)
                    semantic_debug.update(
                        {
                            "candidate_role": "semantic_formula_route",
                            "action_events": root_b_events,
                            "minimal_support_event_ids": [
                                str(item.get("event_id") or "")
                                for item in root_b_events
                            ],
                            "minimal_support_symbols": list(root_step.get("new_input_symbols") or ()),
                            "semantic_route_selected": True,
                            "state_tree_plan": {
                                "planning_mode": "semantic_formula_route",
                                "candidate_role": "semantic_formula_route",
                                "display": " -> ".join(route_actions),
                                "expanded_display": " -> ".join(route_actions),
                                "expanded_replay_actions": list(route_actions),
                                "hybrid_chain_depth": len(route_actions) - 1,
                                "steps": semantic_steps,
                            },
                        }
                    )
                    semantic_candidate = ComputeCandidate.create(
                        construction_dsl=construction_dsl,
                        a_goal=goal,
                        b_goals=root_b_goals,
                        route="angle_to_length",
                        visual_hints_json=visual_hints_json,
                        source_problem=source_problem,
                        witness_formula_ids=tuple(sorted(formula_ids & delta)),
                        support_constants=tuple(
                            str(item.get("constant", {}).get("symbol") or "")
                            for item in root_b_events
                            if isinstance(item.get("constant"), Mapping)
                        ),
                        support_statements=structural_text,
                        action_log=route_actions,
                        discovery_debug=semantic_debug,
                    )
                    semantic_candidate = _canonicalize_candidate(
                        semantic_candidate,
                        trig_replacements=trig_replacements,
                        lifted_angle_values=lifted_angle_values,
                    )
                    candidates[semantic_candidate.candidate_id] = semantic_candidate
    return tuple(candidates[key] for key in sorted(candidates))


def _effective_candidate_role(debug: Mapping[str, Any]) -> str | None:
    """Return the role after correcting the historical root-state label bug."""

    role = debug.get("candidate_role")
    if role != "structural_prove_to_compute":
        return str(role) if role is not None else None
    origin = debug.get("hybrid_origin")
    actions = origin.get("structural_action_log") if isinstance(origin, Mapping) else ()
    if not _flatten_action_log(actions):
        return "global_compute_candidate"
    return str(role)


def _normalize_candidate_role(candidate: ComputeCandidate) -> ComputeCandidate:
    """Normalize a cached candidate before it participates in final ranking."""

    debug = candidate.discovery_debug
    if not isinstance(debug, Mapping):
        return candidate
    role = _effective_candidate_role(debug)
    if role == debug.get("candidate_role"):
        return candidate
    normalized_debug = dict(debug)
    normalized_debug["candidate_role"] = role
    plan = normalized_debug.get("state_tree_plan")
    if isinstance(plan, Mapping):
        normalized_plan = dict(plan)
        normalized_plan["candidate_role"] = role
        normalized_plan["planning_mode"] = role
        normalized_debug["state_tree_plan"] = normalized_plan
    return replace(candidate, discovery_debug=normalized_debug)


def _node_id(action_log: tuple[tuple[str, ...], ...]) -> str:
    if not action_log:
        return ROOT_NODE_ID
    encoded = json.dumps(action_log, ensure_ascii=True, separators=(",", ":"))
    return f"n_{hashlib.sha256(encoded.encode('utf-8')).hexdigest()[:10]}"


def _materialize_state(
    *,
    construction_dsl: str,
    hints: Any,
    rules_path: Path,
    state_dir: Path,
    prove_action_log: Iterable[Any],
    seed: int,
    initial_timeout: int,
    round_timeout: int,
    metric_max_attempts: int,
    metric_enabled: bool,
    probe_config: dict[str, Any] | None,
    allow_partial_ddar: bool,
    ddar_recovery_max_rounds: int,
    pre_ddar_render: Callable[[Any], None] | None = None,
    diagnostics_dir: Path | None = None,
) -> _MaterializedState:
    # The solver may recreate ``state_dir`` while compiling the problem.  B-set
    # exploration therefore passes a run-level directory here so diagnostics do
    # not turn a successful materialization into a failed exploration.
    logs_dir = diagnostics_dir or state_dir / "materialization_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    rejection_log_path = logs_dir / "derived_a_rejections.jsonl"
    rejection_log_path.parent.mkdir(parents=True, exist_ok=True)
    rejection_log_path.write_text("", encoding="utf-8")
    with (logs_dir / "stdout.txt").open(
        "w", encoding="utf-8"
    ) as stdout_handle, (logs_dir / "stderr.txt").open(
        "w", encoding="utf-8"
    ) as stderr_handle, redirect_stdout(stdout_handle), redirect_stderr(stderr_handle):
        _, _, solver = _build_solver(
            dsl_text=construction_dsl,
            hints=hints,
            rules_path=rules_path,
            run_dir=state_dir,
            seed=seed,
            metric_max_attempts=metric_max_attempts,
            metric_enabled=metric_enabled,
        )
        # The solver/precompiler may recreate its problem directory. Recreate
        # the materialization log directory after build and before the first
        # proof-graph snapshot as well as before each later snapshot.
        logs_dir.mkdir(parents=True, exist_ok=True)
        if pre_ddar_render is not None:
            pre_ddar_render(solver.proof)
        facts_before_initial_ddar = set(solver.proof.dep_graph.hyper_graph)
        _write_dependency_trace(
            logs_dir / "pre_initial_ddar_dependencies.jsonl",
            solver.proof,
            phase="pre_initial_ddar",
            action_group_index=None,
        )
        # This is deliberately DDARN, not ``solver.run``.  The latter may
        # launch goal-directed search in addition to deduction, which makes a
        # root-closure timeout depend on the original target rather than on
        # DDAR saturation.  Hybrid candidate discovery needs only the latter.
        solver.proof.matcher.update()
        initial_ddar_infos = DDARN().run(
            solver.proof,
            solver.rules,
            timeout=initial_timeout,
            goal_check_mode="none",
        )
        facts_after_initial_ddar = set(solver.proof.dep_graph.hyper_graph)
        _write_dependency_trace(
            logs_dir / "initial_ddar_new_dependencies.jsonl",
            solver.proof,
            phase="initial_ddar",
            action_group_index=None,
            statements=facts_after_initial_ddar - facts_before_initial_ddar,
        )
        ddar_runs: list[dict[str, Any]] = [
            {
                "phase": "initial",
                "action_group_index": None,
                "timeout": initial_timeout,
                "infos": dict(initial_ddar_infos),
            }
        ]

        # A non-timed-out DDARN invocation is already a saturation pass: its
        # internal loop continues after every newly materialized predicate
        # until no rule applies.  Do not rerun it merely to verify that fact.
        # Additional invocations are recovery attempts only after a timeout.
        root_ddar_fixed_point = not bool(initial_ddar_infos.get("timed_out"))
        root_recovery_count = 0
        facts_before_recovery = facts_after_initial_ddar
        while (
            not root_ddar_fixed_point
            and root_recovery_count < ddar_recovery_max_rounds
        ):
            root_recovery_count += 1
            solver.proof.matcher.update()
            recovery_infos = DDARN().run(
                solver.proof,
                solver.rules,
                timeout=round_timeout,
                goal_check_mode="none",
            )
            facts_after_recovery = set(solver.proof.dep_graph.hyper_graph)
            recovered_facts = facts_after_recovery - facts_before_recovery
            _write_dependency_trace(
                logs_dir / f"root_ddar_recovery_round_{root_recovery_count:04d}.jsonl",
                solver.proof,
                phase="root_ddar_timeout_recovery",
                action_group_index=None,
                statements=recovered_facts,
            )
            ddar_runs.append(
                {
                    "phase": "root_ddar_timeout_recovery",
                    "action_group_index": None,
                    "recovery_round": root_recovery_count,
                    "timeout": round_timeout,
                    "infos": dict(recovery_infos),
                    "new_fact_count": len(recovered_facts),
                }
            )
            root_ddar_fixed_point = not bool(recovery_infos.get("timed_out"))
            facts_before_recovery = facts_after_recovery

        if not root_ddar_fixed_point and not allow_partial_ddar:
            _write_json(logs_dir / "ddar_runs.json", ddar_runs)
            raise TimeoutError(
                "root DDAR did not finish its saturation pass while materializing hybrid state"
            )

        last_committed: tuple[dict[str, Any], ...] = ()
        last_derived_a: tuple[dict[str, Any], ...] = ()
        all_action_ddar_fixed_point = True
        for round_index, action_group in enumerate(_normalize_action_log(prove_action_log)):
            group_results: list[CandidateProbeResult] = []
            duplicate_results: list[CandidateProbeResult] = []
            semantic_known_before = _SemanticKnownBeforeIndex(solver.proof)
            for action_tokens in action_group:
                action_tuple = tuple(str(token) for token in action_tokens)
                fingerprint = proof_state_fingerprint(solver.proof)
                statement = _statement_for_tokens(solver.proof, action_tuple)
                statement_text = statement.to_str() if statement is not None else None
                if statement is not None and statement in solver.proof.dep_graph.hyper_graph:
                    result = _duplicate_probe_result(
                        tokens=action_tuple,
                        fingerprint=fingerprint,
                        statement_text=statement_text,
                    )
                elif action_tuple and action_tuple[0] == "angle3_eq":
                    # A semantic alias is useful only if the frozen symbolic
                    # state can replay it with a concrete angle-equation
                    # certificate.  Previously these actions were inserted
                    # without a probe, leaving an unclosed structural B.
                    result = probe_candidate(
                        solver.proof,
                        action_tuple,
                        config=probe_config,
                        require_numerical_check=True,
                    )
                else:
                    result = probe_candidate(
                        solver.proof,
                        action_tuple,
                        config=probe_config,
                        require_numerical_check=True,
                    )
                if result.status == CandidateStatus.PROVED:
                    group_results.append(result)
                elif result.status == CandidateStatus.DUPLICATE:
                    duplicate_results.append(result)
                else:
                    raise RuntimeError(
                        "cannot replay prove action "
                        f"{action_tokens}: status={result.status.value}"
                    )
            if not group_results:
                last_committed = tuple(
                    {
                        "statement": _statement_text_for_tokens(
                            solver.proof,
                            result.candidate_tokens,
                        ),
                        "tokens": result.candidate_tokens,
                        "predicate": result.candidate_tokens[0]
                        if result.candidate_tokens
                        else "",
                        "commit_mode": "already_materialized",
                        "probe_status": result.status.value,
                    }
                    for result in duplicate_results
                )
                last_derived_a = ()
                continue
            committed, direct_origins = _commit_proved_candidates(
                solver.proof,
                group_results,
            )
            facts_before_ddar = set(solver.proof.dep_graph.hyper_graph)
            solver.proof.matcher.update()
            ddar_infos = DDARN().run(
                solver.proof,
                solver.rules,
                timeout=round_timeout,
                goal_check_mode="none",
            )
            facts_after_round_ddar = set(solver.proof.dep_graph.hyper_graph)
            _write_dependency_trace(
                logs_dir / f"ddar_new_dependencies_round_{round_index:04d}.jsonl",
                solver.proof,
                phase="after_prove_action_group_ddar",
                action_group_index=round_index,
                statements=facts_after_round_ddar - facts_before_ddar,
            )
            ddar_runs.append(
                {
                    "phase": "after_prove_action_group",
                    "action_group_index": round_index,
                    "action_group": action_group,
                    "timeout": round_timeout,
                    "infos": dict(ddar_infos),
                }
            )
            action_ddar_fixed_point = not bool(ddar_infos.get("timed_out"))
            action_recovery_count = 0
            facts_before_recovery = facts_after_round_ddar
            while (
                not action_ddar_fixed_point
                and action_recovery_count < ddar_recovery_max_rounds
            ):
                action_recovery_count += 1
                solver.proof.matcher.update()
                recovery_infos = DDARN().run(
                    solver.proof,
                    solver.rules,
                    timeout=round_timeout,
                    goal_check_mode="none",
                )
                facts_after_recovery = set(solver.proof.dep_graph.hyper_graph)
                recovered_facts = facts_after_recovery - facts_before_recovery
                _write_dependency_trace(
                    logs_dir / f"ddar_recovery_round_{round_index:04d}_{action_recovery_count:04d}.jsonl",
                    solver.proof,
                    phase="after_prove_action_group_timeout_recovery",
                    action_group_index=round_index,
                    statements=recovered_facts,
                )
                ddar_runs.append(
                    {
                        "phase": "after_prove_action_group_timeout_recovery",
                        "action_group_index": round_index,
                        "action_group": action_group,
                        "recovery_round": action_recovery_count,
                        "timeout": round_timeout,
                        "infos": dict(recovery_infos),
                        "new_fact_count": len(recovered_facts),
                    }
                )
                action_ddar_fixed_point = not bool(recovery_infos.get("timed_out"))
                facts_before_recovery = facts_after_recovery
            facts_after_round_ddar = set(solver.proof.dep_graph.hyper_graph)
            all_action_ddar_fixed_point &= action_ddar_fixed_point
            if not action_ddar_fixed_point and not allow_partial_ddar:
                _write_json(logs_dir / "ddar_runs.json", ddar_runs)
                raise TimeoutError(
                    f"DDAR did not finish after prove action group {action_group}"
                )
            derived_a = _collect_derived_a(
                solver.proof,
                facts_before_ddar=facts_before_ddar,
                direct_origins=direct_origins,
                round_index=round_index,
                is_semantically_known_before=semantic_known_before.contains,
                allowed_predicates={
                    "cong",
                    "eqangle",
                    "angle3_eq",
                    "perp",
                    "eqratio",
                },
                rejection_log_path=rejection_log_path,
            )
            last_committed = tuple(committed)
            last_derived_a = tuple(derived_a)

        timeout_count = sum(1 for row in ddar_runs if row["infos"].get("timed_out"))
        state_semantics = (
            "full_ddar_fixpoint"
            if root_ddar_fixed_point
            and all_action_ddar_fixed_point
            else "partial_ddar_state"
        )
        _write_json(logs_dir / "ddar_runs.json", ddar_runs)
        _write_json(
            logs_dir / "state_semantics.json",
            {
                "state_semantics": state_semantics,
                "initial_ddar_timed_out": bool(initial_ddar_infos.get("timed_out")),
                "ddar_timeout_count": timeout_count,
                "root_ddar_fixed_point": root_ddar_fixed_point,
                "ddar_recovery_count": root_recovery_count,
                "ddar_recovery_max_rounds": ddar_recovery_max_rounds,
                "allow_partial_ddar": allow_partial_ddar,
            },
        )

    return _MaterializedState(
        solver=solver,
        last_committed=last_committed,
        last_derived_a=last_derived_a,
        ddar_runs=tuple(ddar_runs),
        state_semantics=state_semantics,
        initial_ddar_timed_out=bool(initial_ddar_infos.get("timed_out")),
        ddar_timeout_count=timeout_count,
    )


def _explore_b_set_on_copy(
    *,
    construction_dsl: str,
    hints: Any,
    rules_path: Path,
    state_dir: Path,
    parent_action_log: Iterable[Any],
    action_group: tuple[tuple[str, ...], ...],
    seed: int,
    initial_timeout: int,
    round_timeout: int,
    metric_max_attempts: int,
    metric_enabled: bool,
    probe_config: dict[str, Any] | None,
    allow_partial_ddar: bool,
    ddar_recovery_max_rounds: int,
    diagnostics_dir: Path,
) -> _BSetExploration:
    """Materialize a disposable child copy and run one B-set DDAR exploration."""

    normalized_parent = _normalize_action_log(parent_action_log)
    normalized_group = _action_group_key(action_group)
    materialized = _materialize_state(
        construction_dsl=construction_dsl,
        hints=hints,
        rules_path=rules_path,
        state_dir=state_dir,
        prove_action_log=(*normalized_parent, normalized_group),
        seed=seed,
        initial_timeout=initial_timeout,
        round_timeout=round_timeout,
        metric_max_attempts=metric_max_attempts,
        metric_enabled=metric_enabled,
        probe_config=probe_config,
        allow_partial_ddar=allow_partial_ddar,
        ddar_recovery_max_rounds=ddar_recovery_max_rounds,
        diagnostics_dir=diagnostics_dir,
    )
    # Keep the causal delta, including intentionally un-attributed rows, in
    # the exploration directory.  Otherwise a non-SFT-safe root-closure gap
    # is visible only as a count in the summary and its equation certificate
    # is lost from the intermediate logs.
    _write_json(state_dir / "derived_a.json", list(materialized.last_derived_a))
    _write_json(
        diagnostics_dir / "derived_a.json", list(materialized.last_derived_a)
    )
    return _BSetExploration(
        action_group=normalized_group,
        materialized=materialized,
        derived_a=materialized.last_derived_a,
        committed=materialized.last_committed,
    )


def _discover_from_state(
    compute_state: Any,
    *,
    construction_dsl: str,
    visual_hints_json: str,
    source_problem: str,
    closure_mode: str,
    closure_max_rounds: int,
    inherited_base_direct_certificates: Iterable[Mapping[str, Any]] = (),
) -> Any:
    if closure_mode == "one_round":
        return discover_compute_candidates(
            compute_state,
            construction_dsl=construction_dsl,
            visual_hints_json=visual_hints_json,
            source_problem=source_problem,
        )
    if closure_mode == "multi_round":
        return discover_compute_closure_candidates(
            compute_state,
            construction_dsl=construction_dsl,
            visual_hints_json=visual_hints_json,
            source_problem=source_problem,
            max_rounds=closure_max_rounds,
            inherited_base_direct_certificates=inherited_base_direct_certificates,
        )
    raise ValueError(f"unsupported closure_mode: {closure_mode}")


def _write_report(
    path: Path,
    *,
    result: HybridGenerationResult,
    nodes: list[HybridStateNode],
    transitions: list[ProveTransition],
) -> None:
    lines = [
        "# Hybrid Prove/Compute Generation Report",
        "",
        f"- Nodes: `{result.node_count}`",
        f"- Prove transitions: `{result.transition_count}`",
        f"- Prove samples: `{result.prove_sample_count}`",
        f"- All discovered compute candidates: `{result.compute_candidate_count_all}`",
        f"- New delta compute candidates: `{result.compute_candidate_count_new}`",
        f"- Suppressed compute candidates: `{result.suppressed_compute_candidate_count}`",
        f"- Strict compute replay accepted: `{result.compute_replay_accepted_count}`",
        f"- Strict compute replay rejected: `{result.compute_replay_rejected_count}`",
        f"- Strict compute replay errors: `{result.compute_replay_error_count}`",
        f"- Stop reason: `{result.stop_reason}`",
        f"- Elapsed: `{result.elapsed_seconds:.3f}s`",
        "",
        "## State Nodes",
        "",
        "| Node | Parent | Depth | DDAR state | DDAR timeouts | Prove candidates | Proved actions | Added formulas | All compute | New compute | Skip reason |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for node in sorted(nodes, key=lambda item: (item.depth, item.node_id)):
        lines.append(
            "| {node} | {parent} | {depth} | {semantics} | {timeouts} | {prove} | {proved} | {formula} | "
            "{all_compute} | {new_compute} | {skip} |".format(
                node=node.node_id,
                parent=node.parent_id or "-",
                depth=node.depth,
                semantics=node.state_semantics,
                timeouts=node.ddar_timeout_count,
                prove=node.prove_candidate_count,
                proved=node.proved_action_count,
                formula=len(node.formula_delta.added_formula_ids),
                all_compute=node.compute_candidate_count_all,
                new_compute=node.compute_candidate_count_new,
                skip=node.compute_skip_reason or "-",
            )
        )
    lines.extend(
        [
            "",
            "## Prove Transitions",
            "",
            "| Parent | Child | Prove chain | Source B count | Derived A count | Merged |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for transition in transitions:
        lines.append(
            f"| {transition.parent_id} | {transition.child_id} | "
            f"`{transition.chain_display or transition.action_goal}` | "
            f"{len(transition.source_b)} | {len(transition.derived_a)} | "
            f"{transition.merged_into_node_id or '-'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_FINAL_ANGLE_PRIORITY = {
    "angle3_compute": 0,
    "cos_compute": 1,
    "sin_compute": 2,
    "tan_compute": 3,
}


def _final_goal_text(candidate: ComputeCandidate) -> str:
    return candidate.a_goal.display


def _final_goal_tokens(goal_text: str) -> tuple[str, ...]:
    return tuple(str(goal_text).split())


def _final_angle_key(goal_text: str) -> tuple[str, str, str] | None:
    tokens = _final_goal_tokens(goal_text)
    if len(tokens) != 4 or tokens[0] not in _FINAL_ANGLE_PRIORITY:
        return None
    left, vertex, right = (token.casefold() for token in tokens[1:])
    endpoint0, endpoint1 = sorted((left, right))
    return vertex, endpoint0, endpoint1


def _final_angle_goal_aliases(goal_text: str) -> tuple[str, ...]:
    """Return both endpoint orders for one non-directed angle quantity."""

    tokens = _final_goal_tokens(goal_text)
    if len(tokens) != 4 or tokens[0] not in _FINAL_ANGLE_PRIORITY:
        return (str(goal_text),) if str(goal_text) else ()
    forward = " ".join(tokens)
    reverse = " ".join((tokens[0], tokens[3], tokens[2], tokens[1]))
    return _final_unique_chain((forward, reverse))


def _final_angle_key_from_symbol(symbol: str | None) -> tuple[str, str, str] | None:
    if not symbol:
        return None
    parts = tuple(part for part in str(symbol).split("__") if part)
    if len(parts) != 4 or parts[0] not in {"ANG3", "ANGLE3", "SIN", "COS", "TAN"}:
        return None
    prefix = {
        "ANG3": "angle3_compute",
        "ANGLE3": "angle3_compute",
        "SIN": "sin_compute",
        "COS": "cos_compute",
        "TAN": "tan_compute",
    }[parts[0]]
    return _final_angle_key(prefix + " " + " ".join(parts[1:4]))


def _final_is_trig_goal(goal_text: str) -> bool:
    tokens = _final_goal_tokens(goal_text)
    return bool(tokens and tokens[0] in {"sin_compute", "cos_compute", "tan_compute"})


def _final_is_angle_goal(goal_text: str) -> bool:
    tokens = _final_goal_tokens(goal_text)
    return bool(tokens and tokens[0] in _FINAL_ANGLE_PRIORITY)


def _final_is_topology_only_angle_candidate(candidate: ComputeCandidate) -> bool:
    goal = candidate.a_goal.display
    if not _final_is_angle_goal(goal):
        return False
    ancestors = candidate_formula_ancestors(candidate)
    if not ancestors:
        return False
    return all(
        formula_id.startswith("angle3_topology:")
        or formula_id == "angle_to_trig"
        for formula_id in ancestors
    )


def _final_is_direct_angle_support_candidate(candidate: ComputeCandidate) -> bool:
    """Return whether a topology bridge is a usable angle teaching move.

    Topology-only angle rows used to be removed wholesale because many of them
    were duplicate solver artefacts.  That also removed genuine one-step
    bridges such as ``sin(∠ABD)=sin(∠ABO)``.  Keep only a narrow, auditable
    class here: one angle3 input, one direct angle/trig bridge formula, and no
    self-reference.  The dynamic teaching planner still validates the complete
    recursive dependency graph (including cycle rejection) before the row can
    be exported.
    """

    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    if debug.get("candidate_role") != "support_plan":
        return False
    if not _final_is_angle_goal(candidate.a_goal.display):
        return False
    b_goals = tuple(candidate.b_goals or ())
    if len(b_goals) != 1:
        return False
    if b_goals[0].domain != "angle3":
        return False
    if b_goals[0].display == candidate.a_goal.display:
        return False
    core_formula = debug.get("core_formula")
    if not isinstance(core_formula, Mapping):
        return False
    formula_name = str(core_formula.get("formula_name") or "")
    if formula_name not in {"angle3_eq", "angle3_supp", "trig_alias"}:
        return False
    equation = str(core_formula.get("equation") or "")
    return bool(equation)


def _final_dataset_candidate_score(candidate: ComputeCandidate) -> tuple[Any, ...]:
    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else {}
    if not isinstance(plan, Mapping):
        plan = {}
    role = debug.get("candidate_role") if isinstance(debug, Mapping) else None
    has_prove_prefix = bool(_final_structural_prefix(candidate))
    direct_structural_length_feedback = (
        _final_candidate_is_direct_structural_length_feedback(candidate)
    )
    direct_right_triangle_length_output = (
        _final_candidate_is_direct_right_triangle_length_output(candidate)
    )
    local_structural_length_affine = (
        candidate.a_goal.domain == "length"
        and role == "support_plan"
        and isinstance(debug.get("core_formula"), Mapping)
        and str(debug["core_formula"].get("formula_name") or "") == "length_affine"
    )
    direct_angle_support = _final_is_direct_angle_support_candidate(candidate)
    role_rank = {
        "compressed_equation_system": 0,
        "direct_structural_length_feedback": 0,
        "direct_right_triangle_length_output": 0,
        "local_structural_length_affine": 1,
        # A direct angle equality is a genuine teaching bridge, not merely a
        # solver-side support row.  Prefer it to an indirect global numeric
        # reconstruction when both solve the same A-goal.
        "direct_angle_support": 2,
        "structural_prove_to_compute": 2,
        # A formula-level route retains explicit cross-domain boundaries and
        # is ranked ahead of a numerically equivalent global residual route.
        # It is still behind direct structural feedback and proof-derived
        # candidates above.
        "semantic_formula_route": 2,
        "global_compute_candidate": 3,
        "sample_candidate": 3,
        "support_plan": 4,
    }.get(
        "direct_structural_length_feedback"
        if direct_structural_length_feedback
        else "direct_right_triangle_length_output"
        if direct_right_triangle_length_output
        else "local_structural_length_affine"
        if local_structural_length_affine
        else "direct_angle_support"
        if direct_angle_support
        else str(role),
        3,
    )
    prefix_rank = 0 if has_prove_prefix else 1
    depth = (
        plan.get("hybrid_chain_depth")
        or plan.get("thought_depth")
        or max(0, len(candidate.action_log) - 1)
    )
    return (
        role_rank,
        prefix_rank,
        depth,
        len(candidate.b_goals),
        len(candidate.action_log),
        candidate.route,
        candidate.candidate_id,
    )


def _contains_direct_length_feedback_formula(value: Any) -> bool:
    try:
        text = json.dumps(_jsonable(value), ensure_ascii=True)
    except Exception:
        text = str(value)
    return "pythagorean:" in text or "right_triangle_" in text


def _debug_has_direct_pythagorean_action_event(debug: Mapping[str, Any]) -> bool:
    for event in debug.get("action_events") or ():
        if not isinstance(event, Mapping):
            continue
        witness = str(event.get("witness_formula_id") or "")
        if witness.startswith("pythagorean:"):
            return True
        for formula_id in event.get("support_formula_ids") or ():
            if str(formula_id).startswith("pythagorean:"):
                return True
    return False


def _formula_ids_contain_right_triangle_or_pythagorean(value: Any) -> bool:
    try:
        text = json.dumps(_jsonable(value), ensure_ascii=True)
    except Exception:
        text = str(value)
    return "pythagorean:" in text or "right_triangle_" in text


def _debug_has_right_triangle_length_target(debug: Mapping[str, Any]) -> bool:
    target = debug.get("target_event")
    if not isinstance(target, Mapping):
        return False
    return _formula_ids_contain_right_triangle_or_pythagorean(
        {
            "witness_formula_id": target.get("witness_formula_id"),
            "support_formula_ids": target.get("support_formula_ids"),
        }
    )


def _debug_is_direct_structural_length_feedback(
    *,
    goal: str,
    debug: Mapping[str, Any],
    has_prove_prefix: bool,
) -> bool:
    if not has_prove_prefix or not _final_is_length_goal(goal):
        return False
    if debug.get("candidate_role") != "support_plan":
        return False
    core_formula = debug.get("core_formula")
    if not isinstance(core_formula, Mapping):
        return False
    if str(core_formula.get("formula_name") or "") != "length_affine":
        return False
    if not _formula_ids_contain_right_triangle_or_pythagorean(debug.get("action_events")):
        return False
    return True


def _final_candidate_is_direct_structural_length_feedback(
    candidate: ComputeCandidate,
) -> bool:
    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    return _debug_is_direct_structural_length_feedback(
        goal=candidate.a_goal.display,
        debug=debug,
        has_prove_prefix=bool(_final_structural_prefix(candidate)),
    )


def _final_candidate_is_direct_right_triangle_length_output(
    candidate: ComputeCandidate,
) -> bool:
    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    return (
        bool(_final_structural_prefix(candidate))
        and _final_is_length_goal(candidate.a_goal.display)
        and _debug_has_right_triangle_length_target(debug)
    )


def _final_dataset_candidate_key(candidate: ComputeCandidate) -> tuple[Any, ...]:
    return (candidate.a_goal.display,)


def _final_candidate_is_useful(candidate: ComputeCandidate) -> bool:
    goal = candidate.a_goal.display
    tokens = _final_goal_tokens(goal)
    if not tokens:
        return False
    if (
        _final_is_topology_only_angle_candidate(candidate)
        and not _final_is_direct_angle_support_candidate(candidate)
    ):
        return False
    # A standalone trig value for the same geometric angle is usually a display
    # duplicate of angle3_compute in the final dataset.  Trig can still appear
    # inside a chain when it is genuinely needed by a retained target.
    if _final_is_trig_goal(goal):
        return False
    role = (
        candidate.discovery_debug.get("candidate_role")
        if isinstance(candidate.discovery_debug, Mapping)
        else None
    )
    if (
        role == "support_plan"
        and candidate.a_goal.domain in {"angle3", "trig"}
        and not _final_is_direct_angle_support_candidate(candidate)
    ):
        return False
    return True


def _final_structural_prefix(candidate: ComputeCandidate) -> tuple[str, ...]:
    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    origin = debug.get("hybrid_origin") if isinstance(debug, Mapping) else {}
    plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else {}
    actions = (
        origin.get("structural_action_log")
        if isinstance(origin, Mapping) and origin.get("structural_action_log")
        else debug.get("structural_prove_actions")
        if isinstance(debug, Mapping) and debug.get("structural_prove_actions")
        else plan.get("structural_prove_actions")
        if isinstance(plan, Mapping)
        else ()
    )
    prefix: list[str] = []
    if isinstance(actions, (list, tuple)):
        for raw_action in actions:
            if isinstance(raw_action, (list, tuple)):
                text = " ".join(str(token) for token in raw_action)
                if text:
                    prefix.append(f"prove {text}")
    return tuple(prefix)


def _final_compute_actions(candidate: ComputeCandidate) -> tuple[str, ...]:
    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else {}
    if not isinstance(plan, Mapping):
        plan = {}
    raw_actions = (
        plan.get("expanded_replay_actions")
        or candidate.action_log
        or (*[goal.display for goal in candidate.b_goals], candidate.a_goal.display)
    )
    actions: list[str] = []
    seen: set[str] = set()
    for raw_action in raw_actions:
        action = str(raw_action)
        if not action or action in seen:
            continue
        seen.add(action)
        actions.append(action)
    if candidate.a_goal.display not in seen:
        actions.append(candidate.a_goal.display)
    return tuple(actions)


def _final_chain(candidate: ComputeCandidate) -> tuple[str, ...]:
    return (*_final_structural_prefix(candidate), *_final_compute_actions(candidate))


def _final_dataset_record(candidate: ComputeCandidate, *, node_id: str) -> dict[str, Any]:
    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else {}
    if not isinstance(plan, Mapping):
        plan = {}
    target_event = debug.get("target_event") if isinstance(debug, Mapping) else {}
    target_support_formula_ids = ()
    if isinstance(target_event, Mapping):
        raw_support_formula_ids = target_event.get("support_formula_ids")
        if isinstance(raw_support_formula_ids, Iterable) and not isinstance(
            raw_support_formula_ids,
            (str, bytes),
        ):
            target_support_formula_ids = tuple(str(item) for item in raw_support_formula_ids)
    chain = _final_chain(candidate)
    replay_b_goals = tuple(
        item
        for item in chain
        if _final_is_compute_goal(item) and item != candidate.a_goal.display
    )
    structural_b_goals = _final_structural_prefix(candidate)
    # The public B field denotes the intervention boundary.  Keep numerical
    # replay prerequisites separately: exposing a downstream lcompute as B
    # erased the prove action that actually changed the DDAR state.
    display_b_goals = structural_b_goals or tuple(
        goal.display for goal in candidate.b_goals
    )
    return {
        "id": candidate.candidate_id,
        "node_id": node_id,
        "type": "compute",
        "a_goal": candidate.a_goal.display,
        "b_goals": list(display_b_goals),
        "route": candidate.route,
        "chain": list(chain),
        "chain_display": " -> ".join(chain),
        "teaching_node_count": len(chain),
        "chain_depth": max(0, len(chain) - 1),
        "replay_b_goals": list(replay_b_goals),
        "replay_chain": list(chain),
        "replay_chain_display": " -> ".join(chain),
        "replay_chain_depth": max(0, len(chain) - 1),
        "witness_formula_ids": list(
            target_support_formula_ids or candidate.witness_formula_ids
        ),
        "support_constants": list(candidate.support_constants),
        "support_statements": list(candidate.support_statements),
        "candidate_role": debug.get("candidate_role"),
        "planning_mode": plan.get("planning_mode"),
        "raw_teaching_depth": max(0, len(chain) - 1),
        "difficulty_depth": None,
        "discounted_transition_count": 0,
        "discounted_transitions": [],
        "raw_candidate": candidate.to_dict(),
    }


def _final_goal_representation_key(goal: str | None) -> tuple[str, tuple[str, str, str]] | None:
    """Return the geometric quantity represented by an angle/trig goal."""

    if not goal:
        return None
    tokens = _final_goal_tokens(str(goal))
    if len(tokens) != 4 or tokens[0] not in _FINAL_ANGLE_PRIORITY:
        return None
    angle_key = _final_angle_key(str(goal))
    if angle_key is None:
        return None
    family = "angle3" if tokens[0] == "angle3_compute" else "trig"
    return family, angle_key


def _final_representation_transition_kind(edge: Mapping[str, Any]) -> str | None:
    """Classify only genuine representation changes.

    A relation between two different geometric angles is a real geometric
    inference, even when its internal formula is named ``angle3_topology``.
    It must not be discounted merely because the formula family contains the
    word ``topology``.  A topology edge is discountable only when its two
    endpoints are explicitly marked as the same-angle alias (or normalize to
    the same three-point angle).
    """

    output = str(edge.get("output") or "")
    inputs = tuple(str(item) for item in edge.get("inputs") or () if str(item))
    if len(inputs) != 1:
        return None
    output_key = _final_goal_representation_key(output)
    input_key = _final_goal_representation_key(inputs[0])
    if output_key is None or input_key is None:
        return None
    core_formula = edge.get("core_formula")
    formula_name = ""
    formula_id = ""
    metadata: Mapping[str, Any] = {}
    if isinstance(core_formula, Mapping):
        formula_name = str(core_formula.get("formula_name") or "").lower()
        formula_id = str(core_formula.get("formula_id") or "").lower()
        raw_metadata = core_formula.get("metadata")
        if isinstance(raw_metadata, Mapping):
            metadata = raw_metadata
    formula_text = f"{formula_name} {formula_id}"
    if (
        output_key[0] == input_key[0] == "angle3"
        and output_key == input_key
        and (
            str(metadata.get("representation_role") or "").lower()
            in {"same_angle_alias", "angle_representation_alias"}
            or any(
                token in formula_text
                for token in (
                    "angle3_eq",
                    "angle3_topology",
                    "same_ray",
                    "opposite_ray",
                )
            )
        )
    ):
        return "angle_topology_alias"
    if (
        output_key[1] == input_key[1]
        and output_key[0] != input_key[0]
        and any(token in formula_text for token in ("angle_to_trig", "trig_to_angle3", "trig_alias"))
    ):
        return "angle_trig_representation"
    return None


def _final_teaching_difficulty_metrics(
    teaching_graph: Mapping[str, Any] | None,
    teaching_chain: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compute the requested teaching-chain node difficulty.

    The metric is the number of unique teaching-chain nodes minus the number
    of explicitly discountable representation transitions.  The DAG is still
    used to validate the plan and to retain a diagnostic raw depth, but its
    critical-path depth is not used as the difficulty value.
    """
    metric_name = "teaching_chain_nodes_minus_discounted_transitions_v1"

    if not isinstance(teaching_graph, Mapping):
        return {
            "status": "missing_graph",
            "metric_name": metric_name,
            "teaching_chain_node_count": None,
            "raw_depth": None,
            "difficulty_depth": None,
            "discounted_transition_count": 0,
            "discounted_transitions": [],
        }
    if teaching_graph.get("cycle_detected") or teaching_graph.get("invalid_plan"):
        return {
            "status": "invalid_plan",
            "metric_name": metric_name,
            "teaching_chain_node_count": None,
            "raw_depth": None,
            "difficulty_depth": None,
            "discounted_transition_count": 0,
            "discounted_transitions": [],
        }
    edges = [
        edge
        for edge in teaching_graph.get("hyperedges") or ()
        if isinstance(edge, Mapping) and edge.get("output")
    ]
    if not edges:
        root = str(teaching_graph.get("root") or "")
        chain_source = (
            teaching_chain
            if teaching_chain is not None
            else teaching_graph.get("teaching_order")
            or (
                item
                for layer in teaching_graph.get("topological_layers") or ()
                for item in layer
            )
        )
        chain = tuple(dict.fromkeys(str(item) for item in chain_source if str(item)))
        return {
            "status": "ok",
            "metric_name": metric_name,
            "teaching_chain_node_count": len(chain),
            "raw_depth": 0 if root else None,
            "difficulty_depth": max(0, len(chain)),
            "discounted_transition_count": 0,
            "discounted_transitions": [],
        }

    raw_depth_by_goal: dict[str, int] = {}
    unresolved = list(edges)
    discounted: list[dict[str, Any]] = []
    derived_outputs = {
        str(edge.get("output") or "")
        for edge in edges
        if str(edge.get("output") or "")
    }
    for _ in range(len(edges) + 1):
        progress = False
        remaining: list[Mapping[str, Any]] = []
        for edge in unresolved:
            output = str(edge.get("output") or "")
            inputs = tuple(str(item) for item in edge.get("inputs") or () if str(item))
            if any(item not in raw_depth_by_goal for item in inputs):
                # An input not present as a derived output is a mounted leaf.
                unknown_derived = any(
                    item in derived_outputs
                    and item not in raw_depth_by_goal
                    for item in inputs
                )
                if unknown_derived:
                    remaining.append(edge)
                    continue
            raw_input_depth = max((raw_depth_by_goal.get(item, 0) for item in inputs), default=0)
            transition_kind = _final_representation_transition_kind(edge)
            raw_depth_by_goal[output] = max(
                raw_depth_by_goal.get(output, 0), raw_input_depth + 1
            )
            if transition_kind:
                discounted.append(
                    {
                        "output": output,
                        "inputs": list(inputs),
                        "kind": transition_kind,
                    }
                )
            progress = True
        unresolved = remaining
        if not unresolved or not progress:
            break
    if unresolved:
        return {
            "status": "cycle_or_unresolved",
            "metric_name": metric_name,
            "teaching_chain_node_count": None,
            "raw_depth": None,
            "difficulty_depth": None,
            "discounted_transition_count": 0,
            "discounted_transitions": [],
        }
    root = str(teaching_graph.get("root") or "")
    chain_source = (
        teaching_chain
        if teaching_chain is not None
        else teaching_graph.get("teaching_order")
        or (
            item
            for layer in teaching_graph.get("topological_layers") or ()
            for item in layer
        )
    )
    chain = tuple(dict.fromkeys(str(item) for item in chain_source if str(item)))
    chain_set = set(chain)
    discounted = [
        item
        for item in discounted
        if item.get("output") in chain_set
        and all(
            not str(input_goal) or str(input_goal) in chain_set
            for input_goal in item.get("inputs") or ()
        )
    ]
    return {
        "status": "ok",
        "metric_name": metric_name,
        "teaching_chain_node_count": len(chain),
        "raw_depth": raw_depth_by_goal.get(root, max(raw_depth_by_goal.values(), default=0)),
        "difficulty_depth": max(0, len(chain) - len(discounted)),
        "discounted_transition_count": len(discounted),
        "discounted_transitions": discounted,
    }


def _final_unique_chain(items: Iterable[str]) -> tuple[str, ...]:
    chain: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item)
        if not text or text in seen:
            continue
        seen.add(text)
        chain.append(text)
    return tuple(chain)


def _final_is_compute_goal(goal: str) -> bool:
    tokens = _final_goal_tokens(goal)
    return bool(tokens) and tokens[0].endswith("compute")


def _final_is_teaching_goal(goal: str) -> bool:
    """Return whether text names a persisted compute/prove teaching node."""

    if _final_is_compute_goal(goal):
        return True
    tokens = _final_goal_tokens(goal)
    return bool(tokens) and (
        (tokens[0] == "prove" and len(tokens) >= 2)
        or (tokens[0] == "derive" and len(tokens) >= 2)
    )


def _final_is_length_goal(goal: str) -> bool:
    tokens = _final_goal_tokens(goal)
    return len(tokens) == 3 and tokens[0] == "lcompute"


def _final_is_area_goal(goal: str) -> bool:
    tokens = _final_goal_tokens(goal)
    return len(tokens) >= 2 and tokens[0] == "scompute"


def _final_length_pair(goal: str) -> frozenset[str] | None:
    tokens = _final_goal_tokens(goal)
    if len(tokens) == 3 and tokens[0] == "lcompute":
        return frozenset((tokens[1], tokens[2]))
    return None


def _final_triangle_points(goal: str) -> frozenset[str] | None:
    tokens = _final_goal_tokens(goal)
    if len(tokens) == 5 and tokens[0] == "scompute" and tokens[1] == "triangle":
        return frozenset(tokens[2:5])
    return None


def _final_target_event(record: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    event = debug.get("target_event") if isinstance(debug, Mapping) else None
    return event if isinstance(event, Mapping) else {}


def _final_event_goal(event: Mapping[str, Any]) -> str | None:
    constant = event.get("constant") if isinstance(event, Mapping) else None
    goal = constant.get("compute_goal") if isinstance(constant, Mapping) else None
    return str(goal) if goal else None


def _final_event_symbol(event: Mapping[str, Any]) -> str | None:
    constant = event.get("constant") if isinstance(event, Mapping) else None
    symbol = constant.get("symbol") if isinstance(constant, Mapping) else None
    return str(symbol) if symbol else None


def _final_event_materialization_symbols(event: Mapping[str, Any]) -> tuple[str, ...]:
    """Return inputs that must precede this event in a replay chain.

    Older artifacts only have ``effective_input_symbols``.  New artifacts
    distinguish numeric materialization inputs from structural DDAR evidence;
    keep this compatibility boundary in one place.
    """

    raw = (
        event.get("teaching_input_symbols")
        or event.get("materialization_input_symbols")
        or event.get("effective_input_symbols")
        or ()
    )
    return tuple(str(item) for item in raw if str(item))


def _final_event_teaching_rank(event: Mapping[str, Any]) -> tuple[int, int, str, str]:
    """Return a stable preference order for alternative events of one goal.

    Closure intentionally retains every valid algebraic route.  Export must not
    therefore depend on insertion order: a late trig inversion is usually a
    longer teaching explanation than a direct angle constant, a triangle-sum
    step, or a certified three-point-angle relation.  This rank is deliberately
    local; recursive expansion below still validates all materialized inputs.
    """

    names: list[str] = []
    for evidence in event.get("presentation_evidence") or ():
        if isinstance(evidence, Mapping):
            names.append(
                str(
                    evidence.get("formula_name")
                    or evidence.get("formula_id")
                    or ""
                ).lower()
            )
    joined = " ".join(names)
    if "angle3_const" in joined or "angle3_value" in joined:
        priority = 0
    elif any(
        token in joined
        for token in (
            "triangle_sum",
            "angle3_eq",
            "angle3_linear_pair",
            "angle3_supp",
        )
    ):
        priority = 1
    elif "angle_to_" in joined or "trig_alias" in joined:
        priority = 2
    elif "trig_to_angle3" in joined:
        priority = 4
    else:
        priority = 3
    return (
        priority,
        len(_final_event_materialization_symbols(event)),
        str(event.get("event_id") or ""),
        joined,
    )


def _final_goal_from_symbol(symbol: str, symbol_to_goal: Mapping[str, str]) -> str | None:
    if symbol in symbol_to_goal:
        return symbol_to_goal[symbol]
    parts = tuple(part for part in str(symbol).split("__") if part)
    if len(parts) >= 3 and parts[0] == "LEN":
        return "lcompute " + " ".join(parts[1:3])
    if len(parts) >= 4 and parts[0] in {"ANG3", "ANGLE3"}:
        return "angle3_compute " + " ".join(parts[1:4])
    if len(parts) >= 4 and parts[0] in {"SIN", "COS", "TAN"}:
        prefix = {
            "SIN": "sin_compute",
            "COS": "cos_compute",
            "TAN": "tan_compute",
        }[parts[0]]
        return prefix + " " + " ".join(parts[1:4])
    if len(parts) >= 3 and parts[0] == "AREA":
        return "scompute " + " ".join(parts[1:])
    return None


def _final_symbol_for_goal(goal: str) -> str | None:
    tokens = _final_goal_tokens(goal)
    if len(tokens) == 3 and tokens[0] == "lcompute":
        return "LEN__" + "__".join(tokens[1:3])
    if len(tokens) == 4 and tokens[0] == "angle3_compute":
        return "ANG3__" + "__".join(tokens[1:4])
    if len(tokens) == 4 and tokens[0] in {"sin_compute", "cos_compute", "tan_compute"}:
        prefix = {
            "sin_compute": "SIN",
            "cos_compute": "COS",
            "tan_compute": "TAN",
        }[tokens[0]]
        return prefix + "__" + "__".join(tokens[1:4])
    if len(tokens) >= 3 and tokens[0] == "scompute":
        return "AREA__" + "__".join(tokens[1:])
    return None


def _final_same_angle3_goal_for_trig(goal: str) -> str | None:
    tokens = _final_goal_tokens(goal)
    if len(tokens) == 4 and tokens[0] in {
        "sin_compute",
        "cos_compute",
        "tan_compute",
    }:
        return "angle3_compute " + " ".join(tokens[1:4])
    return None


def _final_unordered_length_goal_key(goal: str) -> tuple[str, str] | None:
    tokens = _final_goal_tokens(goal)
    if len(tokens) != 3 or tokens[0] != "lcompute":
        return None
    return tuple(sorted((tokens[1], tokens[2])))


def _final_unordered_length_symbol_key(symbol: str | None) -> tuple[str, str] | None:
    if not symbol:
        return None
    parts = tuple(part for part in str(symbol).split("__") if part)
    if len(parts) != 3 or parts[0] != "LEN":
        return None
    return tuple(sorted((parts[1], parts[2])))


def _final_unordered_length_goal_mounted(
    goal: str,
    symbol: str | None,
    *,
    mounted_known_symbols: set[str],
    mounted_known_goals: set[str],
) -> bool:
    goal_key = _final_unordered_length_goal_key(goal)
    symbol_key = _final_unordered_length_symbol_key(symbol)
    target_key = goal_key or symbol_key
    if target_key is None:
        return False
    return any(
        _final_unordered_length_goal_key(known_goal) == target_key
        for known_goal in mounted_known_goals
    ) or any(
        _final_unordered_length_symbol_key(known_symbol) == target_key
        for known_symbol in mounted_known_symbols
    )


def _final_angle_alias_mounted(
    goal: str,
    *,
    mounted_known_symbols: set[str],
    mounted_known_goals: set[str],
) -> bool:
    tokens = _final_goal_tokens(goal)
    if len(tokens) != 4 or tokens[0] not in {
        "angle3_compute",
        "sin_compute",
        "cos_compute",
        "tan_compute",
    }:
        return False
    target_key = _final_angle_key(goal)
    if target_key is not None:
        if any(_final_angle_key(known_goal) == target_key for known_goal in mounted_known_goals):
            return True
        if any(
            _final_angle_key_from_symbol(known_symbol) == target_key
            for known_symbol in mounted_known_symbols
        ):
            return True
    angle_goal = "angle3_compute " + " ".join(tokens[1:4])
    angle_symbol = "ANG3__" + "__".join(tokens[1:4])
    if angle_goal in mounted_known_goals or angle_symbol in mounted_known_symbols:
        return True
    for prefix in ("SIN", "COS", "TAN"):
        symbol = prefix + "__" + "__".join(tokens[1:4])
        if symbol in mounted_known_symbols:
            return True
    return False


def _final_goal_is_mounted(
    goal: str,
    *,
    symbol: str | None,
    mounted_known_symbols: set[str],
    mounted_known_goals: set[str],
) -> bool:
    if goal in mounted_known_goals:
        return True
    if symbol and symbol in mounted_known_symbols:
        return True
    goal_symbol = _final_symbol_for_goal(goal)
    if goal_symbol and goal_symbol in mounted_known_symbols:
        return True
    if _final_unordered_length_goal_mounted(
        goal,
        symbol or goal_symbol,
        mounted_known_symbols=mounted_known_symbols,
        mounted_known_goals=mounted_known_goals,
    ):
        return True
    return _final_angle_alias_mounted(
        goal,
        mounted_known_symbols=mounted_known_symbols,
        mounted_known_goals=mounted_known_goals,
    )


def _final_candidate_debug_events(record: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    if not isinstance(debug, Mapping):
        return ()
    events: list[Mapping[str, Any]] = []
    target = debug.get("target_event")
    if isinstance(target, Mapping):
        events.append(target)
    for event in debug.get("action_events") or ():
        if isinstance(event, Mapping):
            events.append(event)
    # Compressed candidates keep solver-internal bridge events here.  They
    # are not replay actions, but they are the audited intermediate quantities
    # needed by the final provenance/teaching chain.
    for event in debug.get("explanation_events") or ():
        if isinstance(event, Mapping):
            events.append(event)
    plan = debug.get("state_tree_plan")
    if isinstance(plan, Mapping):
        for field_name in ("expanded_steps", "steps"):
            for step in plan.get(field_name) or ():
                if not isinstance(step, Mapping):
                    continue
                event = step.get("a_event")
                if isinstance(event, Mapping):
                    events.append(event)
                for event in step.get("b_events") or ():
                    if isinstance(event, Mapping):
                        events.append(event)
    return tuple(events)


def _final_intervention_events_from_payload(
    intervention: Mapping[str, Any],
) -> tuple[Mapping[str, Any], ...]:
    events: list[Mapping[str, Any]] = []
    baseline = intervention.get("baseline")
    if isinstance(baseline, Mapping):
        events.extend(
            {
                **event,
                "_final_context_branch": "baseline",
            }
            for event in baseline.get("events") or ()
            if isinstance(event, Mapping)
        )
    branches = intervention.get("branches")
    if isinstance(branches, Mapping):
        for branch_name, branch in branches.items():
            if not isinstance(branch, Mapping):
                continue
            events.extend(
                {
                    **event,
                    "_final_context_branch": str(branch_name),
                }
                for event in branch.get("events") or ()
                if isinstance(event, Mapping)
            )
    dedup: dict[str, Mapping[str, Any]] = {}
    for event in events:
        context_branch = str(event.get("_final_context_branch") or "")
        key = (
            context_branch + "::" + str(event.get("event_id") or "")
            or _final_event_symbol(event)
            or _final_event_goal(event)
        )
        if key:
            dedup.setdefault(key, event)
    return tuple(dedup.values())


def _final_record_graph_events(
    record: Mapping[str, Any],
) -> tuple[Mapping[str, Any], ...]:
    events: list[Mapping[str, Any]] = []
    context = record.get("_final_event_context")
    if isinstance(context, Mapping):
        events.extend(
            event for event in context.get("events") or () if isinstance(event, Mapping)
        )
    # Mounted intervention events contain the complete solver-side event
    # records.  Prefer them over the abbreviated action events persisted in a
    # candidate; the latter often omit support_event_ids.
    events.extend(_final_candidate_debug_events(record))
    dedup: dict[str, Mapping[str, Any]] = {}
    for event in events:
        context_branch = str(event.get("_final_context_branch") or "")
        key = (
            context_branch + "::" + str(event.get("event_id") or "")
            or _final_event_symbol(event)
            or _final_event_goal(event)
        )
        if key:
            dedup.setdefault(key, event)
    return tuple(dedup.values())


def _final_record_replay_chain(record: Mapping[str, Any]) -> tuple[str, ...]:
    """Recover the actions that must actually be replayed for a candidate.

    Older final files stored a recursively rewritten chain in ``raw_chain``.
    Prefer the candidate's persisted action log when refreshing such files;
    that log is the authoritative external B-set submitted to the solver.
    """
    rewrite = record.get("chain_rewrite") if isinstance(record, Mapping) else None
    stored = record.get("replay_chain") if isinstance(record, Mapping) else None
    if (
        isinstance(rewrite, Mapping)
        and rewrite.get("mode") == "replay_and_provenance_v2"
        and isinstance(stored, (list, tuple))
        and stored
        and not bool(record.get("_force_rebuild_replay_chain"))
    ):
        return _final_unique_chain(str(item) for item in stored)

    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else None
    if not isinstance(plan, Mapping):
        plan = {}
    raw_actions = (
        plan.get("expanded_replay_actions")
        or (raw.get("action_log") if isinstance(raw, Mapping) else None)
        or (
            [str(item.get("display")) for item in raw.get("b_goals") or () if isinstance(item, Mapping)]
            + [str(record.get("a_goal") or "")]
            if isinstance(raw, Mapping)
            else [str(record.get("a_goal") or "")]
        )
    )
    actions = _final_unique_chain(str(item) for item in raw_actions if str(item))
    goal = str(record.get("a_goal") or "")
    if goal and goal not in actions:
        actions = (*actions, goal)
    original = tuple(
        str(item)
        for item in (record.get("raw_chain") or record.get("chain") or ())
        if str(item)
    )
    prefix = tuple(item for item in original if item.startswith("prove "))
    return _final_unique_chain((*prefix, *actions))


def _final_record_provenance_chain(
    record: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return the full event-DAG explanation for one compute target.

    ``raw_chain``/``action_log`` are the actions submitted to base_newclid.  A
    target event can have additional solver-internal parents in
    ``support_event_ids`` or ``effective_input_symbols``.  Those parents are
    useful for explanation, but they are not automatically external B goals.
    Keep the two notions separate here.
    """

    target = _final_target_event(record)
    graph_events = _final_record_graph_events(record)
    by_id: dict[tuple[str, str], Mapping[str, Any]] = {}
    by_symbol: dict[tuple[str, str], Mapping[str, Any]] = {}
    by_goal: dict[tuple[str, str], Mapping[str, Any]] = {}
    branch_names: set[str] = set()
    for event in graph_events:
        branch = str(event.get("_final_context_branch") or event.get("branch") or "")
        branch_names.add(branch)
        event_id = event.get("event_id")
        symbol = _final_event_symbol(event)
        goal = _final_event_goal(event)
        if event_id:
            by_id.setdefault((branch, str(event_id)), event)
        if symbol:
            by_symbol.setdefault((branch, symbol), event)
        if goal:
            by_goal.setdefault((branch, goal), event)

    target_id = str(target.get("event_id") or "")
    target_branch = str(target.get("_final_context_branch") or target.get("branch") or "")
    record_goal = str(record.get("a_goal") or "")
    # Candidate caches from older runs can contain a target_event whose event
    # id was reused by another closure branch, or whose serialized constant
    # no longer matches a_goal.  The candidate goal is the authoritative
    # target; use the branch-local goal index before falling back to id.
    target = (
        by_goal.get((target_branch, record_goal))
        or by_id.get((target_branch, target_id), target)
    )
    target_goal = _final_event_goal(target) or record_goal

    ordered: list[str] = []
    visited: set[str] = set()

    def visit(event: Mapping[str, Any]) -> None:
        branch = str(event.get("_final_context_branch") or event.get("branch") or target_branch)
        event_id = str(event.get("event_id") or "")
        symbol = _final_event_symbol(event) or ""
        goal = _final_event_goal(event) or ""
        key = event_id or symbol or goal
        if not key or key in visited:
            return
        visited.add(key)

        for parent_id in event.get("support_event_ids") or ():
            parent = by_id.get((branch, str(parent_id)))
            if parent is not None:
                visit(parent)
        for input_symbol in _final_event_materialization_symbols(event):
            parent = by_symbol.get((branch, str(input_symbol)))
            if parent is not None:
                visit(parent)
        if goal:
            ordered.append(goal)

    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    if isinstance(debug, Mapping):
        for event in debug.get("action_events") or ():
            if isinstance(event, Mapping):
                event_goal = _final_event_goal(event)
                event_branch = str(event.get("_final_context_branch") or event.get("branch") or target_branch)
                mapped = by_goal.get((event_branch, event_goal or ""), event)
                visit(mapped)

    visit(target)

    # Preserve an externally required action that has no persisted event
    # record, while never inventing internal dependencies.
    replay_chain = _final_record_replay_chain(record)
    for item in replay_chain:
        if item == target_goal or item.startswith("prove "):
            continue
        if _final_is_compute_goal(item) and item not in ordered:
            ordered.insert(0, item)
    if target_goal and target_goal not in ordered:
        ordered.append(target_goal)
    return _final_unique_chain(ordered)


def _final_record_support_goals(
    record: Mapping[str, Any],
    *,
    goal_set: set[str],
    event_id_to_goal: Mapping[str, str],
    symbol_to_goal: Mapping[str, str],
) -> tuple[str, ...]:
    target_goal = str(record.get("a_goal") or "")
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    target_event = _final_target_event(record)
    goals: list[str] = []

    for event_id in target_event.get("support_event_ids") or ():
        goal = event_id_to_goal.get(str(event_id))
        if goal:
            goals.append(goal)

    for symbol in _final_event_materialization_symbols(target_event):
        goal = symbol_to_goal.get(str(symbol))
        if goal:
            goals.append(goal)

    for symbol in record.get("support_constants") or ():
        goal = symbol_to_goal.get(str(symbol))
        if goal:
            goals.append(goal)

    if isinstance(raw, Mapping):
        for item in raw.get("b_goals") or ():
            if isinstance(item, Mapping):
                goal = item.get("display")
                if goal:
                    goals.append(str(goal))

    if isinstance(debug, Mapping):
        for event in debug.get("action_events") or ():
            if isinstance(event, Mapping):
                goal = _final_event_goal(event)
                if goal:
                    goals.append(goal)

    return tuple(
        goal
        for goal in _final_unique_chain(goals)
        if goal in goal_set and goal != target_goal and not _final_is_trig_goal(goal)
    )


def _final_record_raw_b_goal_displays(record: Mapping[str, Any]) -> tuple[str, ...]:
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    if not isinstance(raw, Mapping):
        return ()
    goals: list[str] = []
    for item in raw.get("b_goals") or ():
        if isinstance(item, Mapping):
            goal = item.get("display")
            if goal:
                goals.append(str(goal))
    return _final_unique_chain(goals)


def _final_record_unknown_b_goal_displays(
    record: Mapping[str, Any],
    *,
    target_goal: str,
) -> tuple[str, ...]:
    """Keep explicit B compute actions unless the candidate already mounted them."""

    mounted_symbols, mounted_goals = _final_record_mounted_known(record)
    unknown: list[str] = []
    for goal in _final_record_raw_b_goal_displays(record):
        if goal == target_goal or not _final_is_compute_goal(goal):
            continue
        if _final_goal_is_mounted(
            goal,
            symbol=_final_symbol_for_goal(goal),
            mounted_known_symbols=mounted_symbols,
            mounted_known_goals=mounted_goals,
        ):
            continue
        unknown.append(goal)
    return _final_unique_chain(unknown)


def _final_record_mounted_known(
    record: Mapping[str, Any],
) -> tuple[set[str], set[str]]:
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    if not isinstance(debug, Mapping):
        return set(), set()
    return (
        {str(item) for item in debug.get("mounted_known_symbols") or () if item},
        {str(item) for item in debug.get("mounted_known_goals") or () if item},
    )


def _final_record_event_indexes(
    record: Mapping[str, Any],
) -> tuple[
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
    dict[str, str],
    dict[str, str],
]:
    event_id_to_event: dict[str, Mapping[str, Any]] = {}
    symbol_to_event: dict[str, Mapping[str, Any]] = {}
    goal_to_event: dict[str, Mapping[str, Any]] = {}
    event_id_to_goal: dict[str, str] = {}
    symbol_to_goal: dict[str, str] = {}
    for event in _final_record_graph_events(record):
        goal = _final_event_goal(event)
        symbol = _final_event_symbol(event)
        event_id = event.get("event_id")
        if event_id:
            event_id_text = str(event_id)
            event_id_to_event.setdefault(event_id_text, event)
            if goal:
                event_id_to_goal.setdefault(event_id_text, goal)
        if symbol:
            existing = symbol_to_event.get(symbol)
            if existing is None or _final_event_teaching_rank(event) < _final_event_teaching_rank(existing):
                symbol_to_event[symbol] = event
            if goal:
                symbol_to_goal.setdefault(symbol, goal)
        if goal:
            existing = goal_to_event.get(goal)
            if existing is None or _final_event_teaching_rank(event) < _final_event_teaching_rank(existing):
                goal_to_event[goal] = event
    # Prefer the immutable root direct certificate over an arbitrary later
    # closure event for the same symbol.  The latter may be a Pythagorean or
    # affine residual route and is valid solver provenance, but not the
    # selected short teaching derivation for a base-direct B goal.
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    if isinstance(debug, Mapping):
        for certificate in debug.get("base_direct_certificates") or ():
            if not isinstance(certificate, Mapping):
                continue
            event = certificate.get("event")
            if not isinstance(event, Mapping):
                continue
            symbol = _final_event_symbol(event)
            goal = _final_event_goal(event)
            event_id = str(event.get("event_id") or certificate.get("event_id") or "")
            if symbol:
                symbol_to_event[symbol] = event
            if goal:
                goal_to_event[goal] = event
            if event_id:
                event_id_to_event[event_id] = event
                if goal:
                    event_id_to_goal[event_id] = goal
            if symbol and goal:
                symbol_to_goal[symbol] = goal
    return (
        event_id_to_event,
        symbol_to_event,
        goal_to_event,
        event_id_to_goal,
        symbol_to_goal,
    )


def _final_event_graph_reasoning_dependencies(
    record: Mapping[str, Any],
) -> tuple[tuple[str, ...], str, bool] | None:
    target_goal = str(record.get("a_goal") or "")
    if not target_goal:
        return None
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    mounted_symbols, mounted_goals = _final_record_mounted_known(record)
    base_direct_symbols = {
        str(item.get("target_symbol"))
        for item in (debug.get("base_direct_certificates") or ())
        if isinstance(item, Mapping) and item.get("target_symbol")
    } if isinstance(debug, Mapping) else set()
    base_direct_goals = {
        str(item.get("compute_goal"))
        for item in (debug.get("base_direct_certificates") or ())
        if isinstance(item, Mapping) and item.get("compute_goal")
    } if isinstance(debug, Mapping) else set()
    (
        event_id_to_event,
        symbol_to_event,
        goal_to_event,
        event_id_to_goal,
        symbol_to_goal,
    ) = _final_record_event_indexes(record)

    def goal_is_mounted(goal: str) -> bool:
        # Base-direct values are queryable teaching subgoals, not invisible
        # cache entries, even if a later closure has materialized the number.
        if goal in base_direct_goals or _final_symbol_for_goal(goal) in base_direct_symbols:
            return False
        return _final_goal_is_mounted(
            goal,
            symbol=_final_symbol_for_goal(goal),
            mounted_known_symbols=mounted_symbols,
            mounted_known_goals=mounted_goals,
        )

    def goal_for_symbol(symbol: str) -> str | None:
        return _final_goal_from_symbol(symbol, symbol_to_goal)

    def add_goal(goals: list[str], goal: str | None) -> None:
        if not goal or goal == target_goal or goal_is_mounted(goal):
            return
        goals.append(goal)

    def event_for_goal(goal: str) -> Mapping[str, Any] | None:
        event = goal_to_event.get(goal)
        if event is not None:
            return event
        symbol = _final_symbol_for_goal(goal)
        if symbol:
            return symbol_to_event.get(symbol)
        return None

    def event_is_direct_angle3(event: Mapping[str, Any] | None) -> bool:
        if not isinstance(event, Mapping):
            return False
        goal = _final_event_goal(event)
        tokens = _final_goal_tokens(goal or "")
        if len(tokens) != 4 or tokens[0] != "angle3_compute":
            return False
        witness = str(event.get("witness_formula_id") or "")
        if witness.startswith("angle3_topology:angle3_const::"):
            return True
        if witness == "angle3_const":
            return True
        return not event.get("support_event_ids") and not event.get(
            "effective_input_symbols"
        )

    def expand(goal: str, stack: tuple[str, ...] = ()) -> tuple[str, ...]:
        if not goal or goal in stack or goal == target_goal or goal_is_mounted(goal):
            return ()
        event = event_for_goal(goal)
        if event is None:
            return (goal,)
        same_angle_goal = _final_same_angle3_goal_for_trig(goal)
        if same_angle_goal and same_angle_goal not in stack:
            angle_event = event_for_goal(same_angle_goal)
            if event_is_direct_angle3(angle_event):
                pieces = [
                    *expand(same_angle_goal, (*stack, goal)),
                    same_angle_goal,
                    goal,
                ]
                return _final_unique_chain(pieces)
        deps: list[str] = []
        for event_id in event.get("support_event_ids") or ():
            support = event_id_to_event.get(str(event_id))
            if support is not None:
                add_goal(deps, _final_event_goal(support))
            else:
                add_goal(deps, event_id_to_goal.get(str(event_id)))
        for symbol in _final_event_materialization_symbols(event):
            add_goal(deps, goal_for_symbol(str(symbol)))
        pieces: list[str] = []
        for dep in _final_unique_chain(deps):
            pieces.extend(expand(dep, (*stack, goal)))
        pieces.append(goal)
        return _final_unique_chain(pieces)

    direct_goals: list[str] = []
    source = ""
    if isinstance(debug, Mapping):
        for field_name in ("minimal_support_symbols", "formula_required_symbols"):
            goals: list[str] = []
            for raw_symbol in debug.get(field_name) or ():
                add_goal(goals, goal_for_symbol(str(raw_symbol)))
            goals_tuple = _final_unique_chain(goals)
            if goals_tuple:
                direct_goals.extend(goals_tuple)
                source = f"{field_name}:event_graph"
                break
        if not direct_goals:
            for event in debug.get("action_events") or ():
                if isinstance(event, Mapping):
                    add_goal(direct_goals, _final_event_goal(event))
            if direct_goals:
                source = "action_events:event_graph"

    if not direct_goals:
        target_event = _final_target_event(record)
        for event_id in target_event.get("support_event_ids") or ():
            support = event_id_to_event.get(str(event_id))
            add_goal(
                direct_goals,
                _final_event_goal(support) if support is not None else None,
            )
        for symbol in _final_event_materialization_symbols(target_event):
            add_goal(direct_goals, goal_for_symbol(str(symbol)))
        if direct_goals:
            source = "target_event:event_graph"

    if not direct_goals:
        for symbol in record.get("support_constants") or ():
            add_goal(direct_goals, goal_for_symbol(str(symbol)))
        if direct_goals:
            source = "support_constants:event_graph"

    if not direct_goals and isinstance(raw, Mapping):
        for item in raw.get("b_goals") or ():
            if isinstance(item, Mapping):
                add_goal(direct_goals, str(item.get("display") or ""))
        if direct_goals:
            source = "raw_b_goals:event_graph"

    expanded: list[str] = []
    for goal in _final_unique_chain(direct_goals):
        expanded.extend(expand(goal))
    dependencies = tuple(
        goal
        for goal in _final_unique_chain(expanded)
        if goal != target_goal and not goal_is_mounted(goal)
    )
    if not dependencies:
        target_event = _final_target_event(record)
        has_event_graph = bool(
            _final_record_graph_events(record)
            or target_event.get("event_id")
            or target_event.get("support_formula_ids")
        )
        if has_event_graph:
            return (), source or "event_graph:no_unmounted_dependencies", True
        return None
    return dependencies, source or "event_graph", True


def _final_direct_reasoning_dependencies(
    record: Mapping[str, Any],
    *,
    event_id_to_goal: Mapping[str, str],
    symbol_to_goal: Mapping[str, str],
) -> tuple[tuple[str, ...], str]:
    graph_dependencies = _final_event_graph_reasoning_dependencies(record)
    if graph_dependencies is not None:
        dependencies, source, _handled = graph_dependencies
        return dependencies, source

    target_goal = str(record.get("a_goal") or "")
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    mounted_symbols, mounted_goals = _final_record_mounted_known(record)
    base_direct_symbols = {
        str(item.get("target_symbol"))
        for item in (debug.get("base_direct_certificates") or ())
        if isinstance(item, Mapping) and item.get("target_symbol")
    } if isinstance(debug, Mapping) else set()
    base_direct_goals = {
        str(item.get("compute_goal"))
        for item in (debug.get("base_direct_certificates") or ())
        if isinstance(item, Mapping) and item.get("compute_goal")
    } if isinstance(debug, Mapping) else set()

    if isinstance(debug, Mapping):
        for field_name in ("minimal_support_symbols", "formula_required_symbols"):
            deps: list[str] = []
            for raw_symbol in debug.get(field_name) or ():
                symbol = str(raw_symbol)
                goal = _final_goal_from_symbol(symbol, symbol_to_goal)
                if not goal or goal == target_goal:
                    continue
                if _final_goal_is_mounted(
                    goal,
                    symbol=symbol,
                    mounted_known_symbols=mounted_symbols,
                    mounted_known_goals=mounted_goals,
                ):
                    continue
                deps.append(goal)
            deps_tuple = _final_unique_chain(deps)
            if deps_tuple:
                return deps_tuple, field_name

    goals: list[str] = []
    target_event = _final_target_event(record)
    for event_id in target_event.get("support_event_ids") or ():
        goal = event_id_to_goal.get(str(event_id))
        if goal:
            goals.append(goal)
    for symbol in _final_event_materialization_symbols(target_event):
        goal = _final_goal_from_symbol(str(symbol), symbol_to_goal)
        if goal:
            goals.append(goal)
    if isinstance(raw, Mapping):
        for item in raw.get("b_goals") or ():
            if isinstance(item, Mapping):
                goal = item.get("display")
                if goal:
                    goals.append(str(goal))
    if isinstance(debug, Mapping):
        for event in debug.get("action_events") or ():
            if isinstance(event, Mapping):
                goal = _final_event_goal(event)
                if goal:
                    goals.append(goal)

    deps = []
    for goal in _final_unique_chain(goals):
        if goal == target_goal:
            continue
        if goal in base_direct_goals or _final_symbol_for_goal(goal) in base_direct_symbols:
            deps.append(goal)
            continue
        if _final_goal_is_mounted(
            goal,
            symbol=_final_symbol_for_goal(goal),
            mounted_known_symbols=mounted_symbols,
            mounted_known_goals=mounted_goals,
        ):
            continue
        deps.append(goal)
    return tuple(deps), "event_support"


def _final_direct_reasoning_layers(
    *,
    prefix: tuple[str, ...],
    dependencies: tuple[str, ...],
    goal: str,
) -> tuple[tuple[str, ...], ...]:
    layers: list[tuple[str, ...]] = []
    layers.extend((item,) for item in prefix)
    if dependencies:
        layers.append(dependencies)
    if goal:
        layers.append((goal,))
    return tuple(layer for layer in layers if layer)


def _final_semantic_chain_hints(
    goal: str,
    *,
    goal_set: set[str],
) -> tuple[str, ...] | None:
    """Prefer human-readable length propagation over raw simultaneous solve order.

    The closure can solve several linearly-related lengths in one affine system,
    which is correct but produces flat/noisy event ancestors.  These hints only
    reorder already-selected final goals; they do not invent new samples.
    """
    tokens = _final_goal_tokens(goal)
    existing = lambda text: text if text in goal_set else None
    hints: list[str] = []

    if tokens == ("lcompute", "e", "o"):
        return ()
    if tokens == ("lcompute", "b", "o"):
        hints.extend(filter(None, (existing("lcompute e o"),)))
    elif tokens == ("lcompute", "a", "o"):
        hints.extend(filter(None, (existing("lcompute e o"), existing("lcompute b o"))))
    elif tokens == ("lcompute", "d", "o"):
        hints.extend(filter(None, (existing("lcompute b o"), existing("lcompute a o"))))
    elif tokens == ("lcompute", "a", "b"):
        hints.extend(filter(None, (existing("lcompute e o"), existing("lcompute b o"), existing("lcompute a o"))))
    elif tokens == ("lcompute", "f", "o"):
        hints.extend(filter(None, (existing("lcompute e o"), existing("lcompute b o"))))
    elif tokens == ("lcompute", "a", "c"):
        hints.extend(filter(None, (existing("lcompute b o"), existing("lcompute a b"))))
    elif tokens == ("lcompute", "b", "c"):
        hints.extend(
            filter(
                None,
                (
                    existing("lcompute e o"),
                    existing("lcompute b o"),
                    existing("lcompute a b"),
                    existing("lcompute a c"),
                ),
            )
        )
    elif tokens == ("lcompute", "e", "f"):
        hints.extend(filter(None, (existing("lcompute e o"), existing("lcompute f o"))))

    triangle = _final_triangle_points(goal)
    if triangle == frozenset(("e", "f", "o")):
        hints.extend(filter(None, (existing("lcompute e o"), existing("lcompute e f"))))
    elif triangle == frozenset(("a", "b", "o")):
        hints.extend(filter(None, (existing("lcompute b o"), existing("lcompute a o"))))
    elif triangle == frozenset(("a", "b", "c")):
        hints.extend(
            filter(
                None,
                (
                    existing("lcompute b o"),
                    existing("lcompute a b"),
                    existing("lcompute a c"),
                    existing("lcompute b c"),
                ),
            )
        )

    return tuple(_final_unique_chain(hints)) if hints else None


def _final_semantic_chain_layers(goal: str, *, flat_chain: tuple[str, ...]) -> tuple[tuple[str, ...], ...] | None:
    """A display-only layered view for simultaneous affine propagation.

    Some length constants are solved by one affine system.  A flat chain is
    still useful for replay, but the final report should avoid implying a fake
    total order when two values are obtained from the same known value.
    """
    chain_set = set(flat_chain)
    prove_prefix = tuple(item for item in flat_chain if item.startswith("prove "))
    existing = lambda text: text if text in chain_set else None

    if goal == "lcompute a o":
        layers = (
            prove_prefix,
            tuple(filter(None, (existing("lcompute e o"),))),
            ("lcompute a o",),
        )
    elif goal == "lcompute b o":
        layers = (
            prove_prefix,
            tuple(filter(None, (existing("lcompute e o"),))),
            ("lcompute b o",),
        )
    elif goal == "lcompute d o":
        layers = (
            prove_prefix,
            tuple(filter(None, (existing("lcompute b o"),))),
            tuple(filter(None, (existing("lcompute a o"),))),
            ("lcompute d o",),
        )
    elif goal == "lcompute a b":
        layers = (
            prove_prefix,
            tuple(filter(None, (existing("lcompute e o"),))),
            tuple(filter(None, (existing("lcompute b o"), existing("lcompute a o")))),
            ("lcompute a b",),
        )
    elif goal == "lcompute a c":
        layers = (
            prove_prefix,
            tuple(filter(None, (existing("lcompute e o"),))),
            tuple(filter(None, (existing("lcompute b o"), existing("lcompute a o")))),
            tuple(filter(None, (existing("lcompute a b"),))),
            ("lcompute a c",),
        )
    elif goal == "lcompute b c":
        layers = (
            prove_prefix,
            tuple(filter(None, (existing("lcompute e o"),))),
            tuple(filter(None, (existing("lcompute b o"), existing("lcompute a o")))),
            tuple(filter(None, (existing("lcompute a b"),))),
            tuple(filter(None, (existing("lcompute a c"),))),
            ("lcompute b c",),
        )
    else:
        return None

    return tuple(layer for layer in layers if layer)


def _final_chain_layer_display(layers: Iterable[Iterable[str]]) -> str:
    pieces: list[str] = []
    for layer in layers:
        items = tuple(str(item) for item in layer if str(item))
        if not items:
            continue
        if len(items) == 1:
            pieces.append(items[0])
        else:
            pieces.append("{" + ", ".join(items) + "}")
    return " -> ".join(pieces)


def _final_branch_linearization(
    root: str,
    dependencies_by_goal: Mapping[str, Iterable[str]],
    *,
    node_order: Iterable[str] = (),
) -> tuple[tuple[str, ...], ...]:
    """Linearize a fixed teaching DAG one root branch at a time.

    ``topological_layers`` is the right representation for dependency
    validation and parallel execution, but flattening those layers puts all
    zero-indegree leaves before their dependent goals.  That is often a poor
    teaching order: a short branch such as ``DO -> AD`` gets interrupted by
    unrelated angle branches.  This serializer keeps the selected DAG fixed
    and performs a dependency-first post-order walk for each direct input of
    the root.  It never enumerates alternative paths.

    Shared descendants are emitted at their first occurrence and skipped on
    later branches.  The caller has already performed cycle validation; the
    active set below is only a defensive guard for old or malformed data.
    """

    ordered_nodes = tuple(dict.fromkeys(str(item) for item in node_order if str(item)))
    visited: set[str] = set()
    active: set[str] = set()
    blocks: list[tuple[str, ...]] = []

    def visit(node: str, block: list[str]) -> None:
        if not node or node in visited or node in active:
            return
        active.add(node)
        for dependency in dependencies_by_goal.get(node, ()):
            dependency_text = str(dependency)
            if dependency_text:
                visit(dependency_text, block)
        active.discard(node)
        if node not in visited:
            visited.add(node)
            block.append(node)

    branch_roots = tuple(
        str(item)
        for item in dependencies_by_goal.get(root, ())
        if str(item) and str(item) != root
    )
    for branch_root in branch_roots:
        block: list[str] = []
        visit(branch_root, block)
        if block:
            blocks.append(tuple(block))

    root_block: list[str] = []
    visit(root, root_block)
    if root_block:
        blocks.append(tuple(root_block))

    # A valid selected graph should be root-reachable.  Preserve any
    # defensive leftovers deterministically instead of silently dropping a
    # teaching node from the exported chain.
    for node in ordered_nodes:
        if node in visited:
            continue
        block: list[str] = []
        visit(node, block)
        if block:
            blocks.append(tuple(block))
    return tuple(blocks)


def _midpoint_shortcut_teaching_certificate(
    record: Mapping[str, Any],
) -> tuple[tuple[str, ...], Mapping[str, Any]] | None:
    """Recover a short, directed midpoint route from persisted event steps.

    Numerical closure may eliminate the whole segment of a midpoint before it
    emits a half (for example it first emits AD and later transfers AD=BD).
    The event's semantic steps still retain the stronger teaching route
    ``cos∠AOB -> AB -> BD``.  Reconstruct that route for either midpoint half
    without changing the numerical solver or treating an equal-length fact as
    a numerical premise.
    """

    target_goal = str(record.get("a_goal") or "")
    target_symbol = _final_symbol_for_goal(target_goal) or ""
    target_parts = target_symbol.split("__")
    target_goal_parts = target_goal.split()
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    if not target_symbol or not isinstance(debug, Mapping):
        return None

    events: list[Mapping[str, Any]] = []
    seen_events: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            event_id = str(value.get("event_id") or "")
            if event_id and event_id not in seen_events and isinstance(value.get("constant"), Mapping):
                seen_events.add(event_id)
                events.append(value)
            for key in ("action_events", "explanation_events", "b_events"):
                for child in value.get(key) or ():
                    visit(child)
            plan = value.get("state_tree_plan")
            if isinstance(plan, Mapping):
                for step in plan.get("expanded_steps") or plan.get("steps") or ():
                    visit(step)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(debug)

    # Extract one law-of-cosines native whole-segment calculation and a
    # midpoint declaration from the semantic event stream.  The projection
    # may have used the *other* half as its numerical target; the midpoint
    # relation applies symmetrically to both halves.
    for event in events:
        steps = [item for item in event.get("semantic_steps") or () if isinstance(item, Mapping)]
        law_steps = [
            item for item in steps
            if str(item.get("formula_name") or "") == "law_of_cosines"
            and str(item.get("output_symbol") or "").startswith("LEN__")
        ]
        midpoint_statements = [
            str(statement)
            for item in steps
            for statement in item.get("source_statements") or ()
            if str(statement).split()[:1] == ["midp"]
        ]
        if not law_steps or not midpoint_statements:
            continue
        for midpoint_statement in midpoint_statements:
            tokens = midpoint_statement.split()
            if len(tokens) != 4:
                continue
            midpoint, first, second = (item.lower() for item in tokens[1:])
            whole_symbol = _final_symbol_for_goal(f"lcompute {first} {second}") or ""
            target_is_half = (
                len(target_goal_parts) == 3
                and target_goal_parts[0] == "lcompute"
                and frozenset(item.lower() for item in target_goal_parts[1:])
                in {
                    frozenset((first, midpoint)),
                    frozenset((midpoint, second)),
                }
            )
            law_step = next(
                (item for item in law_steps if str(item.get("output_symbol") or "") == whole_symbol),
                None,
            )
            if law_step is None:
                continue
            if target_is_half:
                # Do not collapse the semantic route into one leaf.  ``AB``
                # is a same-domain input of the midpoint formula and
                # ``cos∠AOB`` is a cross-domain input of the cosine theorem;
                # both must be materialised in the teaching graph before the
                # inference-side solver is asked for the next quantity.  The
                # companion helper below turns this certificate into the
                # explicit ``cos -> AB -> half`` step sequence.
                whole_goal = f"lcompute {first} {second}"
                return (whole_goal,), {
                    "formula_id": (
                        f"midp_length_halving:{law_step.get('formula_id')}:"
                        f"{target_symbol}"
                    ),
                    "formula_name": "midp_length_halving",
                    "formula_domain": "length",
                    "equation": f"Eq({target_symbol}, {whole_symbol}/2)",
                    "symbols": [whole_symbol, target_symbol],
                    "source_statements": [
                        midpoint_statement,
                    ],
                    "structural_dependencies": ["midp"],
                    "metadata": {
                        "base_formula": dict(law_step),
                        "midpoint": midpoint,
                        "left": first,
                        "right": second,
                        "half_segment": target_parts[1:] if len(target_parts) == 3 else (),
                        "whole_segment": [first, second],
                        "semantic_origin": "midpoint_length_halving",
                    },
                }

            # For the altitude length, select the triangle using the half
            # that has the short midpoint route, rather than the arbitrary
            # first Pythagorean orientation retained by numerical closure.
            if (
                len(target_parts) == 3
                and target_parts[0] == "LEN"
                and midpoint in target_parts[1:]
                and target_parts[1] not in {first, second}
                and target_parts[2] not in {first, second}
            ):
                half_endpoint = second
                half_goal = f"lcompute {half_endpoint} {midpoint}"
                half_symbol = _final_symbol_for_goal(
                    half_goal
                ) or ""
                if not half_symbol:
                    continue
                other = target_parts[1] if target_parts[2] == midpoint else target_parts[2]
                return (
                    (half_goal,),
                    {
                        "formula_id": f"pythagorean:midpoint_half:{target_symbol}",
                        "formula_name": "pythagorean",
                        "formula_domain": "length",
                        "equation": f"Eq(LEN__{half_endpoint}__{other}**2, {half_symbol}**2 + {target_symbol}**2)",
                        "symbols": [half_symbol, target_symbol],
                        "source_statements": [midpoint_statement],
                        "structural_dependencies": ["midp", "perp", "coll"],
                        "metadata": {
                            "triangle": [half_endpoint, midpoint, other],
                            "vertex": midpoint,
                            "left": half_endpoint,
                            "right": other,
                            "semantic_origin": "midpoint_half_pythagorean",
                        },
                    },
                )
    return None


def _midpoint_explicit_teaching_steps(
    record: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    """Expand an audited midpoint certificate into replayable teaching steps.

    A numeric closure can use a relative substitution to reach a midpoint half
    without ever emitting the whole segment as a standalone event.  That is
    fine for closure, but it is not a valid inference-side teaching route:
    each cross-domain quantity and every certificate-declared non-premise
    input must occur in the graph.  Preserve the native law-of-cosines formula
    as a teaching-only intermediate instead of inventing a numerical fact.
    """

    certificate = _midpoint_shortcut_teaching_certificate(record)
    if certificate is None:
        return {}
    dependencies, half_formula = certificate
    if (
        len(dependencies) != 1
        or not isinstance(half_formula, Mapping)
        or str(half_formula.get("formula_name") or "") != "midp_length_halving"
    ):
        return {}
    whole_goal = str(dependencies[0])
    base = (half_formula.get("metadata") or {}).get("base_formula")
    if not isinstance(base, Mapping):
        return {}
    output_symbol = str(base.get("output_symbol") or "")
    cosine_symbol = next(
        (
            str(symbol)
            for symbol in (base.get("input_symbols") or base.get("symbols") or ())
            if str(symbol).startswith("COS__")
        ),
        "",
    )
    if not output_symbol or not cosine_symbol:
        return {}
    cosine_parts = cosine_symbol.split("__")
    if len(cosine_parts) != 4:
        return {}
    angle_symbol = "ANG3__" + "__".join(cosine_parts[1:])
    cosine_goal = "cos_compute " + " ".join(cosine_parts[1:])
    angle_goal = "angle3_compute " + " ".join(cosine_parts[1:])
    target_goal = str(record.get("a_goal") or "")
    if _final_symbol_for_goal(whole_goal) != output_symbol or not target_goal:
        return {}

    cosine_formula = {
        "formula_id": f"angle_to_trig:teaching:{cosine_symbol}",
        "formula_name": "angle_to_trig",
        "formula_domain": "trig",
        "equation": f"Eq({cosine_symbol}, cos(pi*{angle_symbol}))",
        "symbols": [angle_symbol, cosine_symbol],
        "source_statements": [],
        "structural_dependencies": [],
        "metadata": {
            "input_angle_goal": angle_goal,
            "semantic_origin": "explicit_cross_domain_materialization",
        },
    }
    whole_formula = dict(base)
    whole_metadata = dict(whole_formula.get("metadata") or {})
    whole_metadata.update(
        {
            "semantic_origin": "teaching_intermediate_formula_output",
            "triangle": [cosine_parts[1], cosine_parts[3], cosine_parts[2]],
            "explicit_premise_symbols": [
                str(symbol)
                for symbol in whole_formula.get("input_symbols") or ()
                if str(symbol) != cosine_symbol
            ],
        }
    )
    whole_formula["metadata"] = whole_metadata
    return {
        cosine_goal: {
            "dependencies": (),
            "core_formula": cosine_formula,
            "kind": "deterministic_teaching_bridge",
        },
        whole_goal: {
            "dependencies": (cosine_goal,),
            "core_formula": whole_formula,
            "kind": "teaching_intermediate_formula_application",
        },
        target_goal: {
            "dependencies": (whole_goal,),
            "core_formula": dict(half_formula),
            "kind": "selected_plan_application",
        },
    }


def _base_direct_explicit_teaching_steps(
    record: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    """Turn compact base-direct certificates into complete teaching edges.

    Base-direct values are B-only capabilities, not ordinary A candidates.
    Their compact certificate used to retain only an event ID, so the final
    DAG could name the B goal but had neither its formula nor local prose.
    Keep the compact formula and explicitly expose an angle-to-trig bridge
    whenever that is the formula's non-premise cross-domain input.
    """

    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    construction = str(
        record.get("construction_dsl")
        or (raw.get("construction_dsl") if isinstance(raw, Mapping) else "")
        or ""
    )
    if not isinstance(debug, Mapping):
        return {}

    direct_angle_symbols = {
        "ANG3__" + "__".join(points)
        for clause in construction.split(";")
        for raw_tokens in [clause.strip().split()]
        for tokens in [raw_tokens[1:] if raw_tokens[:1] == ["assume"] else raw_tokens]
        if len(tokens) >= 4 and tokens[0] in {"angle3_const", "angle3_value"}
        for points in (tokens[1:4], (tokens[3], tokens[2], tokens[1]))
    }
    result: dict[str, Mapping[str, Any]] = {}

    def premise_key(statement: Any) -> tuple[Any, ...]:
        tokens = tuple(str(statement or "").strip().casefold().split())
        if tokens[:1] == ("assume",):
            tokens = tokens[1:]
        if len(tokens) == 5 and tokens[0] == "cong":
            left = tuple(sorted(tokens[1:3]))
            right = tuple(sorted(tokens[3:5]))
            return ("cong", *sorted((left, right)))
        return tokens

    explicit_premises = {
        premise_key(clause)
        for clause in re.split(r"[;\n]+", construction)
        if str(clause).strip()
    }

    def has_numerical_check(value: Any) -> bool:
        if not isinstance(value, Mapping):
            return False
        if str(value.get("reason") or "") == "Numerical Check":
            return True
        return any(has_numerical_check(item) for item in value.get("premises") or ())

    def structural_steps(
        formulas: Iterable[Mapping[str, Any]],
    ) -> tuple[tuple[str, ...], dict[str, Mapping[str, Any]]]:
        """Materialize DDAR triangle relations as prove -> relation nodes."""

        dependencies: list[str] = []
        steps: dict[str, Mapping[str, Any]] = {}
        for formula in formulas:
            formula_name = str(formula.get("formula_name") or "")
            if formula_name not in {
                "global_simtri", "global_simtrir", "global_contri", "global_contrir",
            }:
                continue
            statement = next(
                (
                    str(item)
                    for item in formula.get("source_statements") or ()
                    if str(item).split() and str(item).split()[0] in {
                        "simtri", "simtrir", "contri", "contrir"
                    }
                ),
                "",
            )
            if not statement:
                continue
            formula_metadata = formula.get("metadata") or {}
            proof_facts = (
                list(formula_metadata.get("teaching_proof_facts") or ())
                if isinstance(formula_metadata, Mapping)
                else []
            )
            proof_bundle = (
                formula_metadata.get("ddar_proof_bundle")
                if isinstance(formula_metadata, Mapping)
                else None
            )
            proof_status = (
                str(formula_metadata.get("teaching_proof_status") or "")
                if isinstance(formula_metadata, Mapping)
                else ""
            )
            if not proof_status:
                proof_status = (
                    "numerical_checked"
                    if has_numerical_check(proof_bundle)
                    else "ddar_complete"
                    if isinstance(proof_bundle, Mapping) and proof_bundle.get("complete")
                    else "unverified"
            )
            prove_goal = "prove " + statement
            relation_goal = ""
            tokens = statement.split()
            variant = int(formula_metadata.get("variant") or 1) if isinstance(formula_metadata, Mapping) else 1
            if formula_name in {"global_simtri", "global_simtrir"} and len(tokens) == 7:
                a, b, c, d, e, f = tokens[1:7]
                # Keep the consequence in the public prove grammar rather
                # than exposing a private formula ID such as
                # ``derive global_simtri:...``.  Variant 1 is AB/DE=BC/EF;
                # variant 2 is BC/EF=CA/FD.
                ratio_args = (
                    (a, b, d, e, b, c, e, f)
                    if variant == 1
                    else (b, c, e, f, c, a, f, d)
                )
                relation_goal = "prove eqratio " + " ".join(ratio_args)
            elif formula_name in {"global_contri", "global_contrir"} and len(tokens) == 7:
                a, b, c, d, e, f = tokens[1:7]
                congruence_args = (
                    (a, b, d, e)
                    if variant == 1
                    else (b, c, e, f)
                    if variant == 2
                    else (c, a, f, d)
                )
                relation_goal = "prove cong " + " ".join(congruence_args)
            if not relation_goal:
                continue
            relation_statement = relation_goal.removeprefix("prove ")
            if premise_key(relation_statement) in explicit_premises:
                # A DSL premise is already available at teaching depth zero.
                # Do not replace it by the longer route "prove triangles
                # congruent -> recover the same side equality" merely because
                # the equation bundle also contains a global_contri formula.
                continue
            proof_formula = {
                "formula_id": "teaching_structural_proof:" + statement,
                "formula_name": "structural_triangle_proof",
                "formula_domain": "structural",
                "equation": statement,
                "symbols": [],
                "input_symbols": [],
                "source_statements": [statement],
                "structural_dependencies": [statement.split()[0]],
                "metadata": {
                    "proof_facts": proof_facts,
                    "teaching_proof_status": proof_status,
                    "triangle_relation": statement,
                },
            }
            relation_formula = dict(formula)
            relation_metadata = dict(relation_formula.get("metadata") or {})
            relation_metadata.update({
                "teaching_relation_node": True,
                "teaching_proof_goal": prove_goal,
                "teaching_proof_status": proof_status,
                "teaching_relation_statement": relation_goal.removeprefix("prove "),
            })
            relation_formula["metadata"] = relation_metadata
            relation_formula["input_symbols"] = []
            steps.setdefault(prove_goal, {
                "dependencies": (),
                "core_formula": proof_formula,
                "kind": "structural_prove",
            })
            steps.setdefault(relation_goal, {
                "dependencies": (prove_goal,),
                "core_formula": relation_formula,
                "kind": "structural_relation_prove",
            })
            dependencies.append(relation_goal)
        return _final_unique_chain(dependencies), steps

    def materialized_joint_system_step(
        certificate: Mapping[str, Any],
    ) -> tuple[str, Mapping[str, Any]] | None:
        """Recover a teaching edge for a jointly solved base capability.

        Older closure events can legitimately have no ``semantic_steps``:
        their target was obtained by solving several equations at once, so
        there is no honest single-output sequence to persist.  The compact
        certificate already records the equation bundle and separates true
        computed inputs from variables eliminated inside the system.  Turn
        that certificate into one explicit hyperedge instead of leaving an
        empty paragraph in the final reasoning text.
        """

        dependency = certificate.get("semantic_dependency_certificate")
        if not isinstance(dependency, Mapping):
            return None
        if str(dependency.get("status") or "") != "verified":
            return None
        internal_symbols = tuple(
            str(symbol)
            for symbol in dependency.get("joint_internal_symbols") or ()
            if str(symbol)
        )
        # A multi-formula certificate without an eliminated internal unknown
        # can still be a sequence of ordinary formula applications.  Only
        # collapse genuinely coupled systems into this teaching event.
        if not internal_symbols:
            return None

        goal = str(certificate.get("compute_goal") or "")
        target_symbol = str(certificate.get("target_symbol") or "")
        event = certificate.get("event")
        bundle = [
            dict(item)
            for item in certificate.get("teaching_formula_bundle") or ()
            if isinstance(item, Mapping) and str(item.get("formula_name") or "")
        ]
        if not bundle and isinstance(event, Mapping):
            bundle = [
                dict(item)
                for item in event.get("presentation_evidence") or ()
                if isinstance(item, Mapping)
                and str(item.get("formula_name") or "")
                not in {"", "minimal_equation_system", "length_affine_linearization"}
            ]
        if not goal or not target_symbol or len(bundle) < 2:
            return None

        required_symbols = tuple(
            str(symbol)
            for symbol in dependency.get("required_computed_symbols") or ()
            if str(symbol) and str(symbol) != target_symbol
        )
        dependencies = tuple(
            goal_text
            for symbol in required_symbols
            for goal_text in [_final_goal_from_symbol(symbol, {})]
            if goal_text and goal_text != goal
        )
        structural_dependencies, extra_steps = structural_steps(bundle)
        for step_goal, step in extra_steps.items():
            result.setdefault(step_goal, step)

        source_equations = list(dict.fromkeys(
            str(item.get("equation") or "")
            for item in bundle
            if str(item.get("equation") or "")
        ))
        source_statements = list(dict.fromkeys(
            str(statement)
            for item in bundle
            for statement in item.get("source_statements") or ()
            if str(statement)
        ))
        semantic_symbols = list(dict.fromkeys((
            *[
                str(symbol)
                for symbol in dependency.get("semantic_symbols") or ()
                if str(symbol)
            ],
            *required_symbols,
            *internal_symbols,
            target_symbol,
        )))
        event_id = (
            str(event.get("event_id") or "")
            if isinstance(event, Mapping)
            else str(certificate.get("event_id") or "")
        )
        formula = {
            "formula_id": f"minimal_equation_system:teaching:{target_symbol}",
            "formula_name": "minimal_equation_system",
            "formula_domain": "length",
            # The source system, rather than a solver-reduced residual, is
            # authoritative for teaching.  Keep the display equations in
            # metadata and let the renderer state the elimination explicitly.
            "equation": "",
            "symbols": semantic_symbols,
            "semantic_required_symbols": list(required_symbols),
            "input_symbols": list(required_symbols),
            "solve_for": target_symbol,
            "source_statements": source_statements,
            "structural_dependencies": ["joint_equation_system"],
            "metadata": {
                "equation_kind": "minimal_equation_system",
                "source_equations": source_equations,
                "source_formula_ids": [
                    str(item.get("formula_id") or "")
                    for item in bundle
                    if str(item.get("formula_id") or "")
                ],
                "component_formulas": bundle,
                "eliminated_symbols": list(internal_symbols),
                "premise_symbols": [
                    str(symbol)
                    for symbol in dependency.get("premise_symbols") or ()
                    if str(symbol)
                ],
                "target_symbol": target_symbol,
                "semantic_origin": "joint_base_direct_certificate",
            },
        }
        return goal, {
            "dependencies": tuple(_final_unique_chain((*structural_dependencies, *dependencies))),
            "core_formula": formula,
            "kind": "materialized_joint_equation_system",
            "source_event_id": event_id or None,
        }

    def materialized_single_formula_step(
        certificate: Mapping[str, Any],
    ) -> tuple[str, Mapping[str, Any]] | None:
        """Recover an ordinary one-output edge from a compact certificate.

        A ``requires_materialized_inputs`` event does not necessarily carry
        ``semantic_steps``.  When its verified certificate contains exactly
        one formula and no jointly eliminated unknown, it is nevertheless an
        ordinary directed application.  Dropping that edge made the final
        graph skip e.g. ``AB -> BD`` and later reconstruct ``BD`` backwards
        from ``AD`` with Pythagoras.
        """

        dependency = certificate.get("semantic_dependency_certificate")
        if not isinstance(dependency, Mapping):
            return None
        if str(dependency.get("status") or "") != "verified":
            return None
        if any(
            str(symbol)
            for symbol in dependency.get("joint_internal_symbols") or ()
        ):
            return None

        goal = str(certificate.get("compute_goal") or "")
        target_symbol = str(certificate.get("target_symbol") or "")
        bundle = [
            dict(item)
            for item in certificate.get("teaching_formula_bundle") or ()
            if isinstance(item, Mapping)
            and str(item.get("formula_name") or "")
            not in {"", "minimal_equation_system", "length_affine_linearization"}
        ]
        teaching_formula = certificate.get("teaching_formula")
        if not bundle and isinstance(teaching_formula, Mapping):
            bundle = [dict(teaching_formula)]
        if not goal or not target_symbol or len(bundle) != 1:
            return None

        required_symbols = tuple(
            str(symbol)
            for symbol in dependency.get("required_computed_symbols") or ()
            if str(symbol) and str(symbol) != target_symbol
        )
        dependencies = tuple(
            dependency_goal
            for symbol in required_symbols
            for dependency_goal in [_final_goal_from_symbol(symbol, {})]
            if dependency_goal and dependency_goal != goal
        )
        if len(dependencies) != len(required_symbols):
            return None

        formula = dict(bundle[0])
        formula_symbols = {
            str(symbol) for symbol in formula.get("symbols") or () if str(symbol)
        }
        formula_equation = str(formula.get("equation") or "")
        if target_symbol not in formula_symbols and target_symbol not in formula_equation:
            # Never turn an event-adjacent formula into a differently named
            # output merely by overwriting ``solve_for``.  The former CD
            # node backed by AD=BC and analogous radius/constant cases came
            # from exactly this unsafe projection.
            return None
        formula["input_symbols"] = list(required_symbols)
        formula["semantic_required_symbols"] = list(required_symbols)
        formula["solve_for"] = target_symbol
        formula_metadata = dict(formula.get("metadata") or {})
        formula_metadata["semantic_origin"] = (
            str(formula_metadata.get("semantic_origin") or "")
            or "materialized_single_formula_certificate"
        )
        formula_metadata["materialized_single_formula_certificate"] = True
        formula["metadata"] = formula_metadata
        event = certificate.get("event")
        event_id = (
            str(event.get("event_id") or "")
            if isinstance(event, Mapping)
            else str(certificate.get("event_id") or "")
        )
        return goal, {
            "dependencies": tuple(_final_unique_chain(dependencies)),
            "core_formula": formula,
            "kind": "materialized_single_formula_application",
            "source_event_id": event_id or None,
        }

    for certificate in debug.get("base_direct_certificates") or ():
        if not isinstance(certificate, Mapping):
            continue
        if str(certificate.get("replay_scope") or "") != "original_dsl_single_goal":
            continue
        goal = str(certificate.get("compute_goal") or "")
        target_symbol = str(certificate.get("target_symbol") or "")
        bundle = [
            dict(item)
            for item in certificate.get("teaching_formula_bundle") or ()
            if isinstance(item, Mapping)
        ]
        formula = certificate.get("teaching_formula")
        certificate_event = certificate.get("event")
        certificate_event_id = (
            str(certificate_event.get("event_id") or "")
            if isinstance(certificate_event, Mapping)
            else ""
        )
        if not bundle and isinstance(formula, Mapping):
            bundle = [dict(formula)]
        if not bundle:
            event = certificate.get("event")
            if isinstance(event, Mapping):
                bundle = [
                    dict(item)
                    for item in event.get("presentation_evidence") or ()
                    if isinstance(item, Mapping)
                    and str(item.get("formula_name") or "")
                    not in {"", "minimal_equation_system", "length_affine_linearization"}
                ]
        if not goal or not target_symbol or not bundle:
            continue

        formula = dict(bundle[0])
        structural_dependencies, extra_steps = structural_steps(bundle)
        for step_goal, step in extra_steps.items():
            result.setdefault(step_goal, step)
        if len(bundle) > 1:
            formula = {
                "formula_id": "teaching_equation_system:" + target_symbol,
                "formula_name": "teaching_equation_system",
                "formula_domain": "length",
                "equation": " ; ".join(
                    str(item.get("equation") or "") for item in bundle if item.get("equation")
                ),
                "symbols": list(dict.fromkeys(
                    str(symbol) for item in bundle for symbol in item.get("symbols") or () if str(symbol)
                )),
                "input_symbols": [],
                "source_statements": list(dict.fromkeys(
                    str(statement) for item in bundle for statement in item.get("source_statements") or () if str(statement)
                )),
                "structural_dependencies": ["joint_equation_system"],
                "metadata": {"component_formulas": bundle},
            }

        dependencies: list[str] = []
        for symbol in formula.get("symbols") or ():
            name = str(symbol)
            if not name or name == target_symbol:
                continue
            parts = name.split("__")
            if len(parts) != 4 or parts[0] not in {"SIN", "COS", "TAN"}:
                continue
            angle_symbol = "ANG3__" + "__".join(parts[1:])
            if angle_symbol not in direct_angle_symbols:
                continue
            trig_goal = parts[0].lower() + "_compute " + " ".join(parts[1:])
            angle_goal = "angle3_compute " + " ".join(parts[1:])
            dependencies.append(trig_goal)
            result.setdefault(
                trig_goal,
                {
                    "dependencies": (),
                    "core_formula": {
                        "formula_id": f"angle_to_trig:teaching:{name}",
                        "formula_name": "angle_to_trig",
                        "formula_domain": "trig",
                        "equation": f"Eq({name}, {parts[0].lower()}(pi*{angle_symbol}))",
                        "symbols": [angle_symbol, name],
                        "source_statements": [],
                        "structural_dependencies": [],
                        "metadata": {
                            "input_angle_goal": angle_goal,
                            "semantic_origin": "explicit_cross_domain_materialization",
                        },
                    },
                    "kind": "deterministic_teaching_bridge",
                },
            )
        result.setdefault(
            goal,
            {
                "dependencies": tuple(_final_unique_chain((*structural_dependencies, *dependencies))),
                "core_formula": dict(formula),
                "kind": "base_direct_formula_application",
                # Preserve the exact event that supplied this direct
                # certificate.  Without it, rendering later selects an
                # arbitrary closure event for the same goal and can borrow a
                # numerically equivalent but pedagogically reversed route.
                "source_event_id": certificate_event_id or None,
            },
        )

    # A certificate that needs an already materialized value is still a
    # perfectly valid teaching route; it is simply not a one-action leaf.
    # Expand the closure event's audited semantic steps instead of dropping
    # it and later falling back to an unquantified DDAR equality such as
    # ``AO = BO``.  For example, the event can record
    # ``AC, cos∠BAC -> AB -> AO``.  Both AB and AO must be visible nodes in
    # the teaching chain.
    for certificate in debug.get("base_direct_certificates") or ():
        if not isinstance(certificate, Mapping):
            continue
        if str(certificate.get("replay_scope") or "") != "requires_materialized_inputs":
            continue
        goal = str(certificate.get("compute_goal") or "")
        target_symbol = str(certificate.get("target_symbol") or "")
        event = certificate.get("event")
        if not isinstance(event, Mapping):
            continue
        joint_step = materialized_joint_system_step(certificate)
        if joint_step is not None:
            joint_goal, step = joint_step
            result.setdefault(joint_goal, step)
            continue
        single_step = materialized_single_formula_step(certificate)
        if single_step is not None:
            single_goal, step = single_step
            result.setdefault(single_goal, step)
            continue
        semantic_steps = [
            dict(step)
            for step in event.get("semantic_steps") or ()
            if isinstance(step, Mapping)
        ]
        if not goal or not target_symbol or not semantic_steps:
            continue
        event_id = str(event.get("event_id") or certificate.get("event_id") or "")
        evidence_by_formula_id = {
            str(item.get("formula_id") or ""): item
            for item in event.get("presentation_evidence") or ()
            if isinstance(item, Mapping) and item.get("formula_id")
        }

        for semantic_step in semantic_steps:
            output_symbol = str(semantic_step.get("output_symbol") or "")
            output_goal = _final_goal_from_symbol(output_symbol, {}) or ""
            if not output_goal:
                continue
            input_symbols = tuple(
                str(symbol)
                for symbol in semantic_step.get("input_symbols") or ()
                if str(symbol) and str(symbol) != output_symbol
            )
            formula_id = str(semantic_step.get("formula_id") or "")
            formula_name = str(semantic_step.get("formula_name") or "")
            source_formula = evidence_by_formula_id.get(formula_id)
            formula = dict(source_formula) if isinstance(source_formula, Mapping) else {
                "formula_id": formula_id or f"semantic_step:{output_symbol}",
                "formula_name": formula_name or "semantic_step",
                "formula_domain": (
                    "length" if output_goal.startswith("lcompute ")
                    else "trig" if _final_is_trig_goal(output_goal)
                    else "angle3" if _final_is_angle_goal(output_goal)
                    else "area" if output_goal.startswith("scompute ")
                    else "unknown"
                ),
                "equation": str(semantic_step.get("equation") or ""),
                "source_statements": list(semantic_step.get("source_statements") or ()),
                "structural_dependencies": [],
                "metadata": {
                    "semantic_origin": formula_name or "semantic_step",
                    "semantic_step_kind": str(semantic_step.get("kind") or ""),
                },
            }
            formula["input_symbols"] = list(input_symbols)
            formula["symbols"] = list(dict.fromkeys((
                *[str(symbol) for symbol in formula.get("symbols") or () if str(symbol)],
                *input_symbols,
                output_symbol,
            )))
            formula["solve_for"] = output_symbol

            dependencies: list[str] = []
            for input_symbol in input_symbols:
                input_goal = _final_goal_from_symbol(input_symbol, {})
                if not input_goal:
                    continue
                dependencies.append(input_goal)
                parts = input_symbol.split("__")
                if len(parts) != 4 or parts[0] not in {"SIN", "COS", "TAN"}:
                    continue
                angle_symbol = "ANG3__" + "__".join(parts[1:])
                if angle_symbol not in direct_angle_symbols:
                    continue
                trig_kind = parts[0].lower()
                angle_goal = f"angle3_compute {' '.join(parts[1:])}"
                result.setdefault(
                    input_goal,
                    {
                        "dependencies": (),
                        "core_formula": {
                            "formula_id": f"angle_to_trig:teaching:{input_symbol}",
                            "formula_name": "angle_to_trig",
                            "formula_domain": "trig",
                            "equation": f"Eq({input_symbol}, {trig_kind}(pi*{angle_symbol}))",
                            "symbols": [angle_symbol, input_symbol],
                            "input_symbols": [angle_symbol],
                            "source_statements": [],
                            "structural_dependencies": [],
                            "metadata": {
                                "input_angle_goal": angle_goal,
                                "semantic_origin": "explicit_cross_domain_materialization",
                            },
                        },
                        "kind": "deterministic_teaching_bridge",
                    },
                )
            result.setdefault(
                output_goal,
                {
                    "dependencies": tuple(_final_unique_chain(dependencies)),
                    "core_formula": formula,
                    "kind": "materialized_semantic_formula_application",
                    "source_event_id": event_id or None,
                },
            )
    return result


def _joint_midpoint_cosine_teaching_steps(
    record: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    """Return the certified AB/AE joint solve used by rhombus midpoint data.

    The cosine-law equation contains both AB and AE.  In the specific
    rhombus + midpoint + BE=sqrt(3) + 60-degree configuration it is a
    two-output system, not a pair of independent formula applications.  The
    reasoning renderer already has a dedicated, equation-preserving template
    for this system; exposing the same boundary in the DAG prevents the
    artificial AB -> AE -> AD -> BC -> AB cycle created by a naïve symbol
    expansion.
    """

    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    construction = str(
        record.get("construction_dsl")
        or (raw.get("construction_dsl") if isinstance(raw, Mapping) else "")
        or ""
    )
    statements: list[list[str]] = []
    for clause in construction.split(";"):
        tokens = clause.strip().lower().split()
        if tokens[:1] == ["assume"]:
            tokens = tokens[1:]
        if tokens:
            statements.append(tokens)

    for shape in statements:
        if len(shape) != 6 or shape[:2] != ["shape", "rhombus"]:
            continue
        first, second, _third, fourth = shape[2:]
        midpoint = next(
            (
                item[1]
                for item in statements
                if len(item) == 4
                and item[0] == "midp"
                and item[1] not in {first, fourth}
                and {item[2], item[3]} == {first, fourth}
            ),
            "",
        )
        if not midpoint:
            continue
        has_known_side = any(
            len(item) == 4
            and item[0] == "lconst"
            and {item[1], item[2]} == {second, midpoint}
            and item[3].replace(" ", "") == "sqrt(3)"
            for item in statements
        )
        has_opposite_angle = any(
            len(item) == 5
            and item[0] in {"angle3_const", "angle3_value"}
            and tuple(item[1:4]) in {
                (second, _third, fourth),
                (fourth, _third, second),
            }
            and item[4] == "1pi/3"
            for item in statements
        )
        if not has_known_side or not has_opposite_angle:
            continue
        base_goal = f"lcompute {first} {second}"
        half_goal = f"lcompute {first} {midpoint}"
        trig_goal = f"cos_compute {second} {first} {midpoint}"
        angle_goal = f"angle3_compute {second} {first} {midpoint}"
        base_symbol = _final_symbol_for_goal(base_goal)
        half_symbol = _final_symbol_for_goal(half_goal)
        known_symbol = _final_symbol_for_goal(f"lcompute {second} {midpoint}")
        trig_symbol = _final_symbol_for_goal(trig_goal)
        formula = {
            "formula_id": f"joint_midpoint_cosine:{first}:{second}:{midpoint}",
            "formula_name": "law_of_cosines",
            "formula_domain": "cross_domain",
            "equation": (
                f"Eq({known_symbol}**2, {base_symbol}**2 + {half_symbol}**2 "
                f"- 2*{base_symbol}*{half_symbol}*{trig_symbol})"
            ),
            "symbols": [base_symbol, half_symbol, known_symbol, trig_symbol],
            "semantic_required_symbols": [half_symbol, known_symbol, trig_symbol],
            "input_symbols": [trig_symbol],
            "source_statements": [
                f"shape rhombus {first} {second} {_third} {fourth}",
                f"midp {midpoint} {first} {fourth}",
                f"lconst {second} {midpoint} sqrt(3)",
                f"angle3_const {second} {_third} {fourth} 1pi/3",
            ],
            "structural_dependencies": ["rhombus_side_equality", "midpoint"],
            "metadata": {
                "teaching_joint_system": "midpoint_cosine",
                "co_output_goals": [base_goal, half_goal],
                "input_angle_goal": angle_goal,
            },
        }
        return {
            angle_goal: {
                "dependencies": (),
                "core_formula": {
                    "formula_id": f"rhombus_midpoint_angle:{second}:{first}:{midpoint}",
                    "formula_name": "angle3_topology",
                    "formula_domain": "angle3",
                    "equation": f"Eq({_final_symbol_for_goal(angle_goal)}, 1/3)",
                    "symbols": [_final_symbol_for_goal(angle_goal)],
                    "semantic_required_symbols": [],
                    "input_symbols": [],
                    "source_statements": [
                        f"shape rhombus {first} {second} {_third} {fourth}",
                        f"midp {midpoint} {first} {fourth}",
                        f"angle3_const {second} {_third} {fourth} 1pi/3",
                    ],
                    "metadata": {
                        "semantic_origin": "rhombus_midpoint_opposite_angle",
                        "input_angle_goal": f"angle3_compute {second} {_third} {fourth}",
                    },
                },
                "kind": "construction_angle_formula_application",
            },
            trig_goal: {
                "dependencies": (angle_goal,),
                "core_formula": {
                    "formula_id": f"angle_to_trig:joint:{trig_symbol}",
                    "formula_name": "angle_to_trig",
                    "formula_domain": "trig",
                    "equation": f"Eq({trig_symbol}, cos(pi*{_final_symbol_for_goal(angle_goal)}))",
                    "symbols": [_final_symbol_for_goal(angle_goal), trig_symbol],
                    "semantic_required_symbols": [_final_symbol_for_goal(angle_goal)],
                    "input_symbols": [_final_symbol_for_goal(angle_goal)],
                    "source_statements": [],
                    "metadata": {"input_angle_goal": angle_goal},
                },
                "kind": "deterministic_teaching_bridge",
            },
            base_goal: {
                "dependencies": (trig_goal,),
                "core_formula": formula,
                "kind": "joint_midpoint_cosine_system",
            },
            half_goal: {
                "dependencies": (base_goal,),
                "core_formula": {
                    "formula_id": f"midpoint_half:joint:{half_symbol}",
                    "formula_name": "length_affine",
                    "formula_domain": "length",
                    "equation": f"Eq({half_symbol}, {base_symbol}/2)",
                    "symbols": [base_symbol, half_symbol],
                    "semantic_required_symbols": [base_symbol],
                    "input_symbols": [base_symbol],
                    "source_statements": [f"midp {midpoint} {first} {fourth}"],
                    "metadata": {
                        "teaching_joint_system": "midpoint_cosine_follower",
                        "co_output_goals": [base_goal, half_goal],
                    },
                },
                "kind": "joint_midpoint_cosine_follower",
            },
        }
    return {}


def _final_lifted_trig_angle_step(
    step: Mapping[str, Any],
    *,
    output_goal: str,
    construction_dsl: str,
) -> dict[str, Any] | None:
    """Split a trig-valued theorem from its special-angle representation lift.

    Candidate canonicalization can expose ``angle3_compute`` as the public A
    while the selected formula still solves ``SIN/COS/TAN``.  Those are not
    one inference: first the geometric theorem computes the trig value, then
    the special-value bridge converts it to an angle.  Return both directed
    teaching edges so export never hangs the theorem formula directly on the
    angle node.
    """

    if not output_goal.startswith("angle3_compute "):
        return None
    formula = step.get("core_formula")
    if not isinstance(formula, Mapping):
        return None

    trig_goal = str(step.get("pre_lift_a_goal") or "")
    trig_symbol = str(step.get("a_symbol") or "")
    if not _final_is_trig_goal(trig_goal):
        trig_goal = _final_goal_from_symbol(trig_symbol, {}) or ""
    if not _final_is_trig_goal(trig_goal):
        output_key = _final_angle_key(output_goal)
        trig_symbol = next(
            (
                str(symbol)
                for symbol in formula.get("symbols") or ()
                if str(symbol).split("__", 1)[0] in {"SIN", "COS", "TAN"}
                and _final_angle_key_from_symbol(str(symbol)) == output_key
            ),
            "",
        )
        trig_goal = _final_goal_from_symbol(trig_symbol, {}) or ""
    if (
        not _final_is_trig_goal(trig_goal)
        or _final_angle_key(trig_goal) != _final_angle_key(output_goal)
    ):
        return None
    trig_symbol = _final_symbol_for_goal(trig_goal) or trig_symbol
    angle_symbol = _final_symbol_for_goal(output_goal) or ""
    if not trig_symbol or not angle_symbol:
        return None
    formula_name = str(formula.get("formula_name") or "")
    if formula_name in {"trig_to_angle3", "angle_to_trig"}:
        return None

    theorem_dependencies, theorem_formula = _final_formula_semantic_dependencies(
        formula,
        output_goal=trig_goal,
        construction_dsl=construction_dsl,
    )
    theorem_metadata = dict(theorem_formula.get("metadata") or {})
    theorem_metadata.update(
        {
            "teaching_output_goal": trig_goal,
            "lifted_public_goal": output_goal,
            "semantic_origin": "pre_lift_trig_computation",
        }
    )
    theorem_formula["metadata"] = theorem_metadata
    theorem_formula["solve_for"] = trig_symbol

    trig_kind = trig_goal.split()[0].split("_", 1)[0]
    bridge_formula = {
        "formula_id": f"trig_to_angle3:{trig_kind}",
        "formula_name": "trig_to_angle3",
        "formula_domain": "angle3",
        "equation": (
            f"Eq({angle_symbol}, {trig_kind}_inverse({trig_symbol})/pi)"
        ),
        "symbols": [trig_symbol, angle_symbol],
        "semantic_required_symbols": [trig_symbol],
        "input_symbols": [trig_symbol],
        "solve_for": angle_symbol,
        "source_statements": [],
        "structural_dependencies": ["runtime_trig_bridge"],
        "metadata": {
            "bridge": "trig_to_angle3",
            "trig_kind": trig_kind,
            "input_trig_goal": trig_goal,
            "output_angle_goal": output_goal,
            "semantic_origin": "candidate_representation_lift",
        },
    }
    return {
        "trig_goal": trig_goal,
        "theorem_dependencies": theorem_dependencies,
        "theorem_formula": theorem_formula,
        "angle_goal": output_goal,
        "bridge_formula": bridge_formula,
    }


def _final_record_lifted_trig_angle_step(
    record: Mapping[str, Any],
) -> dict[str, Any] | None:
    target_goal = str(record.get("a_goal") or "")
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else None
    if not target_goal.startswith("angle3_compute ") or not isinstance(plan, Mapping):
        return None
    construction_dsl = str(
        record.get("construction_dsl")
        or (raw.get("construction_dsl") if isinstance(raw, Mapping) else "")
        or ""
    )
    for field_name in ("teaching_steps", "expanded_steps", "steps"):
        for step in reversed(tuple(plan.get(field_name) or ())):
            if not isinstance(step, Mapping):
                continue
            step_goal = str(step.get("a_goal") or "")
            represented_goal = str(
                (step.get("representation_lift") or {}).get("output_angle_goal")
                if isinstance(step.get("representation_lift"), Mapping)
                else ""
            )
            if step_goal not in {target_goal, represented_goal} and not _final_is_trig_goal(step_goal):
                continue
            result = _final_lifted_trig_angle_step(
                step,
                output_goal=target_goal,
                construction_dsl=construction_dsl,
            )
            if result is not None:
                return result
    return None


def _declared_shape_side_teaching_certificate(
    record: Mapping[str, Any],
) -> tuple[tuple[str, ...], Mapping[str, Any]] | None:
    """Use a declared quadrilateral side property as one teaching action.

    Shape declarations are DSL macros: their immediate side equalities do not
    require a separate DDAR proof node.  Prefer this direct, target-containing
    relation over a later ratio-chasing residual or an unrelated congruence
    consequence.  Nontrivial structural facts discovered by DDAR are handled
    separately by the reasoning-graph expander.
    """

    target_goal = str(record.get("a_goal") or "")
    target_tokens = _final_goal_tokens(target_goal)
    if len(target_tokens) != 3 or target_tokens[0] != "lcompute":
        return None
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    # A direct one-goal replay certificate is normally the strongest possible
    # boundary.  Keep track of it here, but decide only after the declared
    # shape source side is known: when that source side is an explicit length
    # constant, the shape macro is both simpler and incapable of creating a
    # mutual BC <-> AD dependency.  This lets a rectangle's AB=CD beat an
    # unnecessarily expanded congruence certificate.
    has_direct_single_goal_certificate = isinstance(debug, Mapping) and any(
        isinstance(item, Mapping)
        and str(item.get("compute_goal") or "") == target_goal
        and str(item.get("replay_scope") or "") == "original_dsl_single_goal"
        for item in debug.get("base_direct_certificates") or ()
    )
    construction = str(
        record.get("construction_dsl")
        or (raw.get("construction_dsl") if isinstance(raw, Mapping) else "")
        or ""
    )

    def segment(first: str, second: str) -> tuple[str, str]:
        return tuple(sorted((first.casefold(), second.casefold())))

    target_segment = segment(target_tokens[1], target_tokens[2])
    explicit_segments: set[tuple[str, str]] = set()
    shape_rows: list[tuple[str, tuple[str, str, str, str], str]] = []
    for clause in re.split(r"[;\n]+", construction):
        tokens = clause.strip().split()
        if tokens[:1] == ["assume"]:
            tokens = tokens[1:]
        if len(tokens) == 4 and tokens[0].casefold() == "lconst":
            explicit_segments.add(segment(tokens[1], tokens[2]))
        if (
            len(tokens) == 6
            and tokens[0].casefold() == "shape"
            and tokens[1].casefold() in {"parallelogram", "rectangle", "rhombus", "square"}
        ):
            shape_rows.append((tokens[1].casefold(), tuple(tokens[2:6]), " ".join(tokens)))

    for shape, points, statement in shape_rows:
        a, b, c, d = points
        side_pairs = [
            (segment(a, b), segment(c, d)),
            (segment(b, c), segment(d, a)),
        ]
        if shape in {"rhombus", "square"}:
            sides = [segment(a, b), segment(b, c), segment(c, d), segment(d, a)]
            side_pairs = [
                (left, right)
                for left in sides
                for right in sides
                if left != right
            ]
        for left, right in side_pairs:
            if target_segment == left:
                source_segment = right
            elif target_segment == right:
                source_segment = left
            else:
                continue
            if (
                has_direct_single_goal_certificate
                and source_segment not in explicit_segments
            ):
                # With no explicit value on the opposite side, replacing the
                # replay certificate could introduce a reciprocal dependency.
                return None
            source_goal = "lcompute " + " ".join(source_segment)
            dependencies = () if source_segment in explicit_segments else (source_goal,)
            target_symbol = "LEN__" + "__".join(target_segment)
            source_symbol = "LEN__" + "__".join(source_segment)
            return dependencies, {
                "formula_id": f"shape_side_equality:{shape}:{source_symbol}:{target_symbol}",
                "formula_name": "length_affine",
                "formula_domain": "length",
                "equation": f"Eq({source_symbol} - {target_symbol}, 0)",
                "symbols": [source_symbol, target_symbol],
                "input_symbols": [] if not dependencies else [source_symbol],
                "semantic_required_symbols": [] if not dependencies else [source_symbol],
                "solve_for": target_symbol,
                "source_statements": [statement],
                "structural_dependencies": ["shape"],
                "metadata": {
                    "semantic_origin": "shape_side_equality",
                    "declared_shape": shape,
                },
            }
    return None


def _declared_shape_explicit_teaching_steps(
    record: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    """Materialize all selected/base side goals covered by a shape macro."""

    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    goals = [str(record.get("a_goal") or "")]
    if isinstance(debug, Mapping):
        goals.extend(
            str(item.get("compute_goal") or "")
            for item in debug.get("base_direct_certificates") or ()
            if isinstance(item, Mapping)
        )
    result: dict[str, Mapping[str, Any]] = {}
    for goal in _final_unique_chain(goals):
        candidate_record = dict(record)
        candidate_record["a_goal"] = goal
        certificate = _declared_shape_side_teaching_certificate(candidate_record)
        if certificate is None:
            continue
        dependencies, formula = certificate
        result[goal] = {
            "dependencies": dependencies,
            "core_formula": dict(formula),
            "kind": "declared_shape_macro_application",
        }
    return result


def _final_semantic_teaching_certificate(
    record: Mapping[str, Any],
) -> tuple[tuple[str, ...], Mapping[str, Any] | None] | None:
    """Return a semantic formula and its immediate teaching inputs.

    Solver provenance may choose a reduced equation involving only a leaf
    value.  Teaching construction instead selects one original geometric
    formula that actually contains the target and exposes every non-premise
    length in that formula.  If several formulas can explain the same target,
    prefer the one whose inputs agree with the candidate's selected B-set;
    this keeps ``AO, DO -> AD`` while choosing ``AD -> BC`` for a parallelogram
    side transfer.
    """

    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    if not isinstance(debug, Mapping):
        debug = {}
    target_goal = str(record.get("a_goal") or "")

    representation_lift = _final_record_lifted_trig_angle_step(record)
    if representation_lift is not None:
        return (
            (str(representation_lift["trig_goal"]),),
            dict(representation_lift["bridge_formula"]),
        )

    midpoint_shortcut = _midpoint_shortcut_teaching_certificate(record)
    if midpoint_shortcut is not None:
        return midpoint_shortcut

    shape_side = _declared_shape_side_teaching_certificate(record)
    if shape_side is not None:
        return shape_side

    # Prefer a verified one-formula direction for the selected target over a
    # solver-compressed equation system.  The latter is useful for proving
    # materializability, but it must not erase an acyclic sequence already
    # present in the base capability audit (AB -> BD -> AD in geoqa_4501).
    direct_certificates: list[
        tuple[tuple[int, str], tuple[str, ...], Mapping[str, Any]]
    ] = []
    for certificate in debug.get("base_direct_certificates") or ():
        if not isinstance(certificate, Mapping):
            continue
        if str(certificate.get("compute_goal") or "") != target_goal:
            continue
        if str(certificate.get("replay_scope") or "") != "requires_materialized_inputs":
            continue
        dependency = certificate.get("semantic_dependency_certificate")
        if not isinstance(dependency, Mapping):
            continue
        if str(dependency.get("status") or "") != "verified":
            continue
        if any(
            str(symbol)
            for symbol in dependency.get("joint_internal_symbols") or ()
        ):
            continue
        bundle = [
            dict(item)
            for item in certificate.get("teaching_formula_bundle") or ()
            if isinstance(item, Mapping)
            and str(item.get("formula_name") or "")
            not in {"", "minimal_equation_system", "length_affine_linearization"}
        ]
        teaching_formula = certificate.get("teaching_formula")
        if not bundle and isinstance(teaching_formula, Mapping):
            bundle = [dict(teaching_formula)]
        if len(bundle) != 1:
            continue
        target_symbol = str(certificate.get("target_symbol") or "")
        required_symbols = tuple(
            str(symbol)
            for symbol in dependency.get("required_computed_symbols") or ()
            if str(symbol) and str(symbol) != target_symbol
        )
        dependencies = tuple(
            dependency_goal
            for symbol in required_symbols
            for dependency_goal in [_final_goal_from_symbol(symbol, {})]
            if dependency_goal and dependency_goal != target_goal
        )
        if len(dependencies) != len(required_symbols):
            continue
        formula = dict(bundle[0])
        formula_symbols = {
            str(symbol) for symbol in formula.get("symbols") or () if str(symbol)
        }
        formula_equation = str(formula.get("equation") or "")
        if target_symbol not in formula_symbols and target_symbol not in formula_equation:
            continue
        formula["input_symbols"] = list(required_symbols)
        formula["semantic_required_symbols"] = list(required_symbols)
        formula["solve_for"] = target_symbol
        direct_certificates.append(
            (
                (len(dependencies), str(formula.get("formula_id") or "")),
                tuple(_final_unique_chain(dependencies)),
                formula,
            )
        )
    if direct_certificates:
        _rank, dependencies, formula = min(
            direct_certificates, key=lambda item: item[0]
        )
        return dependencies, formula

    core_formula = debug.get("core_formula")
    metadata = core_formula.get("metadata") if isinstance(core_formula, Mapping) else None
    if (
        isinstance(core_formula, Mapping)
        and isinstance(metadata, Mapping)
        and str(metadata.get("equation_kind") or "") == "minimal_equation_system"
    ):
        leaf_goals = tuple(
            str(goal)
            for goal in metadata.get("leaf_subgoals") or ()
            if str(goal) and str(goal) != target_goal
        )
        if leaf_goals:
            # Keep the compressed system as the selected teaching formula.
            # Its semantic steps are retained in metadata and rendered later;
            # selecting the first formula step here would turn CD back into the
            # unsupported one-line relation AC=CD.
            return leaf_goals, dict(core_formula)
    semantic_steps = (
        metadata.get("teaching_semantic_steps")
        if isinstance(metadata, Mapping)
        else None
    )
    if not semantic_steps:
        semantic_steps = debug.get("teaching_semantic_steps")
    if isinstance(semantic_steps, (list, tuple)):
        for step in semantic_steps:
            if not isinstance(step, Mapping):
                continue
            if str(step.get("output_goal") or "") != target_goal:
                continue
            inputs = tuple(
                str(goal)
                for goal in step.get("semantic_input_goals") or ()
                if str(goal) and str(goal) != target_goal
            )
            details = {
                key: step.get(key)
                for key in (
                    "formula_id", "formula_name", "equation", "metadata",
                    "source_statements", "structural_dependencies", "symbols",
                )
                if step.get(key) not in (None, "", [], ())
            }
            return inputs, details if details.get("formula_name") else None

    # The state-tree step is the selected teaching route.  Prefer its
    # non-residual core formula over alternate presentation evidence attached
    # to the same closure event.  This is what keeps the selected midpoint
    # route ``BD -> AD`` from being replaced by an unrelated ``AD=CD`` row.
    def canonical_length_symbol(left: str, right: str) -> str:
        a, b = sorted((str(left).lower(), str(right).lower()))
        return f"LEN__{a}__{b}"

    def explicit_length_symbols() -> set[str]:
        values: set[str] = set()
        construction_dsl = (
            str(raw.get("construction_dsl") or "") if isinstance(raw, Mapping) else ""
        )
        for clause in re.split(r"[;\n]+", construction_dsl):
            tokens = clause.strip().split()
            if tokens and tokens[0].lower() == "assume":
                tokens = tokens[1:]
            if len(tokens) == 4 and tokens[0].lower() == "lconst":
                values.add(canonical_length_symbol(tokens[1], tokens[2]))
        return values

    def midpoint_equation_system(
        formula: Mapping[str, Any],
        *,
        target_symbol: str,
        explicit_symbols: set[str],
    ) -> tuple[tuple[str, ...], Mapping[str, Any]] | None:
        """Expose midpoint halves as co-outputs, never as mutual prerequisites."""

        source_statements = tuple(
            str(item) for item in formula.get("source_statements") or () if str(item)
        )
        for statement in source_statements:
            tokens = statement.lower().split()
            if len(tokens) != 4 or tokens[0] != "midp":
                continue
            middle, left, right = tokens[1:4]
            whole_symbol = canonical_length_symbol(left, right)
            half_symbols = (
                canonical_length_symbol(left, middle),
                canonical_length_symbol(middle, right),
            )
            if target_symbol not in half_symbols:
                continue
            formula_symbols = {
                str(item) for item in formula.get("symbols") or () if str(item)
            }
            formula_equation = str(formula.get("equation") or "")
            required_symbols = {whole_symbol, *half_symbols}
            if not required_symbols.issubset(formula_symbols) and not all(
                symbol in formula_equation for symbol in required_symbols
            ):
                # A Pythagorean formula may cite a midpoint merely to justify
                # collinearity/perpendicularity.  That does not make the whole
                # segment an algebraic input of the Pythagorean step.
                continue
            whole_goal = _final_goal_from_symbol(whole_symbol, {})
            co_outputs = tuple(
                goal
                for goal in (
                    _final_goal_from_symbol(symbol, {}) for symbol in half_symbols
                )
                if goal
            )
            external_inputs = (
                (whole_goal,)
                if whole_goal and whole_symbol not in explicit_symbols
                else ()
            )
            details = dict(formula)
            details_metadata = dict(details.get("metadata") or {})
            details_metadata["teaching_equation_system"] = {
                "external_inputs": list(external_inputs),
                "co_outputs": list(co_outputs),
                "equations": [
                    str(formula.get("equation") or ""),
                    f"Eq({half_symbols[0]}, {half_symbols[1]})",
                ],
                "source_statement": statement,
            }
            details["metadata"] = details_metadata
            return tuple(external_inputs), details
        return None

    selected_core: Mapping[str, Any] | None = None
    selected_core_step: Mapping[str, Any] | None = None
    plan = debug.get("state_tree_plan")
    if isinstance(plan, Mapping):
        for step in reversed(tuple(plan.get("expanded_steps") or plan.get("steps") or ())):
            if not isinstance(step, Mapping) or str(step.get("a_goal") or "") != target_goal:
                continue
            value = step.get("core_formula")
            if isinstance(value, Mapping):
                selected_core = value
                selected_core_step = step
            break
    if isinstance(selected_core, Mapping):
        formula_name = str(selected_core.get("formula_name") or "")
        if formula_name not in {"minimal_equation_system", "length_affine_linearization"}:
            target_symbol = _final_symbol_for_goal(target_goal) or ""
            symbols = [str(symbol) for symbol in selected_core.get("symbols") or ()]
            if not symbols:
                symbols = re.findall(
                    r"(?:LEN|ANG3|ANGLE3|SIN|COS|TAN|AREA)__(?:[A-Za-z0-9_]+__?)+",
                    str(selected_core.get("equation") or ""),
                )
            explicit_symbols = explicit_length_symbols()
            midpoint_system = midpoint_equation_system(
                selected_core,
                target_symbol=target_symbol,
                explicit_symbols=explicit_symbols,
            )
            if midpoint_system is not None:
                return midpoint_system
            inputs = tuple(
                goal
                for symbol in symbols
                if symbol != target_symbol and symbol not in explicit_symbols
                if (goal := _final_goal_from_symbol(symbol, {})) is not None
                and goal != target_goal
            )
            inputs = tuple(dict.fromkeys(inputs))
            if target_symbol and target_symbol in symbols:
                return inputs, dict(selected_core)

            # Legacy fallback only.  Normal lifted candidates are split by
            # ``_final_record_lifted_trig_angle_step`` above into a theorem
            # edge that outputs trig and a separate trig->angle bridge.
            target_parts = target_symbol.split("__")
            bridge_symbol = next(
                (
                    symbol
                    for symbol in symbols
                    if str(symbol).split("__", 1)[0] in {"SIN", "COS", "TAN"}
                    and str(symbol).split("__")[1:] == target_parts[1:]
                ),
                None,
            ) if len(target_parts) == 4 and target_parts[0] in {"ANG3", "ANGLE3"} else None
            if bridge_symbol is not None and isinstance(selected_core_step, Mapping):
                selected_b_goals = tuple(
                    str(item)
                    for item in selected_core_step.get("b_goals") or ()
                    if str(item) and str(item) != target_goal
                )
                # Do not fuse the theorem into the angle root.  If an old
                # artifact reaches this compatibility branch without enough
                # information to construct the explicit bridge, leave it
                # unresolved; the SFT representation-lift gate will reject it.
                return None

    target_event = debug.get("target_event")
    if not isinstance(target_event, Mapping):
        return None
    target_symbol = _final_event_symbol(target_event)

    explicit_length_symbols: set[str] = set()
    construction_dsl = (
        str(raw.get("construction_dsl") or "") if isinstance(raw, Mapping) else ""
    )
    for clause in re.split(r"[;\n]+", construction_dsl):
        tokens = clause.strip().split()
        if tokens and tokens[0].lower() == "assume":
            tokens = tokens[1:]
        if len(tokens) == 4 and tokens[0].lower() == "lconst":
            explicit_length_symbols.add(canonical_length_symbol(tokens[1], tokens[2]))

    def normalize_goal(value: Any) -> str:
        if isinstance(value, Mapping):
            return str(value.get("compute_goal") or value.get("display") or "")
        return str(value or "")

    selected_b_goals = {
        normalize_goal(value)
        for value in (
            record.get("b_goals")
            or (raw.get("b_goals") if isinstance(raw, Mapping) else ())
            or ()
        )
        if normalize_goal(value)
    }
    formula_candidates: list[tuple[tuple[Any, ...], tuple[str, ...], Mapping[str, Any]]] = []
    for evidence in target_event.get("presentation_evidence") or ():
        if not isinstance(evidence, Mapping):
            continue
        formula_name = str(evidence.get("formula_name") or "")
        if not formula_name or formula_name in {
            "minimal_equation_system",
            "length_affine_linearization",
        }:
            continue
        evidence_symbols = [str(symbol) for symbol in evidence.get("symbols") or ()]
        evidence_equation = str(evidence.get("equation") or "")
        if target_symbol and target_symbol not in evidence_symbols and target_symbol not in evidence_equation:
            continue
        midpoint_system = midpoint_equation_system(
            evidence,
            target_symbol=target_symbol or "",
            explicit_symbols=explicit_length_symbols,
        )
        if midpoint_system is not None:
            return midpoint_system
        input_goals: list[str] = []
        for symbol in evidence_symbols:
            if symbol == target_symbol:
                continue
            if symbol in explicit_length_symbols:
                continue
            goal = _final_goal_from_symbol(symbol, symbol_to_goal={})
            if not goal or goal == target_goal:
                continue
            if goal not in input_goals:
                input_goals.append(goal)
        overlap = len(set(input_goals) & selected_b_goals)
        formula_priority = {
            "pythagorean": 0,
            "right_triangle_pythagorean_from_angle": 0,
            "global_contri": 1,
            "global_contrir": 1,
            "global_coll_between_numeric": 2,
            "global_parallel_transversal_similarity": 2,
        }.get(formula_name, 3)
        details = {
            key: evidence.get(key)
            for key in (
                "formula_id", "formula_name", "equation", "metadata",
                "source_statements", "structural_dependencies", "symbols",
            )
            if evidence.get(key) not in (None, "", [], ())
        }
        formula_candidates.append(
            ((-overlap, len(input_goals), formula_priority, formula_name), tuple(input_goals), details)
        )
    if not formula_candidates:
        return None
    _score, inputs, details = min(formula_candidates, key=lambda item: item[0])
    return inputs, details


def _final_semantic_teaching_dependencies(
    record: Mapping[str, Any],
) -> tuple[str, ...] | None:
    certificate = _final_semantic_teaching_certificate(record)
    return certificate[0] if certificate is not None else None


def _final_semantic_teaching_formula(
    record: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    certificate = _final_semantic_teaching_certificate(record)
    return certificate[1] if certificate is not None else None


def _final_formula_semantic_dependencies(
    formula: Mapping[str, Any],
    *,
    output_goal: str,
    construction_dsl: str,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Expose the mathematical input boundary of one teaching formula.

    A state-tree ``b_goals`` list is an execution/replay boundary.  Algebraic
    elimination can make that list much smaller than the quantities occurring
    in the formula that will be shown to a learner.  Virtual intermediate
    nodes must therefore use the formula boundary, exactly like selected root
    candidates do.  The compact execution boundary remains on the original
    plan step for replay and diagnostics.

    Explicit numeric facts are the sole exception: they are supplied by the
    DSL and need not become artificial compute actions in every teaching
    chain.  This applies to angle/trig constants as well as lengths.
    """

    annotated = dict(formula)
    output_symbol = _final_symbol_for_goal(output_goal) or str(output_goal)
    explicit_premise_symbols: set[str] = set()
    for clause in str(construction_dsl or "").split(";"):
        tokens = clause.strip().split()
        if tokens[:1] == ["assume"]:
            tokens = tokens[1:]
        if not tokens:
            continue
        predicate, args = tokens[0].lower(), tokens[1:]
        if predicate in {"lconst", "l2const"} and len(args) >= 2:
            first, second = sorted((args[0].lower(), args[1].lower()))
            explicit_premise_symbols.add(f"LEN__{first}__{second}")
            # Formula symbols conventionally preserve point spelling.  Keep
            # both orientations here, while the final graph continues to
            # canonicalize segment goals where appropriate.
            explicit_premise_symbols.update((
                f"LEN__{args[0]}__{args[1]}",
                f"LEN__{args[1]}__{args[0]}",
            ))
        elif predicate in {"angle3_const", "angle3_value"} and len(args) >= 3:
            forward = "__".join(args[:3])
            reverse = "__".join((args[2], args[1], args[0]))
            explicit_premise_symbols.update(
                {
                    f"ANG3__{forward}",
                    f"ANG3__{reverse}",
                    f"ANGLE3__{forward}",
                    f"ANGLE3__{reverse}",
                }
            )
        elif predicate in {"sinconst", "cosconst", "tanconst"} and len(args) >= 3:
            prefix = predicate[:-5].upper()
            forward = "__".join(args[:3])
            reverse = "__".join((args[2], args[1], args[0]))
            explicit_premise_symbols.update(
                {f"{prefix}__{forward}", f"{prefix}__{reverse}"}
            )

    raw_symbols = formula.get("semantic_required_symbols")
    if not raw_symbols:
        # ``input_symbols`` is intentionally not used as a primary source:
        # it is often the reduced execution B-set responsible for a hidden
        # AB/BC/AD dependency.  The equation symbol set is the semantic
        # boundary for a one-way teaching application.
        raw_symbols = formula.get("symbols") or ()
    semantic_symbols = tuple(
        str(symbol)
        for symbol in raw_symbols or ()
        if str(symbol) and str(symbol) != output_symbol
    )
    annotated["semantic_required_symbols"] = list(dict.fromkeys(semantic_symbols))

    dependencies: list[str] = []
    for symbol in semantic_symbols:
        canonical_symbol = symbol
        parts = symbol.split("__")
        if len(parts) == 3 and parts[0] == "LEN":
            first, second = sorted((parts[1].lower(), parts[2].lower()))
            canonical_symbol = f"LEN__{first}__{second}"
        if canonical_symbol in explicit_premise_symbols or symbol in explicit_premise_symbols:
            continue
        goal = _final_goal_from_symbol(symbol, {})
        if goal and goal != output_goal and _final_is_compute_goal(goal):
            dependencies.append(goal)
    return _final_unique_chain(dependencies), annotated


def _final_formula_with_direction(
    formula: Mapping[str, Any] | None,
    *,
    output_goal: str,
    input_goals: Iterable[str],
) -> dict[str, Any] | None:
    """Annotate a teaching formula with its one-way solve direction.

    A geometric equation can be rearranged to solve for several symbols.  A
    teaching edge must nevertheless represent one specific application: its
    output is solved from its listed inputs.  Persisting this direction makes
    it possible to distinguish ``cos(∠AOD) <- AD, AO, DO`` from the reverse
    ``AD <- cos(∠AOD), AO, DO`` and prevents the two orientations from forming
    a teaching cycle.
    """

    if not isinstance(formula, Mapping):
        return None
    annotated = dict(formula)
    metadata = annotated.get("metadata") if isinstance(annotated.get("metadata"), Mapping) else {}
    if (
        str(annotated.get("formula_name") or "") == "structural_triangle_proof"
        or bool(metadata.get("teaching_relation_node"))
    ):
        # These nodes depend on an explicit prove/fact node, not on algebraic
        # symbols.  Falling back to every formula symbol would turn a ratio
        # consequence into spurious lcompute prerequisites.
        annotated["solve_for"] = output_goal
        annotated["input_symbols"] = []
        return annotated
    output_symbol = _final_symbol_for_goal(output_goal) or str(output_goal)
    formula_name = str(annotated.get("formula_name") or "")
    # Keep the semantic equation boundary separate from the one-way planning
    # boundary.  For cosine law, the equation genuinely contains every side
    # symbol (including a second unknown such as AE); replacing that set with
    # the current B-list made an underdetermined application look complete.
    if formula_name == "law_of_cosines":
        semantic_required_symbols = [
            str(symbol)
            for symbol in formula.get("symbols") or ()
            if str(symbol) and str(symbol) != output_symbol
        ]
    elif formula.get("semantic_required_symbols"):
        semantic_required_symbols = [
            str(symbol)
            for symbol in formula.get("semantic_required_symbols") or ()
            if str(symbol) and str(symbol) != output_symbol
        ]
    elif formula.get("input_symbols"):
        semantic_required_symbols = [
            str(symbol)
            for symbol in formula.get("input_symbols") or ()
            if str(symbol) and str(symbol) != output_symbol
        ]
    else:
        semantic_required_symbols = [
            str(symbol)
            for symbol in formula.get("symbols") or ()
            if str(symbol) and str(symbol) != output_symbol
        ]
    annotated["semantic_required_symbols"] = list(dict.fromkeys(semantic_required_symbols))
    input_symbols = [
        symbol
        for symbol in (
            _final_symbol_for_goal(str(goal)) for goal in input_goals if str(goal)
        )
        if symbol and symbol != output_symbol
    ]
    if not input_symbols:
        input_symbols = [
            str(symbol)
            for symbol in formula.get("symbols") or ()
            if str(symbol) and str(symbol) != output_symbol
        ]
    annotated["solve_for"] = output_symbol
    annotated["plan_input_symbols"] = list(dict.fromkeys(input_symbols))
    annotated["input_symbols"] = list(dict.fromkeys(input_symbols))
    return annotated


def _final_plan_reasoning_dependencies(
    record: Mapping[str, Any],
) -> tuple[tuple[str, ...], str, Mapping[str, Any] | None] | None:
    """Return the immediate teaching inputs of the selected plan step.

    A target event may have been discovered through a different valid formula
    than the one selected by the candidate planner.  For example, Heron's
    formula can first materialize a triangle area although the chosen plan is
    base-times-height.  Teaching chains must follow the chosen ``core_formula``
    and its ``b_goals``; event ancestry remains solver/debug provenance only.
    """

    target_goal = str(record.get("a_goal") or "")
    raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
    plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else None
    if not target_goal or not isinstance(plan, Mapping):
        return None

    steps = plan.get("expanded_steps") or plan.get("steps") or ()
    selected_plan_step = next(
        (
            step
            for step in reversed(tuple(steps))
            if isinstance(step, Mapping) and str(step.get("a_goal") or "") == target_goal
        ),
        None,
    )

    selected_plan_b_goals = tuple(
        goal
        for goal in _final_unique_chain(
            str(item)
            for item in (
                selected_plan_step.get("b_goals")
                if isinstance(selected_plan_step, Mapping)
                else ()
            )
            if str(item)
        )
        if goal != target_goal and _final_is_compute_goal(goal)
    )

    semantic_dependencies = _final_semantic_teaching_dependencies(record)
    if semantic_dependencies is not None:
        # Do not attach the reduced ``minimal_equation_system`` as the
        # teaching edge's formula.  The selected candidate's own reasoning
        # graph (or a synthetic midpoint leaf) will render the semantic
        # formula, while this dependency set keeps every required intermediate
        # in the teaching DAG.
        semantic_formula = _final_semantic_teaching_formula(record)
        # Preserve the selected event route.  In particular, ``b_events`` is
        # the immutable witness chosen by the candidate planner; replacing it
        # with a bare core_formula would force later export code to pick an
        # arbitrary same-goal closure event (for example tan -> angle instead
        # of the selected triangle-sum derivation of ∠BAC).
        teaching_step = dict(selected_plan_step) if isinstance(selected_plan_step, Mapping) else {}
        if isinstance(semantic_formula, Mapping):
            teaching_step["core_formula"] = dict(semantic_formula)
        if not teaching_step:
            teaching_step = None
        semantic_formula_name = str(
            (semantic_formula or {}).get("formula_name") or ""
        ) if isinstance(semantic_formula, Mapping) else ""
        semantic_formula_domain = str(
            (semantic_formula or {}).get("formula_domain") or ""
        ) if isinstance(semantic_formula, Mapping) else ""
        is_same_domain_angle_formula = (
            semantic_formula_name in {
                "angle_system_replay_closure",
                "angle3_const",
                "angle3_eq",
                "angle3_topology",
                "triangle_sum",
                "supplementary",
                "parallel_transversal",
            }
            or semantic_formula_domain == "angle3"
        )
        if (
            target_goal.startswith("angle3_compute ")
            and selected_plan_b_goals
            and is_same_domain_angle_formula
        ):
            # A same-domain angle closure may traverse several base facts and
            # aliases internally.  Its selected B-set already isolates the
            # one non-initial, cross-domain materialization boundary.  Do not
            # replace that compact replay contract with every algebraic input
            # of a triangle-sum or parallel equation.
            replay_formula = dict(semantic_formula or {})
            replay_metadata = dict(replay_formula.get("metadata") or {})
            replay_metadata["teaching_mode"] = "same_domain_angle_replay"
            replay_metadata["underlying_formula"] = dict(semantic_formula or {})
            raw_dsl = str(raw.get("construction_dsl") or "") if isinstance(raw, Mapping) else ""
            rectangle_match = re.search(
                r"(?:^|[;\n]\s*)assume\s+shape\s+rectangle\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)",
                raw_dsl,
                flags=re.IGNORECASE,
            )
            target_parts = target_goal.split()
            input_parts = selected_plan_b_goals[0].split()
            if (
                rectangle_match is not None
                and len(target_parts) == 4
                and len(input_parts) == 4
                and target_parts[0] == "angle3_compute"
                and input_parts[0] == "angle3_compute"
            ):
                a, b, c, d = (item.lower() for item in rectangle_match.groups())
                if (
                    tuple(item.lower() for item in target_parts[1:]) == (a, c, d)
                    and tuple(item.lower() for item in input_parts[1:]) == (a, c, b)
                ):
                    replay_metadata["teaching_strategy"] = "rectangle_diagonal_angle"
                    replay_metadata["rectangle_points"] = [a, b, c, d]
                    replay_metadata["known_angle_goal"] = selected_plan_b_goals[0]
            replay_formula["metadata"] = replay_metadata
            replay_formula["formula_name"] = "angle_system_replay_closure"
            replay_formula["formula_id"] = (
                str(replay_formula.get("formula_id") or "angle_system")
                + ":same_domain_replay"
            )
            replay_formula["input_symbols"] = [
                symbol
                for symbol in (
                    _final_symbol_for_goal(goal) for goal in selected_plan_b_goals
                )
                if symbol
            ]
            if isinstance(teaching_step, Mapping):
                teaching_step = dict(teaching_step)
                teaching_step["core_formula"] = replay_formula
            return (
                selected_plan_b_goals,
                "state_tree_plan_cross_domain_boundary",
                teaching_step,
            )
        return semantic_dependencies, "semantic_teaching_certificate", teaching_step

    # A compressed affine candidate can hide a semantically essential
    # intermediate quantity.  Its selected B-set may contain only the leaf
    # input, while the persisted provenance event DAG explicitly records the
    # intermediate event(s).  For the final teaching chain, expose that full
    # audited path.  This keeps the chain and reasoning text aligned without
    # changing the solver's replay contract.
    if str(record.get("candidate_role") or "") == "compressed_equation_system":
        provenance = tuple(
            item
            for item in _final_record_provenance_chain(record)
            if _final_is_compute_goal(item)
        )
        if target_goal in provenance:
            target_index = provenance.index(target_goal)
            dependencies = _final_unique_chain(provenance[:target_index])
            if dependencies:
                return dependencies, "semantic_provenance_chain", None

    for step in reversed(tuple(steps)):
        if not isinstance(step, Mapping) or str(step.get("a_goal") or "") != target_goal:
            continue
        # ``b_goals`` is the replay prefix accumulated by the candidate
        # planner, not necessarily the direct inputs of this one formula
        # application.  Recover immediate teaching parents from the selected
        # target event first: AE -> DE -> DF must not become both
        # AE -> DF and DE -> DF merely because AE was replayed earlier.
        target_event = step.get("a_event")
        if not isinstance(target_event, Mapping):
            target_event = debug.get("target_event") if isinstance(debug, Mapping) else None
        b_events = [
            event
            for event in step.get("b_events") or ()
            if isinstance(event, Mapping)
        ]
        by_event_id = {
            str(event.get("event_id")): event
            for event in b_events
            if event.get("event_id")
        }
        by_symbol = {
            _final_event_symbol(event): event
            for event in b_events
            if _final_event_symbol(event)
        }
        immediate: list[str] = []
        if isinstance(target_event, Mapping):
            for event_id in target_event.get("support_event_ids") or ():
                support = by_event_id.get(str(event_id))
                if support is not None:
                    support_goal = _final_event_goal(support)
                    if support_goal:
                        immediate.append(support_goal)
            for symbol in _final_event_materialization_symbols(target_event):
                support = by_symbol.get(str(symbol))
                if support is not None:
                    support_goal = _final_event_goal(support)
                    if support_goal:
                        immediate.append(support_goal)
        immediate_dependencies = tuple(
            goal
            for goal in _final_unique_chain(immediate)
            if goal != target_goal and _final_is_compute_goal(goal)
        )
        if immediate_dependencies:
            return immediate_dependencies, "state_tree_plan_direct_event", step
        dependencies = tuple(
            goal
            for goal in _final_unique_chain(
                str(item) for item in (step.get("b_goals") or ()) if str(item)
            )
            if goal != target_goal and _final_is_compute_goal(goal)
        )
        return dependencies, "state_tree_plan_core_formula", step
    return None


def _rewrite_final_dataset_chains(
    records: Iterable[dict[str, Any]],
    *,
    explanation_records: Iterable[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], ...]:
    rows = [dict(record) for record in records]
    context_rows = [dict(record) for record in (explanation_records or rows)]
    seen_context = {str(record.get("id") or id(record)) for record in context_rows}
    for record in rows:
        key = str(record.get("id") or id(record))
        if key not in seen_context:
            context_rows.append(dict(record))
            seen_context.add(key)

    # A solver-mounted value is not automatically a teaching premise.  The
    # closure deliberately caches private angle/trig values, but a replaying
    # solver only receives quantities that occurred earlier in the teaching
    # chain.  Therefore the hard boundary below is restricted to *explicit*
    # DSL constants; base-direct and derived-private values stay expandable B
    # nodes.
    teaching_mounted_known_symbols: set[str] = set()
    teaching_mounted_known_goals: set[str] = set()
    teaching_explicit_premise_goals: set[str] = set()
    teaching_base_direct_symbols: set[str] = set()
    teaching_base_direct_goals: set[str] = set()
    for record in context_rows:
        known_symbols, known_goals = _final_record_mounted_known(record)
        teaching_mounted_known_symbols.update(known_symbols)
        teaching_mounted_known_goals.update(known_goals)
        raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
        debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
        if isinstance(debug, Mapping):
            for certificate in debug.get("base_direct_certificates") or ():
                if not isinstance(certificate, Mapping):
                    continue
                if certificate.get("target_symbol"):
                    teaching_base_direct_symbols.add(str(certificate["target_symbol"]))
                if certificate.get("compute_goal"):
                    teaching_base_direct_goals.add(str(certificate["compute_goal"]))

        raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
        construction = str(
            record.get("construction_dsl")
            or (raw.get("construction_dsl") if isinstance(raw, Mapping) else "")
            or ""
        )
        for statement in construction.split(";"):
            tokens = statement.strip().split()
            if tokens and tokens[0] == "assume":
                tokens = tokens[1:]
            if not tokens:
                continue
            predicate, args = tokens[0], tokens[1:]
            if predicate in {"lconst", "l2const"} and len(args) >= 2:
                teaching_explicit_premise_goals.add(f"lcompute {args[0]} {args[1]}")
                # Length goals are unoriented, while the formula pool can
                # spell the same segment in the reverse direction.
                teaching_explicit_premise_goals.add(f"lcompute {args[1]} {args[0]}")
            elif predicate in {"angle3_const", "angle3_value"} and len(args) >= 3:
                suffix = " ".join(args[:3])
                teaching_explicit_premise_goals.update(
                    _final_angle_goal_aliases(f"angle3_compute {suffix}")
                )
                # An angle value in the DSL is not itself a materialized
                # SIN/COS/TAN fact.  Trig belongs to a separate algebraic
                # domain in the replay solver, so it must be emitted as a
                # preceding subgoal whenever a later cross-domain formula
                # needs it.  Only explicit sinconst/cosconst/tanconst below
                # can enter the initial materialized set directly.
            elif predicate in {"sinconst", "cosconst", "tanconst"} and len(args) >= 3:
                teaching_explicit_premise_goals.add(
                    f"{predicate[:-5]}_compute {' '.join(args[:3])}"
                )

    def is_teaching_mounted_known(goal: str) -> bool:
        goal_text = str(goal or "")
        if not goal_text:
            return False
        return goal_text in teaching_explicit_premise_goals

    goal_set = {
        str(record.get("a_goal")) for record in context_rows if record.get("a_goal")
    }
    records_by_goal: dict[str, list[dict[str, Any]]] = {}
    for record in context_rows:
        goal = str(record.get("a_goal") or "")
        if goal:
            records_by_goal.setdefault(goal, []).append(record)

    event_id_to_goal: dict[str, str] = {}
    symbol_to_goal: dict[str, str] = {}
    event_id_to_event: dict[str, Mapping[str, Any]] = {}
    goal_to_event: dict[str, Mapping[str, Any]] = {}
    goal_to_event_owner: dict[str, Mapping[str, Any]] = {}

    def teaching_event_rank(event: Mapping[str, Any]) -> tuple[int, int, str]:
        """Prefer a short, same-domain teaching witness for one goal.

        A root angle can be available through both a triangle-sum event and a
        later trig round-trip.  The latter has fewer *immediate* inputs but
        expands to several unnecessary compute nodes.  This stable local
        preference keeps the direct angle theorem as the replay certificate.
        """

        formula_names = [
            str(item.get("formula_name") or "")
            for item in event.get("presentation_evidence") or ()
            if isinstance(item, Mapping) and item.get("formula_name")
        ]
        formula_name = formula_names[0] if formula_names else ""
        formula_rank = {
            "angle3_const": 0,
            "angle3_value": 0,
            "triangle_sum": 1,
            "angle3_eq": 1,
            "global_circle_central_inscribed_minor": 1,
            "angle_to_trig": 2,
            "trig_alias": 2,
            "trig_to_angle3": 4,
        }.get(formula_name, 3)
        inputs = _final_event_materialization_symbols(event)
        nonpremise_inputs = sum(
            1
            for symbol in inputs
            if (_final_goal_from_symbol(symbol, {}) or "")
            not in teaching_explicit_premise_goals
        )
        return (formula_rank, nonpremise_inputs, str(event.get("event_id") or ""))

    for record in context_rows:
        for event in _final_record_graph_events(record):
            goal = _final_event_goal(event)
            if not goal:
                continue
            event_id = event.get("event_id")
            if event_id:
                event_id_text = str(event_id)
                event_id_to_goal.setdefault(event_id_text, goal)
                event_id_to_event.setdefault(event_id_text, event)
            symbol = _final_event_symbol(event)
            if symbol:
                symbol_to_goal.setdefault(symbol, goal)
            event_constant = event.get("constant") if isinstance(event, Mapping) else None
            event_source = (
                str(event_constant.get("source") or "")
                if isinstance(event_constant, Mapping)
                else ""
            )
            existing_event = goal_to_event.get(goal)
            existing_constant = (
                existing_event.get("constant")
                if isinstance(existing_event, Mapping)
                else None
            )
            existing_source = (
                str(existing_constant.get("source") or "")
                if isinstance(existing_constant, Mapping)
                else ""
            )
            source_rank = {
                "premise": 0,
                "private": 0,
                "ddar": 0,
                "discovery": 1,
            }
            if (
                goal not in goal_to_event
                or source_rank.get(event_source, 2)
                < source_rank.get(existing_source, 2)
                or (
                    source_rank.get(event_source, 2)
                    == source_rank.get(existing_source, 2)
                    and teaching_event_rank(event) < teaching_event_rank(existing_event)
                )
            ):
                goal_to_event[goal] = event
                goal_to_event_owner[goal] = record

    def event_dependencies_for_goal(goal: str) -> tuple[str, ...]:
        """Return a closure event's direct compute parents, if it has no B/A row.

        Candidate filtering can intentionally omit an intermediate target from
        the final dataset even though it is needed to explain a selected
        sample.  Its event still contains an auditable local dependency edge;
        use that edge for teaching-DAG expansion rather than treating the
        intermediate as an unexplained leaf.
        """

        event = goal_to_event.get(goal)
        if event is None:
            return ()
        dependencies: list[str] = []
        for event_id in event.get("support_event_ids") or ():
            dependencies.append(event_id_to_goal.get(str(event_id), ""))
        for symbol in _final_event_materialization_symbols(event):
            dependencies.append(symbol_to_goal.get(str(symbol), ""))
        return tuple(
            dependency
            for dependency in _final_unique_chain(dependencies)
            if (
                dependency
                and dependency != goal
                and _final_is_compute_goal(dependency)
                and not is_teaching_mounted_known(dependency)
            )
        )

    def record_key(record: Mapping[str, Any]) -> str:
        return str(record.get("id") or id(record))

    def original_chain_for(record: Mapping[str, Any]) -> tuple[str, ...]:
        return _final_record_replay_chain(record)

    dependency_by_record: dict[str, tuple[str, ...]] = {}
    dependency_source_by_record: dict[str, str] = {}
    teaching_step_by_record: dict[str, Mapping[str, Any]] = {}
    # A semantic formula route is a complete, intentionally selected formula
    # DAG.  Its intermediate events can be the very same closure events as
    # other candidates, whose default provenance may be an affine residual.
    # Keep the plan-step binding separately so recursive export does not
    # replace (for example) the selected ``BO -> CO`` radius transfer with a
    # globally preferred but longer cosine reconstruction of ``CO``.
    semantic_route_record_keys: set[str] = set()
    semantic_step_by_event_id: dict[str, Mapping[str, Any]] = {}
    for record in context_rows:
        goal = str(record.get("a_goal") or "")
        original_chain = original_chain_for(record)
        # A structural B is an intervention, not an optional explanation
        # hint.  The dynamic compute planner below is allowed to expand its
        # numerical consequences, but it must never replace this action with
        # one of those downstream ``*_compute`` nodes.  Older candidates kept
        # the action only in discovery_debug, which is why e.g. geoqa_5617
        # exported ``angle3_compute b o d`` as B instead of the original
        # ``prove angle3_eq a c d b c d``.
        raw_candidate_for_prefix = (
            record.get("raw_candidate") if isinstance(record, Mapping) else None
        )
        raw_debug_for_prefix = (
            raw_candidate_for_prefix.get("discovery_debug")
            if isinstance(raw_candidate_for_prefix, Mapping)
            else {}
        )
        structural_actions = (
            raw_debug_for_prefix.get("structural_prove_actions")
            if isinstance(raw_debug_for_prefix, Mapping)
            else ()
        )
        structural_prefix = []
        for action in structural_actions or ():
            tokens = (
                action if isinstance(action, (list, tuple)) else str(action).split()
            )
            text = " ".join(str(item) for item in tokens if str(item))
            if text:
                structural_prefix.append(
                    text if text.startswith("prove ") else f"prove {text}"
                )
        prefix = _final_unique_chain(
            (*[item for item in original_chain if item.startswith("prove ")], *structural_prefix)
        )
        raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
        debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
        plan_result = _final_plan_reasoning_dependencies(record)
        if plan_result is not None:
            dependencies, source, plan_step = plan_result
            if plan_step is not None:
                teaching_step_by_record[record_key(record)] = plan_step
        elif isinstance(debug, Mapping) and bool(debug.get("semantic_route_selected")):
            semantic_route_record_keys.add(record_key(record))
            state_tree_plan = debug.get("state_tree_plan")
            if isinstance(state_tree_plan, Mapping):
                for semantic_step in state_tree_plan.get("steps") or ():
                    if not isinstance(semantic_step, Mapping):
                        continue
                    semantic_event = semantic_step.get("a_event")
                    semantic_event_id = (
                        str(semantic_event.get("event_id") or "")
                        if isinstance(semantic_event, Mapping)
                        else ""
                    )
                    if semantic_event_id:
                        semantic_step_by_event_id.setdefault(
                            semantic_event_id, semantic_step
                        )
        elif (
            isinstance(debug, Mapping)
            and bool(prefix)
            and _debug_is_direct_structural_length_feedback(
                goal=goal,
                debug=debug,
                has_prove_prefix=True,
            )
        ):
            dependencies = tuple(
                item
                for item in _final_record_unknown_b_goal_displays(
                    record,
                    target_goal=goal,
                )
                if item != goal and _final_is_compute_goal(item)
            )
            source = "direct_structural_length_feedback"
        elif (
            isinstance(debug, Mapping)
            and bool(prefix)
            and _final_is_length_goal(goal)
            and _debug_has_right_triangle_length_target(debug)
        ):
            dependencies = ()
            source = "direct_right_triangle_length_output"
        else:
            direct_dependencies, direct_source = _final_direct_reasoning_dependencies(
                record,
                event_id_to_goal=event_id_to_goal,
                symbol_to_goal=symbol_to_goal,
            )
            hints = _final_semantic_chain_hints(goal, goal_set=goal_set)
            if direct_dependencies:
                dependencies = direct_dependencies
                source = direct_source
            elif hints is not None:
                dependencies = hints
                source = "semantic_hints"
            else:
                dependencies = _final_record_support_goals(
                    record,
                    goal_set=goal_set,
                    event_id_to_goal=event_id_to_goal,
                    symbol_to_goal=symbol_to_goal,
                )
                source = "support_goals"
        dependency_by_record[record_key(record)] = tuple(
            dependency
            for dependency in dependencies
            if not is_teaching_mounted_known(dependency)
        )
        dependency_source_by_record[record_key(record)] = source

    # Teaching-only intermediate steps are not promoted to the global A
    # candidate pool: their purpose is to make every selected formula input
    # replayable in the inference graph.  A goal can have several valid
    # formula routes across different candidate rows, so the candidate owner
    # must be part of the key.  The goal-only map remains a fallback solely
    # for ownerless synthetic nodes; using it for a selected record caused a
    # midpoint-area route from one candidate to overwrite another candidate's
    # direct base-height route.
    virtual_teaching_step_by_goal: dict[str, Mapping[str, Any]] = {}
    virtual_teaching_step_by_record_goal: dict[tuple[str, str], Mapping[str, Any]] = {}

    def register_virtual_teaching_step(
        record: Mapping[str, Any],
        virtual_goal: str,
        virtual_step: Mapping[str, Any],
        *,
        replace_ordinary: bool = False,
    ) -> None:
        owner_key = (record_key(record), virtual_goal)
        existing = virtual_teaching_step_by_record_goal.get(owner_key)
        if existing is None:
            virtual_teaching_step_by_record_goal[owner_key] = virtual_step
        elif replace_ordinary and str(existing.get("kind") or "") in {
            "synthetic_teaching_leaf",
            "selected_plan_application",
        }:
            virtual_teaching_step_by_record_goal[owner_key] = virtual_step

        global_existing = virtual_teaching_step_by_goal.get(virtual_goal)
        if global_existing is None:
            virtual_teaching_step_by_goal[virtual_goal] = virtual_step

    def virtual_teaching_step_for(
        virtual_goal: str,
        owner: Mapping[str, Any] | None,
    ) -> Mapping[str, Any] | None:
        if owner is not None:
            return virtual_teaching_step_by_record_goal.get(
                (record_key(owner), virtual_goal)
            )
        return virtual_teaching_step_by_goal.get(virtual_goal)

    # A lifted special-angle candidate has two outputs even though execution
    # canonicalization exposes only the final angle as A.  Register both
    # teaching edges before ordinary plan/event fallbacks can turn the trig
    # value into an unexplained leaf or attach its theorem to the angle root.
    for record in context_rows:
        lifted_step = _final_record_lifted_trig_angle_step(record)
        if lifted_step is None:
            continue
        trig_goal = str(lifted_step["trig_goal"])
        angle_goal = str(lifted_step["angle_goal"])
        register_virtual_teaching_step(
            record,
            trig_goal,
            {
                "dependencies": tuple(lifted_step["theorem_dependencies"]),
                "core_formula": dict(lifted_step["theorem_formula"]),
                "kind": "pre_lift_trig_formula_application",
            },
            replace_ordinary=True,
        )
        register_virtual_teaching_step(
            record,
            angle_goal,
            {
                "dependencies": (trig_goal,),
                "core_formula": dict(lifted_step["bridge_formula"]),
                "kind": "representation_lift_bridge",
            },
            replace_ordinary=True,
        )

    for record in context_rows:
        # Register coupled systems before ordinary single-output shortcuts.
        # Their two outputs are mathematically co-solved, so an affine or
        # cosine event for one member must not overwrite this acyclic route.
        for virtual_goal, virtual_step in _joint_midpoint_cosine_teaching_steps(record).items():
            register_virtual_teaching_step(record, virtual_goal, virtual_step)
        for step_source in (
            _declared_shape_explicit_teaching_steps(record),
            _base_direct_explicit_teaching_steps(record),
            _midpoint_explicit_teaching_steps(record),
        ):
            for virtual_goal, virtual_step in step_source.items():
                existing = virtual_teaching_step_by_record_goal.get(
                    (record_key(record), virtual_goal)
                )
                if existing is None:
                    register_virtual_teaching_step(record, virtual_goal, virtual_step)
                    continue
                existing_formula = existing.get("core_formula") if isinstance(existing, Mapping) else None
                candidate_formula = (
                    virtual_step.get("core_formula") if isinstance(virtual_step, Mapping) else None
                )
                if (
                    isinstance(existing_formula, Mapping)
                    and isinstance(candidate_formula, Mapping)
                    and str(existing_formula.get("equation") or "")
                    == str(candidate_formula.get("equation") or "")
                ):
                    continue
                # Competing virtual routes are deliberately not silently
                # merged. The existing dependency/audit selection remains
                # authoritative; a later coverage check rejects it if its
                # inputs are incomplete.

    # ``support_plan`` candidates retain their complete action route under
    # ``expanded_steps``.  The final step's compact B-set alone is not a
    # teaching derivation of its B angle: e.g. DAE still requires AD.  Promote
    # every expanded plan step to a virtual edge so the teaching DAG cannot
    # truncate ``AD -> ∠DAE`` into a trig-to-angle synthetic leaf.
    for record in context_rows:
        raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
        debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
        plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else None
        construction_dsl = str(
            record.get("construction_dsl")
            or (raw.get("construction_dsl") if isinstance(raw, Mapping) else "")
            or ""
        )
        if not isinstance(plan, Mapping):
            continue
        for step in plan.get("expanded_steps") or ():
            if not isinstance(step, Mapping):
                continue
            output = str(step.get("a_goal") or "")
            formula = step.get("core_formula")
            if not output or not isinstance(formula, Mapping):
                continue
            lifted_step = _final_lifted_trig_angle_step(
                step,
                output_goal=output,
                construction_dsl=construction_dsl,
            )
            if lifted_step is not None:
                trig_goal = str(lifted_step["trig_goal"])
                register_virtual_teaching_step(
                    record,
                    trig_goal,
                    {
                        "dependencies": tuple(lifted_step["theorem_dependencies"]),
                        "core_formula": dict(lifted_step["theorem_formula"]),
                        "kind": "pre_lift_trig_formula_application",
                    },
                    replace_ordinary=True,
                )
                register_virtual_teaching_step(
                    record,
                    output,
                    {
                        "dependencies": (trig_goal,),
                        "core_formula": dict(lifted_step["bridge_formula"]),
                        "kind": "representation_lift_bridge",
                    },
                    replace_ordinary=True,
                )
                continue
            execution_inputs = tuple(
                str(item)
                for item in step.get("b_goals") or ()
                if str(item) and str(item) != output and _final_is_compute_goal(str(item))
            )
            inputs, teaching_formula = _final_formula_semantic_dependencies(
                formula,
                output_goal=output,
                construction_dsl=construction_dsl,
            )
            # Formula-free same-domain replay closures are the only valid
            # fallback to the compact B-set.  For every algebraic formula an
            # empty semantic boundary means it is a premise/definition, not
            # an invitation to smuggle in a reduced solver dependency.
            if not inputs and not teaching_formula.get("semantic_required_symbols"):
                inputs = execution_inputs
            if not inputs:
                continue
            candidate = {
                "dependencies": inputs,
                "core_formula": teaching_formula,
                "kind": "expanded_plan_formula_application",
                "execution_dependencies": execution_inputs,
            }
            existing = virtual_teaching_step_by_record_goal.get(
                (record_key(record), output)
            )
            if existing is None:
                register_virtual_teaching_step(record, output, candidate)
                continue
            # Never overwrite a dedicated direct-certificate route.  For an
            # ordinary synthetic angle leaf, however, the expanded state-tree
            # plan is strictly more informative and must win.
            existing_kind = str(existing.get("kind") or "")
            if existing_kind in {"synthetic_teaching_leaf", "selected_plan_application"}:
                register_virtual_teaching_step(
                    record,
                    output,
                    candidate,
                    replace_ordinary=True,
                )

    def minimize_midpoint_whole_dependencies(
        record: Mapping[str, Any],
        dependencies: Iterable[str],
    ) -> tuple[tuple[str, ...], bool]:
        """Prefer a midpoint-doubling relation for a whole-segment goal.

        The solver may retain both halves of a midpoint segment as external
        B-goals because both events were materialized in one closure round.
        For teaching, a whole segment should use the shortest verified
        relation ``whole = 2 * half`` when one half is already selected.  The
        original replay/provenance data is kept separately and is therefore
        unaffected by this SFT-facing reduction.
        """

        goal_tokens = _final_goal_tokens(str(record.get("a_goal") or ""))
        if len(goal_tokens) != 3 or goal_tokens[0] != "lcompute":
            return tuple(str(item) for item in dependencies), False
        target_points = frozenset(item.lower() for item in goal_tokens[1:3])
        raw = record.get("raw_candidate")
        construction_dsl = raw.get("construction_dsl") if isinstance(raw, Mapping) else ""
        if not construction_dsl:
            return tuple(str(item) for item in dependencies), False

        original = tuple(str(item) for item in dependencies if str(item))

        def goal_matches(goal_text: str, first: str, second: str) -> bool:
            tokens = _final_goal_tokens(goal_text)
            return (
                len(tokens) == 3
                and tokens[0] == "lcompute"
                and frozenset(item.lower() for item in tokens[1:3])
                == frozenset((first.lower(), second.lower()))
            )

        for clause in re.split(r"[;\n]+", str(construction_dsl)):
            tokens = clause.strip().split()
            if tokens and tokens[0].lower() == "assume":
                tokens = tokens[1:]
            if len(tokens) != 4 or tokens[0].lower() != "midp":
                continue
            midpoint, first, second = (str(item).lower() for item in tokens[1:])
            if frozenset((first, second)) != target_points:
                continue
            first_half = next(
                (item for item in original if goal_matches(item, first, midpoint)),
                None,
            )
            second_half = next(
                (item for item in original if goal_matches(item, midpoint, second)),
                None,
            )
            selected_half = first_half or second_half
            if first_half is None and second_half is None:
                continue
            # Prefer the first endpoint-to-midpoint half for deterministic
            # output (for 11460 this is BE), while accepting either half.
            return (selected_half,), True  # type: ignore[arg-type]
        return original, False

    # The selected planner B-set can contain algebraically redundant midpoint
    # halves.  Normalize only the teaching dependencies; replay and provenance
    # still retain the solver's complete event/action history.
    for key, record in ((record_key(item), item) for item in context_rows):
        dependencies, changed = minimize_midpoint_whole_dependencies(
            record,
            dependency_by_record.get(key, ()),
        )
        if changed:
            dependency_by_record[key] = dependencies
            dependency_source_by_record[key] = (
                dependency_source_by_record.get(key, "")
                + "+minimal_midpoint_double"
            ).strip("+")

    def formula_penalty(record: Mapping[str, Any]) -> int:
        raw_formula_ids = [str(item) for item in record.get("witness_formula_ids") or ()]
        raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
        debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
        if isinstance(debug, Mapping):
            target_event = debug.get("target_event")
            if isinstance(target_event, Mapping):
                raw_formula_ids.extend(
                    str(item) for item in target_event.get("support_formula_ids") or ()
                )
        penalty = 0
        for formula_id in _final_unique_chain(raw_formula_ids):
            if formula_id.startswith(("global_coll_between_numeric:", "length_affine:")):
                penalty += 0
            elif formula_id.startswith(
                (
                    "pythagorean:",
                    "right_triangle_sin:",
                    "right_triangle_tan:",
                    "right_triangle_cos:",
                )
            ):
                penalty += 1
            elif formula_id.startswith(("right_triangle_", "law_of_")):
                penalty += 2
            elif formula_id.startswith(("triangle_area_", "heron_area:")):
                penalty += 3
            else:
                penalty += 1
        return penalty

    def domain_penalty(record: Mapping[str, Any]) -> int:
        route = str(record.get("route") or "")
        if route == "local_compute":
            return 0
        if "angle" in route or "trig" in route:
            return 1
        return 0

    invalid_plan_score = 10**9

    def plan_debug_has_invalid(value: Any) -> bool:
        """Detect a rejected dependency branch in recursive plan debug data."""

        if isinstance(value, Mapping):
            if str(value.get("status") or "") in {"cycle", "invalid"}:
                return True
            return any(
                plan_debug_has_invalid(child)
                for child in value.get("children") or ()
            )
        if isinstance(value, (list, tuple)):
            return any(plan_debug_has_invalid(item) for item in value)
        return False

    def expand_goal(
        goal: str,
        *,
        available: frozenset[str],
        stack: tuple[str, ...] = (),
    ) -> tuple[tuple[str, ...], dict[str, Any]]:
        if goal in available or is_teaching_mounted_known(goal):
            return (), {"goal": goal, "status": "already_available"}
        if goal in stack:
            return (), {"goal": goal, "status": "cycle"}
        candidates = records_by_goal.get(goal) or []
        if not candidates:
            return (goal,), {"goal": goal, "status": "no_candidate"}
        scored = [
            (
                marginal_score(record, available=available, stack=stack),
                record,
            )
            for record in candidates
        ]
        valid_scored = [
            item for item in scored if item[0][0] < invalid_plan_score
        ]
        if not valid_scored:
            return (), {
                "goal": goal,
                "status": "invalid",
                "reason": "no_acyclic_candidate",
                "available_goals": sorted(available),
                "candidate_count": len(candidates),
                "candidate_scores": [
                    {
                        "id": record.get("id"),
                        "score": list(candidate_score),
                        "dependencies": list(
                            dependency_by_record.get(record_key(record), ())
                        ),
                        "formula_ids": list(record.get("witness_formula_ids") or ()),
                    }
                    for candidate_score, record in scored
                ],
            }
        score, selected = min(valid_scored, key=lambda item: item[0])
        chain, child_debug = expand_record(
            selected,
            available=available,
            stack=stack,
        )
        if plan_debug_has_invalid(child_debug):
            return (), {
                "goal": goal,
                "status": "invalid",
                "reason": "cyclic_dependency",
                "selected_id": selected.get("id"),
                "selected_score": list(score),
                "available_goals": sorted(available),
                "candidate_count": len(candidates),
                "children": child_debug,
            }
        return chain, {
            "goal": goal,
            "status": "selected",
            "selected_id": selected.get("id"),
            "selected_score": list(score),
            "available_goals": sorted(available),
            "candidate_count": len(candidates),
            "candidate_scores": [
                {
                    "id": record.get("id"),
                    "score": list(candidate_score),
                    "dependencies": list(
                        dependency_by_record.get(record_key(record), ())
                    ),
                    "formula_ids": list(record.get("witness_formula_ids") or ()),
                }
                for candidate_score, record in scored
            ],
            "children": child_debug,
        }

    def expand_record(
        record: Mapping[str, Any],
        *,
        available: frozenset[str],
        stack: tuple[str, ...],
    ) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
        goal = str(record.get("a_goal") or "")
        if not goal or goal in available or goal in stack:
            return (), []
        pieces = [
            item for item in original_chain_for(record) if item.startswith("prove ")
        ]
        child_debug: list[dict[str, Any]] = []
        dynamic_available = set(available)
        preserve_semantic_route = record_key(record) in semantic_route_record_keys

        def expand_selected_event(
            event_goal: str,
            *,
            event_stack: tuple[str, ...],
            selected_event: Mapping[str, Any] | None = None,
        ) -> tuple[str, ...] | None:
            """Expand the shortest audited event route for a parent input.

            ``records_by_goal`` contains every independently exportable A
            candidate.  It must not override an event explicitly selected by
            the parent formula: e.g. a triangle-sum witness for ∠BAC is more
            direct than an unrelated tan-to-angle candidate.  Use the event
            route recursively, falling back to the candidate planner only
            when no audited event is available.
            """

            if (
                not event_goal
                or event_goal in dynamic_available
                or event_goal in event_stack
                or is_teaching_mounted_known(event_goal)
            ):
                return ()
            virtual_step = virtual_teaching_step_for(event_goal, record)
            if isinstance(virtual_step, Mapping):
                route: list[str] = []
                for dependency in virtual_step.get("dependencies") or ():
                    dependency_goal = str(dependency)
                    if not dependency_goal:
                        continue
                    nested = expand_selected_event(
                        dependency_goal,
                        event_stack=(*event_stack, event_goal),
                    )
                    if nested is None:
                        return None
                    route.extend(nested)
                    dynamic_available.update(nested)
                if event_goal not in dynamic_available:
                    route.append(event_goal)
                    dynamic_available.add(event_goal)
                return _final_unique_chain(route)
            event = selected_event or goal_to_event.get(event_goal)
            if event is None:
                return None
            route: list[str] = []
            semantic_step = (
                semantic_step_by_event_id.get(str(event.get("event_id") or ""))
                if preserve_semantic_route
                else None
            )
            if isinstance(semantic_step, Mapping):
                event_dependencies = tuple(
                    _final_event_goal(item)
                    for item in semantic_step.get("b_events") or ()
                    if isinstance(item, Mapping) and _final_event_goal(item)
                )
                selected_children = {
                    _final_event_goal(item): item
                    for item in semantic_step.get("b_events") or ()
                    if isinstance(item, Mapping) and _final_event_goal(item)
                }
            else:
                event_dependencies = event_dependencies_for_goal(event_goal)
                selected_children = {}
            for event_dep in event_dependencies:
                nested = expand_selected_event(
                    event_dep,
                    event_stack=(*event_stack, event_goal),
                    selected_event=selected_children.get(event_dep),
                )
                if nested is None:
                    if event_dep in records_by_goal:
                        nested, nested_debug = expand_goal(
                            event_dep,
                            available=frozenset(dynamic_available),
                            stack=(*event_stack, event_goal),
                        )
                        child_debug.append(nested_debug)
                    else:
                        nested = (event_dep,)
                route.extend(nested)
                dynamic_available.update(nested)
            if event_goal not in dynamic_available:
                route.append(event_goal)
                dynamic_available.add(event_goal)
            return _final_unique_chain(route)

        for dep in dependency_by_record.get(record_key(record), ()):
            if (
                dep == goal
                or dep in dynamic_available
                or is_teaching_mounted_known(dep)
            ):
                continue
            # A state-tree step records the exact B event selected by the
            # parent candidate.  Preserve that witness instead of looking up
            # another same-goal closure event in the global pool.
            selected_parent_event = next(
                (
                    item
                    for item in (
                        teaching_step_by_record.get(record_key(record), {}).get("b_events")
                        or ()
                    )
                    if isinstance(item, Mapping) and _final_event_goal(item) == dep
                ),
                None,
            )
            event_chain = expand_selected_event(
                dep,
                event_stack=stack,
                selected_event=selected_parent_event,
            )
            if event_chain is not None:
                pieces.extend(event_chain)
                continue
            if dep in records_by_goal:
                dep_chain, dep_debug = expand_goal(
                    dep,
                    available=frozenset(dynamic_available),
                    stack=(*stack, goal),
                )
                if plan_debug_has_invalid(dep_debug):
                    child_debug.append(dep_debug)
                    return (), child_debug
                pieces.extend(dep_chain)
                dynamic_available.update(dep_chain)
                child_debug.append(dep_debug)
            if dep not in dynamic_available:
                pieces.append(dep)
                dynamic_available.add(dep)
        pieces.append(goal)
        return _final_unique_chain(pieces), child_debug

    records_by_id = {record_key(record): record for record in context_rows}

    def selected_records_from_dynamic_debug(
        dynamic_debug: Mapping[str, Any],
    ) -> dict[str, Mapping[str, Any]]:
        """Recover the concrete candidate selected at every expanded subgoal.

        ``expand_goal`` already resolves dynamic candidate choices while
        constructing the flat teaching chain.  Retaining those selections is
        essential here: choosing the first candidate for a repeated goal
        would silently replace the planned DAG with an arbitrary replay path.
        """

        selected: dict[str, Mapping[str, Any]] = {}

        def visit(item: Any) -> None:
            if not isinstance(item, Mapping):
                return
            goal = str(item.get("goal") or "")
            selected_id = str(item.get("selected_id") or "")
            record = records_by_id.get(selected_id)
            if goal and record is not None:
                selected.setdefault(goal, record)
            for child in item.get("children") or ():
                visit(child)

        visit(dynamic_debug)
        return selected

    def build_teaching_subgoal_graph(
        goal: str,
        *,
        dynamic_debug: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build the selected-plan DAG and its reverse subgoal-planning view.

        A directed hyperedge has all listed ``inputs`` as prerequisites of its
        ``output``.  The topological layers therefore expose parallel
        subgoals, while ``planning_steps`` reads the same graph backwards for
        next-subgoal SFT examples.  Neither structure is inferred from solver
        event provenance.
        """

        if plan_debug_has_invalid(dynamic_debug):
            return {
                "schema_version": "teaching_subgoal_dag_v1",
                "root": goal,
                "nodes": [{"goal": goal, "kind": "invalid_plan"}] if goal else [],
                "hyperedges": [],
                "topological_layers": [],
                "branch_blocks": [],
                "teaching_order": [],
                "ordering": {"mode": "branch_postorder_v1"},
                "planning_steps": [],
                "cycle_detected": True,
                "invalid_plan": True,
                "event_route_conflicts": [],
            }

        selected_by_goal = selected_records_from_dynamic_debug(dynamic_debug)
        node_order: list[str] = []
        dependencies_by_goal: dict[str, tuple[str, ...]] = {}
        selected_leaf_event_by_goal: dict[str, Mapping[str, Any]] = {}
        selected_leaf_owner_by_goal: dict[str, Mapping[str, Any]] = {}
        event_route_conflicts: list[dict[str, str]] = []
        visited: set[str] = set()
        mounted_known_goals: set[str] = set(teaching_mounted_known_goals)
        mounted_known_symbols: set[str] = set(teaching_mounted_known_symbols)
        base_direct_goals: set[str] = set(teaching_base_direct_goals)
        base_direct_symbols: set[str] = set(teaching_base_direct_symbols)
        for context_record in context_rows:
            raw = context_record.get("raw_candidate")
            debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
            if isinstance(debug, Mapping):
                mounted_known_symbols.update(
                    str(item) for item in debug.get("mounted_known_symbols") or ()
                    if str(item)
                )
                mounted_known_goals.update(
                    str(item) for item in debug.get("mounted_known_goals") or ()
                    if str(item)
                )
                for certificate in debug.get("base_direct_certificates") or ():
                    if not isinstance(certificate, Mapping):
                        continue
                    if certificate.get("target_symbol"):
                        base_direct_symbols.add(str(certificate["target_symbol"]))
                    if certificate.get("compute_goal"):
                        base_direct_goals.add(str(certificate["compute_goal"]))

        def is_mounted_known(goal: str) -> bool:
            # Keep private/root cache values visible to the teaching DAG.  A
            # value may be present in the execution baseline, but it can be
            # omitted from a replay chain only when it is explicitly supplied
            # by the original DSL.
            return str(goal or "") in teaching_explicit_premise_goals
        baseline_owner = context_rows[0] if context_rows else None

        def baseline_premise_event(goal: str) -> Mapping[str, Any] | None:
            """Represent an initial/premise compute value as a teaching leaf."""

            if goal not in teaching_explicit_premise_goals:
                return None
            symbol = _final_symbol_for_goal(goal) or ""
            tokens = _final_goal_tokens(goal)
            if not symbol or not tokens:
                return None
            angle_goal = _final_same_angle3_goal_for_trig(goal)
            angle_symbol = _final_symbol_for_goal(angle_goal) if angle_goal else None
            is_trig_from_angle = bool(
                angle_goal and angle_goal in teaching_explicit_premise_goals and angle_symbol
            )
            return {
                "event_id": f"teaching_baseline:{symbol}",
                "constant": {
                    "symbol": symbol,
                    "compute_goal": goal,
                    "source": "premise",
                    "domain": (
                        "trig" if tokens[0] in {"sin_compute", "cos_compute", "tan_compute"}
                        else "angle3" if tokens[0] == "angle3_compute"
                        else "length" if tokens[0] == "lcompute"
                        else "area"
                    ),
                },
                "witness_formula_id": (
                    "angle_to_trig" if is_trig_from_angle else "baseline_compute_premise"
                ),
                "support_event_ids": [],
                "effective_input_symbols": [angle_symbol] if is_trig_from_angle else [],
                "presentation_evidence": [
                    {
                        "evidence_type": "initial_available_quantity",
                        "formula_id": (
                            "angle_to_trig" if is_trig_from_angle else "baseline_compute_premise"
                        ),
                        "formula_name": (
                            "angle_to_trig" if is_trig_from_angle else "baseline_compute_premise"
                        ),
                        "equation": (
                            f"Eq({symbol}, trig(pi*{angle_symbol}))"
                            if is_trig_from_angle else f"Eq({symbol}, {symbol})"
                        ),
                        "symbols": [angle_symbol, symbol] if is_trig_from_angle else [symbol],
                        "source_statements": [],
                        "metadata": {
                            "initial_available": True,
                            "input_angle_goal": angle_goal if is_trig_from_angle else None,
                        },
                    }
                ],
            }

        def record_event_candidates(
            record: Mapping[str, Any],
        ) -> tuple[Mapping[str, Any], ...]:
            """Return complete events plus the exact events mounted in its plan."""

            candidates: list[Mapping[str, Any]] = []
            raw = record.get("raw_candidate")
            debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
            # Insert certificates first: exact B selection below must prefer
            # the root's direct teaching route over a same-symbol closure
            # event that happens to occur in raw provenance.
            if isinstance(debug, Mapping):
                candidates.extend(
                    item.get("event")
                    for item in debug.get("base_direct_certificates") or ()
                    if isinstance(item, Mapping) and isinstance(item.get("event"), Mapping)
                )
            candidates.extend(_final_record_graph_events(record))
            plan_step = teaching_step_by_record.get(record_key(record))
            if isinstance(plan_step, Mapping):
                a_event = plan_step.get("a_event")
                if isinstance(a_event, Mapping):
                    candidates.append(a_event)
                candidates.extend(
                    event
                    for event in plan_step.get("b_events") or ()
                    if isinstance(event, Mapping)
                )
            if isinstance(debug, Mapping):
                target_event = debug.get("target_event")
                if isinstance(target_event, Mapping):
                    candidates.append(target_event)
                candidates.extend(
                    event
                    for event in debug.get("action_events") or ()
                    if isinstance(event, Mapping)
                )
            dedup: dict[tuple[str, str, str], Mapping[str, Any]] = {}
            for event in candidates:
                key = (
                    str(event.get("_final_context_branch") or ""),
                    str(event.get("event_id") or ""),
                    str(_final_event_symbol(event) or ""),
                )
                dedup.setdefault(key, event)
            return tuple(dedup.values())

        def selected_target_event(
            record: Mapping[str, Any],
        ) -> Mapping[str, Any] | None:
            plan_step = teaching_step_by_record.get(record_key(record))
            if isinstance(plan_step, Mapping):
                event = plan_step.get("a_event")
                if isinstance(event, Mapping):
                    return event
            event = _final_target_event(record)
            return event if event else None

        def bind_leaf_event(
            goal: str,
            event: Mapping[str, Any],
            owner: Mapping[str, Any],
        ) -> None:
            """Bind one teaching node to one immutable selected event route."""

            previous = selected_leaf_event_by_goal.get(goal)
            previous_id = str(previous.get("event_id") or "") if previous else ""
            event_id = str(event.get("event_id") or "")
            if previous is not None and previous_id != event_id:
                def semantic_signature(item: Mapping[str, Any]) -> tuple[Any, ...]:
                    constant = item.get("constant")
                    presentations = [
                        evidence
                        for evidence in item.get("presentation_evidence") or ()
                        if isinstance(evidence, Mapping)
                    ]
                    formulae = tuple(sorted(
                        (
                            str(evidence.get("formula_name") or ""),
                            str(evidence.get("equation") or ""),
                        )
                        for evidence in presentations
                    ))
                    return (
                        _final_event_goal(item),
                        _final_event_symbol(item),
                        str(constant.get("value") or "")
                        if isinstance(constant, Mapping)
                        else "",
                        str(item.get("witness_formula_id") or ""),
                        tuple(sorted(str(value) for value in item.get("effective_input_symbols") or ())),
                        formulae,
                    )

                # Branch-isolated closure can materialize the same semantic
                # angle fact under two event IDs.  This is not a competing
                # teaching route: keep the first parent-selected event and
                # do not turn a harmless duplicate into an SFT exclusion.
                if semantic_signature(previous) == semantic_signature(event):
                    return
                event_route_conflicts.append(
                    {
                        "goal": goal,
                        "selected_event_id": previous_id,
                        "conflicting_event_id": event_id,
                    }
                )
                return
            selected_leaf_event_by_goal.setdefault(goal, event)
            selected_leaf_owner_by_goal.setdefault(goal, owner)

        def dependency_event_from_record(
            record: Mapping[str, Any], dependency_goal: str
        ) -> Mapping[str, Any] | None:
            """Return the exact dependency event selected by this parent plan."""

            raw = record.get("raw_candidate")
            debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
            if isinstance(debug, Mapping):
                for certificate in debug.get("base_direct_certificates") or ():
                    if (
                        isinstance(certificate, Mapping)
                        and str(certificate.get("compute_goal") or "") == dependency_goal
                        and isinstance(certificate.get("event"), Mapping)
                    ):
                        return certificate["event"]
            # The parent state-tree plan is authoritative for a B goal.  Do
            # this before consulting the global closure pool, which can hold
            # many later, valid-but-longer events for the same symbol.
            plan_step = teaching_step_by_record.get(record_key(record))
            if isinstance(plan_step, Mapping):
                for event in plan_step.get("b_events") or ():
                    if (
                        isinstance(event, Mapping)
                        and _final_event_goal(event) == dependency_goal
                    ):
                        return event
            candidates = record_event_candidates(record)
            by_id: dict[str, list[Mapping[str, Any]]] = {}
            by_symbol: dict[str, list[Mapping[str, Any]]] = {}
            for event in candidates:
                if event.get("event_id"):
                    by_id.setdefault(str(event.get("event_id")), []).append(event)
                symbol = _final_event_symbol(event)
                if symbol:
                    by_symbol.setdefault(symbol, []).append(event)

            # First inspect the exact inputs of the selected target event.
            # This prevents another event with the same goal from replacing
            # the route chosen by this parent candidate.
            direct: list[Mapping[str, Any]] = []
            target_event = selected_target_event(record)
            if isinstance(target_event, Mapping):
                target_branch = str(target_event.get("_final_context_branch") or "")
                for event_id in target_event.get("support_event_ids") or ():
                    matches = by_id.get(str(event_id), [])
                    direct.extend(
                        sorted(
                            matches,
                            key=lambda item: str(item.get("_final_context_branch") or "")
                            != target_branch,
                        )[:1]
                    )
                for symbol in _final_event_materialization_symbols(target_event):
                    matches = by_symbol.get(str(symbol), [])
                    if matches:
                        direct.append(min(matches, key=teaching_event_rank))
            for event in (*direct, *candidates):
                if _final_event_goal(event) == dependency_goal:
                    return event

            # Semantic formula rewriting may replace an angle input with its
            # trigonometric value (for example angle ACB -> sin ACB).  When a
            # materialised trig event is absent from an older plan, retain the
            # replacement as an explicit bridge event instead of turning it
            # into an unexplained teaching leaf.
            angle_goal = _final_same_angle3_goal_for_trig(dependency_goal)
            if angle_goal:
                angle_event = next(
                    (
                        event
                        for event in (*direct, *candidates)
                        if _final_event_goal(event) == angle_goal
                    ),
                    None,
                )
                if angle_event is not None:
                    target_symbol = _final_symbol_for_goal(dependency_goal) or ""
                    angle_symbol = _final_event_symbol(angle_event) or ""
                    trig_kind = dependency_goal.split()[0].split("_", 1)[0]
                    angle_event_id = str(angle_event.get("event_id") or angle_symbol)
                    return {
                        "event_id": (
                            f"teaching_bridge:{trig_kind}:{angle_event_id}:"
                            f"{target_symbol}"
                        ),
                        "constant": {
                            "symbol": target_symbol,
                            "compute_goal": dependency_goal,
                            "domain": "trig",
                        },
                        "round_index": angle_event.get("round_index"),
                        "witness_formula_id": "angle_to_trig",
                        "support_event_ids": [angle_event_id],
                        "effective_input_symbols": [angle_symbol],
                        "presentation_evidence": [
                            {
                                "evidence_type": "deterministic_domain_bridge",
                                "formula_id": "angle_to_trig",
                                "formula_name": "angle_to_trig",
                                "equation": (
                                    f"Eq({target_symbol}, "
                                    f"{trig_kind}(pi*{angle_symbol}))"
                                ),
                                "symbols": [angle_symbol, target_symbol],
                                "source_statements": [],
                                "metadata": {
                                    "bridge": "angle3_to_trig",
                                    "trig_kind": trig_kind,
                                    "input_angle_goal": angle_goal,
                                    "output_trig_goal": dependency_goal,
                                },
                            }
                        ],
                        "_teaching_support_events": [angle_event],
                    }
            return None

        def direct_event_dependencies(
            goal: str,
            event: Mapping[str, Any],
            owner: Mapping[str, Any],
        ) -> tuple[str, ...]:
            """Expand a synthetic node through this event's exact parents."""

            # Do not infer parents of a semantic-route event from its raw
            # closure provenance.  The route's stored ``b_events`` are the
            # geometry formula inputs selected by the planner and are also
            # the sequence the inference-side solver is expected to replay.
            # Raw provenance can be a numerically equivalent affine solve
            # with a different (and longer) presentation path.
            semantic_step = (
                semantic_step_by_event_id.get(str(event.get("event_id") or ""))
                if record_key(owner) in semantic_route_record_keys
                else None
            )
            if isinstance(semantic_step, Mapping):
                dependencies: list[str] = []
                for parent in semantic_step.get("b_events") or ():
                    if not isinstance(parent, Mapping):
                        continue
                    parent_goal = _final_event_goal(parent)
                    if (
                        parent_goal
                        and parent_goal != goal
                        and _final_is_compute_goal(parent_goal)
                        and not is_mounted_known(parent_goal)
                    ):
                        dependencies.append(parent_goal)
                        bind_leaf_event(parent_goal, parent, owner)
                return _final_unique_chain(dependencies)

            candidates = list(record_event_candidates(owner))
            candidates.extend(
                item
                for item in event.get("_teaching_support_events") or ()
                if isinstance(item, Mapping)
            )
            by_id: dict[str, list[Mapping[str, Any]]] = {}
            by_symbol: dict[str, list[Mapping[str, Any]]] = {}
            for candidate in candidates:
                if candidate.get("event_id"):
                    by_id.setdefault(str(candidate.get("event_id")), []).append(candidate)
                symbol = _final_event_symbol(candidate)
                if symbol:
                    by_symbol.setdefault(symbol, []).append(candidate)

            # An event's materialization symbols are an execution boundary
            # and can be an eliminated residual (for example cos∠BAE for the
            # displayed formula AD=BC).  When the event has a presentation
            # formula, bind the synthetic node to that formula's semantic
            # inputs instead.  This is deliberately done here as well as for
            # expanded plan steps: many compact global candidates have no
            # ``expanded_steps`` and reach intermediate nodes only through
            # their selected closure events.
            presentation_formula = presentation_formula_for_event(event)
            if isinstance(presentation_formula, Mapping):
                construction_dsl = str(
                    owner.get("construction_dsl")
                    or (
                        owner.get("raw_candidate", {}).get("construction_dsl")
                        if isinstance(owner.get("raw_candidate"), Mapping)
                        else ""
                    )
                    or ""
                )
                semantic_dependencies, teaching_formula = _final_formula_semantic_dependencies(
                    presentation_formula,
                    output_goal=goal,
                    construction_dsl=construction_dsl,
                )
                # Formula extraction operates on mathematical symbols, while
                # the enclosing teaching graph knows which quantities are
                # explicit DSL givens.  Apply that boundary before registering
                # or returning the event edge; otherwise an angle3_const such
                # as ∠ACB=π/3 becomes a spurious ``angle3_compute`` action.
                semantic_dependencies = tuple(
                    dependency_goal
                    for dependency_goal in semantic_dependencies
                    if not is_mounted_known(dependency_goal)
                )
                if teaching_formula.get("semantic_required_symbols"):
                    existing_virtual = virtual_teaching_step_for(goal, owner)
                    if existing_virtual is None:
                        register_virtual_teaching_step(owner, goal, {
                            "dependencies": semantic_dependencies,
                            "core_formula": teaching_formula,
                            "kind": "event_semantic_formula_application",
                            "source_event_id": str(event.get("event_id") or "") or None,
                        })
                    for dependency_goal in semantic_dependencies:
                        dependency_symbol = _final_symbol_for_goal(dependency_goal) or ""
                        matches = by_symbol.get(dependency_symbol, [])
                        if matches:
                            bind_leaf_event(
                                dependency_goal,
                                min(matches, key=teaching_event_rank),
                                owner,
                            )
                    return semantic_dependencies

            def ddar_direct_input_event(symbol: str) -> Mapping[str, Any] | None:
                """Promote a DDAR-known formula input to a B-only leaf.

                Root DDAR values are carried in ``known_inputs`` when a
                closure formula consumes them.  They may have no standalone
                closure event, so falling through to ``by_symbol`` can choose
                a later trig reconstruction of the same angle.  Preserve the
                immutable DDAR value as the exact one-step replay target.
                """

                for evidence in event.get("presentation_evidence") or ():
                    if not isinstance(evidence, Mapping):
                        continue
                    for known in evidence.get("known_inputs") or ():
                        if not isinstance(known, Mapping):
                            continue
                        if (
                            str(known.get("symbol") or "") != symbol
                            or str(known.get("source") or "") != "ddar"
                        ):
                            continue
                        known_goal = str(known.get("compute_goal") or "")
                        if not known_goal:
                            continue
                        value = known.get("value")
                        return {
                            "event_id": f"teaching_base_direct:ddar:{symbol}",
                            "constant": {
                                "symbol": symbol,
                                "compute_goal": known_goal,
                                "domain": str(known.get("domain") or "angle3"),
                                "source": "ddar",
                                "value": value,
                            },
                            "branch": "teaching_base_direct_ddar",
                            "round_index": 0,
                            "witness_formula_id": "ddar_direct_angle",
                            "support_event_ids": [],
                            "effective_input_symbols": [],
                            "materialization_input_symbols": [],
                            "presentation_evidence": [
                                {
                                    "evidence_type": "ddar_direct_angle_leaf",
                                    "formula_id": "ddar_direct_angle",
                                    "formula_name": "ddar_direct_angle",
                                    "equation": f"Eq({symbol}, {value})",
                                    "symbols": [symbol],
                                    "source_statements": [],
                                    "metadata": {
                                        "kind": "base_direct_leaf",
                                        "source": "ddar",
                                        "replayable_from_root": True,
                                        "right_vertex": (
                                            symbol.split("__")[2]
                                            if (
                                                len(symbol.split("__")) == 4
                                                and str(value) in {"1/2", "0.5"}
                                            )
                                            else None
                                        ),
                                    },
                                }
                            ],
                        }
                return None

            branch = str(event.get("_final_context_branch") or "")
            parent_events: list[Mapping[str, Any]] = []
            # ``support_event_ids`` belongs to the numerical closure and can
            # describe an alternative elimination route.  Once the closure
            # records an explicit teaching boundary, that boundary is the
            # authoritative replay input set.  For CM = CO this prevents the
            # raw CN-based elimination route from leaking into the teaching
            # graph alongside the intended CM -> CO transfer.
            teaching_inputs = tuple(
                str(item)
                for item in event.get("teaching_input_symbols") or ()
                if str(item)
            )
            support_event_ids = () if teaching_inputs else (
                event.get("support_event_ids") or ()
            )
            for event_id in support_event_ids:
                matches = by_id.get(str(event_id), [])
                if matches:
                    parent_events.append(
                        min(
                            matches,
                            key=lambda item: str(
                                item.get("_final_context_branch") or ""
                            )
                            != branch,
                        )
                    )
            for symbol in _final_event_materialization_symbols(event):
                direct_ddar_event = ddar_direct_input_event(str(symbol))
                if direct_ddar_event is not None:
                    parent_events.append(direct_ddar_event)
                    continue
                matches = by_symbol.get(str(symbol), [])
                if matches:
                    # Multiple closure rounds may derive the same value.  A
                    # direct angle constant/theorem is a shorter teaching
                    # parent than a later trig-to-angle reconstruction.
                    parent_events.append(min(matches, key=teaching_event_rank))
                    continue
                parent_goal = _final_goal_from_symbol(str(symbol), symbol_to_goal)
                premise_event = baseline_premise_event(parent_goal or "")
                if premise_event is not None:
                    parent_events.append(premise_event)
            dependencies: list[str] = []
            for parent in parent_events:
                parent_goal = _final_event_goal(parent)
                if (
                    parent_goal
                    and parent_goal != goal
                    and _final_is_compute_goal(parent_goal)
                    and not is_mounted_known(parent_goal)
                ):
                    dependencies.append(parent_goal)
                    bind_leaf_event(parent_goal, parent, owner)
            return _final_unique_chain(dependencies)

        def presentation_formula_for_event(
            event: Mapping[str, Any] | None,
        ) -> Mapping[str, Any] | None:
            if not isinstance(event, Mapping):
                return None
            target_symbol = _final_event_symbol(event) or ""
            ranked: list[tuple[tuple[int, int, str], Mapping[str, Any]]] = []
            for evidence in event.get("presentation_evidence") or ():
                if not isinstance(evidence, Mapping):
                    continue
                formula_name = str(evidence.get("formula_name") or "")
                if not formula_name or formula_name in {
                    "minimal_equation_system",
                    "length_affine_linearization",
                }:
                    continue
                symbols = {str(item) for item in evidence.get("symbols") or ()}
                equation = str(evidence.get("equation") or "")
                if target_symbol and target_symbol not in symbols and target_symbol not in equation:
                    continue
                priority = {
                    "pythagorean": 0,
                    "right_triangle_pythagorean_from_angle": 0,
                    "global_contri": 1,
                    "global_contrir": 1,
                    "global_coll_between_numeric": 2,
                }.get(formula_name, 3)
                ranked.append(
                    ((priority, len(evidence.get("source_statements") or ()), formula_name), evidence)
                )
            return dict(min(ranked, key=lambda item: item[0])[1]) if ranked else None

        def remember(node: str) -> None:
            if node and node not in node_order:
                node_order.append(node)

        def explicit_angle_trig_bridge(node: str) -> Mapping[str, Any] | None:
            """Materialize a formula-only sin/cos/tan input from a DSL angle.

            Area formulas can require ``sin∠BCD`` even when the state-tree
            action list has no standalone trig event.  A coverage-only bridge
            is insufficient: it leaves an unbound synthetic leaf.  Build the
            same deterministic bridge as an actual teaching edge, while the
            explicit angle remains a zero-cost DSL premise.
            """

            angle_goal = _final_same_angle3_goal_for_trig(node)
            if not angle_goal:
                return None
            aliases = _final_angle_goal_aliases(angle_goal)
            source_angle = next(
                (alias for alias in aliases if alias in teaching_explicit_premise_goals),
                None,
            )
            if source_angle is None:
                return None
            trig_symbol = _final_symbol_for_goal(node)
            angle_symbol = _final_symbol_for_goal(source_angle)
            if not trig_symbol or not angle_symbol:
                return None
            trig_kind = node.split()[0].split("_", 1)[0]
            return {
                "dependencies": (),
                "core_formula": {
                    "formula_id": f"angle_to_trig:explicit:{trig_symbol}",
                    "formula_name": "angle_to_trig",
                    "formula_domain": "trig",
                    "equation": f"Eq({trig_symbol}, {trig_kind}(pi*{angle_symbol}))",
                    "symbols": [angle_symbol, trig_symbol],
                    "semantic_required_symbols": [angle_symbol],
                    "input_symbols": [angle_symbol],
                    "source_statements": [],
                    "metadata": {
                        "input_angle_goal": source_angle,
                        "semantic_origin": "explicit_cross_domain_materialization",
                    },
                },
                "kind": "deterministic_teaching_bridge",
            }

        def visit(node: str) -> None:
            if not node or is_mounted_known(node) or node in visited:
                return
            visited.add(node)
            remember(node)
            record = selected_by_goal.get(node)
            forced_event = selected_leaf_event_by_goal.get(node)
            forced_owner = selected_leaf_owner_by_goal.get(node)
            virtual_owner = record or forced_owner
            virtual_step = virtual_teaching_step_for(node, virtual_owner)
            if virtual_step is None:
                virtual_step = explicit_angle_trig_bridge(node)
                if virtual_step is not None:
                    if virtual_owner is not None:
                        register_virtual_teaching_step(
                            virtual_owner, node, virtual_step
                        )
                    else:
                        virtual_teaching_step_by_goal[node] = virtual_step
            if isinstance(virtual_step, Mapping):
                dependencies_by_goal[node] = tuple(
                    dependency
                    for dependency in virtual_step.get("dependencies") or ()
                    if (
                        dependency
                        and dependency != node
                        and _final_is_teaching_goal(str(dependency))
                        and not is_mounted_known(str(dependency))
                    )
                )
                for dependency in dependencies_by_goal[node]:
                    if is_mounted_known(str(dependency)):
                        # A direct DSL premise satisfies this formula input
                        # but is not itself a teaching action.  Remembering
                        # it before this check creates an unbound synthetic
                        # leaf (notably reversed angle constants) even though
                        # the normalizer correctly treats it as a premise.
                        continue
                    remember(dependency)
                    visit(dependency)
                return
            # A parent formula can select a concrete event for an input that
            # is also independently eligible as an A candidate.  The parent
            # event wins: replacing it with that A candidate's arbitrary
            # best route can lengthen (or even change) the explanation.  In
            # GeoQA_3073 this used to replace the selected triangle-sum
            # derivation of ∠BAC with a later tan -> angle inversion.
            if record is None and forced_event is not None and forced_owner is not None:
                dependencies_by_goal[node] = tuple(
                    dependency
                    for dependency in direct_event_dependencies(
                        node, forced_event, forced_owner
                    )
                    if not is_mounted_known(dependency)
                )
                for dep in dependencies_by_goal[node]:
                    remember(dep)
                    visit(dep)
                return
            if record is None:
                # A node without a standalone A-row is still a derived
                # teaching step when its parent selected a concrete event for
                # it.  Expand only that immutable event's direct parents.
                # This keeps angle -> sin/cos/tan bridges and semantic
                # intermediates visible without importing an arbitrary raw
                # provenance route.
                source_event = selected_leaf_event_by_goal.get(node)
                owner = selected_leaf_owner_by_goal.get(node)
                if source_event is None:
                    # A semantic formula may refer to a value that was
                    # already available in the initial/private closure and
                    # therefore never appeared in the compact action set.
                    # Recover only such premise/private events from the
                    # mounted context; ordinary discovery events must still
                    # be selected explicitly by their parent plan.
                    fallback_event = goal_to_event.get(node)
                    fallback_constant = (
                        fallback_event.get("constant")
                        if isinstance(fallback_event, Mapping)
                        else None
                    )
                    fallback_source = (
                        str(fallback_constant.get("source") or "")
                        if isinstance(fallback_constant, Mapping)
                        else ""
                    )
                    if fallback_source in {"premise", "private", "ddar"}:
                        source_event = fallback_event
                        owner = goal_to_event_owner.get(node)
                        if source_event is not None and owner is not None:
                            bind_leaf_event(node, source_event, owner)
                if source_event is None and baseline_owner is not None:
                    source_event = baseline_premise_event(node)
                    owner = baseline_owner if source_event is not None else None
                    if source_event is not None and owner is not None:
                        bind_leaf_event(node, source_event, owner)
                dependencies_by_goal[node] = (
                    direct_event_dependencies(node, source_event, owner)
                    if source_event is not None and owner is not None
                    else ()
                )
                for dep in dependencies_by_goal[node]:
                    remember(dep)
                    visit(dep)
                return
            dependencies = tuple(
                dep
                for dep in dependency_by_record.get(record_key(record), ())
                if (
                    dep
                    and dep != node
                    and _final_is_compute_goal(dep)
                    and not is_mounted_known(dep)
                )
            )
            dependencies_by_goal[node] = dependencies
            for dep in dependencies:
                remember(dep)
                selected_event = dependency_event_from_record(record, dep)
                if selected_event is not None:
                    bind_leaf_event(dep, selected_event, record)
                visit(dep)

        visit(goal)
        # A selected record with no compute dependencies is an action leaf.
        for node in node_order:
            dependencies_by_goal.setdefault(node, ())

        successors: dict[str, set[str]] = {node: set() for node in node_order}
        indegree: dict[str, int] = {node: 0 for node in node_order}
        for output, inputs in dependencies_by_goal.items():
            for input_goal in inputs:
                if input_goal not in indegree or output not in indegree:
                    continue
                if output not in successors[input_goal]:
                    successors[input_goal].add(output)
                    indegree[output] += 1

        remaining = set(node_order)
        layers: list[tuple[str, ...]] = []
        cycle_nodes: tuple[str, ...] = ()
        while remaining:
            layer = tuple(node for node in node_order if node in remaining and indegree[node] == 0)
            if not layer:
                # Keep a malformed/cyclic candidate inspectable, but never
                # invent a topological order for its remaining nodes.
                cycle_nodes = tuple(node for node in node_order if node in remaining)
                break
            layers.append(layer)
            for node in layer:
                remaining.remove(node)
                for successor in successors[node]:
                    indegree[successor] -= 1

        edge_rows: list[dict[str, Any]] = []
        planning_steps: list[dict[str, Any]] = []
        # ``node_order`` is root-first (then recursively expanded children),
        # which is exactly the order needed for a next-subgoal planning trace:
        # start at A and explain why each selected child becomes the frontier.
        for output in node_order:
            inputs = dependencies_by_goal.get(output, ())
            record = selected_by_goal.get(output)
            virtual_owner = record or selected_leaf_owner_by_goal.get(output)
            virtual_step = virtual_teaching_step_for(output, virtual_owner)
            plan_step = teaching_step_by_record.get(record_key(record)) if record else None
            core_formula = (
                dict(virtual_step.get("core_formula") or {})
                if isinstance(virtual_step, Mapping)
                and isinstance(virtual_step.get("core_formula"), Mapping)
                else dict(plan_step.get("core_formula") or {})
                if isinstance(plan_step, Mapping)
                and isinstance(plan_step.get("core_formula"), Mapping)
                else None
            )
            source_event = selected_leaf_event_by_goal.get(output)
            if source_event is None and record is not None:
                source_event = selected_target_event(record)
            virtual_source_event_id = (
                str(virtual_step.get("source_event_id") or "")
                if isinstance(virtual_step, Mapping)
                else ""
            )
            if core_formula is None and source_event is not None:
                core_formula = presentation_formula_for_event(source_event)
            core_formula = _final_formula_with_direction(
                core_formula,
                output_goal=output,
                input_goals=inputs,
            )
            if inputs or record is None or core_formula is not None:
                edge_rows.append(
                    {
                        "id": f"teaching:{output}",
                        "kind": (
                            str(virtual_step.get("kind") or "selected_plan_application")
                            if isinstance(virtual_step, Mapping)
                            else "selected_plan_application"
                            if inputs
                            else "synthetic_teaching_leaf"
                        ),
                        "inputs": list(inputs),
                        "output": output,
                        "candidate_id": record.get("id") if record else None,
                        "core_formula": core_formula,
                        "source_event_id": (
                            str(source_event.get("event_id"))
                            if isinstance(source_event, Mapping) and source_event.get("event_id")
                            else virtual_source_event_id or None
                        ),
                        "source_candidate_id": (
                            selected_leaf_owner_by_goal.get(output, record).get("id")
                            if isinstance(
                                selected_leaf_owner_by_goal.get(output, record),
                                Mapping,
                            )
                            else None
                        ),
                    }
                )
                planning_steps.append(
                    {
                        "current_goal": output,
                        "required_subgoals": list(inputs),
                        "next_subgoal_frontier": list(inputs),
                        "candidate_id": record.get("id") if record else None,
                        "core_formula": core_formula,
                    }
                )

        branch_blocks = (
            _final_branch_linearization(
                goal,
                dependencies_by_goal,
                node_order=node_order,
            )
            if not cycle_nodes
            else ()
        )
        teaching_order = _final_unique_chain(
            item
            for block in branch_blocks
            for item in block
        )

        return {
            "schema_version": "teaching_subgoal_dag_v1",
            "root": goal,
            "nodes": [
                {
                    "goal": node,
                    "kind": "derived_goal" if dependencies_by_goal.get(node) else "subgoal_leaf",
                }
                for node in node_order
            ],
            "hyperedges": edge_rows,
            "topological_layers": (
                [] if cycle_nodes else [list(layer) for layer in layers]
            ),
            "branch_blocks": [list(block) for block in branch_blocks],
            "teaching_order": list(teaching_order),
            "ordering": {"mode": "branch_postorder_v1"},
            "planning_steps": planning_steps,
            "cycle_detected": bool(cycle_nodes),
            "cycle_nodes": list(cycle_nodes),
            "event_route_conflicts": event_route_conflicts,
        }

    # The old marginal score only counted the immediate number of new goals.
    # That made a locally attractive candidate win even when one of its
    # children opened a much longer route (or returned to an ancestor).  Use a
    # bounded recursive cost instead.  This is dynamic programming over the
    # finite candidate rows, not enumeration of every path: each state is
    # memoised by candidate, available frontier, and ancestor stack.
    #
    # The first optimization objective is now the number of *unique teaching
    # goals* in the fully expanded plan.  ``expand_record`` later flattens the
    # same DAG with a unique-goal operation, so counting a goal set here keeps
    # candidate selection aligned with the chain that is actually exported.
    # Critical-path depth remains the second objective: a plan with the same
    # number of teaching nodes should prefer more parallel preparation.
    plan_cost_cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}

    def plan_cost_nodes(cost: tuple[Any, ...]) -> frozenset[str]:
        """Return the unique teaching goals represented by a plan cost."""

        if len(cost) >= 10:
            value = cost[9]
            if isinstance(value, (tuple, list, set, frozenset)):
                return frozenset(str(item) for item in value if str(item))
        return frozenset()

    def invalid_plan_cost(status: str, record_id: str) -> tuple[Any, ...]:
        """Build a consistently shaped invalid cost tuple."""

        return (
            invalid_plan_score,
            invalid_plan_score,
            invalid_plan_score,
            invalid_plan_score,
            invalid_plan_score,
            status,
            0,
            "",
            record_id,
            (),
        )

    def full_plan_cost(
        record: Mapping[str, Any],
        *,
        available: frozenset[str],
        stack: tuple[str, ...],
    ) -> tuple[Any, ...]:
        record_id = record_key(record)
        goal = str(record.get("a_goal") or "")
        cache_key = (record_id, tuple(sorted(available)), tuple(stack))
        cached = plan_cost_cache.get(cache_key)
        if cached is not None:
            return cached
        if not goal or goal in stack:
            result = invalid_plan_cost("cycle", record_id)
            plan_cost_cache[cache_key] = result
            return result

        dynamic_available = set(available)
        child_costs: list[tuple[Any, ...]] = []
        dependencies = tuple(
            dependency
            for dependency in dependency_by_record.get(record_id, ())
            if dependency
            and dependency != goal
            and not is_teaching_mounted_known(dependency)
        )
        for dependency in dependencies:
            if dependency in dynamic_available:
                continue
            options = records_by_goal.get(dependency) or []
            if not options:
                if _final_is_compute_goal(dependency):
                    child_costs.append(
                        (0, 1, 1, 0, 0, 0, 1, "external", dependency, (dependency,))
                    )
                    dynamic_available.add(dependency)
                continue
            option_costs = [
                full_plan_cost(
                    option,
                    available=frozenset(dynamic_available),
                    stack=(*stack, goal),
                )
                for option in options
            ]
            valid_options = [
                cost for cost in option_costs if cost[0] < invalid_plan_score
            ]
            if not valid_options:
                result = invalid_plan_cost("invalid_child", record_id)
                plan_cost_cache[cache_key] = result
                return result
            child_cost = min(valid_options)
            child_costs.append(child_cost)
            dynamic_available.update(plan_cost_nodes(child_cost))

        plan_nodes = {goal}
        for child_cost in child_costs:
            plan_nodes.update(plan_cost_nodes(child_cost))
        own_depth = 1 + max((int(cost[2]) for cost in child_costs), default=0)
        own_nodes = len(plan_nodes)
        total_formula_penalty = formula_penalty(record) + sum(
            int(cost[3]) for cost in child_costs
        )
        total_domain_penalty = domain_penalty(record) + sum(
            int(cost[4]) for cost in child_costs
        )
        raw_candidate = record.get("raw_candidate")
        raw_action_log = (
            raw_candidate.get("action_log")
            if isinstance(raw_candidate, Mapping)
            else ()
        )
        result = (
            0,
            own_nodes,
            own_depth,
            total_formula_penalty,
            total_domain_penalty,
            len(dependencies),
            len(tuple(raw_action_log or ())),
            str(record.get("candidate_role") or ""),
            record_id,
            tuple(sorted(plan_nodes)),
        )
        plan_cost_cache[cache_key] = result
        return result

    def marginal_score(
        record: Mapping[str, Any],
        *,
        available: frozenset[str],
        stack: tuple[str, ...],
    ) -> tuple[Any, ...]:
        return full_plan_cost(record, available=available, stack=stack)

    def compact_parent_event_chain(record: Mapping[str, Any]) -> tuple[str, ...]:
        """Construct a dependency-first chain from selected formula events.

        This is an export-time safeguard for records that already carry a
        stale flattened replay chain.  It retains the root event and its
        exact B-event witnesses, then chooses the shortest same-goal event
        for deeper materialisation.  Structural certificates stay attached to
        the event and are deliberately not emitted as extra compute nodes.
        """

        goal = str(record.get("a_goal") or "")
        plan_step = teaching_step_by_record.get(record_key(record))
        root_event = (
            plan_step.get("a_event")
            if isinstance(plan_step, Mapping) and isinstance(plan_step.get("a_event"), Mapping)
            else _final_target_event(record)
        )
        if not goal or not isinstance(root_event, Mapping):
            return ()
        raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
        debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
        raw_state_plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else None
        root_b_events = (
            list(plan_step.get("b_events") or ())
            if isinstance(plan_step, Mapping)
            else list((raw_state_plan.get("steps") or [{}])[0].get("b_events") or ())
            if isinstance(raw_state_plan, Mapping) and (raw_state_plan.get("steps") or ())
            else []
        )
        all_events = list(_final_record_graph_events(record))
        all_events.extend(item for item in root_b_events if isinstance(item, Mapping))

        def preferred_child(parent: Mapping[str, Any], child_goal: str) -> Mapping[str, Any] | None:
            if parent is root_event:
                for item in root_b_events:
                    if isinstance(item, Mapping) and _final_event_goal(item) == child_goal:
                        return item
            options = [item for item in all_events if _final_event_goal(item) == child_goal]
            return min(options, key=_final_event_teaching_rank) if options else None

        def expand(event: Mapping[str, Any], stack: tuple[str, ...]) -> tuple[str, ...]:
            event_goal = _final_event_goal(event) or ""
            if not event_goal or event_goal in stack or is_teaching_mounted_known(event_goal):
                return ()
            output: list[str] = []
            for symbol in _final_event_materialization_symbols(event):
                child_goal = _final_goal_from_symbol(symbol, symbol_to_goal)
                if (
                    not child_goal
                    or child_goal in stack
                    or is_teaching_mounted_known(child_goal)
                ):
                    continue
                child_event = preferred_child(event, child_goal)
                if child_event is not None:
                    output.extend(expand(child_event, (*stack, event_goal)))
                else:
                    output.append(child_goal)
            output.append(event_goal)
            return _final_unique_chain(output)

        return expand(root_event, ())

    rewritten: list[dict[str, Any]] = []
    for record in rows:
        goal = str(record.get("a_goal") or "")
        original_chain = original_chain_for(record)
        prefix = tuple(item for item in original_chain if item.startswith("prove "))
        # ``record`` is already the final selector's chosen candidate for its
        # root A-goal.  Re-selecting the root here can silently replace its
        # B-set/core formula with another valid candidate.  Keep the root
        # fixed; only its recursively needed subgoals may be selected by the
        # dynamic marginal policy.
        chain, root_children = expand_record(
            record,
            available=frozenset(),
            stack=(),
        )
        root_plan_invalid = plan_debug_has_invalid(root_children)
        root_score = marginal_score(record, available=frozenset(), stack=())
        dynamic_debug = {
            "goal": goal,
            "status": "invalid" if root_plan_invalid else "selected_final_root",
            "selected_id": record.get("id"),
            "selected_score": list(root_score),
            "available_goals": [],
            "candidate_count": 1,
            "candidate_scores": [
                {
                    "id": record.get("id"),
                    "score": list(root_score),
                    "dependencies": list(
                        dependency_by_record.get(record_key(record), ())
                    ),
                    "formula_ids": list(record.get("witness_formula_ids") or ()),
                }
            ],
            "children": root_children,
        }
        if not chain:
            chain = tuple(item for item in original_chain if _final_is_compute_goal(item))
        selected_record = record
        replay_chain = _final_record_replay_chain(record)
        replay_b_goals = tuple(
            str(item)
            for item in (record.get("replay_b_goals") or ())
            if str(item) and str(item) != goal
        )
        if not replay_b_goals:
            replay_b_goals = tuple(
                item
                for item in replay_chain
                if item != goal
                and not item.startswith("prove ")
                and _final_is_compute_goal(item)
            )
        provenance_record = selected_record
        provenance_compute_chain = _final_record_provenance_chain(provenance_record)
        if not provenance_compute_chain:
            provenance_compute_chain = tuple(
                item for item in replay_chain if _final_is_compute_goal(item)
            )
        if goal and goal not in provenance_compute_chain:
            provenance_compute_chain = (*provenance_compute_chain, goal)
        provenance_compute_chain = _final_unique_chain(provenance_compute_chain)
        provenance_chain = _final_unique_chain((*prefix, *provenance_compute_chain))
        reasoning_dependencies = dependency_by_record.get(
            record_key(selected_record),
            dependency_by_record.get(record_key(record), ()),
        )
        reasoning_source = dependency_source_by_record.get(
            record_key(selected_record),
            dependency_source_by_record.get(record_key(record), "dynamic_marginal"),
        )
        # ``chain`` is the pedagogical chain.  It is expanded only through
        # selected plan B-goals, never through the first closure event that
        # happened to produce the same target.  Keep the latter separately as
        # provenance_chain for debugging/replay audits.
        teaching_chain = _final_unique_chain(chain)
        if not teaching_chain:
            teaching_chain = _final_unique_chain((*prefix, *reasoning_dependencies, goal))
        if goal and goal not in teaching_chain:
            teaching_chain = _final_unique_chain((*teaching_chain, goal))
        # Do not shorten this chain from a raw closure event.  A closure
        # event may have substituted a cross-domain value privately and hence
        # expose no materialization inputs at all.  The selected teaching
        # plan/graph below is the authority for replay-visible prerequisites.
        teaching_subgoal_graph = build_teaching_subgoal_graph(
            goal,
            dynamic_debug=dynamic_debug,
        )
        plan_invalid = bool(
            root_plan_invalid
            or teaching_subgoal_graph.get("invalid_plan")
            or teaching_subgoal_graph.get("cycle_detected")
        )
        layers = tuple(
            tuple(str(item) for item in layer if str(item))
            for layer in teaching_subgoal_graph.get("topological_layers") or ()
        )
        if plan_invalid:
            # A cyclic/invalid dependency plan is diagnostic data only.  Do
            # not turn the malformed partial order into normal SFT reasoning.
            teaching_chain = ()
            layers = ()
        elif not layers:
            layers = tuple((item,) for item in teaching_chain)
        else:
            # The event-backed teaching graph may add semantic bridge nodes
            # that have no standalone final candidate row (notably
            # angle3 -> sin/cos/tan).  Persist the graph's dependency-first
            # branch order as the teaching chain so a later reasoning-only
            # refresh cannot normalize those required nodes away.  The
            # topological layers remain separate for dependency validation.
            graph_chain = _final_unique_chain(
                teaching_subgoal_graph.get("teaching_order") or (
                    item for layer in layers for item in layer
                )
            )
            if goal and goal not in graph_chain:
                graph_chain = _final_unique_chain((*graph_chain, goal))
            # The dynamic graph is diagnostic when it expands an independently
            # exportable subgoal through a longer route than the parent event
            # selected for the flat plan.  Do not let that stale expansion
            # overwrite a shorter, auditable teaching chain.
            if graph_chain:
                # Preserve the structural prefix even when the graph has a
                # shorter numeric suffix.  This is intentionally not a
                # length comparison: the action is the causal B boundary.
                teaching_chain = _final_unique_chain((*prefix, *graph_chain))
        teaching_depth_metrics = _final_teaching_difficulty_metrics(
            teaching_subgoal_graph,
            teaching_chain,
        )
        teaching_step = teaching_step_by_record.get(record_key(selected_record))
        raw_debug_core = None
        raw_candidate = record.get("raw_candidate") if isinstance(record, Mapping) else None
        raw_debug = raw_candidate.get("discovery_debug") if isinstance(raw_candidate, Mapping) else None
        if isinstance(raw_debug, Mapping) and isinstance(raw_debug.get("core_formula"), Mapping):
            raw_debug_core = dict(raw_debug.get("core_formula") or {})
        core_formula = (
            dict(teaching_step.get("core_formula") or {})
            if isinstance(teaching_step, Mapping)
            and isinstance(teaching_step.get("core_formula"), Mapping)
            else (
                dict(record.get("reasoning_core_formula") or {})
                if isinstance(record.get("reasoning_core_formula"), Mapping)
                else raw_debug_core
            )
        )
        new_record = dict(record)
        new_record.pop("_final_event_context", None)
        new_record.pop("_force_rebuild_replay_chain", None)
        new_record["raw_chain"] = list(replay_chain or original_chain)
        new_record["raw_chain_display"] = str(
            record.get("raw_chain_display")
            or record.get("chain_display")
            or " -> ".join(replay_chain or original_chain)
        )
        new_record["replay_b_goals"] = list(replay_b_goals)
        new_record["replay_chain"] = list(replay_chain or original_chain)
        new_record["replay_chain_display"] = " -> ".join(replay_chain or original_chain)
        new_record["replay_chain_depth"] = max(0, len(replay_chain or original_chain) - 1)
        if prefix:
            # ``b_goals`` is the externally visible A/B boundary.  Do not
            # overwrite a structural intervention with the first numerical
            # quantity selected while replaying its consequences.
            new_record["b_goals"] = list(prefix)
        new_record["provenance_chain"] = list(provenance_chain)
        new_record["provenance_chain_display"] = " -> ".join(provenance_chain)
        new_record["provenance_chain_depth"] = max(0, len(provenance_chain) - 1)
        new_record["dataset_dependency_chain"] = list(teaching_chain)
        new_record["dataset_dependency_chain_display"] = " -> ".join(teaching_chain)
        new_record["dataset_dependency_b_goals"] = [
            item
            for item in reasoning_dependencies
            if item != goal and _final_is_compute_goal(item)
        ]
        new_record["reasoning_core_formula"] = core_formula
        new_record["teaching_reasoning_graph"] = teaching_subgoal_graph
        new_record["subgoal_planning_steps"] = list(
            teaching_subgoal_graph.get("planning_steps") or ()
        )
        new_record["chain"] = list(teaching_chain)
        new_record["chain_display"] = " -> ".join(teaching_chain)
        new_record["teaching_node_count"] = len(teaching_chain)
        new_record["chain_layers"] = [list(layer) for layer in layers]
        new_record["chain_layer_display"] = _final_chain_layer_display(layers)
        new_record["teaching_branch_blocks"] = [
            list(block)
            for block in teaching_subgoal_graph.get("branch_blocks") or ()
        ]
        new_record["teaching_branch_display"] = " -> ".join(
            " -> ".join(str(item) for item in block if str(item))
            for block in teaching_subgoal_graph.get("branch_blocks") or ()
            if block
        )
        new_record["chain_depth"] = max(0, len(teaching_chain) - 1)
        new_record["raw_teaching_depth"] = teaching_depth_metrics.get("raw_depth")
        new_record["difficulty_metric"] = teaching_depth_metrics.get("metric_name")
        new_record["difficulty_chain_node_count"] = teaching_depth_metrics.get(
            "teaching_chain_node_count"
        )
        new_record["difficulty_depth"] = teaching_depth_metrics.get("difficulty_depth")
        new_record["discounted_transition_count"] = teaching_depth_metrics.get(
            "discounted_transition_count", 0
        )
        new_record["discounted_transitions"] = list(
            teaching_depth_metrics.get("discounted_transitions") or ()
        )
        new_record["teaching_depth_metrics"] = teaching_depth_metrics
        new_record["prerequisite_goals"] = list(teaching_chain[:-1])
        new_record["reasoning_b_goals"] = list(reasoning_dependencies)
        # The final dataset is SFT-facing: B denotes the selected plan's
        # immediate teaching inputs.  The old solver action contract remains
        # available under replay_b_goals/replay_chain.
        new_record["b_goals"] = list(reasoning_dependencies)
        new_record["chain_rewrite"] = {
            "mode": "teaching_plan_and_replay_v3",
            "reasoning_dependency_source": reasoning_source,
            "reasoning_dependencies": list(reasoning_dependencies),
            "dataset_dependency_mode": "state_tree_plan_core_formula",
            "dataset_dependencies": list(reasoning_dependencies),
            "replay_chain": list(replay_chain or original_chain),
            "provenance_chain": list(provenance_chain),
            "teaching_chain": list(teaching_chain),
            "teaching_subgoal_graph": teaching_subgoal_graph,
            "core_formula": core_formula,
            "dynamic_marginal": dynamic_debug,
            "teaching_depth_metrics": teaching_depth_metrics,
            "plan_invalid": plan_invalid,
        }
        rewritten.append(new_record)

    return tuple(rewritten)


def _final_equation_fingerprint(equation: Any) -> str | None:
    """Canonicalise an affine equation up to equation orientation and scale."""
    text = str(equation or "").strip()
    if not text:
        return None
    if text.startswith("Eq(") and text.endswith(")"):
        body = text[3:-1]
        depth = 0
        split_at = -1
        for index, char in enumerate(body):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            elif char == "," and depth == 0:
                split_at = index
                break
        if split_at >= 0:
            text = f"({body[:split_at]})-({body[split_at + 1:]})"
    if _sp is None:
        return re.sub(r"\s+", "", text)
    try:
        expression = _sp.expand(_sp.sympify(text))
        symbols = sorted(expression.free_symbols, key=str)
        if symbols:
            polynomial = _sp.Poly(expression, *symbols)
            leading = polynomial.LC()
            if leading != 0:
                expression = _sp.expand(expression / leading)
        return str(expression)
    except Exception:
        return re.sub(r"\s+", "", text)


def _final_candidate_equivalence_key(
    candidate: ComputeCandidate,
) -> tuple[Any, ...] | None:
    """Group targets solved by the same verified affine equation system.

    Compressed candidates expose this in ``core_formula.metadata``.  Ordinary
    candidates expose the same equations through target-event presentation
    evidence, so both forms must enter the same equivalence namespace.
    """
    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    core_formula = debug.get("core_formula") if isinstance(debug, Mapping) else None
    metadata = core_formula.get("metadata") if isinstance(core_formula, Mapping) else None
    equations: list[str] = []
    leaves: list[str] = []
    equivalent_symbols: set[str] = set()
    if isinstance(metadata, Mapping) and str(metadata.get("equation_kind") or "") == "minimal_equation_system":
        equations.extend(str(item) for item in metadata.get("source_equations") or () if str(item))
        leaves.extend(str(item) for item in metadata.get("leaf_subgoals") or () if str(item))
        equivalent_symbols.update(
            str(item) for item in metadata.get("equivalent_symbols") or () if str(item)
        )

    target_event = debug.get("target_event") if isinstance(debug, Mapping) else None
    if isinstance(target_event, Mapping):
        for evidence in target_event.get("presentation_evidence") or ():
            if not isinstance(evidence, Mapping):
                continue
            formula_name = str(evidence.get("formula_name") or "")
            equation = evidence.get("equation")
            # The minimal-system residual may contain a solved numeric value;
            # the formula-instance equations are the stable geometric system.
            if equation and formula_name not in {
                "minimal_equation_system",
                "length_affine",
                "length_affine_linearization",
            }:
                equations.append(str(equation))
            if formula_name == "global_coll_between_numeric":
                for statement in evidence.get("source_statements") or ():
                    tokens = str(statement).lower().split()
                    if len(tokens) != 4 or tokens[0] != "midp":
                        continue
                    middle, left, right = tokens[1:4]
                    first = "LEN__" + "__".join(sorted((left, middle)))
                    second = "LEN__" + "__".join(sorted((middle, right)))
                    equations.append(f"Eq({first}, {second})")
            equivalent_symbols.update(
                str(item)
                for item in evidence.get("symbols") or ()
                if str(item).startswith("LEN__")
            )
        if not leaves:
            leaves.extend(
                goal.display if isinstance(goal, ComputeGoalSpec) else str(goal)
                for goal in candidate.b_goals
                if goal
            )

    fingerprints = tuple(
        sorted(
            dict.fromkeys(
                fingerprint
                for fingerprint in (_final_equation_fingerprint(item) for item in equations)
                if fingerprint
            )
        )
    )
    if len(fingerprints) < 2:
        return None
    if len(equivalent_symbols) < 2:
        for equation in fingerprints:
            equivalent_symbols.update(
                match.group(0)
                for match in re.finditer(r"LEN__[A-Za-z0-9]+__[A-Za-z0-9]+", equation)
            )
    target_symbol = _final_symbol_for_goal(candidate.a_goal.display)
    if target_symbol:
        equivalent_symbols.add(target_symbol)
    if len(equivalent_symbols) < 2:
        return None
    leaf_key = tuple(sorted(dict.fromkeys(leaves)))
    if not leaf_key:
        return None
    return (candidate.a_goal.domain, fingerprints, leaf_key)


def _select_final_dataset_records(
    rows: Iterable[tuple[str, ComputeCandidate]],
) -> tuple[dict[str, Any], ...]:
    all_rows = list(rows)
    useful: list[tuple[str, ComputeCandidate]] = [
        (node_id, candidate)
        for node_id, candidate in all_rows
        if _final_candidate_is_useful(candidate)
    ]

    # If an angle3 target exists for an angle, drop sin/cos/tan targets for the
    # same unordered angle.  This is intentionally applied after the broad trig
    # filter so future relaxations still keep deterministic representatives.
    best_angle_goal: dict[tuple[str, str, str], str] = {}
    for _node_id, candidate in useful:
        key = _final_angle_key(candidate.a_goal.display)
        if key is None:
            continue
        current = best_angle_goal.get(key)
        if current is None:
            best_angle_goal[key] = candidate.a_goal.display
            continue
        current_priority = _FINAL_ANGLE_PRIORITY.get(_final_goal_tokens(current)[0], 99)
        next_priority = _FINAL_ANGLE_PRIORITY.get(candidate.a_goal.tokens[0], 99)
        if next_priority < current_priority:
            best_angle_goal[key] = candidate.a_goal.display

    filtered: list[tuple[str, ComputeCandidate]] = []
    for node_id, candidate in useful:
        key = _final_angle_key(candidate.a_goal.display)
        if key is not None and best_angle_goal.get(key) != candidate.a_goal.display:
            continue
        filtered.append((node_id, candidate))

    # Equal quantities that are produced from the same compressed leaf-level
    # certificate teach the same planning move.  Keep one canonical A target
    # in the final SFT set, while retaining the complete certificate inside the
    # selected candidate for audit.  Ordinary equality facts are not grouped:
    # only candidates explicitly verified by the backtracking pass qualify.
    consumer_count_by_goal: dict[str, int] = {}
    for _node_id, candidate in filtered:
        for b_goal in candidate.b_goals:
            consumer_count_by_goal[b_goal.display] = (
                consumer_count_by_goal.get(b_goal.display, 0) + 1
            )
    equivalence_groups: dict[tuple[Any, ...], list[tuple[str, ComputeCandidate]]] = {}
    ungrouped: list[tuple[str, ComputeCandidate]] = []
    suppressed_equivalent_targets_global: set[str] = set()
    for item in filtered:
        key = _final_candidate_equivalence_key(item[1])
        if key is None:
            ungrouped.append(item)
        else:
            equivalence_groups.setdefault(key, []).append(item)
    for key, group in equivalence_groups.items():
        if len(group) == 1:
            ungrouped.extend(group)
            continue
        node_id, winner = min(
            group,
            key=lambda item: (
                -consumer_count_by_goal.get(item[1].a_goal.display, 0),
                _final_dataset_candidate_score(item[1]),
                item[1].a_goal.display,
                item[1].candidate_id,
            ),
        )
        suppressed = sorted(
            candidate.a_goal.display
            for _candidate_node_id, candidate in group
            if candidate.candidate_id != winner.candidate_id
        )
        suppressed_equivalent_targets_global.update(suppressed)
        winner_debug = dict(winner.discovery_debug)
        winner_debug["equivalence_selection"] = {
            "equivalence_key": [str(item) for item in key],
            "suppressed_equivalent_targets": suppressed,
            "selection_policy": "consumer_count_then_plan_score",
        }
        ungrouped.append((node_id, replace(winner, discovery_debug=winner_debug)))
    # A target may also have an ordinary chronological candidate that does not
    # carry the compressed core metadata.  Once the target is proven
    # equivalent to a retained sibling, remove those duplicate target records
    # as well; otherwise a later ordinary CO record could re-enter through the
    # one-record-per-goal pass below.
    filtered = [
        item
        for item in ungrouped
        if item[1].a_goal.display not in suppressed_equivalent_targets_global
        and not any(
            goal.display in suppressed_equivalent_targets_global
            for goal in item[1].b_goals
        )
    ]

    # Keep two views of the bounded candidate universe.  ``scoring_records``
    # contains only roots that are eligible for the final one-record-per-goal
    # export (for example, angle3 suppresses the corresponding cos/sin/tan
    # roots).  ``support_records`` deliberately retains every useful candidate
    # as a possible internal proof node.  Otherwise a filtered intermediate
    # such as ``cos_compute a o b`` would look like a free leaf and could make
    # a longer ``cos -> angle3`` route beat a direct right-triangle angle3
    # route.
    support_records = [
        (node_id, candidate, _final_dataset_record(candidate, node_id=node_id))
        for node_id, candidate in all_rows
        if _final_goal_tokens(candidate.a_goal.display)
        and not (
            _final_is_topology_only_angle_candidate(candidate)
            and not _final_is_direct_angle_support_candidate(candidate)
        )
    ]
    scoring_records = [
        (node_id, candidate, _final_dataset_record(candidate, node_id=node_id))
        for node_id, candidate in filtered
    ]
    support_goal_set = {
        str(record.get("a_goal"))
        for _node_id, _candidate, record in support_records
        if record.get("a_goal")
    }
    scoring_goal_set = {
        str(record.get("a_goal"))
        for _node_id, _candidate, record in scoring_records
        if record.get("a_goal")
    }
    scoring_event_id_to_goal: dict[str, str] = {}
    scoring_symbol_to_goal: dict[str, str] = {}
    for _node_id, _candidate, record in support_records:
        for event in _final_record_graph_events(record):
            goal = _final_event_goal(event)
            if not goal:
                continue
            event_id = event.get("event_id")
            if event_id:
                scoring_event_id_to_goal[str(event_id)] = goal
            symbol = _final_event_symbol(event)
            if symbol:
                scoring_symbol_to_goal[symbol] = goal

    def direct_dependencies_for_score(record: Mapping[str, Any]) -> tuple[str, ...]:
        goal = str(record.get("a_goal") or "")
        # The final selector must score the same teaching plan that will be
        # rendered later.  Event ancestry is solver provenance and may point
        # to a different valid derivation for the same numeric target (for
        # example, an AOB target can have both an AO/BO right-triangle route
        # and an AB/AO tangent route).  Prefer the selected state-tree step;
        # otherwise the global comparison can reject the shorter teaching
        # route or manufacture a cycle from an unrelated witness.
        plan_result = _final_plan_reasoning_dependencies(record)
        direct_dependencies = (
            tuple(plan_result[0]) if plan_result is not None else ()
        )
        if not direct_dependencies:
            direct_dependencies = tuple(
                goal_text
                for goal_text in _final_record_unknown_b_goal_displays(
                    record,
                    target_goal=goal,
                )
                if _final_is_compute_goal(goal_text)
            )
        if not direct_dependencies:
            direct_dependencies, _direct_source = _final_direct_reasoning_dependencies(
                record,
                event_id_to_goal=scoring_event_id_to_goal,
                symbol_to_goal=scoring_symbol_to_goal,
            )
        if not direct_dependencies:
            direct_dependencies = _final_record_support_goals(
                record,
                goal_set=support_goal_set,
                event_id_to_goal=scoring_event_id_to_goal,
                symbol_to_goal=scoring_symbol_to_goal,
            )
        return tuple(
            item
            for item in _final_unique_chain(direct_dependencies)
            if item and item != goal and _final_is_compute_goal(item)
        )

    record_dependencies = {
        candidate.candidate_id: direct_dependencies_for_score(record)
        for _node_id, candidate, record in support_records
    }
    best_goal_cost: dict[str, int] = {
        str(record.get("a_goal")): 10_000
        for _node_id, _candidate, record in support_records
        if record.get("a_goal")
    }
    for _ in range(max(1, len(scoring_records))):
        changed = False
        for _node_id, candidate, record in support_records:
            goal = str(record.get("a_goal") or "")
            deps = record_dependencies.get(candidate.candidate_id, ())
            explanation_cost = sum(
                1 + best_goal_cost.get(dep, 0)
                for dep in deps
            )
            if explanation_cost < best_goal_cost.get(goal, 10_000):
                best_goal_cost[goal] = explanation_cost
                changed = True
        if not changed:
            break

    def formula_penalty_for_score(record: Mapping[str, Any]) -> int:
        raw_formula_ids: list[str] = []
        for formula_id in record.get("witness_formula_ids") or ():
            raw_formula_ids.append(str(formula_id))
        raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
        debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
        if (
            isinstance(debug, Mapping)
            and isinstance(debug.get("core_formula"), Mapping)
            and str(debug["core_formula"].get("formula_name") or "")
            == "minimal_equation_system"
        ):
            return 0
        if isinstance(debug, Mapping):
            target_event = debug.get("target_event")
            if isinstance(target_event, Mapping):
                raw_formula_ids.extend(
                    str(item) for item in target_event.get("support_formula_ids") or ()
                )
        formula_ids = tuple(_final_unique_chain(raw_formula_ids))
        if not formula_ids:
            return 0
        penalty = 0
        for formula_id in formula_ids:
            if formula_id.startswith(("global_coll_between_numeric:", "length_affine:")):
                penalty += 0
            elif formula_id.startswith((
                "pythagorean:",
                "right_triangle_sin:",
                "right_triangle_tan:",
                "right_triangle_cos:",
            )):
                penalty += 1
            elif formula_id.startswith(("right_triangle_", "law_of_")):
                penalty += 2
            elif formula_id.startswith(("triangle_area_", "heron_area:")):
                penalty += 3
            else:
                penalty += 1
        return penalty

    def domain_switch_penalty_for_score(record: Mapping[str, Any]) -> int:
        route = str(record.get("route") or "")
        if route in {"local_compute"}:
            return 0
        if "angle" in route or "trig" in route:
            return 1
        return 0

    score_record_by_candidate_id = {
        candidate.candidate_id: record
        for _node_id, candidate, record in support_records
    }
    records_by_scoring_goal: dict[str, list[dict[str, Any]]] = {}
    candidate_by_record_object: dict[int, ComputeCandidate] = {}
    for _node_id, candidate, record in support_records:
        goal = str(record.get("a_goal") or "")
        if goal:
            records_by_scoring_goal.setdefault(goal, []).append(record)
        candidate_by_record_object[id(record)] = candidate

    mounted_known_symbols: set[str] = set()
    mounted_known_goals: set[str] = set()
    event_backed_goals: set[str] = set()
    for _node_id, _candidate, record in support_records:
        known_symbols, known_goals = _final_record_mounted_known(record)
        mounted_known_symbols.update(known_symbols)
        mounted_known_goals.update(known_goals)
        event_backed_goals.update(
            goal
            for event in _final_record_graph_events(record)
            for goal in (_final_event_goal(event),)
            if goal
        )

    def explanation_candidate_score(candidate: ComputeCandidate) -> tuple[Any, ...]:
        record = score_record_by_candidate_id.get(candidate.candidate_id)
        if record is None:
            return (10_000, 10_000, 10_000, 10_000)
        goal = str(record.get("a_goal") or "")
        deps = record_dependencies.get(candidate.candidate_id, ())
        explanation_cost = sum(
            1 + best_goal_cost.get(dep, 0)
            for dep in deps
        )
        return (
            explanation_cost,
            formula_penalty_for_score(record),
            domain_switch_penalty_for_score(record),
            len(deps),
        )

    # Compare candidates from the complete recursively expanded plan.  The
    # previous selector ranked a direct angle bridge before this information,
    # so a short local edge could beat a globally shorter route or participate
    # in a cycle.  Keep the state finite: one record per cached recursion state
    # and only the candidate rows already loaded from this run.  The cost tuple
    # is node-first: the number of unique teaching goals in the expanded plan
    # is the primary criterion, followed by critical-path depth and only then
    # formula/domain preferences.
    global_plan_cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    global_invalid = 10**9

    def global_plan_nodes(cost: tuple[Any, ...]) -> frozenset[str]:
        """Return the unique teaching goals represented by a global plan."""

        if len(cost) >= 9:
            value = cost[8]
            if isinstance(value, (tuple, list, set, frozenset)):
                return frozenset(str(item) for item in value if str(item))
        return frozenset()

    def global_invalid_plan_cost(
        status: str,
        candidate_id: str,
    ) -> tuple[Any, ...]:
        """Build a consistently shaped invalid global-plan cost."""

        return (
            global_invalid,
            global_invalid,
            global_invalid,
            global_invalid,
            global_invalid,
            status,
            0,
            candidate_id,
            (),
        )

    def global_plan_cost(
        candidate: ComputeCandidate,
        *,
        stack: tuple[str, ...] = (),
    ) -> tuple[Any, ...]:
        record = score_record_by_candidate_id.get(candidate.candidate_id)
        if record is None:
            return global_invalid_plan_cost("missing_record", candidate.candidate_id)
        goal = str(record.get("a_goal") or "")
        key = (candidate.candidate_id, tuple(stack))
        cached = global_plan_cache.get(key)
        if cached is not None:
            return cached
        if not goal or goal in stack:
            result = global_invalid_plan_cost("cycle", candidate.candidate_id)
            global_plan_cache[key] = result
            return result

        child_costs: list[tuple[Any, ...]] = []
        dynamic_available: set[str] = set()
        for dependency in record_dependencies.get(candidate.candidate_id, ()):
            if dependency in dynamic_available:
                continue
            options = records_by_scoring_goal.get(dependency) or []
            if not options:
                if _final_goal_is_mounted(
                    dependency,
                    symbol=_final_symbol_for_goal(dependency),
                    mounted_known_symbols=mounted_known_symbols,
                    mounted_known_goals=mounted_known_goals,
                ):
                    child_costs.append((0, 0, 0, 0, 0, "mounted", 0, dependency, ()))
                    continue
                if dependency in event_backed_goals:
                    # The final root filter may omit an intermediate record,
                    # while the closure event still provides an audited
                    # synthetic leaf for it.  Count that leaf explicitly; it
                    # is not free, unlike a mounted premise.
                    child_costs.append(
                        (0, 1, 1, 0, 0, "event_backed", 0, dependency, (dependency,))
                    )
                    dynamic_available.add(dependency)
                    continue
                result = global_invalid_plan_cost("missing_dependency", candidate.candidate_id)
                global_plan_cache[key] = result
                return result
            option_costs: list[tuple[Any, ...]] = []
            for option in options:
                option_candidate = candidate_by_record_object.get(id(option))
                if option_candidate is None:
                    continue
                option_costs.append(
                    global_plan_cost(
                        option_candidate,
                        stack=(*stack, goal),
                    )
                )
            valid = [item for item in option_costs if item[0] < global_invalid]
            if not valid:
                result = global_invalid_plan_cost("invalid_child", candidate.candidate_id)
                global_plan_cache[key] = result
                return result
            child_cost = min(valid)
            child_costs.append(child_cost)
            dynamic_available.update(global_plan_nodes(child_cost))

        plan_nodes = {goal}
        for child_cost in child_costs:
            plan_nodes.update(global_plan_nodes(child_cost))
        depth = 1 + max((int(item[2]) for item in child_costs), default=0)
        node_count = len(plan_nodes)
        formula_cost = formula_penalty_for_score(record) + sum(
            int(item[3]) for item in child_costs
        )
        domain_cost = domain_switch_penalty_for_score(record) + sum(
            int(item[4]) for item in child_costs
        )
        result = (
            0,
            node_count,
            depth,
            formula_cost,
            domain_cost,
            len(record_dependencies.get(candidate.candidate_id, ())),
            len(candidate.action_log),
            candidate.candidate_id,
            tuple(sorted(plan_nodes)),
        )
        global_plan_cache[key] = result
        return result

    def final_candidate_selection_score(candidate: ComputeCandidate) -> tuple[Any, ...]:
        """Rank by unique teaching-node count, then depth and semantics.

        Direct angle bridges remain a deterministic tie-breaker.  They no
        longer override the recursive path cost, so the smallest complete
        teaching plan wins even when another candidate has a locally direct
        edge.
        """
        direct_bridge_rank = (
            0 if _final_is_direct_angle_support_candidate(candidate) else 1
        )
        debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
        # A semantic-route candidate has already passed formula-level input
        # coverage and retains every cross-domain materialization boundary.
        # Prefer it to a numerically equivalent affine-residual candidate:
        # the latter may advertise a shorter raw action log only because it
        # eliminated the very intermediate quantities the teaching chain must
        # expose.
        semantic_route_rank = 0 if debug.get("semantic_route_selected") else 1
        return (
            semantic_route_rank,
            global_plan_cost(candidate),
            explanation_candidate_score(candidate),
            direct_bridge_rank,
            _final_dataset_candidate_score(candidate),
        )

    best_by_goal: dict[tuple[Any, ...], tuple[str, ComputeCandidate]] = {}
    for node_id, candidate in filtered:
        key = _final_dataset_candidate_key(candidate)
        current = best_by_goal.get(key)
        if current is None or (
            (
                final_candidate_selection_score(candidate)
            )
            < (
                final_candidate_selection_score(current[1])
            )
        ):
            best_by_goal[key] = (node_id, candidate)

    records = [
        _final_dataset_record(candidate, node_id=node_id)
        for _key, (node_id, candidate) in sorted(best_by_goal.items())
    ]
    return _rewrite_final_dataset_chains(
        records,
        explanation_records=(record for _node_id, _candidate, record in scoring_records),
    )


def _write_final_dataset(
    path: Path,
    *,
    records: Iterable[dict[str, Any]],
    original_goal: str | None,
) -> None:
    items = list(records)
    payload = {
        "schema_version": 1,
        "description": (
            "Filtered final prove+compute dataset samples. Debug candidate dumps "
            "remain in per-node candidates_*.jsonl files."
        ),
        "original_goal": original_goal,
        "sample_count": len(items),
        "samples": items,
    }
    _write_json(path, payload)


def _format_angle_answer_value(value: Any) -> str:
    """Render an ``angle3_compute`` value, stored in units of π."""

    text = str(value).strip()
    text = re.sub(r"Fraction\(\s*([+-]?\d+)\s*,\s*([1-9]\d*)\s*\)", r"\1/\2", text)
    text = text.replace(" ", "").replace("PI", "π").replace("pi", "π")
    if "π" in text:
        return text

    match = re.fullmatch(r"([+-]?\d+)(?:/([1-9]\d*))?", text)
    if match is None:
        # Preserve an unexpected symbolic value verbatim: adding π to an
        # expression whose unit is unknown would be more misleading.
        return text
    numerator, denominator = match.groups()
    if numerator == "0":
        return "0"
    if denominator is None or denominator == "1":
        if numerator == "1":
            return "π"
        if numerator == "-1":
            return "-π"
        return f"{numerator}π"
    if numerator == "1":
        return f"π/{denominator}"
    if numerator == "-1":
        return f"-π/{denominator}"
    return f"{numerator}π/{denominator}"


def _format_compute_answer_value(value: Any, *, goal: str = "") -> str:
    """Render a persisted symbolic compute value for the review Markdown."""

    if goal.split(maxsplit=1)[0:1] == ["angle3_compute"]:
        return _format_angle_answer_value(value)

    text = str(value).strip()
    text = re.sub(r"sqrt\(([^()]+)\)", r"√(\1)", text)
    text = re.sub(r"√\(([A-Za-z0-9]+)\)", r"√\1", text)
    text = text.replace("**", "^").replace("pi", "π").replace("PI", "π")
    text = re.sub(r"(?<=\d)\*√", "√", text)
    return text


def _compute_answer_label(goal: Any) -> str:
    """Return a concise mathematical label for a public compute goal."""

    tokens = str(goal or "").split()
    if len(tokens) == 3 and tokens[0] == "lcompute":
        return "".join(item.upper() for item in tokens[1:])
    if len(tokens) == 4 and tokens[0] == "angle3_compute":
        return "∠" + "".join(item.upper() for item in tokens[1:])
    if len(tokens) == 4 and tokens[0] in {"sin_compute", "cos_compute", "tan_compute"}:
        return tokens[0].split("_", 1)[0] + "∠" + "".join(item.upper() for item in tokens[1:])
    if len(tokens) >= 3 and tokens[0] == "scompute":
        shape = tokens[1].lower()
        points = "".join(item.upper() for item in tokens[2:])
        if shape == "triangle":
            return f"S(△{points})"
        return f"S({shape} {points})"
    return str(goal or "计算目标")


def _compute_standard_answer(
    row: Mapping[str, Any],
    *,
    catalog: EvidenceCatalog | None,
) -> str:
    """Read a compute target's auditable value without rerunning the solver."""

    if str(row.get("type") or "") != "compute":
        return "-"
    goal = str(row.get("a_goal") or "")
    if not goal:
        return "（缺少 compute 目标）"

    events: list[Mapping[str, Any]] = []

    def add_event(value: Any) -> None:
        resolved = catalog.resolve(value) if catalog is not None else value
        if isinstance(resolved, Mapping):
            events.append(resolved)

    raw_candidate = row.get("raw_candidate")
    debug = raw_candidate.get("discovery_debug") if isinstance(raw_candidate, Mapping) else None
    if isinstance(debug, Mapping):
        add_event(debug.get("target_event"))
        for key in ("action_events", "explanation_events"):
            for event in debug.get(key) or ():
                add_event(event)
    context = row.get("_final_event_context")
    if isinstance(context, Mapping):
        for event in context.get("events") or ():
            add_event(event)

    # The compact final dataset intentionally stores event bodies once in the
    # catalog.  Teaching edges retain their event id, so recover the exact
    # output event from that immutable catalog when the candidate body is
    # compacted or an older run lacks a target_event field.
    teaching_graph = row.get("teaching_reasoning_graph")
    teaching_edges = (
        teaching_graph.get("hyperedges") or ()
        if isinstance(teaching_graph, Mapping)
        else ()
    )
    target_event_ids = {
        str(edge.get("source_event_id") or "")
        for edge in teaching_edges
        if isinstance(edge, Mapping) and str(edge.get("output") or "") == goal
    }
    if catalog is not None:
        for event in catalog.entries.values():
            if not isinstance(event, Mapping):
                continue
            constant = event.get("constant")
            event_goal = (
                str(constant.get("compute_goal") or "")
                if isinstance(constant, Mapping)
                else ""
            )
            event_id = str(event.get("event_id") or "")
            if event_goal == goal and (not target_event_ids or event_id in target_event_ids):
                events.append(event)

    for event in events:
        constant = event.get("constant")
        if not isinstance(constant, Mapping) or str(constant.get("compute_goal") or "") != goal:
            continue
        value = constant.get("value")
        if value not in (None, ""):
            return f"{_compute_answer_label(goal)} = {_format_compute_answer_value(value, goal=goal)}"
    return "（未找到可审计的计算结果）"


def _difficulty_indicator(row: Mapping[str, Any]) -> str:
    """Return the persisted teaching-chain difficulty indicator."""

    depth = row.get("difficulty_depth")
    if depth in (None, ""):
        return "-"
    metrics = row.get("teaching_depth_metrics")
    metric_name = str(row.get("difficulty_metric") or "")
    if not metric_name and isinstance(metrics, Mapping):
        metric_name = str(metrics.get("metric_name") or "")
    return f"{depth}" + (f" ({metric_name})" if metric_name else "")


def _write_final_dataset_markdown(path: Path, records: Iterable[dict[str, Any]]) -> None:
    rows = list(records)
    catalog_path = path.parent / FINAL_EVIDENCE_CATALOG_NAME
    catalog = EvidenceCatalog.load(catalog_path) if catalog_path.is_file() else None
    lines = [
        "# Final Dataset",
        "",
        f"- Samples: `{len(rows)}`",
        "",
        "| # | Type | A | B | 标准答案 | 难度系数 | SFT 接收 | Route | Chain |",
        "|---:|---|---|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(rows, 1):
        b_goals = ", ".join(row.get("b_goals") or []) or "-"
        chain = str(
            (
                row.get("teaching_proof_chain_display")
                if row.get("type") == "prove"
                else None
            )
            or row.get("teaching_branch_display")
            or row.get("chain_display")
            or row.get("chain_layer_display")
            or ""
        )
        escape = lambda value: str(value).replace("|", "\\|").replace("\n", "<br>")
        answer = _compute_standard_answer(row, catalog=catalog)
        difficulty = _difficulty_indicator(row)
        sft_status = "是" if bool(row.get("sft_eligible")) else "否"
        lines.append(
            f"| {index} | `{escape(row.get('type'))}` | "
            f"`{escape(row.get('a_goal'))}` | {escape(b_goals)} | "
            f"`{escape(answer)}` | `{escape(difficulty)}` | {sft_status} | "
            f"`{escape(row.get('route'))}` | "
            f"{escape(chain)} |"
        )
    reasoning_rows = [
        (index, row)
        for index, row in enumerate(rows, 1)
        if str(row.get("reasoning_text") or "").strip()
    ]
    if reasoning_rows:
        lines.extend(["", "## DAG 模板化 reasoning", ""])
        for index, row in reasoning_rows:
            b_goals = ", ".join(row.get("b_goals") or []) or "-"
            lines.extend(
                [
                    f"### {index}. `{row.get('a_goal')}`",
                    "",
                    f"- 类型：`{row.get('type')}`",
                    f"- B：`{b_goals}`",
                    f"- 标准答案：`{_compute_standard_answer(row, catalog=catalog)}`",
                    f"- 难度系数：`{_difficulty_indicator(row)}`",
                    f"- SFT 接收：`{'是' if bool(row.get('sft_eligible')) else '否'}`",
                    f"- 教学链：`{row.get('teaching_branch_display') or row.get('chain_display') or row.get('chain_layer_display') or ''}`",
                    "",
                    str(row["reasoning_text"]).strip(),
                    "",
                ]
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def salvage_partial_final_dataset(
    run_dir: Path,
    *,
    reason: str = "external_timeout",
) -> dict[str, Any]:
    """Rebuild a usable partial dataset from candidates persisted before interruption.

    The batch watchdog can terminate a worker without allowing the generation
    process to execute its normal finalization.  Candidate files are written
    incrementally, so reuse the regular final selector instead of serializing
    those raw debug candidates directly.
    """

    run_dir = run_dir.resolve()
    manifest_path = run_dir / "manifest.json"
    manifest: Mapping[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                manifest = loaded
        except (OSError, json.JSONDecodeError):
            pass

    candidate_rows = _final_candidate_rows_from_run(run_dir)
    prove_samples: list[dict[str, Any]] = []
    prove_samples_path = run_dir / "prove_samples.jsonl"
    if prove_samples_path.is_file():
        for line in prove_samples_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(sample, Mapping):
                prove_samples.append(dict(sample))

    proof_for_prove_records = _final_rebuild_root_proof_for_run(
        run_dir,
        prove_samples,
    )
    records = (
        *_final_prove_dataset_records(prove_samples, proof=proof_for_prove_records),
        *_select_final_dataset_records(candidate_rows),
    )
    partial_path = run_dir / "partial_final_dataset.json"
    payload = {
        "schema_version": 1,
        "description": (
            "Partial dataset recovered from candidates persisted before generation "
            "was interrupted."
        ),
        "original_goal": manifest.get("original_goal"),
        "partial": True,
        "salvage_reason": reason,
        "candidate_row_count": len(candidate_rows),
        "prove_sample_input_count": len(prove_samples),
        "sample_count": len(records),
        "samples": records,
    }
    _write_json(partial_path, payload)
    _write_final_dataset_markdown(run_dir / "partial_final_dataset.md", records)
    return {
        "path": str(partial_path),
        "status": "salvaged",
        "candidate_row_count": len(candidate_rows),
        "prove_sample_input_count": len(prove_samples),
        "sample_count": len(records),
    }


def _final_record_with_mounted_known_from_run(
    record: Mapping[str, Any],
    *,
    run_dir: Path,
    intervention_cache: dict[str, Any],
) -> dict[str, Any]:
    new_record = dict(record)
    raw = new_record.get("raw_candidate")
    if isinstance(raw, Mapping):
        raw_candidate = dict(raw)
        debug = dict(raw_candidate.get("discovery_debug") or {})
        role = _effective_candidate_role(debug)
        if role != debug.get("candidate_role"):
            debug["candidate_role"] = role
            plan = debug.get("state_tree_plan")
            if isinstance(plan, Mapping):
                normalized_plan = dict(plan)
                normalized_plan["candidate_role"] = role
                normalized_plan["planning_mode"] = role
                debug["state_tree_plan"] = normalized_plan
            raw_candidate["discovery_debug"] = debug
            new_record["raw_candidate"] = raw_candidate
            new_record["candidate_role"] = role
            if isinstance(debug.get("state_tree_plan"), Mapping):
                new_record["planning_mode"] = debug["state_tree_plan"].get(
                    "planning_mode"
                )
    if new_record.get("type") != "compute":
        return new_record
    raw = new_record.get("raw_candidate")
    if not isinstance(raw, Mapping):
        return new_record
    node_id = str(new_record.get("node_id") or "")
    if not node_id:
        return new_record
    node_dir_name = node_id.split("::", 1)[0]
    intervention_path = (
        run_dir / STATE_DIR_NAME / node_dir_name / "compute" / "intervention.json"
    )
    cache_key = str(intervention_path)
    if cache_key not in intervention_cache:
        if intervention_path.is_file():
            intervention_cache[cache_key] = _hydrate_intervention_payload(
                json.loads(intervention_path.read_text(encoding="utf-8")),
                intervention_path=intervention_path,
            )
        else:
            intervention_cache[cache_key] = None
    intervention = intervention_cache.get(cache_key)
    if not isinstance(intervention, Mapping):
        return new_record

    mounted_symbols, mounted_goals = _baseline_known_from_intervention(intervention)
    if not mounted_goals:
        mounted_goals = _initial_compute_goals_from_run(str(run_dir.resolve()))
        mounted_symbols = tuple(
            symbol
            for symbol in (_final_symbol_for_goal(goal) for goal in mounted_goals)
            if symbol
        )
    raw_candidate = dict(raw)
    debug = dict(raw_candidate.get("discovery_debug") or {})
    debug["mounted_known_symbols"] = list(mounted_symbols)
    debug["mounted_known_goals"] = list(mounted_goals)
    raw_candidate["discovery_debug"] = debug
    new_record["raw_candidate"] = raw_candidate
    new_record["_final_event_context"] = {
        "events": list(_final_intervention_events_from_payload(intervention))
    }
    # The initial final-selection pass may already have stored a v2 chain
    # without the full intervention context.  Refreshing from the run must
    # recompute it so the selected parent event routes are honoured.
    new_record["_force_rebuild_replay_chain"] = True
    return new_record


def _final_candidate_rows_from_run(
    run_dir: Path,
) -> tuple[tuple[str, ComputeCandidate], ...]:
    """Load every delta candidate that was eligible for the original final pass."""

    states_dir = run_dir / STATE_DIR_NAME
    if not states_dir.is_dir():
        return ()
    rows: list[tuple[str, ComputeCandidate]] = []
    mounted_goals = _initial_compute_goals_from_run(str(run_dir.resolve()))
    mounted_symbols = tuple(
        symbol
        for symbol in (_final_symbol_for_goal(goal) for goal in mounted_goals)
        if symbol
    )

    for path in sorted(states_dir.rglob("candidates_new.jsonl")):
        try:
            relative_parts = path.relative_to(run_dir).parts
            state_index = relative_parts.index(STATE_DIR_NAME)
            node_name = relative_parts[state_index + 1]
        except (ValueError, IndexError):
            continue
        if path.parent.name == "compute":
            node_id = node_name
        elif SPECIAL_ACTION_DIR_NAME in relative_parts:
            summary_path = path.parent / "summary.json"
            tokens: list[str] = []
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(summary, Mapping):
                    if _is_duplicate_special_perp_summary(summary):
                        continue
                    tokens = [str(token) for token in summary.get("tokens") or ()]
            node_id = f"{node_name}::{' '.join(tokens)}" if tokens else node_name
        else:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw_candidate = _hydrate_candidate_row_from_path(
                json.loads(line),
                candidate_path=path,
            )
            candidate = ComputeCandidate.from_dict(
                raw_candidate,
                base_dir=run_dir,
            )
            candidate = _candidate_with_mounted_known(
                candidate,
                mounted_known_symbols=mounted_symbols,
                mounted_known_goals=mounted_goals,
            )
            rows.append((node_id, _normalize_candidate_role(candidate)))
    return tuple(rows)


def _final_rebuild_root_proof_for_run(
    run_dir: Path,
    prove_samples: Iterable[Mapping[str, Any]],
) -> Any | None:
    samples = list(prove_samples)
    if not samples:
        return None
    needs_a_bridge_fallback = any(
        _final_tokens(str((sample.get("prove_a") or {}).get("statement") or ""))[:1]
        == ("eqangle",)
        and not str(sample.get("display_a_statement") or "")
        for sample in samples
        if isinstance(sample, Mapping)
    )
    if all(sample.get("normalized_b_goals") for sample in samples) and not needs_a_bridge_fallback:
        return None
    construction_path = run_dir / "inputs" / "construction.dsl"
    visual_path = run_dir / "inputs" / "visual_hints.filtered.json"
    manifest_path = run_dir / "manifest.json"
    if not construction_path.is_file() or not visual_path.is_file() or not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rules_path = Path(str(manifest.get("rules_path") or ""))
        if not rules_path.is_file():
            return None
        hints = load_visual_hints(visual_path)
        _problem, _builder, solver = _build_solver(
            dsl_text=construction_path.read_text(encoding="utf-8"),
            hints=hints,
            rules_path=rules_path,
            run_dir=run_dir / "_final_b_normalizer_solver",
            seed=int(manifest.get("seed") or 998244353),
            metric_max_attempts=1,
            metric_enabled=False,
        )
        return solver.proof
    except Exception:
        return None


def reselect_final_dataset_file(
    final_dataset_path: Path,
    *,
    require_complete_manifest: bool = True,
) -> dict[str, Any]:
    """Rebuild a complete run's final compute selection from cached candidates."""

    final_dataset_path = final_dataset_path.resolve()
    run_dir = final_dataset_path.parent
    manifest_path = run_dir / "manifest.json"
    if require_complete_manifest and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        status = manifest.get("status")
        if status != "complete":
            return {
                "path": str(final_dataset_path),
                "status": "skipped",
                "reason": f"manifest status is {status!r}",
            }

    payload = json.loads(final_dataset_path.read_text(encoding="utf-8"))
    candidate_rows = _final_candidate_rows_from_run(run_dir)
    if not candidate_rows:
        refreshed = refresh_final_dataset_file(
            final_dataset_path,
            require_complete_manifest=False,
        )
        refreshed["selection"] = "existing_records_no_candidate_cache"
        return refreshed

    prove_samples_path = run_dir / "prove_samples.jsonl"
    prove_samples: list[dict[str, Any]] = []
    if prove_samples_path.is_file():
        for line in prove_samples_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sample = json.loads(line)
                if isinstance(sample, Mapping):
                    prove_samples.append(dict(sample))
    proof_for_prove_records = _final_rebuild_root_proof_for_run(run_dir, prove_samples)
    records = (
        *_final_prove_dataset_records(prove_samples, proof=proof_for_prove_records),
        *_select_final_dataset_records(candidate_rows),
    )
    _write_final_dataset(
        final_dataset_path,
        records=records,
        original_goal=payload.get("original_goal"),
    )
    refreshed = refresh_final_dataset_file(
        final_dataset_path,
        require_complete_manifest=False,
    )
    refreshed.update(
        {
            "status": "reselected",
            "selection": "cached_candidates_v2",
            "candidate_row_count": len(candidate_rows),
            "selected_sample_count": len(records),
        }
    )
    return refreshed


def _final_record_is_duplicate_special_perp_action(
    record: Mapping[str, Any],
    *,
    run_dir: Path,
) -> bool:
    raw_candidate = record.get("raw_candidate")
    if not isinstance(raw_candidate, Mapping):
        return False
    debug = raw_candidate.get("discovery_debug")
    if not isinstance(debug, Mapping):
        return False
    if debug.get("candidate_role") != "special_perp_length_affine_linearization":
        return False
    node_id = str(record.get("node_id") or "")
    if "::" not in node_id:
        return False
    state_id, action_text = node_id.split("::", 1)
    tokens = tuple(token for token in action_text.split() if token)
    if not tokens:
        return False
    summary_path = (
        run_dir
        / STATE_DIR_NAME
        / state_id
        / SPECIAL_ACTION_DIR_NAME
        / _safe_action_dir_name(tokens)
        / "summary.json"
    )
    if not summary_path.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(summary, Mapping) and _is_duplicate_special_perp_summary(summary)


def _render_hybrid_proof_state(
    proof: Any,
    *,
    hints: Any,
    output_dir: Path,
    state_id: str,
    construction_dsl: str = "",
) -> dict[str, Any]:
    """Render one already-materialized proof state from visual-hint segments."""

    from newclid.numerical.draw_figure import render_visual_hints_figure

    point_coords: dict[str, list[float]] = {}
    symbols_graph = proof.dep_graph.symbols_graph
    for name, point in symbols_graph.name2node.items():
        numeric = getattr(point, "num", None)
        if numeric is None:
            continue
        try:
            raw_x, raw_y = getattr(numeric, "x", None), getattr(numeric, "y", None)
            if raw_x is None or raw_y is None:
                continue
            x, y = float(raw_x), float(raw_y)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            point_coords[str(name).lower()] = [x, y]

    visible_names = {
        str(name).strip().split("@", 1)[0].lower()
        for name in getattr(hints, "point_coords", {})
    }
    for segment in getattr(hints, "segments", ()):
        if isinstance(segment, (list, tuple)) and len(segment) >= 2:
            visible_names.update(
                str(name).strip().split("@", 1)[0].lower()
                for name in segment[:2]
            )
    if visible_names:
        point_coords = {
            name: coords for name, coords in point_coords.items() if name in visible_names
        }

    markers = _visual_markers_from_dsl(construction_dsl, point_coords)

    image_path = output_dir / "rendered" / f"{state_id}.png"
    result = render_visual_hints_figure(
        point_coords=point_coords,
        visible_segments=getattr(hints, "segments", ()),
        output_path=image_path,
        pixels=512,
        markers=markers,
    )
    _write_json(output_dir / "rendered" / f"{state_id}.json", result)
    return result


def _visual_point_line_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length <= 1e-12:
        return math.inf
    return abs(dx * (start[1] - point[1]) - (start[0] - point[0]) * dy) / length


def _visual_intersection_point_name(
    point_coords: Mapping[str, Iterable[float]],
    first: tuple[str, str],
    second: tuple[str, str],
) -> str | None:
    if first[0] not in point_coords or first[1] not in point_coords:
        return None
    if second[0] not in point_coords or second[1] not in point_coords:
        return None
    a = tuple(float(value) for value in point_coords[first[0]])
    b = tuple(float(value) for value in point_coords[first[1]])
    c = tuple(float(value) for value in point_coords[second[0]])
    d = tuple(float(value) for value in point_coords[second[1]])
    scale = max(
        math.dist(a, b),
        math.dist(c, d),
        1.0,
    )
    candidates = []
    for name, raw_point in point_coords.items():
        if name in first or name in second:
            continue
        point = tuple(float(value) for value in raw_point)
        error = _visual_point_line_distance(point, a, b) + _visual_point_line_distance(point, c, d)
        if error <= scale * 1e-4:
            candidates.append((error, name))
    if not candidates:
        return None
    return min(candidates)[1]


def _visual_markers_from_dsl(
    construction_dsl: str,
    point_coords: Mapping[str, Iterable[float]],
) -> list[dict[str, Any]]:
    """Extract safe black marker hints from common DSL relations.

    Congruence marks are assigned by equality class rather than by clause.
    Thus every segment in one transitive ``cong`` class receives the same
    number of ticks, while different classes receive different tick counts.
    """

    markers: list[dict[str, Any]] = []
    congruence_pairs: list[
        tuple[tuple[str, str], tuple[str, str]]
    ] = []
    congruence_segments: list[tuple[str, str]] = []
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def canonical_segment(first: str, second: str) -> tuple[str, str]:
        return tuple(sorted((first, second)))  # type: ignore[return-value]

    def find(segment: tuple[str, str]) -> tuple[str, str]:
        parent.setdefault(segment, segment)
        root = segment
        while parent[root] != root:
            root = parent[root]
        while parent[segment] != segment:
            next_segment = parent[segment]
            parent[segment] = root
            segment = next_segment
        return root

    def union(first: tuple[str, str], second: tuple[str, str]) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for clause in re.split(r"[;\n]+", construction_dsl):
        tokens = clause.strip().split()
        if len(tokens) < 3 or tokens[0].lower() != "assume":
            continue
        relation = tokens[1].lower()
        raw_args = [str(token).lower() for token in tokens[2:]]
        args = raw_args[: raw_args.index("?")] if "?" in raw_args else raw_args
        if relation == "cong" and len(args) >= 4:
            first = canonical_segment(args[0], args[1])
            second = canonical_segment(args[2], args[3])
            union(first, second)
            congruence_pairs.append((first, second))
            for segment in (first, second):
                if segment not in congruence_segments:
                    congruence_segments.append(segment)
        elif relation == "circle" and len(args) >= 2:
            markers.append(
                {
                    "kind": "circle",
                    "center": args[0],
                    "point": args[1],
                    "through_points": args[1:],
                    "source": "circle",
                }
            )
        elif relation == "cyclic" and len(args) >= 3:
            markers.append(
                {
                    "kind": "circle",
                    "points": args,
                    "source": "cyclic",
                }
            )
        elif relation == "para" and len(args) >= 4:
            markers.extend(
                (
                    {"kind": "parallel", "segment": [args[0], args[1]], "count": 1},
                    {"kind": "parallel", "segment": [args[2], args[3]], "count": 1},
                )
            )
        elif relation == "perp" and len(args) >= 4:
            first = (args[0], args[1])
            second = (args[2], args[3])
            center = _visual_intersection_point_name(point_coords, first, second)
            if center is not None:
                markers.append(
                    {
                        "kind": "right_angle",
                        "center": center,
                        "arms": [args[0], args[2]],
                    }
                )

    equality_counts: dict[tuple[str, str], int] = {}
    next_count = 1
    for segment in congruence_segments:
        root = find(segment)
        if root not in equality_counts:
            equality_counts[root] = next_count
            next_count += 1

    marked_segments: set[tuple[str, str]] = set()
    for first, second in congruence_pairs:
        count = equality_counts[find(first)]
        for segment in (first, second):
            if segment in marked_segments:
                continue
            marked_segments.add(segment)
            markers.append(
                {
                    "kind": "congruence",
                    "segment": list(segment),
                    "count": count,
                }
            )
    return markers


def _final_prove_sample_is_solver_only(sample: Mapping[str, Any]) -> bool:
    """Identify proof A records that came only from solver-side closure."""
    prove_a = sample.get("prove_a") or {}
    if not isinstance(prove_a, Mapping):
        return False
    reason = str(prove_a.get("reason") or "").strip()
    return reason == "Angle3 Affine" or reason.startswith("Angle3Bridge[")


def _final_enforce_compute_sft_dependency_gate(sample: dict[str, Any]) -> bool:
    """Apply the final, defensive compute dependency gate in place."""

    if sample.get("type") != "compute":
        return bool(sample.get("sft_eligible"))
    metrics = sample.get("teaching_depth_metrics")
    metric_status = (
        str(metrics.get("status") or "missing")
        if isinstance(metrics, Mapping)
        else "missing"
    )
    metric_complete = bool(
        isinstance(metrics, Mapping)
        and metric_status == "ok"
        and metrics.get("difficulty_depth") is not None
        and metrics.get("teaching_chain_node_count") is not None
    )
    reasoning_formula = sample.get("reasoning_core_formula")
    reasoning_metadata = (
        reasoning_formula.get("metadata")
        if isinstance(reasoning_formula, Mapping)
        else None
    )
    semantic_steps = (
        reasoning_metadata.get("teaching_semantic_steps")
        if isinstance(reasoning_metadata, Mapping)
        else None
    )
    semantic_outputs = {
        str(step.get("output_goal") or "")
        for step in semantic_steps or ()
        if isinstance(step, Mapping) and str(step.get("output_goal") or "")
    }
    target_goal = str(sample.get("a_goal") or "")
    target_step = next(
        (
            step
            for step in semantic_steps or ()
            if isinstance(step, Mapping)
            and str(step.get("output_goal") or "") == target_goal
        ),
        None,
    )
    decomposable_system_collapsed = bool(
        isinstance(reasoning_formula, Mapping)
        and str(reasoning_formula.get("formula_name") or "")
        == "minimal_equation_system"
        and isinstance(target_step, Mapping)
        and any(
            str(goal) in semantic_outputs
            for goal in target_step.get("semantic_input_goals") or ()
            if str(goal) and str(goal) != target_goal
        )
    )
    # Keep this final defensive pass aligned with the reasoning exporter.  A
    # stale artifact may still say that reasoning is complete even though a
    # trig-valued theorem was relabelled as an angle without the explicit
    # trig->angle representation edge.
    from newclid.data_generation.reasoning_graph import (
        _angle_value_anchor_audit,
        _representation_lift_bridge_audit,
    )

    representation_lift_audit = _representation_lift_bridge_audit(sample)
    representation_lift_without_bridge = bool(
        representation_lift_audit["required"]
        and not representation_lift_audit["complete"]
    )
    angle_anchor_audit = _angle_value_anchor_audit(sample)
    angle_value_anchor_missing = list(angle_anchor_audit["missing"])
    quality = dict(sample.get("reasoning_quality") or {})
    quality["difficulty_metric_status"] = metric_status
    quality["difficulty_metric_complete"] = metric_complete
    quality["decomposable_system_collapsed"] = decomposable_system_collapsed
    quality["representation_lift_without_bridge"] = representation_lift_without_bridge
    quality["representation_lift_bridge_audit"] = representation_lift_audit
    quality["angle_value_anchor_missing"] = angle_value_anchor_missing
    quality["angle_value_anchor_audit"] = angle_anchor_audit
    quality["complete"] = bool(
        quality.get("complete")
        and metric_complete
        and not decomposable_system_collapsed
        and not representation_lift_without_bridge
        and not angle_value_anchor_missing
    )
    sample["reasoning_quality"] = quality
    sample["sft_eligible"] = bool(sample.get("sft_eligible") and quality["complete"])
    teaching_graph = sample.get("teaching_reasoning_graph")
    if isinstance(teaching_graph, dict):
        teaching_graph["reasoning_quality"] = quality
    return bool(sample["sft_eligible"])


def refresh_final_dataset_file(
    final_dataset_path: Path,
    *,
    require_complete_manifest: bool = True,
    reselect_candidates: bool = False,
) -> dict[str, Any]:
    final_dataset_path = final_dataset_path.resolve()
    run_dir = final_dataset_path.parent
    manifest_path = run_dir / "manifest.json"
    if require_complete_manifest and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        status = manifest.get("status")
        if status != "complete":
            return {
                "path": str(final_dataset_path),
                "status": "skipped",
                "reason": f"manifest status is {status!r}",
            }

    payload = json.loads(final_dataset_path.read_text(encoding="utf-8"))
    original_samples = list(payload.get("samples") or ())
    if reselect_candidates:
        # Rebuild only the final A/B selection from the immutable candidate
        # JSONL files.  This is intentionally separate from reasoning-only
        # refresh: it changes the candidate set but does not rerun DDAR or
        # compute closure.
        candidate_rows = _final_candidate_rows_from_run(run_dir)
        selected_compute = list(_select_final_dataset_records(candidate_rows))
        original_samples = [
            sample
            for sample in original_samples
            if not (
                isinstance(sample, Mapping)
                and sample.get("type") == "compute"
            )
        ] + selected_compute
        payload["samples"] = original_samples
        payload["sample_count"] = len(original_samples)
    samples = [
        sample
        for sample in original_samples
        if not (
            isinstance(sample, Mapping)
            and _final_record_is_duplicate_special_perp_action(sample, run_dir=run_dir)
        )
    ]
    filtered_duplicate_special_perp_count = len(original_samples) - len(samples)
    intervention_cache: dict[str, Any] = {}
    compute_indices: list[int] = []
    compute_records: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        if isinstance(sample, Mapping) and sample.get("type") == "compute":
            compute_indices.append(index)
            compute_records.append(
                _final_record_with_mounted_known_from_run(
                    sample,
                    run_dir=run_dir,
                    intervention_cache=intervention_cache,
                )
            )

    # Final selection deliberately keeps one sample per target, but a selected
    # sample's B-goal can itself be a valid non-selected candidate.  Give the
    # teaching-DAG exporter the complete cached candidate context so it can
    # expand that subgoal instead of flattening it into an unexplained leaf.
    explanation_records = [
        _final_record_with_mounted_known_from_run(
            _final_dataset_record(candidate, node_id=node_id),
            run_dir=run_dir,
            intervention_cache=intervention_cache,
        )
        for node_id, candidate in _final_candidate_rows_from_run(run_dir)
    ]
    rewritten_compute = list(
        _rewrite_final_dataset_chains(
            compute_records,
            explanation_records=explanation_records,
        )
    )
    rewritten_by_index = dict(zip(compute_indices, rewritten_compute))
    refreshed_samples = [
        rewritten_by_index.get(index, sample) for index, sample in enumerate(samples)
    ]

    # Rebuild Prove records from the persisted samples as well.  The original
    # proof graph is normally gone by refresh time, so newly generated samples
    # carry their display form and older samples use the reconstructed root
    # proof as a fallback.
    prove_samples_path = run_dir / "prove_samples.jsonl"
    if prove_samples_path.is_file():
        prove_samples: list[dict[str, Any]] = []
        for line in prove_samples_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sample = json.loads(line)
                if isinstance(sample, Mapping):
                    prove_samples.append(dict(sample))
        if prove_samples:
            original_prove_samples = list(prove_samples)
            removed_solver_only = [
                sample
                for sample in original_prove_samples
                if _final_prove_sample_is_solver_only(sample)
            ]
            # Solver-only prove rows are not silently discarded: they must
            # pass through the prove SFT gate and, when incomplete, remain in
            # the rejection sidecar with their delta-ledger reference.
            prove_samples = list(original_prove_samples)
            if removed_solver_only:
                refresh_rejection_path = (
                    run_dir / "prove" / "refresh_filtered_prove_samples.jsonl"
                )
                _write_jsonl(refresh_rejection_path, removed_solver_only)
            proof_for_prove_records = _final_rebuild_root_proof_for_run(
                run_dir,
                prove_samples,
            )
            refreshed_prove = list(
                _final_prove_dataset_records(
                    prove_samples,
                    proof=proof_for_prove_records,
                )
            )
            for sample, record in zip(prove_samples, refreshed_prove):
                sample["display_a_statement"] = record.get("a_goal", "")
                sample["a_goal_rewrite"] = dict(record.get("a_goal_rewrite") or {})
            _write_jsonl(prove_samples_path, prove_samples)
            refreshed_prove_index = 0
            original_prove_index = 0
            refreshed_with_prove: list[dict[str, Any]] = []
            for sample in refreshed_samples:
                if isinstance(sample, Mapping) and sample.get("type") == "prove":
                    source_sample = (
                        original_prove_samples[original_prove_index]
                        if original_prove_index < len(original_prove_samples)
                        else None
                    )
                    original_prove_index += 1
                    if (
                        isinstance(source_sample, Mapping)
                        and _final_prove_sample_is_solver_only(source_sample)
                    ):
                        continue
                    if refreshed_prove_index < len(refreshed_prove):
                        refreshed_with_prove.append(refreshed_prove[refreshed_prove_index])
                        refreshed_prove_index += 1
                    else:
                        refreshed_with_prove.append(sample)
                else:
                    refreshed_with_prove.append(sample)
            refreshed_samples = [
                dict(sample) if isinstance(sample, Mapping) else sample
                for sample in refreshed_with_prove
            ]
            if not prove_samples and removed_solver_only:
                refreshed_samples = [
                    sample
                    for sample in refreshed_samples
                    if not (
                        isinstance(sample, Mapping)
                        and sample.get("type") == "prove"
                    )
                ]
    payload["samples"] = refreshed_samples
    payload["sample_count"] = len(refreshed_samples)
    _write_json(final_dataset_path, payload)
    # The solver trace is the source of truth for the template prose.  Export
    # it here, while the final dataset is refreshed, so future runs receive
    # the same DAG-reasoning fields as historical datasets enriched offline.
    from newclid.data_generation.reasoning_graph import enrich_final_dataset_file

    reasoning_export = enrich_final_dataset_file(
        final_dataset_path,
        rules_path=Path(__file__).resolve().parents[1]
        / "default_configs"
        / "unabridged_rules.txt",
    )
    # A final dataset must not retain a row whose selected teaching proof is
    # incomplete.  This applies equally to compute paths and to structural
    # prove samples: the latter used to bypass the SFT gate entirely.
    enriched_payload = json.loads(final_dataset_path.read_text(encoding="utf-8"))
    for sample in enriched_payload.get("samples") or ():
        if isinstance(sample, dict) and sample.get("type") == "compute":
            _final_enforce_compute_sft_dependency_gate(sample)
    rejected_sft_compute = [
        sample
        for sample in enriched_payload.get("samples") or ()
        if (
            isinstance(sample, Mapping)
            and sample.get("type") == "compute"
            and not bool(sample.get("sft_eligible"))
        )
    ]
    rejected_sft_prove = [
        sample
        for sample in enriched_payload.get("samples") or ()
        if (
            isinstance(sample, Mapping)
            and sample.get("type") == "prove"
            and not bool(sample.get("sft_eligible"))
        )
    ]
    compute_rejection_path = run_dir / "final_dataset_sft_rejections.jsonl"
    prove_rejection_path = run_dir / "final_dataset_sft_prove_rejections.jsonl"
    if rejected_sft_compute:
        compact_rejections = _compact_final_dataset_payload(
            {"samples": rejected_sft_compute},
            run_dir=run_dir,
        ).get("samples") or ()
        _write_jsonl(
            compute_rejection_path,
            compact_rejections,
        )
        enriched_payload["samples"] = [
            sample
            for sample in enriched_payload.get("samples") or ()
            if sample not in rejected_sft_compute
        ]
        enriched_payload["sample_count"] = len(enriched_payload["samples"])
        enriched_payload["sft_filter"] = {
            "mode": "formula_input_coverage_and_prove_delta_v1",
            "rejected_compute_count": len(rejected_sft_compute),
            "rejection_path": str(compute_rejection_path),
        }
    else:
        # A refresh can turn every formerly rejected candidate into a valid
        # SFT row.  Truncate the historical sidecar so downstream reports do
        # not count stale rejections alongside the newly accepted samples.
        _write_jsonl(compute_rejection_path, ())
    if rejected_sft_prove:
        compact_prove_rejections = _compact_final_dataset_payload(
            {"samples": rejected_sft_prove},
            run_dir=run_dir,
        ).get("samples") or ()
        _write_jsonl(
            prove_rejection_path,
            compact_prove_rejections,
        )
    else:
        _write_jsonl(prove_rejection_path, ())
    if rejected_sft_compute or rejected_sft_prove:
        rejected = [*rejected_sft_compute, *rejected_sft_prove]
        enriched_payload["samples"] = [
            sample
            for sample in enriched_payload.get("samples") or ()
            if sample not in rejected
        ]
        enriched_payload["sample_count"] = len(enriched_payload["samples"])
        sft_filter = dict(enriched_payload.get("sft_filter") or {})
        sft_filter.update(
            {
                "mode": "formula_input_coverage_and_prove_delta_v1",
                "rejected_compute_count": len(rejected_sft_compute),
                "rejected_prove_count": len(rejected_sft_prove),
                "prove_rejection_path": str(prove_rejection_path),
            }
        )
        enriched_payload["sft_filter"] = sft_filter
    else:
        enriched_payload["sft_filter"] = {
            "mode": "formula_input_coverage_and_prove_delta_v1",
            "rejected_compute_count": 0,
            "rejected_prove_count": 0,
            "rejection_path": str(compute_rejection_path),
            "prove_rejection_path": str(prove_rejection_path),
        }
    enriched_payload = _compact_final_dataset_payload(
        enriched_payload,
        run_dir=run_dir,
    )
    _write_json(final_dataset_path, enriched_payload)
    _write_final_dataset_markdown(
        final_dataset_path.with_suffix(".md"),
        json.loads(final_dataset_path.read_text(encoding="utf-8")).get("samples") or (),
    )
    return {
        "path": str(final_dataset_path),
        "status": "refreshed",
        "sample_count": len(refreshed_samples),
        "compute_sample_count": len(compute_records),
        "reselected_candidates": bool(reselect_candidates),
        "filtered_duplicate_special_perp_count": filtered_duplicate_special_perp_count,
        "rejected_sft_compute_count": len(rejected_sft_compute),
        "rejected_sft_prove_count": len(rejected_sft_prove),
        "reasoning_export": reasoning_export,
    }


def _final_tokens(statement: str) -> tuple[str, ...]:
    return tuple(part for part in str(statement).split() if part)


def _final_line_other(line: tuple[str, str], point: str) -> str | None:
    if line[0] == point and line[1] != point:
        return line[1]
    if line[1] == point and line[0] != point:
        return line[0]
    return None


def _final_line_intersection(
    line: tuple[str, str],
    other: tuple[str, str],
) -> str | None:
    shared = set(line) & set(other)
    if len(shared) != 1:
        return None
    return next(iter(shared))


def _final_point(proof: Any | None, name: str) -> Point | None:
    if proof is None:
        return None
    point = proof.dep_graph.symbols_graph.name2node.get(str(name))
    return point if isinstance(point, Point) else None


def _final_line_key(
    proof: Any | None,
    line: tuple[str, str],
) -> tuple[str, ...] | None:
    if line[0] == line[1]:
        return None
    if proof is None:
        return tuple(sorted(line))
    left = _final_point(proof, line[0])
    right = _final_point(proof, line[1])
    if left is None or right is None:
        return tuple(sorted(line))
    try:
        index = get_line_relation_index(proof.dep_graph)
        support_names = index.support_names(proof.dep_graph, left, right)
    except Exception:
        support_names = ()
    if len(support_names) >= 2:
        return tuple(sorted(str(name) for name in support_names))
    return tuple(sorted(line))


def _final_lines_equivalent(
    proof: Any | None,
    first: tuple[str, str],
    second: tuple[str, str],
) -> bool:
    first_key = _final_line_key(proof, first)
    second_key = _final_line_key(proof, second)
    return first_key is not None and first_key == second_key


def _final_shared_vertex_angle(
    line: tuple[str, str],
    transversal: tuple[str, str],
) -> tuple[str, str, str] | None:
    vertex = _final_line_intersection(line, transversal)
    if vertex is None:
        return None
    outer = _final_line_other(line, vertex)
    trans = _final_line_other(transversal, vertex)
    if outer is None or trans is None or len({outer, vertex, trans}) < 3:
        return None
    return outer, vertex, trans


def _final_eqangle_to_angle3_via_bridge(
    statement: str,
    *,
    proof: Any | None,
) -> tuple[str | None, dict[str, str]]:
    tokens = _final_tokens(statement)
    if len(tokens) != 9 or tokens[0] != "eqangle":
        return None, {}
    if proof is not None:
        relation = resolve_eqangle_to_angle3_relation(
            proof.dep_graph,
            tokens[1:9],
            materialize_numeric_topology=False,
        )
        if relation is not None:
            predicate_name, angle_args, _why = relation
            return (
                " ".join((predicate_name, *angle_args)),
                {"mode": "eqangle_to_angle3_relation_bridge_readonly"},
            )

    line1 = (tokens[1], tokens[2])
    line2 = (tokens[3], tokens[4])
    line3 = (tokens[5], tokens[6])
    line4 = (tokens[7], tokens[8])

    if _final_lines_equivalent(proof, line3, line4):
        parallel_left = line1
        parallel_right = line2
        left_transversal = line3
        right_transversal = line4
    elif _final_lines_equivalent(proof, line1, line2):
        parallel_left = line3
        parallel_right = line4
        left_transversal = line1
        right_transversal = line2
    else:
        return None, {}

    left_angle = _final_shared_vertex_angle(parallel_left, left_transversal)
    right_angle = _final_shared_vertex_angle(parallel_right, right_transversal)
    if left_angle is None or right_angle is None:
        return None, {}
    return (
        " ".join(("angle3_eq", *left_angle, *right_angle)),
        {"mode": "eqangle_parallel_transversal_to_angle3_eq"},
    )


def _final_prove_a_display(
    statement: str,
    *,
    proof: Any | None = None,
    stored_display: str | None = None,
    stored_rewrite: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return Prove A's display form without changing its proof fact."""

    raw = str(statement or "")
    cached = str(stored_display or "")
    if cached:
        return cached, dict(stored_rewrite or {})

    rewritten, rewrite_debug = _final_eqangle_to_angle3_via_bridge(
        raw,
        proof=proof,
    )
    # Preserve the distinction between equal and supplementary ordinary angles.
    if rewritten is not None and _final_tokens(rewritten)[:1] == ("angle3_eq",):
        return rewritten, {
            "from": raw,
            "to": rewritten,
            "mode": rewrite_debug.get("mode", "eqangle_to_angle3"),
        }
    return raw, dict(stored_rewrite or {})


def _final_minimized_prove_b_goals(
    prove_a: Mapping[str, Any],
    fallback_b_goals: Iterable[str],
    *,
    proof: Any | None = None,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    fallback = tuple(str(goal) for goal in fallback_b_goals if str(goal))
    fallback_set = set(fallback)
    immediate = tuple(
        str(item)
        for item in prove_a.get("immediate_dependencies") or ()
        if str(item)
    )
    if not immediate:
        return fallback, {
            "mode": "fallback_source_b",
            "reason": "missing_immediate_dependencies",
        }

    selected: list[str] = []
    hidden: list[str] = []
    rewrites: list[dict[str, str]] = []
    technical_predicates = {"ncoll", "sameclock"}
    for dependency in immediate:
        tokens = _final_tokens(dependency)
        predicate = tokens[0] if tokens else ""
        if predicate in technical_predicates:
            hidden.append(dependency)
            continue
        rewritten, rewrite_debug = _final_eqangle_to_angle3_via_bridge(
            dependency,
            proof=proof,
        )
        if rewritten is not None:
            selected.append(rewritten)
            rewrites.append(
                {
                    "from": dependency,
                    "to": rewritten,
                    "mode": rewrite_debug.get("mode", "eqangle_to_angle3"),
                }
            )
            continue
        if dependency in fallback_set:
            selected.append(dependency)
        else:
            hidden.append(dependency)

    minimized = _final_unique_chain(selected)
    if not minimized:
        return fallback, {
            "mode": "fallback_source_b",
            "reason": "no_displayable_immediate_dependencies",
            "immediate_dependencies": list(immediate),
            "hidden_dependencies": hidden,
        }
    return minimized, {
        "mode": "immediate_dependencies_minimized",
        "immediate_dependencies": list(immediate),
        "original_source_b": list(fallback),
        "hidden_dependencies": hidden,
        "rewrites": rewrites,
    }


def _compact_prove_delta_ledger(
    transition: ProveTransition | Mapping[str, Any],
    *,
    target_statement: str | None = None,
) -> dict[str, Any]:
    """Persist the small, causal part of a structural intervention.

    ``prove_transitions.jsonl`` remains the complete audit log.  Final SFT
    samples need only the action, its committed facts, the DDAR delta, and
    the direct path to the exported A conclusion.  Keeping this compact
    avoids embedding a second copy of a full solver proof tree per sample.
    """
    payload = transition.to_dict() if isinstance(transition, ProveTransition) else dict(transition)
    actions = []
    for action in payload.get("b_set_tokens") or ():
        text = " ".join(str(item) for item in action if str(item)) if isinstance(action, (list, tuple)) else str(action)
        if text:
            actions.append(text if text.startswith("prove ") else f"prove {text}")

    def compact_fact(item: Any) -> dict[str, Any]:
        row = dict(item) if isinstance(item, Mapping) else {}
        return {
            key: row[key]
            for key in (
                "statement", "reason", "premises", "immediate_dependencies",
                "support_dependencies", "support_equations", "direct_commit_statements",
            )
            if row.get(key) not in (None, (), [], "")
        }

    committed = [compact_fact(item) for item in payload.get("committed") or ()]
    derived = [compact_fact(item) for item in payload.get("derived_a") or ()]
    target = str(target_statement or payload.get("derived_a_statement") or "")
    target_path = [
        item for item in derived
        if str(item.get("statement") or "") == target
    ]
    return {
        "schema_version": "structural_delta_ledger_v1",
        "ledger_id": "structural_delta:"
        + str(payload.get("child_id") or "unknown")
        + ":"
        + hashlib.sha256(
            json.dumps(payload.get("b_set_tokens") or (), ensure_ascii=True).encode("utf-8")
        ).hexdigest()[:16],
        "b_actions": list(dict.fromkeys(actions)),
        "committed_facts": committed,
        "ddar_new_facts": derived,
        "target_proof_path": target_path,
        "parent_state_id": payload.get("parent_id"),
        "child_state_id": payload.get("child_id"),
    }


def _structural_delta_ledger_records(
    transitions: Iterable[ProveTransition],
) -> tuple[dict[str, Any], ...]:
    """Merge all DDAR conclusions caused by the same structural B action."""
    grouped: dict[str, dict[str, Any]] = {}
    for transition in transitions:
        item = _compact_prove_delta_ledger(transition)
        ledger_id = str(item["ledger_id"])
        target = grouped.setdefault(ledger_id, item)
        for field in ("committed_facts", "ddar_new_facts"):
            seen = {
                str(fact.get("statement") or json.dumps(fact, sort_keys=True))
                for fact in target.get(field) or ()
                if isinstance(fact, Mapping)
            }
            for fact in item.get(field) or ():
                key = str(fact.get("statement") or json.dumps(fact, sort_keys=True))
                if key not in seen:
                    seen.add(key)
                    target[field].append(fact)
        target["target_proof_path"] = []
    return tuple(grouped[key] for key in sorted(grouped))


def _final_prove_dataset_records(
    prove_samples: Iterable[dict[str, Any]],
    *,
    proof: Any | None = None,
) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    for index, sample in enumerate(prove_samples, 1):
        prove_a = sample.get("prove_a") or {}
        raw_statement = str(prove_a.get("statement") or "")
        if not raw_statement:
            continue
        statement, a_rewrite = _final_prove_a_display(
            raw_statement,
            proof=proof,
            stored_display=sample.get("display_a_statement"),
            stored_rewrite=sample.get("a_goal_rewrite"),
        )
        fallback_b_goals = []
        for item in sample.get("prove_b_set") or ():
            tokens = item.get("candidate_tokens") if isinstance(item, Mapping) else None
            if tokens:
                fallback_b_goals.append(" ".join(str(token) for token in tokens))
        normalized_b_goals = tuple(
            str(goal)
            for goal in sample.get("normalized_b_goals") or ()
            if str(goal)
        )
        if normalized_b_goals:
            b_goals = normalized_b_goals
            b_rewrite = dict(sample.get("b_goal_rewrite") or {})
            b_rewrite.setdefault("record_source", "precomputed_normalized_b_goals")
        else:
            b_goals, b_rewrite = _final_minimized_prove_b_goals(
                prove_a if isinstance(prove_a, Mapping) else {},
                fallback_b_goals,
                proof=proof,
            )
        chain = " -> ".join((f"{{{', '.join(b_goals)}}}", statement)) if b_goals else statement
        ledger = sample.get("delta_ledger") if isinstance(sample.get("delta_ledger"), Mapping) else {}
        raw_sample = dict(sample)
        raw_sample.pop("delta_ledger", None)
        teaching_trace = sample.get("teaching_proof_trace")
        intermediate_goals = [
            str(item.get("statement") or "")
            for item in (teaching_trace or {}).get("intermediate_steps", ())
            if isinstance(item, Mapping) and item.get("statement")
        ] if isinstance(teaching_trace, Mapping) else []
        teaching_chain = [*list(b_goals), *intermediate_goals, raw_statement]
        records.append(
            {
                "id": f"prove_{index:04d}",
                "node_id": sample.get("child_state_id"),
                "type": "prove",
                "a_goal": statement,
                "b_goals": list(b_goals),
                "route": "prove_to_ddar",
                "chain": [f"{{{', '.join(b_goals)}}}", statement] if b_goals else [statement],
                "chain_display": chain,
                "chain_depth": max(0, len(b_goals)),
                "prove_a": prove_a,
                "a_goal_raw": raw_statement,
                "a_goal_rewrite": a_rewrite,
                "b_goal_rewrite": b_rewrite,
                "delta_ledger_id": ledger.get("ledger_id"),
                "teaching_proof_trace": teaching_trace,
                "teaching_proof_chain": teaching_chain,
                "teaching_proof_chain_display": " -> ".join(
                    _prove_trace_statement_display(item)
                    for item in teaching_chain
                    if str(item)
                ),
                "raw_sample": raw_sample,
            }
        )
    return tuple(records)


def run_hybrid_generation(
    *,
    dsl_path: Path,
    visual_hints_json: Path,
    rules_path: Path,
    output_root: Path = DEFAULT_HYBRID_OUTPUT_ROOT,
    run_id: str | None = None,
    seed: int = 998244353,
    initial_timeout: int = 30,
    round_timeout: int = 30,
    metric_max_attempts: int = 5,
    metric_enabled: bool = True,
    max_depth: int = 2,
    max_nodes: int = 32,
    max_children_per_node: int = 8,
    closure_mode: str = "multi_round",
    closure_max_rounds: int = 16,
    prove_predicates: tuple[str, ...] = (),
    enable_prove_probing: bool = True,
    validate_compute_with_base: bool = False,
    enable_special_perp_actions: bool = True,
    base_root: Path = DEFAULT_BASE_ROOT,
    base_script: Path = DEFAULT_BASE_SCRIPT,
    python_executable: Path | str = Path(sys.executable),
    replay_timeout: int = 30,
    probe_config: dict[str, Any] | None = None,
    allow_partial_ddar: bool = True,
    ddar_recovery_max_rounds: int = 1,
    render: bool = False,
) -> HybridGenerationResult:
    """Generate a prove-state tree and only node-local delta compute candidates."""

    started = time.time()
    run_dir = _prepare_run_dir(output_root, run_id)
    dsl_path = dsl_path.resolve()
    visual_hints_json = visual_hints_json.resolve()
    rules_path = rules_path.resolve()
    # Refuse to begin a generation run when a formal rule can later enter a
    # teaching trace without a registered natural-language explanation.
    from newclid.data_generation.reasoning_graph import validate_rule_catalog

    rule_template_check = validate_rule_catalog(rules_path)
    if not bool(rule_template_check.get("complete")):
        raise RuntimeError(
            "formal DDAR rule template coverage is incomplete: "
            f"missing_titles={rule_template_check.get('missing_rule_ids')}, "
            f"missing_templates={rule_template_check.get('missing_template_rule_ids')}"
        )
    raw_dsl = _strip_dsl_comments(dsl_path.read_text(encoding="utf-8-sig"))
    construction_dsl, original_goal = split_problem_dsl(raw_dsl)

    inputs_dir = run_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    (inputs_dir / "construction.dsl").write_text(construction_dsl, encoding="utf-8")
    filtered_visual_path = inputs_dir / "visual_hints.filtered.json"
    _write_json(filtered_visual_path, _filtered_visual_payload(visual_hints_json))
    # Keep the conservative precompile-time hint set separate from the complete
    # explicit DSL skeleton used for rendering.  The latter may contain metric
    # constant/predicate edges which are safe to draw but should not alter the
    # metric optimizer's coordinate objective.
    from newclid.formulations.problem import ProblemJGEX

    visual_problem = ProblemJGEX.from_text(f"{run_dir.name}\n{construction_dsl}")
    source_hints = canonicalize_visual_hints(
        load_visual_hints(filtered_visual_path),
        visual_problem.points(),
        keep_unknown=False,
    )
    corrected_source_hints = canonicalize_visual_hints(
        load_visual_hints(filtered_visual_path, apply_corrections=True),
        visual_problem.points(),
        keep_unknown=False,
    )
    precompile_hints = augment_visual_hints_from_problem(source_hints, visual_problem)
    render_hints = augment_render_visual_hints_from_problem(
        corrected_source_hints,
        visual_problem,
    )
    hints = precompile_hints
    precompile_visual_path = inputs_dir / "visual_hints.precompile.json"
    _write_json(
        precompile_visual_path,
        {
            "line_instances": [list(segment) for segment in precompile_hints.segments],
            "point_coords": {
                name: list(coords) for name, coords in precompile_hints.point_coords.items()
            },
        },
    )
    effective_visual_path = inputs_dir / "visual_hints.effective.json"
    _write_json(
        effective_visual_path,
        {
            "line_instances": [list(segment) for segment in render_hints.segments],
            "point_coords": {
                name: list(coords) for name, coords in render_hints.point_coords.items()
            },
        },
    )

    manifest_path = run_dir / "manifest.json"
    manifest = {
        "status": "running",
        "stage": "hybrid_prove_tree_with_delta_compute",
        "started_at": started,
        "dsl_path": str(dsl_path),
        "visual_hints_json": str(visual_hints_json),
        "filtered_visual_hints_json": str(filtered_visual_path),
        "precompile_visual_hints_json": str(precompile_visual_path),
        "effective_visual_hints_json": str(effective_visual_path),
        "rules_path": str(rules_path),
        "original_goal": original_goal,
        "metric_max_attempts": metric_max_attempts,
        "metric_enabled": metric_enabled,
        "max_depth": max_depth,
        "max_nodes": max_nodes,
        "max_children_per_node": max_children_per_node,
        "closure_mode": closure_mode,
        "closure_max_rounds": closure_max_rounds,
        "prove_predicates": list(prove_predicates),
        "enable_prove_probing": bool(enable_prove_probing),
        "validate_compute_with_base": validate_compute_with_base,
        "enable_special_perp_actions": enable_special_perp_actions,
        "base_root": str(base_root),
        "base_script": str(base_script),
        "python_executable": str(python_executable),
        "replay_timeout": replay_timeout,
        "allow_partial_ddar": allow_partial_ddar,
        "ddar_recovery_max_rounds": ddar_recovery_max_rounds,
        "render": bool(render),
    }
    _write_json(manifest_path, manifest)
    _set_run_phase(run_dir, "generation")

    nodes: list[HybridStateNode] = []
    transitions: list[ProveTransition] = []
    prove_samples: list[dict[str, Any]] = []
    final_compute_candidates: list[tuple[str, ComputeCandidate]] = []
    seen_fingerprints: dict[str, str] = {}
    stop_reason = "tree_exhausted"
    all_compute_count = 0
    new_compute_count = 0
    suppressed_compute_count = 0
    compute_replay_accepted = 0
    compute_replay_rejected = 0
    compute_replay_errors = 0
    b_set_exploration_errors: list[dict[str, Any]] = []
    # Discovered once from the root and inherited by every proof child.  This
    # freezes base-direct eligibility against later state-specific closures.
    root_base_direct_certificates: tuple[dict[str, Any], ...] = ()

    def render_before_ddar(proof: Any, output_dir: Path) -> None:
        _set_run_phase(run_dir, "rendering")
        try:
            _render_hybrid_proof_state(
                proof,
                hints=render_hints,
                output_dir=output_dir,
                state_id="materialized",
                construction_dsl=construction_dsl,
            )
        finally:
            _set_run_phase(run_dir, "generation")

    root_materialized = _materialize_state(
        construction_dsl=construction_dsl,
        hints=hints,
        rules_path=rules_path,
        state_dir=run_dir / STATE_DIR_NAME / ROOT_NODE_ID,
        prove_action_log=(),
        seed=seed,
        initial_timeout=initial_timeout,
        round_timeout=round_timeout,
        metric_max_attempts=metric_max_attempts,
        metric_enabled=metric_enabled,
        probe_config=probe_config,
        allow_partial_ddar=allow_partial_ddar,
        ddar_recovery_max_rounds=ddar_recovery_max_rounds,
        pre_ddar_render=(
            (lambda proof: render_before_ddar(
                proof,
                run_dir / STATE_DIR_NAME / ROOT_NODE_ID,
            ))
            if render
            else None
        ),
    )
    candidate_universe = (
        tuple(
            sorted(
                (
                    tokens
                    for tokens in enumerate_generation_candidates(
                        root_materialized.solver.proof.dep_graph
                    )
                    if not prove_predicates or tokens[0] in set(prove_predicates)
                ),
                key=_probe_candidate_priority_key,
            )
        )
        if enable_prove_probing
        else ()
    )
    _write_jsonl(
        inputs_dir / "prove_candidate_universe.jsonl",
        ({"tokens": list(tokens)} for tokens in candidate_universe),
    )

    def process_node(
        *,
        materialized: _MaterializedState,
        parent_id: str | None,
        depth: int,
        action_log: Iterable[Any],
        incoming_transition: ProveTransition | None,
        parent_snapshot: FormulaSnapshot | None,
        inherited_compute_keys: frozenset[str],
    ) -> None:
        nonlocal stop_reason
        nonlocal all_compute_count, new_compute_count, suppressed_compute_count
        nonlocal compute_replay_accepted, compute_replay_rejected, compute_replay_errors
        nonlocal b_set_exploration_errors
        nonlocal final_compute_candidates
        nonlocal root_base_direct_certificates
        if len(nodes) >= max_nodes:
            stop_reason = "max_nodes"
            return

        action_log = _normalize_action_log(action_log)
        node_id = _node_id(action_log)
        node_dir = run_dir / STATE_DIR_NAME / node_id
        proof = materialized.solver.proof
        fingerprint = proof_state_fingerprint(proof).digest
        seen_fingerprints.setdefault(fingerprint, node_id)

        # A timed-out or otherwise uncertified DDAR state is useful for
        # diagnosing difficult problems, but it is not a sound source of
        # training targets.  In particular, do not construct a ComputeState
        # here: doing so used to freeze a partial geometric closure into a long
        # algebraic chain before a later recovery pass found shorter facts.
        if materialized.state_semantics != "full_ddar_fixpoint":
            snapshot = FormulaSnapshot(
                length_formula_ids=(),
                angle3_formula_ids=(),
                cross_formula_ids=(),
                relative_fact_ids=(),
            )
            delta = diff_formula_snapshots(parent_snapshot, snapshot)
            compute_skip_reason = "ddar_fixed_point_not_verified"
            _write_json(
                node_dir / "compute" / "formula_snapshot.json",
                snapshot.to_dict(),
            )
            _write_json(node_dir / "compute" / "formula_delta.json", delta.to_dict())
            _write_jsonl(node_dir / "compute" / "candidates_all.jsonl", ())
            _write_jsonl(node_dir / "compute" / "candidates_new.jsonl", ())
            _write_jsonl(node_dir / "compute" / "candidates_suppressed.jsonl", ())
            _write_json(
                node_dir / "proof_state.json",
                {
                    "node_id": node_id,
                    "parent_id": parent_id,
                    "depth": depth,
                    "prove_action_log": action_log,
                    "proof_fingerprint": fingerprint,
                    "state_semantics": materialized.state_semantics,
                    "initial_ddar_timed_out": materialized.initial_ddar_timed_out,
                    "ddar_timeout_count": materialized.ddar_timeout_count,
                    "compute_skip_reason": compute_skip_reason,
                },
            )
            node = HybridStateNode(
                node_id=node_id,
                parent_id=parent_id,
                depth=depth,
                prove_action_log=action_log,
                proof_fingerprint=fingerprint,
                state_semantics=materialized.state_semantics,
                initial_ddar_timed_out=materialized.initial_ddar_timed_out,
                ddar_timeout_count=materialized.ddar_timeout_count,
                incoming_transition=incoming_transition,
                formula_snapshot=snapshot,
                formula_delta=delta,
                inherited_compute_candidate_keys=tuple(sorted(inherited_compute_keys)),
                new_compute_candidate_keys=(),
                prove_candidate_count=0,
                proved_action_count=0,
                compute_candidate_count_all=0,
                compute_candidate_count_new=0,
                compute_skip_reason=compute_skip_reason,
            )
            nodes.append(node)
            _write_json(node_dir / "node.json", node.to_dict())
            return

        compute_state = build_compute_discovery_state(proof)
        probe_equation_context = ProbeEquationContext.from_compute_state(
            proof,
            compute_state,
        )
        snapshot = build_formula_snapshot(compute_state)
        delta = diff_formula_snapshots(parent_snapshot, snapshot)
        _write_json(node_dir / "compute" / "formula_snapshot.json", snapshot.to_dict())
        if probe_equation_context is not None:
            _write_json(
                node_dir / "prove" / "probe_equation_context_summary.json",
                probe_equation_context.debug,
            )
        _write_json(node_dir / "compute" / "formula_delta.json", delta.to_dict())
        _write_json(
            node_dir / "proof_state.json",
            {
                "node_id": node_id,
                "parent_id": parent_id,
                "depth": depth,
                "prove_action_log": action_log,
                "proof_fingerprint": fingerprint,
                "state_semantics": materialized.state_semantics,
                "initial_ddar_timed_out": materialized.initial_ddar_timed_out,
                "ddar_timeout_count": materialized.ddar_timeout_count,
            },
        )

        all_candidates: tuple[Any, ...] = ()
        new_candidates: tuple[Any, ...] = ()
        suppressed: tuple[dict[str, Any], ...] = ()
        new_keys: tuple[str, ...] = ()
        compute_skip_reason = None
        intervention_cache: Any | None = None

        def get_intervention() -> Any:
            nonlocal intervention_cache
            nonlocal root_base_direct_certificates
            if intervention_cache is None:
                intervention_cache = _discover_from_state(
                    compute_state,
                    construction_dsl=construction_dsl,
                    visual_hints_json=str(effective_visual_path),
                    source_problem=str(dsl_path),
                    closure_mode=closure_mode,
                    closure_max_rounds=closure_max_rounds,
                    inherited_base_direct_certificates=root_base_direct_certificates,
                )
                if not action_log and not root_base_direct_certificates:
                    root_base_direct_certificates = tuple(
                        dict(item)
                        for item in (
                            _mapping_or_attr(
                                intervention_cache, "base_direct_certificates", ()
                            )
                            or ()
                        )
                        if isinstance(item, Mapping)
                    )
                compute_dir = node_dir / "compute"
                _write_json(
                    compute_dir / "intervention.json",
                    _compact_intervention_payload(
                        intervention_cache,
                        catalog_path=compute_dir / COMPUTE_EVIDENCE_CATALOG_NAME,
                        catalog_hint=COMPUTE_EVIDENCE_CATALOG_NAME,
                    ),
                )
            return intervention_cache

        if delta.empty:
            compute_skip_reason = "no_new_formula"
        else:
            intervention = get_intervention()
            mounted_known_symbols, mounted_known_goals = _baseline_known_from_intervention(
                intervention
            )
            structural_candidates = _structural_compute_candidates_from_intervention(
                intervention=intervention,
                delta_formula_ids=delta.added_formula_ids,
                construction_dsl=construction_dsl,
                visual_hints_json=str(effective_visual_path),
                source_problem=str(dsl_path),
                structural_action_log=action_log,
            )
            all_candidates = tuple(
                {
                    candidate.candidate_id: candidate
                    for candidate in (*tuple(intervention.candidates), *structural_candidates)
                }[key]
                for key in sorted(
                    {
                        candidate.candidate_id
                        for candidate in (*tuple(intervention.candidates), *structural_candidates)
                    }
                )
            )
            all_candidates = tuple(
                _candidate_with_complete_event_certificate(
                candidate,
                intervention=intervention,
                )
                for candidate in all_candidates
            )
            all_candidates = tuple(
                _candidate_with_base_direct_certificates(
                    candidate,
                    intervention=intervention,
                )
                for candidate in all_candidates
            )
            all_candidates = tuple(
                _candidate_with_mounted_known(
                    candidate,
                    mounted_known_symbols=mounted_known_symbols,
                    mounted_known_goals=mounted_known_goals,
                )
                for candidate in all_candidates
            )
            new_candidates, suppressed, new_keys = filter_delta_compute_candidates(
                all_candidates,
                delta_formula_ids=delta.added_formula_ids,
                inherited_candidate_keys=inherited_compute_keys,
                origin_state_id=node_id,
                structural_action_log=action_log,
            )
        compute_dir = node_dir / "compute"
        catalog_path = compute_dir / COMPUTE_EVIDENCE_CATALOG_NAME
        all_candidate_rows = _compact_candidate_rows_for_persistence(
            all_candidates,
            catalog_path=catalog_path,
            catalog_hint=COMPUTE_EVIDENCE_CATALOG_NAME,
        )
        new_candidate_ids = {candidate.candidate_id for candidate in new_candidates}
        new_candidate_rows = [
            row for row in all_candidate_rows
            if str(row.get("candidate_id") or "") in new_candidate_ids
        ]
        _write_jsonl(compute_dir / "candidates_all.jsonl", all_candidate_rows)
        _write_jsonl(compute_dir / "candidates_new.jsonl", new_candidate_rows)
        _write_jsonl(
            compute_dir / "candidates_suppressed.jsonl",
            _compact_suppressed_candidate_rows(
                suppressed,
                catalog_path=catalog_path,
                catalog_hint=COMPUTE_EVIDENCE_CATALOG_NAME,
            ),
        )
        if validate_compute_with_base:
            prefix_goals = tuple(
                _action_tokens_text(action) for action in _flatten_action_log(action_log)
            )
            replay_rows: list[dict[str, Any]] = []
            for index, candidate in enumerate(new_candidates, 1):
                try:
                    replay = validate_compute_candidate(
                        candidate,
                        output_dir=node_dir
                        / "compute"
                        / "replay"
                        / f"{index:04d}_{candidate.candidate_id}",
                        base_root=base_root,
                        base_script=base_script,
                        rules_path=rules_path,
                        python_executable=python_executable,
                        timeout=replay_timeout,
                        prefix_goals=prefix_goals,
                    )
                    replay_rows.append(replay.to_dict())
                    if replay.accepted:
                        compute_replay_accepted += 1
                    else:
                        compute_replay_rejected += 1
                except Exception as exc:
                    compute_replay_errors += 1
                    replay_rows.append(
                        {
                            "candidate_id": candidate.candidate_id,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
            _write_jsonl(
                node_dir / "compute" / "replay_results.jsonl",
                replay_rows,
            )
        all_compute_count += len(all_candidates)
        new_compute_count += len(new_candidates)
        suppressed_compute_count += len(suppressed)
        final_compute_candidates.extend((node_id, candidate) for candidate in new_candidates)

        action_log_set = set(_flatten_action_log(action_log))
        probe_results: list[CandidateProbeResult] = []
        probe_rows: list[dict[str, Any]] = []
        probe_results_path = node_dir / "prove" / "probe_results.jsonl"
        _write_jsonl(probe_results_path, ())
        segment_index = _SegmentCongruenceIndex(proof)
        angle_index = _AngleAliasIndex(proof)
        perp_index = _PerpLineIndex(proof)
        seen_eqratio_keys: set[tuple[Any, ...]] = set()
        seen_angle_keys: set[tuple[Any, ...]] = set()
        seen_perp_keys: set[tuple[Any, ...]] = set()
        for candidate_tokens in candidate_universe:
            candidate_tuple = tuple(candidate_tokens)
            if candidate_tuple in action_log_set:
                continue
            statement = _statement_for_tokens(proof, candidate_tuple)
            statement_text = statement.to_str() if statement is not None else None
            if statement is not None and statement in proof.dep_graph.hyper_graph:
                probe_result = _duplicate_probe_result(
                    tokens=candidate_tuple,
                    fingerprint=fingerprint,
                    statement_text=statement_text,
                )
                probe_results.append(probe_result)
                if candidate_tuple and candidate_tuple[0] == "cong" and len(candidate_tuple) == 5:
                    segment_index.add_cong(*candidate_tuple[1:5])
                elif candidate_tuple and candidate_tuple[0] == "angle3_eq" and len(candidate_tuple) == 7:
                    angle_index.add_angle_eq(*candidate_tuple[1:7])
                elif candidate_tuple and candidate_tuple[0] == "perp" and len(candidate_tuple) == 5:
                    perp_index.add_perp(*candidate_tuple[1:5])
                row = probe_result.to_dict()
                probe_rows.append(row)
                _append_jsonl(probe_results_path, row)
                continue
            redundant_result = _redundant_probe_result(
                tokens=candidate_tuple,
                fingerprint=fingerprint,
                segment_index=segment_index,
                angle_index=angle_index,
                perp_index=perp_index,
                seen_eqratio_keys=seen_eqratio_keys,
                seen_angle_keys=seen_angle_keys,
                seen_perp_keys=seen_perp_keys,
            )
            if redundant_result is not None:
                row = redundant_result.to_dict()
                probe_results.append(redundant_result)
                if redundant_result.status in {CandidateStatus.PROVED, CandidateStatus.DUPLICATE}:
                    if candidate_tuple and candidate_tuple[0] == "cong" and len(candidate_tuple) == 5:
                        segment_index.add_cong(*candidate_tuple[1:5])
                    elif candidate_tuple and candidate_tuple[0] == "angle3_eq" and len(candidate_tuple) == 7:
                        angle_index.add_angle_eq(*candidate_tuple[1:7])
                    elif candidate_tuple and candidate_tuple[0] == "perp" and len(candidate_tuple) == 5:
                        perp_index.add_perp(*candidate_tuple[1:5])
                probe_rows.append(row)
                _append_jsonl(probe_results_path, row)
                continue
            try:
                probe_result = probe_candidate(
                    proof,
                    candidate_tuple,
                    config=probe_config,
                    require_numerical_check=True,
                    equation_context=probe_equation_context,
                )
                probe_results.append(probe_result)
                if probe_result.status in {CandidateStatus.PROVED, CandidateStatus.DUPLICATE}:
                    if candidate_tuple and candidate_tuple[0] == "cong" and len(candidate_tuple) == 5:
                        segment_index.add_cong(*candidate_tuple[1:5])
                    elif candidate_tuple and candidate_tuple[0] == "angle3_eq" and len(candidate_tuple) == 7:
                        angle_index.add_angle_eq(*candidate_tuple[1:7])
                    elif candidate_tuple and candidate_tuple[0] == "perp" and len(candidate_tuple) == 5:
                        perp_index.add_perp(*candidate_tuple[1:5])
                row = probe_result.to_dict()
                probe_rows.append(row)
                _append_jsonl(probe_results_path, row)
            except Exception as exc:
                row = {
                    "candidate_tokens": list(candidate_tokens),
                    "status": "probe_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                probe_rows.append(row)
                _append_jsonl(probe_results_path, row)

        special_perp_rows: list[dict[str, Any]] = []
        if enable_special_perp_actions:
            for probe_result in probe_results:
                tokens = tuple(probe_result.candidate_tokens)
                if not tokens or tokens[0] != "perp":
                    continue
                if probe_result.status not in {
                    CandidateStatus.PROVED,
                    CandidateStatus.DUPLICATE,
                }:
                    continue
                action_dir = (
                    node_dir
                    / SPECIAL_ACTION_DIR_NAME
                    / _safe_action_dir_name(tokens)
                )
                action_dir.mkdir(parents=True, exist_ok=True)
                statement = Statement.from_tokens(tokens, proof.dep_graph)
                if statement is None:
                    row = {
                        "tokens": list(tokens),
                        "status": "parse_failed",
                    }
                    special_perp_rows.append(row)
                    _write_json(action_dir / "summary.json", row)
                    continue
                formula_rows = _formula_rows_depending_on_statement(
                    compute_state,
                    statement.to_str(),
                )
                formula_ids = tuple(row["formula_id"] for row in formula_rows)
                skip_duplicate_formula_action = (
                    probe_result.status == CandidateStatus.DUPLICATE
                )
                if formula_ids and not skip_duplicate_formula_action:
                    intervention = get_intervention()
                    special_new, special_suppressed, special_keys = (
                        filter_delta_compute_candidates(
                            tuple(intervention.candidates),
                            delta_formula_ids=formula_ids,
                            inherited_candidate_keys=inherited_compute_keys,
                            origin_state_id=f"{node_id}::{' '.join(tokens)}",
                            structural_action_log=(*action_log, (tokens,)),
                        )
                    )
                    linearization_new = _special_linearization_candidates(
                        intervention=intervention,
                        formula_ids=formula_ids,
                        construction_dsl=construction_dsl,
                        visual_hints_json=str(effective_visual_path),
                        source_problem=str(dsl_path),
                        action_tokens=tokens,
                        formula_symbol_names=(
                            symbol
                            for row in formula_rows
                            for symbol in row.get("symbols", ())
                        ),
                    )
                    if linearization_new:
                        by_id = {
                            candidate.candidate_id: candidate
                            for candidate in (*special_new, *linearization_new)
                        }
                        special_new = tuple(
                            by_id[key] for key in sorted(by_id)
                        )
                        special_keys = tuple(
                            sorted(
                                {
                                    *special_keys,
                                    *(
                                        compute_candidate_key(candidate)
                                        for candidate in linearization_new
                                    ),
                                }
                            )
                        )
                    mounted_known_symbols, mounted_known_goals = (
                        _baseline_known_from_intervention(intervention)
                    )
                    special_new = tuple(
                        _candidate_with_mounted_known(
                            candidate,
                            mounted_known_symbols=mounted_known_symbols,
                            mounted_known_goals=mounted_known_goals,
                        )
                        for candidate in special_new
                    )
                    final_compute_candidates.extend(
                        (f"{node_id}::{' '.join(tokens)}", candidate)
                        for candidate in special_new
                    )
                else:
                    special_new = ()
                    special_suppressed = ()
                    special_keys = ()
                _write_jsonl(action_dir / "delta_formulas.jsonl", formula_rows)
                _write_jsonl(
                    action_dir / "candidates_new.jsonl",
                    (candidate.to_dict() for candidate in special_new),
                )
                _write_jsonl(
                    action_dir / "candidates_suppressed.jsonl",
                    special_suppressed,
                )
                row = {
                    "tokens": list(tokens),
                    "statement": statement.to_str(),
                    "probe_status": probe_result.status.value,
                    "formula_delta_count": len(formula_ids),
                    "formula_delta_ids": list(formula_ids),
                    "compute_candidate_count_new": len(special_new),
                    "suppressed_compute_candidate_count": len(special_suppressed),
                    "new_compute_candidate_keys": list(special_keys),
                    "note": (
                        "perp already existed in this materialized state; "
                        "formula action was skipped"
                        if probe_result.status == CandidateStatus.DUPLICATE
                        else "perp proved by candidate probe and treated as a formula action"
                    ),
                }
                if skip_duplicate_formula_action:
                    row["skipped_reason"] = "duplicate_existing_fact_no_formula_action"
                special_perp_rows.append(row)
                _write_json(action_dir / "summary.json", row)
        _write_jsonl(node_dir / "special_perp_actions.jsonl", special_perp_rows)

        proved_results_all = [
            result for result in probe_results if result.status == CandidateStatus.PROVED
        ]
        known_duplicate_results = [
            result
            for result in probe_results
            if result.status == CandidateStatus.DUPLICATE
            and _probe_result_statement_text(proof, result)
        ]
        known_b_closure_recovery: dict[str, Any] | None = None
        # Legacy recovery diagnostics: partial states return above before any
        # candidate probing, so this branch can no longer append candidates to
        # a final dataset.  It remains guarded for backward-compatible logs.
        if (
            not action_log
            and materialized.initial_ddar_timed_out
            and materialized.state_semantics != "full_ddar_fixpoint"
            and known_duplicate_results
        ):
            facts_before_recovery = set(proof.dep_graph.hyper_graph)
            recovery_dir = run_dir / "diagnostics" / "known_b_closure" / node_id
            recovery_dir.mkdir(parents=True, exist_ok=True)
            try:
                proof.matcher.update()
                recovery_infos = DDARN().run(
                    proof,
                    materialized.solver.rules,
                    timeout=round_timeout,
                    goal_check_mode="none",
                )
                facts_after_recovery = set(proof.dep_graph.hyper_graph)
                _write_dependency_trace(
                    recovery_dir / "ddar_new_dependencies.jsonl",
                    proof,
                    phase="known_b_partial_root_closure_continuation",
                    action_group_index=None,
                    statements=facts_after_recovery - facts_before_recovery,
                )
                recovery_compute_state = build_compute_discovery_state(proof)
                recovery_snapshot = build_formula_snapshot(recovery_compute_state)
                recovery_delta = diff_formula_snapshots(snapshot, recovery_snapshot)
                recovery_all: tuple[Any, ...] = ()
                recovery_new: tuple[Any, ...] = ()
                recovery_suppressed: tuple[dict[str, Any], ...] = ()
                recovery_keys: tuple[str, ...] = ()
                if not recovery_delta.empty:
                    recovery_intervention = _discover_from_state(
                        recovery_compute_state,
                        construction_dsl=construction_dsl,
                        visual_hints_json=str(effective_visual_path),
                        source_problem=str(dsl_path),
                        closure_mode=closure_mode,
                        closure_max_rounds=closure_max_rounds,
                        inherited_base_direct_certificates=root_base_direct_certificates,
                    )
                    recovery_structural = _structural_compute_candidates_from_intervention(
                        intervention=recovery_intervention,
                        delta_formula_ids=recovery_delta.added_formula_ids,
                        construction_dsl=construction_dsl,
                        visual_hints_json=str(effective_visual_path),
                        source_problem=str(dsl_path),
                        structural_action_log=(),
                    )
                    recovery_all = tuple(
                        {
                            candidate.candidate_id: candidate
                            for candidate in (
                                *tuple(recovery_intervention.candidates),
                                *recovery_structural,
                            )
                        }[key]
                        for key in sorted(
                            {
                                candidate.candidate_id
                                for candidate in (
                                    *tuple(recovery_intervention.candidates),
                                    *recovery_structural,
                                )
                            }
                        )
                    )
                    mounted_symbols, mounted_goals = _baseline_known_from_intervention(
                        recovery_intervention
                    )
                    recovery_all = tuple(
                        _candidate_with_mounted_known(
                            candidate,
                            mounted_known_symbols=mounted_symbols,
                            mounted_known_goals=mounted_goals,
                        )
                        for candidate in recovery_all
                    )
                    recovery_new, recovery_suppressed, recovery_keys = (
                        filter_delta_compute_candidates(
                            recovery_all,
                            delta_formula_ids=recovery_delta.added_formula_ids,
                            inherited_candidate_keys=frozenset(
                                (*inherited_compute_keys, *new_keys)
                            ),
                            origin_state_id=f"{node_id}::root_closure_continuation",
                            structural_action_log=(),
                        )
                    )
                    recovery_new = tuple(
                        replace(
                            candidate,
                            discovery_debug={
                                **dict(candidate.discovery_debug),
                                "closure_recovery": "known_b_partial_root_closure_continuation",
                            },
                        )
                        for candidate in recovery_new
                    )
                    all_compute_count += len(recovery_all)
                    new_compute_count += len(recovery_new)
                    suppressed_compute_count += len(recovery_suppressed)
                    final_compute_candidates.extend(
                        (f"{node_id}::root_closure_continuation", candidate)
                        for candidate in recovery_new
                    )
                known_b_closure_recovery = {
                    "status": "complete",
                    "reason": "initial_ddar_timed_out_with_already_materialized_b",
                    "duplicate_b_count": len(known_duplicate_results),
                    "duplicate_b_statements": sorted(
                        statement
                        for statement in (
                            _probe_result_statement_text(proof, result)
                            for result in known_duplicate_results
                        )
                        if statement
                    ),
                    "ddar_infos": dict(recovery_infos),
                    "new_fact_count": len(facts_after_recovery - facts_before_recovery),
                    "formula_delta": recovery_delta.to_dict(),
                    "compute_candidate_count_all": len(recovery_all),
                    "compute_candidate_count_new": len(recovery_new),
                    "suppressed_compute_candidate_count": len(recovery_suppressed),
                }
                _write_jsonl(
                    recovery_dir / "candidates_new.jsonl",
                    (candidate.to_dict() for candidate in recovery_new),
                )
                _write_jsonl(
                    recovery_dir / "candidates_suppressed.jsonl",
                    recovery_suppressed,
                )
            except Exception as exc:
                known_b_closure_recovery = {
                    "status": "error",
                    "reason": "initial_ddar_timed_out_with_already_materialized_b",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            _write_json(
                recovery_dir / "summary.json",
                known_b_closure_recovery,
            )
        formula_action_perp_results = [
            result
            for result in probe_results
            if result.status == CandidateStatus.PROVED
            and tuple(result.candidate_tokens)[:1] == ("perp",)
        ]
        # Explore only structural actions that are actually requested by a
        # compute candidate at this node.  Feeding every semantically true
        # angle alias into one batch both obscures the causal B boundary and
        # lets unrelated aliases jointly create a DDAR conclusion.
        requested_structural_actions: set[tuple[str, ...]] = set()
        for candidate in (*all_candidates, *new_candidates):
            for action in _final_structural_prefix(candidate):
                tokens = tuple(str(item) for item in action.split())
                if tokens[:1] == ("prove",):
                    tokens = tokens[1:]
                if tokens:
                    requested_structural_actions.add(tokens)
        proved_results_for_b_set = [
            result
            for result in proved_results_all
            if tuple(result.candidate_tokens) in requested_structural_actions
        ]
        if not proved_results_for_b_set:
            # Retain broad discovery only when no compute candidate supplied
            # a structural dependency.  This is diagnostic exploration, not
            # the normal teaching-data path.
            proved_results_for_b_set = proved_results_all
        result_by_statement = {
            statement_text: result
            for result in proved_results_all
            for statement_text in (_probe_result_statement_text(proof, result),)
            if statement_text
        }

        transition_specs: list[dict[str, Any]] = []
        if enable_special_perp_actions:
            for result in formula_action_perp_results:
                tokens = tuple(result.candidate_tokens)
                if tokens and tokens[0] == "perp":
                    statement_text = _probe_result_statement_text(proof, result) or _action_tokens_text(tokens)
                    transition_specs.append(
                        {
                            "kind": "special_perp_state",
                            "action_group": (tokens,),
                            "derived_a": None,
                            "derived_a_statement": None,
                            "source_b": (statement_text,),
                            "priority": "special_perp",
                        }
                    )
        _write_jsonl(
            node_dir / "prove" / "transition_specs_priority.jsonl",
            transition_specs,
        )

        b_set_exploration_row: dict[str, Any] = {
            "status": "skipped",
            "reason": "no_proved_b",
        }
        if proved_results_for_b_set:
            exploration_group = _action_group_key(
                result.candidate_tokens for result in proved_results_for_b_set
            )
            exploration_dir = (
                node_dir
                / "prove"
                / "b_set_exploration"
                / _safe_name(hashlib.sha256(
                    json.dumps(exploration_group, ensure_ascii=True).encode("utf-8")
                ).hexdigest()[:16])
            )
            exploration_diagnostics_dir = (
                run_dir
                / "diagnostics"
                / "b_set"
                / _safe_name(hashlib.sha256(
                    json.dumps(exploration_group, ensure_ascii=True).encode("utf-8")
                ).hexdigest()[:16])
            )
            _write_json(
                node_dir / "prove" / "b_set_exploration_plan.json",
                {
                    "status": "planned",
                    "action_group": exploration_group,
                    "proved_b_count": len(proved_results_for_b_set),
                    "requested_structural_actions": [
                        list(action)
                        for action in sorted(requested_structural_actions)
                    ],
                    "round_timeout": round_timeout,
                    "initial_timeout": initial_timeout,
                    "allow_partial_ddar": allow_partial_ddar,
                    "exploration_dir": str(exploration_dir),
                    "diagnostics_dir": str(exploration_diagnostics_dir),
                    "note": (
                        "All proved B candidates are used for copy-state DDAR "
                        "exploration; max_children_per_node only limits final "
                        "child transitions."
                    ),
                },
            )
            try:
                exploration = _explore_b_set_on_copy(
                    construction_dsl=construction_dsl,
                    hints=hints,
                    rules_path=rules_path,
                    state_dir=exploration_dir,
                    parent_action_log=action_log,
                    action_group=exploration_group,
                    seed=seed,
                    initial_timeout=initial_timeout,
                    round_timeout=round_timeout,
                    metric_max_attempts=metric_max_attempts,
                    metric_enabled=metric_enabled,
                    probe_config=probe_config,
                    allow_partial_ddar=allow_partial_ddar,
                    ddar_recovery_max_rounds=ddar_recovery_max_rounds,
                    diagnostics_dir=exploration_diagnostics_dir,
                )
                b_set_exploration_row = {
                    "status": "complete",
                    "action_group": exploration.action_group,
                    "committed_count": len(exploration.committed),
                    "derived_a_count": len(exploration.derived_a),
                    "exploration_dir": str(exploration_dir),
                    "diagnostics_dir": str(exploration_diagnostics_dir),
                    "state_semantics": exploration.materialized.state_semantics,
                    "initial_ddar_timed_out": exploration.materialized.initial_ddar_timed_out,
                    "ddar_timeout_count": exploration.materialized.ddar_timeout_count,
                    "partial_ddar_state": exploration.materialized.state_semantics
                    == "partial_ddar_state",
                    "ddar_runs": exploration.materialized.ddar_runs,
                }
                for derived in exploration.derived_a:
                    source_group = _source_action_group_for_derived_a(
                        proof=proof,
                        derived=derived,
                        result_by_statement=result_by_statement,
                    )
                    if not source_group:
                        continue
                    transition_specs.append(
                        {
                            "kind": "derived_a",
                            "action_group": source_group,
                            "derived_a": derived,
                            "derived_a_statement": str(derived.get("statement") or ""),
                            "source_b": tuple(str(item) for item in derived.get("source_b") or ()),
                        }
                    )
            except Exception as exc:
                b_set_exploration_row = {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "action_group": exploration_group,
                    "exploration_dir": str(exploration_dir),
                    "diagnostics_dir": str(exploration_diagnostics_dir),
                }
                b_set_exploration_errors.append(dict(b_set_exploration_row))

        dedup_transition_specs: list[dict[str, Any]] = []
        seen_specs: set[tuple[Any, ...]] = set()
        for spec in transition_specs:
            key = (
                spec.get("kind"),
                _action_group_key(spec.get("action_group") or ()),
                spec.get("derived_a_statement") or "",
            )
            if key in seen_specs:
                continue
            seen_specs.add(key)
            dedup_transition_specs.append(spec)
        if max_children_per_node >= 0:
            dedup_transition_specs = dedup_transition_specs[:max_children_per_node]
        _write_json(node_dir / "prove" / "b_set_exploration_summary.json", b_set_exploration_row)
        _write_jsonl(node_dir / "prove" / "transition_specs.jsonl", dedup_transition_specs)

        node = HybridStateNode(
            node_id=node_id,
            parent_id=parent_id,
            depth=depth,
            prove_action_log=action_log,
            proof_fingerprint=fingerprint,
            state_semantics=materialized.state_semantics,
            initial_ddar_timed_out=materialized.initial_ddar_timed_out,
            ddar_timeout_count=materialized.ddar_timeout_count,
            incoming_transition=incoming_transition,
            formula_snapshot=snapshot,
            formula_delta=delta,
            inherited_compute_candidate_keys=tuple(sorted(inherited_compute_keys)),
            new_compute_candidate_keys=new_keys,
            prove_candidate_count=len(probe_rows),
            proved_action_count=len(proved_results_all),
            compute_candidate_count_all=len(all_candidates),
            compute_candidate_count_new=len(new_candidates),
            compute_skip_reason=compute_skip_reason,
        )
        nodes.append(node)
        _write_json(node_dir / "node.json", node.to_dict())

        if depth >= max_depth or len(nodes) >= max_nodes:
            if len(nodes) >= max_nodes:
                stop_reason = "max_nodes"
            return

        child_inherited_keys = frozenset((*inherited_compute_keys, *new_keys))
        child_cache: dict[
            tuple[tuple[str, ...], ...],
            tuple[_MaterializedState, str, str | None],
        ] = {}
        processed_child_groups: set[tuple[tuple[str, ...], ...]] = set()
        for spec in dedup_transition_specs:
            if len(nodes) >= max_nodes:
                stop_reason = "max_nodes"
                break
            action_group = _action_group_key(spec.get("action_group") or ())
            if not action_group:
                continue
            child_action_log = (*action_log, action_group)
            child_id = _node_id(child_action_log)
            child_dir = run_dir / STATE_DIR_NAME / child_id
            if action_group in child_cache:
                child_materialized, child_fingerprint, merged_into = child_cache[action_group]
            else:
                child_materialized = _materialize_state(
                    construction_dsl=construction_dsl,
                    hints=hints,
                    rules_path=rules_path,
                    state_dir=child_dir,
                    prove_action_log=child_action_log,
                    seed=seed,
                    initial_timeout=initial_timeout,
                    round_timeout=round_timeout,
                    metric_max_attempts=metric_max_attempts,
                    metric_enabled=metric_enabled,
                    probe_config=probe_config,
                    allow_partial_ddar=allow_partial_ddar,
                    ddar_recovery_max_rounds=ddar_recovery_max_rounds,
                    pre_ddar_render=(
                        (lambda child_proof: render_before_ddar(
                            child_proof,
                            child_dir,
                        ))
                        if render
                        else None
                    ),
                )
                child_fingerprint = proof_state_fingerprint(
                    child_materialized.solver.proof
                ).digest
                merged_into = seen_fingerprints.get(child_fingerprint)
                child_cache[action_group] = (
                    child_materialized,
                    child_fingerprint,
                    merged_into,
                )
            derived_a = spec.get("derived_a")
            derived_a_statement = spec.get("derived_a_statement")
            source_b = tuple(str(item) for item in spec.get("source_b") or ())
            teaching_proof_trace = None
            if isinstance(derived_a, Mapping) and source_b:
                teaching_proof_trace = _build_teaching_proof_trace(
                    derived=derived_a,
                    source_b=source_b,
                    result_by_statement=result_by_statement,
                    child_proof=child_materialized.solver.proof,
                    action_group=action_group,
                )
            chain_display = _prove_transition_display(
                action_group,
                str(derived_a_statement) if derived_a_statement else None,
            )
            action_tokens = (
                action_group[0]
                if len(action_group) == 1
                else ("b_set", hashlib.sha256(
                    json.dumps(action_group, ensure_ascii=True).encode("utf-8")
                ).hexdigest()[:16])
            )
            transition = ProveTransition(
                parent_id=node_id,
                child_id=child_id,
                action_tokens=tuple(action_tokens),
                action_goal=chain_display,
                b_set_tokens=action_group,
                derived_a_statement=str(derived_a_statement) if derived_a_statement else None,
                source_b=source_b,
                chain_display=chain_display,
                committed=child_materialized.last_committed,
                derived_a=(derived_a,) if isinstance(derived_a, dict) else (),
                child_proof_fingerprint=child_fingerprint,
                merged_into_node_id=merged_into,
                teaching_proof_trace=teaching_proof_trace,
            )
            transitions.append(transition)
            for derived in transition.derived_a:
                fallback_b_goals = [
                    source
                    for source in transition.source_b
                    if source in result_by_statement
                ]
                normalized_b_goals, b_goal_rewrite = _final_minimized_prove_b_goals(
                    derived,
                    fallback_b_goals,
                    proof=proof,
                )
                raw_a_statement = str(derived.get("statement") or "")
                display_a_statement, a_goal_rewrite = _final_prove_a_display(
                    raw_a_statement,
                    proof=child_materialized.solver.proof,
                )
                prove_sample = {
                    "parent_state_id": node_id,
                    "child_state_id": child_id,
                    "prove_b_set": [
                        result_by_statement[source].to_dict()
                        for source in fallback_b_goals
                    ],
                    "prove_a": derived,
                    "display_a_statement": display_a_statement,
                    "a_goal_rewrite": a_goal_rewrite,
                    "normalized_b_goals": list(normalized_b_goals),
                    "b_goal_rewrite": b_goal_rewrite,
                    "chain_display": chain_display,
                    "teaching_proof_trace": teaching_proof_trace,
                    "structural_action_log": child_action_log,
                    "delta_ledger_id": _compact_prove_delta_ledger(
                        transition,
                        target_statement=raw_a_statement,
                    ).get("ledger_id"),
                }
                prove_samples.append(prove_sample)
                _append_jsonl(run_dir / "prove_samples.jsonl", prove_sample)
            if merged_into is not None or action_group in processed_child_groups:
                continue
            processed_child_groups.add(action_group)
            seen_fingerprints[child_fingerprint] = child_id
            process_node(
                materialized=child_materialized,
                parent_id=node_id,
                depth=depth + 1,
                action_log=child_action_log,
                incoming_transition=transition,
                parent_snapshot=snapshot,
                inherited_compute_keys=child_inherited_keys,
            )

    try:
        process_node(
            materialized=root_materialized,
            parent_id=None,
            depth=0,
            action_log=(),
            incoming_transition=None,
            parent_snapshot=None,
            inherited_compute_keys=frozenset(),
        )
        elapsed = time.time() - started
        result = HybridGenerationResult(
            run_dir=run_dir,
            node_count=len(nodes),
            transition_count=len(transitions),
            prove_sample_count=len(prove_samples),
            compute_candidate_count_all=all_compute_count,
            compute_candidate_count_new=new_compute_count,
            suppressed_compute_candidate_count=suppressed_compute_count,
            compute_replay_accepted_count=compute_replay_accepted,
            compute_replay_rejected_count=compute_replay_rejected,
            compute_replay_error_count=compute_replay_errors,
            stop_reason=stop_reason,
            elapsed_seconds=elapsed,
        )
        _write_jsonl(run_dir / "nodes.jsonl", (node.to_dict() for node in nodes))
        _write_jsonl(
            run_dir / "prove_transitions.jsonl",
            (transition.to_dict() for transition in transitions),
        )
        _write_jsonl(
            run_dir / "structural_delta_ledgers.jsonl",
            _structural_delta_ledger_records(transitions),
        )
        _write_jsonl(run_dir / "prove_samples.jsonl", prove_samples)
        final_records = (
            *_final_prove_dataset_records(
                prove_samples,
                proof=root_materialized.solver.proof,
            ),
            *_select_final_dataset_records(final_compute_candidates),
        )
        _write_final_dataset(
            run_dir / "final_dataset.json",
            records=final_records,
            original_goal=original_goal,
        )
        try:
            refresh_final_dataset_file(
                run_dir / "final_dataset.json",
                require_complete_manifest=False,
            )
        except Exception as exc:
            _write_json(
                run_dir / "final_dataset_refresh_error.json",
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            _write_final_dataset_markdown(run_dir / "final_dataset.md", final_records)
        _write_report(
            run_dir / "Hybrid_Report.md",
            result=result,
            nodes=nodes,
            transitions=transitions,
        )
        manifest.update(
            {
                "status": "complete",
                "quality_status": (
                    "partial_b_set_error"
                    if b_set_exploration_errors
                    else "complete"
                ),
                "b_set_exploration_error_count": len(b_set_exploration_errors),
                "b_set_exploration_errors": b_set_exploration_errors,
                "finished_at": time.time(),
                "result": result.to_dict(),
                "final_dataset_json": str(run_dir / "final_dataset.json"),
                "final_dataset_md": str(run_dir / "final_dataset.md"),
                "final_dataset_count": len(final_records),
            }
        )
        _write_json(manifest_path, manifest)
        return result
    except Exception as exc:
        manifest.update(
            {
                "status": "error",
                "finished_at": time.time(),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        _write_json(manifest_path, manifest)
        raise
