"""Branch-isolated prove tree with node-local delta compute discovery."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Iterable as IterableABC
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
from newclid.data_generation.compute_intervention import discover_compute_candidates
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
from newclid.data_generation.compute_types import ComputeCandidate, ConstantEvent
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
from newclid.data_generation.visual_hints import load_visual_hints
from newclid.dependencies.dependency import Dependency
from newclid.dependencies.symbols import Point
from newclid.predicates.angle_bridge import resolve_eqangle_to_angle3_relation
from newclid.predicates.line_relation_alias import get_line_relation_index
from newclid.statement import Statement


DEFAULT_HYBRID_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT / "tests" / "hybrid"
STATE_DIR_NAME = "s"
SPECIAL_ACTION_DIR_NAME = "p"
ROOT_NODE_ID = "r"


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
            return _materializable_known_probe_result(
                tokens=tokens,
                fingerprint=fingerprint,
                reason="angle3_eq_semantically_known_not_materialized",
                extra_debug={"angle3_prefilter_key": relation_key},
            )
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
        for item in _mapping_or_attr(baseline, collection_name, ()) or ():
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
    event_by_id = {event.event_id: event for event in events}
    base_angle_compute_goals = {
        str(goal)
        for goal in (_mapping_or_attr(intervention, "base_angle_compute_goals", ()) or ())
        if goal
    }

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
        hidden_angle_bridge_inputs = {
            support_id
            for ancestor in ancestors
            if ancestor.witness_formula_id == "angle_to_trig"
            for support_id in ancestor.support_event_ids
        }

        def is_noisy_right_angle_trig_event(ancestor: ConstantEvent) -> bool:
            if ancestor.witness_formula_id != "angle_to_trig":
                return False
            goal = ancestor.constant.compute_goal or ""
            if not (
                goal.startswith("sin_compute ")
                or goal.startswith("cos_compute ")
                or goal.startswith("tan_compute ")
            ):
                return False
            return str(ancestor.constant.value) in {"0", "1", "-1"}

        dedup: dict[str, ConstantEvent] = {}
        for ancestor in ancestors:
            if ancestor.event_id in hidden_angle_bridge_inputs:
                continue
            if is_noisy_right_angle_trig_event(ancestor):
                continue
            goal = ancestor.constant.compute_goal
            if not goal or goal == event.constant.compute_goal:
                continue
            dedup.setdefault(goal, ancestor)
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
        if not (formula_ids & delta):
            continue
        goal = event.constant.compute_goal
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
                        for symbol in source_event.effective_input_symbols
                    }
                )
            ),
            support_statements=structural_text,
            action_log=expanded_actions,
            discovery_debug={
                "closure_mode": "multi_round_fixed_state",
                "candidate_role": candidate_role,
                "target_event": event.to_dict(),
                "action_events": [ancestor.to_dict() for ancestor in action_events],
                "minimal_support_event_ids": list(event.support_event_ids),
                "minimal_support_symbols": [
                    symbol_name(symbol) for symbol in event.effective_input_symbols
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
                                for symbol in event.effective_input_symbols
                            ],
                            "static_materializability": "structural_formula_delta",
                            "matched_delta_formula_ids": sorted(formula_ids & delta),
                        }
                    ],
                },
            },
        )
        candidates[candidate.candidate_id] = candidate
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
                    angle_index = _AngleAliasIndex(solver.proof)
                    key_kind_pair = angle_index.angle_eq_prefilter_key(action_tuple)
                    if key_kind_pair is not None and key_kind_pair[0] == "known_equal_angle":
                        result = _materializable_known_probe_result(
                            tokens=action_tuple,
                            fingerprint=fingerprint,
                            reason="angle3_eq_semantically_known_not_materialized",
                            extra_debug={"angle3_prefilter_key": key_kind_pair[1]},
                        )
                    else:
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
    role_rank = {
        "compressed_equation_system": 0,
        "direct_structural_length_feedback": 0,
        "direct_right_triangle_length_output": 0,
        "local_structural_length_affine": 1,
        "structural_prove_to_compute": 2,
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
    if _final_is_topology_only_angle_candidate(candidate):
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
    if role == "support_plan" and candidate.a_goal.domain in {"angle3", "trig"}:
        return False
    return True


def _final_structural_prefix(candidate: ComputeCandidate) -> tuple[str, ...]:
    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    origin = debug.get("hybrid_origin") if isinstance(debug, Mapping) else {}
    actions = origin.get("structural_action_log") if isinstance(origin, Mapping) else ()
    prefix: list[str] = []
    if isinstance(actions, list):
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
    return {
        "id": candidate.candidate_id,
        "node_id": node_id,
        "type": "compute",
        "a_goal": candidate.a_goal.display,
        "b_goals": [goal.display for goal in candidate.b_goals],
        "route": candidate.route,
        "chain": list(chain),
        "chain_display": " -> ".join(chain),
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
        "raw_candidate": candidate.to_dict(),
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
    if len(parts) >= 4 and parts[0] == "AREA" and parts[1] == "triangle":
        return "scompute triangle " + " ".join(parts[2:5])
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
    if len(tokens) == 5 and tokens[0] == "scompute" and tokens[1] == "triangle":
        return "AREA__triangle__" + "__".join(tokens[2:5])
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
        for input_symbol in event.get("effective_input_symbols") or ():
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

    for symbol in target_event.get("effective_input_symbols") or ():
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
            symbol_to_event.setdefault(symbol, event)
            if goal:
                symbol_to_goal.setdefault(symbol, goal)
        if goal:
            goal_to_event.setdefault(goal, event)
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
    (
        event_id_to_event,
        symbol_to_event,
        goal_to_event,
        event_id_to_goal,
        symbol_to_goal,
    ) = _final_record_event_indexes(record)

    def goal_is_mounted(goal: str) -> bool:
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
        for symbol in event.get("effective_input_symbols") or ():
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
        for symbol in target_event.get("effective_input_symbols") or ():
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
    for symbol in target_event.get("effective_input_symbols") or ():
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

    steps = plan.get("expanded_steps") or plan.get("steps") or ()
    for step in reversed(tuple(steps)):
        if not isinstance(step, Mapping) or str(step.get("a_goal") or "") != target_goal:
            continue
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
            goal_to_event.setdefault(goal, event)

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
        for symbol in event.get("effective_input_symbols") or ():
            dependencies.append(symbol_to_goal.get(str(symbol), ""))
        return tuple(
            dependency
            for dependency in _final_unique_chain(dependencies)
            if dependency and dependency != goal and _final_is_compute_goal(dependency)
        )

    def record_key(record: Mapping[str, Any]) -> str:
        return str(record.get("id") or id(record))

    def original_chain_for(record: Mapping[str, Any]) -> tuple[str, ...]:
        return _final_record_replay_chain(record)

    dependency_by_record: dict[str, tuple[str, ...]] = {}
    dependency_source_by_record: dict[str, str] = {}
    teaching_step_by_record: dict[str, Mapping[str, Any]] = {}
    for record in context_rows:
        goal = str(record.get("a_goal") or "")
        original_chain = original_chain_for(record)
        prefix = tuple(item for item in original_chain if item.startswith("prove "))
        raw = record.get("raw_candidate") if isinstance(record, Mapping) else None
        debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else None
        plan_result = _final_plan_reasoning_dependencies(record)
        if plan_result is not None:
            dependencies, source, plan_step = plan_result
            if plan_step is not None:
                teaching_step_by_record[record_key(record)] = plan_step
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
        dependency_by_record[record_key(record)] = dependencies
        dependency_source_by_record[record_key(record)] = source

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
                ("pythagorean:", "right_triangle_tan:", "right_triangle_cos:")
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

    def expand_goal(
        goal: str,
        *,
        available: frozenset[str],
        stack: tuple[str, ...] = (),
    ) -> tuple[tuple[str, ...], dict[str, Any]]:
        if goal in available:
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
        score, selected = min(scored, key=lambda item: item[0])
        chain, child_debug = expand_record(
            selected,
            available=available,
            stack=stack,
        )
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
        for dep in dependency_by_record.get(record_key(record), ()):
            if dep == goal or dep in dynamic_available:
                continue
            if dep in records_by_goal:
                dep_chain, dep_debug = expand_goal(
                    dep,
                    available=frozenset(dynamic_available),
                    stack=(*stack, goal),
                )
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

        selected_by_goal = selected_records_from_dynamic_debug(dynamic_debug)
        node_order: list[str] = []
        dependencies_by_goal: dict[str, tuple[str, ...]] = {}
        visited: set[str] = set()

        def remember(node: str) -> None:
            if node and node not in node_order:
                node_order.append(node)

        def visit(node: str) -> None:
            if not node or node in visited:
                return
            visited.add(node)
            remember(node)
            record = selected_by_goal.get(node)
            if record is None:
                dependencies = event_dependencies_for_goal(node)
                dependencies_by_goal[node] = dependencies
                for dep in dependencies:
                    remember(dep)
                    visit(dep)
                return
            dependencies = tuple(
                dep
                for dep in dependency_by_record.get(record_key(record), ())
                if dep and dep != node and _final_is_compute_goal(dep)
            )
            dependencies_by_goal[node] = dependencies
            for dep in dependencies:
                remember(dep)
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
        while remaining:
            layer = tuple(node for node in node_order if node in remaining and indegree[node] == 0)
            if not layer:
                # Keep a malformed/cyclic candidate inspectable rather than
                # inventing an order.  The marker is consumed by sample QA.
                layer = tuple(node for node in node_order if node in remaining)
                layers.append(layer)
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
            plan_step = teaching_step_by_record.get(record_key(record)) if record else None
            core_formula = (
                dict(plan_step.get("core_formula") or {})
                if isinstance(plan_step, Mapping)
                and isinstance(plan_step.get("core_formula"), Mapping)
                else None
            )
            if inputs:
                edge_rows.append(
                    {
                        "id": f"teaching:{output}",
                        "kind": "selected_plan_application",
                        "inputs": list(inputs),
                        "output": output,
                        "candidate_id": record.get("id") if record else None,
                        "core_formula": core_formula,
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
            "topological_layers": [list(layer) for layer in layers],
            "planning_steps": planning_steps,
            "cycle_detected": bool(remaining),
        }

    def marginal_score(
        record: Mapping[str, Any],
        *,
        available: frozenset[str],
        stack: tuple[str, ...],
    ) -> tuple[Any, ...]:
        goal = str(record.get("a_goal") or "")
        dynamic_available = set(available)
        new_goal_count = 0
        recursive_cost = 0
        for dep in dependency_by_record.get(record_key(record), ()):
            if dep == goal or dep in dynamic_available:
                continue
            if dep in records_by_goal:
                dep_chain, _dep_debug = expand_goal(
                    dep,
                    available=frozenset(dynamic_available),
                    stack=(*stack, goal),
                )
                new_goals = [
                    item
                    for item in dep_chain
                    if item not in dynamic_available and _final_is_compute_goal(item)
                ]
                new_goal_count += len(new_goals)
                recursive_cost += max(0, len(new_goals) - 1)
                dynamic_available.update(new_goals)
            elif _final_is_compute_goal(dep):
                new_goal_count += 1
                dynamic_available.add(dep)
        return (
            new_goal_count,
            recursive_cost,
            formula_penalty(record),
            domain_penalty(record),
            len(tuple(dep for dep in dependency_by_record.get(record_key(record), ()) if dep not in available)),
            str(record.get("candidate_role") or ""),
            str(record.get("id") or ""),
        )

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
        root_score = marginal_score(record, available=frozenset(), stack=())
        dynamic_debug = {
            "goal": goal,
            "status": "selected_final_root",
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
        teaching_subgoal_graph = build_teaching_subgoal_graph(
            goal,
            dynamic_debug=dynamic_debug,
        )
        layers = tuple(
            tuple(str(item) for item in layer if str(item))
            for layer in teaching_subgoal_graph.get("topological_layers") or ()
        )
        if not layers:
            layers = tuple((item,) for item in teaching_chain)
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
        new_record["chain_layers"] = [list(layer) for layer in layers]
        new_record["chain_layer_display"] = _final_chain_layer_display(layers)
        new_record["chain_depth"] = max(0, len(teaching_chain) - 1)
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
        }
        rewritten.append(new_record)

    return tuple(rewritten)


def _select_final_dataset_records(
    rows: Iterable[tuple[str, ComputeCandidate]],
) -> tuple[dict[str, Any], ...]:
    useful: list[tuple[str, ComputeCandidate]] = [
        (node_id, candidate)
        for node_id, candidate in rows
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
    def compressed_equivalence_key(candidate: ComputeCandidate) -> tuple[Any, ...] | None:
        debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
        core_formula = debug.get("core_formula") if isinstance(debug, Mapping) else None
        metadata = core_formula.get("metadata") if isinstance(core_formula, Mapping) else None
        if (
            not isinstance(metadata, Mapping)
            or str(metadata.get("equation_kind") or "") != "minimal_equation_system"
        ):
            return None
        symbols = tuple(sorted(str(item) for item in metadata.get("equivalent_symbols") or () if str(item)))
        leaves = tuple(sorted(str(item) for item in metadata.get("leaf_subgoals") or () if str(item)))
        return (candidate.a_goal.domain, symbols, leaves) if len(symbols) >= 2 else None

    consumer_count_by_goal: dict[str, int] = {}
    for _node_id, candidate in filtered:
        for b_goal in candidate.b_goals:
            consumer_count_by_goal[b_goal.display] = (
                consumer_count_by_goal.get(b_goal.display, 0) + 1
            )
    equivalence_groups: dict[tuple[Any, ...], list[tuple[str, ComputeCandidate]]] = {}
    ungrouped: list[tuple[str, ComputeCandidate]] = []
    for item in filtered:
        key = compressed_equivalence_key(item[1])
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
        winner_debug = dict(winner.discovery_debug)
        winner_debug["equivalence_selection"] = {
            "equivalence_key": [str(item) for item in key],
            "suppressed_equivalent_targets": suppressed,
            "selection_policy": "consumer_count_then_plan_score",
        }
        ungrouped.append((node_id, replace(winner, discovery_debug=winner_debug)))
    filtered = ungrouped

    scoring_records = [
        (node_id, candidate, _final_dataset_record(candidate, node_id=node_id))
        for node_id, candidate in filtered
    ]
    scoring_goal_set = {
        str(record.get("a_goal"))
        for _node_id, _candidate, record in scoring_records
        if record.get("a_goal")
    }
    scoring_event_id_to_goal: dict[str, str] = {}
    scoring_symbol_to_goal: dict[str, str] = {}
    for _node_id, _candidate, record in scoring_records:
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
        direct_dependencies, _direct_source = _final_direct_reasoning_dependencies(
            record,
            event_id_to_goal=scoring_event_id_to_goal,
            symbol_to_goal=scoring_symbol_to_goal,
        )
        if not direct_dependencies:
            direct_dependencies = _final_record_support_goals(
                record,
                goal_set=scoring_goal_set,
                event_id_to_goal=scoring_event_id_to_goal,
                symbol_to_goal=scoring_symbol_to_goal,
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
        return tuple(
            item
            for item in _final_unique_chain(direct_dependencies)
            if item and item != goal and _final_is_compute_goal(item)
        )

    record_dependencies = {
        candidate.candidate_id: direct_dependencies_for_score(record)
        for _node_id, candidate, record in scoring_records
    }
    best_goal_cost: dict[str, int] = {
        str(record.get("a_goal")): 10_000
        for _node_id, _candidate, record in scoring_records
        if record.get("a_goal")
    }
    for _ in range(max(1, len(scoring_records))):
        changed = False
        for _node_id, candidate, record in scoring_records:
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
            elif formula_id.startswith(("pythagorean:", "right_triangle_tan:")):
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
        for _node_id, candidate, record in scoring_records
    }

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

    best_by_goal: dict[tuple[Any, ...], tuple[str, ComputeCandidate]] = {}
    for node_id, candidate in filtered:
        key = _final_dataset_candidate_key(candidate)
        current = best_by_goal.get(key)
        if current is None or (
            (
                explanation_candidate_score(candidate),
                _final_dataset_candidate_score(candidate),
            )
            < (
                explanation_candidate_score(current[1]),
                _final_dataset_candidate_score(current[1]),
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


def _write_final_dataset_markdown(path: Path, records: Iterable[dict[str, Any]]) -> None:
    rows = list(records)
    lines = [
        "# Final Dataset",
        "",
        f"- Samples: `{len(rows)}`",
        "",
        "| # | Type | A | B | Depth | Route | Chain |",
        "|---:|---|---|---|---:|---|---|",
    ]
    for index, row in enumerate(rows, 1):
        b_goals = ", ".join(row.get("b_goals") or []) or "-"
        chain = str(row.get("chain_layer_display") or row.get("chain_display") or "")
        escape = lambda value: str(value).replace("|", "\\|").replace("\n", "<br>")
        lines.append(
            f"| {index} | `{escape(row.get('type'))}` | "
            f"`{escape(row.get('a_goal'))}` | {escape(b_goals)} | "
            f"{row.get('chain_depth', 0)} | `{escape(row.get('route'))}` | "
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
                    f"- 教学链：`{row.get('chain_layer_display') or row.get('chain_display') or ''}`",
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
            intervention_cache[cache_key] = json.loads(
                intervention_path.read_text(encoding="utf-8")
            )
        else:
            intervention_cache[cache_key] = None
    intervention = intervention_cache.get(cache_key)
    if not isinstance(intervention, Mapping):
        return new_record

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
            candidate = ComputeCandidate.from_dict(
                json.loads(line),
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


def refresh_final_dataset_file(
    final_dataset_path: Path,
    *,
    require_complete_manifest: bool = True,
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
        _final_dataset_record(candidate, node_id=node_id)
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
            prove_samples = [
                sample
                for sample in original_prove_samples
                if not _final_prove_sample_is_solver_only(sample)
            ]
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
    _write_final_dataset_markdown(
        final_dataset_path.with_suffix(".md"),
        json.loads(final_dataset_path.read_text(encoding="utf-8")).get("samples") or (),
    )
    return {
        "path": str(final_dataset_path),
        "status": "refreshed",
        "sample_count": len(refreshed_samples),
        "compute_sample_count": len(compute_records),
        "filtered_duplicate_special_perp_count": filtered_duplicate_special_perp_count,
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
                "raw_sample": sample,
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
    raw_dsl = _strip_dsl_comments(dsl_path.read_text(encoding="utf-8-sig"))
    construction_dsl, original_goal = split_problem_dsl(raw_dsl)

    inputs_dir = run_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    (inputs_dir / "construction.dsl").write_text(construction_dsl, encoding="utf-8")
    filtered_visual_path = inputs_dir / "visual_hints.filtered.json"
    _write_json(filtered_visual_path, _filtered_visual_payload(visual_hints_json))
    hints = load_visual_hints(filtered_visual_path)

    manifest_path = run_dir / "manifest.json"
    manifest = {
        "status": "running",
        "stage": "hybrid_prove_tree_with_delta_compute",
        "started_at": started,
        "dsl_path": str(dsl_path),
        "visual_hints_json": str(visual_hints_json),
        "filtered_visual_hints_json": str(filtered_visual_path),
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
    )
    if render:
        _set_run_phase(run_dir, "rendering")
        try:
            _render_hybrid_proof_state(
                root_materialized.solver.proof,
                hints=hints,
                output_dir=run_dir / STATE_DIR_NAME / ROOT_NODE_ID,
                state_id="materialized",
                construction_dsl=construction_dsl,
            )
        finally:
            _set_run_phase(run_dir, "generation")
    candidate_universe = tuple(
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
        if len(nodes) >= max_nodes:
            stop_reason = "max_nodes"
            return

        action_log = _normalize_action_log(action_log)
        node_id = _node_id(action_log)
        node_dir = run_dir / STATE_DIR_NAME / node_id
        proof = materialized.solver.proof
        if render:
            _set_run_phase(run_dir, "rendering")
            try:
                _render_hybrid_proof_state(
                    proof,
                    hints=hints,
                    output_dir=node_dir,
                    state_id="materialized",
                    construction_dsl=construction_dsl,
                )
            finally:
                _set_run_phase(run_dir, "generation")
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
            if intervention_cache is None:
                intervention_cache = _discover_from_state(
                    compute_state,
                    construction_dsl=construction_dsl,
                    visual_hints_json=str(filtered_visual_path),
                    source_problem=str(dsl_path),
                    closure_mode=closure_mode,
                    closure_max_rounds=closure_max_rounds,
                )
                _write_json(
                    node_dir / "compute" / "intervention.json",
                    intervention_cache.to_dict(),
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
                visual_hints_json=str(filtered_visual_path),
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
        _write_jsonl(
            node_dir / "compute" / "candidates_all.jsonl",
            (candidate.to_dict() for candidate in all_candidates),
        )
        _write_jsonl(
            node_dir / "compute" / "candidates_new.jsonl",
            (candidate.to_dict() for candidate in new_candidates),
        )
        _write_jsonl(
            node_dir / "compute" / "candidates_suppressed.jsonl",
            suppressed,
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
                        visual_hints_json=str(filtered_visual_path),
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
                        visual_hints_json=str(filtered_visual_path),
                        source_problem=str(dsl_path),
                        closure_mode=closure_mode,
                        closure_max_rounds=closure_max_rounds,
                    )
                    recovery_structural = _structural_compute_candidates_from_intervention(
                        intervention=recovery_intervention,
                        delta_formula_ids=recovery_delta.added_formula_ids,
                        construction_dsl=construction_dsl,
                        visual_hints_json=str(filtered_visual_path),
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
                source_b=tuple(str(item) for item in spec.get("source_b") or ()),
                chain_display=chain_display,
                committed=child_materialized.last_committed,
                derived_a=(derived_a,) if isinstance(derived_a, dict) else (),
                child_proof_fingerprint=child_fingerprint,
                merged_into_node_id=merged_into,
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
                    "structural_action_log": child_action_log,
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
