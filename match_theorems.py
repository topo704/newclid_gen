"""Implements theorem matching functions for the Deductive Database (DD)."""

import itertools
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Generator, Iterable, Optional
import json
import time

from newclid.formulations.clause import translate_sentence
from newclid.dependencies.symbols import Point
from newclid.statement import Statement
from newclid.dependencies.dependency import Dependency
from newclid.predicates.line_relation_alias import (
    collect_strict_line_support_points,
    find_strict_line_relation_equivalent,
    is_strict_statement,
    iter_strict_coll_candidates,
    iter_strict_line_relation_candidates,
    iter_strict_midp_candidates,
)
from newclid.predicates.angle_bridge import resolve_line_pair_to_angle3

if TYPE_CHECKING:
    import numpy as np
    from newclid.formulations.rule import Rule
    from newclid.dependencies.dependency_graph import DependencyGraph

from newclid import matchinC

_RULE_LITERAL_TOKENS = {
    "rectangle",
    "square",
    "parallelogram",
    "rhombus",
    "trapezoid",
    "kite",
    "regular_polygon",
    "polygon",
    "quadrilateral",
}


@contextmanager
def _suppress_native_stdout():
    """Silence diagnostic stdout emitted by the compiled matcher extension."""
    try:
        sys.stdout.flush()
        saved_stdout_fd = os.dup(1)
    except OSError:
        yield
        return

    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            yield
    finally:
        sys.stdout.flush()
        os.dup2(saved_stdout_fd, 1)
        os.close(saved_stdout_fd)


class Matcher:
    _HYBRID_NORMAL_PREDICATES = {"perp", "para", "cong", "coll", "midp", "circle"}
    _HYBRID_SEED_PRIORITY = {
        "coll": 0,
        "midp": 1,
        "perp": 2,
        "para": 3,
        "cong": 4,
        "circle": 5,
    }
    _TRIANGLE_RELATION_PREDICATES = {"contri", "contrir", "simtri", "simtrir"}
    _VISUAL_GUARD_PREDICATES = {
        "aconst",
        "angle3_const",
        "angle3_value",
        "angle3_compute",
        "angle3_eq",
        "angle3_supp",
        "congruent",
        "contri",
        "contrir",
        "eqangle",
        "simtri",
        "simtrir",
    }

    def __init__(
        self,
        dep_graph: "DependencyGraph",
        runtime_cache_path: Optional[Path],
        rng: "np.random.Generator",
    ) -> None:
        self.dep_graph = dep_graph
        self.rng = rng
        self.runtime_cache_path: Optional[Path] = None
        self.update(runtime_cache_path)
        self.cache: dict["Rule", tuple[Dependency, ...]] = {}
        self.cache_signatures: dict["Rule", tuple[tuple[str, int], ...]] = {}
        self.rule_match_time: dict[str, float] = {}
        self.cache_branch_hits: dict[str, int] = {}
        self.rule_cache_dep_count: dict[str, int] = {}
        self.rule_cache_call_count: dict[str, int] = {}
        self.rule_yield_count: dict[str, int] = {}
        self.rule_existing_skip_count: dict[str, int] = {}
        self.rule_premise_recheck_fail_count: dict[str, int] = {}
        self.rule_conclusion_dedup_count: dict[str, int] = {}
        self.rule_branch_by_name: dict[str, str] = {}
        self.match_deadline: float | None = None
        self.match_deadline_hit_count = 0
        self._eqangle_support_index: dict[tuple[frozenset[str], ...], tuple[Statement, ...]] = {}
        self._eqangle_support_index_signature: tuple[int, int] | None = None

    def update(self, runtime_cache_path: Optional[Path] = None):
        self.runtime_cache_path = runtime_cache_path
        if self.runtime_cache_path is not None and not self.runtime_cache_path.exists():
            os.makedirs(os.path.dirname(self.runtime_cache_path), exist_ok=True)
            self.runtime_cache_path.touch()
            with open(self.runtime_cache_path, "w") as f:
                json.dump({}, f)
        self.cache = {}
        self.cache_signatures = {}
        self.rule_match_time = {}
        self.cache_branch_hits = {}
        self.rule_cache_dep_count = {}
        self.rule_cache_call_count = {}
        self.rule_yield_count = {}
        self.rule_existing_skip_count = {}
        self.rule_premise_recheck_fail_count = {}
        self.rule_conclusion_dedup_count = {}
        self.rule_branch_by_name = {}
        self.match_deadline = None
        self.match_deadline_hit_count = 0
        self._eqangle_support_index = {}
        self._eqangle_support_index_signature = None

    def _numeric_candidate_acceleration_enabled(self) -> bool:
        return bool(
            getattr(self.dep_graph, "metric_candidate_acceleration_enabled", False)
            and not getattr(self.dep_graph, "symbolic_fallback_mode", False)
        )

    def _match_deadline_reached(self) -> bool:
        deadline = self.match_deadline
        if deadline is None or time.perf_counter() < deadline:
            return False
        self.match_deadline_hit_count += 1
        return True

    def _iter_numeric_and_strict_candidates(
        self, predicate_name: str, arity: int
    ) -> tuple[tuple[str, ...], ...]:
        """Return point-name candidates from numeric caches and strict facts.

        The native matcher stores numerical candidates as point indices, while
        the Python-side matcher and the strict fact graph use point names.
        Normalize both sources here so callers never mix integer indices and
        strings in one candidate set.
        """
        candidates: set[tuple[str, ...]] = set()
        points = self.dep_graph.symbols_graph.nodes_of_type(Point)
        point_names = tuple(point.name for point in points)
        if self._numeric_candidate_acceleration_enabled():
            for raw in getattr(
                self.dep_graph, f"numerical_checked_{predicate_name}", ()
            ):
                if len(raw) == arity:
                    names: list[str] = []
                    for token in raw:
                        if isinstance(token, str):
                            name = token
                        else:
                            try:
                                index = token.__index__()
                            except AttributeError:
                                name = ""
                            else:
                                name = (
                                    point_names[index]
                                    if 0 <= index < len(point_names)
                                    else ""
                                )
                        if not name:
                            break
                        names.append(name)
                    if len(names) == arity:
                        candidates.add(tuple(names))
        for statement in tuple(self.dep_graph.hyper_graph.keys()):
            if statement.predicate.NAME != predicate_name:
                continue
            if len(statement.args) != arity or not is_strict_statement(statement):
                continue
            candidates.add(tuple(point.name for point in statement.args))
        return tuple(sorted(candidates))

    def _candidate_names_to_indices(
        self, candidates: Iterable[tuple[str, ...]]
    ) -> tuple[tuple[int, ...], ...]:
        points = self.dep_graph.symbols_graph.nodes_of_type(Point)
        index_by_name = {point.name: index for index, point in enumerate(points)}
        result: set[tuple[int, ...]] = set()
        for candidate in candidates:
            try:
                result.add(tuple(index_by_name[name] for name in candidate))
            except KeyError:
                continue
        return tuple(sorted(result))

    def apply_theorem(
        self, theorem: "Rule", mapping: dict[str, str]
    ) -> Optional[set[Dependency]]:
        res: set[Dependency] = set()
        why: list[Statement] = []
        reason = theorem.descrption
        applicable = True
        for premise in theorem.premises:
            s = Statement.from_tokens(
                translate_sentence(mapping, premise), self.dep_graph
            )
            resolved_premise = self._resolve_premise_statement(s) if s is not None else None
            if resolved_premise is None:
                applicable = False
                break
            why.append(resolved_premise)
        if not applicable:
            return None
        for conclusion in theorem.conclusions:
            conclusion_statement = Statement.from_tokens(
                translate_sentence(mapping, conclusion), self.dep_graph
            )
            # assert conclusion_statement.check_numerical()
            if (
                conclusion_statement is None
                or not self._statement_ok_as_conclusion(conclusion_statement, why)
            ):
                continue
            dep = Dependency.mk(conclusion_statement, reason, tuple(why))
            res.add(dep)
        return res

    def _relaxation_active_for(self, premises: list[Statement] | tuple[Statement, ...]) -> bool:
        if not getattr(self.dep_graph, "relax_matcher_numerical_checks", False):
            return False
        relaxed = getattr(self.dep_graph, "relaxed_numerical_statements", set())
        return any(stmt in relaxed for stmt in premises)

    def _angle_has_visible_sides(self, a: Point, o: Point, b: Point) -> bool:
        return self.dep_graph.has_visible_segment(o, a) and self.dep_graph.has_visible_segment(o, b)

    def _visual_segment_guard(self, stmt: Statement) -> bool:
        if not getattr(self.dep_graph, "use_visual_segments", True):
            return True
        if not getattr(self.dep_graph, "visible_segments", set()):
            return True
        name = stmt.predicate.NAME
        args = stmt.args
        if name in {"contri", "contrir", "congruent"}:
            return self._contri_guard(stmt)
        if name in {"angle3_const", "angle3_value", "angle3_compute"}:
            return self._angle_has_visible_sides(args[0], args[1], args[2])
        if name in {"angle3_eq", "angle3_supp"}:
            return self._angle_has_visible_sides(args[0], args[1], args[2]) and self._angle_has_visible_sides(args[3], args[4], args[5])
        if name == "aconst":
            a, b, c, d, _ = args
            common = ({a.name, b.name} & {c.name, d.name})
            if len(common) != 1:
                return True
            vertex_name = next(iter(common))
            vertex = {"a": a, "b": b, "c": c, "d": d}
            points = {p.name: p for p in (a, b, c, d)}
            o = points[vertex_name]
            left = a if b.name == vertex_name else b
            right = c if d.name == vertex_name else d
            return self._angle_has_visible_sides(left, o, right)
        if name == "eqangle":
            a, b, c, d, e, f, g, h = args
            return self._eqangle_side_guard((a, b, c, d)) and self._eqangle_side_guard((e, f, g, h))
        return True

    def _semantic_statement_guard(self, stmt: Statement) -> bool:
        name = stmt.predicate.NAME
        if name == "cong":
            return self._cong_guard(stmt)
        if name == "para":
            return self._para_guard(stmt)
        if name in {"angle3_eq", "angle3_supp"}:
            return self._angle3_relation_guard(stmt)
        if name == "eqangle":
            return self._eqangle_guard(stmt)
        if name in {"simtri", "simtrir"}:
            return self._simtri_semantic_guard(stmt)
        if name in {"contri", "contrir", "congruent"}:
            return self._contri_semantic_guard(stmt)
        return True

    def _cong_guard(self, stmt: Statement) -> bool:
        args = stmt.args
        if len(args) < 4:
            return False
        a, b, c, d = args[:4]
        left = {a.name, b.name}
        right = {c.name, d.name}
        if len(left) < 2 or len(right) < 2:
            return False
        return left != right

    def _para_guard(self, stmt: Statement) -> bool:
        args = stmt.args
        if len(args) < 4:
            return False
        a, b, c, d = args[:4]
        left = {a.name, b.name}
        right = {c.name, d.name}
        if len(left) < 2 or len(right) < 2:
            return False
        if left == right:
            return False
        if left & right:
            return False
        if stmt.predicate._same_symbolic_support_line(stmt):
            return False
        return True

    def _angle3_relation_guard(self, stmt: Statement) -> bool:
        args = stmt.args
        if len(args) < 6:
            return False
        a, o, b, c, p, d = args[:6]
        left = (a.name, o.name, b.name)
        right = (c.name, p.name, d.name)
        if len(set(left)) < 3 or len(set(right)) < 3:
            return False
        if left == right:
            return False
        if o.name == p.name and {a.name, b.name} == {c.name, d.name}:
            return False
        return True

    def _eqangle_guard(self, stmt: Statement) -> bool:
        args = stmt.args
        if len(args) < 8:
            return False
        a, b, c, d, e, f, g, h = args[:8]
        line1 = {a.name, b.name}
        line2 = {c.name, d.name}
        line3 = {e.name, f.name}
        line4 = {g.name, h.name}
        if any(len(line) < 2 for line in (line1, line2, line3, line4)):
            return False
        if line1 == line2 or line3 == line4:
            return False
        if line1 == line3 and line2 == line4:
            return False
        if line1 == line4 and line2 == line3:
            return False
        return True

    def _contri_semantic_guard(self, stmt: Statement) -> bool:
        args = stmt.args
        if len(args) < 6:
            return False
        a, b, c, p, q, r = args[:6]
        left_names = {a.name, b.name, c.name}
        right_names = {p.name, q.name, r.name}
        if len(left_names) < 3 or len(right_names) < 3:
            return False
        return left_names != right_names

    def _simtri_semantic_guard(self, stmt: Statement) -> bool:
        args = stmt.args
        if len(args) < 6:
            return False
        a, b, c, p, q, r = args[:6]
        left_names = {a.name, b.name, c.name}
        right_names = {p.name, q.name, r.name}
        if len(left_names) < 3 or len(right_names) < 3:
            return False
        return left_names != right_names

    def _contri_guard(self, stmt: Statement) -> bool:
        args = stmt.args
        if len(args) < 6:
            return False
        a, b, c, p, q, r = args[:6]
        left = (a, b, c)
        right = (p, q, r)
        left_names = {point.name for point in left}
        right_names = {point.name for point in right}
        if len(left_names) < 3 or len(right_names) < 3:
            return False
        if left_names == right_names:
            return False
        return self.dep_graph.has_visible_polygon_edges(left) and self.dep_graph.has_visible_polygon_edges(right)

    def _eqangle_side_guard(self, args: tuple[Point, Point, Point, Point]) -> bool:
        a, b, c, d = args
        common = ({a.name, b.name} & {c.name, d.name})
        if len(common) != 1:
            return True
        vertex_name = next(iter(common))
        points = {p.name: p for p in (a, b, c, d)}
        o = points[vertex_name]
        left = a if b.name == vertex_name else b
        right = c if d.name == vertex_name else d
        return self._angle_has_visible_sides(left, o, right)

    def _statement_ok_as_premise(self, stmt: Statement) -> bool:
        return self._resolve_premise_statement(stmt) is not None

    def _resolve_premise_statement(self, stmt: Statement) -> Optional[Statement]:
        if stmt in self.dep_graph.hyper_graph:
            return stmt
        if stmt.predicate.NAME == "cong":
            a, b, c, d = stmt.args[:4]
            if len({a.name, b.name}) == 2 and {a.name, b.name} == {c.name, d.name}:
                return stmt
            target_segments = {
                frozenset((a.name, b.name)),
                frozenset((c.name, d.name)),
            }
            for existing in self.dep_graph.hyper_graph:
                if existing.predicate.NAME != "cong" or len(existing.args) < 4:
                    continue
                ea, eb, ec, ed = existing.args[:4]
                existing_segments = {
                    frozenset((ea.name, eb.name)),
                    frozenset((ec.name, ed.name)),
                }
                if target_segments == existing_segments:
                    return existing
        if not self._semantic_statement_guard(stmt):
            return None
        if not self._visual_segment_guard(stmt):
            return None
        if stmt.predicate.NAME in {"perp", "para"} and len(stmt.args) >= 4:
            a, b, c, d = stmt.args[:4]
            equivalent = find_strict_line_relation_equivalent(
                self.dep_graph, stmt.predicate.NAME, a, b, c, d
            )
            if equivalent is not None:
                return equivalent
        if stmt.predicate.NAME == "eqangle" and len(stmt.args) >= 8:
            equivalent = self._find_eqangle_equivalent(stmt)
            if equivalent is not None:
                return equivalent
            equivalent = self._materialize_shared_line_eqangle_alias(stmt)
            if equivalent is not None:
                return equivalent
        # Cache/matcher candidates only provide point bindings. A premise is
        # usable only after it has been strictly justified by the current graph.
        if stmt.check(materialize=False) and self._numeric_candidate_acceleration_enabled():
            return stmt
        return None

    def _eqangle_support_key(
        self, stmt: Statement
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]] | None:
        if stmt.predicate.NAME != "eqangle" or len(stmt.args) < 8:
            return None
        a, b, c, d, e, f, g, h = stmt.args[:8]
        return (
            frozenset(collect_strict_line_support_points(self.dep_graph, a, b).keys()),
            frozenset(collect_strict_line_support_points(self.dep_graph, c, d).keys()),
            frozenset(collect_strict_line_support_points(self.dep_graph, e, f).keys()),
            frozenset(collect_strict_line_support_points(self.dep_graph, g, h).keys()),
        )

    def _ensure_eqangle_support_index(self) -> None:
        epochs = getattr(self.dep_graph, "change_epoch_by_key", {})
        signature = (
            int(epochs.get("pred:eqangle", 0)),
            int(epochs.get("line", 0)),
        )
        if self._eqangle_support_index_signature == signature:
            return
        index: dict[tuple[frozenset[str], ...], list[Statement]] = {}
        for existing in tuple(self.dep_graph.hyper_graph.keys()):
            if existing.predicate.NAME != "eqangle" or len(existing.args) < 8:
                continue
            if not is_strict_statement(existing):
                continue
            key = self._eqangle_support_key(existing)
            if key is not None:
                index.setdefault(key, []).append(existing)
        self._eqangle_support_index = {
            key: tuple(values) for key, values in index.items()
        }
        self._eqangle_support_index_signature = signature

    def _find_eqangle_equivalent(self, stmt: Statement) -> Optional[Statement]:
        query_key = self._eqangle_support_key(stmt)
        if query_key is None:
            return None
        self._ensure_eqangle_support_index()
        existing = self._eqangle_support_index.get(query_key)
        if existing:
            return existing[0]
        angle3_relation = self._find_angle3_relation_for_eqangle(stmt)
        if angle3_relation is not None:
            return angle3_relation
        return None

    def _materialize_shared_line_eqangle_alias(
        self, stmt: Statement
    ) -> Optional[Statement]:
        """Materialize a requested endpoint alias only when it is queried."""
        if stmt.predicate.NAME != "eqangle" or len(stmt.args) < 8:
            return None
        a, b, c, d, e, f, g, h = stmt.args[:8]
        supports: list[frozenset[str]] = []
        why: set[Statement] = set()
        for left, right in ((a, b), (c, d), (e, f), (g, h)):
            support = collect_strict_line_support_points(
                self.dep_graph, left, right
            )
            names = frozenset(support)
            if len(names) < 2:
                return None
            supports.append(names)
            for _, dependencies in support.values():
                why.update(dependencies)
        if supports[0] != supports[2] or supports[1] != supports[3] or not why:
            return None
        try:
            Dependency.mk(
                stmt,
                "LineRelationAlias[eqangle_shared_lines]",
                tuple(why),
            ).add(skip_numerical_check=True)
        except Exception:
            return None
        return stmt if stmt in self.dep_graph.hyper_graph else None

    def _find_angle3_relation_for_eqangle(self, stmt: Statement) -> Optional[Statement]:
        if stmt.predicate.NAME != "eqangle" or len(stmt.args) < 8:
            return None
        a, b, c, d, e, f, g, h = stmt.args[:8]
        left = resolve_line_pair_to_angle3(self.dep_graph, a, b, c, d)
        right = resolve_line_pair_to_angle3(self.dep_graph, e, f, g, h)
        if left is None or right is None:
            return None
        (l1, lv, l2), left_parity, _ = left
        (r1, rv, r2), right_parity, _ = right
        predicate_name = "angle3_eq" if (left_parity ^ right_parity) == 0 else "angle3_supp"
        relation = Statement.from_tokens(
            (
                predicate_name,
                l1.name,
                lv.name,
                l2.name,
                r1.name,
                rv.name,
                r2.name,
            ),
            self.dep_graph,
        )
        if relation is None:
            return None
        if relation in self.dep_graph.hyper_graph:
            return relation
        if not self._semantic_statement_guard(relation):
            return None
        if not self._visual_segment_guard(relation):
            return None
        if relation.check(materialize=False) and self._numeric_candidate_acceleration_enabled():
            return relation
        return None

    def _statement_ok_as_conclusion(
        self,
        stmt: Statement,
        premises: list[Statement] | tuple[Statement, ...],
    ) -> bool:
        if not self._semantic_statement_guard(stmt):
            return False
        if not self._visual_segment_guard(stmt):
            return False
        if stmt.predicate.NAME in {"simtri", "simtrir"}:
            premise_names = {premise.predicate.NAME for premise in premises}
            if premise_names & {"eqangle", "angle3_eq", "angle3_supp"}:
                return True
        if stmt.check_numerical():
            return True
        return self._relaxation_active_for(premises)

    def _rule_dependency_keys(self, theorem: "Rule") -> set[str]:
        clauses = tuple(theorem.premises) + tuple(theorem.conclusions)
        predicates = {clause[0] for clause in clauses if clause}
        keys = {f"pred:{name}" for name in predicates}
        if predicates & {"coll", "midp"}:
            keys.add("line")
        if predicates & {"perp", "para"}:
            keys.add("line")
            keys.add("line_relation")
        if predicates & self._VISUAL_GUARD_PREDICATES:
            keys.add("visible")
        return keys

    def _cache_signature(self, theorem: "Rule") -> tuple[tuple[str, int], ...]:
        epochs = getattr(self.dep_graph, "change_epoch_by_key", {})
        return tuple(
            sorted(
                (key, int(epochs.get(key, 0)))
                for key in self._rule_dependency_keys(theorem)
            )
        )

    def _dedup_dependencies_by_statement(
        self,
        deps: set[Dependency],
        *,
        rule_name: str,
    ) -> tuple[Dependency, ...]:
        by_statement: dict[Statement, Dependency] = {}
        deduped = 0
        for dep in deps:
            existing = by_statement.get(dep.statement)
            if existing is None:
                by_statement[dep.statement] = dep
                continue
            deduped += 1
            if len(dep.why) < len(existing.why):
                by_statement[dep.statement] = dep
                continue
            if len(dep.why) == len(existing.why) and repr(dep) < repr(existing):
                by_statement[dep.statement] = dep
        if deduped:
            self.rule_conclusion_dedup_count[rule_name] = (
                self.rule_conclusion_dedup_count.get(rule_name, 0) + deduped
            )
        return tuple(sorted(by_statement.values(), key=repr))

    def match_theorem(self, theorem: "Rule") -> Generator["Dependency", None, None]:
        if self._match_deadline_reached():
            return
        signature = self._cache_signature(theorem)
        if theorem not in self.cache or self.cache_signatures.get(theorem) != signature:
            self.cache_theorem(theorem)
        rule_name = theorem.descrption
        for dep in self.cache[theorem]:
            if self._match_deadline_reached():
                return
            if dep.statement in dep.statement.dep_graph.hyper_graph:
                self.rule_existing_skip_count[rule_name] = (
                    self.rule_existing_skip_count.get(rule_name, 0) + 1
                )
                continue
            applicable = True
            for premise in dep.why:
                if not premise.check():
                    applicable = False
            if not applicable:
                self.rule_premise_recheck_fail_count[rule_name] = (
                    self.rule_premise_recheck_fail_count.get(rule_name, 0) + 1
                )
            if applicable:
                self.rule_yield_count[rule_name] = (
                    self.rule_yield_count.get(rule_name, 0) + 1
                )
                yield dep

    def map_premises_to_points(self, premises, points):
        result = []
        premise_points = []
        for premise in premises:
            # 获取premise中这些点的新点（在point中没有出现的点）
            new_points = []
            for p in premise[1:]:
                if p not in premise_points:
                    new_points.append(p)
                    premise_points.append(p)
            if new_points:
                mappings = [
                    {v: p for v, p in zip(new_points, point_list)}
                    for point_list in itertools.product(points, repeat=len(new_points))
                ]
                result.append(mappings)
            else:
                # 如果没有新点，返回空的映射
                result.append([{}])

        return result

    def cache_eq_premise_theorem(self, theorem, points):
        statement_list = None
        res: set[Dependency] = set()
        if self._match_deadline_reached():
            return res
        premises = theorem.premises
        premise = premises[0]
        if premise[0] == "eqangle":
            statement_list = self._candidate_names_to_indices(
                self._iter_numeric_and_strict_candidates("eqangle", 8)
            )
        if premise[0] == "eqratio":
            statement_list = self._candidate_names_to_indices(
                self._iter_numeric_and_strict_candidates("eqratio", 8)
            )
        point_coors = [
            (p.num.x, p.num.y)
            for p in self.dep_graph.symbols_graph.nodes_of_type(Point)
        ]
        list_premises = [
            self._project_clause_for_native_matcher(premise) for premise in premises
        ]
        with _suppress_native_stdout():
            mappings = matchinC.mapping_eq_theorem(
                list_premises, point_coors, statement_list
            )

        for mapping in mappings:
            if self._match_deadline_reached():
                break
            why = []
            flag = False
            for key in mapping:
                mapping[key] = points[mapping[key]]
            for premise in premises:
                s = Statement.from_tokens(
                    translate_sentence(mapping, premise), self.dep_graph
                )
                resolved_premise = self._resolve_premise_statement(s) if s is not None else None
                if resolved_premise is None:
                    flag = True
                    break
                why.append(resolved_premise)
            if flag:
                continue
            for conclusion in theorem.conclusions:
                s = Statement.from_tokens(
                    translate_sentence(mapping, conclusion), self.dep_graph
                )
                if s is None or not self._statement_ok_as_conclusion(s, why):
                    continue
                dep = Dependency.mk(s, theorem.descrption, tuple(why))
                res.add(dep)

        return res

    def _line_endpoint_variants(
        self, a: Point, b: Point
    ) -> tuple[tuple[str, str], ...]:
        support = collect_strict_line_support_points(self.dep_graph, a, b)
        names = sorted(support)
        if len(names) < 2:
            return ()
        return tuple(
            (left, right)
            for left in names
            for right in names
            if left != right
        )

    def _add_eqangle_alias_candidates_from_line_options(
        self,
        candidates: set[tuple[str, ...]],
        line_options: tuple[tuple[tuple[str, str], ...], ...],
        max_candidates: int,
    ) -> bool:
        if any(not options for options in line_options):
            return False
        product_size = 1
        for options in line_options:
            product_size *= len(options)
        if product_size > max_candidates:
            return False

        # Swap the two equal angles and, together, the two lines inside both
        # angles.  Single-side swaps would turn an angle into its supplement.
        line_orders = (
            (0, 1, 2, 3),
            (2, 3, 0, 1),
            (1, 0, 3, 2),
            (3, 2, 1, 0),
        )
        for raw_lines in itertools.product(*line_options):
            for order in line_orders:
                ordered = tuple(raw_lines[index] for index in order)
                raw = tuple(name for pair in ordered for name in pair)
                stmt = Statement.from_tokens(("eqangle",) + raw, self.dep_graph)
                if stmt is None:
                    continue
                if not self._semantic_statement_guard(stmt):
                    continue
                if not self._visual_segment_guard(stmt):
                    continue
                if self._find_eqangle_equivalent(stmt) is None:
                    continue
                candidates.add(raw)
                if len(candidates) >= max_candidates:
                    return True
        return False

    def _iter_eqangle_alias_tuples(self) -> tuple[tuple[str, ...], ...]:
        candidates: set[tuple[str, ...]] = set()
        max_candidates = int(os.getenv("NEWCLID_EQANGLE_ALIAS_CANDIDATE_LIMIT", "4000"))
        for existing in tuple(self.dep_graph.hyper_graph.keys()):
            if existing.predicate.NAME != "eqangle" or len(existing.args) < 8:
                continue
            if not is_strict_statement(existing):
                continue
            a, b, c, d, e, f, g, h = existing.args[:8]
            line_options = (
                self._line_endpoint_variants(a, b),
                self._line_endpoint_variants(c, d),
                self._line_endpoint_variants(e, f),
                self._line_endpoint_variants(g, h),
            )
            if self._add_eqangle_alias_candidates_from_line_options(
                candidates, line_options, max_candidates
            ):
                return tuple(sorted(candidates))
        for existing in tuple(self.dep_graph.hyper_graph.keys()):
            if existing.predicate.NAME != "angle3_eq" or len(existing.args) < 6:
                continue
            if not is_strict_statement(existing):
                continue
            a, b, c, d, e, f = existing.args[:6]
            line_options = (
                self._line_endpoint_variants(a, b),
                self._line_endpoint_variants(b, c),
                self._line_endpoint_variants(d, e),
                self._line_endpoint_variants(e, f),
            )
            if self._add_eqangle_alias_candidates_from_line_options(
                candidates, line_options, max_candidates
            ):
                return tuple(sorted(candidates))
        return tuple(sorted(candidates))

    def _cache_eqangle_premise_aliases(
        self, theorem: "Rule", points: list[str]
    ) -> set[Dependency]:
        res: set[Dependency] = set()
        premises = theorem.premises
        first = premises[0]
        variables = theorem.variables()
        variables_in_first = set(first[1:])
        variables_not_in_first = [v for v in variables if v not in variables_in_first]
        for args in self._iter_eqangle_alias_tuples():
            mapping: dict[str, str] = {}
            ok = True
            for variable, point in zip(first[1:], args):
                if variable not in mapping:
                    mapping[variable] = point
                elif mapping[variable] != point:
                    ok = False
                    break
            if not ok:
                continue
            for extra_mapping in (
                {v: p for v, p in zip(variables_not_in_first, point_list)}
                for point_list in itertools.product(points, repeat=len(variables_not_in_first))
            ):
                merged_mapping = dict(mapping)
                merged_mapping.update(extra_mapping)
                if not self._mapping_passes_triangle_visibility_precheck(
                    theorem, merged_mapping
                ):
                    continue
                new_conclusions = self.apply_theorem(theorem, merged_mapping)
                if new_conclusions:
                    res.update(new_conclusions)
        return res

    def cache_midp_premise_theorem(self, theorem, points):
        statement_list = self.dep_graph.numerical_checked_midp
        res: set[Dependency] = set()
        premise = theorem.premises[0]
        variables = theorem.variables()
        variables_in_premise = set(premise[1:])
        variables_not_in_premise = list(set(variables) - variables_in_premise)
        for statement in statement_list:
            # args = [p.name for p in statement.args]
            args = statement
            assert len(args) == 3
            args_permutation = {
                (args[0], args[1], args[2]),
                (args[0], args[2], args[1]),
            }
            for args in args_permutation:
                mapping = {}
                flag = True
                for v, p in zip(premise[1:], args):
                    if v not in mapping:
                        mapping[v] = p
                    elif mapping[v] != p:
                        flag = False
                        break
                if not flag:
                    continue

                for extra_mapping in (
                    {v: p for v, p in zip(variables_not_in_premise, point_list)}
                    for point_list in itertools.product(
                        points, repeat=len(variables_not_in_premise)
                    )
                ):
                    mapping.update(extra_mapping)
                    # logging.info(f"{theorem} mapping {mapping=}")
                    new_conclusions = self.apply_theorem(theorem, mapping)
                    if new_conclusions:
                        res.update(new_conclusions)
        return res

    def _get_simple4_cache(self, predicate_name: str) -> list[tuple[str, ...]]:
        candidates: set[tuple[str, ...]] = set()
        if predicate_name not in {"cong", "para", "perp"}:
            raise ValueError(f"Unsupported simple4 predicate: {predicate_name}")
        if self._numeric_candidate_acceleration_enabled():
            candidates.update(
                getattr(self.dep_graph, f"numerical_checked_{predicate_name}", ())
            )
        if predicate_name in {"para", "perp"}:
            candidates.update(
                iter_strict_line_relation_candidates(self.dep_graph, predicate_name)
            )

        # Numerical caches are only candidate accelerators. Explicitly proved
        # facts must remain matchable even when the drawing is approximate.
        for statement in self.dep_graph.hyper_graph:
            if statement.predicate.NAME != predicate_name or len(statement.args) < 4:
                continue
            if not is_strict_statement(statement):
                continue
            candidates.add(tuple(point.name for point in statement.args[:4]))
        return sorted(candidates)

    def _iter_simple4_permutations(
        self, predicate_name: str, args: tuple[str, ...]
    ) -> tuple[tuple[str, str, str, str], ...]:
        variants = {
            (args[0], args[1], args[2], args[3]),
            (args[1], args[0], args[2], args[3]),
            (args[0], args[1], args[3], args[2]),
            (args[1], args[0], args[3], args[2]),
            (args[2], args[3], args[0], args[1]),
            (args[3], args[2], args[0], args[1]),
            (args[2], args[3], args[1], args[0]),
            (args[3], args[2], args[1], args[0]),
        }
        permutations: set[tuple[str, str, str, str]] = set()
        for variant in variants:
            statement = Statement.from_tokens((predicate_name,) + variant, self.dep_graph)
            if statement is None:
                continue
            # Parsing validates the candidate, but matching must retain endpoint
            # roles. Re-canonicalizing here collapses all variants and loses
            # shared-vertex bindings such as perp A B B C.
            permutations.add(variant)
        return tuple(sorted(permutations))

    def _record_cache_branch(self, branch_name: str, theorem: "Rule") -> None:
        self.cache_branch_hits[branch_name] = self.cache_branch_hits.get(branch_name, 0) + 1
        logging.debug("matcher cache branch %s for %s", branch_name, theorem.descrption)

    def _triangle_relation_points_from_mapping(
        self,
        clause: tuple[str, ...],
        mapping: dict[str, str],
    ) -> Optional[tuple[tuple[Point, Point, Point], tuple[Point, Point, Point]]]:
        if not clause or clause[0] not in self._TRIANGLE_RELATION_PREDICATES:
            return None
        if len(clause) < 7:
            return None
        names: list[str] = []
        for token in clause[1:7]:
            if self._is_rule_variable(token):
                name = mapping.get(token)
                if name is None:
                    return None
            else:
                name = token
            names.append(name)
        points: list[Point] = []
        for name in names:
            point = self.dep_graph.symbols_graph.name2node.get(name)
            if not isinstance(point, Point):
                return None
            points.append(point)
        return (
            (points[0], points[1], points[2]),
            (points[3], points[4], points[5]),
        )

    def _mapping_passes_triangle_visibility_precheck(
        self,
        theorem: "Rule",
        mapping: dict[str, str],
    ) -> bool:
        for clause in theorem.premises + theorem.conclusions:
            triangles = self._triangle_relation_points_from_mapping(clause, mapping)
            if triangles is None:
                continue
            left, right = triangles
            if not self.dep_graph.has_visible_polygon_edges(left):
                return False
            if not self.dep_graph.has_visible_polygon_edges(right):
                return False
        return True

    def _iter_angle3_relation_candidates(
        self, predicate_name: str
    ) -> tuple[tuple[str, ...], ...]:
        candidates: set[tuple[str, ...]] = set()
        for statement in tuple(self.dep_graph.hyper_graph.keys()):
            if statement.predicate.NAME != predicate_name or len(statement.args) < 6:
                continue
            if is_strict_statement(statement):
                candidates.add(tuple(point.name for point in statement.args[:6]))
        if (
            predicate_name == "angle3_eq"
            and self._numeric_candidate_acceleration_enabled()
        ):
            candidates.update(self.dep_graph.numerical_checked_angle3_eq)
        return tuple(sorted(candidates))

    def _is_direct_angle3_triangle_rule(self, theorem: "Rule") -> bool:
        conclusion_names = {
            conclusion[0] for conclusion in theorem.conclusions if conclusion
        }
        return bool(
            conclusion_names & self._TRIANGLE_RELATION_PREDICATES
            and any(
                premise
                and premise[0] in {"angle3_eq", "angle3_supp"}
                for premise in theorem.premises
            )
        )

    def cache_angle3_triangle_theorem(self, theorem: "Rule") -> set[Dependency]:
        """Join strict three-point-angle facts before generic point matching."""
        angle_index = next(
            (
                index
                for index, premise in enumerate(theorem.premises)
                if premise and premise[0] in {"angle3_eq", "angle3_supp"}
            ),
            None,
        )
        if angle_index is None:
            return set()
        seed = theorem.premises[angle_index]
        candidates = self._iter_angle3_relation_candidates(seed[0])
        if not candidates:
            return set()
        variables = tuple(theorem.variables())
        unmapped = tuple(variable for variable in variables if variable not in seed[1:])
        points = tuple(
            point.name
            for point in self.dep_graph.symbols_graph.nodes_of_type(Point)
        )
        result: set[Dependency] = set()
        for args in candidates:
            if self._match_deadline_reached():
                break
            mapping = self._unify_premise_with_args(seed, args)
            if mapping is None:
                continue
            assignments = itertools.product(points, repeat=len(unmapped))
            for extra in assignments:
                if self._match_deadline_reached():
                    return result
                merged = dict(mapping)
                merged.update(dict(zip(unmapped, extra)))
                if not self._mapping_passes_triangle_visibility_precheck(
                    theorem, merged
                ):
                    continue
                dependencies = self.apply_theorem(theorem, merged)
                if dependencies:
                    result.update(dependencies)
        return result

    def _iter_fact_premise_candidates(
        self, premise: tuple[str, ...]
    ) -> tuple[tuple[str, ...], ...]:
        predicate = premise[0]
        arity = len(premise) - 1
        if predicate in {"angle3_eq", "angle3_supp"}:
            return self._iter_angle3_relation_candidates(predicate)
        if predicate in {"eqangle", "eqratio", "simtri", "simtrir"}:
            return self._iter_numeric_and_strict_candidates(predicate, arity)
        if predicate in {"cong", "para", "perp"}:
            return tuple(self._get_simple4_cache(predicate))
        if predicate == "coll":
            return tuple(iter_strict_coll_candidates(self.dep_graph))
        if predicate == "midp":
            return tuple(iter_strict_midp_candidates(self.dep_graph))
        candidates: set[tuple[str, ...]] = set()
        for statement in tuple(self.dep_graph.hyper_graph.keys()):
            if statement.predicate.NAME != predicate or len(statement.args) != arity:
                continue
            if not is_strict_statement(statement):
                continue
            if not all(hasattr(point, "name") for point in statement.args):
                continue
            candidates.add(tuple(point.name for point in statement.args))
        return tuple(sorted(candidates))

    def _is_fact_join_triangle_rule(self, theorem: "Rule") -> bool:
        conclusion_names = {
            conclusion[0] for conclusion in theorem.conclusions if conclusion
        }
        if not conclusion_names & self._TRIANGLE_RELATION_PREDICATES:
            return False
        seedable = {
            "angle3_eq",
            "angle3_supp",
            "eqangle",
            "eqratio",
            "cong",
            "para",
            "perp",
            "coll",
            "midp",
            "simtri",
            "simtrir",
        }
        return any(
            premise and premise[0] in seedable for premise in theorem.premises
        )

    def cache_fact_join_triangle_theorem(self, theorem: "Rule") -> set[Dependency]:
        """Join an existing strict premise before expanding remaining points."""
        candidates_by_index: list[tuple[int, tuple[tuple[str, ...], ...]]] = []
        for index, premise in enumerate(theorem.premises):
            if not premise:
                continue
            candidates = self._iter_fact_premise_candidates(premise)
            if candidates:
                candidates_by_index.append((index, candidates))
        if not candidates_by_index:
            return set()
        seed_index, seed_candidates = min(
            candidates_by_index,
            key=lambda item: (
                len(item[1]),
                -len(
                    {
                        token
                        for token in theorem.premises[item[0]][1:]
                        if self._is_rule_variable(token)
                    }
                ),
                item[0],
            ),
        )
        seed = theorem.premises[seed_index]
        variables = tuple(theorem.variables())
        unmapped = tuple(variable for variable in variables if variable not in seed[1:])
        points = tuple(
            point.name
            for point in self.dep_graph.symbols_graph.nodes_of_type(Point)
        )
        result: set[Dependency] = set()
        for args in seed_candidates:
            if self._match_deadline_reached():
                break
            mapping = self._unify_premise_with_args(seed, args)
            if mapping is None:
                continue
            for extra in itertools.product(points, repeat=len(unmapped)):
                if self._match_deadline_reached():
                    return result
                merged = dict(mapping)
                merged.update(dict(zip(unmapped, extra)))
                if not self._mapping_passes_triangle_visibility_precheck(
                    theorem, merged
                ):
                    continue
                dependencies = self.apply_theorem(theorem, merged)
                if dependencies:
                    result.update(dependencies)
        return result

    def _is_rule_variable(self, token: str) -> bool:
        return bool(token) and str.isalpha(token[0]) and token not in _RULE_LITERAL_TOKENS

    def _project_clause_for_native_matcher(
        self, clause: tuple[str, ...] | list[str]
    ) -> list[str]:
        projected = list(clause)
        if projected and projected[0] == "shape" and len(projected) >= 2:
            return [projected[0]] + projected[2:]
        return projected

    def _theorem_uses_hybrid_normal_matching(self, theorem: "Rule") -> bool:
        return any(
            premise and premise[0] in self._HYBRID_NORMAL_PREDICATES
            for premise in theorem.premises
        )

    def _theorem_uses_shape_cong_matching(self, theorem: "Rule") -> bool:
        predicates = {premise[0] for premise in theorem.premises if premise}
        return "shape" in predicates and "cong" in predicates

    def _shape_mapping_from_statement(
        self,
        premise: tuple[str, ...],
        statement: Statement,
    ) -> Optional[dict[str, str]]:
        if premise[0] != "shape" or statement.predicate.NAME != "shape":
            return None
        if len(premise) < 3 or len(statement.args) != len(premise) - 1:
            return None
        if premise[1] != statement.args[0]:
            return None
        mapping: dict[str, str] = {}
        for variable, point in zip(premise[2:], statement.args[1:]):
            if not self._is_rule_variable(variable):
                if variable != point.name:
                    return None
                continue
            previous = mapping.get(variable)
            if previous is not None and previous != point.name:
                return None
            mapping[variable] = point.name
        return mapping

    def cache_shape_cong_theorem(self, theorem: "Rule") -> set[Dependency]:
        shape_indices = [
            index
            for index, premise in enumerate(theorem.premises)
            if premise and premise[0] == "shape"
        ]
        cong_indices = [
            index
            for index, premise in enumerate(theorem.premises)
            if premise and premise[0] == "cong"
        ]
        if len(shape_indices) != 1 or len(cong_indices) != 1:
            return set()

        shape_premise = theorem.premises[shape_indices[0]]
        cong_premise = theorem.premises[cong_indices[0]]
        dependencies: set[Dependency] = set()
        shape_statements = tuple(
            statement
            for statement in self.dep_graph.hyper_graph
            if statement.predicate.NAME == "shape"
        )
        for shape_statement in shape_statements:
            mapping = self._shape_mapping_from_statement(
                shape_premise, shape_statement
            )
            if mapping is None:
                continue

            cong_matches: list[tuple[dict[str, str], Statement]] = []
            for args in self._iter_simple4_cache_role_args("cong"):
                merged = self._unify_premise_with_args(
                    cong_premise, args, mapping
                )
                if merged is None:
                    continue
                candidate = Statement.from_tokens(
                    translate_sentence(merged, cong_premise), self.dep_graph
                )
                resolved = (
                    self._resolve_premise_statement(candidate)
                    if candidate is not None
                    else None
                )
                if resolved is not None:
                    cong_matches.append((merged, resolved))

            for merged_mapping, cong_statement in cong_matches:
                why: list[Statement] = [shape_statement, cong_statement]
                valid = True
                for index, premise in enumerate(theorem.premises):
                    if index in shape_indices or index in cong_indices:
                        continue
                    translated = Statement.from_tokens(
                        translate_sentence(merged_mapping, premise),
                        self.dep_graph,
                    )
                    resolved = (
                        self._resolve_premise_statement(translated)
                        if translated is not None
                        else None
                    )
                    if resolved is None:
                        valid = False
                        break
                    why.append(resolved)
                if not valid:
                    continue

                for conclusion in theorem.conclusions:
                    statement = Statement.from_tokens(
                        translate_sentence(merged_mapping, conclusion),
                        self.dep_graph,
                    )
                    if statement is None or not self._statement_ok_as_conclusion(
                        statement, why
                    ):
                        continue
                    dependencies.add(
                        Dependency.mk(statement, theorem.descrption, tuple(why))
                    )
        return dependencies

    def _should_use_hybrid_simple4_premise(self, theorem: "Rule") -> bool:
        return (
            sum(
                1
                for premise in theorem.premises
                if premise and premise[0] in {"perp", "para"}
            )
            >= 2
        )

    def _line_relation_premises_cover_variables(self, theorem: "Rule") -> bool:
        relation_variables = {
            token
            for premise in theorem.premises
            if premise and premise[0] in {"perp", "para"}
            for token in premise[1:]
            if self._is_rule_variable(token)
        }
        return set(theorem.variables()).issubset(relation_variables)

    def _premise_seed_priority(self, premise: tuple[str, ...]) -> tuple[int, int]:
        return (
            self._HYBRID_SEED_PRIORITY.get(premise[0], 999),
            len({token for token in premise[1:] if self._is_rule_variable(token)}),
        )

    def _choose_hybrid_seed_premise_index(self, theorem: "Rule") -> Optional[int]:
        best_index: Optional[int] = None
        best_rank: tuple[int, int] | None = None
        for index, premise in enumerate(theorem.premises):
            if not premise or premise[0] not in self._HYBRID_NORMAL_PREDICATES:
                continue
            rank = self._premise_seed_priority(premise)
            if best_rank is None or rank < best_rank:
                best_index = index
                best_rank = rank
        return best_index

    def _iter_strict_graph_simple4_args(
        self, predicate_name: str
    ) -> Iterable[tuple[str, str, str, str]]:
        seen: set[tuple[str, str, str, str]] = set()
        for stmt in tuple(self.dep_graph.hyper_graph.keys()):
            if stmt.predicate.NAME != predicate_name or len(stmt.args) < 4:
                continue
            if not is_strict_statement(stmt):
                continue
            args = tuple(point.name for point in stmt.args[:4])
            for variant in self._iter_simple4_permutations(predicate_name, args):
                if variant not in seen:
                    seen.add(variant)
                    yield variant

    def _iter_line_relation_role_args(
        self, predicate_name: str
    ) -> Iterable[tuple[str, str, str, str]]:
        seen: set[tuple[str, str, str, str]] = set()
        for args in iter_strict_line_relation_candidates(self.dep_graph, predicate_name):
            for variant in self._iter_simple4_permutations(predicate_name, args):
                if variant not in seen:
                    seen.add(variant)
                    yield variant

    def _iter_simple4_cache_role_args(
        self, predicate_name: str
    ) -> Iterable[tuple[str, str, str, str]]:
        seen: set[tuple[str, str, str, str]] = set()
        for args in self._get_simple4_cache(predicate_name):
            for variant in self._iter_simple4_permutations(predicate_name, args):
                if variant not in seen:
                    seen.add(variant)
                    yield variant

    def _iter_strict_circle_seed_args(
        self, premise: tuple[str, ...]
    ) -> Iterable[tuple[str, ...]]:
        needed = len(premise) - 1
        if needed < 2:
            return ()
        seen: set[tuple[str, ...]] = set()
        for stmt in tuple(self.dep_graph.hyper_graph.keys()):
            if stmt.predicate.NAME != "circle" or len(stmt.args) < needed:
                continue
            if not is_strict_statement(stmt):
                continue
            center = stmt.args[0].name
            boundary = [point.name for point in stmt.args[1:]]
            if len(boundary) < needed - 1:
                continue
            for combo in itertools.permutations(boundary, needed - 1):
                candidate = (center,) + combo
                if candidate not in seen:
                    seen.add(candidate)
                    yield candidate

    def _iter_hybrid_premise_candidate_args(
        self, premise: tuple[str, ...]
    ) -> Iterable[tuple[str, ...]]:
        predicate = premise[0]
        if predicate == "coll":
            return iter_strict_coll_candidates(self.dep_graph)
        if predicate == "midp":
            return iter_strict_midp_candidates(self.dep_graph)
        if predicate in {"perp", "para", "cong"}:
            if predicate in {"perp", "para"}:
                return self._iter_line_relation_role_args(predicate)
            return self._iter_simple4_cache_role_args(predicate)
        if predicate == "circle":
            return self._iter_strict_circle_seed_args(premise)
        return ()

    def _select_hybrid_next_premise_index(
        self,
        theorem: "Rule",
        remaining_indices: tuple[int, ...],
        mapping: dict[str, str],
    ) -> Optional[int]:
        best_index: Optional[int] = None
        best_rank: tuple[int, int, int, int] | None = None
        for index in remaining_indices:
            premise = theorem.premises[index]
            predicate = premise[0]
            variables = [
                token
                for token in premise[1:]
                if self._is_rule_variable(token)
            ]
            unbound = {token for token in variables if token not in mapping}
            if unbound and predicate not in self._HYBRID_NORMAL_PREDICATES:
                continue
            bound_count = len(variables) - len(unbound)
            rank = (
                len(unbound),
                0 if not unbound else 1,
                self._HYBRID_SEED_PRIORITY.get(predicate, 999),
                -bound_count,
            )
            if best_rank is None or rank < best_rank:
                best_index = index
                best_rank = rank
        return best_index

    def _unify_premise_with_args(
        self,
        premise: tuple[str, ...],
        args: tuple[str, ...],
        base_mapping: Optional[dict[str, str]] = None,
    ) -> Optional[dict[str, str]]:
        if len(premise) - 1 != len(args):
            return None
        mapping = dict(base_mapping or {})
        for token, arg in zip(premise[1:], args):
            if self._is_rule_variable(token):
                bound = mapping.get(token)
                if bound is None:
                    mapping[token] = arg
                elif bound != arg:
                    return None
            elif token != arg:
                return None
        return mapping

    def _hybrid_premise_resolution_candidates(
        self,
        premise: tuple[str, ...],
        mapping: dict[str, str],
    ) -> Iterable[tuple[dict[str, str], Statement]]:
        tokens = premise[1:]
        if all(not self._is_rule_variable(token) or token in mapping for token in tokens):
            stmt = Statement.from_tokens(translate_sentence(mapping, premise), self.dep_graph)
            resolved = self._resolve_premise_statement(stmt) if stmt is not None else None
            if resolved is not None:
                yield dict(mapping), resolved
            return

        predicate = premise[0]
        if predicate not in self._HYBRID_NORMAL_PREDICATES:
            return

        for args in self._iter_hybrid_premise_candidate_args(premise):
            merged = self._unify_premise_with_args(premise, args, mapping)
            if merged is None:
                continue
            stmt = Statement.from_tokens(translate_sentence(merged, premise), self.dep_graph)
            resolved = self._resolve_premise_statement(stmt) if stmt is not None else None
            if resolved is not None:
                yield merged, resolved

    def _hybrid_premise_order(self, theorem: "Rule", seed_index: int) -> list[int]:
        remaining = [index for index in range(len(theorem.premises)) if index != seed_index]
        remaining.sort(key=lambda index: self._premise_seed_priority(theorem.premises[index]))
        return [seed_index] + remaining

    def _cache_hybrid_normal_theorem_step(
        self,
        theorem: "Rule",
        remaining_indices: tuple[int, ...],
        mapping: dict[str, str],
        why: tuple[Statement, ...],
        out: set[Dependency],
    ) -> None:
        if not remaining_indices:
            for conclusion in theorem.conclusions:
                s = Statement.from_tokens(
                    translate_sentence(mapping, conclusion), self.dep_graph
                )
                if s is None or not self._statement_ok_as_conclusion(s, why):
                    continue
                out.add(Dependency.mk(s, theorem.descrption, why))
            return

        premise_index = self._select_hybrid_next_premise_index(
            theorem, remaining_indices, mapping
        )
        if premise_index is None:
            return
        next_remaining_indices = tuple(
            index for index in remaining_indices if index != premise_index
        )
        premise = theorem.premises[premise_index]
        for next_mapping, resolved in self._hybrid_premise_resolution_candidates(
            premise, mapping
        ):
            if resolved in why:
                next_why = why
            else:
                next_why = why + (resolved,)
            self._cache_hybrid_normal_theorem_step(
                theorem,
                next_remaining_indices,
                next_mapping,
                next_why,
                out,
            )

    def cache_hybrid_normal_theorem(self, theorem: "Rule", points: list[str]) -> set[Dependency]:
        del points
        seed_index = self._choose_hybrid_seed_premise_index(theorem)
        if seed_index is None:
            return set()
        seed_premise = theorem.premises[seed_index]
        remaining_indices = tuple(
            index for index in range(len(theorem.premises)) if index != seed_index
        )
        res: set[Dependency] = set()
        seen_seed_mappings: set[tuple[tuple[str, str], ...]] = set()
        for seed_mapping, resolved in self._hybrid_premise_resolution_candidates(
            seed_premise, {}
        ):
            key = tuple(sorted(seed_mapping.items()))
            if key in seen_seed_mappings:
                continue
            seen_seed_mappings.add(key)
            self._cache_hybrid_normal_theorem_step(
                theorem,
                remaining_indices,
                seed_mapping,
                (resolved,),
                res,
            )
        return res

    def cache_simple4_premise_theorem(self, theorem: "Rule", points: list[str]):
        res: set[Dependency] = set()
        premise = theorem.premises[0]
        statement_list = self._get_simple4_cache(premise[0])
        variables = theorem.variables()
        variables_in_premise = set(premise[1:])
        variables_not_in_premise = list(set(variables) - variables_in_premise)
        for statement in statement_list:
            assert len(statement) == 4
            for args in self._iter_simple4_permutations(premise[0], statement):
                mapping: dict[str, str] = {}
                flag = True
                for v, p in zip(premise[1:], args):
                    if v not in mapping:
                        mapping[v] = p
                    elif mapping[v] != p:
                        flag = False
                        break
                if not flag:
                    continue
                for extra_mapping in (
                    {v: p for v, p in zip(variables_not_in_premise, point_list)}
                    for point_list in itertools.product(
                        points, repeat=len(variables_not_in_premise)
                    )
                ):
                    merged_mapping = dict(mapping)
                    merged_mapping.update(extra_mapping)
                    if not self._mapping_passes_triangle_visibility_precheck(
                        theorem, merged_mapping
                    ):
                        continue
                    new_conclusions = self.apply_theorem(theorem, merged_mapping)
                    if new_conclusions:
                        res.update(new_conclusions)
        return res

    def cache_simple4_conclusion_theorem(self, theorem: "Rule", points: list[str]):
        res: set[Dependency] = set()
        conclusion = theorem.conclusions[0]
        statement_list = self._get_simple4_cache(conclusion[0])
        variables = theorem.variables()
        variables_in_conclusion = set(conclusion[1:])
        variables_not_in_conclusion = list(set(variables) - variables_in_conclusion)
        for statement in statement_list:
            assert len(statement) == 4
            for args in self._iter_simple4_permutations(conclusion[0], statement):
                mapping: dict[str, str] = {}
                flag = True
                for v, p in zip(conclusion[1:], args):
                    if v not in mapping:
                        mapping[v] = p
                    elif mapping[v] != p:
                        flag = False
                        break
                if not flag:
                    continue
                for extra_mapping in (
                    {v: p for v, p in zip(variables_not_in_conclusion, point_list)}
                    for point_list in itertools.product(
                        points, repeat=len(variables_not_in_conclusion)
                    )
                ):
                    merged_mapping = dict(mapping)
                    merged_mapping.update(extra_mapping)
                    if not self._mapping_passes_triangle_visibility_precheck(
                        theorem, merged_mapping
                    ):
                        continue
                    new_conclusions = self.apply_theorem(theorem, merged_mapping)
                    if new_conclusions:
                        res.update(new_conclusions)
        return res

    def cache_simtri_premise_theorem(self, theorem, points):
        statement_list = None
        res: set[Dependency] = set()
        premise = theorem.premises[0]
        variables = theorem.variables()
        if premise[0] == "simtri":
            statement_list = self._iter_numeric_and_strict_candidates("simtri", 6)
        elif premise[0] == "simtrir":
            statement_list = self._iter_numeric_and_strict_candidates("simtrir", 6)
        variables_in_premise = set(premise[1:])
        variables_not_in_premise = list(set(variables) - variables_in_premise)
        for statement in statement_list:
            if self._match_deadline_reached():
                break
            # args = [p.name for p in statement.args]
            args = statement
            assert len(args) == 6
            if not self._mapping_passes_triangle_visibility_precheck(
                theorem,
                {
                    premise[1]: args[0],
                    premise[2]: args[1],
                    premise[3]: args[2],
                    premise[4]: args[3],
                    premise[5]: args[4],
                    premise[6]: args[5],
                },
            ):
                continue
            args_permutation = {
                (args[0], args[1], args[2], args[3], args[4], args[5]),
                (args[0], args[2], args[1], args[3], args[5], args[4]),
                (args[1], args[0], args[2], args[4], args[3], args[5]),
                (args[1], args[2], args[0], args[4], args[5], args[3]),
                (args[2], args[0], args[1], args[5], args[3], args[4]),
                (args[2], args[1], args[0], args[5], args[4], args[3]),
                (args[3], args[4], args[5], args[0], args[1], args[2]),
                (args[3], args[5], args[4], args[0], args[2], args[1]),
                (args[4], args[3], args[5], args[1], args[0], args[2]),
                (args[4], args[5], args[3], args[1], args[2], args[0]),
                (args[5], args[3], args[4], args[2], args[0], args[1]),
                (args[5], args[4], args[3], args[2], args[1], args[0]),
            }
            for args in args_permutation:
                mapping = {}
                flag = True
                for v, p in zip(premise[1:], args):
                    if v not in mapping:
                        mapping[v] = p
                    elif mapping[v] != p:
                        flag = False
                        break
                if not flag:
                    continue

                for extra_mapping in (
                    {v: p for v, p in zip(variables_not_in_premise, point_list)}
                    for point_list in itertools.product(
                        points, repeat=len(variables_not_in_premise)
                    )
                ):
                    merged_mapping = dict(mapping)
                    merged_mapping.update(extra_mapping)
                    if not self._mapping_passes_triangle_visibility_precheck(
                        theorem, merged_mapping
                    ):
                        continue
                    new_conclusions = self.apply_theorem(theorem, merged_mapping)
                    if new_conclusions:
                        res.update(new_conclusions)
        return res

    def cache_normal_theorem(self, theorem: "Rule", points):
        premises = theorem.premises
        point_ids = [
            (p.num.x, p.num.y)
            for p in self.dep_graph.symbols_graph.nodes_of_type(Point)
        ]
        list_premises = [
            self._project_clause_for_native_matcher(premise) for premise in premises
        ]
        with _suppress_native_stdout():
            mappings = matchinC.mapping_normal_theorem(list_premises, point_ids)
        res: set[Dependency] = set()

        for mapping in mappings:
            why = []
            flag = False
            for key in mapping:
                mapping[key] = points[mapping[key]]
            if not self._mapping_passes_triangle_visibility_precheck(theorem, mapping):
                continue
            for premise in premises:
                s = Statement.from_tokens(
                    translate_sentence(mapping, premise), self.dep_graph
                )
                resolved_premise = self._resolve_premise_statement(s) if s is not None else None
                if resolved_premise is None:
                    flag = True
                    break
                why.append(resolved_premise)
            if flag:
                continue
            for conclusion in theorem.conclusions:
                s = Statement.from_tokens(
                    translate_sentence(mapping, conclusion), self.dep_graph
                )
                if s is None or not self._statement_ok_as_conclusion(s, why):
                    continue
                dep = Dependency.mk(s, theorem.descrption, tuple(why))
                res.add(dep)

        return res

    def cache_simtri_conclusion_theorem(self, theorem: "Rule", points):
        statement_list = None
        res: set[Dependency] = set()
        conclusion = theorem.conclusions[0]
        variables = theorem.variables()
        if conclusion[0] == "simtri":
            statement_list = self._iter_numeric_and_strict_candidates("simtri", 6)
        elif conclusion[0] == "simtrir":
            statement_list = self._iter_numeric_and_strict_candidates("simtrir", 6)
        variables_in_premise = set(conclusion[1:])
        variables_not_in_premise = list(set(variables) - variables_in_premise)
        for statement in statement_list:
            if self._match_deadline_reached():
                break
            # args = [p.name for p in statement.args]
            args = statement
            assert len(args) == 6
            if not self._mapping_passes_triangle_visibility_precheck(
                theorem,
                {
                    conclusion[1]: args[0],
                    conclusion[2]: args[1],
                    conclusion[3]: args[2],
                    conclusion[4]: args[3],
                    conclusion[5]: args[4],
                    conclusion[6]: args[5],
                },
            ):
                continue
            args_permutation = {
                (args[0], args[1], args[2], args[3], args[4], args[5]),
                (args[0], args[2], args[1], args[3], args[5], args[4]),
                (args[1], args[0], args[2], args[4], args[3], args[5]),
                (args[1], args[2], args[0], args[4], args[5], args[3]),
                (args[2], args[0], args[1], args[5], args[3], args[4]),
                (args[2], args[1], args[0], args[5], args[4], args[3]),
                (args[3], args[4], args[5], args[0], args[1], args[2]),
                (args[3], args[5], args[4], args[0], args[2], args[1]),
                (args[4], args[3], args[5], args[1], args[0], args[2]),
                (args[4], args[5], args[3], args[1], args[2], args[0]),
                (args[5], args[3], args[4], args[2], args[0], args[1]),
                (args[5], args[4], args[3], args[2], args[1], args[0]),
            }
            for args in args_permutation:
                mapping = {}
                flag = True
                for v, p in zip(conclusion[1:], args):
                    if v not in mapping:
                        mapping[v] = p
                    elif mapping[v] != p:
                        flag = False
                        break
                if not flag:
                    continue

                for extra_mapping in (
                    {v: p for v, p in zip(variables_not_in_premise, point_list)}
                    for point_list in itertools.product(
                        points, repeat=len(variables_not_in_premise)
                    )
                ):
                    merged_mapping = dict(mapping)
                    merged_mapping.update(extra_mapping)
                    if not self._mapping_passes_triangle_visibility_precheck(
                        theorem, merged_mapping
                    ):
                        continue
                    new_conclusions = self.apply_theorem(theorem, merged_mapping)
                    if new_conclusions:
                        res.update(new_conclusions)
        return res

    def cache_eq_conclusion_theorem(self, theorem, points):
        statement_list = None
        res: set[Dependency] = set()
        premises = theorem.premises
        premise = theorem.conclusions[0]
        if premise[0] == "eqangle":
            statement_list = self._candidate_names_to_indices(
                self._iter_numeric_and_strict_candidates("eqangle", 8)
            )
        if premise[0] == "eqratio":
            statement_list = self._candidate_names_to_indices(
                self._iter_numeric_and_strict_candidates("eqratio", 8)
            )
        point_coors = [
            (p.num.x, p.num.y)
            for p in self.dep_graph.symbols_graph.nodes_of_type(Point)
        ]
        list_premises = [
            self._project_clause_for_native_matcher(premise)
        ] + [
            self._project_clause_for_native_matcher(premise) for premise in premises
        ]
        with _suppress_native_stdout():
            mappings = matchinC.mapping_eq_theorem(
                list_premises, point_coors, statement_list
            )

        for mapping in mappings:
            if self._match_deadline_reached():
                break
            why = []
            flag = False
            for key in mapping:
                mapping[key] = points[mapping[key]]
            for premise in premises:
                s = Statement.from_tokens(
                    translate_sentence(mapping, premise), self.dep_graph
                )
                resolved_premise = self._resolve_premise_statement(s) if s is not None else None
                if resolved_premise is None:
                    flag = True
                    break
                why.append(resolved_premise)
            if flag:
                continue
            for conclusion in theorem.conclusions:
                s = Statement.from_tokens(
                    translate_sentence(mapping, conclusion), self.dep_graph
                )
                if s is None or not self._statement_ok_as_conclusion(s, why):
                    continue
                dep = Dependency.mk(s, theorem.descrption, tuple(why))
                res.add(dep)

        return res

    def cache_theorem(self, theorem: "Rule"):
        start_time = time.time()

        # file_cache = None
        # write = False
        # read = False
        # mappings: list[dict[str, str]] = []

        # if self.runtime_cache_path is not None:
        #     with open(self.runtime_cache_path) as f:
        #         file_cache = json.load(f)
        #     if "matcher" not in file_cache:
        #         file_cache["matcher"] = {}
        #     if str(theorem) in file_cache["matcher"]:
        #         mappings = file_cache["matcher"][str(theorem)]
        #         read = True
        #     else:
        #         file_cache["matcher"][str(theorem)] = mappings
        #         write = True

        self.cache[theorem] = ()
        points = [p.name for p in self.dep_graph.symbols_graph.nodes_of_type(Point)]

        # logging.debug(
        #     f"{theorem} matching cache : before {len(self.cache[theorem])=} {read=} {write=} {len(mappings)=}"
        # )
        # if read:
        #     for mapping in mappings:
        #         new_conclusions = self.apply_theorem(theorem, mapping)
        #         if new_conclusions:
        #             res.update(new_conclusions)
        branch_name = "normal"
        if self._is_fact_join_triangle_rule(theorem):
            branch_name = "fact_join_triangle"
            res = self.cache_fact_join_triangle_theorem(theorem)
        elif (
            theorem.conclusions[0][0] == "simtri"
            or theorem.conclusions[0][0] == "simtrir"
        ):
            branch_name = f"simtri_conclusion:{theorem.conclusions[0][0]}"
            res = self.cache_simtri_conclusion_theorem(theorem, points)
            if theorem.premises and theorem.premises[0][0] == "eqangle":
                branch_name += "+eq_premise:eqangle"
                res.update(self.cache_eq_premise_theorem(theorem, points))
        elif theorem.premises[0][0] == "eqangle" or theorem.premises[0][0] == "eqratio":
            branch_name = f"eq_premise:{theorem.premises[0][0]}"
            res = self.cache_eq_premise_theorem(theorem, points)
        elif theorem.conclusions[0][0] in {"para", "perp", "cong"}:
            branch_name = f"simple4_conclusion:{theorem.conclusions[0][0]}"
            res = self.cache_simple4_conclusion_theorem(theorem, points)
            if theorem.descrption == "r20 Diameter is hypotenuse":
                hybrid_res = self.cache_hybrid_normal_theorem(theorem, points)
                if hybrid_res:
                    branch_name += "+hybrid_r20"
                    res.update(hybrid_res)
        elif theorem.premises[0][0] == "simtri" or theorem.premises[0][0] == "simtrir":
            branch_name = f"simtri_premise:{theorem.premises[0][0]}"
            res = self.cache_simtri_premise_theorem(theorem, points)
        elif theorem.premises[0][0] in {"para", "perp", "cong"}:
            if self._should_use_hybrid_simple4_premise(theorem):
                branch_name = f"hybrid_simple4_premise:{theorem.premises[0][0]}"
                res = self.cache_hybrid_normal_theorem(theorem, points)
                if not res and not self._line_relation_premises_cover_variables(theorem):
                    branch_name = f"simple4_premise:{theorem.premises[0][0]}"
                    res = self.cache_simple4_premise_theorem(theorem, points)
            else:
                branch_name = f"simple4_premise:{theorem.premises[0][0]}"
                res = self.cache_simple4_premise_theorem(theorem, points)
        elif (
            theorem.conclusions[0][0] == "eqangle"
            or theorem.conclusions[0][0] == "eqratio"
        ):
            branch_name = f"eq_conclusion:{theorem.conclusions[0][0]}"
            res = self.cache_eq_conclusion_theorem(theorem, points)
        elif theorem.premises[0][0] == "midp":
            branch_name = "midp_premise"
            res = self.cache_midp_premise_theorem(theorem, points)
        else:
            if self._theorem_uses_shape_cong_matching(theorem):
                branch_name = "shape_cong"
                res = self.cache_shape_cong_theorem(theorem)
            elif self._theorem_uses_hybrid_normal_matching(theorem):
                res = self.cache_hybrid_normal_theorem(theorem, points)
                if res:
                    branch_name = "hybrid_normal"
                else:
                    branch_name = "normal_fallback"
                    res = self.cache_normal_theorem(theorem, points)
            else:
                res = self.cache_normal_theorem(theorem, points)

        self._record_cache_branch(branch_name, theorem)
        self.rule_branch_by_name[theorem.descrption] = branch_name

        self.cache[theorem] = self._dedup_dependencies_by_statement(
            res,
            rule_name=theorem.descrption,
        )
        self.cache_signatures[theorem] = self._cache_signature(theorem)
        self.rule_cache_dep_count[theorem.descrption] = len(self.cache[theorem])
        self.rule_cache_call_count[theorem.descrption] = (
            self.rule_cache_call_count.get(theorem.descrption, 0) + 1
        )

        # if self.runtime_cache_path is not None and write:
        #     with open(self.runtime_cache_path, "w") as f:
        #         json.dump(file_cache, f)
        # logging.debug(
        #     f"{theorem} matching cache : now {len(self.cache[theorem])=} {read=} {write=} {len(mappings)=}"
        # )

        # record cache time
        elapsed_time = time.time() - start_time
        rule_name = theorem.descrption
        if rule_name not in self.rule_match_time:
            self.rule_match_time[rule_name] = 0
        self.rule_match_time[rule_name] += elapsed_time

    def get_rule_match_time_stats(self) -> dict[str, float]:
        """get the statistics of rule match time"""
        return self.rule_match_time.copy()

    def get_rule_profile_stats(self) -> dict[str, dict[str, int | float | str]]:
        rule_names = set(self.rule_match_time)
        rule_names.update(self.rule_cache_dep_count)
        rule_names.update(self.rule_yield_count)
        rule_names.update(self.rule_existing_skip_count)
        rule_names.update(self.rule_premise_recheck_fail_count)
        rule_names.update(self.rule_conclusion_dedup_count)
        rule_names.update(self.rule_branch_by_name)
        return {
            rule_name: {
                "branch": self.rule_branch_by_name.get(rule_name, "unknown"),
                "match_time_s": self.rule_match_time.get(rule_name, 0.0),
                "cache_dep_count": self.rule_cache_dep_count.get(rule_name, 0),
                "cache_call_count": self.rule_cache_call_count.get(rule_name, 0),
                "yield_count": self.rule_yield_count.get(rule_name, 0),
                "existing_skip_count": self.rule_existing_skip_count.get(rule_name, 0),
                "premise_recheck_fail_count": self.rule_premise_recheck_fail_count.get(rule_name, 0),
                "conclusion_dedup_count": self.rule_conclusion_dedup_count.get(rule_name, 0),
            }
            for rule_name in sorted(rule_names)
        }

    def reset_rule_match_time_stats(self):
        """Reset the rule match time statistics."""
        self.rule_match_time = {}
        self.rule_cache_dep_count = {}
        self.rule_cache_call_count = {}
        self.rule_yield_count = {}
        self.rule_existing_skip_count = {}
        self.rule_premise_recheck_fail_count = {}
        self.rule_conclusion_dedup_count = {}
        self.rule_branch_by_name = {}
