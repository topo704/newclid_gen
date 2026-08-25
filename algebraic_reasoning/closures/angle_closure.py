from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
from math import pi
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

from newclid.algebraic_reasoning.equation_record import EquationRecord
from newclid.dependencies.dependency import Dependency
from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.numerical.ordinary_angles import ordinary_angle
from newclid.predicates.line_relation_alias import materialize_shared_vertex_perp_aliases
from newclid.predicates.predicate import Predicate
from newclid.statement import Statement
from newclid.tools import fraction_to_ordinary_angle

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.numeric_solver import NumericGoalSolver
    from newclid.proof import ProofState


@dataclass
class AngleClosureContext:
    goal: Statement
    solver: "NumericGoalSolver"
    proof_state: "ProofState"
    dep_graph: "DependencyGraph"
    relevant_names: set[str]
    config: dict[str, Any]
    debug_enabled: bool = False
    algebraic_manipulator: Any | None = None
    reject_direct_relation: bool = False
    allow_graph_writes: bool = True

    @property
    def ar(self):
        """Return the explicit algebraic sink for this closure run.

        Ordinary solver calls use the persistent manipulator.  Dataset candidate
        probes pass a private copy so goal-local angle equations and solve caches
        cannot mutate the frozen proof state.
        """

        if self.algebraic_manipulator is not None:
            return self.algebraic_manipulator
        return self.dep_graph.ar


@dataclass
class AngleTarget:
    kind: Literal["value", "zero_relation", "one_relation"]
    expr: Any
    output_tokens: tuple[str, ...] | None


@dataclass
class AngleClosureResult:
    goal: Statement
    solved: bool
    target_value: Fraction | None
    relation_proved: bool
    inserted_statement: Statement | None
    dependency: Dependency | None
    dependencies: tuple[Statement, ...]
    blockers: list[dict[str, Any]]
    debug: dict[str, Any]


def numeric_angle_split_holds(
    a: Point,
    o: Point,
    m: Point,
    c: Point,
    *,
    tol: float = 1e-7,
) -> bool:
    """Apply the base angle-closure numeric test to one candidate split ray."""

    outer = ordinary_angle(a.num, o.num, c.num)
    left = ordinary_angle(a.num, o.num, m.num)
    right = ordinary_angle(m.num, o.num, c.num)
    if outer is None or left is None or right is None:
        return False
    if left <= tol or right <= tol or outer <= tol:
        return False
    return abs((left + right) - outer) <= tol


def _trace_jsonable(value: Any) -> Any:
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, Statement):
        return value.to_str()
    if isinstance(value, dict):
        return {str(key): _trace_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_trace_jsonable(item) for item in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def _angle_system_trace_stats(angle_system) -> dict[str, Any]:
    records = angle_system._all_records()
    source_counts: dict[str, int] = {}
    symbols: set[str] = set()
    for record in records:
        source_counts[record.source_rule] = source_counts.get(record.source_rule, 0) + 1
        symbols.update(sym.name for sym in record.free_symbols)
    return {
        "equation_count": len(records),
        "symbol_count": len(symbols),
        "source_rule_counts": dict(sorted(source_counts.items())),
    }


def _write_angle_closure_trace(
    ctx: AngleClosureContext,
    event: str,
    *,
    angle_system=None,
    **payload: Any,
) -> None:
    problem_path = getattr(ctx.proof_state, "problem_path", None)
    if problem_path is None:
        return
    try:
        problem_path.mkdir(parents=True, exist_ok=True)
        record = {
            "event": event,
            "goal": ctx.goal.to_str(),
            "relevant_names": sorted(ctx.relevant_names, key=Predicate.custom_key),
            **payload,
        }
        if angle_system is not None:
            record.update(_angle_system_trace_stats(angle_system))
        with (problem_path / "angle_closure_trace.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_trace_jsonable(record), ensure_ascii=False) + "\n")
            fh.flush()
    except Exception:
        return


def _support_metadata_from_keys(angle_system, support_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    all_records = {record.canonical_key: record for record in angle_system._all_records()}
    out: list[dict[str, Any]] = []
    for key in support_keys:
        record = all_records.get(key)
        if record is None:
            continue
        out.append(
            {
                "equation_key": key,
                "equation": str(record.eq),
                "rule_name": record.source_rule,
                "source_predicates": list(record.source_predicates),
                "dependencies": [stmt.to_str() for stmt in record.dependencies],
            }
        )
    return out


def _base_rule_name(rule_name: str | None) -> str:
    name = str(rule_name or "")
    for prefix in ("promoted::", "angle_closure::", "length_closure::"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    known_bases = (
        "circle_central_inscribed",
        "triangle_sum",
        "diameter_right_angle",
        "circle_isosceles",
        "perp",
        "para_simple",
        "same_ray_alias",
        "opp_ray_alias",
        "between_opp",
        "between_same_left",
        "between_same_right",
        "coll_numeric_topology",
        "eqangle",
        "aconst",
        "angle3_const",
        "angle3_eq",
        "angle3_supp",
        "angle3_affine",
    )
    for base in known_bases:
        if name == base or name.startswith(base + "::"):
            return base
    return name


def _primary_support_metadata(support_metadata: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not support_metadata:
        return None
    priority = {
        "circle_central_inscribed": 0,
        "diameter_right_angle": 0,
        "circle_isosceles": 1,
        "triangle_sum": 2,
        "perp": 3,
        "same_ray_alias": 4,
        "opp_ray_alias": 5,
        "between_opp": 6,
        "between_same_left": 7,
        "between_same_right": 8,
        "eqangle": 9,
        "aconst": 10,
        "angle3_const": 11,
        "angle3_eq": 12,
        "angle3_supp": 13,
        "angle3_affine": 14,
    }
    return min(
        support_metadata,
        key=lambda row: (
            priority.get(_base_rule_name(row.get("rule_name")), 100),
            len(row.get("dependencies", [])),
            str(row.get("equation", "")),
        ),
    )


def _canonical_angle_key(a: str, b: str, c: str) -> tuple[str, str, str]:
    if Predicate.compare(a, c) <= 0:
        return (a, b, c)
    return (c, b, a)


def _shared_vertex(a: Point, b: Point, c: Point, d: Point) -> tuple[Point, Point, Point] | None:
    common = {a.name, b.name} & {c.name, d.name}
    if len(common) != 1:
        return None
    (shared_name,) = tuple(common)
    mapping = {p.name: p for p in (a, b, c, d)}
    shared = mapping[shared_name]
    first = a if b.name == shared_name else b
    second = c if d.name == shared_name else d
    if len({first.name, shared.name, second.name}) < 3:
        return None
    return (first, shared, second)


def _ordinary_angle_fraction(a: Point, b: Point, c: Point) -> Fraction | None:
    ang = ordinary_angle(a.num, b.num, c.num)
    if ang is None:
        return None
    try:
        from newclid.tools import get_quotient

        return get_quotient(ang / pi)
    except Exception:
        return None


def _angle_expr_for_terms(angle_system, terms: Any, const: Any):
    if sp is None:
        return None
    expr = sp.simplify(const)
    for term in terms:
        expr += sp.simplify(term.coeff) * angle_system.symbol_for_points(term.a, term.b, term.c)
    return sp.simplify(expr)


def _triangle_store_key(names: tuple[str, str, str]) -> str:
    return "|".join(sorted(names, key=Predicate.custom_key))


def _triangle_support_key(names: tuple[str, str, str]) -> str:
    return f"triangle_sum::{_triangle_store_key(names)}"


def _goal_angle_triples(goal: Statement) -> list[tuple[str, str, str]]:
    name = goal.predicate.NAME
    args = goal.args
    if name == "angle3_compute":
        a, b, c = args
        return [(a.name, b.name, c.name)]
    if name == "angle3_const":
        a, b, c, _ = args
        return [(a.name, b.name, c.name)]
    if name in {"angle3_eq", "angle3_supp"}:
        a, b, c, d, e, f = args
        return [(a.name, b.name, c.name), (d.name, e.name, f.name)]
    if name == "angle3_affine":
        terms, _ = args
        return [(term.a.name, term.b.name, term.c.name) for term in terms]
    if name == "perp":
        triple = _shared_vertex(*args[:4])
        if triple is None:
            return []
        x, o, y = triple
        return [(x.name, o.name, y.name)]
    return []


def _stmt_name(stmt: Statement) -> str:
    return stmt.predicate.NAME


def _is_same_triangle(stmt: Statement, names: tuple[str, str, str]) -> bool:
    if stmt.predicate.NAME != "angle3_const":
        return False
    a, b, c, _ = stmt.args
    return {a.name, b.name, c.name} == set(names)


def _synthetic_support_row(rule_name: str, equation: str, dependencies: tuple[Statement, ...]) -> dict[str, Any]:
    return {
        "equation_key": f"angle_closure::synthetic::{rule_name}::{equation}",
        "equation": equation,
        "rule_name": f"angle_closure::{rule_name}",
        "source_predicates": [rule_name],
        "dependencies": [stmt.to_str() for stmt in dependencies],
    }


def _refine_human_support(
    ctx: AngleClosureContext,
    support_keys: tuple[str, ...],
    dependencies: tuple[Statement, ...],
) -> tuple[tuple[str, ...], tuple[Statement, ...], list[dict[str, Any]]]:
    angle_system = ctx.ar.angle3_system
    metadata = _support_metadata_from_keys(angle_system, support_keys)
    deps = tuple(sorted(set(dependencies), key=repr))
    if deps and any(_stmt_name(stmt) != "angle3_affine" for stmt in deps):
        deps = tuple(stmt for stmt in deps if _stmt_name(stmt) != "angle3_affine")

    dep_names = {_stmt_name(stmt) for stmt in deps}
    goal_triples = _goal_angle_triples(ctx.goal)
    human_keys = list(support_keys)
    extra_rows: list[dict[str, Any]] = []

    for triple in goal_triples:
        tri_consts = tuple(stmt for stmt in deps if _is_same_triangle(stmt, triple))
        tri_store_key = _triangle_store_key(triple)
        tri_support_key = _triangle_support_key(triple)
        if len(tri_consts) >= 2 and tri_store_key in angle_system.triangle_equations:
            if tri_support_key not in human_keys:
                human_keys.append(tri_support_key)
            deps = tri_consts
            if not any(_base_rule_name(row.get("rule_name")) == "triangle_sum" for row in metadata):
                record = angle_system.triangle_equations[tri_store_key]
                extra_rows.append(
                    {
                        "equation_key": tri_support_key,
                        "equation": str(record.eq),
                        "rule_name": record.source_rule,
                        "source_predicates": list(record.source_predicates),
                        "dependencies": [],
                    }
                )
            break

    if "same_ray" in dep_names and "angle3_const" in dep_names:
        keep = [stmt for stmt in deps if _stmt_name(stmt) in {"same_ray", "angle3_const"}]
        if keep:
            deps = tuple(sorted(set(keep), key=repr))
            extra_rows.append(_synthetic_support_row("same_ray_alias", "angle alias via same ray", deps))
    elif "opp_ray" in dep_names and "angle3_const" in dep_names:
        keep = [stmt for stmt in deps if _stmt_name(stmt) in {"opp_ray", "angle3_const"}]
        if keep:
            deps = tuple(sorted(set(keep), key=repr))
            extra_rows.append(_synthetic_support_row("opp_ray_alias", "supplementary alias via opposite ray", deps))
    elif "between" in dep_names and "angle3_const" in dep_names:
        keep = [stmt for stmt in deps if _stmt_name(stmt) in {"between", "angle3_const"}]
        if keep:
            deps = tuple(sorted(set(keep), key=repr))
            extra_rows.append(_synthetic_support_row("between_opp", "supplementary alias via between", deps))
    elif "circle" in dep_names and "midp" in dep_names:
        keep = [stmt for stmt in deps if _stmt_name(stmt) in {"circle", "midp"}]
        if keep:
            deps = tuple(sorted(set(keep), key=repr))
            extra_rows.append(
                _synthetic_support_row("diameter_right_angle", "inscribed right angle from diameter", deps)
            )
    elif "circle" in dep_names and ctx.goal.predicate.NAME == "angle3_eq":
        keep = [stmt for stmt in deps if _stmt_name(stmt) == "circle"]
        if keep:
            deps = tuple(sorted(set(keep), key=repr))
            extra_rows.append(_synthetic_support_row("circle_isosceles", "base angles in isosceles triangle", deps))
    elif "circle" in dep_names:
        keep = [stmt for stmt in deps if _stmt_name(stmt) == "circle"]
        if keep:
            deps = tuple(sorted(set(keep), key=repr))
            extra_rows.append(
                _synthetic_support_row(
                    "circle_central_inscribed",
                    "inscribed angle equals half of the corresponding central angle",
                    deps,
                )
            )
    elif "perp" in dep_names:
        keep = [stmt for stmt in deps if _stmt_name(stmt) == "perp"]
        if keep:
            deps = tuple(sorted(set(keep), key=repr))
            extra_rows.append(_synthetic_support_row("perp", "right angle from perpendicular lines", deps))

    if extra_rows:
        existing_keys = {row.get("equation_key") for row in metadata}
        metadata.extend(row for row in extra_rows if row.get("equation_key") not in existing_keys)

    return tuple(human_keys), deps, metadata


def build_angle_target(ctx: AngleClosureContext) -> AngleTarget | None:
    if sp is None:
        return None
    goal = ctx.goal
    angle_system = ctx.ar.angle3_system
    name = goal.predicate.NAME
    args = goal.args
    if name == "angle3_compute":
        a, b, c = args
        return AngleTarget(
            "value",
            angle_system.symbol_for_points(a, b, c),
            ("angle3_const", a.name, b.name, c.name, "<value>"),
        )
    if name == "angle3_const":
        a, b, c, value = args
        return AngleTarget(
            "zero_relation",
            sp.simplify(angle_system.symbol_for_points(a, b, c) - sp.Rational(value.numerator, value.denominator)),
            goal.predicate.to_tokens(args),
        )
    if name == "angle3_eq":
        a, b, c, d, e, f = args
        return AngleTarget(
            "zero_relation",
            sp.simplify(angle_system.symbol_for_points(a, b, c) - angle_system.symbol_for_points(d, e, f)),
            goal.predicate.to_tokens(args),
        )
    if name == "angle3_supp":
        a, b, c, d, e, f = args
        return AngleTarget(
            "one_relation",
            sp.simplify(angle_system.symbol_for_points(a, b, c) + angle_system.symbol_for_points(d, e, f)),
            goal.predicate.to_tokens(args),
        )
    if name == "angle3_affine":
        terms, const = args
        expr = _angle_expr_for_terms(angle_system, terms, const)
        if expr is None:
            return None
        return AngleTarget("zero_relation", expr, goal.predicate.to_tokens(args))
    if name == "perp":
        a, b, c, d = args
        triple = _shared_vertex(a, b, c, d)
        if triple is None:
            return None
        x, o, y = triple
        return AngleTarget(
            "zero_relation",
            sp.simplify(angle_system.symbol_for_points(x, o, y) - sp.Rational(1, 2)),
            ("angle3_const", x.name, o.name, y.name, "1pi/2"),
        )
    return None


class AngleEquationExtractor:
    def __init__(self, ctx: AngleClosureContext):
        self.ctx = ctx
        self.dep_graph = ctx.dep_graph
        self.angle_system = ctx.ar.angle3_system
        self.blockers: list[dict[str, Any]] = []
        self.added_count = 0
        self.added_keys: list[str] = []
        self.relevant_angle_keys: set[tuple[str, str, str]] = set()
        self.triangle_sum_added = 0
        self._other_points_cache: dict[tuple[str, ...], list[Point]] = {}
        self._same_ray_requests: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._opp_ray_requests: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.local_split_added = 0
        self.local_split_rounds = 0
        self.parallel_transversal_added = 0
        self.shape_angle_added = 0
        self.shared_vertex_perp_alias_inserted = 0

    def _cyclic_angle_keys(self, key: tuple[str, str, str]) -> set[tuple[str, str, str]]:
        a_name, b_name, c_name = key
        return {
            _canonical_angle_key(a_name, b_name, c_name),
            _canonical_angle_key(b_name, c_name, a_name),
            _canonical_angle_key(c_name, a_name, b_name),
        }

    def _expand_with_cyclic_companions(
        self, keys: set[tuple[str, str, str]]
    ) -> set[tuple[str, str, str]]:
        out: set[tuple[str, str, str]] = set()
        for key in keys:
            out.update(self._cyclic_angle_keys(key))
        return out

    def _angle_key_adjacent(
        self,
        left: tuple[str, str, str],
        right: tuple[str, str, str],
    ) -> bool:
        if left[1] == right[1]:
            return True
        return len(set(left) & set(right)) >= 2

    def _numeric_split_holds(
        self,
        a: Point,
        o: Point,
        m: Point,
        c: Point,
        *,
        tol: float = 1e-7,
    ) -> bool:
        return numeric_angle_split_holds(a, o, m, c, tol=tol)

    def _find_local_split_dependencies(
        self,
        a: Point,
        o: Point,
        m: Point,
        c: Point,
    ) -> list[Statement]:
        deps: list[Statement] = []
        target_left = _canonical_angle_key(a.name, o.name, m.name)
        target_right = _canonical_angle_key(m.name, o.name, c.name)
        names = {a.name, o.name, m.name, c.name}
        for stmt in self.dep_graph.hyper_graph.keys():
            if not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            stmt_names = {p.name for p in stmt.args if isinstance(p, Point)}
            if not stmt_names or not stmt_names <= names:
                continue
            name = stmt.predicate.NAME
            if name == "angle3_eq":
                x1, v1, y1, x2, v2, y2 = stmt.args
                left_key = _canonical_angle_key(x1.name, v1.name, y1.name)
                right_key = _canonical_angle_key(x2.name, v2.name, y2.name)
                if {left_key, right_key} == {target_left, target_right}:
                    deps.append(stmt)
            elif name == "eqangle" and len(stmt.args) >= 8:
                left = _shared_vertex(*stmt.args[:4])
                right = _shared_vertex(*stmt.args[4:8])
                if left is None or right is None:
                    continue
                l1, lv, l2 = left
                r1, rv, r2 = right
                left_key = _canonical_angle_key(l1.name, lv.name, l2.name)
                right_key = _canonical_angle_key(r1.name, rv.name, r2.name)
                if {left_key, right_key} == {target_left, target_right}:
                    deps.append(stmt)
            elif name in {"same_ray", "opp_ray", "between", "coll"}:
                deps.append(stmt)
        return sorted(set(deps), key=repr)

    def add_split_equation(
        self,
        a: Point,
        o: Point,
        m: Point,
        c: Point,
        deps: list[Statement],
        source_rule: str,
    ) -> None:
        if sp is None:
            return
        for key in (
            _canonical_angle_key(a.name, o.name, m.name),
            _canonical_angle_key(m.name, o.name, c.name),
            _canonical_angle_key(a.name, o.name, c.name),
        ):
            self.relevant_angle_keys.update(self._cyclic_angle_keys(key))
        expr = (
            self.angle_system.symbol_for_points(a, o, m)
            + self.angle_system.symbol_for_points(m, o, c)
            - self.angle_system.symbol_for_points(a, o, c)
        )
        before = self.added_count
        self._add_expr_zero(expr, deps, source_rule, ("local_split",))
        if self.added_count > before:
            self.local_split_added += 1

    def _split_candidates_for_angle(
        self,
        key: tuple[str, str, str],
    ) -> list[tuple[Point, Point, Point, Point]]:
        if not self.ctx.config.get("angle_closure_allow_numeric_local_split", False):
            return []
        a = self._point_by_name(key[0])
        o = self._point_by_name(key[1])
        c = self._point_by_name(key[2])
        if a is None or o is None or c is None:
            return []
        if not (
            self.dep_graph.has_visible_segment(o, a)
            and self.dep_graph.has_visible_segment(o, c)
        ):
            return []
        out: list[tuple[Point, Point, Point, Point]] = []
        for m in self._other_relevant_points({a.name, o.name, c.name}):
            if not self.dep_graph.has_visible_segment(o, m):
                continue
            if self._numeric_split_holds(a, o, m, c):
                out.append((a, o, m, c))
        return out

    def expand_local_splits(self, *, max_rounds: int = 3) -> dict[str, Any]:
        seed_keys = self._expand_with_cyclic_companions(
            {_canonical_angle_key(*triple) for triple in _goal_angle_triples(self.ctx.goal)}
        )
        universe = self._expand_with_cyclic_companions(set(self.relevant_angle_keys) | seed_keys)
        frontier = set(seed_keys)
        visited = set(seed_keys)
        rounds: list[dict[str, Any]] = []

        for round_idx in range(max_rounds):
            active = {
                key
                for key in universe
                if key in frontier or any(self._angle_key_adjacent(key, other) for other in frontier)
            }
            if not active:
                break

            before = self.added_count
            for key in sorted(active):
                for a, o, m, c in self._split_candidates_for_angle(key):
                    deps = self._find_local_split_dependencies(a, o, m, c)
                    self.add_split_equation(
                        a,
                        o,
                        m,
                        c,
                        deps,
                        f"angle_closure::local_split::round_{round_idx + 1}",
                    )

            self._add_triangle_sums_for_relevant_angles()
            added_this_round = self.added_count - before
            rounds.append(
                {
                    "round": round_idx + 1,
                    "active_angle_keys": [list(key) for key in sorted(active)],
                    "added_equations": added_this_round,
                }
            )
            self.local_split_rounds = round_idx + 1

            universe = self._expand_with_cyclic_companions(set(self.relevant_angle_keys) | universe)
            next_frontier = {
                key
                for key in universe
                if key not in visited and any(self._angle_key_adjacent(key, other) for other in active)
            }
            visited.update(active)
            if not next_frontier and added_this_round == 0:
                break
            frontier = next_frontier or active

        return {
            "rounds_attempted": self.local_split_rounds,
            "split_equations_added": self.local_split_added,
            "round_details": rounds,
        }

    def _record(self, eq, deps: tuple[Statement, ...], source_rule: str, source_predicates: tuple[str, ...]) -> EquationRecord:
        if sp is None:
            raise RuntimeError("sympy is required for angle closure")
        expr = sp.expand(eq.lhs - eq.rhs)
        canonical_key = f"angle_closure::{source_rule}::{sp.srepr(expr)}"
        return EquationRecord(
            eq=eq,
            kind="angle3_affine",
            source_rule=source_rule,
            source_predicates=source_predicates,
            dependencies=deps,
            free_symbols=tuple(sorted(eq.free_symbols, key=lambda s: s.name)),
            canonical_key=canonical_key,
        )

    def _add_record(self, record: EquationRecord) -> None:
        if record.eq in (True, False, getattr(sp, "true", True), getattr(sp, "false", False)):
            return
        if self.angle_system.system.add_equation(record):
            self.added_count += 1
            self.added_keys.append(record.canonical_key)

    def _add_expr_zero(self, expr, deps: list[Statement], source_rule: str, source_predicates: tuple[str, ...]) -> None:
        if sp is None:
            return
        expr = sp.simplify(expr)
        if expr == 0:
            return
        eq = sp.Eq(expr, sp.Integer(0))
        self._add_record(self._record(eq, tuple(sorted(set(deps), key=repr)), source_rule, source_predicates))

    def add_const_equation(self, a: Point, b: Point, c: Point, value: Fraction, deps: list[Statement], source_rule: str) -> None:
        if sp is None:
            return
        self.relevant_angle_keys.add(_canonical_angle_key(a.name, b.name, c.name))
        expr = self.angle_system.symbol_for_points(a, b, c) - sp.Rational(value.numerator, value.denominator)
        self._add_expr_zero(expr, deps, source_rule, (source_rule.split("::")[-1],))

    def add_eq_equation(self, a: Point, b: Point, c: Point, d: Point, e: Point, f: Point, deps: list[Statement], source_rule: str) -> None:
        self.relevant_angle_keys.add(_canonical_angle_key(a.name, b.name, c.name))
        self.relevant_angle_keys.add(_canonical_angle_key(d.name, e.name, f.name))
        expr = self.angle_system.symbol_for_points(a, b, c) - self.angle_system.symbol_for_points(d, e, f)
        self._add_expr_zero(expr, deps, source_rule, (source_rule.split("::")[-1],))

    def add_supp_equation(self, a: Point, b: Point, c: Point, d: Point, e: Point, f: Point, deps: list[Statement], source_rule: str) -> None:
        if sp is None:
            return
        self.relevant_angle_keys.add(_canonical_angle_key(a.name, b.name, c.name))
        self.relevant_angle_keys.add(_canonical_angle_key(d.name, e.name, f.name))
        expr = self.angle_system.symbol_for_points(a, b, c) + self.angle_system.symbol_for_points(d, e, f) - sp.Integer(1)
        self._add_expr_zero(expr, deps, source_rule, (source_rule.split("::")[-1],))

    def add_affine_equation(
        self,
        expr,
        deps: list[Statement],
        source_rule: str,
        source_predicates: tuple[str, ...],
    ) -> None:
        self._add_expr_zero(expr, deps, source_rule, source_predicates)

    def _point_by_name(self, name: str) -> Point | None:
        graph = self.dep_graph.symbols_graph
        try:
            return graph.name2node[name]
        except Exception:
            return None

    def _ray_key(self, a: Point, o: Point, b: Point) -> tuple[str, str, str]:
        left, right = sorted((a.name, b.name), key=Predicate.custom_key)
        return (left, o.name, right)

    def _other_relevant_points(self, forbidden: set[str]) -> list[Point]:
        cache_key = tuple(sorted(forbidden, key=Predicate.custom_key))
        cached = self._other_points_cache.get(cache_key)
        if cached is not None:
            return cached
        points = sorted(
            (
                p
                for p in self.dep_graph.symbols_graph.nodes_of_type(Point)
                if p.name in self.ctx.relevant_names and p.name not in forbidden
            ),
            key=lambda p: Predicate.custom_key(p.name),
        )
        self._other_points_cache[cache_key] = points
        return points

    def _line_points_with_deps(self, a: Point, b: Point) -> dict[str, tuple[Point, list[Statement]]]:
        points: dict[str, tuple[Point, list[Statement]]] = {
            a.name: (a, []),
            b.name: (b, []),
        }
        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME != "coll":
                continue
            if not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            stmt_points = [p for p in stmt.args if isinstance(p, Point)]
            names = {p.name for p in stmt_points}
            if a.name not in names or b.name not in names:
                continue
            for p in stmt_points:
                if p.name not in self.ctx.relevant_names:
                    continue
                old = points.get(p.name)
                deps = [stmt] if old is None else sorted(set(old[1] + [stmt]), key=repr)
                points[p.name] = (p, deps)
        return points

    def _is_alternate_side_for_transversal(self, left: Point, right: Point, t1: Point, t2: Point) -> bool:
        """Alternate interior directions must lie on opposite sides of the transversal."""
        if len({left.name, right.name, t1.name, t2.name}) < 4:
            return False
        try:
            line_vec = t2.num - t1.num
            left_vec = left.num - t1.num
            right_vec = right.num - t1.num
            left_cross = line_vec.x * left_vec.y - line_vec.y * left_vec.x
            right_cross = line_vec.x * right_vec.y - line_vec.y * right_vec.x
            return left_cross * right_cross < 0
        except Exception:
            return False

    def _apply_parallel_transversal_rules(self) -> None:
        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME != "para":
                continue
            if not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            a, b, c, d = stmt.args[:4]
            if len({a.name, b.name, c.name, d.name}) < 4:
                continue
            left_points = self._line_points_with_deps(a, b)
            right_points = self._line_points_with_deps(c, d)
            for v1, v1_deps in left_points.values():
                for r1, r1_deps in left_points.values():
                    if r1.name == v1.name:
                        continue
                    if not self.dep_graph.has_visible_segment(v1, r1):
                        continue
                    for v2, v2_deps in right_points.values():
                        if v2.name in {v1.name, r1.name} or not self.dep_graph.has_visible_segment(v1, v2):
                            continue
                        for r2, r2_deps in right_points.values():
                            if r2.name in {v2.name, v1.name, r1.name}:
                                continue
                            if len({r1.name, v1.name, v2.name}) < 3:
                                continue
                            if len({r2.name, v2.name, v1.name}) < 3:
                                continue
                            if not self.dep_graph.has_visible_segment(v2, r2):
                                continue
                            if not self._is_alternate_side_for_transversal(r1, r2, v1, v2):
                                continue
                            before = self.added_count
                            deps = [stmt] + v1_deps + r1_deps + v2_deps + r2_deps
                            self.add_eq_equation(
                                r1,
                                v1,
                                v2,
                                r2,
                                v2,
                                v1,
                                deps,
                                "angle_closure::parallel_transversal",
                            )
                            if self.added_count > before:
                                self.parallel_transversal_added += 1

    def _ensure_goal_triangle_sums(self) -> None:
        goal = self.ctx.goal
        name = goal.predicate.NAME
        if name == "angle3_compute":
            triples = [goal.args]
        elif name == "angle3_const":
            triples = [goal.args[:3]]
        elif name in {"angle3_eq", "angle3_supp"}:
            triples = [goal.args[:3], goal.args[3:6]]
        elif name == "angle3_affine":
            terms, _ = goal.args
            triples = [(term.a, term.b, term.c) for term in terms]
        elif name == "perp":
            a, b, c, d = goal.args
            triple = _shared_vertex(a, b, c, d)
            triples = [triple] if triple is not None else []
        else:
            triples = []
        for triple in triples:
            if triple is None:
                continue
            a, b, c = triple
            for cyc in ((a, b, c), (b, c, a), (c, a, b)):
                if self.angle_system.ensure_triangle_sum_points(*cyc, self.dep_graph):
                    self.triangle_sum_added += 1

    def _sync_existing_angle_statements(self) -> None:
        for stmt in self.dep_graph.hyper_graph.keys():
            if not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            name = stmt.predicate.NAME
            if name == "angle3_const":
                a, b, c, _ = stmt.args
                self.relevant_angle_keys.add(_canonical_angle_key(a.name, b.name, c.name))
            elif name == "angle3_eq":
                a, b, c, d, e, f = stmt.args
                self.relevant_angle_keys.add(_canonical_angle_key(a.name, b.name, c.name))
                self.relevant_angle_keys.add(_canonical_angle_key(d.name, e.name, f.name))
            elif name == "angle3_supp":
                a, b, c, d, e, f = stmt.args
                self.relevant_angle_keys.add(_canonical_angle_key(a.name, b.name, c.name))
                self.relevant_angle_keys.add(_canonical_angle_key(d.name, e.name, f.name))
            elif name == "angle3_affine":
                terms, _ = stmt.args
                for term in terms:
                    self.relevant_angle_keys.add(_canonical_angle_key(term.a.name, term.b.name, term.c.name))

    def _add_triangle_sums_for_relevant_angles(self) -> None:
        for a_name, b_name, c_name in sorted(self.relevant_angle_keys):
            a = self._point_by_name(a_name)
            b = self._point_by_name(b_name)
            c = self._point_by_name(c_name)
            if a is None or b is None or c is None:
                continue
            for cyc in ((a, b, c), (b, c, a), (c, a, b)):
                if self.angle_system.ensure_triangle_sum_points(*cyc, self.dep_graph):
                    self.triangle_sum_added += 1

    def _apply_same_ray_alias(self, a: Point, o: Point, b: Point, deps: list[Statement], source_rule: str) -> None:
        self.add_const_equation(a, o, b, Fraction(0, 1), deps, f"{source_rule}::const")
        for t in self._other_relevant_points({a.name, o.name, b.name}):
            if not self.dep_graph.has_visible_segment(o, t):
                continue
            self.add_eq_equation(t, o, a, t, o, b, deps, f"{source_rule}::rhs")

    def _apply_opp_ray_alias(self, a: Point, o: Point, b: Point, deps: list[Statement], source_rule: str) -> None:
        self.add_const_equation(a, o, b, Fraction(1, 1), deps, f"{source_rule}::const")
        for t in self._other_relevant_points({a.name, o.name, b.name}):
            if not self.dep_graph.has_visible_segment(o, t):
                continue
            self.add_supp_equation(t, o, a, t, o, b, deps, f"{source_rule}::rhs")

    def _queue_same_ray_alias(
        self,
        a: Point,
        o: Point,
        b: Point,
        deps: list[Statement],
        source_rule: str,
        priority: int,
    ) -> None:
        key = self._ray_key(a, o, b)
        payload = self._same_ray_requests.get(key)
        dep_set = tuple(sorted(set(deps), key=repr))
        if payload is None:
            self._same_ray_requests[key] = {
                "deps": dep_set,
                "source_rule": source_rule,
                "priority": priority,
            }
            return
        merged = tuple(sorted(set(payload["deps"]) | set(dep_set), key=repr))
        payload["deps"] = merged
        if priority < payload["priority"]:
            payload["priority"] = priority
            payload["source_rule"] = source_rule

    def _queue_opp_ray_alias(
        self,
        a: Point,
        o: Point,
        b: Point,
        deps: list[Statement],
        source_rule: str,
        priority: int,
    ) -> None:
        key = self._ray_key(a, o, b)
        payload = self._opp_ray_requests.get(key)
        dep_set = tuple(sorted(set(deps), key=repr))
        if payload is None:
            self._opp_ray_requests[key] = {
                "deps": dep_set,
                "source_rule": source_rule,
                "priority": priority,
            }
            return
        merged = tuple(sorted(set(payload["deps"]) | set(dep_set), key=repr))
        payload["deps"] = merged
        if priority < payload["priority"]:
            payload["priority"] = priority
            payload["source_rule"] = source_rule

    def _flush_topology_alias_requests(self) -> None:
        for a_name, o_name, b_name in sorted(self._same_ray_requests, key=lambda key: tuple(Predicate.custom_key(x) for x in key)):
            payload = self._same_ray_requests[(a_name, o_name, b_name)]
            a = self._point_by_name(a_name)
            o = self._point_by_name(o_name)
            b = self._point_by_name(b_name)
            if a is None or o is None or b is None:
                continue
            self._apply_same_ray_alias(a, o, b, list(payload["deps"]), payload["source_rule"])
        for a_name, o_name, b_name in sorted(self._opp_ray_requests, key=lambda key: tuple(Predicate.custom_key(x) for x in key)):
            payload = self._opp_ray_requests[(a_name, o_name, b_name)]
            a = self._point_by_name(a_name)
            o = self._point_by_name(o_name)
            b = self._point_by_name(b_name)
            if a is None or o is None or b is None:
                continue
            self._apply_opp_ray_alias(a, o, b, list(payload["deps"]), payload["source_rule"])

    def _apply_topology_rules(self) -> None:
        for stmt in self.dep_graph.hyper_graph.keys():
            if not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            name = stmt.predicate.NAME
            if name == "same_ray":
                a, o, b = stmt.args
                self._queue_same_ray_alias(a, o, b, [stmt], "angle_closure::same_ray_alias", 0)
            elif name == "opp_ray":
                a, o, b = stmt.args
                self._queue_opp_ray_alias(a, o, b, [stmt], "angle_closure::opp_ray_alias", 0)
            elif name == "between":
                a, b, c = stmt.args
                self._queue_opp_ray_alias(a, b, c, [stmt], "angle_closure::between_opp", 1)
                self._queue_same_ray_alias(b, a, c, [stmt], "angle_closure::between_same_left", 1)
                self._queue_same_ray_alias(a, c, b, [stmt], "angle_closure::between_same_right", 1)
            elif (
                name == "coll"
                and len(stmt.args) == 3
                and self.ctx.config.get("angle_closure_allow_numeric_topology", True)
            ):
                a, b, c = stmt.args
                orders = ((a, b, c), (b, a, c), (a, c, b))
                for x, o, y in orders:
                    try:
                        left = x.num - o.num
                        right = y.num - o.num
                    except Exception:
                        continue
                    dot = left.dot(right)
                    if close_enough(dot, 0.0):
                        continue
                    if dot < 0:
                        self._queue_opp_ray_alias(x, o, y, [stmt], "angle_closure::coll_numeric_topology", 2)
                    else:
                        self._queue_same_ray_alias(x, o, y, [stmt], "angle_closure::coll_numeric_topology", 2)
        self._flush_topology_alias_requests()

    def _apply_perp_para_rules(self) -> None:
        for stmt in self.dep_graph.hyper_graph.keys():
            if not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            name = stmt.predicate.NAME
            if name == "perp":
                triple = _shared_vertex(*stmt.args[:4])
                if triple is None:
                    continue
                x, o, y = triple
                self.add_const_equation(x, o, y, Fraction(1, 2), [stmt], "angle_closure::perp")
            elif name == "para":
                triple = _shared_vertex(*stmt.args[:4])
                if triple is None:
                    continue
                x, o, y = triple
                frac = _ordinary_angle_fraction(x, o, y)
                if frac in {Fraction(0, 1), Fraction(1, 1)}:
                    self.add_const_equation(x, o, y, frac, [stmt], "angle_closure::para_simple")

    def _apply_aconst_eqangle_rules(self) -> None:
        if not self.ctx.config.get("angle_closure_allow_numeric_angle_bridge", False):
            return
        for stmt in self.dep_graph.hyper_graph.keys():
            if not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            name = stmt.predicate.NAME
            if name == "aconst":
                a, b, c, d, value = stmt.args
                triple = _shared_vertex(a, b, c, d)
                if triple is None:
                    continue
                x, o, y = triple
                ordinary = _ordinary_angle_fraction(x, o, y)
                if ordinary is None:
                    continue
                if ordinary == value or ordinary == Fraction(1, 1) - value:
                    self.add_const_equation(x, o, y, ordinary, [stmt], "angle_closure::aconst")
            elif name == "eqangle" and len(stmt.args) >= 8:
                a, b, c, d, e, f, g, h = stmt.args[:8]
                left = _shared_vertex(a, b, c, d)
                right = _shared_vertex(e, f, g, h)
                if left is None or right is None:
                    continue
                l1, lv, l2 = left
                r1, rv, r2 = right
                left_ang = ordinary_angle(l1.num, lv.num, l2.num)
                right_ang = ordinary_angle(r1.num, rv.num, r2.num)
                if left_ang is None or right_ang is None:
                    continue
                if close_enough(left_ang, right_ang):
                    self.add_eq_equation(l1, lv, l2, r1, rv, r2, [stmt], "angle_closure::eqangle")
                elif close_enough(left_ang + right_ang, pi):
                    self.add_supp_equation(l1, lv, l2, r1, rv, r2, [stmt], "angle_closure::eqangle")

    def _apply_circle_midpoint_rules(self) -> None:
        midpoints: dict[tuple[str, str, str], Statement] = {}
        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME == "midp" and self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                m, a, b = stmt.args
                midpoints[(m.name, a.name, b.name)] = stmt
                midpoints[(m.name, b.name, a.name)] = stmt

        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME != "circle" or not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            points = stmt.args
            if len(points) < 3:
                continue
            o = points[0]
            circum_points = [p for p in points[1:] if p.name in self.ctx.relevant_names]
            for p, q in combinations(circum_points, 2):
                self.add_eq_equation(o, p, q, p, q, o, [stmt], "angle_closure::circle_isosceles")
                self.add_eq_equation(o, q, p, q, p, o, [stmt], "angle_closure::circle_isosceles")
            for a, b in combinations(points[1:], 2):
                mid_stmt = midpoints.get((o.name, a.name, b.name))
                if mid_stmt is None:
                    continue
                for x in circum_points:
                    if x.name in {a.name, b.name}:
                        continue
                    self.add_const_equation(a, x, b, Fraction(1, 2), [stmt, mid_stmt], "angle_closure::diameter_right_angle")

    def _numeric_central_inscribed_relation(
        self,
        a: Point,
        o: Point,
        x: Point,
        c: Point,
        *,
        tol: float = 1e-7,
    ) -> Literal["equal_half", "major_arc_branch", "none"]:
        central = ordinary_angle(a.num, o.num, c.num)
        inscribed = ordinary_angle(a.num, x.num, c.num)
        if central is None or inscribed is None:
            return "none"
        if central <= tol or inscribed <= tol:
            return "none"
        if abs((2.0 * inscribed) - central) <= tol:
            return "equal_half"
        if abs((2.0 * inscribed) + central - (2.0 * pi)) <= tol:
            return "major_arc_branch"
        return "none"

    def _apply_circle_central_inscribed_rules(self) -> None:
        if sp is None:
            return
        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME != "circle" or not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            points = stmt.args
            if len(points) < 4:
                continue
            o = points[0]
            circum_points = [p for p in points[1:] if p.name in self.ctx.relevant_names]
            for a, c in combinations(circum_points, 2):
                if len({o.name, a.name, c.name}) < 3:
                    continue
                for x in circum_points:
                    if x.name in {a.name, c.name}:
                        continue
                    if not (
                        self.dep_graph.has_visible_segment(x, a)
                        and self.dep_graph.has_visible_segment(x, c)
                    ):
                        continue
                    relation = self._numeric_central_inscribed_relation(a, o, x, c)
                    if relation == "none":
                        continue
                    self.relevant_angle_keys.update(
                        self._expand_with_cyclic_companions(
                            {
                                _canonical_angle_key(a.name, x.name, c.name),
                                _canonical_angle_key(a.name, o.name, c.name),
                            }
                        )
                    )
                    if relation == "equal_half":
                        expr = (
                            sp.Integer(2) * self.angle_system.symbol_for_points(a, x, c)
                            - self.angle_system.symbol_for_points(a, o, c)
                        )
                        source_rule = "angle_closure::circle_central_inscribed::minor"
                    else:
                        expr = (
                            sp.Integer(2) * self.angle_system.symbol_for_points(a, x, c)
                            + self.angle_system.symbol_for_points(a, o, c)
                            - sp.Integer(2)
                        )
                        source_rule = "angle_closure::circle_central_inscribed::major"
                    self.add_affine_equation(
                        expr,
                        [stmt],
                        source_rule,
                        ("circle_central_inscribed",),
                    )

    def _cong_statement(self, a: Point, b: Point, c: Point, d: Point) -> Statement | None:
        target = {
            frozenset((a.name, b.name)),
            frozenset((c.name, d.name)),
        }
        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME != "cong" or not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            p, q, r, s = stmt.args[:4]
            actual = {
                frozenset((p.name, q.name)),
                frozenset((r.name, s.name)),
            }
            if actual == target:
                return stmt
        return None

    def _shape_add_eq(
        self,
        a: Point,
        b: Point,
        c: Point,
        d: Point,
        e: Point,
        f: Point,
        deps: list[Statement],
        source_rule: str,
    ) -> None:
        before = self.added_count
        self.add_eq_equation(a, b, c, d, e, f, deps, source_rule)
        if self.added_count > before:
            self.shape_angle_added += 1

    def _shape_add_supp(
        self,
        a: Point,
        b: Point,
        c: Point,
        d: Point,
        e: Point,
        f: Point,
        deps: list[Statement],
        source_rule: str,
    ) -> None:
        before = self.added_count
        self.add_supp_equation(a, b, c, d, e, f, deps, source_rule)
        if self.added_count > before:
            self.shape_angle_added += 1

    def _apply_shape_angle_rules(self) -> None:
        parallelogram_like = {"parallelogram", "rectangle", "square", "rhombus"}
        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME != "shape" or not self.ctx.solver._stmt_in_relevant(stmt, self.ctx.relevant_names):
                continue
            shape = stmt.args[0]
            pts = stmt.args[1:]
            if len(pts) != 4:
                continue
            a, b, c, d = pts
            if len({a.name, b.name, c.name, d.name}) < 4:
                continue
            if shape in parallelogram_like:
                deps = [stmt]
                self._shape_add_eq(d, a, b, b, c, d, deps, "angle_closure::shape_parallelogram_opposite")
                self._shape_add_eq(a, b, c, c, d, a, deps, "angle_closure::shape_parallelogram_opposite")
                self._shape_add_supp(d, a, b, a, b, c, deps, "angle_closure::shape_parallelogram_adjacent")
                self._shape_add_supp(a, b, c, b, c, d, deps, "angle_closure::shape_parallelogram_adjacent")
            elif shape == "trapezoid":
                leg_cong = self._cong_statement(a, d, b, c)
                if leg_cong is None:
                    continue
                deps = [stmt, leg_cong]
                self._shape_add_eq(d, a, b, a, b, c, deps, "angle_closure::shape_isosceles_trapezoid_base")
                self._shape_add_eq(a, d, c, b, c, d, deps, "angle_closure::shape_isosceles_trapezoid_base")

    def extract(self) -> dict[str, Any]:
        if self.ctx.allow_graph_writes:
            self.shared_vertex_perp_alias_inserted = materialize_shared_vertex_perp_aliases(
                self.dep_graph,
                require_visible_legs=True,
            )
        else:
            self.shared_vertex_perp_alias_inserted = 0
        self._ensure_goal_triangle_sums()
        self._sync_existing_angle_statements()
        self._add_triangle_sums_for_relevant_angles()
        self._apply_perp_para_rules()
        self._apply_topology_rules()
        self._apply_parallel_transversal_rules()
        self._apply_shape_angle_rules()
        self._apply_aconst_eqangle_rules()
        self._apply_circle_midpoint_rules()
        self._apply_circle_central_inscribed_rules()
        return {
            "inserted_equation_count": self.added_count,
            "inserted_equation_keys": list(self.added_keys),
            "triangle_sum_added": self.triangle_sum_added,
            "topology_same_requests": len(self._same_ray_requests),
            "topology_opp_requests": len(self._opp_ray_requests),
            "relevant_angle_keys": [list(key) for key in sorted(self.relevant_angle_keys)],
            "local_split_equations_added": self.local_split_added,
            "local_split_rounds": self.local_split_rounds,
            "parallel_transversal_equations_added": self.parallel_transversal_added,
            "shape_angle_equations_added": self.shape_angle_added,
            "shared_vertex_perp_alias_inserted_count": self.shared_vertex_perp_alias_inserted,
            "blockers": self.blockers,
        }


def _original_angle_records(ctx: AngleClosureContext) -> tuple[EquationRecord, ...]:
    """Freeze the goal-local angle equations before affine elimination."""

    return tuple(ctx.ar.angle3_system._all_records())


def _matching_original_angle_records(
    ctx: AngleClosureContext,
    relation_expr: Any,
    records: tuple[EquationRecord, ...],
) -> tuple[EquationRecord, ...]:
    matcher = ctx.ar.angle3_system.system
    return tuple(
        record
        for record in records
        if matcher._relation_expr_matches_record(relation_expr, record)
    )


def run_angle_closure(ctx: AngleClosureContext) -> AngleClosureResult:
    target = build_angle_target(ctx)
    if target is None or sp is None:
        return AngleClosureResult(
            goal=ctx.goal,
            solved=False,
            target_value=None,
            relation_proved=False,
            inserted_statement=None,
            dependency=None,
            dependencies=tuple(),
            blockers=[{"reason": "unsupported_angle_goal"}],
            debug={"unsupported_reason": "unsupported_angle_goal"},
        )

    extractor = AngleEquationExtractor(ctx)
    extract_started = perf_counter()
    extract_debug = extractor.extract()
    extract_elapsed_time = perf_counter() - extract_started
    angle_system = ctx.ar.angle3_system
    goal = ctx.goal
    name = goal.predicate.NAME

    original_records = _original_angle_records(ctx)
    original_equations = [str(record.eq) for record in original_records]
    original_fingerprints = [record.equation_fingerprint for record in original_records]
    if ctx.reject_direct_relation and target.kind in {"zero_relation", "one_relation"}:
        relation_expr = target.expr
        if target.kind == "one_relation":
            relation_expr = sp.simplify(relation_expr - 1)
        direct_matches = _matching_original_angle_records(
            ctx, relation_expr, original_records
        )
        if direct_matches:
            debug = {
                "goal": goal.to_str(),
                "goal_type": name,
                "target_kind": target.kind,
                "target_expr": str(target.expr),
                "candidate_status": "duplicate",
                "duplicate_reason": "target_matches_original_equation",
                "original_equations": original_equations,
                "original_equation_fingerprints": original_fingerprints,
                "matching_original_equations": [
                    str(record.eq) for record in direct_matches
                ],
                "matching_original_equation_fingerprints": [
                    record.equation_fingerprint for record in direct_matches
                ],
                "extract_elapsed_time": extract_elapsed_time,
                **extract_debug,
            }
            return AngleClosureResult(
                goal=goal,
                solved=False,
                target_value=None,
                relation_proved=False,
                inserted_statement=None,
                dependency=None,
                dependencies=tuple(),
                blockers=extractor.blockers,
                debug=debug,
            )
    dependencies: tuple[Statement, ...] = tuple()
    target_value: Fraction | None = None
    relation_proved = False
    solved = False
    method = "angle_system_affine_query"
    include_support = bool(ctx.config.get("llm_include_premises", False))
    support_keys: tuple[str, ...] = tuple()
    support_metadata: list[dict[str, Any]] = []
    primary_support: dict[str, Any] | None = None
    affine_query_elapsed_time = 0.0

    _write_angle_closure_trace(
        ctx,
        "extract_done",
        angle_system=angle_system,
        elapsed_time=extract_elapsed_time,
        extract_debug=extract_debug,
    )

    def _attempt_solve(phase: str) -> None:
        nonlocal solved, target_value, relation_proved, dependencies, support_keys, affine_query_elapsed_time
        _write_angle_closure_trace(
            ctx,
            "attempt_solve_start",
            angle_system=angle_system,
            phase=phase,
            include_support=include_support,
        )
        solve_started = perf_counter()
        if name == "angle3_compute":
            result = angle_system.compute_value(goal, include_support=include_support)
            if result.value is not None:
                solved = True
                target_value = result.value
                dependencies = result.support_dependencies or result.dependencies
                support_keys = result.support_equation_keys
        elif name == "angle3_const":
            compute_stmt = Statement.from_tokens(
                ("angle3_compute", goal.args[0].name, goal.args[1].name, goal.args[2].name),
                ctx.dep_graph,
            )
            result = (
                angle_system.compute_value(compute_stmt, include_support=include_support)
                if compute_stmt is not None
                else None
            )
            solved = result is not None and result.value == goal.args[3]
            if solved and result is not None:
                relation_proved = True
                dependencies = result.support_dependencies or result.dependencies
                support_keys = result.support_equation_keys
        elif name == "angle3_eq":
            result = angle_system._solve_expr(
                angle_system.symbol_for_points(goal.args[0], goal.args[1], goal.args[2])
                - angle_system.symbol_for_points(goal.args[3], goal.args[4], goal.args[5]),
                goal,
                include_support=include_support,
            )
            solved = result.value == Fraction(0, 1)
            if solved:
                relation_proved = True
                dependencies = result.support_dependencies or result.dependencies
                support_keys = result.support_equation_keys
        elif name == "angle3_supp":
            result = angle_system._solve_expr(
                angle_system.symbol_for_points(goal.args[0], goal.args[1], goal.args[2])
                + angle_system.symbol_for_points(goal.args[3], goal.args[4], goal.args[5]),
                goal,
                include_support=include_support,
            )
            solved = result.value == Fraction(1, 1)
            if solved:
                relation_proved = True
                dependencies = result.support_dependencies or result.dependencies
                support_keys = result.support_equation_keys
        elif name == "angle3_affine":
            result = angle_system._solve_expr(
                _angle_expr_for_terms(angle_system, goal.args[0], goal.args[1]),
                goal,
                include_support=include_support,
            )
            solved = result.value == Fraction(0, 1)
            if solved:
                relation_proved = True
                dependencies = result.support_dependencies or result.dependencies
                support_keys = result.support_equation_keys
        elif name == "perp":
            a, b, c, d = goal.args
            triple = _shared_vertex(a, b, c, d)
            if triple is not None:
                x, o, y = triple
                synthetic = Statement.from_tokens(
                    ("angle3_const", x.name, o.name, y.name, "1pi/2"),
                    ctx.dep_graph,
                )
                compute_stmt = Statement.from_tokens(
                    ("angle3_compute", x.name, o.name, y.name),
                    ctx.dep_graph,
                )
                result = (
                    angle_system.compute_value(compute_stmt, include_support=include_support)
                    if synthetic is not None and compute_stmt is not None
                    else None
                )
                if synthetic is not None and result is not None and result.value == Fraction(1, 2):
                    solved = True
                    relation_proved = True
                    dependencies = result.support_dependencies or result.dependencies
                    support_keys = result.support_equation_keys
        affine_query_elapsed_time += perf_counter() - solve_started
        _write_angle_closure_trace(
            ctx,
            "attempt_solve_done",
            angle_system=angle_system,
            phase=phase,
            solved=solved,
            target_value=target_value,
            elapsed_time=perf_counter() - solve_started,
        )

    _attempt_solve("initial")
    split_debug: dict[str, Any] | None = None
    if not solved:
        split_max_rounds = int(ctx.config.get("angle_local_split_rounds", 1))
        if name == "angle3_compute":
            split_max_rounds = min(split_max_rounds, 1)
        _write_angle_closure_trace(
            ctx,
            "split_start",
            angle_system=angle_system,
            max_rounds=split_max_rounds,
        )
        split_started = perf_counter()
        split_debug = extractor.expand_local_splits(max_rounds=split_max_rounds)
        extract_elapsed_time += perf_counter() - split_started
        _write_angle_closure_trace(
            ctx,
            "split_done",
            angle_system=angle_system,
            elapsed_time=perf_counter() - split_started,
            split_debug=split_debug,
        )
        if split_debug.get("split_equations_added", 0) > 0:
            _attempt_solve("after_local_split")

    if include_support:
        support_keys, dependencies, support_metadata = _refine_human_support(
            ctx,
            support_keys,
            dependencies,
        )
        if not support_metadata:
            support_metadata = _support_metadata_from_keys(angle_system, support_keys)
        primary_support = _primary_support_metadata(support_metadata)
    else:
        support_keys = tuple()
        support_metadata = []
        primary_support = None

    debug = {
        "goal": goal.to_str(),
        "goal_type": name,
        "target_kind": target.kind,
        "target_expr": str(target.expr),
        "method": method,
        "solved": solved,
        "target_value": (
            fraction_to_ordinary_angle(target_value) if target_value is not None else None
        ),
        "dependencies": [st.to_str() for st in dependencies],
        "support_equation_keys": list(support_keys),
        "support_dependencies": [st.to_str() for st in dependencies],
        "support_equation_metadata": support_metadata,
        "primary_equation_metadata": primary_support,
        "original_equations": original_equations,
        "original_equation_fingerprints": original_fingerprints,
        "extract_elapsed_time": extract_elapsed_time,
        "promote_elapsed_time": 0.0,
        "affine_query_elapsed_time": affine_query_elapsed_time,
        "message_passing_elapsed_time": 0.0,
        **extract_debug,
    }
    if split_debug is not None:
        debug["local_split_debug"] = split_debug
    if not solved:
        debug["unsupported_reason"] = "angle_relation_not_proven"

    _write_angle_closure_trace(
        ctx,
        "finish",
        angle_system=angle_system,
        solved=solved,
        target_value=target_value,
        debug=debug,
    )

    return AngleClosureResult(
        goal=goal,
        solved=solved,
        target_value=target_value,
        relation_proved=relation_proved,
        inserted_statement=None,
        dependency=None,
        dependencies=dependencies,
        blockers=extractor.blockers,
        debug=debug,
    )
