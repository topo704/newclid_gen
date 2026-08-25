from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Iterable, Optional

from newclid.algebraic_reasoning.affine_system import AffineEquationSystem
from newclid.algebraic_reasoning.equation_record import EquationRecord
from newclid.predicates.predicate import Predicate
from newclid.tools import fraction_to_len, fraction_to_ordinary_angle

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.dependencies.dependency import Dependency
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.dependencies.symbols import Point
    from newclid.statement import Statement


ANGLE3_AFFINE_REASON = "Angle3 Affine"


def _angle3_trace_enabled() -> bool:
    explicit = os.getenv("GENESISGEO_SOLVE_GOAL_TRACE")
    if explicit is not None:
        return explicit != "0"
    return os.getenv("GENESISGEO_RUNNER_PHASE_LOG") is not None


def _angle3_trace_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _angle3_trace_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_angle3_trace_jsonable(v) for v in value]
    return value


def _write_angle3_trace(problem_path: Any, event: str, **payload: Any) -> None:
    if not _angle3_trace_enabled() or problem_path is None:
        return
    try:
        trace_path = Path(problem_path) / "solve_goal_trace.jsonl"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "event": event,
            "time": time.time(),
            "perf_time": time.perf_counter(),
        }
        record.update(payload)
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_angle3_trace_jsonable(record), ensure_ascii=False) + "\n")
            fh.flush()
    except Exception:
        return


@dataclass(frozen=True)
class Angle3QueryResult:
    value: Optional[Any]
    dependencies: tuple["Statement", ...]
    support_equation_keys: tuple[str, ...] = tuple()
    support_dependencies: tuple["Statement", ...] = tuple()


class ThreePointAngleSystem:
    def __init__(self) -> None:
        self.system = AffineEquationSystem("angle3_affine")
        self.triangle_equations: dict[str, EquationRecord] = {}
        self.committed_known_values: dict[Any, Any] = {}
        self.known_values: dict[Any, Any] = {}
        self._known_value_priorities: dict[Any, int] = {}
        self._constant_record_priorities: dict[str, int] = {}

    def _known_value_rank(self, value: Any) -> int:
        fraction_value = self._expr_to_fraction(value)
        if fraction_value is not None:
            return 2
        if getattr(value, "free_symbols", set()):
            return -1
        return 1

    def _prefer_known_value(self, current: Any, incoming: Any) -> bool:
        current_rank = self._known_value_rank(current)
        incoming_rank = self._known_value_rank(incoming)
        if incoming_rank != current_rank:
            return incoming_rank > current_rank
        try:
            return False
        except Exception:
            return False

    def _constant_priority(self, statement: "Statement") -> int:
        """Prefer direct/topological angle facts over trig inversions."""
        dependency = statement.dep_graph.hyper_graph.get(statement)
        reason = getattr(dependency, "reason", "") if dependency is not None else ""
        if reason == "Premise":
            return 100
        if reason.startswith("Angle3Bridge["):
            bridge_name = reason[len("Angle3Bridge[") : -1]
            if bridge_name in {
                "perp_to_angle3_const",
                "same_ray_to_angle3_const",
                "opp_ray_to_angle3_const",
            }:
                return 90
            if "topology_alias" in bridge_name:
                return 85
            if bridge_name == "angle3_value_to_angle3_const":
                return 80
            if bridge_name == "aconst_to_angle3_const":
                return 70
            if bridge_name == "trigconst_to_angle3_const":
                return 40
        return 60

    def _remove_constant_record(self, record: EquationRecord) -> None:
        key = record.canonical_key
        self.system.equations_by_key.pop(key, None)
        if record.equation_fingerprint:
            if self.system.equation_key_by_fingerprint.get(record.equation_fingerprint) == key:
                self.system.equation_key_by_fingerprint.pop(record.equation_fingerprint, None)
        self._constant_record_priorities.pop(key, None)
        self.system._invalidate_solve_cache()

    def _conflicting_constant_records(
        self, symbol: Any, value: Any
    ) -> list[tuple[EquationRecord, int]]:
        conflicts: list[tuple[EquationRecord, int]] = []
        for record in self.system.equations_by_key.values():
            pair = self._extract_single_symbol_value_record(record)
            if pair is None or pair[0] != symbol:
                continue
            try:
                same_value = bool(sp.simplify(pair[1] - value) == 0)
            except Exception:
                same_value = False
            if not same_value:
                conflicts.append(
                    (
                        record,
                        self._constant_record_priorities.get(record.canonical_key, 60),
                    )
                )
        return conflicts

    def _symbol_has_committed_rational_value(self, symbol: Any) -> bool:
        return self._expr_to_fraction(self.committed_known_values.get(symbol)) is not None

    def _extract_single_symbol_value_record(
        self, record: EquationRecord
    ) -> tuple[Any, Any] | None:
        if sp is None:
            return None
        symbols = tuple(sorted(record.eq.free_symbols, key=lambda sym: sym.name))
        if len(symbols) != 1:
            return None
        symbol = symbols[0]
        try:
            lhs = sp.simplify(record.eq.lhs)
            rhs = sp.simplify(record.eq.rhs)
        except Exception:
            return None
        if lhs == symbol and not getattr(rhs, "free_symbols", set()):
            return symbol, rhs
        if rhs == symbol and not getattr(lhs, "free_symbols", set()):
            return symbol, lhs
        return None

    def _should_skip_angle3_value_record(self, record: EquationRecord) -> bool:
        if record.source_rule != "angle3_value":
            return False
        pair = self._extract_single_symbol_value_record(record)
        if pair is None:
            return False
        symbol, _ = pair
        return self._symbol_has_committed_rational_value(symbol)

    def _remember_known_value(
        self,
        symbol: Any,
        value: Any,
        *,
        committed: bool = False,
        priority: int | None = None,
    ) -> None:
        if sp is None:
            return
        try:
            value = sp.simplify(value)
        except Exception:
            return
        if getattr(value, "free_symbols", set()):
            return
        should_update_known = False
        current = self.known_values.get(symbol)
        current_priority = self._known_value_priorities.get(symbol, 0)
        should_update = current is None
        if priority is not None and current is not None:
            should_update = priority > current_priority
        elif priority is None and current is not None:
            should_update = self._prefer_known_value(current, value)
        if should_update:
            self.known_values[symbol] = value
            if priority is not None:
                self._known_value_priorities[symbol] = priority
            should_update_known = True
        should_update_committed = False
        if committed:
            committed_current = self.committed_known_values.get(symbol)
            committed_should_update = committed_current is None
            if priority is not None and committed_current is not None:
                committed_should_update = priority > current_priority
            elif priority is None and committed_current is not None:
                committed_should_update = self._prefer_known_value(
                    committed_current, value
                )
            if committed_should_update:
                self.committed_known_values[symbol] = value
                should_update_committed = True
        if getattr(symbol, "is_Symbol", False):
            if should_update_known or should_update_committed:
                self.system.remember_known_value(
                    symbol, value, committed=should_update_committed
                )

    def remember_known_value(
        self,
        symbol: Any,
        value: Any,
        *,
        committed: bool = False,
        priority: int | None = None,
    ) -> None:
        self._remember_known_value(
            symbol,
            value,
            committed=committed,
            priority=priority,
        )

    def export_known_values(self) -> dict[Any, Any]:
        out = self.system.export_known_values()
        out.update(self.committed_known_values)
        return out

    def export_feedback_known_values(self) -> dict[Any, Any]:
        out = self.system.export_feedback_known_values()
        out.update(self.known_values)
        return out

    def _remember_known_values_from_solution(
        self,
        solved: dict[Any, Any],
        *,
        exclude_symbols: Iterable[Any] = (),
    ) -> int:
        excluded = set(exclude_symbols)
        inserted = 0
        for symbol, value in solved.items():
            if symbol in excluded:
                continue
            name = getattr(symbol, "name", "")
            if not name.startswith("ANG3__"):
                continue
            before = self.known_values.get(symbol)
            self._remember_known_value(symbol, value)
            after = self.known_values.get(symbol)
            if after is not None and after != before:
                inserted += 1
        return inserted

    def canonical_names(self, a: str, b: str, c: str) -> tuple[str, str, str]:
        if Predicate.compare(a, c) <= 0:
            return (a, b, c)
        return (c, b, a)

    def symbol_for_names(self, a: str, b: str, c: str):
        if sp is None:
            raise RuntimeError("sympy is required for ThreePointAngleSystem")
        a, b, c = self.canonical_names(a, b, c)
        return sp.Symbol(f"ANG3__{a}__{b}__{c}", real=True)

    def symbol_for_points(self, a: "Point", b: "Point", c: "Point"):
        return self.symbol_for_names(a.name, b.name, c.name)

    def _dependencies(self, items: Iterable["Statement"]) -> tuple["Statement", ...]:
        return tuple(sorted(set(items), key=repr))

    def _make_record(
        self,
        *,
        eq,
        dependencies: tuple["Statement", ...],
        source_rule: str,
        source_predicates: tuple[str, ...],
        canonical_key: str,
        promoted_from_residual: bool = False,
    ) -> EquationRecord:
        if sp is None:
            raise RuntimeError("sympy is required for ThreePointAngleSystem")
        return EquationRecord(
            eq=eq,
            kind="angle3_affine",
            source_rule=source_rule,
            source_predicates=source_predicates,
            dependencies=dependencies,
            free_symbols=tuple(sorted(eq.free_symbols, key=lambda s: s.name)),
            canonical_key=canonical_key,
            promoted_from_residual=promoted_from_residual,
        )

    def _is_trivial_equation(self, eq) -> bool:
        if sp is None:
            return eq is True or eq is False
        return eq in (True, False, sp.true, sp.false)

    def _fraction_to_expr(self, value: Fraction):
        if sp is None:
            raise RuntimeError("sympy is required for ThreePointAngleSystem")
        return sp.Rational(value.numerator, value.denominator)

    def _expr_to_fraction(self, value: Any) -> Optional[Fraction]:
        if sp is None:
            if isinstance(value, Fraction):
                return value
            return None
        try:
            simplified = sp.simplify(value)
        except Exception:
            return None
        if getattr(simplified, "free_symbols", set()):
            return None
        try:
            numer, denom = simplified.as_numer_denom()
        except Exception:
            return None
        if not (bool(numer.is_integer) and bool(denom.is_integer)):
            return None
        return Fraction(int(numer), int(denom))

    def _statement_dependencies(self, statement: "Statement") -> tuple["Statement", ...]:
        dep = statement.dep_graph.hyper_graph.get(statement)
        if dep is not None:
            return (dep.statement,)
        return (statement,)

    def ensure_triangle_sum_points(
        self,
        a: "Point",
        b: "Point",
        c: "Point",
        dep_graph: "DependencyGraph",
    ) -> bool:
        if len({a.name, b.name, c.name}) < 3:
            return False
        if not dep_graph.has_visible_polygon_edges((a, b, c)):
            return False
        tri_key = "|".join(sorted((a.name, b.name, c.name), key=Predicate.custom_key))
        if tri_key in self.triangle_equations:
            return False
        if sp is None:
            return False
        from newclid.statement import Statement

        coll_tokens = ("coll",) + tuple(
            sorted((a.name, b.name, c.name), key=Predicate.custom_key)
        )
        coll_stmt = Statement.from_tokens(coll_tokens, dep_graph)
        if coll_stmt is not None and coll_stmt.check_numerical():
            return False
        sa = self.symbol_for_points(a, b, c)
        sb = self.symbol_for_points(b, c, a)
        sc = self.symbol_for_points(c, a, b)
        eq = sp.Eq(sa + sb + sc, sp.Integer(1))
        if self._is_trivial_equation(eq):
            return False
        record = self._make_record(
            eq=eq,
            dependencies=tuple(),
            source_rule="triangle_sum",
            source_predicates=("triangle_sum",),
            canonical_key=f"triangle_sum::{tri_key}",
        )
        self.triangle_equations[tri_key] = record
        return True

    def ensure_triangle_sums_for_statement(self, statement: "Statement") -> None:
        args = statement.args
        if statement.predicate.NAME in {"angle3_const", "angle3_value"}:
            a, b, c, _ = args
            self.ensure_triangle_sum_points(a, b, c, statement.dep_graph)
        elif statement.predicate.NAME in {"angle3_eq", "angle3_supp"}:
            a, b, c, d, e, f = args
            self.ensure_triangle_sum_points(a, b, c, statement.dep_graph)
            self.ensure_triangle_sum_points(d, e, f, statement.dep_graph)
        elif statement.predicate.NAME == "angle3_compute":
            a, b, c = args
            self.ensure_triangle_sum_points(a, b, c, statement.dep_graph)
        elif statement.predicate.NAME == "angle3_affine":
            terms, _ = args
            for term in terms:
                self.ensure_triangle_sum_points(term.a, term.b, term.c, statement.dep_graph)

    def add_const(self, statement: "Statement") -> bool:
        if sp is None:
            return False
        self.ensure_triangle_sums_for_statement(statement)
        a, b, c, value = statement.args
        symbol = self.symbol_for_points(a, b, c)
        value_expr = self._fraction_to_expr(value)
        priority = self._constant_priority(statement)
        conflicts = self._conflicting_constant_records(symbol, value_expr)
        if conflicts:
            strongest = max(existing_priority for _, existing_priority in conflicts)
            if priority <= strongest:
                return False
            for existing, _ in conflicts:
                self._remove_constant_record(existing)
        eq = sp.Eq(symbol, value_expr)
        if self._is_trivial_equation(eq):
            return False
        record = self._make_record(
            eq=eq,
            dependencies=self._statement_dependencies(statement),
            source_rule="angle3_const",
            source_predicates=("angle3_const",),
            canonical_key=f"angle3_const::{statement.to_str()}",
        )
        self._constant_record_priorities[record.canonical_key] = priority
        inserted = self.system.add_equation(record)
        if inserted:
            self._remember_known_value(
                symbol,
                value_expr,
                committed=True,
                priority=priority,
            )
        return inserted

    def add_value(self, statement: "Statement") -> bool:
        if sp is None:
            return False
        self.ensure_triangle_sums_for_statement(statement)
        a, b, c, value = statement.args
        symbol = self.symbol_for_points(a, b, c)
        simplified_value = sp.simplify(value)
        if (
            self._symbol_has_committed_rational_value(symbol)
            and self._expr_to_fraction(simplified_value) is None
        ):
            self._remember_known_value(symbol, simplified_value, committed=False)
            return False
        eq = sp.Eq(self.symbol_for_points(a, b, c), sp.simplify(value))
        if self._is_trivial_equation(eq):
            return False
        record = self._make_record(
            eq=eq,
            dependencies=self._statement_dependencies(statement),
            source_rule="angle3_value",
            source_predicates=("angle3_value",),
            canonical_key=f"angle3_value::{statement.to_str()}",
        )
        inserted = self.system.add_equation(record)
        if inserted:
            self._remember_known_value(
                symbol,
                simplified_value,
                committed=True,
            )
        return inserted

    def add_eq(self, statement: "Statement") -> bool:
        if sp is None:
            return False
        self.ensure_triangle_sums_for_statement(statement)
        a, b, c, d, e, f = statement.args
        eq = sp.Eq(
            self.symbol_for_points(a, b, c),
            self.symbol_for_points(d, e, f),
        )
        if self._is_trivial_equation(eq):
            return False
        record = self._make_record(
            eq=eq,
            dependencies=self._statement_dependencies(statement),
            source_rule="angle3_eq",
            source_predicates=("angle3_eq",),
            canonical_key=f"angle3_eq::{statement.to_str()}",
        )
        return self.system.add_equation(record)

    def add_supp(self, statement: "Statement") -> bool:
        if sp is None:
            return False
        self.ensure_triangle_sums_for_statement(statement)
        a, b, c, d, e, f = statement.args
        eq = sp.Eq(
            self.symbol_for_points(a, b, c) + self.symbol_for_points(d, e, f),
            sp.Integer(1),
        )
        if self._is_trivial_equation(eq):
            return False
        record = self._make_record(
            eq=eq,
            dependencies=self._statement_dependencies(statement),
            source_rule="angle3_supp",
            source_predicates=("angle3_supp",),
            canonical_key=f"angle3_supp::{statement.to_str()}",
        )
        return self.system.add_equation(record)

    def add_affine(self, statement: "Statement") -> bool:
        if sp is None:
            return False
        terms, const = statement.args
        self.ensure_triangle_sums_for_statement(statement)
        expr = sp.Integer(0)
        for term in terms:
            expr += sp.simplify(term.coeff) * self.symbol_for_points(term.a, term.b, term.c)
        expr += sp.simplify(const)
        eq = sp.Eq(expr, sp.Integer(0))
        if self._is_trivial_equation(eq):
            return False
        record = self._make_record(
            eq=eq,
            dependencies=self._statement_dependencies(statement),
            source_rule="angle3_affine",
            source_predicates=("angle3_affine",),
            canonical_key=f"angle3_affine::{statement.to_str()}",
        )
        return self.system.add_equation(record)

    def _all_records(self) -> list[EquationRecord]:
        return [
            record
            for record in (
                list(self.system.equations_by_key.values())
                + list(self.triangle_equations.values())
            )
            if not self._is_trivial_equation(record.eq)
            and not self._should_skip_angle3_value_record(record)
        ]

    def _solve_expr(
        self,
        expr,
        statement: "Statement",
        *,
        include_support: bool = True,
        rational_only: bool = True,
    ) -> Angle3QueryResult:
        if sp is None:
            return Angle3QueryResult(None, tuple())
        problem_path = getattr(statement.dep_graph, "problem_path", None)
        solve_t0 = time.perf_counter()
        _write_angle3_trace(
            problem_path,
            "angle3_system_solve_expr_start",
            goal=statement.to_str(),
            include_support=include_support,
            rational_only=rational_only,
        )
        phase_t0 = time.perf_counter()
        self.ensure_triangle_sums_for_statement(statement)
        _write_angle3_trace(
            problem_path,
            "angle3_system_ensure_triangle_sums_end",
            goal=statement.to_str(),
            elapsed_time_s=time.perf_counter() - phase_t0,
            triangle_equation_count=len(self.triangle_equations),
        )
        phase_t0 = time.perf_counter()
        tmp = AffineEquationSystem("angle3_affine_query")
        records = self._all_records()
        _write_angle3_trace(
            problem_path,
            "angle3_system_all_records_end",
            goal=statement.to_str(),
            elapsed_time_s=time.perf_counter() - phase_t0,
            record_count=len(records),
        )
        phase_t0 = time.perf_counter()
        tmp.bulk_add(records)
        _write_angle3_trace(
            problem_path,
            "angle3_system_bulk_add_end",
            goal=statement.to_str(),
            elapsed_time_s=time.perf_counter() - phase_t0,
            inserted_record_count=len(tmp.equations_by_key),
        )
        phase_t0 = time.perf_counter()
        _write_angle3_trace(
            problem_path,
            "angle3_system_tmp_solve_expr_start",
            goal=statement.to_str(),
            include_support=include_support,
        )
        target = sp.Symbol("ANGLE3_AFFINE_QUERY__TARGET", real=True)
        query_eq = sp.Eq(target, expr)
        tmp.add_equation(
            EquationRecord(
                eq=query_eq,
                kind="angle3_affine",
                source_rule="angle3_affine_query",
                source_predicates=("angle3_affine_query",),
                dependencies=tuple(),
                free_symbols=tuple(sorted(query_eq.free_symbols, key=lambda s: s.name)),
                canonical_key=f"angle3_affine_query::{sp.srepr(expr)}",
            )
        )
        solved = tmp.solve_exact()
        propagated_known_value_count = self._remember_known_values_from_solution(
            solved,
            exclude_symbols=(target,),
        )
        value = solved.get(target)
        support_keys: tuple[str, ...] = tuple()
        support_dependencies: tuple["Statement", ...] = tuple()
        dependencies: tuple["Statement", ...] = tuple()
        if value is not None:
            value = sp.simplify(value)
            if not getattr(value, "free_symbols", set()):
                relation_expr = sp.simplify(expr - value)
                support_records: tuple[EquationRecord, ...] = tuple()
                if include_support:
                    support_records = tmp._linear_support_records_for_value(expr, value)
                    if not support_records:
                        support_records = tmp._support_records_for_relation(relation_expr)
                    support_keys = tuple(record.canonical_key for record in support_records)
                    dep_items: list["Statement"] = []
                    for record in support_records:
                        dep_items.extend(record.dependencies)
                    support_dependencies = self._dependencies(dep_items)
                dependencies = support_dependencies or tmp._dependencies()
        query = Angle3QueryResult(
            value,
            dependencies,
            support_equation_keys=support_keys,
            support_dependencies=support_dependencies,
        )
        _write_angle3_trace(
            problem_path,
            "angle3_system_tmp_solve_expr_end",
            goal=statement.to_str(),
            elapsed_time_s=time.perf_counter() - phase_t0,
            has_value=query.value is not None,
            propagated_known_value_count=propagated_known_value_count,
            support_key_count=len(query.support_equation_keys),
            support_dep_count=len(query.support_dependencies),
        )
        value = query.value
        if value is None:
            _write_angle3_trace(
                problem_path,
                "angle3_system_solve_expr_end",
                goal=statement.to_str(),
                elapsed_time_s=time.perf_counter() - solve_t0,
                solved=False,
            )
            return Angle3QueryResult(None, tuple())
        value = sp.simplify(value)
        if value.free_symbols:
            _write_angle3_trace(
                problem_path,
                "angle3_system_solve_expr_end",
                goal=statement.to_str(),
                elapsed_time_s=time.perf_counter() - solve_t0,
                solved=False,
                unresolved_symbol_count=len(value.free_symbols),
            )
            return Angle3QueryResult(None, tuple())
        result_value: Any = value
        if rational_only:
            fraction_value = self._expr_to_fraction(value)
            if fraction_value is None:
                _write_angle3_trace(
                    problem_path,
                    "angle3_system_solve_expr_end",
                    goal=statement.to_str(),
                    elapsed_time_s=time.perf_counter() - solve_t0,
                    solved=False,
                    reason="non_rational_value",
                )
                return Angle3QueryResult(None, tuple())
            result_value = fraction_value
        deps = query.support_dependencies or query.dependencies
        result = Angle3QueryResult(
            result_value,
            self._dependencies(deps),
            support_equation_keys=query.support_equation_keys,
            support_dependencies=self._dependencies(query.support_dependencies or deps),
        )
        if getattr(expr, "is_Symbol", False):
            self._remember_known_value(expr, value)
        _write_angle3_trace(
            problem_path,
            "angle3_system_solve_expr_end",
            goal=statement.to_str(),
            elapsed_time_s=time.perf_counter() - solve_t0,
            solved=True,
            support_key_count=len(result.support_equation_keys),
            support_dep_count=len(result.support_dependencies),
        )
        return result

    def check_const(self, statement: "Statement", *, include_support: bool = True) -> bool:
        a, b, c, value = statement.args
        result = self._solve_expr(self.symbol_for_points(a, b, c), statement, include_support=include_support)
        return result.value == value

    def why_const(self, statement: "Statement", *, include_support: bool = True) -> tuple["Statement", ...]:
        a, b, c, _ = statement.args
        result = self._solve_expr(self.symbol_for_points(a, b, c), statement, include_support=include_support)
        return result.dependencies

    def check_value(self, statement: "Statement", *, include_support: bool = True) -> bool:
        if sp is None:
            return False
        a, b, c, value = statement.args
        result = self.compute_expr_value(statement, include_support=include_support)
        if result.value is None:
            return False
        return sp.simplify(sp.simplify(result.value) - sp.simplify(value)) == 0

    def why_value(self, statement: "Statement", *, include_support: bool = True) -> tuple["Statement", ...]:
        a, b, c, _ = statement.args
        result = self._solve_expr(
            self.symbol_for_points(a, b, c),
            statement,
            include_support=include_support,
            rational_only=False,
        )
        return result.dependencies

    def check_eq(self, statement: "Statement", *, include_support: bool = True) -> bool:
        a, b, c, d, e, f = statement.args
        expr = self.symbol_for_points(a, b, c) - self.symbol_for_points(d, e, f)
        result = self._solve_expr(expr, statement, include_support=include_support)
        return result.value == Fraction(0, 1)

    def why_eq(self, statement: "Statement", *, include_support: bool = True) -> tuple["Statement", ...]:
        a, b, c, d, e, f = statement.args
        expr = self.symbol_for_points(a, b, c) - self.symbol_for_points(d, e, f)
        result = self._solve_expr(expr, statement, include_support=include_support)
        return result.dependencies

    def check_supp(self, statement: "Statement", *, include_support: bool = True) -> bool:
        a, b, c, d, e, f = statement.args
        expr = self.symbol_for_points(a, b, c) + self.symbol_for_points(d, e, f)
        result = self._solve_expr(expr, statement, include_support=include_support)
        return result.value == Fraction(1, 1)

    def why_supp(self, statement: "Statement", *, include_support: bool = True) -> tuple["Statement", ...]:
        a, b, c, d, e, f = statement.args
        expr = self.symbol_for_points(a, b, c) + self.symbol_for_points(d, e, f)
        result = self._solve_expr(expr, statement, include_support=include_support)
        return result.dependencies

    def check_affine(self, statement: "Statement", *, include_support: bool = True) -> bool:
        if sp is None:
            return False
        terms, const = statement.args
        expr = sp.Integer(0)
        for term in terms:
            expr += sp.simplify(term.coeff) * self.symbol_for_points(term.a, term.b, term.c)
        expr += sp.simplify(const)
        result = self._solve_expr(expr, statement, include_support=include_support)
        return result.value == Fraction(0, 1)

    def why_affine(self, statement: "Statement", *, include_support: bool = True) -> tuple["Statement", ...]:
        if sp is None:
            return tuple()
        terms, const = statement.args
        expr = sp.Integer(0)
        for term in terms:
            expr += sp.simplify(term.coeff) * self.symbol_for_points(term.a, term.b, term.c)
        expr += sp.simplify(const)
        result = self._solve_expr(expr, statement, include_support=include_support)
        return result.dependencies

    def compute_value(self, statement: "Statement", *, include_support: bool = True) -> Angle3QueryResult:
        a, b, c = statement.args
        return self._solve_expr(self.symbol_for_points(a, b, c), statement, include_support=include_support)

    def compute_expr_value(self, statement: "Statement", *, include_support: bool = True) -> Angle3QueryResult:
        a, b, c = statement.args
        return self._solve_expr(
            self.symbol_for_points(a, b, c),
            statement,
            include_support=include_support,
            rational_only=False,
        )

    def infer_simple_facts(
        self,
        dep_graph: "DependencyGraph",
        angle_keys: Iterable[tuple[str, str, str]],
    ) -> list[tuple[tuple[str, ...], tuple["Statement", ...]]]:
        from newclid.statement import Statement

        facts: list[tuple[tuple[str, ...], tuple["Statement", ...]]] = []
        seen: set[tuple[str, ...]] = set()
        keys = sorted(set(angle_keys), key=lambda k: (Predicate.custom_key(k[0]), Predicate.custom_key(k[1]), Predicate.custom_key(k[2])))

        for a, b, c in keys:
            stmt = Statement.from_tokens(("angle3_compute", a, b, c), dep_graph)
            if stmt is None:
                continue
            result = self.compute_expr_value(stmt)
            if result.value is None:
                continue
            fraction_value = self._expr_to_fraction(result.value)
            if fraction_value is not None:
                tokens = ("angle3_const", a, b, c, fraction_to_ordinary_angle(fraction_value))
            else:
                tokens = ("angle3_value", a, b, c, fraction_to_len(result.value))
            if tokens not in seen:
                seen.add(tokens)
                facts.append((tokens, result.dependencies))

        for i, (a0, b0, c0) in enumerate(keys):
            for d0, e0, f0 in keys[i + 1 :]:
                eq_stmt = Statement.from_tokens(
                    ("angle3_eq", a0, b0, c0, d0, e0, f0),
                    dep_graph,
                )
                if eq_stmt is not None and self.check_eq(eq_stmt):
                    tokens = ("angle3_eq", a0, b0, c0, d0, e0, f0)
                    if tokens not in seen:
                        seen.add(tokens)
                        facts.append((tokens, self.why_eq(eq_stmt)))
                supp_stmt = Statement.from_tokens(
                    ("angle3_supp", a0, b0, c0, d0, e0, f0),
                    dep_graph,
                )
                if supp_stmt is not None and self.check_supp(supp_stmt):
                    tokens = ("angle3_supp", a0, b0, c0, d0, e0, f0)
                    if tokens not in seen:
                        seen.add(tokens)
                        facts.append((tokens, self.why_supp(supp_stmt)))
        return facts
