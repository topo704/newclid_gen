from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Iterable, Optional

from newclid.algebraic_reasoning.affine_system import AffineEquationSystem
from newclid.algebraic_reasoning.equation_record import EquationRecord
from newclid.predicates.line_relation_alias import (
    find_strict_line_relation_equivalent,
    find_triangle_height_witnesses,
)
from newclid.predicates.predicate import Predicate
from newclid.tools import length_expr_to_sympy

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.dependencies.symbols import Point
    from newclid.statement import Statement


AREA3_AFFINE_REASON = "Area3 Affine"


@dataclass(frozen=True)
class Area3QueryResult:
    value: Optional[object]
    dependencies: tuple["Statement", ...]


class Area3System:
    def __init__(self) -> None:
        self.system = AffineEquationSystem("area3_affine")

    def remember_known_value(
        self,
        symbol: Any,
        value: Any,
        *,
        committed: bool = False,
    ) -> None:
        self.system.remember_known_value(symbol, value, committed=committed)

    def export_known_values(self) -> dict[Any, Any]:
        return self.system.export_known_values()

    def export_feedback_known_values(self) -> dict[Any, Any]:
        return self.system.export_feedback_known_values()

    def canonical_names(self, a: str, b: str, c: str) -> tuple[str, str, str]:
        return tuple(sorted((a, b, c), key=Predicate.custom_key))

    def symbol_for_names(self, a: str, b: str, c: str):
        if sp is None:
            raise RuntimeError("sympy is required for Area3System")
        a, b, c = self.canonical_names(a, b, c)
        return sp.Symbol(f"AREA3__{a}__{b}__{c}", real=True)

    def symbol_for_points(self, a: "Point", b: "Point", c: "Point"):
        return self.symbol_for_names(a.name, b.name, c.name)

    def _dependencies(self, items: Iterable["Statement"]) -> tuple["Statement", ...]:
        return tuple(sorted(set(items), key=repr))

    def _statement_dependencies(self, statement: "Statement") -> tuple["Statement", ...]:
        dep = statement.dep_graph.hyper_graph.get(statement)
        if dep is not None:
            return (dep.statement,)
        return (statement,)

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
            raise RuntimeError("sympy is required for Area3System")
        return EquationRecord(
            eq=eq,
            kind="area3_affine",
            source_rule=source_rule,
            source_predicates=source_predicates,
            dependencies=dependencies,
            free_symbols=tuple(sorted(eq.free_symbols, key=lambda s: s.name)),
            canonical_key=canonical_key,
            promoted_from_residual=promoted_from_residual,
        )

    def add_affine(self, statement: "Statement") -> bool:
        if sp is None:
            return False
        terms, const = statement.args
        expr = sp.Integer(0)
        for term in terms:
            expr += sp.simplify(term.coeff) * self.symbol_for_points(term.a, term.b, term.c)
        expr = sp.simplify(expr + sp.simplify(const))
        if expr == 0:
            return False
        eq = sp.Eq(expr, sp.Integer(0))
        if eq in (True, False, sp.true, sp.false):
            return False
        record = self._make_record(
            eq=eq,
            dependencies=self._statement_dependencies(statement),
            source_rule="area3_affine",
            source_predicates=("area3_affine",),
            canonical_key=f"area3_affine::{statement.to_str()}",
        )
        return self.system.add_equation(record)

    def _solve_direct_expr(self, expr) -> Area3QueryResult:
        if sp is None:
            return Area3QueryResult(None, tuple())
        result = self.system.solve_expr(expr)
        value = result.value
        if value is None:
            return Area3QueryResult(None, tuple())
        value = sp.simplify(value)
        if value.free_symbols:
            return Area3QueryResult(None, tuple())
        return Area3QueryResult(value, result.dependencies)

    def solve_expr(self, expr) -> Area3QueryResult:
        """Return a fully determined value for a triangle-area affine query."""
        return self._solve_direct_expr(expr)

    def _seg_symbol(self, a: "Point", b: "Point"):
        if sp is None:
            raise RuntimeError("sympy is required for Area3System")
        x, y = sorted((a.name, b.name), key=Predicate.custom_key)
        return sp.Symbol(f"LEN__{x}__{y}", real=True)

    def _find_lconst(self, dep_graph, a: "Point", b: "Point"):
        target = tuple(sorted((a.name, b.name), key=Predicate.custom_key))
        for st in dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "lconst":
                continue
            p, q, _ = st.args
            if tuple(sorted((p.name, q.name), key=Predicate.custom_key)) == target:
                return st
        return None

    def _find_l2const(self, dep_graph, a: "Point", b: "Point"):
        target = tuple(sorted((a.name, b.name), key=Predicate.custom_key))
        for st in dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "l2const":
                continue
            p, q, _ = st.args
            if tuple(sorted((p.name, q.name), key=Predicate.custom_key)) == target:
                return st
        return None

    def _find_angle3_const(self, dep_graph, a: "Point", b: "Point", c: "Point"):
        target = self.canonical_names(a.name, b.name, c.name)
        for st in dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "angle3_const":
                continue
            p, q, r, value = st.args
            current = self.canonical_names(p.name, q.name, r.name)
            if current == target:
                return st, value
        return None, None

    def _line_key(self, a: "Point", b: "Point") -> tuple[str, str]:
        return tuple(sorted((a.name, b.name), key=Predicate.custom_key))

    def _find_line_relation(self, dep_graph, predicate_name: str, a: "Point", b: "Point", c: "Point", d: "Point"):
        return find_strict_line_relation_equivalent(
            dep_graph, predicate_name, a, b, c, d
        )

    def _find_coll_statement(self, dep_graph, a: "Point", b: "Point", c: "Point"):
        target = {a.name, b.name, c.name}
        for st in dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "coll":
                continue
            if {p.name for p in st.args} == target:
                return st
        return None

    def _find_circle_statement(self, dep_graph, a: "Point", b: "Point", c: "Point"):
        target = {a.name, b.name, c.name}
        for st in dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "circle":
                continue
            center = st.args[0]
            points = {p.name for p in st.args[1:]}
            if target.issubset(points):
                return st, center
        return None

    def _all_points(self, dep_graph):
        from newclid.dependencies.symbols import Point

        return list(dep_graph.symbols_graph.nodes_of_type(Point))

    def _direct_length_expr(self, statement: "Statement", a: "Point", b: "Point"):
        dep_graph = statement.dep_graph
        symbol = self._seg_symbol(a, b)
        known_value = dep_graph.ar.length_system.export_known_values().get(symbol)
        if known_value is not None:
            return known_value, [], None
        st = self._find_lconst(dep_graph, a, b)
        if st is not None:
            return length_expr_to_sympy(st.args[2]), [st], None
        st2 = self._find_l2const(dep_graph, a, b)
        if st2 is not None and sp is not None:
            value = length_expr_to_sympy(st2.args[2])
            return sp.simplify(sp.sqrt(value)), [st2], None
        result = dep_graph.ar.length_system.solve_expr(symbol)
        if result.value is not None:
            val = sp.simplify(result.value)
            if not val.free_symbols:
                return val, list(result.dependencies), None
        return None, [], "missing_length"

    def _length_expr_or_symbol(self, statement: "Statement", a: "Point", b: "Point"):
        expr, deps, reason = self._direct_length_expr(statement, a, b)
        if expr is not None:
            return expr, deps, reason
        if sp is None:
            return None, [], reason
        return self._seg_symbol(a, b), [], None

    def _direct_angle_fraction(self, statement: "Statement", a: "Point", b: "Point", c: "Point"):
        dep_graph = statement.dep_graph
        st, value = self._find_angle3_const(dep_graph, a, b, c)
        if st is not None and value is not None:
            return value, [st], None
        from newclid.statement import Statement

        goal = Statement.from_tokens(("angle3_compute", a.name, b.name, c.name), dep_graph)
        if goal is not None:
            result = dep_graph.ar.angle3_system.compute_value(goal)
            if result.value is not None:
                return result.value, list(result.dependencies), None
        perp_st = self._find_line_relation(dep_graph, "perp", a, b, b, c)
        if perp_st is not None:
            return Fraction(1, 2), [perp_st], None
        para_st = self._find_line_relation(dep_graph, "para", a, b, b, c)
        if para_st is not None:
            return Fraction(0, 1), [para_st], None
        return None, [], "missing_angle"

    def _angle_fraction_or_symbol_expr(
        self, statement: "Statement", a: "Point", b: "Point", c: "Point"
    ):
        frac, deps, reason = self._direct_angle_fraction(statement, a, b, c)
        if frac is not None:
            if sp is None:
                return frac, deps, reason
            return sp.Rational(frac.numerator, frac.denominator), deps, reason
        if sp is None:
            return None, [], reason
        return statement.dep_graph.ar.angle3_system.symbol_for_points(a, b, c), [], None

    def _triangle_height_expr(self, statement: "Statement", base0: "Point", base1: "Point", vertex: "Point"):
        dep_graph = statement.dep_graph
        for witness in find_triangle_height_witnesses(
            dep_graph, base0, base1, vertex
        ):
            expr, deps, _ = self._direct_length_expr(
                statement, vertex, witness.foot
            )
            if expr is None:
                continue
            return expr, list(witness.dependencies) + deps, None
        return None, [], "missing_height"

    def _triangle_area_formula_expr(self, statement: "Statement", a: "Point", b: "Point", c: "Point"):
        if sp is None:
            return None, [], "sympy_not_available"

        for base0, base1, vertex in ((a, b, c), (b, c, a), (c, a, b)):
            base_expr, base_deps, _ = self._direct_length_expr(statement, base0, base1)
            if base_expr is None:
                continue
            height_expr, height_deps, _ = self._triangle_height_expr(statement, base0, base1, vertex)
            if height_expr is None:
                continue
            return sp.simplify(base_expr * height_expr / 2), base_deps + height_deps, "triangle_base_height"

        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            uv, deps_uv, _ = self._direct_length_expr(statement, u, v)
            uw, deps_uw, _ = self._direct_length_expr(statement, u, w)
            angle_frac, angle_deps, _ = self._direct_angle_fraction(statement, v, u, w)
            if uv is None or uw is None or angle_frac is None:
                continue
            angle_expr = sp.Rational(angle_frac.numerator, angle_frac.denominator) * sp.pi
            return sp.simplify(uv * uw * sp.sin(angle_expr) / 2), deps_uv + deps_uw + angle_deps, "triangle_two_sides_sine"

        ab, deps_ab, _ = self._direct_length_expr(statement, a, b)
        bc, deps_bc, _ = self._direct_length_expr(statement, b, c)
        ca, deps_ca, _ = self._direct_length_expr(statement, c, a)
        if ab is not None and bc is not None and ca is not None:
            s = sp.simplify((ab + bc + ca) / 2)
            return sp.simplify(sp.sqrt(s * (s - ab) * (s - bc) * (s - ca))), deps_ab + deps_bc + deps_ca, "triangle_heron"

        circle_hit = self._find_circle_statement(statement.dep_graph, a, b, c)
        if circle_hit is not None:
            circle_st, center = circle_hit
            ab, deps_ab, _ = self._direct_length_expr(statement, a, b)
            bc, deps_bc, _ = self._direct_length_expr(statement, b, c)
            ca, deps_ca, _ = self._direct_length_expr(statement, c, a)
            radius, deps_r, _ = self._direct_length_expr(statement, center, a)
            if radius is None:
                radius, deps_r, _ = self._direct_length_expr(statement, center, b)
            if radius is None:
                radius, deps_r, _ = self._direct_length_expr(statement, center, c)
            if ab is not None and bc is not None and ca is not None and radius is not None:
                return (
                    sp.simplify(ab * bc * ca / (4 * radius)),
                    [circle_st] + deps_ab + deps_bc + deps_ca + deps_r,
                    "triangle_circumradius",
                )

        return None, [], "missing_triangle_area_relation"

    def _triangle_area_formula_expr_symbolic(self, statement: "Statement", a: "Point", b: "Point", c: "Point"):
        if sp is None:
            return None, [], "sympy_not_available"

        for base0, base1, vertex in ((a, b, c), (b, c, a), (c, a, b)):
            base_expr, base_deps, _ = self._length_expr_or_symbol(statement, base0, base1)
            if base_expr is None:
                continue
            height_expr, height_deps, _ = self._triangle_height_expr(statement, base0, base1, vertex)
            if height_expr is None:
                continue
            return sp.simplify(base_expr * height_expr / 2), base_deps + height_deps, "triangle_base_height"

        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            uv, deps_uv, _ = self._length_expr_or_symbol(statement, u, v)
            uw, deps_uw, _ = self._length_expr_or_symbol(statement, u, w)
            angle_expr, angle_deps, _ = self._angle_fraction_or_symbol_expr(statement, v, u, w)
            if uv is None or uw is None or angle_expr is None:
                continue
            return (
                sp.simplify(uv * uw * sp.sin(sp.pi * angle_expr) / 2),
                deps_uv + deps_uw + angle_deps,
                "triangle_two_sides_sine",
            )

        ab, deps_ab, _ = self._length_expr_or_symbol(statement, a, b)
        bc, deps_bc, _ = self._length_expr_or_symbol(statement, b, c)
        ca, deps_ca, _ = self._length_expr_or_symbol(statement, c, a)
        if ab is not None and bc is not None and ca is not None:
            s = sp.simplify((ab + bc + ca) / 2)
            return sp.simplify(sp.sqrt(s * (s - ab) * (s - bc) * (s - ca))), deps_ab + deps_bc + deps_ca, "triangle_heron"

        circle_hit = self._find_circle_statement(statement.dep_graph, a, b, c)
        if circle_hit is not None:
            circle_st, center = circle_hit
            ab, deps_ab, _ = self._length_expr_or_symbol(statement, a, b)
            bc, deps_bc, _ = self._length_expr_or_symbol(statement, b, c)
            ca, deps_ca, _ = self._length_expr_or_symbol(statement, c, a)
            radius, deps_r, _ = self._length_expr_or_symbol(statement, center, a)
            if radius is None:
                radius, deps_r, _ = self._length_expr_or_symbol(statement, center, b)
            if radius is None:
                radius, deps_r, _ = self._length_expr_or_symbol(statement, center, c)
            if ab is not None and bc is not None and ca is not None and radius is not None:
                return (
                    sp.simplify(ab * bc * ca / (4 * radius)),
                    [circle_st] + deps_ab + deps_bc + deps_ca + deps_r,
                    "triangle_circumradius",
                )

        return None, [], "missing_triangle_area_relation"

    def _solve_formula_expr(self, statement: "Statement") -> Area3QueryResult:
        if sp is None:
            return Area3QueryResult(None, tuple())
        terms, const = statement.args
        total = sp.simplify(const)
        deps = []
        cache = {}
        for term in terms:
            key = self.canonical_names(term.a.name, term.b.name, term.c.name)
            if key not in cache:
                cache[key] = self._triangle_area_formula_expr(statement, term.a, term.b, term.c)
            expr, tri_deps, _ = cache[key]
            if expr is None:
                return Area3QueryResult(None, tuple())
            total += sp.simplify(term.coeff) * expr
            deps.extend(tri_deps)
        total = sp.simplify(total)
        if total.free_symbols:
            return Area3QueryResult(None, tuple())
        return Area3QueryResult(total, self._dependencies(deps))

    def build_formula_affine_expr(self, statement: "Statement"):
        if sp is None:
            return None, tuple(), "sympy_not_available"
        terms, const = statement.args
        total = sp.simplify(const)
        deps: list["Statement"] = []
        cache = {}
        for term in terms:
            key = self.canonical_names(term.a.name, term.b.name, term.c.name)
            if key not in cache:
                cache[key] = self._triangle_area_formula_expr_symbolic(
                    statement, term.a, term.b, term.c
                )
            expr, tri_deps, reason = cache[key]
            if expr is None:
                return None, tuple(), reason
            total += sp.simplify(term.coeff) * expr
            deps.extend(tri_deps)
        return sp.simplify(total), self._dependencies(deps), None

    def check_affine(self, statement: "Statement") -> bool:
        if sp is None:
            return False
        terms, const = statement.args
        expr = sp.Integer(0)
        for term in terms:
            expr += sp.simplify(term.coeff) * self.symbol_for_points(term.a, term.b, term.c)
        expr += sp.simplify(const)
        direct = self._solve_direct_expr(expr)
        if direct.value is not None and sp.simplify(direct.value) == 0:
            return True
        formula = self._solve_formula_expr(statement)
        if formula.value is None:
            return False
        value = sp.simplify(formula.value)
        return bool(value == 0 or value.equals(0))

    def why_affine(self, statement: "Statement") -> tuple["Statement", ...]:
        if sp is None:
            return tuple()
        terms, const = statement.args
        expr = sp.Integer(0)
        for term in terms:
            expr += sp.simplify(term.coeff) * self.symbol_for_points(term.a, term.b, term.c)
        expr += sp.simplify(const)
        direct = self._solve_direct_expr(expr)
        if direct.value is not None and sp.simplify(direct.value) == 0:
            return direct.dependencies
        formula = self._solve_formula_expr(statement)
        if formula.value is None:
            return tuple()
        value = sp.simplify(formula.value)
        if value == 0 or value.equals(0):
            return formula.dependencies
        return tuple()
