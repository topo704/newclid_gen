from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Protocol

from newclid.algebraic_reasoning.formula_symbols import (
    arc_length_symbol,
    arc_measure_symbol,
    area_symbol,
    circumference_symbol,
    length_symbol,
    perimeter_symbol,
    radius_symbol,
    trig_symbol,
)
from newclid.predicates.line_relation_alias import (
    find_parallel_base_height_witnesses,
    find_strict_line_relation_equivalent,
    find_triangle_height_witnesses,
)
from newclid.predicates.constant_perimeter import _perimeter_edges
from newclid.predicates.predicate import Predicate

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.statement import Statement


@dataclass(frozen=True)
class FormulaGoal:
    predicate_name: str
    args: tuple[Any, ...]
    dep_graph: Any
    target_symbols: tuple[Any, ...]
    relevant_points: tuple[Any, ...]
    relevant_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class FormulaEmission:
    equation: Any
    kind: str
    rule_name: str
    source_predicates: tuple[str, ...]
    dependencies: tuple["Statement", ...]
    target_symbols: tuple[Any, ...]


class FormulaTemplate(Protocol):
    name: str
    can_help: set[str]

    def match_goal(self, goal: FormulaGoal) -> bool: ...

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]: ...


def _point_names(points: Iterable[Any]) -> tuple[str, ...]:
    return tuple(p.name if hasattr(p, "name") else str(p) for p in points)


def _canonical_triangle_names(points: Iterable[Any]) -> tuple[str, str, str]:
    return tuple(sorted(_point_names(points), key=Predicate.custom_key))


def _same_metric_shape_points(
    shape: str,
    left_points: Iterable[Any],
    right_points: Iterable[Any],
) -> bool:
    left = _point_names(left_points)
    right = _point_names(right_points)
    if shape == "triangle" and len(left) == len(right) == 3:
        return _canonical_triangle_names(left) == _canonical_triangle_names(right)
    return left == right


def _find_optional_ncoll(dep_graph: Any, names: tuple[str, str, str]):
    target = set(names)
    for st in dep_graph.hyper_graph.keys():
        if st.predicate.NAME != "ncoll" or len(st.args) < 3:
            continue
        if {st.args[0].name, st.args[1].name, st.args[2].name} == target:
            return st
    return None


def _find_sconst(dep_graph: Any, shape: str, points: tuple[Any, ...]) -> list["Statement"]:
    matches: list["Statement"] = []
    for st in dep_graph.hyper_graph.keys():
        if st.predicate.NAME != "sconst" or st.args[0] != shape:
            continue
        if _same_metric_shape_points(shape, st.args[1:-1], points):
            matches.append(st)
    return matches


def _find_pconst(dep_graph: Any, shape: str, points: tuple[Any, ...]) -> list["Statement"]:
    matches: list["Statement"] = []
    for st in dep_graph.hyper_graph.keys():
        if st.predicate.NAME != "pconst" or st.args[0] != shape:
            continue
        if _same_metric_shape_points(shape, st.args[1:-1], points):
            matches.append(st)
    return matches


def _find_arc_metric_statements(dep_graph: Any, predicate_name: str, points: tuple[Any, ...]) -> list["Statement"]:
    target_names = _point_names(points)
    matches: list["Statement"] = []
    for st in dep_graph.hyper_graph.keys():
        if st.predicate.NAME != predicate_name:
            continue
        if _point_names(st.args[:-1]) == target_names:
            matches.append(st)
    return matches


def _find_radius_const(dep_graph: Any, o: Any) -> list["Statement"]:
    return [
        st
        for st in dep_graph.hyper_graph.keys()
        if st.predicate.NAME == "radius_const" and st.args[0].name == o.name
    ]


def _find_circumference_const(dep_graph: Any, o: Any) -> list["Statement"]:
    return [
        st
        for st in dep_graph.hyper_graph.keys()
        if st.predicate.NAME == "circumference_const" and st.args[0].name == o.name
    ]


def _has_sconst(dep_graph: Any, shape: str, points: tuple[Any, ...]) -> bool:
    return bool(_find_sconst(dep_graph, shape, points))


def _has_pconst(dep_graph: Any, shape: str, points: tuple[Any, ...]) -> bool:
    return bool(_find_pconst(dep_graph, shape, points))


def _has_arc_length_const(dep_graph: Any, o: Any, *arc_points: Any) -> bool:
    return bool(_find_arc_metric_statements(dep_graph, "arc_length_const", (o, *arc_points)))


def _has_arc_measure_const(dep_graph: Any, o: Any, *arc_points: Any) -> bool:
    return bool(_find_arc_metric_statements(dep_graph, "arc_measure_const", (o, *arc_points)))


def _has_radius_const(dep_graph: Any, o: Any) -> bool:
    return bool(_find_radius_const(dep_graph, o))


def _has_circumference_const(dep_graph: Any, o: Any) -> bool:
    return bool(_find_circumference_const(dep_graph, o))


def _has_triangle_area_fact(dep_graph: Any, a: Any, b: Any, c: Any) -> bool:
    triangle_key = _canonical_triangle_names((a, b, c))
    if _has_sconst(dep_graph, "triangle", (a, b, c)):
        return True
    try:
        result = dep_graph.ar.area3_system.solve_expr(
            dep_graph.ar.area3_system.symbol_for_names(a.name, b.name, c.name)
        )
        if result.value is not None and not getattr(result.value, "free_symbols", set()):
            return True
    except Exception:
        pass
    for st in dep_graph.hyper_graph.keys():
        if st.predicate.NAME != "area3_affine":
            continue
        terms, _const = st.args
        for term in terms:
            if _canonical_triangle_names((term.a, term.b, term.c)) == triangle_key:
                return True
    return False


def _has_shape_area_fact(dep_graph: Any, shape: str, points: tuple[Any, ...]) -> bool:
    if _has_sconst(dep_graph, shape, points):
        return True
    if shape == "triangle" and len(points) == 3:
        return _has_triangle_area_fact(dep_graph, points[0], points[1], points[2])
    return False


def _find_lconst(dep_graph: Any, a: Any, b: Any) -> list["Statement"]:
    target = {a.name, b.name}
    return [
        st
        for st in dep_graph.hyper_graph.keys()
        if st.predicate.NAME == "lconst" and {st.args[0].name, st.args[1].name} == target
    ]


def _find_l2const(dep_graph: Any, a: Any, b: Any) -> list["Statement"]:
    target = {a.name, b.name}
    return [
        st
        for st in dep_graph.hyper_graph.keys()
        if st.predicate.NAME == "l2const" and {st.args[0].name, st.args[1].name} == target
    ]


def _has_length_fact(dep_graph: Any, a: Any, b: Any) -> bool:
    return bool(_find_lconst(dep_graph, a, b) or _find_l2const(dep_graph, a, b))


def _same_angle_points(left: tuple[Any, Any, Any], right: tuple[Any, Any, Any]) -> bool:
    return (
        left[1].name == right[1].name
        and (
            (left[0].name == right[0].name and left[2].name == right[2].name)
            or (left[0].name == right[2].name and left[2].name == right[0].name)
        )
    )


def _has_angle_or_trig_fact(dep_graph: Any, a: Any, b: Any, c: Any) -> bool:
    target = (a, b, c)
    for st in dep_graph.hyper_graph.keys():
        name = st.predicate.NAME
        if name not in {"sinconst", "cosconst", "tanconst", "angle3_const", "angle3_value"}:
            continue
        if len(st.args) < 3:
            continue
        if _same_angle_points(target, (st.args[0], st.args[1], st.args[2])):
            return True
    return False


def _goal_segment(goal: FormulaGoal) -> frozenset[str] | None:
    if goal.predicate_name != "lcompute" or len(goal.args) != 2:
        return None
    return frozenset((goal.args[0].name, goal.args[1].name))


def _segment_key(a: Any, b: Any) -> frozenset[str]:
    return frozenset((a.name, b.name))


def _segment_is_target(goal: FormulaGoal, a: Any, b: Any) -> bool:
    target = _goal_segment(goal)
    return target == _segment_key(a, b) if target is not None else False


def _segment_in_edges(points: tuple[Any, ...], a: Any, b: Any) -> bool:
    target = _segment_key(a, b)
    return any(_segment_key(p, q) == target for p, q in _perimeter_edges("polygon", points))


def _segment_in_diagonals(points: tuple[Any, ...], a: Any, b: Any) -> bool:
    target = _segment_key(a, b)
    n = len(points)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if _segment_key(points[i], points[j]) == target:
                return True
    return False


def _segment_on_shape(points: tuple[Any, ...], a: Any, b: Any, *, include_diagonals: bool = False) -> bool:
    return _segment_in_edges(points, a, b) or (include_diagonals and _segment_in_diagonals(points, a, b))


def _visible_height_witnesses(
    dep_graph: Any,
    base0: Any,
    base1: Any,
    vertex: Any,
) -> list[tuple[Any, tuple["Statement", ...]]]:
    return [
        (witness.foot, witness.dependencies)
        for witness in find_triangle_height_witnesses(
            dep_graph, base0, base1, vertex
        )
    ]


def _shape_area_lcompute_enabled(
    goal: FormulaGoal,
    shape: str,
    points: tuple[Any, ...],
    *,
    include_diagonals: bool = False,
) -> bool:
    if goal.predicate_name != "lcompute" or not _has_shape_area_fact(goal.dep_graph, shape, points):
        return False
    a, b = goal.args
    return _segment_on_shape(points, a, b, include_diagonals=include_diagonals)


def _equation(
    lhs: Any,
    rhs: Any,
    *,
    rule_name: str,
    source_predicates: tuple[str, ...],
    dependencies: tuple["Statement", ...],
    target_symbols: tuple[Any, ...],
) -> FormulaEmission:
    return FormulaEmission(
        equation=sp.Eq(lhs, rhs, evaluate=False),
        kind="residual",
        rule_name=rule_name,
        source_predicates=source_predicates,
        dependencies=dependencies,
        target_symbols=target_symbols,
    )


class CosineLawTemplate:
    name = "law_of_cosines"
    can_help = {"angle3_compute", "cos_compute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name in {"angle3_compute", "cos_compute"}:
            if len(goal.args) != 3:
                return False
            a, b, c = goal.args
            return len({a.name, b.name, c.name}) == 3
        if goal.predicate_name == "lcompute":
            if len(goal.args) != 2:
                return False
            a, b = goal.args
            return a.name != b.name
        return False

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if sp is None:
            return ()
        if goal.predicate_name in {"angle3_compute", "cos_compute"} and len(goal.args) == 3:
            a, b, c = goal.args
            ab = length_symbol(a, b)
            bc = length_symbol(b, c)
            ac = length_symbol(a, c)
            cos_abc = trig_symbol("cos", a, b, c)
            deps = []
            ncoll = _find_optional_ncoll(goal.dep_graph, (a.name, b.name, c.name))
            if ncoll is not None:
                deps.append(ncoll)
            return (
                _equation(
                    ac**2,
                    ab**2 + bc**2 - 2 * ab * bc * cos_abc,
                    rule_name="goal_cosine_law",
                    source_predicates=("goal_triggered", "law_of_cosines"),
                    dependencies=tuple(deps),
                    target_symbols=(cos_abc, ab, bc, ac),
                ),
            )
        if goal.predicate_name == "lcompute" and len(goal.args) == 2:
            a, b = goal.args
            symbols_graph = goal.dep_graph.symbols_graph
            relevant_names = set(goal.relevant_names or ())
            if not relevant_names:
                relevant_names = {a.name, b.name}
            emissions: list[FormulaEmission] = []
            for c_name in sorted(relevant_names - {a.name, b.name}, key=Predicate.custom_key):
                ncoll = _find_optional_ncoll(goal.dep_graph, (a.name, b.name, c_name))
                if ncoll is None:
                    continue
                c = symbols_graph.name2node.get(c_name)
                if c is None:
                    continue
                ab = length_symbol(a, b)
                ac = length_symbol(a, c)
                bc = length_symbol(b, c)
                cos_acb = trig_symbol("cos", a, c, b)
                emissions.append(
                    _equation(
                        ab**2,
                        ac**2 + bc**2 - 2 * ac * bc * cos_acb,
                        rule_name="goal_cosine_law",
                        source_predicates=("goal_triggered", "law_of_cosines"),
                        dependencies=(ncoll,),
                        target_symbols=(ab, ac, bc, cos_acb),
                    )
                )
            return tuple(emissions)
        return ()


class SineLawTemplate:
    name = "law_of_sines"
    can_help = {"angle3_compute", "sin_compute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name in {"angle3_compute", "sin_compute"}:
            return len(goal.args) == 3 and len({p.name for p in goal.args}) == 3
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2 and goal.args[0].name != goal.args[1].name
        return False

    def _emit_triangle(self, dep_graph: Any, a: Any, b: Any, c: Any) -> tuple[FormulaEmission, ...]:
        ncoll = _find_optional_ncoll(dep_graph, (a.name, b.name, c.name))
        if ncoll is None:
            return ()
        ab = length_symbol(a, b)
        ac = length_symbol(a, c)
        bc = length_symbol(b, c)
        sin_abc = trig_symbol("sin", a, b, c)
        sin_acb = trig_symbol("sin", a, c, b)
        sin_bac = trig_symbol("sin", b, a, c)
        deps = (ncoll,)
        return (
            _equation(
                ab * sin_abc,
                ac * sin_acb,
                rule_name="goal_sine_law",
                source_predicates=("goal_triggered", "law_of_sines"),
                dependencies=deps,
                target_symbols=(ab, ac, sin_abc, sin_acb),
            ),
            _equation(
                ab * sin_bac,
                bc * sin_acb,
                rule_name="goal_sine_law",
                source_predicates=("goal_triggered", "law_of_sines"),
                dependencies=deps,
                target_symbols=(ab, bc, sin_bac, sin_acb),
            ),
            _equation(
                ac * sin_bac,
                bc * sin_abc,
                rule_name="goal_sine_law",
                source_predicates=("goal_triggered", "law_of_sines"),
                dependencies=deps,
                target_symbols=(ac, bc, sin_bac, sin_abc),
            ),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if sp is None:
            return ()
        if goal.predicate_name in {"angle3_compute", "sin_compute"} and len(goal.args) == 3:
            return self._emit_triangle(goal.dep_graph, *goal.args)
        if goal.predicate_name == "lcompute" and len(goal.args) == 2:
            a, b = goal.args
            symbols_graph = goal.dep_graph.symbols_graph
            relevant_names = set(goal.relevant_names or ())
            if not relevant_names:
                relevant_names = {a.name, b.name}
            emissions: list[FormulaEmission] = []
            for c_name in sorted(relevant_names - {a.name, b.name}, key=Predicate.custom_key):
                c = symbols_graph.name2node.get(c_name)
                if c is None:
                    continue
                emissions.extend(self._emit_triangle(goal.dep_graph, a, b, c))
            return tuple(emissions)
        return ()


class TriangleAreaSineTemplate:
    name = "triangle_area_sine"
    can_help = {"scompute", "lcompute", "sin_compute", "angle3_compute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 4 and goal.args[0] == "triangle"
        if goal.predicate_name in {"sin_compute", "angle3_compute"}:
            return len(goal.args) == 3 and len({p.name for p in goal.args}) == 3
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2 and goal.args[0].name != goal.args[1].name
        return False

    def _emit_triangle(
        self,
        dep_graph: Any,
        a: Any,
        b: Any,
        c: Any,
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> tuple[FormulaEmission, ...]:
        area_abc = area_symbol("triangle", a, b, c)
        ab = length_symbol(a, b)
        ac = length_symbol(a, c)
        bc = length_symbol(b, c)
        sin_bac = trig_symbol("sin", b, a, c)
        sin_abc = trig_symbol("sin", a, b, c)
        sin_acb = trig_symbol("sin", a, c, b)
        return (
            _equation(
                area_abc,
                sp.Rational(1, 2) * ab * ac * sin_bac,
                rule_name="triangle_area_sine_formula",
                source_predicates=("goal_triggered", "triangle_area_sine"),
                dependencies=dependencies,
                target_symbols=(area_abc, ab, ac, sin_bac),
            ),
            _equation(
                area_abc,
                sp.Rational(1, 2) * ab * bc * sin_abc,
                rule_name="triangle_area_sine_formula",
                source_predicates=("goal_triggered", "triangle_area_sine"),
                dependencies=dependencies,
                target_symbols=(area_abc, ab, bc, sin_abc),
            ),
            _equation(
                area_abc,
                sp.Rational(1, 2) * ac * bc * sin_acb,
                rule_name="triangle_area_sine_formula",
                source_predicates=("goal_triggered", "triangle_area_sine"),
                dependencies=dependencies,
                target_symbols=(area_abc, ac, bc, sin_acb),
            ),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if sp is None:
            return ()
        if goal.predicate_name == "scompute" and goal.args[0] == "triangle":
            a, b, c = goal.args[1:]
            deps = tuple(_find_sconst(goal.dep_graph, "triangle", (a, b, c)))
            return self._emit_triangle(goal.dep_graph, a, b, c, dependencies=deps)
        if goal.predicate_name in {"sin_compute", "angle3_compute"}:
            a, b, c = goal.args
            if not _has_triangle_area_fact(goal.dep_graph, a, b, c):
                return ()
            deps = tuple(_find_sconst(goal.dep_graph, "triangle", (a, b, c)))
            return self._emit_triangle(goal.dep_graph, a, b, c, dependencies=deps)
        if goal.predicate_name == "lcompute":
            a, b = goal.args
            symbols_graph = goal.dep_graph.symbols_graph
            relevant_names = set(goal.relevant_names or ())
            emissions: list[FormulaEmission] = []
            for c_name in sorted(relevant_names - {a.name, b.name}, key=Predicate.custom_key):
                c = symbols_graph.name2node.get(c_name)
                if c is None or not _has_triangle_area_fact(goal.dep_graph, a, b, c):
                    continue
                deps = tuple(_find_sconst(goal.dep_graph, "triangle", (a, b, c)))
                if _has_length_fact(goal.dep_graph, a, c) and _has_angle_or_trig_fact(
                    goal.dep_graph, b, a, c
                ):
                    emissions.append(
                        _equation(
                            area_symbol("triangle", a, b, c),
                            sp.Rational(1, 2)
                            * length_symbol(a, b)
                            * length_symbol(a, c)
                            * trig_symbol("sin", b, a, c),
                            rule_name="triangle_area_sine_formula",
                            source_predicates=("goal_triggered", "triangle_area_sine"),
                            dependencies=deps,
                            target_symbols=(
                                area_symbol("triangle", a, b, c),
                                length_symbol(a, b),
                                length_symbol(a, c),
                                trig_symbol("sin", b, a, c),
                            ),
                        )
                    )
                if _has_length_fact(goal.dep_graph, b, c) and _has_angle_or_trig_fact(
                    goal.dep_graph, a, b, c
                ):
                    emissions.append(
                        _equation(
                            area_symbol("triangle", a, b, c),
                            sp.Rational(1, 2)
                            * length_symbol(a, b)
                            * length_symbol(b, c)
                            * trig_symbol("sin", a, b, c),
                            rule_name="triangle_area_sine_formula",
                            source_predicates=("goal_triggered", "triangle_area_sine"),
                            dependencies=deps,
                            target_symbols=(
                                area_symbol("triangle", a, b, c),
                                length_symbol(a, b),
                                length_symbol(b, c),
                                trig_symbol("sin", a, b, c),
                            ),
                        )
                    )
            return tuple(emissions)
        return ()


class PolygonPerimeterTemplate:
    name = "polygon_perimeter"
    can_help = {"pcompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "pcompute":
            return len(goal.args) >= 4
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2 and goal.args[0].name != goal.args[1].name
        return False

    def _emit_shape(
        self,
        shape: str,
        points: tuple[Any, ...],
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        perimeter = perimeter_symbol(shape, *points)
        rhs = sp.Integer(0)
        target_symbols: list[Any] = [perimeter]
        for p, q in _perimeter_edges(shape, points):
            seg = length_symbol(p, q)
            rhs += seg
            target_symbols.append(seg)
        return _equation(
            perimeter,
            rhs,
            rule_name="polygon_perimeter_formula",
            source_predicates=("goal_triggered", "polygon_perimeter"),
            dependencies=dependencies,
            target_symbols=tuple(target_symbols),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if sp is None:
            return ()
        if goal.predicate_name == "pcompute":
            shape = goal.args[0]
            points = tuple(goal.args[1:])
            deps = tuple(_find_pconst(goal.dep_graph, shape, points))
            return (self._emit_shape(shape, points, dependencies=deps),)
        if goal.predicate_name == "lcompute":
            a, b = goal.args
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "pconst":
                    continue
                shape = st.args[0]
                points = tuple(st.args[1:-1])
                if any({a.name, b.name} == {p.name, q.name} for p, q in _perimeter_edges(shape, points)):
                    emissions.append(self._emit_shape(shape, points, dependencies=(st,)))
            return tuple(emissions)
        return ()


class CircleCircumferenceTemplate:
    name = "circle_circumference"
    can_help = {"circumference_compute", "radius_compute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name in {"circumference_compute", "radius_compute"}:
            return len(goal.args) == 1
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2 and goal.args[0].name != goal.args[1].name
        return False

    def _emit_circle(
        self,
        o: Any,
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        circ = circumference_symbol(o)
        radius = radius_symbol(o)
        return _equation(
            circ,
            2 * sp.pi * radius,
            rule_name="circumference_formula",
            source_predicates=("goal_triggered", "circle_circumference"),
            dependencies=dependencies,
            target_symbols=(circ, radius),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if sp is None:
            return ()
        if goal.predicate_name in {"circumference_compute", "radius_compute"}:
            o = goal.args[0]
            deps = tuple(_find_circumference_const(goal.dep_graph, o) + _find_radius_const(goal.dep_graph, o))
            return (self._emit_circle(o, dependencies=deps),)
        if goal.predicate_name == "lcompute":
            a, b = goal.args
            for o, p in ((a, b), (b, a)):
                if _has_circumference_const(goal.dep_graph, o) or _has_radius_const(goal.dep_graph, o):
                    deps = tuple(_find_circumference_const(goal.dep_graph, o) + _find_radius_const(goal.dep_graph, o))
                    return (self._emit_circle(o, dependencies=deps),)
        return ()


class ArcLengthTemplate:
    name = "arc_length"
    can_help = {"arc_length_compute", "arc_measure_compute", "radius_compute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name in {"arc_length_compute", "arc_measure_compute"}:
            return len(goal.args) in {3, 4}
        if goal.predicate_name == "radius_compute":
            return len(goal.args) == 1
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2 and goal.args[0].name != goal.args[1].name
        return False

    def _emit_arc(
        self,
        o: Any,
        arc_points: tuple[Any, ...],
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        arc_len = arc_length_symbol(o, *arc_points)
        radius = radius_symbol(o)
        arc_measure = arc_measure_symbol(o, *arc_points)
        return _equation(
            arc_len,
            radius * sp.pi * arc_measure,
            rule_name="arc_length_formula",
            source_predicates=("goal_triggered", "arc_length"),
            dependencies=dependencies,
            target_symbols=(arc_len, radius, arc_measure),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if sp is None:
            return ()
        if goal.predicate_name in {"arc_length_compute", "arc_measure_compute"}:
            o = goal.args[0]
            arc_points = tuple(goal.args[1:])
            deps = tuple(
                _find_arc_metric_statements(goal.dep_graph, "arc_length_const", (o, *arc_points))
                + _find_arc_metric_statements(goal.dep_graph, "arc_measure_const", (o, *arc_points))
            )
            return (self._emit_arc(o, arc_points, dependencies=deps),)
        if goal.predicate_name == "radius_compute":
            o = goal.args[0]
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME not in {"arc_length_const", "arc_measure_const"}:
                    continue
                if st.args[0].name != o.name:
                    continue
                arc_points = tuple(st.args[1:-1])
                emissions.append(self._emit_arc(o, arc_points, dependencies=(st,)))
            return tuple(emissions)
        if goal.predicate_name == "lcompute":
            a, b = goal.args
            emissions: list[FormulaEmission] = []
            for o in (a, b):
                if o.name not in {a.name, b.name}:
                    continue
                for st in goal.dep_graph.hyper_graph.keys():
                    if st.predicate.NAME not in {"arc_length_const", "arc_measure_const"}:
                        continue
                    if st.args[0].name != o.name:
                        continue
                    arc_points = tuple(st.args[1:-1])
                    emissions.append(self._emit_arc(o, arc_points, dependencies=(st,)))
            return tuple(emissions)
        return ()


class CircleAreaTemplate:
    name = "circle_area"
    can_help = {"scompute", "radius_compute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) >= 2 and goal.args[0] == "circle"
        if goal.predicate_name == "radius_compute":
            return len(goal.args) == 1
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2 and goal.args[0].name != goal.args[1].name
        return False

    def _emit_circle(
        self,
        o: Any,
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        area = area_symbol("circle", o)
        radius = radius_symbol(o)
        return _equation(
            area,
            sp.pi * radius**2,
            rule_name="circle_area_formula",
            source_predicates=("goal_triggered", "circle_area"),
            dependencies=dependencies,
            target_symbols=(area, radius),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if sp is None:
            return ()
        if goal.predicate_name == "scompute" and goal.args[0] == "circle":
            o = goal.args[1]
            deps = tuple(_find_sconst(goal.dep_graph, "circle", (o,)))
            return (self._emit_circle(o, dependencies=deps),)
        if goal.predicate_name == "radius_compute":
            o = goal.args[0]
            deps = tuple(_find_sconst(goal.dep_graph, "circle", (o,)))
            return (self._emit_circle(o, dependencies=deps),) if deps else ()
        if goal.predicate_name == "lcompute":
            a, b = goal.args
            for o in (a, b):
                deps = tuple(_find_sconst(goal.dep_graph, "circle", (o,)))
                if deps:
                    return (self._emit_circle(o, dependencies=deps),)
        return ()


class SectorAreaTemplate:
    name = "sector_area"
    can_help = {"scompute", "arc_measure_compute", "radius_compute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 4 and goal.args[0] == "sector"
        if goal.predicate_name == "arc_measure_compute":
            return len(goal.args) in {3, 4}
        if goal.predicate_name == "radius_compute":
            return len(goal.args) == 1
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2 and goal.args[0].name != goal.args[1].name
        return False

    def _emit_sector(
        self,
        a: Any,
        o: Any,
        b: Any,
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        area = area_symbol("sector", a, o, b)
        radius = radius_symbol(o)
        arc_measure = arc_measure_symbol(o, a, b)
        return _equation(
            area,
            sp.Rational(1, 2) * radius**2 * sp.pi * arc_measure,
            rule_name="sector_area_formula",
            source_predicates=("goal_triggered", "sector_area"),
            dependencies=dependencies,
            target_symbols=(area, radius, arc_measure),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if sp is None:
            return ()
        if goal.predicate_name == "scompute" and goal.args[0] == "sector":
            a, o, b = goal.args[1:]
            deps = tuple(_find_sconst(goal.dep_graph, "sector", (a, o, b)))
            return (self._emit_sector(a, o, b, dependencies=deps),)
        if goal.predicate_name == "arc_measure_compute":
            o = goal.args[0]
            arc_points = tuple(goal.args[1:])
            if len(arc_points) != 2:
                return ()
            a, b = arc_points
            deps = tuple(_find_sconst(goal.dep_graph, "sector", (a, o, b)))
            return (self._emit_sector(a, o, b, dependencies=deps),) if deps else ()
        if goal.predicate_name == "radius_compute":
            o = goal.args[0]
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "sconst" or st.args[0] != "sector":
                    continue
                a, center, b = st.args[1:-1]
                if center.name != o.name:
                    continue
                emissions.append(self._emit_sector(a, center, b, dependencies=(st,)))
            return tuple(emissions)
        if goal.predicate_name == "lcompute":
            a, b = goal.args
            emissions: list[FormulaEmission] = []
            for o in (a, b):
                for st in goal.dep_graph.hyper_graph.keys():
                    if st.predicate.NAME != "sconst" or st.args[0] != "sector":
                        continue
                    p, center, q = st.args[1:-1]
                    if center.name != o.name:
                        continue
                    emissions.append(self._emit_sector(p, center, q, dependencies=(st,)))
            return tuple(emissions)
        return ()


class PolygonAreaDecompositionTemplate:
    name = "polygon_area_decomposition"
    can_help = {"scompute", "lcompute"}

    _SUPPORTED_SHAPES = {"polygon", "quadrilateral"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) >= 4 and goal.args[0] in self._SUPPORTED_SHAPES
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_shape(
        self,
        shape: str,
        points: tuple[Any, ...],
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        lhs = area_symbol(shape, *points)
        triangles = [area_symbol("triangle", points[0], points[i], points[i + 1]) for i in range(1, len(points) - 1)]
        rhs = sp.Integer(0)
        for tri in triangles:
            rhs += tri
        return _equation(
            lhs,
            rhs,
            rule_name="polygon_area_decomposition_formula",
            source_predicates=("goal_triggered", "polygon_area_decomposition"),
            dependencies=dependencies,
            target_symbols=(lhs, *triangles),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if goal.predicate_name == "scompute":
            shape = goal.args[0]
            if shape not in self._SUPPORTED_SHAPES:
                return ()
            points = tuple(goal.args[1:])
            return (self._emit_shape(shape, points, dependencies=tuple(_find_sconst(goal.dep_graph, shape, points))),)
        if goal.predicate_name == "lcompute":
            a, b = goal.args
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "sconst":
                    continue
                shape = st.args[0]
                if shape not in self._SUPPORTED_SHAPES:
                    continue
                points = tuple(st.args[1:-1])
                if _segment_on_shape(points, a, b):
                    emissions.append(self._emit_shape(shape, points, dependencies=(st,)))
            return tuple(emissions)
        return ()


class HeronAreaTemplate:
    name = "heron_area"
    can_help = {"scompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 4 and goal.args[0] == "triangle"
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_triangle(
        self,
        a: Any,
        b: Any,
        c: Any,
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        area = area_symbol("triangle", a, b, c)
        ab = length_symbol(a, b)
        ac = length_symbol(a, c)
        bc = length_symbol(b, c)
        rhs = 2 * bc**2 * ac**2 + 2 * ac**2 * ab**2 + 2 * ab**2 * bc**2 - bc**4 - ac**4 - ab**4
        return _equation(
            16 * area**2,
            rhs,
            rule_name="heron_area_formula",
            source_predicates=("goal_triggered", "heron_area"),
            dependencies=dependencies,
            target_symbols=(area, ab, ac, bc),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if goal.predicate_name == "scompute" and goal.args[0] == "triangle":
            a, b, c = goal.args[1:]
            return (self._emit_triangle(a, b, c, dependencies=tuple(_find_sconst(goal.dep_graph, "triangle", (a, b, c)))),)
        if goal.predicate_name == "lcompute":
            target = _goal_segment(goal)
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "sconst" or st.args[0] != "triangle":
                    continue
                a, b, c = st.args[1:-1]
                side_keys = {_segment_key(a, b), _segment_key(a, c), _segment_key(b, c)}
                if target in side_keys:
                    emissions.append(self._emit_triangle(a, b, c, dependencies=(st,)))
            return tuple(emissions)
        return ()


class RectangleAreaTemplate:
    name = "rectangle_area"
    can_help = {"scompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 5 and goal.args[0] == "rectangle"
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_shape(self, a: Any, b: Any, c: Any, d: Any, *, dependencies: tuple["Statement", ...] = ()) -> FormulaEmission:
        area = area_symbol("rectangle", a, b, c, d)
        ab = length_symbol(a, b)
        bc = length_symbol(b, c)
        return _equation(
            area,
            ab * bc,
            rule_name="rectangle_area_formula",
            source_predicates=("goal_triggered", "rectangle_area"),
            dependencies=dependencies,
            target_symbols=(area, ab, bc),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if goal.predicate_name == "scompute" and goal.args[0] == "rectangle":
            return (self._emit_shape(*goal.args[1:], dependencies=tuple(_find_sconst(goal.dep_graph, "rectangle", tuple(goal.args[1:])))),)
        if goal.predicate_name == "lcompute":
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "sconst" or st.args[0] != "rectangle":
                    continue
                points = tuple(st.args[1:-1])
                if _shape_area_lcompute_enabled(goal, "rectangle", points, include_diagonals=True):
                    emissions.append(self._emit_shape(*points, dependencies=(st,)))
            return tuple(emissions)
        return ()


class SquareAreaTemplate:
    name = "square_area"
    can_help = {"scompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 5 and goal.args[0] == "square"
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_shape(self, a: Any, b: Any, c: Any, d: Any, *, dependencies: tuple["Statement", ...] = ()) -> FormulaEmission:
        area = area_symbol("square", a, b, c, d)
        ab = length_symbol(a, b)
        return _equation(
            area,
            ab**2,
            rule_name="square_area_formula",
            source_predicates=("goal_triggered", "square_area"),
            dependencies=dependencies,
            target_symbols=(area, ab),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if goal.predicate_name == "scompute" and goal.args[0] == "square":
            return (self._emit_shape(*goal.args[1:], dependencies=tuple(_find_sconst(goal.dep_graph, "square", tuple(goal.args[1:])))),)
        if goal.predicate_name == "lcompute":
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "sconst" or st.args[0] != "square":
                    continue
                points = tuple(st.args[1:-1])
                if _shape_area_lcompute_enabled(goal, "square", points, include_diagonals=True):
                    emissions.append(self._emit_shape(*points, dependencies=(st,)))
            return tuple(emissions)
        return ()


class RhombusAreaTemplate:
    name = "rhombus_area"
    can_help = {"scompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 5 and goal.args[0] == "rhombus"
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_shape(self, a: Any, b: Any, c: Any, d: Any, *, dependencies: tuple["Statement", ...] = ()) -> FormulaEmission:
        area = area_symbol("rhombus", a, b, c, d)
        ac = length_symbol(a, c)
        bd = length_symbol(b, d)
        return _equation(
            area,
            ac * bd / 2,
            rule_name="rhombus_area_formula",
            source_predicates=("goal_triggered", "rhombus_area"),
            dependencies=dependencies,
            target_symbols=(area, ac, bd),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if goal.predicate_name == "scompute" and goal.args[0] == "rhombus":
            return (self._emit_shape(*goal.args[1:], dependencies=tuple(_find_sconst(goal.dep_graph, "rhombus", tuple(goal.args[1:])))),)
        if goal.predicate_name == "lcompute":
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "sconst" or st.args[0] != "rhombus":
                    continue
                points = tuple(st.args[1:-1])
                if _shape_area_lcompute_enabled(goal, "rhombus", points, include_diagonals=True):
                    emissions.append(self._emit_shape(*points, dependencies=(st,)))
            return tuple(emissions)
        return ()


class KiteAreaTemplate:
    name = "kite_area"
    can_help = {"scompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 5 and goal.args[0] == "kite"
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_shape(self, a: Any, b: Any, c: Any, d: Any, *, dependencies: tuple["Statement", ...] = ()) -> FormulaEmission:
        area = area_symbol("kite", a, b, c, d)
        ac = length_symbol(a, c)
        bd = length_symbol(b, d)
        return _equation(
            area,
            ac * bd / 2,
            rule_name="kite_area_formula",
            source_predicates=("goal_triggered", "kite_area"),
            dependencies=dependencies,
            target_symbols=(area, ac, bd),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if goal.predicate_name == "scompute" and goal.args[0] == "kite":
            return (self._emit_shape(*goal.args[1:], dependencies=tuple(_find_sconst(goal.dep_graph, "kite", tuple(goal.args[1:])))),)
        if goal.predicate_name == "lcompute":
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "sconst" or st.args[0] != "kite":
                    continue
                points = tuple(st.args[1:-1])
                if _shape_area_lcompute_enabled(goal, "kite", points, include_diagonals=True):
                    emissions.append(self._emit_shape(*points, dependencies=(st,)))
            return tuple(emissions)
        return ()


class RegularPolygonAreaTemplate:
    name = "regular_polygon_area"
    can_help = {"scompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) >= 4 and goal.args[0] == "regular_polygon"
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_shape(self, points: tuple[Any, ...], *, dependencies: tuple["Statement", ...] = ()) -> FormulaEmission:
        n = len(points)
        area = area_symbol("regular_polygon", *points)
        side = length_symbol(points[0], points[1])
        rhs = sp.Integer(n) * side**2 / (4 * sp.tan(sp.pi / n))
        return _equation(
            area,
            rhs,
            rule_name="regular_polygon_area_formula",
            source_predicates=("goal_triggered", "regular_polygon_area"),
            dependencies=dependencies,
            target_symbols=(area, side),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        if goal.predicate_name == "scompute" and goal.args[0] == "regular_polygon":
            points = tuple(goal.args[1:])
            return (self._emit_shape(points, dependencies=tuple(_find_sconst(goal.dep_graph, "regular_polygon", points))),)
        if goal.predicate_name == "lcompute":
            emissions: list[FormulaEmission] = []
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "sconst" or st.args[0] != "regular_polygon":
                    continue
                points = tuple(st.args[1:-1])
                if _shape_area_lcompute_enabled(goal, "regular_polygon", points, include_diagonals=True):
                    emissions.append(self._emit_shape(points, dependencies=(st,)))
            return tuple(emissions)
        return ()


class TriangleBaseHeightAreaTemplate:
    name = "triangle_base_height_area"
    can_help = {"scompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 4 and goal.args[0] == "triangle"
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_variant(
        self,
        a: Any,
        b: Any,
        c: Any,
        h: Any,
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        area = area_symbol("triangle", a, b, c)
        base = length_symbol(a, b)
        height = length_symbol(c, h)
        return _equation(
            area,
            sp.Rational(1, 2) * base * height,
            rule_name="triangle_base_height_area_formula",
            source_predicates=("goal_triggered", "triangle_base_height_area"),
            dependencies=dependencies,
            target_symbols=(area, base, height),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        triangles: list[tuple[Any, Any, Any, tuple["Statement", ...]]] = []
        if goal.predicate_name == "scompute" and goal.args[0] == "triangle":
            a, b, c = goal.args[1:]
            deps = tuple(_find_sconst(goal.dep_graph, "triangle", (a, b, c)))
            triangles.append((a, b, c, deps))
        elif goal.predicate_name == "lcompute":
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != "sconst" or st.args[0] != "triangle":
                    continue
                a, b, c = st.args[1:-1]
                triangles.append((a, b, c, (st,)))
        else:
            return ()
        emissions: list[FormulaEmission] = []
        for a, b, c, deps in triangles:
            for base0, base1, vertex in ((a, b, c), (b, c, a), (c, a, b)):
                witnesses = _visible_height_witnesses(goal.dep_graph, base0, base1, vertex)
                for h, why in witnesses:
                    if goal.predicate_name == "lcompute":
                        if not (_segment_is_target(goal, base0, base1) or _segment_is_target(goal, vertex, h)):
                            continue
                    emissions.append(self._emit_variant(base0, base1, vertex, h, dependencies=deps + why))
        return tuple(emissions)


class ParallelogramAreaTemplate:
    name = "parallelogram_area"
    can_help = {"scompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 5 and goal.args[0] == "parallelogram"
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_variant(
        self,
        points: tuple[Any, ...],
        base0: Any,
        base1: Any,
        h_from: Any,
        h_to: Any,
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        area = area_symbol("parallelogram", *points)
        base = length_symbol(base0, base1)
        height = length_symbol(h_from, h_to)
        return _equation(
            area,
            base * height,
            rule_name="parallelogram_area_formula",
            source_predicates=("goal_triggered", "parallelogram_area"),
            dependencies=dependencies,
            target_symbols=(area, base, height),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        shapes: list[tuple[tuple[Any, ...], tuple["Statement", ...]]] = []
        if goal.predicate_name == "scompute" and goal.args[0] == "parallelogram":
            points = tuple(goal.args[1:])
            shapes.append((points, tuple(_find_sconst(goal.dep_graph, "parallelogram", points))))
        elif goal.predicate_name == "lcompute":
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME == "sconst" and st.args[0] == "parallelogram":
                    shapes.append((tuple(st.args[1:-1]), (st,)))
        else:
            return ()
        emissions: list[FormulaEmission] = []
        for points, deps in shapes:
            a, b, c, d = points
            emitted_for_shape = False
            for base0, base1, other0, other1 in ((a, b, c, d), (b, c, d, a)):
                for witness in find_parallel_base_height_witnesses(
                    goal.dep_graph, base0, base1, other0, other1
                ):
                    if goal.predicate_name == "lcompute":
                        if not (
                            _segment_is_target(goal, base0, base1)
                            or _segment_is_target(goal, other0, other1)
                            or _segment_is_target(goal, witness.start, witness.end)
                        ):
                            continue
                    emissions.append(
                        self._emit_variant(
                            points,
                            base0,
                            base1,
                            witness.start,
                            witness.end,
                            dependencies=deps + witness.dependencies,
                        )
                    )
                    emitted_for_shape = True
            if emitted_for_shape:
                continue
            for base0, base1, vertex in ((a, b, c), (a, b, d), (b, c, a), (b, c, d)):
                witnesses = _visible_height_witnesses(goal.dep_graph, base0, base1, vertex)
                for h, why in witnesses:
                    if goal.predicate_name == "lcompute":
                        if not (_segment_is_target(goal, base0, base1) or _segment_is_target(goal, vertex, h)):
                            continue
                    emissions.append(self._emit_variant(points, base0, base1, vertex, h, dependencies=deps + why))
        return tuple(emissions)


class TrapezoidAreaTemplate:
    name = "trapezoid_area"
    can_help = {"scompute", "lcompute"}

    def match_goal(self, goal: FormulaGoal) -> bool:
        if sp is None:
            return False
        if goal.predicate_name == "scompute":
            return len(goal.args) == 5 and goal.args[0] == "trapezoid"
        if goal.predicate_name == "lcompute":
            return len(goal.args) == 2
        return False

    def _emit_variant(
        self,
        points: tuple[Any, ...],
        h_from: Any,
        h_to: Any,
        *,
        dependencies: tuple["Statement", ...] = (),
    ) -> FormulaEmission:
        a, b, c, d = points
        area = area_symbol("trapezoid", *points)
        ab = length_symbol(a, b)
        cd = length_symbol(c, d)
        height = length_symbol(h_from, h_to)
        return _equation(
            area,
            (ab + cd) * height / 2,
            rule_name="trapezoid_area_formula",
            source_predicates=("goal_triggered", "trapezoid_area"),
            dependencies=dependencies,
            target_symbols=(area, ab, cd, height),
        )

    def emit(self, ctx: Any, goal: FormulaGoal) -> Iterable[FormulaEmission]:
        shapes: list[tuple[tuple[Any, ...], tuple["Statement", ...]]] = []
        if goal.predicate_name == "scompute" and goal.args[0] == "trapezoid":
            points = tuple(goal.args[1:])
            shapes.append((points, tuple(_find_sconst(goal.dep_graph, "trapezoid", points))))
        elif goal.predicate_name == "lcompute":
            for st in goal.dep_graph.hyper_graph.keys():
                if st.predicate.NAME == "sconst" and st.args[0] == "trapezoid":
                    shapes.append((tuple(st.args[1:-1]), (st,)))
        else:
            return ()
        emissions: list[FormulaEmission] = []
        for points, deps in shapes:
            a, b, c, d = points
            emitted_for_shape = False
            for witness in find_parallel_base_height_witnesses(goal.dep_graph, a, b, c, d):
                if goal.predicate_name == "lcompute":
                    if not (
                        _segment_is_target(goal, a, b)
                        or _segment_is_target(goal, c, d)
                        or _segment_is_target(goal, witness.start, witness.end)
                    ):
                        continue
                emissions.append(
                    self._emit_variant(
                        points,
                        witness.start,
                        witness.end,
                        dependencies=deps + witness.dependencies,
                    )
                )
                emitted_for_shape = True
            if emitted_for_shape:
                continue
            for vertex in (c, d):
                for h, why in _visible_height_witnesses(goal.dep_graph, a, b, vertex):
                    if goal.predicate_name == "lcompute":
                        if not (_segment_is_target(goal, a, b) or _segment_is_target(goal, c, d) or _segment_is_target(goal, vertex, h)):
                            continue
                    emissions.append(self._emit_variant(points, vertex, h, dependencies=deps + why))
        return tuple(emissions)


class FormulaRegistry:
    def __init__(self) -> None:
        self._templates: list[FormulaTemplate] = []

    def register(self, template: FormulaTemplate) -> None:
        self._templates.append(template)

    def emit_for_goal(self, ctx: Any, goal: FormulaGoal) -> list[FormulaEmission]:
        out: list[FormulaEmission] = []
        for template in self._templates:
            if goal.predicate_name not in template.can_help:
                continue
            if not template.match_goal(goal):
                continue
            out.extend(template.emit(ctx, goal))
        return out


_DEFAULT_REGISTRY: FormulaRegistry | None = None


def default_formula_registry() -> FormulaRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        registry = FormulaRegistry()
        registry.register(CosineLawTemplate())
        registry.register(SineLawTemplate())
        registry.register(TriangleAreaSineTemplate())
        registry.register(PolygonPerimeterTemplate())
        registry.register(CircleCircumferenceTemplate())
        registry.register(ArcLengthTemplate())
        registry.register(CircleAreaTemplate())
        registry.register(SectorAreaTemplate())
        registry.register(PolygonAreaDecompositionTemplate())
        registry.register(HeronAreaTemplate())
        registry.register(RectangleAreaTemplate())
        registry.register(SquareAreaTemplate())
        registry.register(RhombusAreaTemplate())
        registry.register(KiteAreaTemplate())
        registry.register(RegularPolygonAreaTemplate())
        registry.register(TriangleBaseHeightAreaTemplate())
        registry.register(ParallelogramAreaTemplate())
        registry.register(TrapezoidAreaTemplate())
        _DEFAULT_REGISTRY = registry
    return _DEFAULT_REGISTRY
