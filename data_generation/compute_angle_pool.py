"""Goal-independent Angle3 topology equations for compute discovery."""

from __future__ import annotations

import hashlib
import itertools
from collections import Counter
from fractions import Fraction
from math import pi
from typing import Any, Iterable

from newclid.algebraic_reasoning.closures.angle_closure import (
    numeric_angle_split_holds,
)
from newclid.algebraic_reasoning.equation_record import (
    EquationRecord,
    equation_fingerprint,
)
from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.numerical.ordinary_angles import ordinary_angle
from newclid.predicates.line_relation_alias import (
    get_line_relation_index,
    iter_shared_vertex_perp_witnesses,
)
from newclid.statement import Statement

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def _points(dep_graph: Any) -> tuple[Point, ...]:
    return tuple(
        sorted(
            dep_graph.symbols_graph.nodes_of_type(Point),
            key=lambda point: point.name,
        )
    )


def _dependencies(values: Iterable[Any]) -> tuple[Any, ...]:
    return tuple(sorted(set(values), key=repr))


def _record(
    equation: Any,
    *,
    source_rule: str,
    source_predicates: tuple[str, ...],
    dependencies: Iterable[Any] = (),
) -> EquationRecord | None:
    if sp is None or equation in (True, False, sp.true, sp.false):
        return None
    fingerprint = equation_fingerprint(equation)
    if not fingerprint:
        return None
    digest = hashlib.sha256(
        f"{source_rule}|{fingerprint}".encode("utf-8")
    ).hexdigest()[:16]
    return EquationRecord(
        eq=equation,
        kind="angle3_affine",
        source_rule=source_rule,
        source_predicates=source_predicates,
        dependencies=_dependencies(dependencies),
        free_symbols=tuple(sorted(equation.free_symbols, key=lambda symbol: symbol.name)),
        canonical_key=f"{source_rule}::{digest}",
    )


def _add_record(
    records: dict[str, EquationRecord],
    equation: Any,
    *,
    source_rule: str,
    source_predicates: tuple[str, ...],
    dependencies: Iterable[Any] = (),
) -> None:
    record = _record(
        equation,
        source_rule=source_rule,
        source_predicates=source_predicates,
        dependencies=dependencies,
    )
    if record is not None:
        records.setdefault(record.equation_fingerprint, record)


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
    return first, shared, second


def _ordinary_angle_fraction(a: Point, b: Point, c: Point) -> Fraction | None:
    angle = ordinary_angle(a.num, b.num, c.num)
    if angle is None:
        return None
    try:
        from newclid.tools import get_quotient

        return get_quotient(angle / pi)
    except Exception:
        return None


def _as_fraction(value: Any) -> Fraction | None:
    if isinstance(value, Fraction):
        return value
    try:
        if getattr(value, "is_Rational", False):
            return Fraction(int(value.p), int(value.q))
    except Exception:
        return None
    return None


def _add_const_angle_record(
    records: dict[str, EquationRecord],
    angle_system: Any,
    a: Point,
    b: Point,
    c: Point,
    value: Fraction,
    *,
    source_rule: str,
    source_predicates: tuple[str, ...],
    dependencies: Iterable[Any] = (),
) -> None:
    _add_record(
        records,
        sp.Eq(
            angle_system.symbol_for_points(a, b, c),
            sp.Rational(value.numerator, value.denominator),
            evaluate=False,
        ),
        source_rule=source_rule,
        source_predicates=source_predicates,
        dependencies=dependencies,
    )


def _add_eq_angle_record(
    records: dict[str, EquationRecord],
    angle_system: Any,
    a: Point,
    b: Point,
    c: Point,
    d: Point,
    e: Point,
    f: Point,
    *,
    source_rule: str,
    source_predicates: tuple[str, ...],
    dependencies: Iterable[Any] = (),
) -> None:
    _add_record(
        records,
        sp.Eq(
            angle_system.symbol_for_points(a, b, c),
            angle_system.symbol_for_points(d, e, f),
            evaluate=False,
        ),
        source_rule=source_rule,
        source_predicates=source_predicates,
        dependencies=dependencies,
    )


def _add_supp_angle_record(
    records: dict[str, EquationRecord],
    angle_system: Any,
    a: Point,
    b: Point,
    c: Point,
    d: Point,
    e: Point,
    f: Point,
    *,
    source_rule: str,
    source_predicates: tuple[str, ...],
    dependencies: Iterable[Any] = (),
) -> None:
    _add_record(
        records,
        sp.Eq(
            angle_system.symbol_for_points(a, b, c)
            + angle_system.symbol_for_points(d, e, f),
            sp.Integer(1),
            evaluate=False,
        ),
        source_rule=source_rule,
        source_predicates=source_predicates,
        dependencies=dependencies,
    )


def _explicit_ray_relations(dep_graph: Any) -> list[tuple[str, Point, Point, Point, tuple[Any, ...]]]:
    relations: list[tuple[str, Point, Point, Point, tuple[Any, ...]]] = []
    for statement in tuple(dep_graph.hyper_graph):
        name = statement.predicate.NAME
        if name in {"same_ray", "opp_ray"} and len(statement.args) >= 3:
            a, o, b = statement.args[:3]
            relations.append(("same" if name == "same_ray" else "opp", a, o, b, (statement,)))
        elif name == "between" and len(statement.args) >= 3:
            a, b, c = statement.args[:3]
            relations.extend(
                (
                    ("opp", a, b, c, (statement,)),
                    ("same", b, a, c, (statement,)),
                    ("same", a, c, b, (statement,)),
                )
            )
    return relations


def _global_numeric_ray_relations(
    dep_graph: Any,
) -> list[tuple[str, Point, Point, Point, tuple[Any, ...]]]:
    relations: list[tuple[str, Point, Point, Point, tuple[Any, ...]]] = []
    for group in get_line_relation_index(dep_graph).groups:
        points = [
            dep_graph.symbols_graph.name2node.get(name)
            for name in sorted(group.names)
        ]
        points = [point for point in points if isinstance(point, Point)]
        for vertex in points:
            others = [point for point in points if point.name != vertex.name]
            for left, right in itertools.combinations(others, 2):
                try:
                    dot = (left.num - vertex.num).dot(right.num - vertex.num)
                except Exception:
                    continue
                if dot > 0:
                    relation = "same"
                elif dot < 0:
                    relation = "opp"
                else:
                    continue
                relations.append(
                    (relation, left, vertex, right, tuple(group.support))
                )
    return relations


def _dedup_ray_relations(
    relations: Iterable[tuple[str, Point, Point, Point, tuple[Any, ...]]],
) -> tuple[tuple[str, Point, Point, Point, tuple[Any, ...]], ...]:
    unique: dict[tuple[str, str, str, str], tuple[str, Point, Point, Point, tuple[Any, ...]]] = {}
    for relation, left, vertex, right, dependencies in relations:
        endpoint_names = sorted((left.name, right.name))
        key = (relation, endpoint_names[0], vertex.name, endpoint_names[1])
        existing = unique.get(key)
        if existing is None or (not existing[4] and dependencies):
            unique[key] = (relation, left, vertex, right, dependencies)
    return tuple(unique[key] for key in sorted(unique))


def _add_ray_topology_records(
    dep_graph: Any,
    angle_system: Any,
    records: dict[str, EquationRecord],
) -> None:
    points = _points(dep_graph)
    relations = _dedup_ray_relations(
        (*_explicit_ray_relations(dep_graph), *_global_numeric_ray_relations(dep_graph))
    )
    for relation, left, vertex, right, dependencies in relations:
        left_right = angle_system.symbol_for_points(left, vertex, right)
        value = sp.Integer(0) if relation == "same" else sp.Integer(1)
        _add_record(
            records,
            sp.Eq(left_right, value, evaluate=False),
            source_rule=f"global_{relation}_ray_value",
            source_predicates=("metric_topology", f"{relation}_ray"),
            dependencies=dependencies,
        )
        for other in points:
            if other.name in {left.name, vertex.name, right.name}:
                continue
            if not dep_graph.has_visible_segment(vertex, other):
                continue
            first = angle_system.symbol_for_points(other, vertex, left)
            second = angle_system.symbol_for_points(other, vertex, right)
            equation = (
                sp.Eq(first, second, evaluate=False)
                if relation == "same"
                else sp.Eq(first + second, sp.Integer(1), evaluate=False)
            )
            _add_record(
                records,
                equation,
                source_rule=f"global_{relation}_ray_alias",
                source_predicates=("metric_topology", f"{relation}_ray", "visible_ray"),
                dependencies=dependencies,
            )


def _add_angle_split_records(
    dep_graph: Any,
    angle_system: Any,
    records: dict[str, EquationRecord],
) -> None:
    points = _points(dep_graph)
    for vertex in points:
        neighbors = [
            point
            for point in points
            if point.name != vertex.name
            and dep_graph.has_visible_segment(vertex, point)
        ]
        for left, right in itertools.combinations(neighbors, 2):
            for middle in neighbors:
                if middle.name in {left.name, right.name}:
                    continue
                try:
                    holds = numeric_angle_split_holds(left, vertex, middle, right)
                except Exception:
                    holds = False
                if not holds:
                    continue
                equation = sp.Eq(
                    angle_system.symbol_for_points(left, vertex, middle)
                    + angle_system.symbol_for_points(middle, vertex, right),
                    angle_system.symbol_for_points(left, vertex, right),
                    evaluate=False,
                )
                _add_record(
                    records,
                    equation,
                    source_rule="global_angle_split_numeric",
                    source_predicates=("metric_topology", "visible_rays", "angle_split"),
                )


def _add_visible_triangle_sum_records(
    dep_graph: Any,
    angle_system: Any,
    records: dict[str, EquationRecord],
) -> None:
    points = _points(dep_graph)
    for a, b, c in itertools.combinations(points, 3):
        if not dep_graph.has_visible_polygon_edges((a, b, c)):
            continue
        coll = Statement.from_tokens(("coll", a.name, b.name, c.name), dep_graph)
        try:
            if coll is not None and coll.check_numerical():
                continue
        except Exception:
            continue
        equation = sp.Eq(
            angle_system.symbol_for_points(a, b, c)
            + angle_system.symbol_for_points(b, c, a)
            + angle_system.symbol_for_points(c, a, b),
            sp.Integer(1),
            evaluate=False,
        )
        _add_record(
            records,
            equation,
            source_rule="global_visible_triangle_sum",
            source_predicates=("metric_topology", "visible_triangle", "triangle_sum"),
        )


def _add_perpendicular_records(
    dep_graph: Any,
    angle_system: Any,
    records: dict[str, EquationRecord],
) -> None:
    for witness in iter_shared_vertex_perp_witnesses(
        dep_graph,
        require_visible_legs=True,
    ):
        equation = sp.Eq(
            angle_system.symbol_for_points(
                witness.left,
                witness.vertex,
                witness.right,
            ),
            sp.Rational(1, 2),
            evaluate=False,
        )
        _add_record(
            records,
            equation,
            source_rule="global_shared_vertex_perp",
            source_predicates=("perp", "collinear_clusters", "visible_legs"),
            dependencies=witness.dependencies,
        )


def _is_alternate_side_for_transversal(
    left: Point,
    right: Point,
    t1: Point,
    t2: Point,
) -> bool:
    if len({left.name, right.name, t1.name, t2.name}) < 4:
        return False
    try:
        line_vec = t2.num - t1.num
        left_vec = left.num - t1.num
        right_vec = right.num - t1.num
        left_cross = line_vec.x * left_vec.y - line_vec.y * left_vec.x
        right_cross = line_vec.x * right_vec.y - line_vec.y * right_vec.x
    except Exception:
        return False
    return left_cross * right_cross < 0


def _add_parallel_transversal_records(
    dep_graph: Any,
    angle_system: Any,
    records: dict[str, EquationRecord],
) -> None:
    index = get_line_relation_index(dep_graph)
    for relation in index.relation_records.get("para", ()):
        para_stmt = relation.stmt
        if len(para_stmt.args) < 4:
            continue
        p, q, r, s = para_stmt.args[:4]
        left_support = index.collect_support_points(dep_graph, p, q)
        right_support = index.collect_support_points(dep_graph, r, s)
        if set(left_support) & set(right_support):
            continue

        left_points = [
            left_support[name]
            for name in sorted(relation.left_names)
            if name in left_support
        ]
        right_points = [
            right_support[name]
            for name in sorted(relation.right_names)
            if name in right_support
        ]

        for v1, v1_deps in left_points:
            for r1, r1_deps in left_points:
                if r1.name == v1.name:
                    continue
                if not dep_graph.has_visible_segment(v1, r1):
                    continue
                for v2, v2_deps in right_points:
                    if v2.name in {v1.name, r1.name}:
                        continue
                    if not dep_graph.has_visible_segment(v1, v2):
                        continue
                    for r2, r2_deps in right_points:
                        if r2.name in {v2.name, v1.name, r1.name}:
                            continue
                        if not dep_graph.has_visible_segment(v2, r2):
                            continue
                        if not _is_alternate_side_for_transversal(r1, r2, v1, v2):
                            continue
                        dependencies = (
                            para_stmt,
                            *v1_deps,
                            *r1_deps,
                            *v2_deps,
                            *r2_deps,
                        )
                        _add_record(
                            records,
                            sp.Eq(
                                angle_system.symbol_for_points(r1, v1, v2),
                                angle_system.symbol_for_points(r2, v2, v1),
                                evaluate=False,
                            ),
                            source_rule="global_parallel_transversal",
                            source_predicates=(
                                "para",
                                "collinear_clusters",
                                "visible_transversal",
                                "alternate_interior",
                            ),
                            dependencies=dependencies,
                        )


def _add_numeric_angle_bridge_records(
    dep_graph: Any,
    angle_system: Any,
    records: dict[str, EquationRecord],
) -> None:
    for statement in tuple(dep_graph.hyper_graph):
        name = statement.predicate.NAME
        if name == "aconst" and len(statement.args) >= 5:
            a, b, c, d, raw_value = statement.args[:5]
            triple = _shared_vertex(a, b, c, d)
            given = _as_fraction(raw_value)
            if triple is None or given is None:
                continue
            x, o, y = triple
            ordinary = _ordinary_angle_fraction(x, o, y)
            if ordinary is None:
                continue
            if ordinary == given or ordinary == Fraction(1, 1) - given:
                _add_const_angle_record(
                    records,
                    angle_system,
                    x,
                    o,
                    y,
                    ordinary,
                    source_rule="global_aconst_angle_bridge",
                    source_predicates=("aconst", "metric_angle_orientation"),
                    dependencies=(statement,),
                )
        elif name == "eqangle" and len(statement.args) >= 8:
            a, b, c, d, e, f, g, h = statement.args[:8]
            left = _shared_vertex(a, b, c, d)
            right = _shared_vertex(e, f, g, h)
            if left is None or right is None:
                continue
            l1, lv, l2 = left
            r1, rv, r2 = right
            left_angle = ordinary_angle(l1.num, lv.num, l2.num)
            right_angle = ordinary_angle(r1.num, rv.num, r2.num)
            if left_angle is None or right_angle is None:
                continue
            if close_enough(left_angle, right_angle):
                _add_eq_angle_record(
                    records,
                    angle_system,
                    l1,
                    lv,
                    l2,
                    r1,
                    rv,
                    r2,
                    source_rule="global_eqangle_angle_bridge",
                    source_predicates=("eqangle", "metric_angle_orientation"),
                    dependencies=(statement,),
                )
            elif close_enough(left_angle + right_angle, pi):
                _add_supp_angle_record(
                    records,
                    angle_system,
                    l1,
                    lv,
                    l2,
                    r1,
                    rv,
                    r2,
                    source_rule="global_eqangle_angle_bridge_supp",
                    source_predicates=("eqangle", "metric_angle_orientation"),
                    dependencies=(statement,),
                )


def _cong_statement(dep_graph: Any, a: Point, b: Point, c: Point, d: Point) -> Any | None:
    target = {
        frozenset((a.name, b.name)),
        frozenset((c.name, d.name)),
    }
    for statement in tuple(dep_graph.hyper_graph):
        if statement.predicate.NAME != "cong" or len(statement.args) < 4:
            continue
        p, q, r, s = statement.args[:4]
        actual = {
            frozenset((p.name, q.name)),
            frozenset((r.name, s.name)),
        }
        if actual == target:
            return statement
    return None


def _add_shape_angle_records(
    dep_graph: Any,
    angle_system: Any,
    records: dict[str, EquationRecord],
) -> None:
    parallelogram_like = {"parallelogram", "rectangle", "square", "rhombus"}
    for statement in tuple(dep_graph.hyper_graph):
        if statement.predicate.NAME != "shape" or len(statement.args) < 5:
            continue
        shape = str(statement.args[0])
        points = statement.args[1:]
        if len(points) != 4 or not all(isinstance(point, Point) for point in points):
            continue
        a, b, c, d = points
        if len({a.name, b.name, c.name, d.name}) < 4:
            continue
        if shape in parallelogram_like:
            _add_eq_angle_record(
                records,
                angle_system,
                d,
                a,
                b,
                b,
                c,
                d,
                source_rule="global_shape_parallelogram_opposite",
                source_predicates=("shape", shape),
                dependencies=(statement,),
            )
            _add_eq_angle_record(
                records,
                angle_system,
                a,
                b,
                c,
                c,
                d,
                a,
                source_rule="global_shape_parallelogram_opposite",
                source_predicates=("shape", shape),
                dependencies=(statement,),
            )
            _add_supp_angle_record(
                records,
                angle_system,
                d,
                a,
                b,
                a,
                b,
                c,
                source_rule="global_shape_parallelogram_adjacent",
                source_predicates=("shape", shape),
                dependencies=(statement,),
            )
            _add_supp_angle_record(
                records,
                angle_system,
                a,
                b,
                c,
                b,
                c,
                d,
                source_rule="global_shape_parallelogram_adjacent",
                source_predicates=("shape", shape),
                dependencies=(statement,),
            )
        elif shape == "trapezoid":
            leg_cong = _cong_statement(dep_graph, a, d, b, c)
            if leg_cong is None:
                continue
            deps = (statement, leg_cong)
            _add_eq_angle_record(
                records,
                angle_system,
                d,
                a,
                b,
                a,
                b,
                c,
                source_rule="global_shape_isosceles_trapezoid_base",
                source_predicates=("shape", "cong", "trapezoid"),
                dependencies=deps,
            )
            _add_eq_angle_record(
                records,
                angle_system,
                a,
                d,
                c,
                b,
                c,
                d,
                source_rule="global_shape_isosceles_trapezoid_base",
                source_predicates=("shape", "cong", "trapezoid"),
                dependencies=deps,
            )


def _numeric_central_inscribed_relation(
    a: Point,
    o: Point,
    x: Point,
    c: Point,
    *,
    tol: float = 1e-7,
) -> str:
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


def _add_circle_angle_records(
    dep_graph: Any,
    angle_system: Any,
    records: dict[str, EquationRecord],
) -> None:
    midpoints: dict[tuple[str, str, str], Any] = {}
    for statement in tuple(dep_graph.hyper_graph):
        if statement.predicate.NAME != "midp" or len(statement.args) < 3:
            continue
        midpoint, left, right = statement.args[:3]
        midpoints[(midpoint.name, left.name, right.name)] = statement
        midpoints[(midpoint.name, right.name, left.name)] = statement

    for statement in tuple(dep_graph.hyper_graph):
        if statement.predicate.NAME != "circle" or len(statement.args) < 3:
            continue
        center = statement.args[0]
        circum_points = tuple(
            point for point in statement.args[1:] if isinstance(point, Point)
        )
        for p, q in itertools.combinations(circum_points, 2):
            _add_eq_angle_record(
                records,
                angle_system,
                center,
                p,
                q,
                p,
                q,
                center,
                source_rule="global_circle_isosceles",
                source_predicates=("circle",),
                dependencies=(statement,),
            )
            _add_eq_angle_record(
                records,
                angle_system,
                center,
                q,
                p,
                q,
                p,
                center,
                source_rule="global_circle_isosceles",
                source_predicates=("circle",),
                dependencies=(statement,),
            )

        for a, b in itertools.combinations(circum_points, 2):
            midpoint_statement = midpoints.get((center.name, a.name, b.name))
            if midpoint_statement is None:
                continue
            for x in circum_points:
                if x.name in {a.name, b.name}:
                    continue
                _add_const_angle_record(
                    records,
                    angle_system,
                    a,
                    x,
                    b,
                    Fraction(1, 2),
                    source_rule="global_diameter_right_angle",
                    source_predicates=("circle", "midp"),
                    dependencies=(statement, midpoint_statement),
                )

        for a, c in itertools.combinations(circum_points, 2):
            if len({center.name, a.name, c.name}) < 3:
                continue
            for x in circum_points:
                if x.name in {a.name, c.name}:
                    continue
                if not (
                    dep_graph.has_visible_segment(x, a)
                    and dep_graph.has_visible_segment(x, c)
                ):
                    continue
                relation = _numeric_central_inscribed_relation(a, center, x, c)
                if relation == "none":
                    continue
                inscribed = angle_system.symbol_for_points(a, x, c)
                central = angle_system.symbol_for_points(a, center, c)
                if relation == "equal_half":
                    equation = sp.Eq(2 * inscribed, central, evaluate=False)
                    source_rule = "global_circle_central_inscribed_minor"
                else:
                    equation = sp.Eq(
                        2 * inscribed + central,
                        sp.Integer(2),
                        evaluate=False,
                    )
                    source_rule = "global_circle_central_inscribed_major"
                _add_record(
                    records,
                    equation,
                    source_rule=source_rule,
                    source_predicates=("circle", "circle_central_inscribed"),
                    dependencies=(statement,),
                )


def build_global_angle_topology_records(
    dep_graph: Any,
) -> tuple[tuple[EquationRecord, ...], dict[str, Any]]:
    """Build all coordinate-assisted Angle3 topology equations without a goal."""

    if sp is None:
        raise RuntimeError("sympy is required for compute angle discovery")
    records: dict[str, EquationRecord] = {}
    angle_system = dep_graph.ar.angle3_system
    _add_ray_topology_records(dep_graph, angle_system, records)
    _add_angle_split_records(dep_graph, angle_system, records)
    _add_visible_triangle_sum_records(dep_graph, angle_system, records)
    _add_perpendicular_records(dep_graph, angle_system, records)
    _add_parallel_transversal_records(dep_graph, angle_system, records)
    _add_numeric_angle_bridge_records(dep_graph, angle_system, records)
    _add_shape_angle_records(dep_graph, angle_system, records)
    _add_circle_angle_records(dep_graph, angle_system, records)
    ordered = tuple(sorted(records.values(), key=lambda record: record.canonical_key))
    counts = Counter(record.source_rule for record in ordered)
    return ordered, {
        "generated_record_count": len(ordered),
        "generated_record_counts_by_rule": dict(sorted(counts.items())),
    }
