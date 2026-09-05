"""Goal-independent Length-domain equations used by compute discovery."""

from __future__ import annotations

import hashlib
import itertools
from typing import Any, Iterable

from newclid.algebraic_reasoning.equation_record import equation_fingerprint
from newclid.algebraic_reasoning.formula_symbols import length_symbol
from newclid.data_generation.compute_symbol_map import symbol_name
from newclid.data_generation.compute_types import (
    FormulaInstance,
    FormulaPool,
    RelativeFact,
    hydrate_formula_pool_provenance,
)
from newclid.dependencies.symbols import Point
from newclid.predicates.collinearity import _collinear_between
from newclid.predicates.line_relation_alias import (
    find_strict_line_relation_equivalent,
    get_line_relation_index,
    iter_shared_vertex_perp_witnesses,
)

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def _formula_id(name: str, equation: Any) -> str:
    normalized = equation_fingerprint(equation) if sp is not None else str(equation)
    digest = hashlib.sha256(f"{name}|{normalized}".encode("utf-8")).hexdigest()[:16]
    return f"{name}:{digest}"


def _statement_texts(values: Iterable[Any]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                value.to_str() if hasattr(value, "to_str") else str(value)
                for value in values
            }
        )
    )


def _instance_from_record(record: Any, *, formula_domain: str = "length") -> FormulaInstance:
    symbols = tuple(sorted(record.eq.free_symbols, key=symbol_name))
    return FormulaInstance(
        formula_id=_formula_id(record.source_rule, record.eq),
        formula_name=record.source_rule,
        equation=record.eq,
        formula_domain=formula_domain,
        symbols=symbols,
        structural_dependencies=tuple(record.source_predicates),
        source_statements=_statement_texts(record.dependencies),
        allowed_output_domains=("length",),
        metadata={"equation_kind": record.kind, "origin": "base_algebraic_system"},
    )


def _add_length_equation(
    pool: FormulaPool,
    *,
    formula_name: str,
    equation: Any,
    structural_dependencies: tuple[str, ...],
    source_statements: tuple[str, ...],
    metadata: dict[str, Any],
) -> None:
    pool.add(
        FormulaInstance(
            formula_id=_formula_id(formula_name, equation),
            formula_name=formula_name,
            equation=equation,
            formula_domain="length",
            symbols=tuple(sorted(equation.free_symbols, key=symbol_name)),
            structural_dependencies=structural_dependencies,
            source_statements=source_statements,
            allowed_output_domains=("length",),
            metadata=metadata,
        )
    )


def _point_sort_key(point: Any) -> tuple[str, str]:
    return (str(getattr(point, "name", point)).casefold(), str(getattr(point, "name", point)))


def _oriented_coll_splits(dep_graph: Any) -> tuple[tuple[Any, Any, Any, tuple[Any, ...]], ...]:
    splits: dict[tuple[str, str, str], tuple[Any, Any, Any, tuple[Any, ...]]] = {}
    for group in get_line_relation_index(dep_graph).groups:
        points = [
            dep_graph.symbols_graph.name2node.get(name)
            for name in sorted(group.names)
        ]
        points = [point for point in points if point is not None]
        for first, second, third in itertools.combinations(points, 3):
            split = None
            try:
                if _collinear_between(first, second, third):
                    split = (first, second, third)
                elif _collinear_between(second, first, third):
                    split = (second, first, third)
                elif _collinear_between(first, third, second):
                    split = (first, third, second)
            except Exception:
                continue
            if split is None:
                continue
            left, middle, right = split
            key = (left.name, middle.name, right.name)
            splits.setdefault(key, (left, middle, right, tuple(group.support)))
    return tuple(splits[key] for key in sorted(splits))


def _line_groups(dep_graph: Any) -> tuple[tuple[frozenset[str], tuple[Any, ...]], ...]:
    return tuple((group.names, tuple(group.support)) for group in get_line_relation_index(dep_graph).groups)


def _known_collinear_support(
    groups: tuple[tuple[frozenset[str], tuple[Any, ...]], ...],
    *points: Any,
) -> tuple[Any, ...] | None:
    names = {point.name for point in points}
    for group_names, support in groups:
        if names <= set(group_names):
            return support
    return None


def _line_group_for_pair(
    groups: tuple[tuple[frozenset[str], tuple[Any, ...]], ...],
    a: Any,
    b: Any,
) -> tuple[frozenset[str], tuple[Any, ...]]:
    names = {a.name, b.name}
    for group_names, support in groups:
        if names <= set(group_names):
            return group_names, support
    return frozenset(names), tuple()


def _midpoint_candidates(
    dep_graph: Any,
    coll_splits: tuple[tuple[Any, Any, Any, tuple[Any, ...]], ...],
) -> dict[frozenset[str], list[tuple[Any, tuple[Any, ...]]]]:
    candidates: dict[frozenset[str], list[tuple[Any, tuple[Any, ...]]]] = {}
    seen: set[tuple[frozenset[str], str]] = set()

    def add(midpoint: Any, left: Any, right: Any, deps: tuple[Any, ...]) -> None:
        side_key = frozenset((left.name, right.name))
        dedup_key = (side_key, midpoint.name)
        if dedup_key in seen:
            return
        seen.add(dedup_key)
        candidates.setdefault(side_key, []).append((midpoint, deps))

    cong_statements = [
        statement
        for statement in tuple(dep_graph.hyper_graph)
        if statement.predicate.NAME == "cong" and len(statement.args) >= 4
    ]
    for statement in tuple(dep_graph.hyper_graph):
        if statement.predicate.NAME != "midp" or len(statement.args) < 3:
            continue
        midpoint, left, right = statement.args[:3]
        add(midpoint, left, right, (statement,))

    for left, middle, right, coll_deps in coll_splits:
        left_seg = frozenset((left.name, middle.name))
        right_seg = frozenset((middle.name, right.name))
        for cong_statement in cong_statements:
            a0, a1, b0, b1 = cong_statement.args[:4]
            cong_left = frozenset((a0.name, a1.name))
            cong_right = frozenset((b0.name, b1.name))
            if {left_seg, right_seg} == {cong_left, cong_right}:
                add(middle, left, right, tuple(coll_deps) + (cong_statement,))
                break
    return candidates


def _emit_right_triangle_altitude_equations(
    pool: FormulaPool,
    dep_graph: Any,
    coll_splits: tuple[tuple[Any, Any, Any, tuple[Any, ...]], ...],
) -> None:
    seen: set[tuple[str, str, str, str]] = set()
    points = tuple(dep_graph.symbols_graph.nodes_of_type(Point))
    for left, foot, right, coll_deps in coll_splits:
        if not (
            dep_graph.has_visible_segment(left, foot)
            and dep_graph.has_visible_segment(foot, right)
        ):
            continue
        for vertex in points:
            if vertex.name in {left.name, foot.name, right.name}:
                continue
            if not (
                dep_graph.has_visible_segment(vertex, foot)
                and dep_graph.has_visible_segment(vertex, left)
                and dep_graph.has_visible_segment(vertex, right)
            ):
                continue
            right_perp = find_strict_line_relation_equivalent(
                dep_graph, "perp", vertex, left, vertex, right
            )
            altitude_perp = find_strict_line_relation_equivalent(
                dep_graph, "perp", vertex, foot, left, right
            )
            if right_perp is None or altitude_perp is None:
                continue
            key = (
                vertex.name,
                foot.name,
                min(left.name, right.name),
                max(left.name, right.name),
            )
            if key in seen:
                continue
            seen.add(key)
            equation = sp.Eq(
                length_symbol(vertex, foot) ** 2,
                length_symbol(left, foot) * length_symbol(foot, right),
                evaluate=False,
            )
            deps = tuple(coll_deps) + (right_perp, altitude_perp)
            _add_length_equation(
                pool,
                formula_name="global_right_triangle_altitude_geometric_mean",
                equation=equation,
                structural_dependencies=("coll", "perp"),
                source_statements=_statement_texts(deps),
                metadata={
                    "vertex": vertex.name,
                    "foot": foot.name,
                    "hypotenuse": [left.name, right.name],
                },
            )


def _emit_perpendicular_radius_bisects_chord(
    pool: FormulaPool,
    dep_graph: Any,
    coll_splits: tuple[tuple[Any, Any, Any, tuple[Any, ...]], ...],
) -> None:
    for circle_statement in tuple(dep_graph.hyper_graph):
        if circle_statement.predicate.NAME != "circle" or len(circle_statement.args) < 3:
            continue
        center = circle_statement.args[0]
        members = tuple(circle_statement.args[1:])
        for a, c in itertools.combinations(members, 2):
            for left, middle, right, coll_deps in coll_splits:
                if {left.name, right.name} != {a.name, c.name}:
                    continue
                if middle.name in {center.name, a.name, c.name}:
                    continue
                perp_statement = find_strict_line_relation_equivalent(
                    dep_graph, "perp", center, middle, a, c
                )
                if perp_statement is None:
                    continue
                deps = (circle_statement,) + tuple(coll_deps) + (perp_statement,)
                equations = (
                    sp.Eq(
                        length_symbol(a, middle),
                        length_symbol(middle, c),
                        evaluate=False,
                    ),
                    sp.Eq(
                        length_symbol(a, c),
                        length_symbol(a, middle) + length_symbol(middle, c),
                        evaluate=False,
                    ),
                )
                for index, equation in enumerate(equations, 1):
                    _add_length_equation(
                        pool,
                        formula_name="global_perpendicular_radius_bisects_chord",
                        equation=equation,
                        structural_dependencies=("circle", "coll", "perp"),
                        source_statements=_statement_texts(deps),
                        metadata={
                            "variant": index,
                            "center": center.name,
                            "chord": [a.name, c.name],
                            "midpoint": middle.name,
                        },
                    )


def _emit_angle_bisector_theorem(
    pool: FormulaPool,
    dep_graph: Any,
    groups: tuple[tuple[frozenset[str], tuple[Any, ...]], ...],
) -> None:
    for statement in tuple(dep_graph.hyper_graph):
        if statement.predicate.NAME != "angle_bisector" or len(statement.args) < 4:
            continue
        x, a, b, c = statement.args[:4]
        coll_deps = _known_collinear_support(groups, a, x, c)
        if coll_deps is None:
            continue
        equation = sp.Eq(
            length_symbol(a, x) * length_symbol(b, c),
            length_symbol(x, c) * length_symbol(a, b),
            evaluate=False,
        )
        deps = (statement,) + tuple(coll_deps)
        _add_length_equation(
            pool,
            formula_name="global_angle_bisector_theorem",
            equation=equation,
            structural_dependencies=("angle_bisector", "coll"),
            source_statements=_statement_texts(deps),
            metadata={"bisector_point": x.name, "triangle": [a.name, b.name, c.name]},
        )


def _emit_parallel_transversal_similarity(
    pool: FormulaPool,
    dep_graph: Any,
    groups: tuple[tuple[frozenset[str], tuple[Any, ...]], ...],
) -> None:
    index = get_line_relation_index(dep_graph)
    for relation in index.relation_records.get("para", ()):
        para_statement = relation.stmt
        p, q, r, s = para_statement.args[:4]
        left_group, left_deps = _line_group_for_pair(groups, p, q)
        right_group, right_deps = _line_group_for_pair(groups, r, s)
        if left_group & right_group:
            continue
        left_points = [
            dep_graph.symbols_graph.name2node[name]
            for name in sorted(left_group)
            if name in dep_graph.symbols_graph.name2node
        ]
        right_points = [
            dep_graph.symbols_graph.name2node[name]
            for name in sorted(right_group)
            if name in dep_graph.symbols_graph.name2node
        ]
        bridges: list[tuple[Any, Any, Any, tuple[Any, ...]]] = []
        for u in left_points:
            for v in right_points:
                if u.name == v.name:
                    continue
                for group_names, group_deps in groups:
                    if {u.name, v.name} <= set(group_names):
                        for center_name in sorted(set(group_names) - {u.name, v.name}):
                            if center_name in left_group or center_name in right_group:
                                continue
                            center = dep_graph.symbols_graph.name2node.get(center_name)
                            if center is not None:
                                bridges.append((center, u, v, group_deps))
        for i, (center, u, v, dep_uv) in enumerate(bridges):
            for center2, w, z, dep_wz in bridges[i + 1 :]:
                if center2.name != center.name or u.name == w.name or v.name == z.name:
                    continue
                deps = (para_statement,) + tuple(left_deps) + tuple(right_deps) + tuple(dep_uv) + tuple(dep_wz)
                equations = (
                    sp.Eq(
                        length_symbol(u, w) * length_symbol(center, v),
                        length_symbol(v, z) * length_symbol(center, u),
                        evaluate=False,
                    ),
                    sp.Eq(
                        length_symbol(u, w) * length_symbol(center, z),
                        length_symbol(v, z) * length_symbol(center, w),
                        evaluate=False,
                    ),
                )
                for variant, equation in enumerate(equations, 1):
                    _add_length_equation(
                        pool,
                        formula_name="global_parallel_transversal_similarity",
                        equation=equation,
                        structural_dependencies=("para", "coll"),
                        source_statements=_statement_texts(deps),
                        metadata={
                            "variant": variant,
                            "center": center.name,
                            "parallel_left": sorted(left_group),
                            "parallel_right": sorted(right_group),
                        },
                    )


def _emit_trapezoid_midline(
    pool: FormulaPool,
    dep_graph: Any,
    midpoint_by_side: dict[frozenset[str], list[tuple[Any, tuple[Any, ...]]]],
) -> None:
    for statement in tuple(dep_graph.hyper_graph):
        if statement.predicate.NAME != "shape" or len(statement.args) != 5:
            continue
        if str(statement.args[0]) != "trapezoid":
            continue
        _, a, b, c, d = statement.args
        for base1, base2, leg1, leg2 in (
            ((a, b), (c, d), (a, d), (b, c)),
            ((b, c), (d, a), (a, b), (c, d)),
        ):
            mids1 = midpoint_by_side.get(frozenset((leg1[0].name, leg1[1].name)), [])
            mids2 = midpoint_by_side.get(frozenset((leg2[0].name, leg2[1].name)), [])
            for m, deps_m in mids1:
                for n, deps_n in mids2:
                    deps = (statement,) + tuple(deps_m) + tuple(deps_n)
                    equation = sp.Eq(
                        2 * length_symbol(m, n),
                        length_symbol(*base1) + length_symbol(*base2),
                        evaluate=False,
                    )
                    _add_length_equation(
                        pool,
                        formula_name="global_trapezoid_midline",
                        equation=equation,
                        structural_dependencies=("shape", "midp"),
                        source_statements=_statement_texts(deps),
                        metadata={
                            "midline": [m.name, n.name],
                            "bases": [[base1[0].name, base1[1].name], [base2[0].name, base2[1].name]],
                        },
                    )


def _emit_centroid_median_ratio(
    pool: FormulaPool,
    dep_graph: Any,
    groups: tuple[tuple[frozenset[str], tuple[Any, ...]], ...],
    midpoint_by_side: dict[frozenset[str], list[tuple[Any, tuple[Any, ...]]]],
) -> None:
    candidate_names = sorted(
        {
            name
            for group_names, _support in groups
            for name in group_names
            if name in dep_graph.symbols_graph.name2node
        }
    )
    for ai, a_name in enumerate(candidate_names):
        for bi in range(ai + 1, len(candidate_names)):
            b_name = candidate_names[bi]
            for c_name in candidate_names[bi + 1 :]:
                a = dep_graph.symbols_graph.name2node[a_name]
                b = dep_graph.symbols_graph.name2node[b_name]
                c = dep_graph.symbols_graph.name2node[c_name]
                x_items = midpoint_by_side.get(frozenset((b_name, c_name)), [])
                y_items = midpoint_by_side.get(frozenset((c_name, a_name)), [])
                z_items = midpoint_by_side.get(frozenset((a_name, b_name)), [])
                if not (x_items and y_items and z_items):
                    continue
                for x, x_deps in x_items:
                    for y, y_deps in y_items:
                        for z, z_deps in z_items:
                            for center_name in candidate_names:
                                if center_name in {a_name, b_name, c_name, x.name, y.name, z.name}:
                                    continue
                                center = dep_graph.symbols_graph.name2node[center_name]
                                ax_deps = _known_collinear_support(groups, a, x, center)
                                by_deps = _known_collinear_support(groups, b, y, center)
                                cz_deps = _known_collinear_support(groups, c, z, center)
                                if ax_deps is None or by_deps is None or cz_deps is None:
                                    continue
                                deps = tuple(x_deps) + tuple(y_deps) + tuple(z_deps) + tuple(ax_deps) + tuple(by_deps) + tuple(cz_deps)
                                for vertex, foot in ((a, x), (b, y), (c, z)):
                                    equations = (
                                        sp.Eq(
                                            length_symbol(vertex, center),
                                            2 * length_symbol(center, foot),
                                            evaluate=False,
                                        ),
                                        sp.Eq(
                                            3 * length_symbol(vertex, center),
                                            2 * length_symbol(vertex, foot),
                                            evaluate=False,
                                        ),
                                    )
                                    for variant, equation in enumerate(equations, 1):
                                        _add_length_equation(
                                            pool,
                                            formula_name="global_centroid_median_ratio",
                                            equation=equation,
                                            structural_dependencies=("midp", "coll"),
                                            source_statements=_statement_texts(deps),
                                            metadata={
                                                "variant": variant,
                                                "triangle": [a.name, b.name, c.name],
                                                "center": center.name,
                                                "median": [vertex.name, foot.name],
                                            },
                                        )


def build_length_formula_pool(dep_graph: Any) -> FormulaPool:
    """Build all currently justified Length equations without selecting a goal."""

    if sp is None:
        raise RuntimeError("sympy is required for compute length discovery")
    pool = FormulaPool()
    ar = dep_graph.ar
    for record in ar.length_system.equations_by_key.values():
        pool.add(_instance_from_record(record))
    for record in ar.residual_pool.active.values():
        if record.eq.free_symbols and all(
            symbol_name(symbol).startswith("LEN__") for symbol in record.eq.free_symbols
        ):
            pool.add(_instance_from_record(record))

    for statement in tuple(dep_graph.hyper_graph):
        name = statement.predicate.NAME
        args = statement.args
        if name == "circle" and len(args) >= 3:
            center = args[0]
            anchor = args[1]
            for point in args[2:]:
                equation = sp.Eq(
                    length_symbol(center, anchor),
                    length_symbol(center, point),
                    evaluate=False,
                )
                _add_length_equation(
                    pool,
                    formula_name="global_circle_radius",
                    equation=equation,
                    structural_dependencies=("circle",),
                    source_statements=_statement_texts((statement,)),
                    metadata={
                        "center": center.name,
                        "anchor": anchor.name,
                        "point": point.name,
                    },
                )
        elif name in {"simtri", "simtrir"} and len(args) >= 6:
            a0, b0, c0, d0, e0, f0 = args[:6]
            equations = (
                sp.Eq(
                    length_symbol(a0, b0) * length_symbol(e0, f0),
                    length_symbol(b0, c0) * length_symbol(d0, e0),
                    evaluate=False,
                ),
                sp.Eq(
                    length_symbol(b0, c0) * length_symbol(f0, d0),
                    length_symbol(c0, a0) * length_symbol(e0, f0),
                    evaluate=False,
                ),
            )
            for index, equation in enumerate(equations, 1):
                _add_length_equation(
                    pool,
                    formula_name=f"global_{name}",
                    equation=equation,
                    structural_dependencies=(name,),
                    source_statements=_statement_texts((statement,)),
                    metadata={
                        "variant": index,
                        "left_triangle": [a0.name, b0.name, c0.name],
                        "right_triangle": [d0.name, e0.name, f0.name],
                    },
                )
        elif name in {"contri", "contrir"} and len(args) >= 6:
            a0, b0, c0, d0, e0, f0 = args[:6]
            for index, (left, right) in enumerate(
                (
                    ((a0, b0), (d0, e0)),
                    ((b0, c0), (e0, f0)),
                    ((c0, a0), (f0, d0)),
                ),
                1,
            ):
                equation = sp.Eq(
                    length_symbol(*left),
                    length_symbol(*right),
                    evaluate=False,
                )
                _add_length_equation(
                    pool,
                    formula_name=f"global_{name}",
                    equation=equation,
                    structural_dependencies=(name,),
                    source_statements=_statement_texts((statement,)),
                    metadata={
                        "variant": index,
                        "left_triangle": [a0.name, b0.name, c0.name],
                        "right_triangle": [d0.name, e0.name, f0.name],
                    },
                )

    coll_splits = _oriented_coll_splits(dep_graph)
    line_groups = _line_groups(dep_graph)
    midpoint_by_side = _midpoint_candidates(dep_graph, coll_splits)
    _emit_right_triangle_altitude_equations(pool, dep_graph, coll_splits)
    _emit_perpendicular_radius_bisects_chord(pool, dep_graph, coll_splits)
    _emit_angle_bisector_theorem(pool, dep_graph, line_groups)
    _emit_parallel_transversal_similarity(pool, dep_graph, line_groups)
    _emit_trapezoid_midline(pool, dep_graph, midpoint_by_side)
    _emit_centroid_median_ratio(pool, dep_graph, line_groups, midpoint_by_side)

    # Keep explicit midpoint facts in the goal-independent Length pool.  The
    # interactive length closure already emits these equations when a length
    # goal is queried, but discovery must expose them before selecting a goal.
    for statement in tuple(dep_graph.hyper_graph):
        if statement.predicate.NAME != "midp" or len(statement.args) < 3:
            continue
        midpoint, left, right = statement.args[:3]
        equations = (
            sp.Eq(
                length_symbol(left, midpoint),
                length_symbol(midpoint, right),
                evaluate=False,
            ),
            sp.Eq(
                length_symbol(left, right),
                length_symbol(left, midpoint) + length_symbol(midpoint, right),
                evaluate=False,
            ),
        )
        for equation in equations:
            pool.add(
                FormulaInstance(
                    formula_id=_formula_id("midp", equation),
                    formula_name="midp",
                    equation=equation,
                    formula_domain="length",
                    symbols=tuple(sorted(equation.free_symbols, key=symbol_name)),
                    structural_dependencies=("midp",),
                    source_statements=_statement_texts((statement,)),
                    allowed_output_domains=("length",),
                    metadata={
                        "midpoint": midpoint.name,
                        "left": left.name,
                        "right": right.name,
                    },
                )
            )
        # Preserve the direct consequence of the two midpoint equations.
        # Otherwise an affine elimination may prefer an unrelated metric
        # route even though DDAR has already certified that each half segment
        # is exactly half of the whole segment.
        for endpoint in (left, right):
            equation = sp.Eq(
                length_symbol(midpoint, endpoint),
                length_symbol(left, right) / 2,
                evaluate=False,
            )
            pool.add(
                FormulaInstance(
                    formula_id=_formula_id("midp_length_halving", equation),
                    formula_name="midp_length_halving",
                    equation=equation,
                    formula_domain="length",
                    symbols=tuple(sorted(equation.free_symbols, key=symbol_name)),
                    structural_dependencies=("midp",),
                    source_statements=_statement_texts((statement,)),
                    allowed_output_domains=("length",),
                    metadata={
                        "midpoint": midpoint.name,
                        "left": left.name,
                        "right": right.name,
                        "half_segment": [midpoint.name, endpoint.name],
                        "whole_segment": [left.name, right.name],
                    },
                )
            )

    for group in get_line_relation_index(dep_graph).groups:
        points = [
            dep_graph.symbols_graph.name2node.get(name)
            for name in sorted(group.names)
        ]
        points = [point for point in points if point is not None]
        for first, second, third in itertools.combinations(points, 3):
            split = None
            try:
                if _collinear_between(first, second, third):
                    split = (first, second, third)
                elif _collinear_between(second, first, third):
                    split = (second, first, third)
                elif _collinear_between(first, third, second):
                    split = (first, third, second)
            except Exception:
                continue
            if split is None:
                continue
            left, middle, right = split
            equation = sp.Eq(
                length_symbol(left, right),
                length_symbol(left, middle) + length_symbol(middle, right),
                evaluate=False,
            )
            pool.add(
                FormulaInstance(
                    formula_id=_formula_id("global_coll_between_numeric", equation),
                    formula_name="global_coll_between_numeric",
                    equation=equation,
                    formula_domain="length",
                    symbols=tuple(sorted(equation.free_symbols, key=symbol_name)),
                    structural_dependencies=("strict_collinear_cluster", "metric_point_order"),
                    source_statements=_statement_texts(group.support),
                    allowed_output_domains=("length",),
                    metadata={
                        "line_group": sorted(group.names),
                        "left": left.name,
                        "middle": middle.name,
                        "right": right.name,
                    },
                )
            )

    for witness in iter_shared_vertex_perp_witnesses(
        dep_graph,
        require_visible_legs=False,
    ):
        px = length_symbol(witness.vertex, witness.left)
        qx = length_symbol(witness.vertex, witness.right)
        pq = length_symbol(witness.left, witness.right)
        equation = sp.Eq(pq**2, px**2 + qx**2, evaluate=False)
        pool.add(
            FormulaInstance(
                formula_id=_formula_id("pythagorean", equation),
                formula_name="pythagorean",
                equation=equation,
                formula_domain="length",
                symbols=tuple(sorted(equation.free_symbols, key=symbol_name)),
                structural_dependencies=("perp", "collinear_clusters"),
                source_statements=_statement_texts(witness.dependencies),
                allowed_output_domains=("length",),
                metadata={
                    "vertex": witness.vertex.name,
                    "left": witness.left.name,
                    "right": witness.right.name,
                    "left_leg_visible": witness.left_leg_visible,
                    "right_leg_visible": witness.right_leg_visible,
                    "hypotenuse_visible": witness.hypotenuse_visible,
                },
            )
        )
    # All formula builders above retain only textual source statements for
    # compatibility.  Hydrate their DDAR ancestry in one pass before the pool
    # is handed to closure/candidate planning.
    hydrate_formula_pool_provenance(pool, dep_graph)
    return pool


def extract_length_relative_facts(pool: FormulaPool) -> tuple[RelativeFact, ...]:
    """Extract deterministic substitutions such as LEN_AB = k*LEN_CD."""

    if sp is None:
        return ()
    facts: dict[tuple[str, str], RelativeFact] = {}
    for instance in pool.instances.values():
        equation = instance.equation
        symbols = tuple(sorted(equation.free_symbols, key=symbol_name))
        if len(symbols) != 2 or not all(
            symbol_name(symbol).startswith("LEN__") for symbol in symbols
        ):
            continue
        delta = sp.expand(equation.lhs - equation.rhs)
        try:
            poly = sp.Poly(delta, *symbols)
        except Exception:
            continue
        if poly.total_degree() != 1 or sp.simplify(delta.subs({s: 0 for s in symbols})) != 0:
            continue
        lhs, anchor = symbols
        lhs_coeff = sp.simplify(delta.coeff(lhs))
        anchor_coeff = sp.simplify(delta.coeff(anchor))
        if lhs_coeff == 0 or anchor_coeff == 0:
            continue
        scale = sp.simplify(-anchor_coeff / lhs_coeff)
        if scale.free_symbols or scale == 0:
            continue
        rhs = sp.simplify(scale * anchor)
        fact = RelativeFact(
            lhs=lhs,
            rhs=rhs,
            domain="length",
            source_equation=str(equation),
            support_statements=instance.source_statements,
            provenance_ids=(instance.formula_id,),
        )
        facts[(symbol_name(lhs), str(rhs))] = fact
    return tuple(facts[key] for key in sorted(facts))
