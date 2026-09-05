"""Full-graph cross-domain formula instantiation for compute discovery."""

from __future__ import annotations

import hashlib
import itertools
from typing import Any, Iterable

from newclid.algebraic_reasoning.equation_record import equation_fingerprint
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
from newclid.data_generation.compute_symbol_map import symbol_name
from newclid.data_generation.compute_types import (
    FormulaInstance,
    FormulaPool,
    VisibleTriangle,
    hydrate_formula_pool_provenance,
)
from newclid.dependencies.symbols import Point
from newclid.predicates.line_relation_alias import (
    find_parallel_base_height_witnesses,
    find_strict_line_relation_equivalent,
    find_triangle_height_witnesses,
)
from newclid.predicates.predicate import Predicate

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def _formula_id(name: str, equation: Any) -> str:
    normalized = equation_fingerprint(equation) if sp is not None else str(equation)
    digest = hashlib.sha256(f"{name}|{normalized}".encode("utf-8")).hexdigest()[:16]
    return f"{name}:{digest}"


def _statement_text(statement: Any) -> str:
    return statement.to_str() if hasattr(statement, "to_str") else str(statement)


def _statement_texts(values: Iterable[Any]) -> tuple[str, ...]:
    return tuple(sorted({_statement_text(value) for value in values}))


def _canonical_edge(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a.casefold(), b.casefold())))


def _find_ncoll(dep_graph: Any, names: tuple[str, str, str]) -> Any | None:
    target = {name.casefold() for name in names}
    for statement in dep_graph.hyper_graph:
        if statement.predicate.NAME != "ncoll" or len(statement.args) < 3:
            continue
        if {point.name.casefold() for point in statement.args[:3]} == target:
            return statement
    return None


def enumerate_visible_triangles(dep_graph: Any) -> tuple[VisibleTriangle, ...]:
    """Return non-degenerate three-edge cycles backed by explicit visual segments."""

    visible = {
        _canonical_edge(a, b)
        for a, b in getattr(dep_graph, "visible_segments", set())
        if str(a).casefold() != str(b).casefold()
    }
    if not visible:
        return ()
    names = sorted({name for edge in visible for name in edge}, key=Predicate.custom_key)
    triangles: list[VisibleTriangle] = []
    for a, b, c in itertools.combinations(names, 3):
        edges = (_canonical_edge(a, b), _canonical_edge(a, c), _canonical_edge(b, c))
        if not all(edge in visible for edge in edges):
            continue
        ncoll = _find_ncoll(dep_graph, (a, b, c))
        if ncoll is None:
            continue
        triangles.append(
            VisibleTriangle(
                names=(a, b, c),
                visible_edges=tuple(sorted(edges)),
                ncoll_statement=_statement_text(ncoll),
                source_statements=(_statement_text(ncoll),),
            )
        )
    return tuple(triangles)


def _points_for_triangle(dep_graph: Any, triangle: VisibleTriangle) -> tuple[Point, Point, Point] | None:
    points = tuple(dep_graph.symbols_graph.name2node.get(name) for name in triangle.names)
    if len(points) != 3 or not all(isinstance(point, Point) for point in points):
        return None
    return points  # type: ignore[return-value]


def _add_formula(
    pool: FormulaPool,
    *,
    name: str,
    equation: Any,
    structural_dependencies: tuple[str, ...],
    source_statements: tuple[str, ...],
    allowed_output_domains: tuple[Any, ...],
    metadata: dict[str, Any],
) -> None:
    pool.add(
        FormulaInstance(
            formula_id=_formula_id(name, equation),
            formula_name=name,
            equation=equation,
            formula_domain="cross_domain",
            symbols=tuple(sorted(equation.free_symbols, key=symbol_name)),
            structural_dependencies=structural_dependencies,
            source_statements=source_statements,
            allowed_output_domains=allowed_output_domains,
            metadata=metadata,
        )
    )


def _is_premise_statement(dep_graph: Any, statement: Any) -> bool:
    dependency = dep_graph.hyper_graph.get(statement)
    reason = str(getattr(dependency, "reason", "")).casefold()
    return any(marker in reason for marker in ("premise", "assumption", "given"))


def _has_premise_triangle_area(dep_graph: Any, names: tuple[str, str, str]) -> bool:
    target = set(names)
    for statement in dep_graph.hyper_graph:
        if statement.predicate.NAME != "sconst" or len(statement.args) < 5:
            continue
        if str(statement.args[0]) != "triangle":
            continue
        point_names = {point.name for point in statement.args[1:-1] if hasattr(point, "name")}
        if point_names == target and _is_premise_statement(dep_graph, statement):
            return True
    return False


def _emit_premise_metric_formulas(pool: FormulaPool, dep_graph: Any) -> None:
    """Instantiate metric bridges only when the matching metric is in the premise."""

    if sp is None:
        return
    for statement in tuple(dep_graph.hyper_graph):
        if not _is_premise_statement(dep_graph, statement):
            continue
        name = statement.predicate.NAME
        args = statement.args
        equation = None
        formula_name = ""
        output_domains: tuple[Any, ...] = ()
        metadata: dict[str, Any] = {"trigger_statement": _statement_text(statement)}

        if name == "pconst" and len(args) >= 5:
            shape = str(args[0])
            points = tuple(args[1:-1])
            perimeter = perimeter_symbol(shape, *points)
            edges = tuple(
                (points[index], points[(index + 1) % len(points)])
                for index in range(len(points))
            )
            rhs = sum((length_symbol(a, b) for a, b in edges), sp.Integer(0))
            equation = sp.Eq(perimeter, rhs, evaluate=False)
            formula_name = "polygon_perimeter"
            output_domains = ("perimeter", "length")
            metadata.update({"shape": shape, "points": [point.name for point in points]})
        elif name in {"radius_const", "circumference_const"} and len(args) >= 2:
            center = args[0]
            equation = sp.Eq(
                circumference_symbol(center),
                2 * sp.pi * radius_symbol(center),
                evaluate=False,
            )
            formula_name = "circle_circumference"
            output_domains = ("radius",)
            metadata["center"] = center.name
        elif name in {"arc_measure_const", "arc_length_const"} and len(args) >= 4:
            center = args[0]
            arc_points = tuple(args[1:-1])
            equation = sp.Eq(
                arc_length_symbol(center, *arc_points),
                radius_symbol(center)
                * sp.pi
                * arc_measure_symbol(center, *arc_points),
                evaluate=False,
            )
            formula_name = "arc_length"
            output_domains = ("arc", "radius")
            metadata.update(
                {"center": center.name, "arc_points": [point.name for point in arc_points]}
            )
        elif name == "sconst" and len(args) >= 3 and str(args[0]) == "circle":
            center = args[1]
            equation = sp.Eq(
                area_symbol("circle", center),
                sp.pi * radius_symbol(center) ** 2,
                evaluate=False,
            )
            formula_name = "circle_area"
            output_domains = ("area", "radius")
            metadata["center"] = center.name
        elif name == "sconst" and len(args) >= 5 and str(args[0]) == "sector":
            a, center, b = args[1:-1]
            equation = sp.Eq(
                area_symbol("sector", a, center, b),
                sp.Rational(1, 2)
                * radius_symbol(center) ** 2
                * sp.pi
                * arc_measure_symbol(center, a, b),
                evaluate=False,
            )
            formula_name = "sector_area"
            output_domains = ("area", "radius", "arc")
            metadata.update(
                {"center": center.name, "arc_points": [a.name, b.name]}
            )

        if equation is None:
            continue
        _add_formula(
            pool,
            name=formula_name,
            equation=equation,
            structural_dependencies=("premise_metric_constant",),
            source_statements=(_statement_text(statement),),
            allowed_output_domains=output_domains,
            metadata=metadata,
        )


def _emit_triangle_laws(
    pool: FormulaPool,
    triangle: VisibleTriangle,
    points: tuple[Point, Point, Point],
    *,
    area_reverse_enabled: bool,
) -> None:
    if sp is None:
        return
    a, b, c = points
    ab = length_symbol(a, b)
    ac = length_symbol(a, c)
    bc = length_symbol(b, c)
    sin_a = trig_symbol("sin", b, a, c)
    sin_b = trig_symbol("sin", a, b, c)
    sin_c = trig_symbol("sin", a, c, b)
    cos_a = trig_symbol("cos", b, a, c)
    cos_b = trig_symbol("cos", a, b, c)
    cos_c = trig_symbol("cos", a, c, b)
    base_meta = {"triangle": list(triangle.names), "visible_edges": list(triangle.visible_edges)}
    sources = triangle.source_statements

    sine_equations = (
        sp.Eq(bc * sin_b, ac * sin_a, evaluate=False),
        sp.Eq(bc * sin_c, ab * sin_a, evaluate=False),
        sp.Eq(ac * sin_c, ab * sin_b, evaluate=False),
    )
    for index, equation in enumerate(sine_equations, 1):
        _add_formula(
            pool,
            name="law_of_sines",
            equation=equation,
            structural_dependencies=("visible_triangle", "ncoll"),
            source_statements=sources,
            allowed_output_domains=("length", "trig", "angle3"),
            metadata={**base_meta, "variant": index},
        )

    cosine_equations = (
        sp.Eq(bc**2, ab**2 + ac**2 - 2 * ab * ac * cos_a, evaluate=False),
        sp.Eq(ac**2, ab**2 + bc**2 - 2 * ab * bc * cos_b, evaluate=False),
        sp.Eq(ab**2, ac**2 + bc**2 - 2 * ac * bc * cos_c, evaluate=False),
    )
    for index, equation in enumerate(cosine_equations, 1):
        _add_formula(
            pool,
            name="law_of_cosines",
            equation=equation,
            structural_dependencies=("visible_triangle", "ncoll"),
            source_statements=sources,
            allowed_output_domains=("length", "trig", "angle3"),
            metadata={**base_meta, "variant": index},
        )

    area = area_symbol("triangle", a, b, c)
    area_equations = (
        sp.Eq(area, sp.Rational(1, 2) * ab * ac * sin_a, evaluate=False),
        sp.Eq(area, sp.Rational(1, 2) * ab * bc * sin_b, evaluate=False),
        sp.Eq(area, sp.Rational(1, 2) * ac * bc * sin_c, evaluate=False),
    )
    for index, equation in enumerate(area_equations, 1):
        _add_formula(
            pool,
            name="triangle_area_sine",
            equation=equation,
            structural_dependencies=("visible_triangle", "ncoll"),
            source_statements=sources,
            allowed_output_domains=("area", "length", "trig")
            if area_reverse_enabled
            else ("area",),
            metadata={
                **base_meta,
                "variant": index,
                "reverse_enabled": area_reverse_enabled,
            },
        )

    heron_rhs = (
        2 * bc**2 * ac**2
        + 2 * ac**2 * ab**2
        + 2 * ab**2 * bc**2
        - bc**4
        - ac**4
        - ab**4
    )
    _add_formula(
        pool,
        name="heron_area",
        equation=sp.Eq(16 * area**2, heron_rhs, evaluate=False),
        structural_dependencies=("visible_triangle", "ncoll"),
        source_statements=sources,
        allowed_output_domains=("area", "length")
        if area_reverse_enabled
        else ("area",),
        metadata={**base_meta, "reverse_enabled": area_reverse_enabled},
    )


def _emit_right_triangle_trig(
    pool: FormulaPool,
    dep_graph: Any,
    triangle: VisibleTriangle,
    points: tuple[Point, Point, Point],
) -> None:
    if sp is None:
        return
    for vertex in points:
        others = tuple(point for point in points if point.name != vertex.name)
        if len(others) != 2:
            continue
        p, q = others
        perpendicular = find_strict_line_relation_equivalent(
            dep_graph, "perp", vertex, p, vertex, q
        )
        if perpendicular is None:
            continue
        hypotenuse = length_symbol(p, q)
        vp = length_symbol(vertex, p)
        vq = length_symbol(vertex, q)
        sources = tuple(sorted(set(triangle.source_statements + (_statement_text(perpendicular),))))
        base_meta = {
            "triangle": list(triangle.names),
            "right_vertex": vertex.name,
            "visible_edges": list(triangle.visible_edges),
        }
        angle_rows = (
            (p, q, vq, vp),
            (q, p, vp, vq),
        )
        for acute, opposite_point, opposite, adjacent in angle_rows:
            sin_value = trig_symbol("sin", vertex, acute, opposite_point)
            cos_value = trig_symbol("cos", vertex, acute, opposite_point)
            tan_value = trig_symbol("tan", vertex, acute, opposite_point)
            rows = (
                ("right_triangle_sin", sp.Eq(opposite, sin_value * hypotenuse, evaluate=False)),
                ("right_triangle_cos", sp.Eq(adjacent, cos_value * hypotenuse, evaluate=False)),
                ("right_triangle_tan", sp.Eq(opposite, tan_value * adjacent, evaluate=False)),
            )
            for name, equation in rows:
                _add_formula(
                    pool,
                    name=name,
                    equation=equation,
                    structural_dependencies=("visible_triangle", "perp"),
                    source_statements=sources,
                    allowed_output_domains=("length", "trig", "angle3"),
                    metadata={**base_meta, "acute_vertex": acute.name},
                )


def _emit_triangle_base_height(
    pool: FormulaPool,
    dep_graph: Any,
    triangle: VisibleTriangle,
    points: tuple[Point, Point, Point],
    *,
    area_reverse_enabled: bool,
) -> None:
    if sp is None:
        return
    a, b, c = points
    area = area_symbol("triangle", a, b, c)
    for base0, base1, vertex in ((a, b, c), (b, c, a), (c, a, b)):
        for witness in find_triangle_height_witnesses(
            dep_graph, base0, base1, vertex
        ):
            base = length_symbol(base0, base1)
            height = length_symbol(vertex, witness.foot)
            sources = tuple(
                sorted(
                    set(
                        triangle.source_statements
                        + _statement_texts(witness.dependencies)
                    )
                )
            )
            _add_formula(
                pool,
                name="triangle_area_base_height",
                equation=sp.Eq(
                    area, sp.Rational(1, 2) * base * height, evaluate=False
                ),
                structural_dependencies=(
                    "visible_triangle",
                    "perpendicular_line_clusters",
                    "named_altitude_foot",
                ),
                source_statements=sources,
                allowed_output_domains=("area", "length")
                if area_reverse_enabled
                else ("area",),
                metadata={
                    "triangle": list(triangle.names),
                    "base": [base0.name, base1.name],
                    "vertex": vertex.name,
                    "foot": witness.foot.name,
                    "height": [vertex.name, witness.foot.name],
                    "foot_is_endpoint": witness.foot_is_endpoint,
                    "reverse_enabled": area_reverse_enabled,
                },
            )


def _visible_edges(dep_graph: Any) -> set[tuple[str, str]]:
    return {
        _canonical_edge(a, b)
        for a, b in getattr(dep_graph, "visible_segments", set())
        if str(a).casefold() != str(b).casefold()
    }


def _visible_loop(dep_graph: Any, points: tuple[Point, ...]) -> bool:
    visible = _visible_edges(dep_graph)
    names = tuple(point.name for point in points)
    if len(names) < 3:
        return False
    sides = tuple(
        _canonical_edge(names[index], names[(index + 1) % len(names)])
        for index in range(len(names))
    )
    return all(side in visible for side in sides)


def _visible_diagonal(dep_graph: Any, a: Point, c: Point) -> bool:
    return _canonical_edge(a.name, c.name) in _visible_edges(dep_graph)


def _iter_shape_loops(
    dep_graph: Any,
) -> Iterable[tuple[str, tuple[Point, ...], Any]]:
    supported = {
        "polygon",
        "quadrilateral",
        "rectangle",
        "square",
        "parallelogram",
        "rhombus",
        "trapezoid",
        "kite",
        "regular_polygon",
    }
    for statement in dep_graph.hyper_graph:
        if statement.predicate.NAME != "shape" or len(statement.args) < 4:
            continue
        shape = str(statement.args[0])
        if shape not in supported:
            continue
        points = statement.args[1:]
        if not all(isinstance(point, Point) for point in points):
            continue
        quad = points  # type: ignore[assignment]
        if not _visible_loop(dep_graph, quad):
            continue
        yield shape, quad, statement


def _edge_key(a: Point, b: Point) -> tuple[str, str]:
    return _canonical_edge(a.name, b.name)


def _has_cong_between_edges(
    dep_graph: Any,
    edge0: tuple[Point, Point],
    edge1: tuple[Point, Point],
) -> bool:
    target = {_edge_key(*edge0), _edge_key(*edge1)}
    for statement in dep_graph.hyper_graph:
        if statement.predicate.NAME != "cong" or len(statement.args) < 4:
            continue
        pairs = {
            _edge_key(a, b)
            for a, b in zip(statement.args[::2], statement.args[1::2])
            if isinstance(a, Point) and isinstance(b, Point)
        }
        if target.issubset(pairs):
            return True
    return False


def _shape_is_rhombus_like(
    dep_graph: Any,
    shape: str,
    points: tuple[Point, Point, Point, Point],
) -> bool:
    if shape == "rhombus":
        return True
    if shape != "parallelogram":
        return False
    a, b, c, d = points
    adjacent_pairs = (
        ((a, b), (b, c)),
        ((b, c), (c, d)),
        ((c, d), (d, a)),
        ((d, a), (a, b)),
    )
    return any(_has_cong_between_edges(dep_graph, first, second) for first, second in adjacent_pairs)


def _shape_is_rectangle_like(shape: str) -> bool:
    return shape in {"rectangle", "square"}


def _shape_is_square_like(shape: str) -> bool:
    return shape == "square"


def _emit_simple_shape_area(
    pool: FormulaPool,
    *,
    formula_name: str,
    output_shape: str,
    points: tuple[Point, ...],
    equation: Any,
    source_statement: Any,
    metadata: dict[str, Any] | None = None,
) -> None:
    _add_formula(
        pool,
        name=formula_name,
        equation=equation,
        structural_dependencies=("visible_shape_loop", "shape"),
        source_statements=(_statement_text(source_statement),),
        allowed_output_domains=("area",),
        metadata={
            "output_shape": output_shape,
            "points": [point.name for point in points],
            **(metadata or {}),
        },
    )


def _emit_rectangle_area(
    pool: FormulaPool,
    points: tuple[Point, Point, Point, Point],
    source_statement: Any,
    *,
    output_shape: str = "rectangle",
) -> None:
    if sp is None:
        return
    a, b, c, d = points
    area = area_symbol(output_shape, a, b, c, d)
    ab = length_symbol(a, b)
    bc = length_symbol(b, c)
    _emit_simple_shape_area(
        pool,
        formula_name=f"{output_shape}_area",
        output_shape=output_shape,
        points=points,
        equation=sp.Eq(area, ab * bc, evaluate=False),
        source_statement=source_statement,
    )


def _emit_square_area(
    pool: FormulaPool,
    points: tuple[Point, Point, Point, Point],
    source_statement: Any,
) -> None:
    if sp is None:
        return
    a, b, c, d = points
    area = area_symbol("square", a, b, c, d)
    ab = length_symbol(a, b)
    _emit_simple_shape_area(
        pool,
        formula_name="square_area",
        output_shape="square",
        points=points,
        equation=sp.Eq(area, ab**2, evaluate=False),
        source_statement=source_statement,
    )


def _emit_diagonal_half_product_area(
    pool: FormulaPool,
    shape: str,
    points: tuple[Point, Point, Point, Point],
    source_statement: Any,
    *,
    output_shape: str | None = None,
) -> None:
    if sp is None:
        return
    a, b, c, d = points
    area_shape = output_shape or shape
    area = area_symbol(area_shape, a, b, c, d)
    ac = length_symbol(a, c)
    bd = length_symbol(b, d)
    _emit_simple_shape_area(
        pool,
        formula_name=f"{area_shape}_area_diagonals",
        output_shape=area_shape,
        points=points,
        equation=sp.Eq(area, ac * bd / 2, evaluate=False),
        source_statement=source_statement,
        metadata={"source_shape": shape, "diagonals": [[a.name, c.name], [b.name, d.name]]},
    )


def _emit_parallelogram_area_sine(
    pool: FormulaPool,
    dep_graph: Any,
    shape: str,
    points: tuple[Point, Point, Point, Point],
    source_statement: Any,
    *,
    output_shape: str,
) -> None:
    if sp is None:
        return
    area = area_symbol(output_shape, *points)
    sources = (_statement_text(source_statement),)
    names = tuple(point.name for point in points)
    for index in range(4):
        prev_point = points[(index - 1) % 4]
        vertex = points[index]
        next_point = points[(index + 1) % 4]
        side0 = length_symbol(prev_point, vertex)
        side1 = length_symbol(vertex, next_point)
        included_sin = trig_symbol("sin", prev_point, vertex, next_point)
        equation = sp.Eq(area, side0 * side1 * included_sin, evaluate=False)
        _add_formula(
            pool,
            name=f"{output_shape}_area_sine",
            equation=equation,
            structural_dependencies=("visible_quadrilateral", "shape"),
            source_statements=sources,
            allowed_output_domains=("area",),
            metadata={
                "shape": shape,
                "output_shape": output_shape,
                "points": list(names),
                "variant_vertex": vertex.name,
            },
        )


def _emit_parallelogram_area_height(
    pool: FormulaPool,
    dep_graph: Any,
    shape: str,
    points: tuple[Point, Point, Point, Point],
    source_statement: Any,
    *,
    output_shape: str,
) -> None:
    if sp is None:
        return
    a, b, c, d = points
    area = area_symbol(output_shape, *points)
    emitted: set[tuple[str, str]] = set()
    for base0, base1, other0, other1 in ((a, b, c, d), (b, c, d, a)):
        for witness in find_parallel_base_height_witnesses(dep_graph, base0, base1, other0, other1):
            key = tuple(sorted((witness.start.name, witness.end.name)))
            if key in emitted:
                continue
            emitted.add(key)
            base = length_symbol(base0, base1)
            height = length_symbol(witness.start, witness.end)
            _add_formula(
                pool,
                name=f"{output_shape}_area_height",
                equation=sp.Eq(area, base * height, evaluate=False),
                structural_dependencies=("visible_shape_loop", "shape", "parallel_height"),
                source_statements=tuple(
                    sorted(
                        {
                            _statement_text(source_statement),
                            *(_statement_text(dep) for dep in witness.dependencies),
                        }
                    )
                ),
                allowed_output_domains=("area",),
                metadata={
                    "shape": shape,
                    "output_shape": output_shape,
                    "points": [point.name for point in points],
                    "base": [base0.name, base1.name],
                    "height": [witness.start.name, witness.end.name],
                },
            )


def _emit_polygon_area_split(
    pool: FormulaPool,
    dep_graph: Any,
    shape: str,
    points: tuple[Point, ...],
    source_statement: Any,
) -> None:
    if sp is None:
        return
    if len(points) < 4:
        return
    root = points[0]
    triangle_terms = []
    for index in range(1, len(points) - 1):
        if index > 1 and not _visible_diagonal(dep_graph, root, points[index]):
            return
        triangle_terms.append(area_symbol("triangle", root, points[index], points[index + 1]))
    area = area_symbol(shape, *points)
    equation = sp.Eq(
        area,
        sum(triangle_terms, sp.Integer(0)),
        evaluate=False,
    )
    _add_formula(
        pool,
        name=f"{shape}_area_split",
        equation=equation,
        structural_dependencies=("visible_shape_loop", "visible_fan_diagonals"),
        source_statements=(_statement_text(source_statement),),
        allowed_output_domains=("area",),
        metadata={"shape": shape, "points": [point.name for point in points]},
    )


def _emit_trapezoid_area_height(
    pool: FormulaPool,
    dep_graph: Any,
    points: tuple[Point, Point, Point, Point],
    source_statement: Any,
) -> None:
    if sp is None:
        return
    a, b, c, d = points
    area = area_symbol("trapezoid", *points)
    ab = length_symbol(a, b)
    cd = length_symbol(c, d)
    emitted: set[tuple[str, str]] = set()
    for witness in find_parallel_base_height_witnesses(dep_graph, a, b, c, d):
        key = tuple(sorted((witness.start.name, witness.end.name)))
        if key in emitted:
            continue
        emitted.add(key)
        height = length_symbol(witness.start, witness.end)
        _add_formula(
            pool,
            name="trapezoid_area_height",
            equation=sp.Eq(area, (ab + cd) * height / 2, evaluate=False),
            structural_dependencies=("visible_shape_loop", "shape", "parallel_height"),
            source_statements=tuple(
                sorted(
                    {
                        _statement_text(source_statement),
                        *(_statement_text(dep) for dep in witness.dependencies),
                    }
                )
            ),
            allowed_output_domains=("area",),
            metadata={
                "output_shape": "trapezoid",
                "points": [point.name for point in points],
                "height": [witness.start.name, witness.end.name],
            },
        )


def _emit_regular_polygon_area(
    pool: FormulaPool,
    points: tuple[Point, ...],
    source_statement: Any,
) -> None:
    if sp is None or len(points) < 3:
        return
    n = len(points)
    area = area_symbol("regular_polygon", *points)
    side = length_symbol(points[0], points[1])
    equation = sp.Eq(area, sp.Integer(n) * side**2 / (4 * sp.tan(sp.pi / n)), evaluate=False)
    _emit_simple_shape_area(
        pool,
        formula_name="regular_polygon_area",
        output_shape="regular_polygon",
        points=points,
        equation=equation,
        source_statement=source_statement,
    )


def _emit_shape_area_formulas(pool: FormulaPool, dep_graph: Any) -> None:
    for shape, raw_points, statement in _iter_shape_loops(dep_graph):
        if shape in {"polygon", "quadrilateral"}:
            _emit_polygon_area_split(pool, dep_graph, shape, raw_points, statement)
        if shape == "regular_polygon":
            _emit_regular_polygon_area(pool, raw_points, statement)
            _emit_polygon_area_split(pool, dep_graph, "polygon", raw_points, statement)
        if len(raw_points) != 4:
            continue
        points = raw_points  # type: ignore[assignment]
        if _shape_is_rectangle_like(shape):
            _emit_rectangle_area(pool, points, statement, output_shape="rectangle")
        if _shape_is_square_like(shape):
            _emit_square_area(pool, points, statement)
        if shape == "kite":
            _emit_diagonal_half_product_area(pool, shape, points, statement)
        if shape == "rhombus":
            _emit_diagonal_half_product_area(pool, shape, points, statement)
        if shape == "parallelogram":
            _emit_parallelogram_area_sine(
                pool,
                dep_graph,
                shape,
                points,
                statement,
                output_shape="parallelogram",
            )
            _emit_parallelogram_area_height(
                pool,
                dep_graph,
                shape,
                points,
                statement,
                output_shape="parallelogram",
            )
        if _shape_is_rhombus_like(dep_graph, shape, points):
            _emit_parallelogram_area_sine(
                pool,
                dep_graph,
                shape,
                points,
                statement,
                output_shape="rhombus",
            )
        if shape == "trapezoid":
            _emit_trapezoid_area_height(pool, dep_graph, points, statement)
        _emit_polygon_area_split(pool, dep_graph, "quadrilateral", points, statement)


def _emit_midpoint_area_halving(pool: FormulaPool, dep_graph: Any) -> None:
    """Turn DDAR's midpoint equal/split-area pair into a replayable bridge."""

    if sp is None:
        return
    equal_by_key: dict[tuple[str, str, str, str], Any] = {}
    split_by_key: dict[tuple[str, str, str, str], Any] = {}
    for statement in tuple(dep_graph.hyper_graph):
        if len(statement.args) < 4:
            continue
        name = statement.predicate.NAME
        if name not in {"midpoint_equal_area", "midpoint_split_area"}:
            continue
        r, p, m, q = statement.args[:4]
        key = (r.name, p.name, m.name, q.name)
        if name == "midpoint_equal_area":
            equal_by_key[key] = statement
        else:
            split_by_key[key] = statement

    for key in sorted(set(equal_by_key) & set(split_by_key)):
        r_name, p_name, m_name, q_name = key
        equal_statement = equal_by_key[key]
        split_statement = split_by_key[key]
        r, p, m, q = equal_statement.args[:4]
        whole = area_symbol("triangle", r, p, q)
        source_statements = _statement_texts((equal_statement, split_statement))
        for half, half_points in (
            (area_symbol("triangle", r, p, m), (r_name, p_name, m_name)),
            (area_symbol("triangle", r, m, q), (r_name, m_name, q_name)),
        ):
            equation = sp.Eq(half, whole / 2, evaluate=False)
            _add_formula(
                pool,
                name="midpoint_area_halving",
                equation=equation,
                structural_dependencies=("midpoint_equal_area", "midpoint_split_area"),
                source_statements=source_statements,
                allowed_output_domains=("area",),
                metadata={
                    "center_or_vertex": r_name,
                    "segment_start": p_name,
                    "midpoint": m_name,
                    "segment_end": q_name,
                    "whole_triangle": [r_name, p_name, q_name],
                    "half_triangle": list(half_points),
                },
            )


def build_cross_domain_formula_pool(dep_graph: Any) -> FormulaPool:
    """Instantiate cross-domain formulas over visible triangles and shape loops."""

    if sp is None:
        raise RuntimeError("sympy is required for compute formula discovery")
    pool = FormulaPool()
    for triangle in enumerate_visible_triangles(dep_graph):
        points = _points_for_triangle(dep_graph, triangle)
        if points is None:
            continue
        area_reverse_enabled = _has_premise_triangle_area(dep_graph, triangle.names)
        _emit_triangle_laws(
            pool,
            triangle,
            points,
            area_reverse_enabled=area_reverse_enabled,
        )
        _emit_triangle_base_height(
            pool,
            dep_graph,
            triangle,
            points,
            area_reverse_enabled=area_reverse_enabled,
        )
        _emit_right_triangle_trig(pool, dep_graph, triangle, points)
    _emit_shape_area_formulas(pool, dep_graph)
    _emit_midpoint_area_halving(pool, dep_graph)
    _emit_premise_metric_formulas(pool, dep_graph)
    hydrate_formula_pool_provenance(pool, dep_graph)
    return pool
