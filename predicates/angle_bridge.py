from __future__ import annotations

from fractions import Fraction
from itertools import product
from typing import Optional

from numpy import pi

from newclid.algebraic_reasoning.algebraic_manipulator import config as ar_config
from newclid.dependencies.dependency import Dependency
from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.numerical.ordinary_angles import ordinary_angle
from newclid.predicates.predicate import Predicate
from newclid.tools import fraction_to_ordinary_angle, get_quotient
from newclid.predicates.trig_constants import (
    angle_from_cos_expr,
    angle_from_sin_expr,
    angle_from_tan_expr,
    maybe_rational,
    trig_expr,
    trig_value_to_token,
)


def _bridge_reason(base: Dependency, suffix: str) -> str:
    return f"Angle3Bridge[{base.statement.predicate.NAME}:{suffix}]"


def _canonical_angle_key(a: str, b: str, c: str) -> Optional[tuple[str, str, str]]:
    if len({a, b, c}) < 3:
        return None
    if Predicate.compare(a, c) <= 0:
        return (a, b, c)
    return (c, b, a)


def _allow_numeric_topology() -> bool:
    return bool(ar_config.get("angle_bridge_allow_numeric_topology", True))


def _allow_numeric_split() -> bool:
    return bool(ar_config.get("angle_bridge_allow_numeric_split", False))


def _allow_numeric_angle_bridge() -> bool:
    return bool(ar_config.get("angle_bridge_allow_numeric_angle_bridge", False))


def _is_topological_angle_fraction(value) -> bool:
    if not isinstance(value, Fraction):
        return False
    normalized = Fraction(value.numerator, value.denominator)
    return normalized in {Fraction(0, 1), Fraction(1, 2), Fraction(1, 1)}


def _is_degenerate_trig_value(pred_name: str, value) -> bool:
    if pred_name == "tanconst":
        return value == 0
    if pred_name in {"cosconst", "sinconst"}:
        return value in {0, 1, -1}
    return False


def _add_bridge(base: Dependency, tokens: tuple[str, ...], suffix: str) -> None:
    _add_bridge_with_why(base.statement.dep_graph, tokens, suffix, (base.statement,))


def _add_metric_verified_perp_from_angle3_const(dep: Dependency, a, b, c) -> None:
    from newclid.statement import Statement

    dep_graph = dep.statement.dep_graph
    tokens = ("perp", a.name, b.name, b.name, c.name)
    stmt = Statement.from_tokens(tokens, dep_graph)
    if stmt is None:
        return
    try:
        if not stmt.check_numerical():
            return
    except Exception:
        return
    _add_bridge(dep, tokens, "angle3_const_to_perp")
    inserted = dep_graph.hyper_graph.get(stmt, stmt)
    dep_graph.mark_metric_verified_perp(inserted.statement if hasattr(inserted, "statement") else stmt)


def _add_bridge_with_why(dep_graph, tokens: tuple[str, ...], suffix: str, why: tuple) -> None:
    from newclid.statement import Statement

    stmt = Statement.from_tokens(tokens, dep_graph)
    if stmt is None:
        return
    if not why:
        return
    dep = Dependency.mk(stmt, f"Angle3Bridge[{suffix}]", why)
    if stmt not in dep_graph.hyper_graph:
        try:
            dep.add()
        except Exception:
            return


def _ensure_numeric_stmt(dep_graph, tokens: tuple[str, ...]):
    from newclid.dependencies.dependency import NUMERICAL_CHECK
    from newclid.statement import Statement

    stmt = Statement.from_tokens(tokens, dep_graph)
    if stmt is None or not stmt.check_numerical():
        return None
    if stmt not in dep_graph.hyper_graph:
        try:
            Dependency.mk(stmt, NUMERICAL_CHECK, tuple()).add()
        except Exception:
            return None
    return stmt


def _existing_or_numeric_topology_stmt(
    dep_graph,
    tokens: tuple[str, ...],
    *,
    materialize_numeric_topology: bool = True,
):
    from newclid.statement import Statement

    stmt = Statement.from_tokens(tokens, dep_graph)
    if stmt is None:
        return None
    if stmt in dep_graph.hyper_graph:
        return stmt
    if (
        materialize_numeric_topology
        and tokens[0] in {"same_ray", "opp_ray", "between"}
        and _allow_numeric_topology()
    ):
        return _ensure_numeric_stmt(dep_graph, tokens)
    return None


def _other_points(dep_graph, forbidden: set[str], *, visible_from: Point | None = None) -> list[Point]:
    return sorted(
        (
            p
            for p in dep_graph.symbols_graph.nodes_of_type(Point)
            if p.name not in forbidden
            and (
                visible_from is None
                or dep_graph.has_visible_segment(visible_from, p)
            )
        ),
        key=lambda p: p.name,
    )


def _propagate_from_ray_relation(dep: Dependency, relation_name: str) -> None:
    a, o, b = dep.statement.args
    dep_graph = dep.statement.dep_graph
    predicate_name = "angle3_eq" if relation_name == "same_ray" else "angle3_supp"
    for t in _other_points(dep_graph, {a.name, o.name, b.name}, visible_from=o):
        _add_bridge_with_why(
            dep_graph,
            (predicate_name, t.name, o.name, a.name, t.name, o.name, b.name),
            f"{relation_name}_to_angle_alias_rhs",
            (dep.statement,),
        )
        _add_bridge_with_why(
            dep_graph,
            (predicate_name, a.name, o.name, t.name, b.name, o.name, t.name),
            f"{relation_name}_to_angle_alias_lhs",
            (dep.statement,),
        )


def _topology_variants(a: Point, b: Point, c: Point, dep_graph):
    if not _allow_numeric_topology():
        return []
    variants: list[tuple[str, object, tuple[str, str, str]]] = []
    for t in _other_points(dep_graph, {a.name, b.name, c.name}, visible_from=b):
        same_right = _ensure_numeric_stmt(dep_graph, ("same_ray", c.name, b.name, t.name))
        if same_right is not None:
            variants.append(("same", same_right, (a.name, b.name, t.name)))
        opp_right = _ensure_numeric_stmt(dep_graph, ("opp_ray", c.name, b.name, t.name))
        if opp_right is not None:
            variants.append(("opp", opp_right, (a.name, b.name, t.name)))
        same_left = _ensure_numeric_stmt(dep_graph, ("same_ray", a.name, b.name, t.name))
        if same_left is not None:
            variants.append(("same", same_left, (t.name, b.name, c.name)))
        opp_left = _ensure_numeric_stmt(dep_graph, ("opp_ray", a.name, b.name, t.name))
        if opp_left is not None:
            variants.append(("opp", opp_left, (t.name, b.name, c.name)))
    return variants


def _bridge_numeric_split_from_outer_angle(
    dep_graph,
    left: Point,
    vertex: Point,
    right: Point,
    why: tuple,
    *,
    tol: float = 1e-7,
) -> None:
    if not _allow_numeric_split():
        return
    outer = ordinary_angle(left.num, vertex.num, right.num)
    if outer is None or outer <= tol:
        return
    if not (
        dep_graph.has_visible_segment(vertex, left)
        and dep_graph.has_visible_segment(vertex, right)
    ):
        return
    for mid in _other_points(
        dep_graph,
        {left.name, vertex.name, right.name},
        visible_from=vertex,
    ):
        a1 = ordinary_angle(left.num, vertex.num, mid.num)
        a2 = ordinary_angle(mid.num, vertex.num, right.num)
        if a1 is None or a2 is None:
            continue
        if a1 <= tol or a2 <= tol:
            continue
        if abs((a1 + a2) - outer) > tol:
            continue
        _add_bridge_with_why(
            dep_graph,
            (
                "angle3_affine",
                left.name,
                vertex.name,
                mid.name,
                "1",
                mid.name,
                vertex.name,
                right.name,
                "1",
                left.name,
                vertex.name,
                right.name,
                "-1",
                "0",
            ),
            "numeric_angle_split",
            why,
        )


def _shared_vertex(a: Point, b: Point, c: Point, d: Point) -> Optional[tuple[Point, Point, Point]]:
    common = ({a.name, b.name} & {c.name, d.name})
    if len(common) != 1:
        return None
    (shared_name,) = tuple(common)
    mapping = {p.name: p for p in (a, b, c, d)}
    shared = mapping[shared_name]
    first = a if b.name == shared_name else b
    second = c if d.name == shared_name else d
    if first.name == second.name:
        return None
    return (first, shared, second)


def _dedup_why(why: tuple[Point, ...] | tuple) -> tuple:
    return tuple(sorted(set(why), key=repr))


def _line_point_options(
    dep_graph,
    a: Point,
    b: Point,
    o: Point,
    *,
    materialize_numeric_topology: bool = True,
) -> list[tuple[Point, int, tuple]]:
    options: list[tuple[Point, int, tuple]] = []
    if o.name == a.name and o.name != b.name:
        return [(b, 0, tuple())]
    if o.name == b.name and o.name != a.name:
        return [(a, 0, tuple())]

    same_a = _existing_or_numeric_topology_stmt(
        dep_graph,
        ("same_ray", o.name, a.name, b.name),
        materialize_numeric_topology=materialize_numeric_topology,
    )
    opp_a = _existing_or_numeric_topology_stmt(
        dep_graph,
        ("opp_ray", o.name, a.name, b.name),
        materialize_numeric_topology=materialize_numeric_topology,
    )
    same_b = _existing_or_numeric_topology_stmt(
        dep_graph,
        ("same_ray", o.name, b.name, a.name),
        materialize_numeric_topology=materialize_numeric_topology,
    )
    opp_b = _existing_or_numeric_topology_stmt(
        dep_graph,
        ("opp_ray", o.name, b.name, a.name),
        materialize_numeric_topology=materialize_numeric_topology,
    )

    if same_a is not None:
        options.append((a, 0, (same_a,)))
    elif opp_a is not None:
        options.append((a, 1, (opp_a,)))

    if same_b is not None:
        options.append((b, 0, (same_b,)))
    elif opp_b is not None:
        options.append((b, 1, (opp_b,)))

    return options


def resolve_line_pair_to_angle3(
    dep_graph,
    a: Point,
    b: Point,
    c: Point,
    d: Point,
    *,
    materialize_numeric_topology: bool = True,
):
    shared = _shared_vertex(a, b, c, d)
    if shared is not None:
        x, o, y = shared
        line_angle = ((d.num - c.num).angle() - (b.num - a.num).angle()) % pi
        if close_enough(line_angle, pi):
            line_angle = 0.0
        triple_angle = ordinary_angle(x.num, o.num, y.num)
        if triple_angle is None:
            return None
        if close_enough(triple_angle, line_angle):
            parity = 0
        elif close_enough(triple_angle, pi - line_angle):
            parity = 1
        else:
            return None
        return (x, o, y), parity, tuple()

    candidates = sorted(
        dep_graph.symbols_graph.nodes_of_type(Point),
        key=lambda p: p.name,
    )
    for o in candidates:
        left_options = _line_point_options(
            dep_graph,
            a,
            b,
            o,
            materialize_numeric_topology=materialize_numeric_topology,
        )
        if not left_options:
            continue
        right_options = _line_point_options(
            dep_graph,
            c,
            d,
            o,
            materialize_numeric_topology=materialize_numeric_topology,
        )
        if not right_options:
            continue
        for (x, left_flip, left_why), (y, right_flip, right_why) in product(
            left_options, right_options
        ):
            if len({x.name, o.name, y.name}) < 3:
                continue
            return (
                (x, o, y),
                left_flip ^ right_flip,
                _dedup_why(left_why + right_why),
            )
    return None


def resolve_eqangle_to_angle3_relation(
    dep_graph,
    args,
    *,
    materialize_numeric_topology: bool = True,
):
    if len(args) < 8:
        return None
    try:
        points = tuple(
            arg if isinstance(arg, Point) else dep_graph.symbols_graph.name2node[str(arg)]
            for arg in args[:8]
        )
    except Exception:
        return None
    a, b, c, d, e, f, g, h = points
    left = resolve_line_pair_to_angle3(
        dep_graph,
        a,
        b,
        c,
        d,
        materialize_numeric_topology=materialize_numeric_topology,
    )
    right = resolve_line_pair_to_angle3(
        dep_graph,
        e,
        f,
        g,
        h,
        materialize_numeric_topology=materialize_numeric_topology,
    )
    if left is None or right is None:
        return None
    (l1, lv, l2), left_parity, left_why = left
    (r1, rv, r2), right_parity, right_why = right
    predicate_name = "angle3_eq" if (left_parity ^ right_parity) == 0 else "angle3_supp"
    return (
        predicate_name,
        (l1.name, lv.name, l2.name, r1.name, rv.name, r2.name),
        _dedup_why(left_why + right_why),
    )


def _ordinary_angle_fraction(a: Point, b: Point, c: Point) -> Optional[Fraction]:
    ang = ordinary_angle(a.num, b.num, c.num)
    if ang is None:
        return None
    return get_quotient(ang / pi)


def _explicit_triangle_branch(dep_graph, a: Point, b: Point, c: Point) -> tuple[str | None, tuple]:
    target_names = {a.name, b.name, c.name}
    for st in tuple(dep_graph.hyper_graph.keys()):
        if st.predicate.NAME != "perp" or len(st.args) != 4:
            continue
        triple = _shared_vertex(*st.args)
        if triple is None:
            continue
        left, vertex, right = triple
        if {left.name, vertex.name, right.name} != target_names:
            continue
        if vertex.name == b.name:
            return "right", (st,)
        if b.name in {left.name, right.name}:
            return "acute", (st,)
    return None, tuple()


def _trig_alias_value(pred_name: str, value, *, is_supp: bool):
    if not is_supp:
        return value
    if pred_name in {"cosconst", "tanconst"}:
        return -value
    return value


def _propagate_trig_relation(
    dep_graph,
    *,
    pred_name: str,
    source_key: tuple[str, str, str],
    value,
    why: tuple,
) -> None:
    if not why:
        return
    if _is_degenerate_trig_value(pred_name, value):
        return
    for st in tuple(dep_graph.hyper_graph.keys()):
        name = st.predicate.NAME
        if name not in {"angle3_eq", "angle3_supp"}:
            continue
        a, b, c, d, e, f = st.args
        left_key = _canonical_angle_key(a.name, b.name, c.name)
        right_key = _canonical_angle_key(d.name, e.name, f.name)
        if left_key is None or right_key is None:
            continue
        if source_key == left_key:
            alias_key = right_key
        elif source_key == right_key:
            alias_key = left_key
        else:
            continue
        alias_value = _trig_alias_value(
            pred_name,
            value,
            is_supp=(name == "angle3_supp"),
        )
        _add_bridge_with_why(
            dep_graph,
            (
                pred_name,
                alias_key[0],
                alias_key[1],
                alias_key[2],
                trig_value_to_token(alias_value),
            ),
            "angle3_relation_to_trig_alias",
            _dedup_why(why + (st,)),
        )


def bridge_from_perp(dep: Dependency) -> None:
    a, b, c, d = dep.statement.args
    triple = _shared_vertex(a, b, c, d)
    if triple is None:
        return
    x, o, y = triple
    _add_bridge(
        dep,
        ("angle3_const", x.name, o.name, y.name, fraction_to_ordinary_angle(Fraction(1, 2))),
        "perp_to_angle3_const",
    )


def bridge_from_eqangle(dep: Dependency) -> None:
    # An angle3 relation converted to eqangle loses the orientation of its
    # rays. Do not immediately convert that relation back again.
    if (
        dep.reason == "Angle3Bridge[angle3_relation_to_eqangle]"
        and any(
            getattr(statement.predicate, "NAME", "") in {"angle3_eq", "angle3_supp"}
            for statement in dep.why
        )
    ):
        return
    relation = resolve_eqangle_to_angle3_relation(
        dep.statement.dep_graph,
        dep.statement.args,
        materialize_numeric_topology=True,
    )
    if relation is None:
        return
    predicate_name, angle_args, why = relation
    try:
        points = tuple(
            dep.statement.dep_graph.symbols_graph.name2node[name]
            for name in angle_args
        )
        left_angle = ordinary_angle(points[0].num, points[1].num, points[2].num)
        right_angle = ordinary_angle(points[3].num, points[4].num, points[5].num)
    except Exception:
        return
    if left_angle is None or right_angle is None:
        return
    if close_enough(left_angle, right_angle):
        predicate_name = "angle3_eq"
    elif close_enough(left_angle + right_angle, pi):
        predicate_name = "angle3_supp"
    else:
        # Unoriented support-line equality alone is insufficient to classify
        # the ordered three-point angles.
        return
    _add_bridge_with_why(
        dep.statement.dep_graph,
        (predicate_name, *angle_args),
        "eqangle_to_angle3_relation",
        _dedup_why((dep.statement,) + why),
    )


def bridge_from_aconst(dep: Dependency) -> None:
    a, b, c, d, value = dep.statement.args
    resolved = resolve_line_pair_to_angle3(dep.statement.dep_graph, a, b, c, d)
    if resolved is None:
        return
    (x, o, y), parity, why = resolved
    bridged = value if parity == 0 else Fraction(1, 1) - value
    _add_bridge_with_why(
        dep.statement.dep_graph,
        ("angle3_const", x.name, o.name, y.name, fraction_to_ordinary_angle(bridged)),
        "aconst_to_angle3_const",
        _dedup_why((dep.statement,) + why),
    )


def bridge_from_same_ray(dep: Dependency) -> None:
    a, o, b = dep.statement.args
    _add_bridge(
        dep,
        ("angle3_const", a.name, o.name, b.name, fraction_to_ordinary_angle(Fraction(0, 1))),
        "same_ray_to_angle3_const",
    )
    _propagate_from_ray_relation(dep, "same_ray")


def bridge_from_opp_ray(dep: Dependency) -> None:
    a, o, b = dep.statement.args
    _add_bridge(
        dep,
        ("angle3_const", a.name, o.name, b.name, fraction_to_ordinary_angle(Fraction(1, 1))),
        "opp_ray_to_angle3_const",
    )
    _propagate_from_ray_relation(dep, "opp_ray")
    _bridge_numeric_split_from_outer_angle(dep.statement.dep_graph, a, o, b, (dep.statement,))


def bridge_from_between(dep: Dependency) -> None:
    a, b, c = dep.statement.args
    # b lies between a and c
    # so rays BA and BC are opposite, while from the endpoints
    # AB/AC and CA/CB are same-ray relations.
    _add_bridge(dep, ("opp_ray", a.name, b.name, c.name), "between_to_opp_ray")
    _add_bridge(dep, ("same_ray", b.name, a.name, c.name), "between_to_same_ray_left")
    _add_bridge(dep, ("same_ray", a.name, c.name, b.name), "between_to_same_ray_right")


def bridge_from_coll(dep: Dependency) -> None:
    if not _allow_numeric_topology():
        return
    if len(dep.statement.args) != 3:
        return
    a, b, c = dep.statement.args
    dep_graph = dep.statement.dep_graph
    candidates = (
        (a.name, b.name, c.name),
        (b.name, a.name, c.name),
        (a.name, c.name, b.name),
    )
    for tokens in candidates:
        stmt = _ensure_numeric_stmt(dep_graph, ("between",) + tokens)
        if stmt is not None:
            _add_bridge_with_why(
                dep_graph,
                ("between",) + tokens,
                "coll_to_between_numeric",
                (dep.statement,),
            )
            break


def bridge_from_angle3_const(dep: Dependency) -> None:
    a, b, c, value = dep.statement.args
    _add_bridge(
        dep,
        ("angle3_value", a.name, b.name, c.name, trig_value_to_token(value)),
        "angle3_const_to_angle3_value",
    )
    if value == Fraction(1, 2):
        _add_metric_verified_perp_from_angle3_const(dep, a, b, c)
    if value in {Fraction(0, 1), Fraction(1, 1)}:
        _add_bridge(dep, ("coll", a.name, b.name, c.name), "angle3_const_to_coll")
    if not _is_topological_angle_fraction(value):
        # Keep cosine available globally for cosine-law extraction.
        # General sine/tangent facts stay in the angle layer and are lowered on demand.
        trig_value = trig_expr("cos", value)
        if trig_value is not None:
            _add_bridge(
                dep,
                ("cosconst", a.name, b.name, c.name, trig_value_to_token(trig_value)),
                "angle3_const_to_cosconst",
            )
    # Keep only the oriented value. Reverse rays are handled by the bridge
    # from aconst, rather than by eagerly injecting a supplementary value.
    _add_bridge(
        dep,
        (
            "aconst",
            a.name,
            b.name,
            b.name,
            c.name,
            fraction_to_ordinary_angle(value),
        ),
        "angle3_const_to_aconst",
    )
    for relation, topo_stmt, triple in _topology_variants(a, b, c, dep.statement.dep_graph):
        propagated = value if relation == "same" else Fraction(1, 1) - value
        _add_bridge_with_why(
            dep.statement.dep_graph,
            (
                "angle3_const",
                triple[0],
                triple[1],
                triple[2],
                fraction_to_ordinary_angle(propagated),
            ),
            "angle3_const_topology_alias",
            (dep.statement, topo_stmt),
        )
    _bridge_numeric_split_from_outer_angle(dep.statement.dep_graph, a, b, c, (dep.statement,))


def bridge_from_angle3_value(dep: Dependency) -> None:
    a, b, c, value = dep.statement.args
    rational_value = maybe_rational(value)
    if rational_value is not None:
        _add_bridge(
            dep,
            ("angle3_const", a.name, b.name, c.name, fraction_to_ordinary_angle(rational_value)),
            "angle3_value_to_angle3_const",
        )


def bridge_from_trig_const(dep: Dependency) -> None:
    a, b, c, value = dep.statement.args
    name = dep.statement.predicate.NAME
    theta_expr = None
    extra_why: tuple = tuple()
    if name == "cosconst":
        theta_expr = angle_from_cos_expr(value)
    elif name == "tanconst":
        theta_expr = angle_from_tan_expr(value)
    elif name == "sinconst":
        theta_expr = angle_from_sin_expr(value)
        if theta_expr is None:
            branch, branch_why = _explicit_triangle_branch(
                dep.statement.dep_graph, a, b, c
            )
            if branch == "acute":
                theta_expr = angle_from_sin_expr(value, branch="acute")
                extra_why = branch_why
    if theta_expr is not None:
        rational_theta = maybe_rational(theta_expr)
        dep_graph = dep.statement.dep_graph
        angle_system = dep_graph.ar.angle3_system
        symbol = angle_system.symbol_for_points(a, b, c)
        committed_value = angle_system.committed_known_values.get(symbol)
        committed_rational = (
            maybe_rational(committed_value) if committed_value is not None else None
        )
        if rational_theta is None and committed_rational is None:
            _add_bridge_with_why(
                dep_graph,
                ("angle3_value", a.name, b.name, c.name, trig_value_to_token(theta_expr)),
                "trigconst_to_angle3_value",
                _dedup_why((dep.statement,) + extra_why),
            )
        if rational_theta is not None:
            _add_bridge_with_why(
                dep_graph,
                ("angle3_const", a.name, b.name, c.name, fraction_to_ordinary_angle(rational_theta)),
                "trigconst_to_angle3_const",
                _dedup_why((dep.statement,) + extra_why),
            )
    source_key = _canonical_angle_key(a.name, b.name, c.name)
    if source_key is not None:
        _propagate_trig_relation(
            dep.statement.dep_graph,
            pred_name=name,
            source_key=source_key,
            value=value,
            why=(dep.statement,),
        )


def bridge_from_angle3_relation_to_trig(dep: Dependency) -> None:
    a, b, c, d, e, f = dep.statement.args
    left_key = _canonical_angle_key(a.name, b.name, c.name)
    right_key = _canonical_angle_key(d.name, e.name, f.name)
    if left_key is None or right_key is None:
        return
    dep_graph = dep.statement.dep_graph
    for st in tuple(dep_graph.hyper_graph.keys()):
        pred_name = st.predicate.NAME
        if pred_name not in {"cosconst", "sinconst", "tanconst"}:
            continue
        x, y, z, value = st.args
        if _is_degenerate_trig_value(pred_name, value):
            continue
        source_key = _canonical_angle_key(x.name, y.name, z.name)
        if source_key is None:
            continue
        if source_key == left_key:
            alias_key = right_key
        elif source_key == right_key:
            alias_key = left_key
        else:
            continue
        alias_value = _trig_alias_value(
            pred_name,
            value,
            is_supp=(dep.statement.predicate.NAME == "angle3_supp"),
        )
        _add_bridge_with_why(
            dep_graph,
            (
                pred_name,
                alias_key[0],
                alias_key[1],
                alias_key[2],
                trig_value_to_token(alias_value),
            ),
            "angle3_relation_to_trig_alias",
            _dedup_why((dep.statement, st)),
        )


def bridge_from_angle3_relation(dep: Dependency) -> None:
    a, b, c, d, e, f = dep.statement.args
    is_supp = dep.statement.predicate.NAME == "angle3_supp"
    for relation, topo_stmt, triple in _topology_variants(a, b, c, dep.statement.dep_graph):
        predicate_name = "angle3_supp" if (is_supp ^ (relation == "opp")) else "angle3_eq"
        _add_bridge_with_why(
            dep.statement.dep_graph,
            (predicate_name, triple[0], triple[1], triple[2], d.name, e.name, f.name),
            "angle3_relation_topology_alias_left",
            (dep.statement, topo_stmt),
        )
    for relation, topo_stmt, triple in _topology_variants(d, e, f, dep.statement.dep_graph):
        predicate_name = "angle3_supp" if (is_supp ^ (relation == "opp")) else "angle3_eq"
        _add_bridge_with_why(
            dep.statement.dep_graph,
            (predicate_name, a.name, b.name, c.name, triple[0], triple[1], triple[2]),
            "angle3_relation_topology_alias_right",
            (dep.statement, topo_stmt),
        )
    bridge_from_angle3_relation_to_trig(dep)


def apply_predicate_bridges(dep: Dependency) -> None:
    name = dep.statement.predicate.NAME
    if name == "perp":
        bridge_from_perp(dep)
    elif name == "eqangle":
        bridge_from_eqangle(dep)
    elif name == "aconst":
        bridge_from_aconst(dep)
    elif name == "coll":
        bridge_from_coll(dep)
    elif name == "between":
        bridge_from_between(dep)
    elif name == "same_ray":
        bridge_from_same_ray(dep)
    elif name == "opp_ray":
        bridge_from_opp_ray(dep)
    elif name == "angle3_const":
        bridge_from_angle3_const(dep)
    elif name == "angle3_value":
        bridge_from_angle3_value(dep)
    elif name in {"cosconst", "sinconst", "tanconst"}:
        bridge_from_trig_const(dep)
    elif name in {"angle3_eq", "angle3_supp"}:
        bridge_from_angle3_relation(dep)
