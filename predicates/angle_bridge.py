from __future__ import annotations

import json
import os
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Optional

from numpy import pi

from newclid.algebraic_reasoning.algebraic_manipulator import config as ar_config
from newclid.dependencies.dependency import Dependency
from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.numerical.ordinary_angles import ordinary_angle
from newclid.predicates.predicate import Predicate
from newclid.symbolic_fallback import fallback_correctness_policy_enabled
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
        _trace_bridge_event("angle_bridge_parse_failed", dep_graph, tokens, "angle3_const_to_perp_metric_verified")
        return
    try:
        numerical_ok = stmt.check_numerical()
    except Exception as exc:
        _trace_bridge_event(
            "angle_bridge_add_failed",
            dep_graph,
            tokens,
            "angle3_const_to_perp_metric_verified",
            statement=stmt.to_str(),
            error=str(exc),
        )
        return
    if not numerical_ok:
        _trace_bridge_event(
            "angle_bridge_add_failed",
            dep_graph,
            tokens,
            "angle3_const_to_perp_metric_verified",
            statement=stmt.to_str(),
            numerical_ok=False,
            reason="perp_numerical_check_failed",
            **_bridge_numeric_payload(stmt),
        )
        return
    _add_bridge(dep, tokens, "angle3_const_to_perp")
    inserted_dep = dep_graph.hyper_graph.get(stmt)
    marked = dep_graph.mark_metric_verified_perp(inserted_dep.statement if inserted_dep else stmt)
    _trace_bridge_event(
        "angle_bridge_metric_verified_perp_marked",
        dep_graph,
        tokens,
        "angle3_const_to_perp_metric_verified",
        statement=stmt.to_str(),
        marked=marked,
        **_bridge_numeric_payload(stmt),
    )


def _point_payload(point: Point) -> dict[str, object]:
    num = getattr(point, "num", None)
    return {
        "name": point.name,
        "num": {
            "x": getattr(num, "x", None),
            "y": getattr(num, "y", None),
        },
    }


def _bridge_numeric_payload(stmt) -> dict[str, object]:
    payload: dict[str, object] = {}
    name = stmt.predicate.NAME
    args = stmt.args
    if name in {"perp", "cosconst", "sinconst", "tanconst"}:
        points = [arg for arg in args[:4] if isinstance(arg, Point)]
        payload["points"] = [_point_payload(point) for point in points]
    if name == "perp" and len(args) >= 4:
        a, b, c, d = args[:4]
        if all(isinstance(p, Point) for p in (a, b, c, d)):
            import numpy as np

            v0 = a.num - b.num
            v1 = c.num - d.num
            n0 = np.hypot(v0.x, v0.y)
            n1 = np.hypot(v1.x, v1.y)
            raw_angle = (np.arctan2(v1.y, v1.x) - np.arctan2(v0.y, v0.x)) % pi
            normalized_angle = 0.0 if close_enough(raw_angle, pi) else raw_angle
            payload.update(
                {
                    "perp_angle_rad": float(normalized_angle),
                    "perp_angle_deg": float(normalized_angle * 180.0 / pi),
                    "perp_delta_from_90_deg": float(abs(normalized_angle - pi / 2) * 180.0 / pi),
                    "line_norms": [float(n0), float(n1)],
                }
            )
    if name in {"cosconst", "sinconst", "tanconst"} and len(args) >= 4:
        a, b, c, value = args[:4]
        if all(isinstance(p, Point) for p in (a, b, c)):
            ang = ordinary_angle(a.num, b.num, c.num)
            payload.update(
                {
                    "ordinary_angle_rad": None if ang is None else float(ang),
                    "ordinary_angle_deg": None if ang is None else float(ang * 180.0 / pi),
                    "target_value": str(value),
                }
            )
    return payload


def _trace_bridge_event(event: str, dep_graph, tokens: tuple[str, ...], suffix: str, **payload) -> None:
    trace_out = os.environ.get("GENESISGEO_ANGLE_BRIDGE_TRACE_OUT")
    if not trace_out:
        return
    record = {
        "event": event,
        "suffix": suffix,
        "tokens": list(tokens),
        "graph_size": len(getattr(dep_graph, "hyper_graph", {})),
    }
    record.update(payload)
    try:
        path = Path(trace_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:
        return


def _add_bridge_with_why(dep_graph, tokens: tuple[str, ...], suffix: str, why: tuple) -> None:
    from newclid.statement import Statement

    stmt = Statement.from_tokens(tokens, dep_graph)
    if stmt is None:
        _trace_bridge_event("angle_bridge_parse_failed", dep_graph, tokens, suffix)
        return
    if not why:
        _trace_bridge_event(
            "angle_bridge_missing_why",
            dep_graph,
            tokens,
            suffix,
            statement=stmt.to_str(),
        )
        return
    dep = Dependency.mk(stmt, f"Angle3Bridge[{suffix}]", why)
    if stmt not in dep_graph.hyper_graph:
        numerical_ok = stmt.check_numerical()
        _trace_bridge_event(
            "angle_bridge_attempt",
            dep_graph,
            tokens,
            suffix,
            statement=stmt.to_str(),
            numerical_ok=numerical_ok,
            why=[w.to_str() for w in why],
            **_bridge_numeric_payload(stmt),
        )
        try:
            dep.add()
        except Exception as exc:
            _trace_bridge_event(
                "angle_bridge_add_failed",
                dep_graph,
                tokens,
                suffix,
                statement=stmt.to_str(),
                numerical_ok=numerical_ok,
                error=str(exc),
                why=[w.to_str() for w in why],
                **_bridge_numeric_payload(stmt),
            )
            return
        _trace_bridge_event(
            "angle_bridge_added",
            dep_graph,
            tokens,
            suffix,
            statement=stmt.to_str(),
            why=[w.to_str() for w in why],
        )


def _ensure_numeric_stmt(dep_graph, tokens: tuple[str, ...]):
    from newclid.dependencies.dependency import DIAGRAM_TOPOLOGY, NUMERICAL_CHECK
    from newclid.statement import Statement
    from newclid.symbolic_fallback import trusted_coordinate_topology_statement

    stmt = Statement.from_tokens(tokens, dep_graph)
    if stmt is None or not stmt.check_numerical():
        return None
    if stmt not in dep_graph.hyper_graph:
        try:
            reason = (
                DIAGRAM_TOPOLOGY
                if trusted_coordinate_topology_statement(stmt)
                else NUMERICAL_CHECK
            )
            Dependency.mk(stmt, reason, tuple()).add()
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


def _topology_variants(
    a: Point,
    b: Point,
    c: Point,
    dep_graph,
    *,
    allow_numeric: bool = True,
):
    if allow_numeric and not _allow_numeric_topology():
        return []
    variants: list[tuple[str, object, tuple[str, str, str]]] = []

    def topology_stmt(tokens: tuple[str, ...]):
        if allow_numeric:
            return _ensure_numeric_stmt(dep_graph, tokens)
        from newclid.statement import Statement

        stmt = Statement.from_tokens(tokens, dep_graph)
        if stmt is None or stmt not in dep_graph.hyper_graph:
            return None
        return stmt

    for t in _other_points(dep_graph, {a.name, b.name, c.name}, visible_from=b):
        same_right = topology_stmt(("same_ray", c.name, b.name, t.name))
        if same_right is not None:
            variants.append(("same", same_right, (a.name, b.name, t.name)))
        opp_right = topology_stmt(("opp_ray", c.name, b.name, t.name))
        if opp_right is not None:
            variants.append(("opp", opp_right, (a.name, b.name, t.name)))
        same_left = topology_stmt(("same_ray", a.name, b.name, t.name))
        if same_left is not None:
            variants.append(("same", same_left, (t.name, b.name, c.name)))
        opp_left = topology_stmt(("opp_ray", a.name, b.name, t.name))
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
    """Compatibility adapter for the data-generation angle feedback path."""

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
    # Do not immediately reverse an angle3 relation through eqangle. The
    # intermediate relation is unoriented, so resolving it again can flip a
    # valid equality into a supplementary-angle fact.
    if (
        dep.reason == "Angle3Bridge[angle3_relation_to_eqangle]"
        and any(
            getattr(statement.predicate, "NAME", "") in {"angle3_eq", "angle3_supp"}
            for statement in dep.why
        )
    ):
        _trace_bridge_event(
            "angle_bridge_skip_roundtrip",
            dep.statement.dep_graph,
            tuple(str(arg) for arg in dep.statement.args),
            "eqangle_to_angle3_relation",
            statement=dep.statement.to_str(),
            reason="angle3_relation_to_eqangle_roundtrip",
            why=[statement.to_str() for statement in dep.why],
        )
        return

    a, b, c, d, e, f, g, h = dep.statement.args
    left = resolve_line_pair_to_angle3(dep.statement.dep_graph, a, b, c, d)
    right = resolve_line_pair_to_angle3(dep.statement.dep_graph, e, f, g, h)
    if left is None or right is None:
        return
    (l1, lv, l2), left_parity, left_why = left
    (r1, rv, r2), right_parity, right_why = right
    parity_predicate_name = "angle3_eq" if (left_parity ^ right_parity) == 0 else "angle3_supp"
    predicate_name = parity_predicate_name
    classification = "parity"
    left_angle = None
    right_angle = None
    classification_error = None

    # eqangle is a relation between unoriented support lines. When numeric
    # coordinates are available, classify the actual three-point angles; the
    # endpoint parity is only a fallback hint and must not override a reliable
    # numeric classification.
    try:
        left_angle = ordinary_angle(l1.num, lv.num, l2.num)
        right_angle = ordinary_angle(r1.num, rv.num, r2.num)
    except Exception as exc:
        classification_error = str(exc)

    if left_angle is not None and right_angle is not None:
        if close_enough(left_angle, right_angle):
            predicate_name = "angle3_eq"
            classification = "numeric_equal"
        elif close_enough(left_angle + right_angle, pi):
            predicate_name = "angle3_supp"
            classification = "numeric_supplementary"
        else:
            classification = "numeric_inconclusive"
    else:
        classification = "numeric_unavailable"

    _trace_bridge_event(
        "angle_bridge_classification",
        dep.statement.dep_graph,
        tuple(str(arg) for arg in dep.statement.args),
        "eqangle_to_angle3_relation",
        statement=dep.statement.to_str(),
        resolved_left=f"{l1.name} {lv.name} {l2.name}",
        resolved_right=f"{r1.name} {rv.name} {r2.name}",
        left_parity=left_parity,
        right_parity=right_parity,
        parity_predicate=parity_predicate_name,
        predicate=predicate_name,
        classification=classification,
        left_angle_rad=left_angle,
        right_angle_rad=right_angle,
        error=classification_error,
    )

    # Without a reliable numeric orientation, do not materialize a guessed
    # equality/supplement relation from unoriented support lines.
    if classification in {"numeric_inconclusive", "numeric_unavailable"}:
        return

    _add_bridge_with_why(
        dep.statement.dep_graph,
        (predicate_name, l1.name, lv.name, l2.name, r1.name, rv.name, r2.name),
        "eqangle_to_angle3_relation",
        _dedup_why((dep.statement,) + left_why + right_why),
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
    # Do not lower an ordinary three-point angle into ``aconst``.  ``aconst``
    # represents an oriented support-line angle modulo pi, so the round trip
    # aconst -> angle3_const can manufacture a supplementary angle and poison
    # the exact angle system.  Line-angle consumers should use explicit
    # aconst premises or their dedicated line relations instead.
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
    fallback_correctness = fallback_correctness_policy_enabled(
        dep.statement.dep_graph
    )
    # A three-point angle equality is an ordinary (unoriented) angle fact.
    # It does not determine one globally valid ordered-line ``eqangle``:
    # direct and reflected uses require different line-pair orderings.  Keep
    # angle3 facts in the angle layer; triangle matchers consume them directly
    # and generic eqangle rules only use strict eqangle facts/line aliases.
    # A computed angle constant is already a terminal symbolic result. Expanding
    # it through every numerically plausible ray eagerly materializes topology
    # facts and can recursively trigger hundreds of angle aliases. Reuse only
    # topology facts that are already justified; missing topology remains
    # available through the matcher/closure lazy topology paths.
    for relation, topo_stmt, triple in _topology_variants(
        a,
        b,
        c,
        dep.statement.dep_graph,
        allow_numeric=not fallback_correctness,
    ):
        predicate_name = "angle3_supp" if (is_supp ^ (relation == "opp")) else "angle3_eq"
        # Replacing a ray can turn a relation into ``∠XYZ = ∠XYZ``.  That is
        # only an identity, not a new DDAR fact, and must never become a
        # teaching edge (GeoAux_318 previously rendered this as ADO = ADO).
        if _canonical_angle_key(*triple) == _canonical_angle_key(d.name, e.name, f.name):
            continue
        _add_bridge_with_why(
            dep.statement.dep_graph,
            (predicate_name, triple[0], triple[1], triple[2], d.name, e.name, f.name),
            "angle3_relation_topology_alias_left",
            (dep.statement, topo_stmt),
        )
    for relation, topo_stmt, triple in _topology_variants(d, e, f, dep.statement.dep_graph):
        predicate_name = "angle3_supp" if (is_supp ^ (relation == "opp")) else "angle3_eq"
        if _canonical_angle_key(a.name, b.name, c.name) == _canonical_angle_key(*triple):
            continue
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
