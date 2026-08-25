from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Any, Iterable

from newclid.dependencies.symbols import Point
from newclid.predicates.predicate import Predicate
from newclid.statement import Statement

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.formulations.rule import Rule


SUPPORTED_GOALS = {
    "cong",
    "eqratio",
    "angle3_eq",
    "congruent",
    "contri",
    "contrir",
    "similar",
    "simtri",
    "simtrir",
}

SIDE_CONDITION_PREDICATES = {
    "ncoll",
    "sameclock",
    "sameside",
    "nsameside",
    "npara",
    "different",
}

TRIGGER_PREDICATES = {
    "cong",
    "eqratio",
    "angle3_eq",
    "eqangle",
    "perp",
    "para",
    "midp",
    "coll",
    "circle",
    "cyclic",
    "simtri",
    "simtrir",
    "similar",
    "contri",
    "contrir",
    "congruent",
}

TRIANGLE_RELATION_PREDICATES = {
    "congruent",
    "contri",
    "contrir",
    "similar",
    "simtri",
    "simtrir",
}


@dataclass(frozen=True)
class PremiseStatus:
    statement: Statement | None
    tokens: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class RouteCandidate:
    rule_name: str
    trigger_statements: tuple[Statement, ...]
    missing_statements: tuple[Statement, ...]
    strict_count: int
    side_condition_count: int

    @property
    def score(self) -> tuple[int, int, int, str]:
        return (
            len(self.trigger_statements),
            -len(self.missing_statements),
            self.strict_count + self.side_condition_count,
            self.rule_name,
        )


def analyze_prove_feedback(
    goal: Statement,
    rules: list["Rule"],
    dep_graph: "DependencyGraph",
    raw_debug: dict[str, Any] | None = None,
    *,
    max_routes: int = 3,
) -> dict[str, Any] | None:
    if goal.predicate.NAME not in SUPPORTED_GOALS:
        return None

    candidates = _candidate_routes(goal, rules, dep_graph)
    routes = [
        _route_to_payload(goal, route, dep_graph)
        for route in candidates[:max_routes]
    ]
    compute_status = _compute_status(goal, raw_debug or {})
    if not routes and not compute_status:
        return None
    return {
        "target": _statement_text(goal),
        "routes": routes,
        "compute_status": compute_status,
    }


def _candidate_routes(
    goal: Statement,
    rules: list["Rule"],
    dep_graph: "DependencyGraph",
) -> list[RouteCandidate]:
    point_names = _all_point_names(dep_graph)
    target_variants_by_pred = _target_variants_by_pred(goal)
    out: list[RouteCandidate] = []

    for rule in rules:
        for conclusion in rule.conclusions:
            if not conclusion:
                continue
            variants = target_variants_by_pred.get(conclusion[0])
            if not variants:
                continue
            for variant in variants:
                mapping = _unify_clause_with_args(conclusion, variant)
                if mapping is None:
                    continue
                out.extend(
                    _instantiate_route_candidates(
                        goal=goal,
                        rule=rule,
                        base_mapping=mapping,
                        point_names=point_names,
                        dep_graph=dep_graph,
                    )
                )

    dedup: dict[tuple[str, tuple[str, ...]], RouteCandidate] = {}
    for route in out:
        key = (route.rule_name, tuple(stmt.to_str() for stmt in route.trigger_statements))
        old = dedup.get(key)
        if old is None or route.score > old.score:
            dedup[key] = route
    routes = list(dedup.values())
    routes.sort(key=lambda item: item.score, reverse=True)
    return routes


def _instantiate_route_candidates(
    *,
    goal: Statement,
    rule: "Rule",
    base_mapping: dict[str, str],
    point_names: tuple[str, ...],
    dep_graph: "DependencyGraph",
) -> list[RouteCandidate]:
    unbound = [
        var
        for var in rule.variables()
        if var not in base_mapping and _is_rule_variable(var)
    ]
    if len(unbound) > 2:
        return []

    assignments: Iterable[tuple[str, ...]]
    assignments = product(point_names, repeat=len(unbound)) if unbound else [()]
    out: list[RouteCandidate] = []
    for values in assignments:
        mapping = dict(base_mapping)
        mapping.update(dict(zip(unbound, values)))
        premise_statuses = [
            _classify_premise(_translate_clause(premise, mapping), dep_graph)
            for premise in rule.premises
        ]
        if any(row.status in {"invalid", "unparsed"} for row in premise_statuses):
            continue

        triggers = tuple(
            row.statement
            for row in premise_statuses
            if row.statement is not None
            and row.status == "numeric_supported"
            and row.statement.predicate.NAME in TRIGGER_PREDICATES
            and row.statement.predicate.NAME not in SIDE_CONDITION_PREDICATES
        )
        if any(_is_unhelpful_trigger(stmt) for stmt in triggers):
            continue
        if not triggers:
            continue
        missing = tuple(
            row.statement
            for row in premise_statuses
            if row.statement is not None
            and row.status == "missing"
            and row.statement.predicate.NAME not in SIDE_CONDITION_PREDICATES
        )
        if len(triggers) > 2 or len(missing) > 1:
            continue

        out.append(
            RouteCandidate(
                rule_name=rule.descrption,
                trigger_statements=triggers,
                missing_statements=missing,
                strict_count=sum(1 for row in premise_statuses if row.status == "strict"),
                side_condition_count=sum(
                    1
                    for row in premise_statuses
                    if row.statement is not None
                    and row.statement.predicate.NAME in SIDE_CONDITION_PREDICATES
                    and row.status in {"strict", "numeric_supported"}
                ),
            )
        )
    return out


def _classify_premise(
    tokens: tuple[str, ...],
    dep_graph: "DependencyGraph",
) -> PremiseStatus:
    try:
        stmt = Statement.from_tokens(tokens, dep_graph)
    except Exception:
        return PremiseStatus(None, tokens, "unparsed")
    if stmt is None:
        return PremiseStatus(None, tokens, "unparsed")
    if stmt in dep_graph.hyper_graph:
        return PremiseStatus(stmt, tokens, "strict")
    try:
        if stmt.check(materialize=False):
            return PremiseStatus(stmt, tokens, "strict")
    except Exception:
        pass
    if _numeric_cache_supports(stmt, dep_graph):
        return PremiseStatus(stmt, tokens, "numeric_supported")
    try:
        if not stmt.check_numerical():
            return PremiseStatus(stmt, tokens, "invalid")
    except Exception:
        return PremiseStatus(stmt, tokens, "missing")
    if stmt.predicate.NAME in TRIGGER_PREDICATES | SIDE_CONDITION_PREDICATES:
        return PremiseStatus(stmt, tokens, "numeric_supported")
    return PremiseStatus(stmt, tokens, "missing")


def _numeric_cache_supports(stmt: Statement, dep_graph: "DependencyGraph") -> bool:
    name = stmt.predicate.NAME
    tokens = tuple(point.name if isinstance(point, Point) else str(point) for point in stmt.args)
    cache_map = {
        "eqangle": getattr(dep_graph, "numerical_checked_eqangle", []),
        "eqratio": getattr(dep_graph, "numerical_checked_eqratio", []),
        "midp": getattr(dep_graph, "numerical_checked_midp", []),
        "simtri": getattr(dep_graph, "numerical_checked_simtri", []),
        "simtrir": getattr(dep_graph, "numerical_checked_simtrir", []),
        "para": getattr(dep_graph, "numerical_checked_para", []),
        "perp": getattr(dep_graph, "numerical_checked_perp", []),
        "cong": getattr(dep_graph, "numerical_checked_cong", []),
        "angle3_eq": getattr(dep_graph, "numerical_checked_angle3_eq", []),
    }
    cache = cache_map.get(name)
    if cache is not None and _cache_contains_variant(cache, _numeric_cache_variants(name, tokens)):
        return True
    if name == "eqangle" and len(stmt.args) >= 8:
        if _numeric_supports_eqangle_via_angle3(stmt, dep_graph):
            return True
    if name == "angle3_eq" and len(stmt.args) >= 6:
        a, b, c, d, e, f = stmt.args[:6]
        try:
            return bool(dep_graph.numerically_supports_angle3_eq(a, b, c, d, e, f))
        except Exception:
            return False
    return False


def _cache_contains_variant(
    cache: Iterable[tuple[str, ...]],
    variants: Iterable[tuple[str, ...]],
) -> bool:
    cache_set = {tuple(row) for row in cache}
    return any(tuple(variant) in cache_set for variant in variants)


def _numeric_cache_variants(
    name: str,
    tokens: tuple[str, ...],
) -> tuple[tuple[str, ...], ...]:
    if name in {"cong", "para", "perp"} and len(tokens) >= 4:
        return _simple4_variants(tokens[:4])
    if name == "angle3_eq" and len(tokens) >= 6:
        return _angle3_eq_variants(tokens[:6])
    if name == "eqratio" and len(tokens) >= 8:
        return _eqratio_variants(tokens[:8])
    if name in {"simtri", "simtrir", "similar", "contri", "contrir", "congruent"} and len(tokens) >= 6:
        return _triangle_variants(tokens[:6])
    if name == "midp" and len(tokens) >= 3:
        m, a, b = tokens[:3]
        return ((m, a, b), (m, b, a))
    if name == "eqangle" and len(tokens) >= 8:
        return _eqangle_variants(tokens[:8])
    return (tokens,)


def _eqangle_variants(args: tuple[str, str, str, str, str, str, str, str]) -> tuple[tuple[str, ...], ...]:
    a, b, c, d, e, f, g, h = args
    left = (a, b, c, d)
    right = (e, f, g, h)
    variants = {
        left + right,
        right + left,
        (b, a, d, c) + right,
        left + (f, e, h, g),
        (b, a, d, c) + (f, e, h, g),
        (f, e, h, g) + left,
        right + (b, a, d, c),
        (f, e, h, g) + (b, a, d, c),
    }
    return tuple(sorted(variants))


def _numeric_supports_eqangle_via_angle3(
    stmt: Statement,
    dep_graph: "DependencyGraph",
) -> bool:
    args = tuple(point.name for point in stmt.args if isinstance(point, Point))
    if len(args) < 8:
        return False
    left = _segments_to_angle3((args[0], args[1]), (args[2], args[3]))
    right = _segments_to_angle3((args[4], args[5]), (args[6], args[7]))
    if left is None or right is None:
        return False
    try:
        return bool(dep_graph.numerically_supports_angle3_eq(*left, *right))
    except Exception:
        return False


def _segments_to_angle3(
    first: tuple[str, str],
    second: tuple[str, str],
) -> tuple[str, str, str] | None:
    a, b = first
    c, d = second
    if a == c:
        return (b, a, d)
    if a == d:
        return (b, a, c)
    if b == c:
        return (a, b, d)
    if b == d:
        return (a, b, c)
    return None


def _target_variants_by_pred(goal: Statement) -> dict[str, tuple[tuple[str, ...], ...]]:
    name = goal.predicate.NAME
    args = tuple(point.name for point in goal.args if isinstance(point, Point))
    if name == "cong" and len(args) >= 4:
        return {"cong": _simple4_variants(args[:4])}
    if name == "angle3_eq" and len(args) >= 6:
        return {
            "angle3_eq": _angle3_eq_variants(args[:6]),
            "eqangle": _angle3_eq_to_eqangle_variants(args[:6]),
        }
    if name == "eqratio" and len(args) >= 8:
        return {"eqratio": _eqratio_variants(args[:8])}
    if name in {"congruent", "contri", "contrir"} and len(args) >= 6:
        variants = _triangle_variants(args[:6])
        return {
            "congruent": variants,
            "contri": variants,
            "contrir": variants,
        }
    if name in {"similar", "simtri", "simtrir"} and len(args) >= 6:
        variants = _triangle_variants(args[:6])
        return {
            "similar": variants,
            "simtri": variants,
            "simtrir": variants,
        }
    return {name: (args,)}


def _simple4_variants(args: tuple[str, str, str, str]) -> tuple[tuple[str, ...], ...]:
    a, b, c, d = args
    variants = {
        (a, b, c, d),
        (b, a, c, d),
        (a, b, d, c),
        (b, a, d, c),
        (c, d, a, b),
        (d, c, a, b),
        (c, d, b, a),
        (d, c, b, a),
    }
    return tuple(sorted(variants))


def _angle3_eq_variants(args: tuple[str, str, str, str, str, str]) -> tuple[tuple[str, ...], ...]:
    a, b, c, d, e, f = args
    lefts = [(a, b, c), (c, b, a)]
    rights = [(d, e, f), (f, e, d)]
    variants = set()
    for left in lefts:
        for right in rights:
            variants.add(left + right)
            variants.add(right + left)
    return tuple(sorted(variants))


def _angle3_eq_to_eqangle_variants(
    args: tuple[str, str, str, str, str, str],
) -> tuple[tuple[str, ...], ...]:
    a, b, c, d, e, f = args
    lefts = _angle3_to_eqangle_side_pairs(a, b, c)
    rights = _angle3_to_eqangle_side_pairs(d, e, f)
    variants: set[tuple[str, ...]] = set()
    for left0, left1 in lefts:
        for right0, right1 in rights:
            variants.add(left0 + left1 + right0 + right1)
            variants.add(left1 + left0 + right1 + right0)
            variants.add(right0 + right1 + left0 + left1)
            variants.add(right1 + right0 + left1 + left0)
    return tuple(sorted(variants))


def _angle3_to_eqangle_side_pairs(
    a: str,
    b: str,
    c: str,
) -> tuple[tuple[tuple[str, str], tuple[str, str]], ...]:
    side0 = ((b, a), (a, b))
    side1 = ((b, c), (c, b))
    variants: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    for left in side0:
        for right in side1:
            variants.add((left, right))
            variants.add((right, left))
    return tuple(sorted(variants))


def _eqratio_variants(args: tuple[str, str, str, str, str, str, str, str]) -> tuple[tuple[str, ...], ...]:
    ab = [(args[0], args[1]), (args[1], args[0])]
    cd = [(args[2], args[3]), (args[3], args[2])]
    ef = [(args[4], args[5]), (args[5], args[4])]
    gh = [(args[6], args[7]), (args[7], args[6])]
    variants = set()
    for s1 in ab:
        for s2 in cd:
            for s3 in ef:
                for s4 in gh:
                    left = s1 + s2
                    right = s3 + s4
                    variants.add(left + right)
                    variants.add(right + left)
                    variants.add(s2 + s1 + s4 + s3)
                    variants.add(s4 + s3 + s2 + s1)
    return tuple(sorted(variants))


def _triangle_variants(args: tuple[str, str, str, str, str, str]) -> tuple[tuple[str, ...], ...]:
    a, b, c, p, q, r = args
    return ((a, b, c, p, q, r), (p, q, r, a, b, c))


def _unify_clause_with_args(
    clause: tuple[str, ...],
    args: tuple[str, ...],
) -> dict[str, str] | None:
    if len(clause) - 1 != len(args):
        return None
    mapping: dict[str, str] = {}
    for token, arg in zip(clause[1:], args):
        if _is_rule_variable(token):
            old = mapping.get(token)
            if old is not None and old != arg:
                return None
            mapping[token] = arg
        elif token != arg:
            return None
    return mapping


def _translate_clause(clause: tuple[str, ...], mapping: dict[str, str]) -> tuple[str, ...]:
    return tuple(mapping.get(token, token) for token in clause)


def _is_rule_variable(token: str) -> bool:
    return bool(token) and token[0].isalpha()


def _all_point_names(dep_graph: "DependencyGraph") -> tuple[str, ...]:
    return tuple(
        sorted(
            (point.name for point in dep_graph.symbols_graph.nodes_of_type(Point)),
            key=Predicate.custom_key,
        )
    )


def _is_unhelpful_trigger(stmt: Statement) -> bool:
    name = stmt.predicate.NAME
    args = tuple(point.name for point in stmt.args if isinstance(point, Point))
    if name in {"congruent", "contri", "contrir", "similar", "simtri", "simtrir"} and len(args) >= 6:
        return set(args[:3]) == set(args[3:6])
    if name == "cong" and len(args) >= 4:
        return {args[0], args[1]} == {args[2], args[3]}
    if name == "angle3_eq" and len(args) >= 6:
        return args[:3] == args[3:6] or (args[0], args[1], args[2]) == (
            args[5],
            args[4],
            args[3],
        )
    if name == "eqangle" and len(args) >= 8:
        return {args[0], args[1]} == {args[4], args[5]} and {args[2], args[3]} == {
            args[6],
            args[7],
        }
    return False


def _route_to_payload(
    goal: Statement,
    route: RouteCandidate,
    dep_graph: "DependencyGraph",
) -> dict[str, Any]:
    triggers = [_statement_text(stmt) for stmt in route.trigger_statements]
    missing = [_statement_text(stmt) for stmt in route.missing_statements]
    trigger_text = "、".join(triggers)
    goal_text = _statement_text(goal)
    rule_text = _rule_template_text(route.rule_name)
    summary = f"若能证明 {trigger_text}，则可使用「{rule_text}」得到 {goal_text}。"
    if missing:
        summary += f" 还需要补充：{'、'.join(missing)}。"
    missing_visible_segments = _route_missing_visible_triangle_edges(route, dep_graph)
    visibility_warnings = [
        f"{segment} 边当前在图上不可见，需要补充连接"
        for segment in missing_visible_segments
    ]
    if visibility_warnings:
        summary += f" 图形可见性提示：{'；'.join(visibility_warnings)}。"
    return {
        "rule": rule_text,
        "rule_id": _rule_id(route.rule_name),
        "summary": summary,
        "triggers": triggers,
        "missing": missing,
        "visibility_warnings": visibility_warnings,
        "missing_visible_segments": missing_visible_segments,
    }


def _route_missing_visible_triangle_edges(
    route: RouteCandidate,
    dep_graph: "DependencyGraph",
) -> list[str]:
    missing: list[str] = []
    seen: set[tuple[str, str]] = set()
    for stmt in route.trigger_statements + route.missing_statements:
        for a, b in _triangle_relation_edges(stmt):
            key = tuple(sorted((a.casefold(), b.casefold())))
            if key in seen:
                continue
            seen.add(key)
            if not dep_graph.has_visible_segment(a, b):
                missing.append(_seg_text(a, b))
    return missing


def _triangle_relation_edges(stmt: Statement) -> tuple[tuple[str, str], ...]:
    if stmt.predicate.NAME not in TRIANGLE_RELATION_PREDICATES:
        return tuple()
    args = tuple(point.name for point in stmt.args if isinstance(point, Point))
    if len(args) < 6:
        return tuple()
    a, b, c, d, e, f = args[:6]
    return ((a, b), (b, c), (c, a), (d, e), (e, f), (f, d))


def _rule_template_text(rule_name: str) -> str:
    rule_id = _rule_id(rule_name)
    templates = {
        "r02a": "平行线推出内错角相等",
        "r03": "共圆推出同弧圆周角相等",
        "r08": "直角三角形公共锐角关系",
        "r09": "角等关系传递/角和组合",
        "r11": "角平分线定理的逆用",
        "r13": "等腰三角形底角相等",
        "r13a": "等腰三角形底角相等",
        "r14": "等底角推出等腰",
        "r15": "切线弦定理",
        "r17": "圆心角与圆周角关系",
        "r21": "等腰梯形/圆内接梯形角关系",
        "r34": "AA 判定三角形相似",
        "r46": "内心角关系",
        "r53": "相似三角形推出对应边比例",
        "r53a": "相似三角形推出对应角相等",
        "r58": "同弦推出同弧角关系",
        "r59": "同弦推出反向同弧角关系",
        "r60": "SSS 判定三角形相似",
        "r62": "SAS 判定三角形相似",
        "r64": "SSS 判定三角形全等",
        "r66": "SAS 判定三角形全等",
        "r68": "相似且比例为 1 推出三角形全等",
        "r73": "全等三角形推出对应角相等",
        "r73a": "全等三角形推出对应角相等",
        "r74": "全等三角形推出对应边相等",
        "r75": "反向全等三角形推出对应角相等",
        "r75a": "反向全等三角形推出对应角相等",
    }
    return templates.get(rule_id, _strip_rule_id(rule_name))


def _rule_id(rule_name: str) -> str:
    return rule_name.split(maxsplit=1)[0] if rule_name else ""


def _strip_rule_id(rule_name: str) -> str:
    if not rule_name:
        return "相关定理"
    parts = rule_name.split(maxsplit=1)
    return parts[1] if len(parts) == 2 and parts[0].startswith("r") else rule_name


def _compute_status(goal: Statement, raw_debug: dict[str, Any]) -> list[dict[str, str]]:
    if goal.predicate.NAME != "cong":
        return []
    numeric_debug = _extract_compute_numeric_debug(raw_debug)
    if not isinstance(numeric_debug, dict):
        return []
    rows: list[dict[str, str]] = []
    for key in ("left", "right"):
        debug = numeric_debug.get(key)
        if not isinstance(debug, dict) or debug.get("goal_type") != "lcompute":
            continue
        segment = debug.get("target_segment") or []
        if len(segment) == 2:
            quantity = _seg_text(str(segment[0]), str(segment[1]))
        else:
            quantity = str(debug.get("target_variable") or debug.get("goal") or key)
        if debug.get("solved") and debug.get("answer") is not None:
            rows.append({"quantity": quantity, "status": "solved", "value": str(debug.get("answer"))})
        else:
            rows.append({"quantity": quantity, "status": "unsolved"})
    return rows


def _extract_compute_numeric_debug(raw_debug: dict[str, Any]) -> dict[str, Any] | None:
    compute_check = raw_debug.get("compute_check")
    if isinstance(compute_check, dict):
        nested = compute_check.get("numeric_debug")
        if isinstance(nested, dict):
            return nested
        compute_debug = compute_check.get("compute_debug")
        if isinstance(compute_debug, dict):
            return compute_debug
    nested = raw_debug.get("numeric_debug")
    return nested if isinstance(nested, dict) else None


def _statement_text(stmt: Statement) -> str:
    name = stmt.predicate.NAME
    args = tuple(point.name for point in stmt.args if isinstance(point, Point))
    if name == "cong" and len(args) >= 4:
        return f"{_seg_text(args[0], args[1])} = {_seg_text(args[2], args[3])}"
    if name == "perp" and len(args) >= 4:
        return f"{_seg_text(args[0], args[1])} ⟂ {_seg_text(args[2], args[3])}"
    if name == "para" and len(args) >= 4:
        return f"{_seg_text(args[0], args[1])} ∥ {_seg_text(args[2], args[3])}"
    if name == "angle3_eq" and len(args) >= 6:
        return f"{_angle_text(args[0], args[1], args[2])} = {_angle_text(args[3], args[4], args[5])}"
    if name == "eqratio" and len(args) >= 8:
        return f"{_seg_text(args[0], args[1])}:{_seg_text(args[2], args[3])} = {_seg_text(args[4], args[5])}:{_seg_text(args[6], args[7])}"
    if name == "eqangle" and len(args) >= 8:
        left_angle = _segments_to_angle_text((args[0], args[1]), (args[2], args[3]))
        right_angle = _segments_to_angle_text((args[4], args[5]), (args[6], args[7]))
        if left_angle is not None and right_angle is not None:
            return f"{left_angle} = {right_angle}"
        return f"∠({_seg_text(args[0], args[1])},{_seg_text(args[2], args[3])}) = ∠({_seg_text(args[4], args[5])},{_seg_text(args[6], args[7])})"
    if name == "midp" and len(args) >= 3:
        return f"{args[0].upper()} 是 {_seg_text(args[1], args[2])} 的中点"
    if name in {"coll", "ncoll"} and len(args) >= 3:
        label = "共线" if name == "coll" else "不共线"
        return f"{'、'.join(arg.upper() for arg in args)} {label}"
    if name == "cyclic" and len(args) >= 4:
        return f"{'、'.join(arg.upper() for arg in args)} 共圆"
    if name in {"contri", "contrir", "congruent"} and len(args) >= 6:
        return f"△{args[0].upper()}{args[1].upper()}{args[2].upper()} ≅ △{args[3].upper()}{args[4].upper()}{args[5].upper()}"
    if name in {"simtri", "simtrir", "similar"} and len(args) >= 6:
        return f"△{args[0].upper()}{args[1].upper()}{args[2].upper()} ∼ △{args[3].upper()}{args[4].upper()}{args[5].upper()}"
    if name == "circle" and len(args) >= 3:
        return f"{args[1].upper()}、{args[2].upper()} 等点在以 {args[0].upper()} 为圆心的圆上"
    return stmt.to_str()


def _seg_text(a: str, b: str) -> str:
    return f"{a.upper()}{b.upper()}"


def _angle_text(a: str, b: str, c: str) -> str:
    return f"∠{a.upper()}{b.upper()}{c.upper()}"


def _segments_to_angle_text(
    first: tuple[str, str],
    second: tuple[str, str],
) -> str | None:
    angle = _segments_to_angle3(first, second)
    if angle is None:
        return None
    return _angle_text(*angle)
