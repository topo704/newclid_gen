from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import json
import os
from pathlib import Path
import time
from typing import Any, Optional

from numpy import pi

from newclid.algebraic_reasoning.affine_system import AffineEquationSystem
from newclid.algebraic_reasoning.equation_record import EquationRecord, equation_fingerprint
from newclid.algebraic_reasoning.formula_symbols import (
    area_symbol,
    length_symbol,
    ordered_seg_key,
    trig_symbol,
)
from newclid.algebraic_reasoning.feedback_simplifier import (
    collect_target_local_relations as collect_feedback_target_local_relations,
)
from newclid.algebraic_reasoning.message_passing import (
    LengthMessagePassingCoordinator,
    RatioMessagePassingCoordinator,
    classify_length_equation_kind,
)
from newclid.algebraic_reasoning.closures.angle_closure import (
    AngleClosureContext,
    run_angle_closure,
)
from newclid.dependencies.dependency import (
    Dependency,
    IN_PREMISES,
    NUMERIC_COMPUTE,
    NUMERICAL_CHECK,
)
from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.numerical.ordinary_angles import ordinary_angle
from newclid.predicates.constant_area import numeric_area_for_shape
from newclid.predicates.constant_perimeter import numeric_perimeter_for_shape
from newclid.predicates.line_relation_alias import (
    find_parallel_base_height_witnesses,
    find_strict_line_relation_equivalent,
    find_triangle_height_witnesses,
    iter_strict_line_relation_candidates,
)
from newclid.predicates.predicate import Predicate
from newclid.predicates.trig_constants import maybe_rational, trig_expr, trig_value_to_token
from newclid.statement import Statement
from newclid.tools import (
    fraction_to_angle,
    fraction_to_ordinary_angle,
    fraction_to_len,
    get_quotient,
    length_expr_to_sympy,
    str_to_fraction,
)

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def _seg_key(a: Point, b: Point) -> tuple[str, str]:
    return ordered_seg_key(a, b)


def _line_key(a: Point, b: Point) -> tuple[str, str]:
    return tuple(sorted((a.name, b.name)))


def _shared_vertex_on_two_lines(
    a: Point,
    b: Point,
    c: Point,
    d: Point,
) -> tuple[Point, Point, Point] | None:
    if a.name == c.name:
        return b, a, d
    if a.name == d.name:
        return b, a, c
    if b.name == c.name:
        return a, b, d
    if b.name == d.name:
        return a, b, c
    return None


def _length_system_symbol(seg: tuple[str, str]):
    if sp is None:
        raise RuntimeError("sympy is required for length affine support")
    return length_symbol(seg[0], seg[1])


def _name_key(name: str):
    return Predicate.custom_key(name)


def _collinear_between(a: Point, m: Point, b: Point) -> bool:
    am = m.num - a.num
    bm = m.num - b.num
    # m is between a and b iff vectors to endpoints have opposite directions.
    return am.dot(bm) < 0 or close_enough(am.dot(bm), 0.0)


def _frac_token(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def _length_token(v: Any) -> str:
    return fraction_to_len(v)


def _length_expr(v: Any) -> Any:
    if sp is None:
        return v
    return length_expr_to_sympy(v)


def _angle_expr_token(v: Any) -> str:
    return fraction_to_len(v)


def _angle_expr_from_answer_token(value: Any) -> Any | None:
    if value is None:
        return None
    text = str(value)
    try:
        return sp.Rational(str_to_fraction(text).numerator, str_to_fraction(text).denominator) if sp is not None else str_to_fraction(text)
    except Exception:
        if sp is None:
            return None
        try:
            return length_expr_to_sympy(text)
        except Exception:
            return None


def _angle_degree_display(value: Any) -> str | None:
    if sp is None:
        return None
    try:
        return f"{float(sp.N(length_expr_to_sympy(value) * 180)):.2f}\N{DEGREE SIGN}"
    except Exception:
        return None


def _is_boolean_relation(expr: Any) -> bool:
    if sp is None:
        return isinstance(expr, bool)
    return expr in (True, False, sp.true, sp.false)


def _segment_label_from_internal_name(name: str) -> str | None:
    if name.startswith("LEN__"):
        parts = name.split("__")
        if len(parts) == 3 and parts[1] and parts[2]:
            return f"{parts[1]}{parts[2]}".upper()
    if name.startswith("L_"):
        parts = name.split("_")
        if len(parts) == 3 and parts[1] and parts[2]:
            return f"{parts[1]}{parts[2]}".upper()
    return None


def _format_length_expr_for_feedback(expr: Any) -> str:
    if sp is None:
        return str(expr)
    try:
        replacements = {
            sym: sp.Symbol(label)
            for sym in getattr(expr, "free_symbols", set())
            if (label := _segment_label_from_internal_name(getattr(sym, "name", "")))
        }
        pretty = expr.xreplace(replacements) if replacements else expr
        return sp.sstr(pretty)
    except Exception:
        return str(expr)


def _format_length_equation_for_feedback(eq: Any) -> str:
    if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    return (
        f"{_format_length_expr_for_feedback(eq.lhs)}"
        f" = {_format_length_expr_for_feedback(eq.rhs)}"
    )


def _format_area_expr_for_feedback(
    expr: Any,
    *,
    symbol_labels: dict[str, str] | None = None,
) -> str:
    if sp is None:
        return str(expr)
    try:
        replacements = {
            sym: sp.Symbol(label)
            for sym in getattr(expr, "free_symbols", set())
            if (label := (symbol_labels or {}).get(getattr(sym, "name", "")))
        }
        pretty = expr.xreplace(replacements) if replacements else expr
        return sp.sstr(pretty)
    except Exception:
        return str(expr)


def _format_area_equation_for_feedback(
    eq: Any,
    *,
    symbol_labels: dict[str, str] | None = None,
) -> str:
    if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return _format_area_expr_for_feedback(eq, symbol_labels=symbol_labels)
    return (
        f"{_format_area_expr_for_feedback(eq.lhs, symbol_labels=symbol_labels)}"
        f" = {_format_area_expr_for_feedback(eq.rhs, symbol_labels=symbol_labels)}"
    )


def _area_label_from_internal_name(name: str) -> str | None:
    if name.startswith("AREA3__"):
        parts = name.split("__")
        if len(parts) == 4 and all(parts[1:]):
            return f"S(triangle {''.join(parts[1:]).upper()})"
    return None


def _solve_feedback_expr_for_symbol(eq: Any, *, symbol: Any) -> Any | None:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None
    try:
        solved = sp.solve(eq, symbol, dict=False)
    except Exception:
        return None
    if isinstance(solved, list) and len(solved) == 1:
        try:
            return _feedback_normalize_expr(solved[0])
        except Exception:
            return solved[0]
    return None


def _feedback_symbol_label_default(sym: Any) -> str:
    return str(sym)


def _feedback_value_text_default(expr: Any) -> str:
    return str(expr)


def _format_generic_relation_equation(
    eq: Any,
    *,
    target_symbols: set[Any],
    expr_formatter,
) -> str:
    if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    if sp is None:
        return f"{expr_formatter(eq.lhs)} = {expr_formatter(eq.rhs)}"

    free_symbols = sorted(getattr(eq, "free_symbols", set()), key=lambda s: s.name)
    if not free_symbols:
        return f"{expr_formatter(eq.lhs)} = {expr_formatter(eq.rhs)}"

    target_hits = [sym for sym in free_symbols if sym in target_symbols]
    non_targets = [sym for sym in free_symbols if sym not in target_symbols]
    if len(target_hits) == 1 and non_targets:
        candidate_order = non_targets + target_hits
    else:
        candidate_order = target_hits + non_targets

    best: tuple[tuple[int, int, int, int, int], str] | None = None
    for symbol in candidate_order:
        solved = _solve_feedback_expr_for_symbol(eq, symbol=symbol)
        if solved is None:
            continue
        solved_symbols = set(getattr(solved, "free_symbols", set()))
        if symbol in solved_symbols:
            continue
        display = f"{expr_formatter(symbol)} = {expr_formatter(solved)}"
        score = (
            len(solved_symbols - target_symbols),
            len(solved_symbols),
            _feedback_expr_operator_count(solved),
            _feedback_expr_tree_depth(solved),
            len(display),
        )
        if best is None or score < best[0]:
            best = (score, display)
    if best is not None:
        return best[1]
    return f"{expr_formatter(eq.lhs)} = {expr_formatter(eq.rhs)}"


def _extract_direct_known_values(
    *,
    equations: list[Any],
    symbols: set[Any],
    symbol_formatter,
    value_formatter,
) -> list[str]:
    if sp is None:
        return []
    known: list[str] = []
    seen: set[str] = set()
    for symbol in sorted(symbols, key=lambda item: getattr(item, "name", str(item))):
        for eq in equations:
            if symbol not in getattr(eq, "free_symbols", set()):
                continue
            solved = _solve_feedback_expr_for_symbol(eq, symbol=symbol)
            if solved is None:
                continue
            solved = _feedback_normalize_expr(solved)
            if getattr(solved, "free_symbols", set()):
                continue
            text = f"{symbol_formatter(symbol)} = {value_formatter(solved)}"
            if text not in seen:
                seen.add(text)
                known.append(text)
            break
    return known


def _relation_context_rank(
    relation: dict[str, Any],
    *,
    target_symbols: set[Any],
) -> tuple[int, int, int, int, int]:
    symbols = set(relation.get("_symbols") or [])
    target_count = len(symbols & target_symbols)
    bridge_count = len(symbols - target_symbols)
    if target_count >= 2:
        tier = 0
    elif target_count >= 1 and bridge_count >= 1:
        tier = 1
    elif target_count >= 1:
        tier = 2
    else:
        tier = 3
    eq_obj = relation.get("_equation_obj")
    if sp is None or eq_obj is None or not hasattr(eq_obj, "lhs") or not hasattr(eq_obj, "rhs"):
        return (tier, -target_count, len(symbols), 99, len(relation.get("equation") or ""))
    op_count = _feedback_expr_operator_count(eq_obj.lhs) + _feedback_expr_operator_count(eq_obj.rhs)
    return (
        tier,
        -target_count,
        len(symbols),
        op_count,
        len(relation.get("equation") or ""),
    )


def _collect_relation_context(
    *,
    equations: list[Any],
    equation_metadata: list[dict[str, Any]],
    target_symbols: list[Any],
    max_relations: int = 3,
    equation_formatter=None,
    symbol_formatter=None,
    value_formatter=None,
) -> dict[str, Any]:
    symbol_formatter = symbol_formatter or _feedback_symbol_label_default
    value_formatter = value_formatter or _feedback_value_text_default
    target_symbol_set = set(target_symbols)
    if not target_symbol_set:
        return {
            "related_relations": [],
            "known_values": [],
            "unconnected_terms": [],
        }

    rows: list[dict[str, Any]] = []
    for eq, meta in zip(equations, equation_metadata):
        if _length_equation_is_trivial(eq):
            continue
        symbols = set(getattr(eq, "free_symbols", set()))
        rows.append(
            {
                "_equation_obj": eq,
                "_symbols": symbols,
                "_meta": meta,
            }
        )

    connected_row_indices: set[int] = set()
    touched_targets: set[Any] = set()
    frontier = set(target_symbol_set)
    seen_symbols = set(target_symbol_set)
    while frontier:
        next_frontier: set[Any] = set()
        for idx, row in enumerate(rows):
            if idx in connected_row_indices:
                continue
            symbols = set(row.get("_symbols") or [])
            if not symbols or not (symbols & frontier):
                continue
            connected_row_indices.add(idx)
            touched_targets.update(symbols & target_symbol_set)
            for sym in symbols:
                if sym not in seen_symbols:
                    seen_symbols.add(sym)
                    next_frontier.add(sym)
        frontier = next_frontier

    merged: dict[str, dict[str, Any]] = {}
    connected_equations: list[Any] = []
    for idx in sorted(connected_row_indices):
        row = rows[idx]
        eq = row["_equation_obj"]
        meta = row["_meta"]
        connected_equations.append(eq)
        display = (
            equation_formatter(eq, target_symbol_set)
            if equation_formatter is not None
            else str(eq)
        )
        key = (
            meta.get("equation_fingerprint")
            or meta.get("canonical_key")
            or display
        )
        out_row = merged.setdefault(
            str(key),
            {
                "equation": display,
                "source_rule": None,
                "rule_names": [],
                "source_predicates": [],
                "_equation_obj": eq,
                "_symbols": set(row.get("_symbols") or []),
            },
        )
        rule_names = list(meta.get("rule_names") or [])
        if not rule_names and meta.get("rule_name"):
            rule_names = [meta.get("rule_name")]
        if out_row.get("source_rule") is None and rule_names:
            out_row["source_rule"] = rule_names[0]
        for rule_name in rule_names:
            if rule_name and rule_name not in out_row["rule_names"]:
                out_row["rule_names"].append(rule_name)
        for predicate_name in meta.get("source_predicates") or []:
            if predicate_name and predicate_name not in out_row["source_predicates"]:
                out_row["source_predicates"].append(predicate_name)

    display_merged: dict[str, dict[str, Any]] = {}
    for relation in merged.values():
        display_key = str(relation.get("equation") or "").strip()
        if not display_key:
            display_key = str(
                getattr(relation.get("_equation_obj"), "free_symbols", set())
            )
        kept = display_merged.setdefault(display_key, relation)
        if kept is relation:
            continue
        if kept.get("source_rule") is None and relation.get("source_rule") is not None:
            kept["source_rule"] = relation.get("source_rule")
        for rule_name in relation.get("rule_names") or []:
            if rule_name and rule_name not in kept["rule_names"]:
                kept["rule_names"].append(rule_name)
        for predicate_name in relation.get("source_predicates") or []:
            if predicate_name and predicate_name not in kept["source_predicates"]:
                kept["source_predicates"].append(predicate_name)
        kept["_symbols"] = set(kept.get("_symbols") or set()) | set(
            relation.get("_symbols") or set()
        )

    related_relations = sorted(
        display_merged.values(),
        key=lambda item: _relation_context_rank(
            item,
            target_symbols=target_symbol_set,
        ),
    )[:max_relations]
    known_values = _extract_direct_known_values(
        equations=connected_equations,
        symbols=seen_symbols,
        symbol_formatter=symbol_formatter,
        value_formatter=value_formatter,
    )
    unconnected_terms = [
        symbol_formatter(sym)
        for sym in sorted(target_symbol_set - touched_targets, key=lambda item: getattr(item, "name", str(item)))
    ]
    for relation in related_relations:
        relation.pop("_equation_obj", None)
        relation.pop("_symbols", None)
    return {
        "related_relations": related_relations,
        "known_values": known_values,
        "unconnected_terms": unconnected_terms,
    }


def _solve_target_length_expr(eq: Any, *, target_var: Any) -> Any | None:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None
    try:
        solved = sp.solve(eq, target_var, dict=False)
    except Exception:
        return None
    if isinstance(solved, list) and len(solved) == 1:
        try:
            return sp.simplify(solved[0])
        except Exception:
            return solved[0]
    return None


def _select_principal_length_feedback_solution(
    eq: Any, solutions: list[Any], *, target_var: Any
) -> Any | None:
    if sp is None or not solutions:
        return None
    normalized: list[Any] = []
    for solution in solutions:
        try:
            solution = _feedback_normalize_expr(solution)
        except Exception:
            continue
        if target_var in getattr(solution, "free_symbols", set()):
            continue
        normalized.append(solution)
    if len(normalized) != 2:
        return None
    left, right = normalized
    try:
        if _feedback_normalize_expr(left + right) != 0:
            return None
    except Exception:
        return None
    if _is_symbolic_zero_branch_solution(
        eq,
        target_var=target_var,
        solved_expr=left,
    ) or _is_symbolic_zero_branch_solution(
        eq,
        target_var=target_var,
        solved_expr=right,
    ):
        return None

    def _solution_sign_rank(expr: Any) -> tuple[int, str]:
        try:
            coeff, _ = expr.as_coeff_Mul()
        except Exception:
            coeff = None
        if getattr(coeff, "is_negative", False):
            return (1, sp.srepr(expr))
        if getattr(coeff, "is_nonnegative", False) or coeff == 1:
            return (0, sp.srepr(expr))
        return (0 if not str(expr).startswith("-") else 1, sp.srepr(expr))

    preferred = min(normalized, key=_solution_sign_rank)
    return _feedback_normalize_expr(preferred)


def _extract_simple_length_root_for_feedback(expr: Any) -> Any | None:
    if sp is None:
        return None
    expr = _feedback_normalize_expr(expr)
    if expr == 0:
        return sp.Integer(0)
    try:
        coeff, factors = expr.as_coeff_mul()
    except Exception:
        return None
    if not getattr(coeff, "is_number", False):
        return None
    if getattr(coeff, "is_negative", False):
        return None
    root = sp.sqrt(coeff)
    for factor in factors:
        base = factor
        exp = 1
        if getattr(factor, "is_Pow", False):
            factor_exp = getattr(factor, "exp", None)
            if not getattr(factor_exp, "is_Integer", False):
                return None
            exp = int(factor_exp)
            base = factor.base
        if not getattr(base, "is_Symbol", False):
            return None
        if exp < 0 or exp % 2 != 0:
            return None
        if exp:
            root *= base ** (exp // 2)
    return _feedback_normalize_expr(root)


def _normalize_length_expr_for_feedback(expr: Any) -> Any:
    if sp is None:
        return expr
    expr = _feedback_normalize_expr(expr)

    def _replace_length_sqrt(node: Any) -> Any:
        if not getattr(node, "is_Pow", False):
            return node
        if getattr(node, "exp", None) != sp.Rational(1, 2):
            return node
        root = _extract_simple_length_root_for_feedback(node.base)
        return node if root is None else root

    try:
        expr = expr.replace(
            lambda node: getattr(node, "is_Pow", False)
            and getattr(node, "exp", None) == sp.Rational(1, 2),
            _replace_length_sqrt,
        )
    except Exception:
        return expr
    return _feedback_normalize_expr(expr)


def _solve_target_length_expr_for_feedback(eq: Any, *, target_var: Any) -> Any | None:
    solved = _solve_target_length_expr(eq, target_var=target_var)
    if solved is not None and not _is_symbolic_zero_branch_solution(
        eq,
        target_var=target_var,
        solved_expr=solved,
    ):
        return _normalize_length_expr_for_feedback(solved)
    if sp is not None and hasattr(eq, "lhs") and hasattr(eq, "rhs"):
        try:
            all_solutions = sp.solve(eq, target_var, dict=False)
        except Exception:
            all_solutions = None
        if isinstance(all_solutions, list):
            principal = _select_principal_length_feedback_solution(
                eq,
                all_solutions,
                target_var=target_var,
            )
            if principal is not None:
                return _normalize_length_expr_for_feedback(principal)
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None
    try:
        delta = _feedback_normalize_expr(eq.lhs - eq.rhs)
        poly = sp.Poly(sp.expand(delta), target_var)
    except Exception:
        return None
    if poly.total_degree() != 2:
        return None
    try:
        quadratic_coeff = _feedback_normalize_expr(poly.nth(2))
        linear_coeff = _feedback_normalize_expr(poly.nth(1))
        constant_term = _feedback_normalize_expr(poly.nth(0))
    except Exception:
        return None
    if quadratic_coeff == 0 or linear_coeff != 0:
        return None
    if target_var in getattr(quadratic_coeff, "free_symbols", set()):
        return None
    radicand = _feedback_normalize_expr(-constant_term / quadratic_coeff)
    if target_var in getattr(radicand, "free_symbols", set()):
        return None
    return _normalize_length_expr_for_feedback(
        _extract_simple_length_root_for_feedback(radicand)
    )


def _zero_branch_residual_for_target(eq: Any, *, target_var: Any) -> Any | None:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None
    try:
        delta = _feedback_normalize_expr(eq.lhs - eq.rhs)
        poly = sp.Poly(sp.expand(delta), target_var)
    except Exception:
        return None
    if poly.total_degree() != 1:
        return None
    try:
        const_term = _feedback_normalize_expr(poly.nth(0))
        coeff = _feedback_normalize_expr(poly.nth(1))
    except Exception:
        return None
    if const_term != 0 or coeff == 0:
        return None
    if target_var in getattr(coeff, "free_symbols", set()):
        return None
    return coeff


def _is_symbolic_zero_branch_solution(
    eq: Any,
    *,
    target_var: Any,
    solved_expr: Any | None = None,
) -> bool:
    if sp is None:
        return False
    if solved_expr is None:
        solved_expr = _solve_target_length_expr(eq, target_var=target_var)
    try:
        if _feedback_normalize_expr(solved_expr) != 0:
            return False
    except Exception:
        if solved_expr != 0:
            return False
    residual = _zero_branch_residual_for_target(eq, target_var=target_var)
    if residual is None:
        return False
    return bool(getattr(residual, "free_symbols", set()))


def _is_non_informative_target_factor_relation(
    eq: Any,
    *,
    target_var: Any,
) -> bool:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return False
    try:
        delta = _feedback_normalize_expr(eq.lhs - eq.rhs)
        if target_var not in getattr(delta, "free_symbols", set()):
            return False
        poly = sp.Poly(sp.expand(delta), target_var)
    except Exception:
        return False
    try:
        terms = [(monom, coeff) for monom, coeff in poly.terms() if coeff != 0]
    except Exception:
        return False
    if not terms:
        return False
    min_degree = min(int(monom[0]) for monom, _ in terms)
    if min_degree <= 0:
        return False
    try:
        residual = _feedback_normalize_expr(delta / (target_var ** min_degree))
    except Exception:
        return False
    return target_var not in getattr(residual, "free_symbols", set())


def _format_target_length_equation_for_feedback(eq: Any, *, target_var: Any) -> str:
    solved = _solve_target_length_expr_for_feedback(eq, target_var=target_var)
    if solved is not None:
        target_label = _format_length_expr_for_feedback(target_var)
        return (
            f"{target_label} = "
            f"{_format_length_expr_for_feedback(solved)}"
        )
    return _format_length_equation_for_feedback(eq)


def _target_relation_display_eq_obj(eq: Any, *, target_var: Any) -> Any:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return eq
    solved = _solve_target_length_expr_for_feedback(eq, target_var=target_var)
    if solved is not None:
        try:
            return sp.Eq(
                target_var,
                _feedback_normalize_expr(solved),
                evaluate=False,
            )
        except Exception:
            return eq
    return eq


def _length_equation_merge_key(eq: Any) -> str:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    try:
        delta = sp.expand(eq.lhs - eq.rhs)
        return min(sp.srepr(delta), sp.srepr(-delta))
    except Exception:
        return str(eq)


def _length_equation_is_trivial(eq: Any) -> bool:
    if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return False
    if sp is not None:
        try:
            return sp.simplify(eq.lhs - eq.rhs) == 0
        except Exception:
            pass
    return _format_length_expr_for_feedback(eq.lhs) == _format_length_expr_for_feedback(
        eq.rhs
    )


def _build_feedback_alias_map(
    substitutions: list[dict[str, Any]],
) -> dict[Any, Any]:
    if sp is None:
        return {}
    parent: dict[Any, Any] = {}

    def find(x: Any) -> Any:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: Any, b: Any) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if getattr(ra, "name", str(ra)) <= getattr(rb, "name", str(rb)):
            parent[rb] = ra
        else:
            parent[ra] = rb

    for row in substitutions:
        lhs = row.get("lhs")
        rhs = _feedback_normalize_expr(row.get("rhs"))
        if lhs is None or not getattr(lhs, "is_Symbol", False):
            continue
        if getattr(rhs, "is_Symbol", False):
            union(lhs, rhs)
    return {
        sym: find(sym)
        for sym in list(parent)
    }


def _canonicalize_feedback_expr(expr: Any, *, alias_map: dict[Any, Any]) -> Any:
    if sp is None:
        return expr
    try:
        expr = expr.xreplace(alias_map)
    except Exception:
        pass
    return _feedback_normalize_expr(expr)


def _extract_target_power_base(
    eq: Any,
    *,
    target_var: Any,
    alias_map: dict[Any, Any],
) -> Any | None:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None
    lhs = _feedback_normalize_expr(eq.lhs)
    rhs = _feedback_normalize_expr(eq.rhs)
    for left, right in ((lhs, rhs), (rhs, lhs)):
        if not getattr(left, "is_Pow", False):
            continue
        exp = getattr(left, "exp", None)
        if getattr(left, "base", None) != target_var:
            continue
        if exp is None or not getattr(exp, "is_Integer", False) or int(exp) <= 1:
            continue
        if getattr(right, "is_Pow", False) and getattr(right, "exp", None) == exp:
            return _canonicalize_feedback_expr(right.base, alias_map=alias_map)
    return None


def _feedback_multiplicative_symbol_powers(
    expr: Any,
    *,
    target_var: Any,
) -> dict[Any, int]:
    if sp is None:
        return {}
    expr = _feedback_normalize_expr(expr)
    if expr == 0:
        return {}
    try:
        _, factors = expr.as_coeff_mul()
    except Exception:
        return {}
    powers: dict[Any, int] = {}
    for factor in factors:
        base = factor
        exp = 1
        if getattr(factor, "is_Pow", False):
            factor_exp = getattr(factor, "exp", None)
            if not getattr(factor_exp, "is_Integer", False):
                continue
            exp = int(factor_exp)
            if exp <= 0:
                continue
            base = factor.base
        if not getattr(base, "is_Symbol", False):
            continue
        if base == target_var:
            continue
        powers[base] = powers.get(base, 0) + exp
    return powers


def _cancel_common_feedback_symbol_factors(
    lhs: Any,
    rhs: Any,
    *,
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[Any, Any]:
    if sp is None:
        return lhs, rhs
    left_powers = _feedback_multiplicative_symbol_powers(lhs, target_var=target_var)
    right_powers = _feedback_multiplicative_symbol_powers(rhs, target_var=target_var)
    common_symbols = sorted(
        set(left_powers) & set(right_powers),
        key=lambda sym: getattr(sym, "name", str(sym)),
    )
    if not common_symbols:
        return lhs, rhs
    common = sp.Integer(1)
    for sym in common_symbols:
        exp = min(left_powers[sym], right_powers[sym])
        common *= sym if exp == 1 else sym**exp
    if common == 1:
        return lhs, rhs
    try:
        new_lhs = _feedback_normalize_expr(lhs / common)
        new_rhs = _feedback_normalize_expr(rhs / common)
    except Exception:
        return lhs, rhs
    old_score = _feedback_equation_score(
        lhs,
        rhs,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    new_score = _feedback_equation_score(
        new_lhs,
        new_rhs,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    if new_score > old_score:
        return lhs, rhs
    return new_lhs, new_rhs


def _feedback_relation_equivalence_signature(
    eq: Any,
    *,
    target_var: Any,
    alias_map: dict[Any, Any],
) -> str:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    solved = _solve_target_length_expr_for_feedback(eq, target_var=target_var)
    if solved is not None:
        # Keep direct target-to-segment equalities distinct in feedback.
        # Otherwise alias merging like BC = CD will incorrectly collapse
        # `AB = BC` and `AB = CD`, which blocks later display simplification.
        if not getattr(solved, "is_Symbol", False):
            solved = _canonicalize_feedback_expr(solved, alias_map=alias_map)
        return f"target={sp.srepr(solved)}"
    power_base = _extract_target_power_base(
        eq,
        target_var=target_var,
        alias_map=None,
    )
    if power_base is not None:
        return f"target={sp.srepr(power_base)}"
    try:
        lhs = _canonicalize_feedback_expr(eq.lhs, alias_map=alias_map)
        rhs = _canonicalize_feedback_expr(eq.rhs, alias_map=alias_map)
        return _length_equation_merge_key(sp.Eq(lhs, rhs, evaluate=False))
    except Exception:
        return str(eq)


def _feedback_relation_rank(
    relation: dict[str, Any],
    *,
    target_var: Any,
    resolved_symbols: set[Any],
) -> tuple[int, int, int, int, int, int]:
    eq_obj = relation.get("_equation_obj")
    if sp is None or eq_obj is None or not hasattr(eq_obj, "lhs") or not hasattr(eq_obj, "rhs"):
        text = relation.get("simplified_equation") or relation.get("equation") or ""
        return (99, 99, 99, 99, 99, len(text))
    degree = 99
    try:
        for side in (eq_obj.lhs, eq_obj.rhs):
            if target_var not in getattr(side, "free_symbols", set()):
                continue
            poly = sp.Poly(sp.expand(side), target_var)
            degree = min(degree, int(poly.total_degree()))
    except Exception:
        pass
    if degree == 99:
        try:
            solved = _solve_target_length_expr(eq_obj, target_var=target_var)
            if solved is not None:
                degree = 1
        except Exception:
            pass
    eq_score = _feedback_equation_score(
        _feedback_normalize_expr(eq_obj.lhs),
        _feedback_normalize_expr(eq_obj.rhs),
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    rule_count = len(relation.get("rule_names") or [])
    return (degree, *eq_score, rule_count)


def _merge_relation_metadata(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key in ("simplification_support", "rule_names", "source_predicates"):
        for item in src.get(key, []) or []:
            if item and item not in dst[key]:
                dst[key].append(item)


def _extract_target_peer_feedback_substitutions(
    relations: list[dict[str, Any]],
    *,
    target_var: Any,
) -> list[dict[str, Any]]:
    if sp is None:
        return []
    substitutions: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    target_label = _format_length_expr_for_feedback(target_var)
    for relation in relations:
        display_symbols = set(relation.get("_display_symbols") or [])
        if len(display_symbols) != 1:
            continue
        solved = next(iter(display_symbols))
        if not getattr(solved, "is_Symbol", False):
            continue
        solved_label = _format_length_expr_for_feedback(solved)
        display_equation = (
            relation.get("simplified_equation")
            or relation.get("equation")
            or ""
        ).strip()
        if display_equation != f"{target_label} = {solved_label}":
            continue
        key = (solved.name, getattr(target_var, "name", str(target_var)))
        if key in seen:
            continue
        seen.add(key)
        substitutions.append(
            {
                "lhs": solved,
                "rhs": target_var,
                "equation": display_equation,
            }
        )
    return substitutions


def _refresh_target_relation_display(
    relation: dict[str, Any],
    *,
    target_var: Any,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    peer_substitutions: list[dict[str, Any]] | None = None,
) -> None:
    eq_obj = relation.get("_equation_obj")
    if eq_obj is None:
        return
    simplified_equation, simplification_support, display_symbols, became_trivial = (
        _simplify_target_relation_for_feedback(
            eq_obj,
            support_substitutions=support_substitutions,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
            peer_substitutions=peer_substitutions,
        )
    )
    if became_trivial:
        relation["simplified_equation"] = None
    else:
        relation["simplified_equation"] = simplified_equation
    for support_equation in simplification_support:
        if (
            support_equation
            and support_equation not in relation["simplification_support"]
        ):
            relation["simplification_support"].append(support_equation)
    if not display_symbols:
        solved_display = _solve_target_length_expr_for_feedback(
            eq_obj,
            target_var=target_var,
        )
        if solved_display is not None:
            display_symbols = set(getattr(solved_display, "free_symbols", set()))
    display_symbols = display_symbols or set(getattr(eq_obj, "free_symbols", set()))
    relation["_display_symbols"] = set(display_symbols)
    relation["related_quantities"] = _length_related_quantities_from_symbols(
        set(display_symbols),
        target_var=target_var,
    )


def _prune_redundant_target_local_relations(
    relations: list[dict[str, Any]],
    *,
    target_var: Any,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
) -> list[dict[str, Any]]:
    alias_map = _build_feedback_alias_map(support_substitutions)
    grouped: dict[str, dict[str, Any]] = {}
    for relation in relations:
        eq_obj = relation.get("_equation_obj")
        if eq_obj is None:
            key = relation.get("simplified_equation") or relation.get("equation") or ""
        else:
            key = _feedback_relation_equivalence_signature(
                eq_obj,
                target_var=target_var,
                alias_map=alias_map,
            )
        best = grouped.get(key)
        if best is None:
            grouped[key] = relation
            continue
        if _feedback_relation_rank(
            relation,
            target_var=target_var,
            resolved_symbols=resolved_symbols,
        ) < _feedback_relation_rank(
            best,
            target_var=target_var,
            resolved_symbols=resolved_symbols,
        ):
            _merge_relation_metadata(relation, best)
            grouped[key] = relation
        else:
            _merge_relation_metadata(best, relation)
    pruned = list(grouped.values())
    for relation in pruned:
        _refresh_target_relation_display(
            relation,
            target_var=target_var,
            support_substitutions=support_substitutions,
            resolved_symbols=resolved_symbols,
        )
    peer_substitutions = _extract_target_peer_feedback_substitutions(
        pruned,
        target_var=target_var,
    )
    if peer_substitutions:
        for relation in pruned:
            _refresh_target_relation_display(
                relation,
                target_var=target_var,
                support_substitutions=support_substitutions,
                resolved_symbols=resolved_symbols,
                peer_substitutions=peer_substitutions,
            )
    display_grouped: dict[str, dict[str, Any]] = {}
    for relation in pruned:
        key = relation.get("simplified_equation") or relation.get("equation") or ""
        best = display_grouped.get(key)
        if best is None:
            display_grouped[key] = relation
            continue
        if _feedback_relation_rank(
            relation,
            target_var=target_var,
            resolved_symbols=resolved_symbols,
        ) < _feedback_relation_rank(
            best,
            target_var=target_var,
            resolved_symbols=resolved_symbols,
        ):
            _merge_relation_metadata(relation, best)
            display_grouped[key] = relation
        else:
            _merge_relation_metadata(best, relation)
    pruned = list(display_grouped.values())
    for relation in pruned:
        relation.pop("_equation_obj", None)
        relation.pop("_display_symbols", None)
    return pruned


def _length_related_quantities_from_symbols(
    symbols: set[Any], *, target_var: Any | None = None
) -> list[str]:
    labels: list[str] = []
    for sym in sorted(symbols, key=lambda item: item.name):
        if target_var is not None and sym == target_var:
            continue
        label = _segment_label_from_internal_name(getattr(sym, "name", ""))
        if label and label not in labels:
            labels.append(label)
    return labels


def _length_related_quantities(
    eq: Any, *, target_var: Any | None = None
) -> list[str]:
    return _length_related_quantities_from_symbols(
        set(getattr(eq, "free_symbols", set())),
        target_var=target_var,
    )


def _feedback_normalize_expr(expr: Any) -> Any:
    if sp is None:
        return expr
    try:
        return sp.simplify(sp.cancel(sp.together(expr)))
    except Exception:
        try:
            return sp.simplify(expr)
        except Exception:
            return expr


def _feedback_expr_operator_count(expr: Any) -> int:
    if sp is None:
        return 0
    try:
        return int(sp.count_ops(expr, visual=False))
    except Exception:
        return 0


def _feedback_expr_tree_depth(expr: Any) -> int:
    args = tuple(getattr(expr, "args", ()) or ())
    if not args:
        return 1
    return 1 + max(_feedback_expr_tree_depth(arg) for arg in args)


def _feedback_unresolved_symbols(
    expr: Any,
    *,
    resolved_symbols: set[Any],
    target_var: Any | None = None,
) -> set[Any]:
    return {
        sym
        for sym in getattr(expr, "free_symbols", set())
        if sym != target_var and sym not in resolved_symbols
    }


def _feedback_expr_score(
    expr: Any,
    *,
    resolved_symbols: set[Any],
    target_var: Any | None = None,
) -> tuple[int, int, int, int, int]:
    free_symbols = {
        sym for sym in getattr(expr, "free_symbols", set()) if sym != target_var
    }
    unresolved_symbols = {
        sym for sym in free_symbols if sym not in resolved_symbols
    }
    return (
        len(unresolved_symbols),
        len(free_symbols),
        _feedback_expr_operator_count(expr),
        _feedback_expr_tree_depth(expr),
        len(_format_length_expr_for_feedback(expr)),
    )


def _is_simple_feedback_support_expr(expr: Any) -> bool:
    if sp is None:
        return False
    expr = _feedback_normalize_expr(expr)
    free_symbols = tuple(sorted(getattr(expr, "free_symbols", set()), key=lambda s: s.name))
    if not free_symbols:
        return True
    if len(free_symbols) != 1:
        return False
    sym = free_symbols[0]
    try:
        poly = sp.Poly(sp.expand(expr), sym)
    except Exception:
        return False
    if poly.total_degree() != 1:
        return False
    try:
        const_term = _feedback_normalize_expr(poly.nth(0))
        coeff = _feedback_normalize_expr(poly.nth(1))
    except Exception:
        return False
    if const_term != 0:
        return False
    return not getattr(coeff, "free_symbols", set())


def _format_feedback_support_equation(lhs: Any, rhs: Any) -> str:
    return (
        f"{_format_length_expr_for_feedback(lhs)}"
        f" = {_format_length_expr_for_feedback(rhs)}"
    )


def _ratio_system_symbol(seg: tuple[str, str]):
    if sp is None:
        raise RuntimeError("sympy is required for ratio affine support")
    return sp.Symbol(f"Q_{seg[0]}_{seg[1]}", real=True)


def _segment_label_from_ratio_symbol_name(name: str) -> str | None:
    if name.startswith("Q_"):
        parts = name.split("_")
        if len(parts) == 3 and parts[1] and parts[2]:
            return f"{parts[1]}{parts[2]}".upper()
    return None


def _ratio_segment_label(seg: tuple[str, str]) -> str:
    return f"{seg[0]}{seg[1]}".upper()


def _is_positive_constant_expr(expr: Any) -> bool:
    if sp is None:
        return False
    expr = sp.simplify(expr)
    if getattr(expr, "free_symbols", set()):
        return False
    if expr.is_positive is True:
        return True
    if expr.is_positive is False:
        return False
    try:
        return float(expr) > 0
    except Exception:
        return False


def _extract_length_monomial(
    expr: Any,
    *,
    allowed_symbols: set[Any],
) -> tuple[Any, dict[Any, int]] | None:
    if sp is None:
        return None
    expr = sp.simplify(expr)
    try:
        coeff, factors = expr.as_coeff_mul()
    except Exception:
        return None
    coeff = sp.simplify(coeff)
    try:
        coeff = sp.nsimplify(coeff)
    except Exception:
        pass
    if not _is_positive_constant_expr(coeff):
        return None
    powers: dict[Any, int] = {}
    for factor in factors:
        base = factor
        exp = 1
        if getattr(factor, "is_Pow", False):
            factor_exp = getattr(factor, "exp", None)
            if not getattr(factor_exp, "is_Integer", False):
                return None
            exp = int(factor_exp)
            if exp < 0:
                return None
            base = factor.base
        if exp == 0:
            continue
        if not getattr(base, "is_Symbol", False) or base not in allowed_symbols:
            return None
        powers[base] = powers.get(base, 0) + exp
    return coeff, powers


def _build_length_monomial_expr(coeff: Any, powers: dict[Any, int]) -> Any:
    if sp is None:
        return coeff
    expr = sp.sympify(coeff)
    for symbol, exp in sorted(powers.items(), key=lambda item: item[0].name):
        if exp:
            expr *= symbol ** exp
    return sp.simplify(expr)


def _cancel_common_positive_length_factors(eq: Any) -> Any:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return eq
    allowed_symbols = {
        sym
        for sym in getattr(eq, "free_symbols", set())
        if getattr(sym, "name", "").startswith("LEN__")
    }
    if not allowed_symbols:
        return eq
    left = _extract_length_monomial(eq.lhs, allowed_symbols=allowed_symbols)
    right = _extract_length_monomial(eq.rhs, allowed_symbols=allowed_symbols)
    if left is None or right is None:
        return eq
    left_coeff, left_powers = left
    right_coeff, right_powers = right
    common: dict[Any, int] = {}
    for symbol in set(left_powers) & set(right_powers):
        shared = min(left_powers[symbol], right_powers[symbol])
        if shared > 0:
            common[symbol] = shared
    if not common:
        return eq
    for symbol, shared in common.items():
        left_powers[symbol] -= shared
        right_powers[symbol] -= shared
        if left_powers[symbol] == 0:
            left_powers.pop(symbol, None)
        if right_powers[symbol] == 0:
            right_powers.pop(symbol, None)
    new_lhs = _build_length_monomial_expr(left_coeff, left_powers)
    new_rhs = _build_length_monomial_expr(right_coeff, right_powers)
    return sp.Eq(new_lhs, new_rhs)


def _ratio_rule_name_for_length_record(rule_name: str) -> str:
    if rule_name == "eqratio":
        return "eqratio_log"
    if rule_name in {"simtri", "simtrir"}:
        return f"{rule_name}_log"
    if rule_name == "rconst":
        return "rconst_log"
    if rule_name == "r2const":
        return "r2const_log"
    if rule_name == "midp":
        return "midp_log"
    if rule_name == "cong":
        return "cong_log"
    return f"{rule_name}_log_bridge"


def _length_record_to_ratio_log_record(
    record: EquationRecord,
    *,
    var_to_seg: dict[Any, tuple[str, str]],
) -> EquationRecord | None:
    if sp is None or not hasattr(record.eq, "lhs") or not hasattr(record.eq, "rhs"):
        return None
    allowed_symbols = set(var_to_seg)
    left = _extract_length_monomial(record.eq.lhs, allowed_symbols=allowed_symbols)
    right = _extract_length_monomial(record.eq.rhs, allowed_symbols=allowed_symbols)
    if left is None or right is None:
        try:
            delta = sp.expand(record.eq.lhs - record.eq.rhs)
            free_symbols = tuple(sorted(delta.free_symbols, key=lambda s: s.name))
            if (
                len(free_symbols) == 2
                and all(symbol in allowed_symbols for symbol in free_symbols)
            ):
                poly = sp.Poly(delta, *free_symbols)
                if poly.total_degree() <= 1 and sp.simplify(poly.nth(0, 0)) == 0:
                    x, y = free_symbols
                    cx = sp.simplify(poly.coeff_monomial(x))
                    cy = sp.simplify(poly.coeff_monomial(y))
                    if cx != 0 and cy != 0:
                        ratio = sp.simplify(-cy / cx)
                        try:
                            ratio = sp.nsimplify(ratio)
                        except Exception:
                            pass
                        if _is_positive_constant_expr(ratio):
                            eq = sp.Eq(
                                _ratio_system_symbol(var_to_seg[x]),
                                _ratio_system_symbol(var_to_seg[y]) + sp.log(ratio),
                            )
                            free = tuple(sorted(eq.free_symbols, key=lambda s: s.name))
                            return EquationRecord(
                                eq=eq,
                                kind="ratio_log_affine",
                                source_rule=_ratio_rule_name_for_length_record(
                                    record.source_rule
                                ),
                                source_predicates=record.source_predicates,
                                dependencies=record.dependencies,
                                free_symbols=free,
                                canonical_key=str(eq),
                            )
        except Exception:
            return None
        return None
    left_coeff, left_powers = left
    right_coeff, right_powers = right
    left_expr = sp.Integer(0)
    right_expr = sp.Integer(0)
    for symbol, exp in sorted(left_powers.items(), key=lambda item: item[0].name):
        left_expr += exp * _ratio_system_symbol(var_to_seg[symbol])
    for symbol, exp in sorted(right_powers.items(), key=lambda item: item[0].name):
        right_expr += exp * _ratio_system_symbol(var_to_seg[symbol])
    if left_coeff != 1:
        left_expr += sp.log(left_coeff)
    if right_coeff != 1:
        right_expr += sp.log(right_coeff)
    eq = sp.Eq(left_expr, right_expr)
    free_symbols = tuple(sorted(eq.free_symbols, key=lambda s: s.name))
    return EquationRecord(
        eq=eq,
        kind="ratio_log_affine",
        source_rule=_ratio_rule_name_for_length_record(record.source_rule),
        source_predicates=record.source_predicates,
        dependencies=record.dependencies,
        free_symbols=free_symbols,
        canonical_key=str(eq),
    )


def _homogeneous_length_affine_ratio_records(
    records: list[EquationRecord],
    *,
    var_to_seg: dict[Any, tuple[str, str]],
    max_queries: int = 200,
) -> list[EquationRecord]:
    if sp is None:
        return []
    allowed_symbols = set(var_to_seg)
    equations: list[Any] = []
    dependencies: list[Statement] = []
    for record in records:
        if record.kind != "length_affine" or not hasattr(record.eq, "lhs"):
            continue
        try:
            delta = sp.expand(record.eq.lhs - record.eq.rhs)
            free_symbols = tuple(sorted(delta.free_symbols, key=lambda s: s.name))
            if not free_symbols or not all(symbol in allowed_symbols for symbol in free_symbols):
                continue
            poly = sp.Poly(delta, *free_symbols)
            if poly.total_degree() > 1:
                continue
            zero_exponents = tuple(0 for _ in free_symbols)
            if sp.simplify(poly.coeff_monomial(zero_exponents)) != 0:
                continue
            equations.append(delta)
            dependencies.extend(record.dependencies)
        except Exception:
            continue
    symbols = sorted(
        {sym for eq in equations for sym in getattr(eq, "free_symbols", set())},
        key=lambda s: s.name,
    )
    if len(symbols) < 2:
        return []

    out: list[EquationRecord] = []
    seen: set[str] = set()
    query_count = 0
    for base in symbols:
        if query_count >= max_queries:
            break
        try:
            matrix, rhs = sp.linear_eq_to_matrix(
                [*equations, base - 1],
                symbols,
            )
            solutions = sp.linsolve((matrix, rhs), symbols)
            solution_tuple = next(iter(solutions))
        except Exception:
            continue
        for symbol, value in zip(symbols, solution_tuple):
            if symbol == base:
                continue
            query_count += 1
            if query_count > max_queries:
                break
            try:
                value = sp.simplify(sp.nsimplify(value))
            except Exception:
                continue
            if getattr(value, "free_symbols", set()):
                continue
            if not _is_positive_constant_expr(value):
                continue
            eq = sp.Eq(
                _ratio_system_symbol(var_to_seg[symbol]),
                _ratio_system_symbol(var_to_seg[base]) + sp.log(value),
            )
            key = str(eq)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                EquationRecord(
                    eq=eq,
                    kind="ratio_log_affine",
                    source_rule="length_affine_ratio_bridge",
                    source_predicates=("length_affine",),
                    dependencies=tuple(dict.fromkeys(dependencies)),
                    free_symbols=tuple(sorted(eq.free_symbols, key=lambda s: s.name)),
                    canonical_key=key,
                )
            )
    return out


def _format_ratio_expr_for_feedback(expr: Any) -> str:
    if sp is None:
        return str(expr)
    try:
        replacements = {}
        for sym in getattr(expr, "free_symbols", set()):
            name = getattr(sym, "name", "")
            label = _segment_label_from_ratio_symbol_name(name)
            if label:
                replacements[sym] = sp.Symbol(label)
                continue
            if name.startswith("RATIO_TARGET_"):
                parts = name.split("_")
                if len(parts) >= 6:
                    target_label = f"{parts[2]}{parts[3]}/{parts[4]}{parts[5]}".upper()
                    replacements[sym] = sp.Symbol(target_label)
        pretty = expr.xreplace(replacements) if replacements else expr
        return sp.sstr(pretty)
    except Exception:
        return str(expr)


def _format_ratio_equation_for_feedback(eq: Any) -> str:
    if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    return (
        f"{_format_ratio_expr_for_feedback(eq.lhs)}"
        f" = {_format_ratio_expr_for_feedback(eq.rhs)}"
    )


def _format_ratio_value_text(value: Any) -> str | None:
    if sp is None or value is None:
        return None
    try:
        normalized = _feedback_normalize_expr(value)
    except Exception:
        normalized = value
    try:
        if getattr(normalized, "is_Rational", False):
            num, den = normalized.as_numer_denom()
            if int(den) == 1:
                return str(int(num))
            return f"{int(num)}/{int(den)}"
    except Exception:
        pass
    try:
        if not getattr(normalized, "free_symbols", set()):
            return sp.sstr(normalized)
    except Exception:
        pass
    return None


def _ratio_constant_text_from_log_expr(expr: Any, *, power: int = 1) -> str | None:
    if sp is None:
        return None
    try:
        base_value = _feedback_normalize_expr(sp.exp(expr / power))
    except Exception:
        return None
    return _format_ratio_value_text(base_value)


def _extract_ratio_symbol_pair(expr: Any) -> tuple[Any, Any | None] | None:
    if sp is None:
        return None
    try:
        expanded = sp.expand(_feedback_normalize_expr(expr))
        coeffs = expanded.as_coefficients_dict()
    except Exception:
        return None
    const_term = _feedback_normalize_expr(coeffs.get(sp.Integer(1), 0))
    if const_term != 0:
        return None
    symbol_coeffs: dict[Any, Any] = {}
    for term, coeff in coeffs.items():
        if term == 1:
            continue
        if not getattr(term, "is_Symbol", False):
            return None
        symbol_coeffs[term] = _feedback_normalize_expr(coeff)
    if len(symbol_coeffs) == 1:
        sym, coeff = next(iter(symbol_coeffs.items()))
        if coeff == 1:
            return sym, None
        return None
    if len(symbol_coeffs) != 2:
        return None
    positive = [sym for sym, coeff in symbol_coeffs.items() if coeff == 1]
    negative = [sym for sym, coeff in symbol_coeffs.items() if coeff == -1]
    if len(positive) == 1 and len(negative) == 1:
        return positive[0], negative[0]
    return None


def _ratio_symbol_label(sym: Any) -> str | None:
    return _segment_label_from_ratio_symbol_name(getattr(sym, "name", ""))


def _format_scaled_segment_for_feedback(scale_text: str, segment_label: str) -> str:
    if scale_text == "1":
        return segment_label
    return f"{scale_text}*{segment_label}"


def _format_ratio_record_equation_for_feedback(record: EquationRecord) -> str:
    if sp is None:
        return str(record.eq)
    eq = record.eq
    rule_name = record.source_rule
    lhs_symbols = set(getattr(eq.lhs, "free_symbols", set()))
    rhs_symbols = set(getattr(eq.rhs, "free_symbols", set()))

    if rule_name == "lconst_log":
        target_sym = next(iter(lhs_symbols or rhs_symbols), None)
        if target_sym is not None:
            label = _ratio_symbol_label(target_sym)
            const_text = _ratio_constant_text_from_log_expr(
                eq.rhs if lhs_symbols else eq.lhs
            )
            if label and const_text is not None:
                return f"{label} = {const_text}"
    elif rule_name == "l2const_log":
        target_sym = next(iter(lhs_symbols or rhs_symbols), None)
        if target_sym is not None:
            label = _ratio_symbol_label(target_sym)
            const_text = _ratio_constant_text_from_log_expr(
                eq.rhs if lhs_symbols else eq.lhs,
                power=2,
            )
            if label and const_text is not None:
                return f"{label}^2 = {const_text}"
    elif rule_name in {"cong_log", "contri_log", "contrir_log"}:
        labels = [
            _ratio_symbol_label(sym)
            for sym in sorted(record.free_symbols, key=lambda s: s.name)
        ]
        if len(labels) == 2 and all(labels):
            return f"{labels[0]} = {labels[1]}"
    elif rule_name == "midp_log":
        left_pair = _extract_ratio_symbol_pair(eq.lhs)
        right_pair = _extract_ratio_symbol_pair(eq.rhs)
        if left_pair and left_pair[1] is None and right_pair and right_pair[1] is None:
            left_label = _ratio_symbol_label(left_pair[0])
            right_label = _ratio_symbol_label(right_pair[0])
            if left_label and right_label:
                return f"{left_label} = {right_label}"
        diff_pair = left_pair if left_pair and left_pair[1] is not None else right_pair
        const_side = eq.rhs if diff_pair is left_pair else eq.lhs
        if diff_pair and diff_pair[1] is not None:
            whole_label = _ratio_symbol_label(diff_pair[0])
            part_label = _ratio_symbol_label(diff_pair[1])
            const_text = _ratio_constant_text_from_log_expr(const_side)
            if whole_label and part_label and const_text is not None:
                return (
                    f"{whole_label} = "
                    f"{_format_scaled_segment_for_feedback(const_text, part_label)}"
                )
    elif rule_name == "rconst_log":
        diff_pair = _extract_ratio_symbol_pair(eq.lhs)
        const_side = eq.rhs
        if diff_pair is None:
            diff_pair = _extract_ratio_symbol_pair(eq.rhs)
            const_side = eq.lhs
        if diff_pair and diff_pair[1] is not None:
            left_label = _ratio_symbol_label(diff_pair[0])
            right_label = _ratio_symbol_label(diff_pair[1])
            const_text = _ratio_constant_text_from_log_expr(const_side)
            if left_label and right_label and const_text is not None:
                return f"{left_label} / {right_label} = {const_text}"
    elif rule_name == "r2const_log":
        diff_pair = _extract_ratio_symbol_pair(eq.lhs)
        const_side = eq.rhs
        if diff_pair is None:
            diff_pair = _extract_ratio_symbol_pair(eq.rhs)
            const_side = eq.lhs
        if diff_pair and diff_pair[1] is not None:
            left_label = _ratio_symbol_label(diff_pair[0])
            right_label = _ratio_symbol_label(diff_pair[1])
            const_text = _ratio_constant_text_from_log_expr(const_side, power=2)
            if left_label and right_label and const_text is not None:
                return f"({left_label} / {right_label})^2 = {const_text}"
    elif rule_name in {"eqratio_log", "simtri_log", "simtrir_log"}:
        left_pair = _extract_ratio_symbol_pair(eq.lhs)
        right_pair = _extract_ratio_symbol_pair(eq.rhs)
        if (
            left_pair
            and right_pair
            and left_pair[1] is not None
            and right_pair[1] is not None
        ):
            left_a = _ratio_symbol_label(left_pair[0])
            left_b = _ratio_symbol_label(left_pair[1])
            right_a = _ratio_symbol_label(right_pair[0])
            right_b = _ratio_symbol_label(right_pair[1])
            if all((left_a, left_b, right_a, right_b)):
                return f"{left_a} / {left_b} = {right_a} / {right_b}"
    return _format_ratio_equation_for_feedback(eq)


def _ratio_related_quantities_from_symbols(
    symbols: set[Any], *, exclude_symbols: set[Any] | None = None
) -> list[str]:
    exclude_symbols = exclude_symbols or set()
    labels: list[str] = []
    for sym in sorted(symbols, key=lambda item: item.name):
        if sym in exclude_symbols:
            continue
        label = _segment_label_from_ratio_symbol_name(getattr(sym, "name", ""))
        if label and label not in labels:
            labels.append(label)
    return labels


def _merge_ratio_feedback_relations(
    relations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}

    def merge_metadata(dst: dict[str, Any], src: dict[str, Any]) -> None:
        for field in ("rule_names", "source_predicates", "related_quantities"):
            for item in src.get(field) or []:
                if item and item not in dst[field]:
                    dst[field].append(item)

    def equation_score(eq: Any) -> tuple[int, int, int, int]:
        if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
            text = ""
            return (99, 99, 99, len(text))
        free_symbols = set(getattr(eq.lhs, "free_symbols", set())) | set(
            getattr(eq.rhs, "free_symbols", set())
        )
        return (
            len(free_symbols),
            _feedback_expr_operator_count(eq.lhs) + _feedback_expr_operator_count(eq.rhs),
            _feedback_expr_tree_depth(eq.lhs) + _feedback_expr_tree_depth(eq.rhs),
            len(_format_ratio_equation_for_feedback(eq)),
        )

    def relation_rank(relation: dict[str, Any]) -> tuple[int, int, int, int, int, str]:
        eq_obj = relation.get("_equation_obj")
        equation_text = relation.get("equation") or ""
        if eq_obj is None:
            return (99, 99, 99, len(equation_text), len(relation.get("rule_names") or []), equation_text)
        return (
            *equation_score(eq_obj),
            len(relation.get("rule_names") or []),
            equation_text,
        )

    for relation in relations:
        key = relation.get("_equation_fingerprint") or relation.get("equation") or ""
        row = merged.get(key)
        if row is None:
            merged[key] = relation
            continue
        if relation_rank(relation) < relation_rank(row):
            merge_metadata(relation, row)
            merged[key] = relation
        else:
            merge_metadata(row, relation)

    out: list[dict[str, Any]] = []
    for relation in merged.values():
        relation.pop("_equation_obj", None)
        relation.pop("_equation_fingerprint", None)
        out.append(relation)
    return out


def _ratio_solved_segment_constant(
    solved_values: dict[Any, Any],
    *,
    target_var: Any,
) -> str | None:
    if sp is None:
        return None
    value = solved_values.get(target_var)
    if value is None or getattr(value, "free_symbols", set()):
        return None
    return _ratio_constant_text_from_log_expr(value)


def _build_rcompute_ratio_target_feedback(
    *,
    records: list[EquationRecord],
    solved_values: dict[Any, Any],
    target_ratio_value: Any | None,
    left_seg: tuple[str, str],
    right_seg: tuple[str, str],
) -> dict[str, Any]:
    left_var = _ratio_system_symbol(left_seg)
    right_var = _ratio_system_symbol(right_seg)
    non_target_records = [
        record for record in records if record.source_rule != "target_ratio_log"
    ]

    left_in_ratio_system = any(left_var in record.free_symbols for record in non_target_records)
    right_in_ratio_system = any(right_var in record.free_symbols for record in non_target_records)

    target_relations: list[dict[str, Any]] = []
    left_relations: list[dict[str, Any]] = []
    right_relations: list[dict[str, Any]] = []

    for record in non_target_records:
        contains_left = left_var in record.free_symbols
        contains_right = right_var in record.free_symbols
        if not contains_left and not contains_right:
            continue
        relation = {
            "equation": _format_ratio_record_equation_for_feedback(record),
            "rule_names": [record.source_rule],
            "source_predicates": list(record.source_predicates),
            "related_quantities": _ratio_related_quantities_from_symbols(
                set(record.free_symbols),
                exclude_symbols=(
                    {left_var, right_var}
                    if contains_left and contains_right
                    else {left_var} if contains_left else {right_var}
                ),
            ),
            "_equation_obj": record.eq,
            "_equation_fingerprint": record.equation_fingerprint or _format_ratio_equation_for_feedback(record.eq),
        }
        if contains_left and contains_right:
            target_relations.append(relation)
        elif contains_left:
            left_relations.append(relation)
        else:
            right_relations.append(relation)

    target_relations = _merge_ratio_feedback_relations(target_relations)
    left_relations = _merge_ratio_feedback_relations(left_relations)
    right_relations = _merge_ratio_feedback_relations(right_relations)

    target_ratio_in_system = bool(target_relations)
    target_ratio_const = (
        _format_ratio_value_text(target_ratio_value)
        if target_ratio_in_system and target_ratio_value is not None
        else None
    )
    return {
        "target": f"{_ratio_segment_label(left_seg)} / {_ratio_segment_label(right_seg)}",
        "left_segment": _ratio_segment_label(left_seg),
        "right_segment": _ratio_segment_label(right_seg),
        "left_in_ratio_system": left_in_ratio_system,
        "right_in_ratio_system": right_in_ratio_system,
        "target_ratio_in_system": target_ratio_in_system,
        "target_ratio_const": target_ratio_const,
        "left_const": (
            _ratio_solved_segment_constant(solved_values, target_var=left_var)
            if left_in_ratio_system
            else None
        ),
        "right_const": (
            _ratio_solved_segment_constant(solved_values, target_var=right_var)
            if right_in_ratio_system
            else None
        ),
        "target_relations": target_relations,
        "left_relations": left_relations,
        "right_relations": right_relations,
    }


def _angle_label_from_internal_name(name: str) -> str | None:
    if name.startswith("ANG3__"):
        parts = name.split("__")
        if len(parts) == 4 and all(parts[1:]):
            return f"∠{parts[1]}{parts[2]}{parts[3]}".upper()
    return None


def _angle_target_label(a: Point, b: Point, c: Point) -> str:
    return f"∠{a.name}{b.name}{c.name}".upper()


def _angle_constant_text(expr: Any) -> str | None:
    if sp is None:
        return None
    try:
        normalized = _feedback_normalize_expr(expr)
    except Exception:
        normalized = expr
    if getattr(normalized, "free_symbols", set()):
        return None
    try:
        numer, denom = normalized.as_numer_denom()
        if not (bool(numer.is_integer) and bool(denom.is_integer)):
            return None
        degrees = Fraction(int(numer), int(denom)) * 180
        if degrees.denominator == 1:
            return f"{degrees.numerator}\N{DEGREE SIGN}"
        return f"{degrees.numerator}/{degrees.denominator}\N{DEGREE SIGN}"
    except Exception:
        return None


def _format_angle_scalar_expr_for_feedback(expr: Any) -> str:
    if sp is None:
        return str(expr)
    try:
        normalized = _feedback_normalize_expr(expr)
    except Exception:
        normalized = expr
    try:
        replacements = {
            sym: sp.Symbol(label)
            for sym in getattr(normalized, "free_symbols", set())
            if (label := _angle_label_from_internal_name(getattr(sym, "name", "")))
        }
        pretty = normalized.xreplace(replacements) if replacements else normalized
        return sp.sstr(pretty)
    except Exception:
        return str(normalized)


def _format_angle_expr_for_feedback(expr: Any) -> str:
    if sp is None:
        return str(expr)
    try:
        expr = _feedback_normalize_expr(expr)
    except Exception:
        pass
    constant_text = _angle_constant_text(expr)
    if constant_text is not None:
        return constant_text

    def format_inner(node: Any) -> str:
        constant = _angle_constant_text(node)
        if constant is not None:
            return constant
        label = _angle_label_from_internal_name(getattr(node, "name", ""))
        if label:
            return label
        if getattr(node, "is_Add", False):
            pieces: list[str] = []
            for idx, term in enumerate(node.as_ordered_terms()):
                negative = bool(term.could_extract_minus_sign())
                abs_term = -term if negative else term
                text = format_inner(abs_term)
                if idx == 0:
                    pieces.append(f"-{text}" if negative else text)
                else:
                    pieces.append(f" {'-' if negative else '+'} {text}")
            return "".join(pieces)
        if getattr(node, "is_Mul", False):
            coeff, rest = node.as_coeff_Mul()
            if rest == 1:
                return _format_angle_scalar_expr_for_feedback(node)
            rest_text = format_inner(rest)
            if getattr(rest, "is_Add", False):
                rest_text = f"({rest_text})"
            if coeff == 1:
                return rest_text
            if coeff == -1:
                return f"-{rest_text}"
            coeff_text = _format_angle_scalar_expr_for_feedback(coeff)
            return f"{coeff_text}*{rest_text}"
        if getattr(node, "is_Pow", False):
            base_text = format_inner(node.base)
            if getattr(node.base, "is_Add", False):
                base_text = f"({base_text})"
            exp_text = _format_angle_scalar_expr_for_feedback(node.exp)
            return f"{base_text}^{exp_text}"
        return _format_angle_scalar_expr_for_feedback(node)

    try:
        return format_inner(expr)
    except Exception:
        return str(expr)


def _format_angle_equation_for_feedback(eq: Any) -> str:
    if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    return (
        f"{_format_angle_expr_for_feedback(eq.lhs)}"
        f" = {_format_angle_expr_for_feedback(eq.rhs)}"
    )


def _solve_target_angle_expr(eq: Any, *, target_var: Any) -> Any | None:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None
    try:
        delta = sp.expand(eq.lhs - eq.rhs)
    except Exception:
        return None
    if target_var not in getattr(delta, "free_symbols", set()):
        return None
    # Feedback simplification should stay lightweight. Angle3 records are
    # affine, so avoid generic SymPy solve here; it can spend minutes on small
    # systems when used only to format blocked feedback.
    try:
        coeff = delta.coeff(target_var)
        rest = delta - coeff * target_var
    except Exception:
        return None
    try:
        if coeff == 0:
            return None
        if target_var in getattr(rest, "free_symbols", set()):
            return None
    except Exception:
        return None
    if coeff == 0 or target_var in getattr(coeff, "free_symbols", set()):
        return None
    try:
        return -rest / coeff
    except Exception:
        return None


def _angle_solved_expr_is_nice(expr: Any) -> bool:
    if sp is None:
        return False
    if not getattr(expr, "free_symbols", set()):
        return True
    return _is_simple_feedback_support_expr(expr)


def _format_target_angle_equation_for_feedback(eq: Any, *, target_var: Any) -> str:
    solved = _solve_target_angle_expr(eq, target_var=target_var)
    if solved is not None and _angle_solved_expr_is_nice(solved):
        return (
            f"{_format_angle_expr_for_feedback(target_var)}"
            f" = {_format_angle_expr_for_feedback(solved)}"
        )
    return _format_angle_equation_for_feedback(eq)


def _angle_related_quantities_from_symbols(
    symbols: set[Any], *, target_var: Any | None = None
) -> list[str]:
    labels: list[str] = []
    for sym in sorted(symbols, key=lambda item: item.name):
        if target_var is not None and sym == target_var:
            continue
        label = _angle_label_from_internal_name(getattr(sym, "name", ""))
        if label and label not in labels:
            labels.append(label)
    return labels


def _merge_angle_feedback_relations(
    relations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}

    def merge_metadata(dst: dict[str, Any], src: dict[str, Any]) -> None:
        for field in ("rule_names", "source_predicates", "related_quantities"):
            for item in src.get(field) or []:
                if item and item not in dst[field]:
                    dst[field].append(item)

    def relation_rank(relation: dict[str, Any]) -> tuple[int, int, int, int, int, str]:
        eq_obj = relation.get("_equation_obj")
        equation_text = relation.get("equation") or ""
        if eq_obj is None or sp is None or not hasattr(eq_obj, "lhs") or not hasattr(eq_obj, "rhs"):
            return (99, 99, 99, 99, len(relation.get("rule_names") or []), equation_text)
        free_symbols = set(getattr(eq_obj.lhs, "free_symbols", set())) | set(
            getattr(eq_obj.rhs, "free_symbols", set())
        )
        return (
            len(free_symbols),
            _feedback_expr_operator_count(eq_obj.lhs) + _feedback_expr_operator_count(eq_obj.rhs),
            _feedback_expr_tree_depth(eq_obj.lhs) + _feedback_expr_tree_depth(eq_obj.rhs),
            len(equation_text),
            len(relation.get("rule_names") or []),
            equation_text,
        )

    for relation in relations:
        key = relation.get("_equation_fingerprint") or relation.get("equation") or ""
        row = merged.get(key)
        if row is None:
            merged[key] = relation
            continue
        if relation_rank(relation) < relation_rank(row):
            merge_metadata(relation, row)
            merged[key] = relation
        else:
            merge_metadata(row, relation)

    out: list[dict[str, Any]] = []
    for relation in merged.values():
        relation.pop("_equation_obj", None)
        relation.pop("_equation_fingerprint", None)
        out.append(relation)
    return out


def _format_angle_support_equation(lhs: Any, rhs: Any) -> str:
    return (
        f"{_format_angle_expr_for_feedback(lhs)}"
        f" = {_format_angle_expr_for_feedback(rhs)}"
    )


def _angle_constant_text_fast(expr: Any) -> str | None:
    if sp is None or getattr(expr, "free_symbols", set()):
        return None
    try:
        numer, denom = expr.as_numer_denom()
        if not (bool(numer.is_integer) and bool(denom.is_integer)):
            return None
        degrees = Fraction(int(numer), int(denom)) * 180
        if degrees.denominator == 1:
            return f"{degrees.numerator}\N{DEGREE SIGN}"
        return f"{degrees.numerator}/{degrees.denominator}\N{DEGREE SIGN}"
    except Exception:
        return None


def _format_angle_scalar_expr_for_feedback_fast(expr: Any) -> str:
    if sp is None:
        return str(expr)
    constant_text = _angle_constant_text_fast(expr)
    if constant_text is not None:
        return constant_text
    try:
        replacements = {
            sym: sp.Symbol(label)
            for sym in getattr(expr, "free_symbols", set())
            if (label := _angle_label_from_internal_name(getattr(sym, "name", "")))
        }
        pretty = expr.xreplace(replacements) if replacements else expr
        return sp.sstr(pretty)
    except Exception:
        return str(expr)


def _format_angle_expr_for_feedback_fast(expr: Any) -> str:
    if sp is None:
        return str(expr)
    constant_text = _angle_constant_text_fast(expr)
    if constant_text is not None:
        return constant_text
    label = _angle_label_from_internal_name(getattr(expr, "name", ""))
    if label:
        return label

    def format_inner(node: Any) -> str:
        constant = _angle_constant_text_fast(node)
        if constant is not None:
            return constant
        label_inner = _angle_label_from_internal_name(getattr(node, "name", ""))
        if label_inner:
            return label_inner
        if getattr(node, "is_Add", False):
            pieces: list[str] = []
            for idx, term in enumerate(node.as_ordered_terms()):
                negative = bool(term.could_extract_minus_sign())
                abs_term = -term if negative else term
                text = format_inner(abs_term)
                if idx == 0:
                    pieces.append(f"-{text}" if negative else text)
                else:
                    pieces.append(f" {'-' if negative else '+'} {text}")
            return "".join(pieces)
        if getattr(node, "is_Mul", False):
            coeff, rest = node.as_coeff_Mul()
            if rest == 1:
                return _format_angle_scalar_expr_for_feedback_fast(node)
            rest_text = format_inner(rest)
            if getattr(rest, "is_Add", False):
                rest_text = f"({rest_text})"
            if coeff == 1:
                return rest_text
            if coeff == -1:
                return f"-{rest_text}"
            coeff_text = _format_angle_scalar_expr_for_feedback_fast(coeff)
            return f"{coeff_text}*{rest_text}"
        if getattr(node, "is_Pow", False):
            base_text = format_inner(node.base)
            if getattr(node.base, "is_Add", False):
                base_text = f"({base_text})"
            exp_text = _format_angle_scalar_expr_for_feedback_fast(node.exp)
            return f"{base_text}^{exp_text}"
        return _format_angle_scalar_expr_for_feedback_fast(node)

    try:
        return format_inner(expr)
    except Exception:
        return str(expr)


def _format_angle_support_equation_fast(lhs: Any, rhs: Any) -> str:
    return (
        f"{_format_angle_expr_for_feedback_fast(lhs)}"
        f" = {_format_angle_expr_for_feedback_fast(rhs)}"
    )


def _format_target_angle_equation_for_feedback_fast(eq: Any, *, target_var: Any) -> str:
    solved = _solve_target_angle_expr(eq, target_var=target_var)
    if solved is not None and _angle_solved_expr_is_nice(solved):
        return (
            f"{_format_angle_expr_for_feedback_fast(target_var)}"
            f" = {_format_angle_expr_for_feedback_fast(solved)}"
        )
    if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    return _format_angle_support_equation_fast(eq.lhs, eq.rhs)


def _extract_angle_feedback_substitutions(
    *,
    equations: list[Any],
    target_var: Any,
    candidate_symbols: set[Any] | None = None,
) -> list[dict[str, Any]]:
    if sp is None:
        return []
    substitutions: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    candidate_symbols = set(candidate_symbols or ())
    max_equations = 24
    max_candidate_symbols = 16
    max_attempts = 64
    max_substitutions = 32
    attempts = 0
    candidate_symbol_subset = set(
        sorted(candidate_symbols, key=lambda sym: sym.name)[:max_candidate_symbols]
    )
    for eq in equations[:max_equations]:
        free_symbols = tuple(sorted(getattr(eq, "free_symbols", set()), key=lambda s: s.name))
        if not free_symbols:
            continue
        for lhs in free_symbols:
            if lhs == target_var:
                continue
            if candidate_symbol_subset and lhs not in candidate_symbol_subset:
                continue
            attempts += 1
            if attempts > max_attempts or len(substitutions) >= max_substitutions:
                return substitutions
            rhs = _solve_target_angle_expr(eq, target_var=lhs)
            if rhs is None:
                continue
            rhs_symbols = set(getattr(rhs, "free_symbols", set()))
            if lhs in rhs_symbols or target_var in rhs_symbols:
                continue
            if rhs_symbols:
                continue
            key = (lhs.name, str(rhs))
            if key in seen:
                continue
            seen.add(key)
            substitutions.append(
                {
                    "lhs": lhs,
                    "rhs": rhs,
                    "equation": _format_angle_support_equation(lhs, rhs),
                }
            )
    return substitutions


def _augment_angle_feedback_substitutions_with_resolved_values(
    substitutions: list[dict[str, Any]],
    *,
    resolved_values: dict[Any, Any],
    target_var: Any,
) -> list[dict[str, Any]]:
    if sp is None:
        return substitutions
    augmented = list(substitutions)
    seen = {
        (row["lhs"].name, sp.srepr(_feedback_normalize_expr(row["rhs"])))
        for row in substitutions
    }
    for lhs, rhs in resolved_values.items():
        if lhs == target_var:
            continue
        rhs = _feedback_normalize_expr(rhs)
        rhs_symbols = set(getattr(rhs, "free_symbols", set()))
        if lhs in rhs_symbols or target_var in rhs_symbols:
            continue
        key = (lhs.name, sp.srepr(rhs))
        if key in seen:
            continue
        seen.add(key)
        augmented.append(
            {
                "lhs": lhs,
                "rhs": rhs,
                "equation": _format_angle_support_equation(lhs, rhs),
            }
        )
    return augmented


def _angle_feedback_expr_score(
    expr: Any,
    *,
    resolved_symbols: set[Any],
    target_var: Any | None = None,
) -> tuple[int, int, int, int, int]:
    free_symbols = {
        sym for sym in getattr(expr, "free_symbols", set()) if sym != target_var
    }
    unresolved_symbols = {
        sym for sym in free_symbols if sym not in resolved_symbols
    }
    return (
        len(unresolved_symbols),
        len(free_symbols),
        _feedback_expr_operator_count(expr),
        _feedback_expr_tree_depth(expr),
        len(_format_angle_expr_for_feedback(expr)),
    )


def _angle_feedback_equation_score(
    lhs: Any,
    rhs: Any,
    *,
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[int, int, int, int, int]:
    free_symbols = {
        sym
        for sym in (
            set(getattr(lhs, "free_symbols", set()))
            | set(getattr(rhs, "free_symbols", set()))
        )
        if sym != target_var
    }
    unresolved_symbols = {
        sym for sym in free_symbols if sym not in resolved_symbols
    }
    return (
        len(unresolved_symbols),
        len(free_symbols),
        _feedback_expr_operator_count(lhs) + _feedback_expr_operator_count(rhs),
        _feedback_expr_tree_depth(lhs) + _feedback_expr_tree_depth(rhs),
        len(
            f"{_format_angle_expr_for_feedback(lhs)}"
            f" = {_format_angle_expr_for_feedback(rhs)}"
        ),
    )


def _angle_feedback_expr_score_fast(
    expr: Any,
    *,
    resolved_symbols: set[Any],
    target_var: Any | None = None,
) -> tuple[int, int, int, int, int]:
    free_symbols = {
        sym for sym in getattr(expr, "free_symbols", set()) if sym != target_var
    }
    unresolved_symbols = {
        sym for sym in free_symbols if sym not in resolved_symbols
    }
    return (
        len(unresolved_symbols),
        len(free_symbols),
        _feedback_expr_operator_count(expr),
        _feedback_expr_tree_depth(expr),
        len(_format_angle_expr_for_feedback_fast(expr)),
    )


def _angle_feedback_equation_score_fast(
    lhs: Any,
    rhs: Any,
    *,
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[int, int, int, int, int]:
    free_symbols = {
        sym
        for sym in (
            set(getattr(lhs, "free_symbols", set()))
            | set(getattr(rhs, "free_symbols", set()))
        )
        if sym != target_var
    }
    unresolved_symbols = {
        sym for sym in free_symbols if sym not in resolved_symbols
    }
    return (
        len(unresolved_symbols),
        len(free_symbols),
        _feedback_expr_operator_count(lhs) + _feedback_expr_operator_count(rhs),
        _feedback_expr_tree_depth(lhs) + _feedback_expr_tree_depth(rhs),
        len(_format_angle_support_equation_fast(lhs, rhs)),
    )


def _angle_feedback_rule_names_from_meta(meta: dict[str, Any] | None) -> list[str]:
    if not meta:
        return []
    names: list[str] = []
    for item in meta.get("rule_names") or [meta.get("rule_name")]:
        if item:
            text = str(item)
            if text not in names:
                names.append(text)
    for item in meta.get("source_predicates") or []:
        if item:
            text = str(item)
            if text not in names:
                names.append(text)
    return names


def _is_angle_feedback_noisy_rule_name(name: str) -> bool:
    lowered = name.lower()
    return any(
        token in lowered
        for token in (
            "same_ray_alias",
            "opp_ray_alias",
            "local_split",
            "between_same",
            "between_opp",
            "coll_numeric_topology",
        )
    )


def _is_angle_feedback_noisy_meta(meta: dict[str, Any] | None) -> bool:
    return any(
        _is_angle_feedback_noisy_rule_name(name)
        for name in _angle_feedback_rule_names_from_meta(meta)
    )


def _apply_angle_feedback_substitution_steps_fast(
    expr: Any,
    *,
    substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
    max_steps: int = 2,
) -> tuple[Any, list[str]]:
    if sp is None:
        return expr, []
    current = expr
    used_equations: list[str] = []
    for _ in range(max_steps):
        old_unresolved = _feedback_unresolved_symbols(
            current,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        old_score = _angle_feedback_expr_score_fast(
            current,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        best_choice: tuple[tuple[int, int, int, int, int], str, Any] | None = None
        for row in substitutions:
            lhs = row["lhs"]
            if lhs not in getattr(current, "free_symbols", set()):
                continue
            try:
                candidate = current.xreplace({lhs: row["rhs"]})
            except Exception:
                continue
            if candidate == current:
                continue
            new_unresolved = _feedback_unresolved_symbols(
                candidate,
                resolved_symbols=resolved_symbols,
                target_var=target_var,
            )
            if not new_unresolved.issubset(old_unresolved):
                continue
            new_score = _angle_feedback_expr_score_fast(
                candidate,
                resolved_symbols=resolved_symbols,
                target_var=target_var,
            )
            if new_score >= old_score:
                continue
            choice = (new_score, row["equation"], candidate)
            if best_choice is None or choice[:2] < best_choice[:2]:
                best_choice = choice
        if best_choice is None:
            break
        _, support_equation, current = best_choice
        if support_equation not in used_equations:
            used_equations.append(support_equation)
    return current, used_equations


def _simplify_angle_equation_for_feedback_fast(
    eq: Any,
    *,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[str | None, list[str], set[Any] | None, bool]:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None, [], None, False
    lhs = eq.lhs
    rhs = eq.rhs
    lhs_simplified, lhs_support = _apply_angle_feedback_substitution_steps_fast(
        lhs,
        substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    rhs_simplified, rhs_support = _apply_angle_feedback_substitution_steps_fast(
        rhs,
        substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    if lhs_simplified == rhs_simplified:
        return None, lhs_support + rhs_support, set(), True
    old_score = _angle_feedback_equation_score_fast(
        lhs,
        rhs,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    new_score = _angle_feedback_equation_score_fast(
        lhs_simplified,
        rhs_simplified,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    if new_score >= old_score:
        return None, [], None, False
    used_support: list[str] = []
    for support_equation in lhs_support + rhs_support:
        if support_equation not in used_support:
            used_support.append(support_equation)
    return (
        _format_angle_support_equation_fast(lhs_simplified, rhs_simplified),
        used_support,
        set(getattr(lhs_simplified, "free_symbols", set()))
        | set(getattr(rhs_simplified, "free_symbols", set())),
        False,
    )


def _simplify_target_angle_relation_for_feedback_fast(
    eq: Any,
    *,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[str | None, list[str], set[Any] | None, bool]:
    solved = _solve_target_angle_expr(eq, target_var=target_var)
    if solved is not None:
        simplified, support_equations = _apply_angle_feedback_substitution_steps_fast(
            solved,
            substitutions=support_substitutions,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        target_label = _format_angle_expr_for_feedback_fast(target_var)
        return (
            f"{target_label} = {_format_angle_expr_for_feedback_fast(simplified)}",
            support_equations,
            set(getattr(simplified, "free_symbols", set())),
            False,
        )
    return _simplify_angle_equation_for_feedback_fast(
        eq,
        support_substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )


def _angle_relation_rank_fast(
    relation: dict[str, Any],
    *,
    target_var: Any,
    resolved_symbols: set[Any],
) -> tuple[int, int, int, int, int]:
    eq_obj = relation.get("_equation_obj")
    if eq_obj is not None and hasattr(eq_obj, "lhs") and hasattr(eq_obj, "rhs"):
        symbols = (
            set(getattr(eq_obj.lhs, "free_symbols", set()))
            | set(getattr(eq_obj.rhs, "free_symbols", set()))
        )
        op_count = _feedback_expr_operator_count(eq_obj.lhs) + _feedback_expr_operator_count(eq_obj.rhs)
        depth = _feedback_expr_tree_depth(eq_obj.lhs) + _feedback_expr_tree_depth(eq_obj.rhs)
    else:
        symbols = set()
        op_count = 99
        depth = 99
    free_symbols = {sym for sym in symbols if sym != target_var}
    unresolved_symbols = {sym for sym in free_symbols if sym not in resolved_symbols}
    text = relation.get("equation") or ""
    return (
        len(unresolved_symbols),
        len(free_symbols),
        op_count,
        depth,
        len(text),
    )


def _angle_feedback_direct_equation_rank(
    eq: Any,
    *,
    meta: dict[str, Any] | None,
    target_var: Any,
) -> tuple[int, int, int, int]:
    free_symbols = {
        sym for sym in getattr(eq, "free_symbols", set()) if sym != target_var
    }
    return (
        1 if _is_angle_feedback_noisy_meta(meta) else 0,
        len(free_symbols),
        _feedback_expr_operator_count(getattr(eq, "lhs", eq))
        + _feedback_expr_operator_count(getattr(eq, "rhs", 0)),
        _feedback_expr_tree_depth(getattr(eq, "lhs", eq))
        + _feedback_expr_tree_depth(getattr(eq, "rhs", 0)),
    )


def _angle_feedback_support_equation_rank(
    eq: Any,
    *,
    meta: dict[str, Any] | None,
) -> tuple[int, int, int, int]:
    free_symbol_count = len(getattr(eq, "free_symbols", set()))
    return (
        0 if free_symbol_count == 1 else 1,
        1 if _is_angle_feedback_noisy_meta(meta) else 0,
        free_symbol_count,
        _feedback_expr_operator_count(getattr(eq, "lhs", eq))
        + _feedback_expr_operator_count(getattr(eq, "rhs", 0)),
    )


def _select_angle_feedback_subset(
    *,
    equations: list[Any],
    equation_metadata: list[dict[str, Any]],
    target_var: Any,
    max_direct_equations: int = 80,
    max_support_equations: int = 160,
    max_support_symbols: int = 24,
) -> tuple[list[int], set[Any], dict[str, Any]]:
    direct_candidates: list[int] = []
    for idx, eq in enumerate(equations):
        free_symbols = set(getattr(eq, "free_symbols", set()))
        if target_var in free_symbols and not _length_equation_is_trivial(eq):
            direct_candidates.append(idx)

    direct_candidates = sorted(
        direct_candidates,
        key=lambda idx: _angle_feedback_direct_equation_rank(
            equations[idx],
            meta=equation_metadata[idx] if idx < len(equation_metadata) else None,
            target_var=target_var,
        ),
    )
    direct_selected = direct_candidates[:max_direct_equations]

    symbol_frequency: dict[Any, int] = {}
    for idx in direct_selected:
        for sym in getattr(equations[idx], "free_symbols", set()):
            if sym == target_var:
                continue
            symbol_frequency[sym] = symbol_frequency.get(sym, 0) + 1
    support_symbols = {
        sym
        for sym, _ in sorted(
            symbol_frequency.items(),
            key=lambda item: (-item[1], item[0].name),
        )[:max_support_symbols]
    }

    support_candidates: list[int] = []
    for idx, eq in enumerate(equations):
        if idx in direct_selected:
            continue
        free_symbols = set(getattr(eq, "free_symbols", set()))
        if (
            not free_symbols
            or len(free_symbols) > 2
            or not (free_symbols & support_symbols)
            or _length_equation_is_trivial(eq)
        ):
            continue
        support_candidates.append(idx)
    support_candidates = sorted(
        support_candidates,
        key=lambda idx: _angle_feedback_support_equation_rank(
            equations[idx],
            meta=equation_metadata[idx] if idx < len(equation_metadata) else None,
        ),
    )
    support_selected = support_candidates[:max_support_equations]

    selected_indices = sorted(set(direct_selected) | set(support_selected))
    debug = {
        "direct_candidate_count": len(direct_candidates),
        "direct_selected_count": len(direct_selected),
        "support_candidate_count": len(support_candidates),
        "support_selected_count": len(support_selected),
        "support_symbol_count": len(support_symbols),
    }
    return selected_indices, support_symbols, debug


def _simplify_angle_equation_for_feedback(
    eq: Any,
    *,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[str | None, list[str], set[Any] | None, bool]:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None, [], None, False
    lhs = _feedback_normalize_expr(eq.lhs)
    rhs = _feedback_normalize_expr(eq.rhs)
    lhs_simplified, lhs_support = _apply_feedback_substitution_steps(
        lhs,
        substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    rhs_simplified, rhs_support = _apply_feedback_substitution_steps(
        rhs,
        substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    lhs_simplified = _feedback_normalize_expr(lhs_simplified)
    rhs_simplified = _feedback_normalize_expr(rhs_simplified)
    try:
        if _feedback_normalize_expr(lhs_simplified - rhs_simplified) == 0:
            return None, lhs_support + rhs_support, set(), True
    except Exception:
        pass
    try:
        simplified_eq = sp.Eq(lhs_simplified, rhs_simplified, evaluate=False)
    except Exception:
        simplified_eq = None
    if simplified_eq is not None and _length_equation_is_trivial(simplified_eq):
        return None, lhs_support + rhs_support, set(), True
    old_score = _angle_feedback_equation_score(
        lhs,
        rhs,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    new_score = _angle_feedback_equation_score(
        lhs_simplified,
        rhs_simplified,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    if new_score >= old_score:
        return None, [], None, False
    used_support: list[str] = []
    for support_equation in lhs_support + rhs_support:
        if support_equation not in used_support:
            used_support.append(support_equation)
    return (
        (
            f"{_format_angle_expr_for_feedback(lhs_simplified)}"
            f" = {_format_angle_expr_for_feedback(rhs_simplified)}"
        ),
        used_support,
        set(getattr(lhs_simplified, "free_symbols", set()))
        | set(getattr(rhs_simplified, "free_symbols", set())),
        False,
    )


def _simplify_target_angle_relation_for_feedback(
    eq: Any,
    *,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[str | None, list[str], set[Any] | None, bool]:
    solved = _solve_target_angle_expr(eq, target_var=target_var)
    if solved is not None:
        solved = _feedback_normalize_expr(solved)
        simplified, support_equations = _apply_feedback_substitution_steps(
            solved,
            substitutions=support_substitutions,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        target_label = _format_angle_expr_for_feedback(target_var)
        return (
            f"{target_label} = {_format_angle_expr_for_feedback(simplified)}",
            support_equations,
            set(getattr(simplified, "free_symbols", set())),
            False,
        )
    return _simplify_angle_equation_for_feedback(
        eq,
        support_substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )


def _target_angle_relation_display_eq_obj(eq: Any, *, target_var: Any) -> Any:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return eq
    solved = _solve_target_angle_expr(eq, target_var=target_var)
    if solved is not None:
        try:
            return sp.Eq(
                target_var,
                _feedback_normalize_expr(solved),
                evaluate=False,
            )
        except Exception:
            return eq
    return eq


def _angle_relation_equivalence_signature(
    eq: Any,
    *,
    target_var: Any,
    alias_map: dict[Any, Any],
) -> str:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    solved = _solve_target_angle_expr(eq, target_var=target_var)
    if solved is not None:
        solved = _canonicalize_feedback_expr(solved, alias_map=alias_map)
        return f"target={sp.srepr(solved)}"
    try:
        lhs = _canonicalize_feedback_expr(eq.lhs, alias_map=alias_map)
        rhs = _canonicalize_feedback_expr(eq.rhs, alias_map=alias_map)
        return _length_equation_merge_key(sp.Eq(lhs, rhs, evaluate=False))
    except Exception:
        return str(eq)


def _angle_relation_rank(
    relation: dict[str, Any],
    *,
    target_var: Any,
    resolved_symbols: set[Any],
) -> tuple[int, int, int, int, int, int]:
    eq_obj = relation.get("_equation_obj")
    if sp is None or eq_obj is None or not hasattr(eq_obj, "lhs") or not hasattr(eq_obj, "rhs"):
        text = relation.get("equation") or ""
        return (99, 99, 99, 99, 99, len(text))
    degree = 99
    try:
        for side in (eq_obj.lhs, eq_obj.rhs):
            if target_var not in getattr(side, "free_symbols", set()):
                continue
            poly = sp.Poly(sp.expand(side), target_var)
            degree = min(degree, int(poly.total_degree()))
    except Exception:
        pass
    if degree == 99:
        try:
            solved = _solve_target_angle_expr(eq_obj, target_var=target_var)
            if solved is not None:
                degree = 1
        except Exception:
            pass
    eq_score = _angle_feedback_equation_score(
        _feedback_normalize_expr(eq_obj.lhs),
        _feedback_normalize_expr(eq_obj.rhs),
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    rule_count = len(relation.get("rule_names") or [])
    return (degree, *eq_score, rule_count)


def _prune_redundant_angle_target_local_relations(
    relations: list[dict[str, Any]],
    *,
    target_var: Any,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
) -> list[dict[str, Any]]:
    alias_map = _build_feedback_alias_map(support_substitutions)
    grouped: dict[str, dict[str, Any]] = {}
    for relation in relations:
        eq_obj = relation.get("_equation_obj")
        if eq_obj is None:
            key = relation.get("equation") or ""
        else:
            key = _angle_relation_equivalence_signature(
                eq_obj,
                target_var=target_var,
                alias_map=alias_map,
            )
        best = grouped.get(key)
        if best is None:
            grouped[key] = relation
            continue
        if _angle_relation_rank(
            relation,
            target_var=target_var,
            resolved_symbols=resolved_symbols,
        ) < _angle_relation_rank(
            best,
            target_var=target_var,
            resolved_symbols=resolved_symbols,
        ):
            _merge_relation_metadata(relation, best)
            grouped[key] = relation
        else:
            _merge_relation_metadata(best, relation)
    pruned = list(grouped.values())
    for relation in pruned:
        relation.pop("_equation_obj", None)
        relation.pop("_equation_fingerprint", None)
    return pruned


def _collect_angle_target_local_relations(
    *,
    equations: list[Any],
    equation_metadata: list[dict[str, Any]],
    target_var: Any,
    support_substitutions: list[dict[str, Any]] | None = None,
    resolved_symbols: set[Any] | None = None,
    max_relations: int | None = None,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    support_substitutions = support_substitutions or []
    resolved_symbols = resolved_symbols or set()
    for eq, meta in zip(equations, equation_metadata):
        free_symbols = getattr(eq, "free_symbols", set())
        if target_var not in free_symbols or _length_equation_is_trivial(eq):
            continue
        formatted_equation = _format_target_angle_equation_for_feedback_fast(
            eq,
            target_var=target_var,
        )
        simplified_equation, simplification_support, display_symbols, became_trivial = (
            _simplify_target_angle_relation_for_feedback_fast(
                eq,
                support_substitutions=support_substitutions,
                resolved_symbols=resolved_symbols,
                target_var=target_var,
            )
        )
        if became_trivial:
            continue
        display_equation = simplified_equation or formatted_equation
        display_symbols = display_symbols or free_symbols
        unresolved_display_symbols = {
            sym
            for sym in set(display_symbols)
            if sym != target_var and sym not in resolved_symbols
        }
        if (
            _is_angle_feedback_noisy_meta(meta)
            and not simplification_support
            and len(unresolved_display_symbols) > 1
        ):
            continue
        row = merged.setdefault(
            display_equation,
            {
                "equation": display_equation,
                "simplified_equation": simplified_equation,
                "simplification_support": [],
                "rule_names": [],
                "source_predicates": [],
                "related_quantities": _angle_related_quantities_from_symbols(
                    set(display_symbols),
                    target_var=target_var,
                ),
                "_equation_obj": _target_angle_relation_display_eq_obj(
                    eq,
                    target_var=target_var,
                ),
                "_equation_fingerprint": display_equation,
                "_meta": meta,
            },
        )
        if simplified_equation and not row.get("simplified_equation"):
            row["simplified_equation"] = simplified_equation
        for support_equation in simplification_support:
            if support_equation and support_equation not in row["simplification_support"]:
                row["simplification_support"].append(support_equation)
        for rule_name in meta.get("rule_names") or [meta.get("rule_name")]:
            if rule_name and rule_name not in row["rule_names"]:
                row["rule_names"].append(rule_name)
        for predicate_name in meta.get("source_predicates", []):
            if predicate_name and predicate_name not in row["source_predicates"]:
                row["source_predicates"].append(predicate_name)
        if not row["related_quantities"]:
            row["related_quantities"] = _angle_related_quantities_from_symbols(
                set(display_symbols),
                target_var=target_var,
            )
    pruned = list(merged.values())
    pruned = sorted(
        pruned,
        key=lambda relation: _angle_relation_rank_fast(
            relation,
            target_var=target_var,
            resolved_symbols=resolved_symbols,
        ),
    )
    for relation in pruned:
        relation.pop("_meta", None)
        relation.pop("_equation_obj", None)
        relation.pop("_equation_fingerprint", None)
    if max_relations is not None:
        return pruned[:max_relations]
    return pruned


def _filter_generic_angle_feedback_relations(
    relations: list[dict[str, Any]],
    *,
    keep_pure_triangle_sum: bool = False,
) -> list[dict[str, Any]]:
    def is_pure_triangle_sum(relation: dict[str, Any]) -> bool:
        rule_names = [str(item) for item in relation.get("rule_names") or [] if item]
        source_predicates = [
            str(item) for item in relation.get("source_predicates") or [] if item
        ]
        if rule_names and any(name != "triangle_sum" for name in rule_names):
            return False
        if source_predicates and any(name != "triangle_sum" for name in source_predicates):
            return False
        return bool(rule_names or source_predicates)

    if keep_pure_triangle_sum:
        return relations
    if not any(not is_pure_triangle_sum(relation) for relation in relations):
        return relations
    return [relation for relation in relations if not is_pure_triangle_sum(relation)]

def _extract_length_feedback_substitutions(
    *,
    equations: list[Any],
    target_var: Any,
) -> list[dict[str, Any]]:
    if sp is None:
        return []
    substitutions: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for eq in equations:
        free_symbols = tuple(sorted(getattr(eq, "free_symbols", set()), key=lambda s: s.name))
        if not free_symbols:
            continue
        for lhs in free_symbols:
            if lhs == target_var:
                continue
            rhs = _solve_target_length_expr(eq, target_var=lhs)
            if rhs is None:
                continue
            if _is_symbolic_zero_branch_solution(
                eq,
                target_var=lhs,
                solved_expr=rhs,
            ):
                continue
            rhs = _feedback_normalize_expr(rhs)
            rhs_symbols = set(getattr(rhs, "free_symbols", set()))
            if lhs in rhs_symbols or target_var in rhs_symbols:
                continue
            if not _is_simple_feedback_support_expr(rhs):
                continue
            key = (lhs.name, sp.srepr(rhs))
            if key in seen:
                continue
            seen.add(key)
            substitutions.append(
                {
                    "lhs": lhs,
                    "rhs": rhs,
                    "equation": _format_feedback_support_equation(lhs, rhs),
                }
            )
    return substitutions


def _compute_feedback_resolved_values(
    substitutions: list[dict[str, Any]],
) -> dict[Any, Any]:
    if sp is None:
        return {}
    resolved_values: dict[Any, Any] = {}
    changed = True
    while changed:
        changed = False
        for row in substitutions:
            lhs = row["lhs"]
            rhs = row["rhs"]
            try:
                rhs = _feedback_normalize_expr(rhs.xreplace(resolved_values))
            except Exception:
                rhs = _feedback_normalize_expr(rhs)
            if getattr(rhs, "free_symbols", set()) - set(resolved_values):
                continue
            prev = resolved_values.get(lhs)
            if prev != rhs:
                resolved_values[lhs] = rhs
                changed = True
    return resolved_values


def _compute_feedback_resolved_symbols(
    substitutions: list[dict[str, Any]],
) -> set[Any]:
    return set(_compute_feedback_resolved_values(substitutions))


def _augment_feedback_substitutions_with_resolved_values(
    substitutions: list[dict[str, Any]],
    *,
    resolved_values: dict[Any, Any],
    target_var: Any,
) -> list[dict[str, Any]]:
    if sp is None:
        return substitutions
    augmented = list(substitutions)
    seen = {
        (row["lhs"].name, sp.srepr(_feedback_normalize_expr(row["rhs"])))
        for row in substitutions
    }
    for lhs, rhs in resolved_values.items():
        if lhs == target_var:
            continue
        rhs = _feedback_normalize_expr(rhs)
        rhs_symbols = set(getattr(rhs, "free_symbols", set()))
        if lhs in rhs_symbols or target_var in rhs_symbols:
            continue
        key = (lhs.name, sp.srepr(rhs))
        if key in seen:
            continue
        seen.add(key)
        augmented.append(
            {
                "lhs": lhs,
                "rhs": rhs,
                "equation": _format_feedback_support_equation(lhs, rhs),
            }
        )
    return augmented


def _apply_feedback_substitution_steps(
    expr: Any,
    *,
    substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
    max_steps: int = 2,
) -> tuple[Any, list[str]]:
    if sp is None:
        return expr, []
    current = _feedback_normalize_expr(expr)
    used_equations: list[str] = []
    for _ in range(max_steps):
        old_unresolved = _feedback_unresolved_symbols(
            current,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        old_score = _feedback_expr_score(
            current,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        best_choice: tuple[tuple[int, int, int, int, int], str, Any] | None = None
        for row in substitutions:
            lhs = row["lhs"]
            if lhs not in getattr(current, "free_symbols", set()):
                continue
            try:
                candidate = _feedback_normalize_expr(current.xreplace({lhs: row["rhs"]}))
            except Exception:
                continue
            try:
                unchanged = _feedback_normalize_expr(candidate - current) == 0
            except Exception:
                unchanged = candidate == current
            if unchanged:
                continue
            new_unresolved = _feedback_unresolved_symbols(
                candidate,
                resolved_symbols=resolved_symbols,
                target_var=target_var,
            )
            if not new_unresolved.issubset(old_unresolved):
                continue
            new_score = _feedback_expr_score(
                candidate,
                resolved_symbols=resolved_symbols,
                target_var=target_var,
            )
            if new_score >= old_score:
                continue
            choice = (new_score, row["equation"], candidate)
            if best_choice is None or choice[:2] < best_choice[:2]:
                best_choice = choice
        if best_choice is None:
            break
        _, support_equation, current = best_choice
        if support_equation not in used_equations:
            used_equations.append(support_equation)
    return current, used_equations


def _feedback_equation_score(
    lhs: Any,
    rhs: Any,
    *,
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[int, int, int, int, int]:
    free_symbols = {
        sym
        for sym in (
            set(getattr(lhs, "free_symbols", set()))
            | set(getattr(rhs, "free_symbols", set()))
        )
        if sym != target_var
    }
    unresolved_symbols = {
        sym for sym in free_symbols if sym not in resolved_symbols
    }
    return (
        len(unresolved_symbols),
        len(free_symbols),
        _feedback_expr_operator_count(lhs) + _feedback_expr_operator_count(rhs),
        _feedback_expr_tree_depth(lhs) + _feedback_expr_tree_depth(rhs),
        len(
            f"{_format_length_expr_for_feedback(lhs)}"
            f" = {_format_length_expr_for_feedback(rhs)}"
        ),
    )


def _simplify_length_equation_for_feedback(
    eq: Any,
    *,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[str | None, list[str], set[Any] | None, bool]:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None, [], None, False
    lhs = _feedback_normalize_expr(eq.lhs)
    rhs = _feedback_normalize_expr(eq.rhs)
    lhs_simplified, lhs_support = _apply_feedback_substitution_steps(
        lhs,
        substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    rhs_simplified, rhs_support = _apply_feedback_substitution_steps(
        rhs,
        substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    lhs_simplified = _feedback_normalize_expr(lhs_simplified)
    rhs_simplified = _feedback_normalize_expr(rhs_simplified)
    lhs_simplified, rhs_simplified = _cancel_common_feedback_symbol_factors(
        lhs_simplified,
        rhs_simplified,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    lhs_simplified = _normalize_length_expr_for_feedback(lhs_simplified)
    rhs_simplified = _normalize_length_expr_for_feedback(rhs_simplified)
    try:
        if _feedback_normalize_expr(lhs_simplified - rhs_simplified) == 0:
            return None, lhs_support + rhs_support, set(), True
    except Exception:
        pass
    try:
        simplified_eq = sp.Eq(lhs_simplified, rhs_simplified, evaluate=False)
    except Exception:
        simplified_eq = None
    if simplified_eq is not None and _length_equation_is_trivial(simplified_eq):
        return None, lhs_support + rhs_support, set(), True
    old_score = _feedback_equation_score(
        lhs,
        rhs,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    new_score = _feedback_equation_score(
        lhs_simplified,
        rhs_simplified,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    if simplified_eq is not None:
        target_solved = _solve_target_length_expr_for_feedback(
            simplified_eq,
            target_var=target_var,
        )
        if target_solved is not None:
            target_solved = _normalize_length_expr_for_feedback(target_solved)
            target_score = _feedback_equation_score(
                target_var,
                target_solved,
                resolved_symbols=resolved_symbols,
                target_var=target_var,
            )
            if target_score < new_score:
                used_support: list[str] = []
                for support_equation in lhs_support + rhs_support:
                    if support_equation not in used_support:
                        used_support.append(support_equation)
                return (
                    (
                        f"{_format_length_expr_for_feedback(target_var)}"
                        f" = {_format_length_expr_for_feedback(target_solved)}"
                    ),
                    used_support,
                    set(getattr(target_solved, "free_symbols", set())),
                    False,
                )
    if new_score >= old_score:
        return None, [], None, False
    used_support: list[str] = []
    for support_equation in lhs_support + rhs_support:
        if support_equation not in used_support:
            used_support.append(support_equation)
    return (
        (
            f"{_format_length_expr_for_feedback(lhs_simplified)}"
            f" = {_format_length_expr_for_feedback(rhs_simplified)}"
        ),
        used_support,
        set(getattr(lhs_simplified, "free_symbols", set()))
        | set(getattr(rhs_simplified, "free_symbols", set())),
        False,
    )


def _simplify_target_relation_for_feedback(
    eq: Any,
    *,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
    peer_substitutions: list[dict[str, Any]] | None = None,
) -> tuple[str | None, list[str], set[Any] | None, bool]:
    solved = _solve_target_length_expr_for_feedback(eq, target_var=target_var)
    if solved is not None:
        solved = _normalize_length_expr_for_feedback(solved)
        simplified, support_equations = _apply_feedback_substitution_steps(
            solved,
            substitutions=support_substitutions,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        simplified = _normalize_length_expr_for_feedback(simplified)
        if peer_substitutions:
            free_symbols = {
                sym for sym in getattr(simplified, "free_symbols", set()) if sym != target_var
            }
            if len(free_symbols) > 1 or _feedback_expr_operator_count(simplified) > 0:
                peer_simplified, peer_support = _apply_feedback_substitution_steps(
                    simplified,
                    substitutions=peer_substitutions,
                    resolved_symbols=resolved_symbols,
                    target_var=target_var,
                )
                if peer_simplified != simplified:
                    if target_var in getattr(peer_simplified, "free_symbols", set()):
                        try:
                            peer_eq = sp.Eq(
                                target_var,
                                peer_simplified,
                                evaluate=False,
                            )
                        except Exception:
                            peer_eq = None
                        if peer_eq is not None:
                            resolved_peer = _solve_target_length_expr_for_feedback(
                                peer_eq,
                                target_var=target_var,
                            )
                            if (
                                resolved_peer is not None
                                and target_var
                                not in getattr(resolved_peer, "free_symbols", set())
                            ):
                                peer_simplified = _normalize_length_expr_for_feedback(
                                    resolved_peer
                                )
                    if target_var not in getattr(peer_simplified, "free_symbols", set()):
                        simplified = _normalize_length_expr_for_feedback(peer_simplified)
                        for support_equation in peer_support:
                            if support_equation not in support_equations:
                                support_equations.append(support_equation)
        original_score = _feedback_expr_score(
            solved,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        simplified_score = _feedback_expr_score(
            simplified,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        if simplified_score < original_score:
            target_label = _format_length_expr_for_feedback(target_var)
            return (
                f"{target_label} = {_format_length_expr_for_feedback(simplified)}",
                support_equations,
                set(getattr(simplified, "free_symbols", set())),
                False,
            )
    return _simplify_length_equation_for_feedback(
        eq,
        support_substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )


def _collect_target_local_relations(
    *,
    equations: list[Any],
    equation_metadata: list[dict[str, Any]],
    target_var: Any,
    support_substitutions: list[dict[str, Any]] | None = None,
    resolved_symbols: set[Any] | None = None,
) -> list[dict[str, Any]]:
    return collect_feedback_target_local_relations(
        equations=equations,
        equation_metadata=equation_metadata,
        target_var=target_var,
        support_substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
    )
    merged: dict[str, dict[str, Any]] = {}
    support_substitutions = support_substitutions or []
    resolved_symbols = resolved_symbols or set()
    for eq, meta in zip(equations, equation_metadata):
        free_symbols = getattr(eq, "free_symbols", set())
        if (
            target_var not in free_symbols
            or _length_equation_is_trivial(eq)
            or _is_non_informative_target_factor_relation(
                eq,
                target_var=target_var,
            )
        ):
            continue
        formatted_equation = _format_target_length_equation_for_feedback(
            eq, target_var=target_var
        )
        simplified_equation, simplification_support, display_symbols, became_trivial = (
            _simplify_target_relation_for_feedback(
                eq,
                support_substitutions=support_substitutions,
                resolved_symbols=resolved_symbols,
                target_var=target_var,
            )
        )
        if became_trivial:
            continue
        display_symbols = display_symbols or free_symbols
        key = simplified_equation or formatted_equation
        row = merged.setdefault(
            key,
            {
                "equation": formatted_equation,
                "simplified_equation": simplified_equation,
                "simplification_support": [],
                "rule_names": [],
                "source_predicates": [],
                "related_quantities": _length_related_quantities_from_symbols(
                    set(display_symbols),
                    target_var=target_var,
                ),
                "_equation_obj": _target_relation_display_eq_obj(
                    eq,
                    target_var=target_var,
                ),
            },
        )
        if simplified_equation and not row.get("simplified_equation"):
            row["simplified_equation"] = simplified_equation
        for support_equation in simplification_support:
            if support_equation and support_equation not in row["simplification_support"]:
                row["simplification_support"].append(support_equation)
        for rule_name in meta.get("rule_names") or [meta.get("rule_name")]:
            if rule_name and rule_name not in row["rule_names"]:
                row["rule_names"].append(rule_name)
        for predicate_name in meta.get("source_predicates", []):
            if predicate_name and predicate_name not in row["source_predicates"]:
                row["source_predicates"].append(predicate_name)
        if not row["related_quantities"]:
            row["related_quantities"] = _length_related_quantities_from_symbols(
                set(display_symbols),
                target_var=target_var,
            )
    return _prune_redundant_target_local_relations(
        list(merged.values()),
        target_var=target_var,
        support_substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
    )


def _inv_trig_expr(name: str, value: Any) -> str:
    token = _length_token(length_expr_to_sympy(value))
    if name == "cosconst":
        return f"arccos({token})"
    if name == "sinconst":
        return f"arcsin({token})"
    return f"arctan({token})"


@dataclass(frozen=True)
class _CandidatePredicate:
    NAME: str


@dataclass(frozen=True)
class _TrigCandidateStatement:
    pred_name: str
    a: Point
    b: Point
    c: Point
    value: Any

    @property
    def predicate(self) -> _CandidatePredicate:
        return _CandidatePredicate(self.pred_name)

    @property
    def args(self) -> tuple[Point, Point, Point, Any]:
        return (self.a, self.b, self.c, self.value)

    def to_str(self) -> str:
        return (
            f"{self.pred_name} {self.a.name} {self.b.name} {self.c.name} "
            f"{_length_token(self.value)}"
        )


def _trig_value_expr(value: Any) -> Any:
    if sp is None:
        return value
    if isinstance(value, Fraction):
        return sp.Rational(value.numerator, value.denominator)
    return sp.simplify(value)


def _trig_value_key(value: Any) -> tuple[Any, ...]:
    if isinstance(value, Fraction):
        return ("fraction", value.numerator, value.denominator)
    if sp is not None:
        return ("expr", sp.sstr(sp.simplify(value)))
    return ("raw", str(value))


def _is_topological_angle_fraction(angle: Fraction) -> bool:
    normalized = Fraction(angle.numerator, angle.denominator)
    return normalized in {Fraction(0, 1), Fraction(1, 2), Fraction(1, 1)}


def _is_degenerate_trig_value(pred_name: str, value: Any) -> bool:
    if pred_name == "tanconst":
        return value == 0
    if pred_name in {"cosconst", "sinconst"}:
        return value in {0, 1, -1}
    return False


def _special_angle_trig_values(angle: Fraction) -> list[tuple[str, Any]]:
    if sp is None:
        return []
    angle = Fraction(angle.numerator, angle.denominator)
    if angle == Fraction(1, 6):
        return [
            ("sinconst", sp.Rational(1, 2)),
            ("cosconst", sp.sqrt(3) / 2),
            ("tanconst", sp.sqrt(3) / 3),
        ]
    if angle == Fraction(1, 4):
        return [
            ("sinconst", sp.sqrt(2) / 2),
            ("cosconst", sp.sqrt(2) / 2),
            ("tanconst", sp.Rational(1, 1)),
        ]
    if angle == Fraction(1, 3):
        return [
            ("sinconst", sp.sqrt(3) / 2),
            ("cosconst", sp.Rational(1, 2)),
            ("tanconst", sp.sqrt(3)),
        ]
    return []


def _angle_trig_values(angle: Fraction) -> list[tuple[str, Any]]:
    if _is_topological_angle_fraction(angle):
        return []
    values = list(_special_angle_trig_values(angle))
    if sp is None:
        return values
    angle_expr = sp.pi * sp.Rational(angle.numerator, angle.denominator)
    general = (
        ("sinconst", sp.sin(angle_expr)),
        ("cosconst", sp.cos(angle_expr)),
        ("tanconst", sp.tan(angle_expr)),
    )
    seen = {
        (
            pred_name,
            *_trig_value_key(value),
        )
        for pred_name, value in values
    }
    for pred_name, value in general:
        simplified = sp.simplify(value)
        if simplified in (sp.zoo, sp.oo, -sp.oo):
            continue
        key = (pred_name, *_trig_value_key(simplified))
        if key in seen:
            continue
        seen.add(key)
        values.append((pred_name, simplified))
    return values


@dataclass
class NumericSolveResult:
    inserted_statement: Optional[Statement]
    dependency: Optional[Dependency]
    debug: dict[str, Any]


@dataclass
class LengthLookup:
    value: Optional[Any]
    statement: Optional[Statement]
    reason: Optional[str]
    sub_debug: Optional[dict[str, Any]]


@dataclass
class LengthMessagePassingAttempt:
    report: dict[str, Any]
    target_value: Optional[Any]
    seg_values: dict[tuple[str, str], Any]
    solved_values: dict[Any, Any]
    dependencies: list[Statement] | None = None


@dataclass
class RatioMessagePassingAttempt:
    report: dict[str, Any]
    ratio_value: Optional[Any]
    dependencies: list[Statement]


@dataclass(frozen=True)
class TangentCandidate:
    center: Point
    tangent_point: Point
    line_point: Point
    dependencies: tuple[Statement, ...]
    source: str


@dataclass(frozen=True)
class SecantCandidate:
    center: Point
    a: Point
    b: Point
    external: Point
    dependencies: tuple[Statement, ...]
    source: str


class NumericGoalSolver:
    def __init__(self, proof_state, problem, goals, config):
        self.proof_state = proof_state
        self.problem = problem
        self.goals = goals
        self.config = config or {}
        self.proof_state.dep_graph.use_visual_segments = bool(
            self.config.get(
                "use_visual_segments",
                getattr(self.proof_state.dep_graph, "use_visual_segments", True),
            )
        )
        self.debug_enabled = bool(self.config.get("numeric_debug", False))
        self.max_hops = int(self.config.get("numeric_max_neighbor_hops", 2))
        self.use_sympy = bool(self.config.get("numeric_use_sympy", True))
        self.allow_writeback = bool(self.config.get("numeric_writeback", False))
        self.allow_symbolic_feedback = bool(
            self.config.get("numeric_symbolic_feedback", False)
        )

    def solve_all_compute_goals(self) -> list[NumericSolveResult]:
        results: list[NumericSolveResult] = []
        for goal in self.goals:
            if goal.predicate.NAME not in {
                "lcompute",
                "rcompute",
                "acompute",
                "angle3_compute",
            "scompute",
            "scompute_affine",
            "pcompute",
            "radius_compute",
            "circumference_compute",
            "arc_measure_compute",
            "arc_length_compute",
            "cos_compute",
            "sin_compute",
            "tan_compute",
            "length_affine",
                "angle3_affine",
                "area3_affine",
            }:
                continue
            results.append(self.solve_goal(goal))
        return results

    def solve_goal(self, goal: Statement) -> NumericSolveResult:
        if goal.predicate.NAME == "lcompute":
            return self._solve_lcompute(goal)
        if goal.predicate.NAME == "rcompute":
            return self._solve_rcompute(goal)
        if goal.predicate.NAME == "acompute":
            return self._solve_acompute(goal)
        if goal.predicate.NAME == "angle3_compute":
            return self._solve_angle3_compute(goal)
        if goal.predicate.NAME == "scompute":
            return self._solve_scompute(goal)
        if goal.predicate.NAME == "scompute_affine":
            return self._solve_scompute_affine(goal)
        if goal.predicate.NAME == "pcompute":
            return self._solve_pcompute(goal)
        if goal.predicate.NAME == "radius_compute":
            return self._solve_radius_compute(goal)
        if goal.predicate.NAME == "circumference_compute":
            return self._solve_circumference_compute(goal)
        if goal.predicate.NAME == "arc_measure_compute":
            return self._solve_arc_measure_compute(goal)
        if goal.predicate.NAME == "arc_length_compute":
            return self._solve_arc_length_compute(goal)
        if goal.predicate.NAME in {"cos_compute", "sin_compute", "tan_compute"}:
            return self._solve_trig_compute(goal)
        if goal.predicate.NAME == "length_affine":
            return self._solve_affine_goal(goal, system_name="length_affine")
        if goal.predicate.NAME == "angle3_affine":
            return self._solve_affine_goal(goal, system_name="angle3_affine")
        if goal.predicate.NAME == "area3_affine":
            return self._solve_affine_goal(goal, system_name="area3_affine")
        return NumericSolveResult(
            inserted_statement=None,
            dependency=None,
            debug={
                "goal": goal.to_str(),
                "goal_type": goal.predicate.NAME,
                "method": "unsupported",
                "unsupported_reason": "unsupported_goal_kind",
                "solved": False,
            },
        )

    def _make_reason(
        self, goal: Statement, method: str, debug_payload: dict[str, Any]
    ) -> str:
        payload = ",".join(f"{k}={v}" for k, v in sorted(debug_payload.items()))
        return f"{NUMERIC_COMPUTE}|goal={goal.to_str()}|method={method}|{payload}"

    def _mark_strict(self, debug: dict[str, Any], strict: bool, reason: str | None = None) -> None:
        debug["strict_validation"] = strict
        if reason:
            debug["strict_validation_reason"] = reason

    def _is_trusted_formula_sconst(
        self,
        tokens: tuple[str, ...],
        method: str | None,
        debug: dict[str, Any],
    ) -> bool:
        if len(tokens) < 2 or tokens[0] != "sconst":
            return False
        if debug.get("strict_validation") is False:
            return False
        trusted_methods = {
            "area_relations",
            "triangle_base_height",
            "triangle_heron",
            "triangle_inradius_area",
            "triangle_sine_area",
            "rectangle_formula",
            "square_formula",
            "parallelogram_formula",
            "parallelogram_sine_formula",
            "trapezoid_formula",
            "kite_diagonals",
            "regular_polygon_side_formula",
            "regular_polygon_circumradius_formula",
            "regular_polygon_apothem_formula",
            "regular_polygon_apothem_only_formula",
            "polygon_triangulation",
        }
        return str(method or "") in trusted_methods

    def _remember_committed_constant_statement(self, stmt: Statement) -> None:
        if sp is None:
            return
        name = stmt.predicate.NAME
        try:
            if name == "lconst":
                a, b, value = stmt.args
                stmt.dep_graph.ar.length_system.remember_known_value(
                    _length_system_symbol(_seg_key(a, b)),
                    length_expr_to_sympy(value),
                    committed=True,
                )
            elif name == "l2const":
                a, b, value = stmt.args
                root_value = sp.simplify(sp.sqrt(length_expr_to_sympy(value)))
                if self._is_positive_real_expr(root_value):
                    stmt.dep_graph.ar.length_system.remember_known_value(
                        _length_system_symbol(_seg_key(a, b)),
                        root_value,
                        committed=True,
                    )
            elif name == "angle3_const":
                a, b, c, value = stmt.args
                stmt.dep_graph.ar.angle3_system.remember_known_value(
                    stmt.dep_graph.ar.angle3_system.symbol_for_points(a, b, c),
                    sp.Rational(value.numerator, value.denominator),
                    committed=True,
                )
            elif name == "angle3_value":
                a, b, c, value = stmt.args
                if not getattr(value, "free_symbols", set()):
                    stmt.dep_graph.ar.angle3_system.remember_known_value(
                        stmt.dep_graph.ar.angle3_system.symbol_for_points(a, b, c),
                        value,
                        committed=True,
                    )
            elif name == "sconst" and stmt.args[0] == "triangle" and len(stmt.args) == 5:
                a, b, c, value = stmt.args[1:]
                stmt.dep_graph.ar.area3_system.remember_known_value(
                    stmt.dep_graph.ar.area3_system.symbol_for_points(a, b, c),
                    length_expr_to_sympy(value),
                    committed=True,
                )
        except Exception:
            return

    def _want_premise_support(self) -> bool:
        return bool(self.config.get("llm_include_premises", False))

    def _numeric_trace_enabled(self) -> bool:
        explicit = os.getenv("GENESISGEO_SOLVE_GOAL_TRACE")
        if explicit is not None:
            return explicit != "0"
        return os.getenv("GENESISGEO_RUNNER_PHASE_LOG") is not None

    def _trace_jsonable(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): self._trace_jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self._trace_jsonable(v) for v in value]
        return value

    def _write_numeric_trace(
        self, event: str, goal: Statement | None, **payload: Any
    ) -> None:
        if not self._numeric_trace_enabled():
            return
        problem_path = getattr(self.proof_state, "problem_path", None)
        if problem_path is None:
            return
        try:
            trace_path = Path(problem_path) / "solve_goal_trace.jsonl"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "event": event,
                "time": time.time(),
                "perf_time": time.perf_counter(),
                "goal": goal.to_str() if goal is not None else None,
                "graph_size": len(self.proof_state.dep_graph.hyper_graph),
            }
            record.update(payload)
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(self._trace_jsonable(record), ensure_ascii=False) + "\n")
                fh.flush()
        except Exception:
            return

    def _base_support_rule_priority(self, rule_name: str | None) -> tuple[int, str]:
        name = str(rule_name or "")
        for prefix in ("promoted::", "angle_closure::", "length_closure::"):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        priority = {
            "right_triangle_trig": 0,
            "pythagorean": 1,
            "hypotenuse_midpoint": 2,
            "circle_radius": 3,
            "midp": 4,
            "coll_between": 5,
            "coll_between_numeric": 5,
            "length_affine": 6,
            "lconst": 7,
            "cong": 8,
            "rconst": 9,
            "angle3_affine": 10,
            "triangle_sum": 11,
            "same_ray_alias": 12,
            "opp_ray_alias": 13,
        }
        return priority.get(name, 100), name

    def _primary_support_metadata(self, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not rows:
            return None
        return min(
            rows,
            key=lambda row: (
                *self._base_support_rule_priority(row.get("rule_name")),
                len(row.get("dependencies", [])),
                str(row.get("equation", "")),
            ),
        )

    def _build_local_affine_support(
        self,
        *,
        system_name: str,
        expr: Any,
        equations: list[Any],
        equation_metadata: list[dict[str, Any]],
        equation_dependency_lists: list[list[Statement]],
        known_values: dict[Any, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._want_premise_support():
            return {
                "support_equation_keys": [],
                "support_dependencies": [],
                "support_equation_metadata": [],
                "primary_equation_metadata": None,
            }
        if sp is None:
            return {
                "support_equation_keys": [],
                "support_dependencies": [],
                "support_equation_metadata": [],
                "primary_equation_metadata": None,
            }
        local_system = AffineEquationSystem(system_name)
        metadata_by_key: dict[str, dict[str, Any]] = {}
        for idx, (eq, meta, dep_list) in enumerate(
            zip(equations, equation_metadata, equation_dependency_lists)
        ):
            if _is_boolean_relation(eq) or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
                continue
            free_symbols = tuple(sorted(eq.free_symbols, key=lambda s: s.name))
            try:
                poly = sp.Poly(sp.expand(eq.lhs - eq.rhs), *free_symbols) if free_symbols else None
            except Exception:
                continue
            if poly is not None and poly.total_degree() > 1:
                continue
            deps = tuple(dict.fromkeys(dep_list))
            canonical_key = f"{system_name}_support::{idx}::{sp.srepr(sp.expand(eq.lhs - eq.rhs))}"
            record = EquationRecord(
                eq=eq,
                kind=system_name if system_name in {"length_affine", "ratio_log_affine", "angle3_affine", "area3_affine"} else "residual",
                source_rule=meta.get("rule_name", system_name),
                source_predicates=tuple(meta.get("source_predicates", [])),
                dependencies=deps,
                free_symbols=free_symbols,
                canonical_key=canonical_key,
            )
            if local_system.add_equation(record):
                metadata_by_key[canonical_key] = {
                    "equation_key": canonical_key,
                    "equation": str(eq),
                    "rule_name": meta.get("rule_name", system_name),
                    "source_predicates": list(meta.get("source_predicates", [])),
                    "dependencies": [stmt.to_str() for stmt in deps],
                }
        if known_values:
            target_symbols = set()
            try:
                target_symbols = set(getattr(expr, "free_symbols", set()))
            except Exception:
                target_symbols = set()
            filtered_known_values = {
                sym: value for sym, value in known_values.items() if sym not in target_symbols
            }
            if filtered_known_values:
                local_system.substitute_knowns(filtered_known_values)
        query = local_system.solve_expr(expr, include_support=True)
        support_metadata = [
            metadata_by_key[key]
            for key in query.support_equation_keys
            if key in metadata_by_key
        ]
        return {
            "support_equation_keys": list(query.support_equation_keys),
            "support_dependencies": [stmt.to_str() for stmt in query.support_dependencies],
            "support_equation_metadata": support_metadata,
            "primary_equation_metadata": self._primary_support_metadata(support_metadata),
        }

    def _insert_statement(
        self,
        goal: Statement,
        method: str,
        tokens: tuple[str, ...],
        dependencies: list[Statement],
        debug: dict[str, Any],
    ) -> NumericSolveResult:
        dep_graph = self.proof_state.dep_graph
        stmt = Statement.from_tokens(tokens, dep_graph)
        if stmt is None:
            debug["unsupported_reason"] = "inserted_predicate_parse_failed"
            debug["solved"] = False
            return NumericSolveResult(None, None, debug)

        debug["candidate_predicate"] = stmt.to_str()
        if not self.allow_writeback:
            if debug.get("strict_validation") is not False:
                self._remember_committed_constant_statement(stmt)
            debug["inserted_predicate"] = None
            debug["reference_only"] = True
            debug["writeback_enabled"] = False
            debug["solved"] = True
            return NumericSolveResult(None, None, debug)
        if (
            debug.get("strict_validation") is False
            and not bool(self.config.get("numeric_allow_non_strict_writeback", False))
        ):
            debug["inserted_predicate"] = None
            debug["reference_only"] = True
            debug["writeback_enabled"] = False
            debug["writeback_blocked_reason"] = debug.get(
                "strict_validation_reason", "non_strict_numeric_result"
            )
            debug["solved"] = True
            return NumericSolveResult(None, None, debug)

        reason = self._make_reason(
            goal,
            method,
            {
                "answer": debug.get("answer"),
                "goal_type": debug.get("goal_type"),
            },
        )
        dep = Dependency.mk(stmt, reason, tuple(dependencies))
        if stmt not in dep_graph.hyper_graph:
            try:
                trusted_formula = self._is_trusted_formula_sconst(tokens, method, debug)
                if trusted_formula:
                    dep_graph.check_numerical[stmt] = True
                dep.add(skip_numerical_check=trusted_formula)
            except Exception as exc:
                debug["unsupported_reason"] = "inserted_predicate_numerically_false"
                debug["insert_error"] = str(exc)
                debug["solved"] = False
                return NumericSolveResult(None, None, debug)
        else:
            dep = dep_graph.hyper_graph[stmt]

        debug["inserted_predicate"] = stmt.to_str()
        debug["reference_only"] = False
        debug["writeback_enabled"] = True
        debug["solved"] = True
        return NumericSolveResult(stmt, dep, debug)

    def _insert_exact_statement(
        self,
        *,
        goal: Statement,
        method: str,
        tokens: tuple[str, ...],
        dependencies: list[Statement],
        debug: dict[str, Any],
    ) -> NumericSolveResult:
        dep_graph = self.proof_state.dep_graph
        stmt = Statement.from_tokens(tokens, dep_graph)
        if stmt is None:
            debug["unsupported_reason"] = "inserted_predicate_parse_failed"
            debug["solved"] = False
            return NumericSolveResult(None, None, debug)
        debug["candidate_predicate"] = stmt.to_str()
        if not self.allow_writeback:
            if debug.get("strict_validation") is not False:
                self._remember_committed_constant_statement(stmt)
            debug["method"] = method
            debug["inserted_predicate"] = None
            debug["reference_only"] = True
            debug["writeback_enabled"] = False
            debug["solved"] = True
            return NumericSolveResult(None, None, debug)
        if (
            debug.get("strict_validation") is False
            and not bool(self.config.get("numeric_allow_non_strict_writeback", False))
        ):
            debug["method"] = method
            debug["inserted_predicate"] = None
            debug["reference_only"] = True
            debug["writeback_enabled"] = False
            debug["writeback_blocked_reason"] = debug.get(
                "strict_validation_reason", "non_strict_numeric_result"
            )
            debug["solved"] = True
            return NumericSolveResult(None, None, debug)
        reason = self._make_reason(
            goal,
            method,
            {
                "answer": debug.get("answer"),
                "goal_type": debug.get("goal_type"),
            },
        )
        dep = Dependency.mk(stmt, reason, tuple(dependencies))
        if stmt not in dep_graph.hyper_graph:
            try:
                trusted_formula = self._is_trusted_formula_sconst(tokens, method, debug)
                if trusted_formula:
                    dep_graph.check_numerical[stmt] = True
                dep.add(skip_numerical_check=trusted_formula)
            except Exception as exc:
                debug["unsupported_reason"] = "inserted_predicate_numerically_false"
                debug["insert_error"] = str(exc)
                debug["solved"] = False
                return NumericSolveResult(None, None, debug)
        else:
            dep = dep_graph.hyper_graph[stmt]
        debug["method"] = method
        debug["inserted_predicate"] = stmt.to_str()
        debug["reference_only"] = False
        debug["writeback_enabled"] = True
        debug["solved"] = True
        return NumericSolveResult(stmt, dep, debug)

    def _is_positive_real_expr(self, value: Any) -> bool:
        if sp is None:
            try:
                return float(value) > 0
            except Exception:
                return False
        value = sp.simplify(value)
        if value.free_symbols:
            return False
        if value.is_real is False:
            return False
        try:
            return float(value) > 0
        except Exception:
            return False

    def _unique_symbolic_values(
        self, sols: list[dict[Any, Any]], symbols: list[Any]
    ) -> dict[Any, Any]:
        unique: dict[Any, Any] = {}
        if sp is None or not sols:
            return unique
        for sym in symbols:
            values: list[Any] = []
            complete = True
            for sol in sols:
                if sym not in sol:
                    complete = False
                    break
                value = sp.simplify(sol[sym])
                if not self._is_positive_real_expr(value):
                    complete = False
                    break
                values.append(value)
            if not complete or not values:
                continue
            first = values[0]
            if all(sp.simplify(v - first) == 0 for v in values[1:]):
                unique[sym] = sp.simplify(first)
        return unique

    def _insert_algebraic_feedback_statement(
        self,
        *,
        goal: Statement,
        tokens: tuple[str, ...],
        dependencies: list[Statement],
        debug: dict[str, Any],
    ) -> bool:
        dep_graph = self.proof_state.dep_graph
        stmt = Statement.from_tokens(tokens, dep_graph)
        if stmt is None or stmt in dep_graph.hyper_graph:
            return False
        reason = self._make_reason(
            goal,
            "algebraic_feedback",
            {"derived": " ".join(tokens)},
        )
        dep = Dependency.mk(stmt, reason, tuple(dependencies))
        try:
            dep.add()
        except Exception as exc:
            if self.debug_enabled:
                debug.setdefault("feedback_insert_errors", []).append(
                    {"predicate": " ".join(tokens), "error": str(exc)}
                )
            return False
        return True

    def _propagate_symbolic_length_facts(
        self,
        *,
        goal: Statement,
        sols: list[dict[Any, Any]],
        vars_by_seg: dict[tuple[str, str], Any],
        dependencies: list[Statement],
        debug: dict[str, Any],
    ) -> int:
        if not self.allow_symbolic_feedback or sp is None:
            return 0
        unique = self._unique_symbolic_values(sols, list(vars_by_seg.values()))
        if not unique:
            return 0

        seg_by_var = {var: seg for seg, var in vars_by_seg.items()}
        seg_values = {
            seg_by_var[var]: sp.simplify(value)
            for var, value in unique.items()
            if var in seg_by_var
        }
        return self._propagate_symbolic_length_values(
            goal=goal,
            seg_values=seg_values,
            dependencies=dependencies,
            debug=debug,
        )

    def _propagate_symbolic_length_values(
        self,
        *,
        goal: Statement,
        seg_values: dict[tuple[str, str], Any],
        dependencies: list[Statement],
        debug: dict[str, Any],
    ) -> int:
        if not self.allow_symbolic_feedback or sp is None:
            return 0

        inserted = 0
        inserted_tokens: list[str] = []
        filtered_seg_values: dict[tuple[str, str], Any] = {}
        for seg, value in seg_values.items():
            a, b = seg
            len_expr = sp.simplify(value)
            if not self._is_positive_real_expr(len_expr):
                continue
            filtered_seg_values[seg] = len_expr
            sq_expr = sp.simplify(len_expr ** 2)

            l2_tokens = ("l2const", a, b, _length_token(sq_expr))
            if self._insert_algebraic_feedback_statement(
                goal=goal,
                tokens=l2_tokens,
                dependencies=dependencies,
                debug=debug,
            ):
                inserted += 1
                inserted_tokens.append(" ".join(l2_tokens))

            l_tokens = ("lconst", a, b, _length_token(len_expr))
            if self._insert_algebraic_feedback_statement(
                goal=goal,
                tokens=l_tokens,
                dependencies=dependencies,
                debug=debug,
            ):
                inserted += 1
                inserted_tokens.append(" ".join(l_tokens))

        seg_items = [
            (seg, value)
            for seg, value in filtered_seg_values.items()
        ]
        for i, (seg1, v1) in enumerate(seg_items):
            for seg2, v2 in seg_items[i + 1 :]:
                ratio = sp.simplify(v1 / v2)
                if getattr(ratio, "is_Rational", False):
                    num, den = ratio.as_numer_denom()
                    if int(den) != 0:
                        r_tokens = (
                            "rconst",
                            seg1[0],
                            seg1[1],
                            seg2[0],
                            seg2[1],
                            _frac_token(Fraction(int(num), int(den))),
                        )
                        if self._insert_algebraic_feedback_statement(
                            goal=goal,
                            tokens=r_tokens,
                            dependencies=dependencies,
                            debug=debug,
                        ):
                            inserted += 1
                            inserted_tokens.append(" ".join(r_tokens))

        if inserted:
            debug["feedback_inserted_count"] = inserted
            debug["feedback_inserted_predicates"] = inserted_tokens
        return inserted

    def _finalize_lcompute_selected_solution(
        self,
        *,
        goal: Statement,
        target_seg: tuple[str, str],
        selected_expr: Any,
        dependencies: list[Statement],
        debug: dict[str, Any],
    ) -> NumericSolveResult:
        dep_graph = self.proof_state.dep_graph
        debug["selected_solution"] = _length_token(selected_expr)
        debug["candidate_predicate"] = (
            f"lconst {target_seg[0]} {target_seg[1]} {_length_token(selected_expr)}"
        )
        debug.setdefault("strict_validation", True)

        if not self.allow_writeback:
            if debug.get("strict_validation") is not False:
                dep_graph.ar.length_system.remember_known_value(
                    _length_system_symbol(target_seg),
                    selected_expr,
                    committed=True,
                )
            debug["inserted_predicate"] = None
            debug["reference_only"] = True
            debug["writeback_enabled"] = False
            debug["solved"] = True
            return NumericSolveResult(None, None, debug)

        lconst_stmt = Statement.from_tokens(
            (
                "lconst",
                target_seg[0],
                target_seg[1],
                _length_token(selected_expr),
            ),
            dep_graph,
        )
        if lconst_stmt is None:
            debug["unsupported_reason"] = "inserted_predicate_parse_failed"
            return NumericSolveResult(None, None, debug)

        eq_text = "; ".join(debug.get("extracted_equations", []))
        reason = (
            f"{NUMERIC_COMPUTE}"
            f"|goal={goal.to_str()}"
            f"|vars={','.join(debug.get('extracted_variables', []))}"
            f"|eqs={eq_text}"
            f"|selected={debug['selected_solution']}"
        )
        unique_deps = []
        seen_dep = set()
        for st in dependencies:
            if st in seen_dep:
                continue
            seen_dep.add(st)
            unique_deps.append(st)

        dep = Dependency.mk(lconst_stmt, reason, tuple(unique_deps))
        if lconst_stmt not in dep_graph.hyper_graph:
            dep.add()
        else:
            dep = dep_graph.hyper_graph[lconst_stmt]

        debug["inserted_predicate"] = lconst_stmt.to_str()
        debug["reference_only"] = False
        debug["writeback_enabled"] = True
        debug["solved"] = True
        return NumericSolveResult(
            inserted_statement=lconst_stmt,
            dependency=dep,
            debug=debug,
        )

    def _solve_lcompute_via_message_passing(
        self,
        *,
        goal: Statement,
        target_var: Any,
        equations: list[Any],
        equation_metadata: list[dict[str, Any]],
        equation_dependency_lists: list[list[Statement]],
        vars_by_seg: dict[tuple[str, str], Any],
        debug: dict[str, Any],
    ) -> Optional[LengthMessagePassingAttempt]:
        if sp is None or not self.config.get("algebraic_message_passing", True):
            return None

        records = self._build_length_message_passing_records(
            equations=equations,
            equation_metadata=equation_metadata,
            equation_dependency_lists=equation_dependency_lists,
            debug=debug,
        )
        return self._run_length_message_passing_records(
            goal=goal,
            target_var=target_var,
            vars_by_seg=vars_by_seg,
            records=records,
            debug=debug,
        )

    def _build_length_message_passing_records(
        self,
        *,
        equations: list[Any],
        equation_metadata: list[dict[str, Any]],
        equation_dependency_lists: list[list[Statement]],
        debug: dict[str, Any] | None = None,
        seed_affine_records: list[EquationRecord] | None = None,
    ) -> list[EquationRecord]:
        records: list[EquationRecord] = []
        seen_keys: set[str] = set()

        for record in seed_affine_records or []:
            if record.canonical_key in seen_keys:
                continue
            seen_keys.add(record.canonical_key)
            records.append(record)

        for eq, meta, dep_list in zip(
            equations,
            equation_metadata,
            equation_dependency_lists,
        ):
            if _is_boolean_relation(eq) or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
                if self.debug_enabled and debug is not None:
                    debug.setdefault("message_passing_skipped_relations", []).append(
                        {
                            "rule_name": meta.get("rule_name", "unknown"),
                            "equation": str(eq),
                        }
                    )
                continue
            normalized_eq = _cancel_common_positive_length_factors(eq)
            if normalized_eq is not eq and str(normalized_eq) != str(eq):
                if debug is not None:
                    debug["message_passing_cancelled_positive_length_factors"] = (
                        int(debug.get("message_passing_cancelled_positive_length_factors", 0))
                        + 1
                    )
                    examples = debug.setdefault("message_passing_cancelled_examples", [])
                    if len(examples) < 10:
                        examples.append({"before": str(eq), "after": str(normalized_eq)})
                eq = normalized_eq
            kind = classify_length_equation_kind(eq)
            deps = tuple(dict.fromkeys(dep_list))
            record = EquationRecord(
                eq=eq,
                kind="length_affine" if kind == "length_affine" else "residual",
                source_rule=meta.get("rule_name", "unknown"),
                source_predicates=tuple(meta.get("source_predicates", [])),
                dependencies=deps,
                free_symbols=tuple(sorted(eq.free_symbols, key=lambda s: s.name)),
                canonical_key=str(eq),
            )
            if record.canonical_key in seen_keys:
                continue
            seen_keys.add(record.canonical_key)
            records.append(record)
        return records

    def _run_length_message_passing_records(
        self,
        *,
        goal: Statement,
        target_var: Any,
        vars_by_seg: dict[tuple[str, str], Any],
        records: list[EquationRecord],
        debug: dict[str, Any],
    ) -> Optional[LengthMessagePassingAttempt]:
        if sp is None or not self.config.get("algebraic_message_passing", True):
            return None
        coordinator = LengthMessagePassingCoordinator(
            max_rounds=int(self.config.get("algebraic_max_rounds", 5)),
            small_residual_max_vars=int(
                self.config.get("algebraic_small_residual_max_vars", 2)
            ),
        )
        report = coordinator.solve(records, positive_symbols=set(vars_by_seg.values()))
        base_report_dict = report.to_debug_dict()
        debug["message_passing_report"] = base_report_dict

        final_report = report
        ratio_report_dict: dict[str, Any] | None = None
        ratio_backfilled: dict[tuple[str, str], Any] = {}
        var_to_seg = {var: seg for seg, var in vars_by_seg.items()}
        ratio_records: list[EquationRecord] = []
        seen_ratio_keys: set[str] = set()
        relative_ratio_backfilled: dict[tuple[str, str], Any] = {}
        for record in records:
            ratio_record = _length_record_to_ratio_log_record(record, var_to_seg=var_to_seg)
            if ratio_record is None or ratio_record.canonical_key in seen_ratio_keys:
                continue
            seen_ratio_keys.add(ratio_record.canonical_key)
            ratio_records.append(ratio_record)
        for length_var, value in sorted(
            report.solved_values.items(), key=lambda item: item[0].name
        ):
            seg = var_to_seg.get(length_var)
            if seg is None:
                continue
            try:
                value = sp.simplify(value)
                value = sp.nsimplify(value)
            except Exception:
                continue
            if getattr(value, "free_symbols", set()):
                continue
            if not self._is_positive_real_expr(value):
                continue
            qvar = _ratio_system_symbol(seg)
            eq = sp.Eq(qvar, sp.log(value))
            ratio_record = EquationRecord(
                eq=eq,
                kind="ratio_log_affine",
                source_rule="length_known_log_bridge",
                source_predicates=("length_affine",),
                dependencies=tuple(),
                free_symbols=tuple(sorted(eq.free_symbols, key=lambda s: s.name)),
                canonical_key=str(eq),
            )
            if ratio_record.canonical_key in seen_ratio_keys:
                continue
            seen_ratio_keys.add(ratio_record.canonical_key)
            ratio_records.append(ratio_record)
        affine_ratio_records = _homogeneous_length_affine_ratio_records(
            records,
            var_to_seg=var_to_seg,
            max_queries=int(
                self.config.get("length_closure_affine_ratio_bridge_max_queries", 200)
            ),
        )
        inserted_affine_ratio_records = 0
        for ratio_record in affine_ratio_records:
            if ratio_record.canonical_key in seen_ratio_keys:
                continue
            seen_ratio_keys.add(ratio_record.canonical_key)
            ratio_records.append(ratio_record)
            inserted_affine_ratio_records += 1
        if inserted_affine_ratio_records:
            debug["message_passing_affine_ratio_bridge_count"] = (
                inserted_affine_ratio_records
            )

        if ratio_records:
            ratio_affine = AffineEquationSystem("ratio_log_affine")
            ratio_affine.bulk_add(ratio_records)
            ratio_solved = ratio_affine.solve_exact()
            ratio_report_dict = {
                "record_count": len(ratio_records),
                "affine_equation_count": len(ratio_affine.equations_by_key),
                "solved_values": {
                    sym.name: str(value)
                    for sym, value in sorted(ratio_solved.items(), key=lambda item: item[0].name)
                },
            }
            for length_var, seg in var_to_seg.items():
                qvar = _ratio_system_symbol(seg)
                qvalue = ratio_solved.get(qvar)
                if qvalue is None or getattr(qvalue, "free_symbols", set()):
                    continue
                try:
                    length_value = sp.simplify(sp.nsimplify(sp.exp(qvalue)))
                except Exception:
                    continue
                if getattr(length_value, "free_symbols", set()):
                    continue
                if not self._is_positive_real_expr(length_value):
                    continue
                previous = report.solved_values.get(length_var)
                if previous is not None and sp.simplify(previous - length_value) == 0:
                    continue
                ratio_backfilled[seg] = length_value

            known_length_values: dict[Any, Any] = dict(report.solved_values)
            for seg, value in ratio_backfilled.items():
                known_length_values[vars_by_seg[seg]] = value
            max_relative_queries = int(
                self.config.get("length_closure_ratio_relative_backfill_max_queries", 200)
            )
            query_count = 0
            relative_candidates: dict[tuple[str, str], list[Any]] = {}
            ordered_vars = [target_var] + [
                var
                for var in sorted(var_to_seg, key=lambda item: item.name)
                if var != target_var
            ]
            known_items = sorted(
                known_length_values.items(), key=lambda item: item[0].name
            )
            for length_var in ordered_vars:
                if length_var in known_length_values:
                    continue
                seg = var_to_seg.get(length_var)
                if seg is None:
                    continue
                qvar = _ratio_system_symbol(seg)
                for known_var, known_value in known_items:
                    if query_count >= max_relative_queries:
                        break
                    known_seg = var_to_seg.get(known_var)
                    if known_seg is None or known_seg == seg:
                        continue
                    qknown = _ratio_system_symbol(known_seg)
                    query_count += 1
                    try:
                        query = ratio_affine.solve_expr(qvar - qknown, include_support=False)
                    except Exception:
                        continue
                    qdelta = getattr(query, "value", None)
                    if qdelta is None or getattr(qdelta, "free_symbols", set()):
                        continue
                    try:
                        candidate = sp.simplify(
                            sp.nsimplify(sp.exp(qdelta) * sp.simplify(known_value))
                        )
                    except Exception:
                        continue
                    if getattr(candidate, "free_symbols", set()):
                        continue
                    if not self._is_positive_real_expr(candidate):
                        continue
                    relative_candidates.setdefault(seg, []).append(candidate)
                if query_count >= max_relative_queries:
                    break
            for seg, candidates in relative_candidates.items():
                unique: list[Any] = []
                for value in candidates:
                    if any(sp.simplify(value - seen) == 0 for seen in unique):
                        continue
                    unique.append(value)
                if len(unique) != 1:
                    continue
                length_var = vars_by_seg[seg]
                previous = report.solved_values.get(length_var)
                if previous is not None and sp.simplify(previous - unique[0]) == 0:
                    continue
                ratio_backfilled.setdefault(seg, unique[0])
                relative_ratio_backfilled[seg] = unique[0]
            if relative_ratio_backfilled:
                ratio_report_dict["relative_backfill_query_count"] = query_count

        if ratio_report_dict is not None:
            debug["message_passing_ratio_report"] = ratio_report_dict

        if relative_ratio_backfilled:
            debug["message_passing_ratio_relative_backfilled_lengths"] = {
                _ratio_segment_label(seg): _format_length_expr_for_feedback(value)
                for seg, value in sorted(
                    relative_ratio_backfilled.items(), key=lambda item: item[0]
                )
            }

        if ratio_backfilled:
            debug["message_passing_ratio_backfilled_lengths"] = {
                _ratio_segment_label(seg): _format_length_expr_for_feedback(value)
                for seg, value in sorted(ratio_backfilled.items(), key=lambda item: item[0])
            }
            extra_records: list[EquationRecord] = []
            for seg, value in ratio_backfilled.items():
                length_var = vars_by_seg[seg]
                extra_records.append(
                    EquationRecord(
                        eq=sp.Eq(length_var, value),
                        kind="length_affine",
                        source_rule="ratio_log_backfill",
                        source_predicates=("ratio_log_affine",),
                        dependencies=tuple(),
                        free_symbols=tuple(sorted(length_var.free_symbols, key=lambda s: s.name)),
                        canonical_key=str(sp.Eq(length_var, value)),
                    )
                )
            final_report = coordinator.solve(
                records + extra_records,
                positive_symbols=set(vars_by_seg.values()),
            )
            debug["message_passing_report_after_ratio_backfill"] = final_report.to_debug_dict()
            debug["message_passing_report"] = final_report.to_debug_dict()

        self.proof_state.dep_graph.algebraic_last_report["lcompute"] = debug["message_passing_report"]

        if not final_report.solved_values:
            return LengthMessagePassingAttempt(
                report=debug["message_passing_report"],
                target_value=None,
                seg_values={},
                solved_values={},
                dependencies=[],
            )

        seg_by_var = {var: seg for seg, var in vars_by_seg.items()}
        seg_values = {
            seg_by_var[var]: sp.simplify(value)
            for var, value in final_report.solved_values.items()
            if var in seg_by_var
        }
        dependencies: list[Statement] = []
        seen_dep: set[Statement] = set()
        for record in records:
            for st in record.dependencies:
                if st in seen_dep:
                    continue
                seen_dep.add(st)
                dependencies.append(st)
        if seg_values:
            self._propagate_symbolic_length_values(
                goal=goal,
                seg_values=seg_values,
                dependencies=dependencies,
                debug=debug,
            )
        return LengthMessagePassingAttempt(
            report=debug["message_passing_report"],
            target_value=final_report.solved_values.get(target_var),
            seg_values=seg_values,
            solved_values=dict(final_report.solved_values),
            dependencies=dependencies,
        )

    def _build_local_ratio_affine_from_length_records(
        self,
        *,
        records: list[EquationRecord],
        var_to_seg: dict[Any, tuple[str, str]],
        known_length_values: dict[Any, Any] | None = None,
        max_affine_ratio_queries: int = 200,
        debug: dict[str, Any] | None = None,
    ) -> AffineEquationSystem | None:
        if sp is None:
            return None
        ratio_records: list[EquationRecord] = []
        seen_ratio_keys: set[str] = set()
        for record in records:
            ratio_record = _length_record_to_ratio_log_record(record, var_to_seg=var_to_seg)
            if ratio_record is None or ratio_record.canonical_key in seen_ratio_keys:
                continue
            seen_ratio_keys.add(ratio_record.canonical_key)
            ratio_records.append(ratio_record)

        for length_var, value in sorted(
            (known_length_values or {}).items(), key=lambda item: item[0].name
        ):
            seg = var_to_seg.get(length_var)
            if seg is None:
                continue
            try:
                value = sp.simplify(sp.nsimplify(value))
            except Exception:
                continue
            if getattr(value, "free_symbols", set()):
                continue
            if not self._is_positive_real_expr(value):
                continue
            qvar = _ratio_system_symbol(seg)
            eq = sp.Eq(qvar, sp.log(value))
            ratio_record = EquationRecord(
                eq=eq,
                kind="ratio_log_affine",
                source_rule="length_known_log_bridge",
                source_predicates=("length_affine",),
                dependencies=tuple(),
                free_symbols=tuple(sorted(eq.free_symbols, key=lambda s: s.name)),
                canonical_key=str(eq),
            )
            if ratio_record.canonical_key in seen_ratio_keys:
                continue
            seen_ratio_keys.add(ratio_record.canonical_key)
            ratio_records.append(ratio_record)

        affine_ratio_records = _homogeneous_length_affine_ratio_records(
            records,
            var_to_seg=var_to_seg,
            max_queries=max_affine_ratio_queries,
        )
        inserted_affine_ratio_records = 0
        for ratio_record in affine_ratio_records:
            if ratio_record.canonical_key in seen_ratio_keys:
                continue
            seen_ratio_keys.add(ratio_record.canonical_key)
            ratio_records.append(ratio_record)
            inserted_affine_ratio_records += 1

        if debug is not None:
            debug["residual_relative_ratio_record_count"] = len(ratio_records)
            if inserted_affine_ratio_records:
                debug["residual_relative_affine_ratio_bridge_count"] = (
                    inserted_affine_ratio_records
                )

        if not ratio_records:
            return None
        ratio_affine = AffineEquationSystem("ratio_log_affine")
        ratio_affine.bulk_add(ratio_records)
        if not ratio_affine.equations_by_key:
            return None
        return ratio_affine

    def _query_local_length_ratio(
        self,
        *,
        ratio_affine: AffineEquationSystem,
        seg_x: tuple[str, str],
        seg_y: tuple[str, str],
    ) -> Any | None:
        if sp is None or seg_x == seg_y:
            return None
        qx = _ratio_system_symbol(seg_x)
        qy = _ratio_system_symbol(seg_y)
        try:
            query = ratio_affine.solve_expr(qx - qy, include_support=False)
        except Exception:
            return None
        qdelta = getattr(query, "value", None)
        if qdelta is None or getattr(qdelta, "free_symbols", set()):
            return None
        try:
            ratio = sp.simplify(sp.nsimplify(sp.exp(qdelta)))
        except Exception:
            return None
        if getattr(ratio, "free_symbols", set()):
            return None
        if not self._is_positive_real_expr(ratio):
            return None
        return ratio

    def _query_local_length_affine_expr(
        self,
        *,
        records: list[EquationRecord],
        target_var: Any,
        other_var: Any,
        known_length_values: dict[Any, Any],
        max_symbols: int,
    ) -> tuple[Any, dict[Any, Any]] | None:
        """Return an affine expression other_var = f(target_var), if locally forced."""
        if sp is None or other_var == target_var or max_symbols <= 1:
            return None

        def is_length_symbol(symbol: Any) -> bool:
            return getattr(symbol, "name", "").startswith("LEN__")

        rows: list[tuple[Any, tuple[Any, ...]]] = []
        for record in records:
            if record.kind != "length_affine" or not hasattr(record.eq, "lhs"):
                continue
            try:
                delta = sp.simplify(
                    record.eq.lhs.subs(known_length_values)
                    - record.eq.rhs.subs(known_length_values)
                )
            except Exception:
                continue
            if delta == 0:
                continue
            free_symbols = tuple(sorted(delta.free_symbols, key=lambda s: s.name))
            if not free_symbols:
                continue
            if not all(is_length_symbol(symbol) for symbol in free_symbols):
                continue
            rows.append((delta, free_symbols))

        if not rows:
            return None

        component: set[Any] = {target_var, other_var}
        changed = True
        while changed:
            changed = False
            if len(component) > max_symbols:
                return None
            for _delta, symbols in rows:
                symbol_set = set(symbols)
                if not (symbol_set & component):
                    continue
                before = len(component)
                component.update(symbol_set)
                if len(component) != before:
                    changed = True
                if len(component) > max_symbols:
                    return None

        if other_var not in component or target_var not in component:
            return None

        equations = [
            delta
            for delta, symbols in rows
            if set(symbols) <= component and set(symbols) & component
        ]
        if not equations:
            return None
        solve_symbols = sorted(component - {target_var}, key=lambda s: s.name)
        if other_var not in solve_symbols:
            return None
        try:
            matrix, rhs = sp.linear_eq_to_matrix(equations, solve_symbols)
            solutions = sp.linsolve((matrix, rhs), solve_symbols)
            solution_tuple = next(iter(solutions))
        except Exception:
            return None
        try:
            expr = sp.simplify(solution_tuple[solve_symbols.index(other_var)])
        except Exception:
            return None
        solution_map: dict[Any, Any] = {}
        for symbol, value in zip(solve_symbols, solution_tuple):
            try:
                symbol_expr = sp.simplify(value)
            except Exception:
                return None
            if getattr(symbol_expr, "free_symbols", set()) - {target_var}:
                return None
            solution_map[symbol] = symbol_expr
        if getattr(expr, "free_symbols", set()) - {target_var}:
            return None
        return expr, solution_map

    def solve_residual_affine_eliminations(
        self,
        *,
        records: list[EquationRecord],
        equations: list[Any],
        target_var: Any,
        residual_known_values: dict[Any, Any],
        max_symbols: int,
        max_queries: int,
        debug: dict[str, Any] | None = None,
    ) -> Any | None:
        """Solve target-local two-variable residuals using non-homogeneous affine eliminations."""
        if sp is None or max_queries <= 0:
            return None

        def is_length_symbol(symbol: Any) -> bool:
            return getattr(symbol, "name", "").startswith("LEN__")

        query_cache: dict[Any, tuple[Any, dict[Any, Any]] | None] = {}
        query_count = 0
        candidates: list[Any] = []
        debug_rows: list[dict[str, Any]] = []

        for eq in equations:
            if query_count >= max_queries:
                break
            if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
                continue
            try:
                lhs = sp.simplify(eq.lhs.subs(residual_known_values))
                rhs = sp.simplify(eq.rhs.subs(residual_known_values))
                delta = sp.simplify(lhs - rhs)
            except Exception:
                continue
            if delta == 0:
                continue
            free_symbols = tuple(sorted(delta.free_symbols, key=lambda s: s.name))
            if target_var not in free_symbols or len(free_symbols) != 2:
                continue
            if not all(is_length_symbol(symbol) for symbol in free_symbols):
                continue
            other_var = next(symbol for symbol in free_symbols if symbol != target_var)
            if other_var not in query_cache:
                query_count += 1
                query_cache[other_var] = self._query_local_length_affine_expr(
                    records=records,
                    target_var=target_var,
                    other_var=other_var,
                    known_length_values=residual_known_values,
                    max_symbols=max_symbols,
                )
            affine_solution = query_cache[other_var]
            if affine_solution is None:
                continue
            other_expr, affine_exprs = affine_solution
            try:
                reduced_lhs = sp.simplify(lhs.subs({other_var: other_expr}))
                reduced_rhs = sp.simplify(rhs.subs({other_var: other_expr}))
                reduced_delta = sp.simplify(reduced_lhs - reduced_rhs)
            except Exception:
                continue
            if (
                reduced_delta == 0
                or getattr(reduced_delta, "free_symbols", set()) != {target_var}
            ):
                continue
            reduced_eq = sp.Eq(reduced_lhs, reduced_rhs, evaluate=False)
            try:
                roots = sp.solve(reduced_eq, target_var)
            except Exception:
                continue
            if not isinstance(roots, list):
                roots = [roots]
            row_candidates: list[dict[str, str]] = []
            for root in roots:
                try:
                    target_value = sp.simplify(sp.nsimplify(root))
                except Exception:
                    continue
                if getattr(target_value, "free_symbols", set()):
                    continue
                if not self._is_positive_real_expr(target_value):
                    continue
                checked_values: dict[Any, Any] = {}
                branch_ok = True
                for symbol, expr in affine_exprs.items():
                    try:
                        value = sp.simplify(
                            sp.nsimplify(expr.subs({target_var: target_value}))
                        )
                    except Exception:
                        branch_ok = False
                        break
                    if getattr(value, "free_symbols", set()):
                        branch_ok = False
                        break
                    if not self._is_positive_real_expr(value):
                        branch_ok = False
                        break
                    checked_values[symbol] = value
                if not branch_ok:
                    continue
                candidates.append(target_value)
                row_candidates.append(
                    {
                        "target_value": str(target_value),
                        "eliminated_value": str(
                            checked_values.get(other_var, other_expr)
                        ),
                        "checked_affine_values": {
                            symbol.name: str(value)
                            for symbol, value in sorted(
                                checked_values.items(), key=lambda item: item[0].name
                            )
                        },
                    }
                )
            if row_candidates and len(debug_rows) < 20:
                debug_rows.append(
                    {
                        "original_equation": str(eq),
                        "after_known_substitution": str(
                            sp.Eq(lhs, rhs, evaluate=False)
                        ),
                        "eliminated_symbol": other_var.name,
                        "eliminated_expression": str(other_expr),
                        "reduced_equation": str(reduced_eq),
                        "positive_candidates": row_candidates,
                    }
                )

        unique: list[Any] = []
        for value in candidates:
            try:
                simplified = sp.simplify(sp.nsimplify(value))
            except Exception:
                simplified = sp.simplify(value)
            if getattr(simplified, "free_symbols", set()):
                continue
            if not self._is_positive_real_expr(simplified):
                continue
            if any(sp.simplify(simplified - seen) == 0 for seen in unique):
                continue
            unique.append(simplified)

        if debug is not None:
            debug["residual_affine_elimination_query_count"] = query_count
            debug["residual_affine_elimination_candidate_count"] = len(unique)
            if debug_rows:
                debug["residual_affine_eliminations"] = debug_rows

        if len(unique) != 1:
            return None
        return unique[0]

    def build_residual_relative_substitutions(
        self,
        *,
        records: list[EquationRecord],
        vars_by_seg: dict[tuple[str, str], Any],
        residual_known_values: dict[Any, Any],
        equations: list[Any],
        target_var: Any,
        max_vars: int,
        max_queries: int,
        debug: dict[str, Any] | None = None,
    ) -> list[Any]:
        if sp is None or max_vars <= 1 or max_queries <= 0:
            return []
        var_to_seg = {var: seg for seg, var in vars_by_seg.items()}
        ratio_affine = self._build_local_ratio_affine_from_length_records(
            records=records,
            var_to_seg=var_to_seg,
            known_length_values=residual_known_values,
            max_affine_ratio_queries=int(
                self.config.get("length_closure_affine_ratio_bridge_max_queries", 200)
            ),
            debug=debug,
        )
        if ratio_affine is None:
            if debug is not None:
                debug["residual_relative_substitution_skipped_reason"] = (
                    "no_ratio_affine_records"
                )
            return []

        substituted_equations: list[Any] = []
        debug_rows: list[dict[str, Any]] = []
        query_cache: dict[tuple[Any, Any], Any | None] = {}
        query_count = 0

        def ratio_for(symbol: Any, anchor: Any) -> Any | None:
            nonlocal query_count
            if symbol == anchor:
                return sp.Integer(1)
            key = (symbol, anchor)
            if key in query_cache:
                return query_cache[key]
            if query_count >= max_queries:
                query_cache[key] = None
                return None
            seg_x = var_to_seg.get(symbol)
            seg_y = var_to_seg.get(anchor)
            if seg_x is None or seg_y is None:
                query_cache[key] = None
                return None
            query_count += 1
            query_cache[key] = self._query_local_length_ratio(
                ratio_affine=ratio_affine,
                seg_x=seg_x,
                seg_y=seg_y,
            )
            return query_cache[key]

        def absolute_value_for(symbol: Any) -> Any | None:
            nonlocal query_count
            if symbol in residual_known_values:
                return residual_known_values[symbol]
            if query_count >= max_queries:
                return None
            seg = var_to_seg.get(symbol)
            if seg is None:
                return None
            query_count += 1
            try:
                query = ratio_affine.solve_expr(
                    _ratio_system_symbol(seg),
                    include_support=False,
                )
            except Exception:
                return None
            qvalue = getattr(query, "value", None)
            if qvalue is None or getattr(qvalue, "free_symbols", set()):
                return None
            try:
                value = sp.simplify(sp.nsimplify(sp.exp(qvalue)))
            except Exception:
                return None
            if getattr(value, "free_symbols", set()):
                return None
            if not self._is_positive_real_expr(value):
                return None
            return value

        for eq in equations:
            if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
                continue
            try:
                lhs = sp.simplify(eq.lhs.subs(residual_known_values))
                rhs = sp.simplify(eq.rhs.subs(residual_known_values))
                delta = sp.simplify(lhs - rhs)
            except Exception:
                continue
            if delta == 0:
                continue
            free_symbols = tuple(sorted(getattr(delta, "free_symbols", set()), key=lambda s: s.name))
            if target_var not in free_symbols:
                continue
            if len(free_symbols) <= 1 or len(free_symbols) > max_vars:
                continue
            length_symbols = [symbol for symbol in free_symbols if symbol in var_to_seg]
            if len(length_symbols) != len(free_symbols):
                continue

            absolute_substitutions: dict[Any, Any] = {}
            absolute_rows: list[dict[str, str]] = []
            for symbol in length_symbols:
                value = absolute_value_for(symbol)
                if value is None:
                    continue
                absolute_substitutions[symbol] = value
                absolute_rows.append({"symbol": symbol.name, "value": str(value)})
            if absolute_substitutions:
                reduced_lhs = sp.simplify(lhs.subs(absolute_substitutions))
                reduced_rhs = sp.simplify(rhs.subs(absolute_substitutions))
                reduced_delta = sp.simplify(reduced_lhs - reduced_rhs)
                if reduced_delta != 0:
                    reduced_free_symbols = tuple(
                        sorted(getattr(reduced_delta, "free_symbols", set()), key=lambda s: s.name)
                    )
                    if len(reduced_free_symbols) < len(free_symbols):
                        reduced_eq = sp.Eq(reduced_lhs, reduced_rhs, evaluate=False)
                        substituted_equations.append(reduced_eq)
                        if len(debug_rows) < 20:
                            debug_rows.append(
                                {
                                    "original_equation": str(eq),
                                    "after_known_substitution": str(sp.Eq(lhs, rhs, evaluate=False)),
                                    "free_symbol_count": len(free_symbols),
                                    "absolute_substitutions": absolute_rows,
                                    "reduced_equation": str(reduced_eq),
                                    "reduced_free_symbol_count": len(reduced_free_symbols),
                                }
                            )
                        if len(reduced_free_symbols) <= 1:
                            continue

            anchors = [target_var] + [symbol for symbol in length_symbols if symbol != target_var]
            for anchor in anchors:
                substitutions: dict[Any, Any] = {}
                relation_rows: list[dict[str, str]] = []
                for symbol in length_symbols:
                    if symbol == anchor:
                        continue
                    ratio = ratio_for(symbol, anchor)
                    if ratio is None:
                        continue
                    substitutions[symbol] = sp.simplify(ratio * anchor)
                    relation_rows.append(
                        {
                            "symbol": symbol.name,
                            "anchor": anchor.name,
                            "ratio": str(ratio),
                        }
                    )
                if not substitutions:
                    continue
                reduced_lhs = sp.simplify(lhs.subs(substitutions))
                reduced_rhs = sp.simplify(rhs.subs(substitutions))
                reduced_delta = sp.simplify(reduced_lhs - reduced_rhs)
                if reduced_delta == 0:
                    continue
                reduced_free_symbols = tuple(
                    sorted(getattr(reduced_delta, "free_symbols", set()), key=lambda s: s.name)
                )
                if len(reduced_free_symbols) >= len(free_symbols):
                    continue
                reduced_eq = sp.Eq(reduced_lhs, reduced_rhs, evaluate=False)
                substituted_equations.append(reduced_eq)
                if len(debug_rows) < 20:
                    debug_rows.append(
                        {
                            "original_equation": str(eq),
                            "after_known_substitution": str(sp.Eq(lhs, rhs, evaluate=False)),
                            "free_symbol_count": len(free_symbols),
                            "anchor": anchor.name,
                            "relations": relation_rows,
                            "reduced_equation": str(reduced_eq),
                            "reduced_free_symbol_count": len(reduced_free_symbols),
                        }
                    )
                break
            if query_count >= max_queries:
                break

        if debug is not None:
            debug["residual_relative_substitution_query_count"] = query_count
            debug["residual_relative_substitution_equation_count"] = len(substituted_equations)
            if debug_rows:
                debug["residual_relative_substitutions"] = debug_rows
        return substituted_equations

    def _solve_rcompute_via_message_passing(
        self,
        *,
        goal: Statement,
        a: Point,
        b: Point,
        c: Point,
        d: Point,
        debug: dict[str, Any],
        comparison: tuple[Point, Point, Point, Point] | None = None,
    ) -> Optional[RatioMessagePassingAttempt]:
        if sp is None or not self.config.get("algebraic_message_passing", True):
            return None

        dep_graph = self.proof_state.dep_graph
        left_seg = _seg_key(a, b)
        right_seg = _seg_key(c, d)
        comparison_left_seg: tuple[str, str] | None = None
        comparison_right_seg: tuple[str, str] | None = None
        target_segments = {left_seg, right_seg}
        if comparison is not None:
            e, f, g, h = comparison
            comparison_left_seg = _seg_key(e, f)
            comparison_right_seg = _seg_key(g, h)
            target_segments.update((comparison_left_seg, comparison_right_seg))
        vars_by_seg: dict[tuple[str, str], Any] = {}
        records: list[EquationRecord] = []

        def get_var(seg: tuple[str, str]):
            if seg not in vars_by_seg:
                vars_by_seg[seg] = _ratio_system_symbol(seg)
            return vars_by_seg[seg]

        def statement_ratio_segments(stmt: Statement) -> set[tuple[str, str]]:
            name = stmt.predicate.NAME
            args = stmt.args
            segments: set[tuple[str, str]] = set()
            if name in {"lconst", "l2const"} and len(args) >= 2:
                segments.add(_seg_key(args[0], args[1]))
            elif name in {"cong", "rconst", "r2const"} and len(args) >= 4:
                segments.add(_seg_key(args[0], args[1]))
                segments.add(_seg_key(args[2], args[3]))
            elif name == "eqratio" and len(args) >= 8:
                segments.update(
                    {
                        _seg_key(args[0], args[1]),
                        _seg_key(args[2], args[3]),
                        _seg_key(args[4], args[5]),
                        _seg_key(args[6], args[7]),
                    }
                )
            elif name == "midp" and len(args) >= 3:
                m, p0, p1 = args[:3]
                segments.update(
                    {
                        _seg_key(m, p0),
                        _seg_key(m, p1),
                        _seg_key(p0, p1),
                    }
                )
            elif name in {"simtri", "simtrir", "contri", "contrir"} and len(args) >= 6:
                a0, b0, c0, d0, e0, f0 = args[:6]
                segments.update(
                    {
                        _seg_key(a0, b0),
                        _seg_key(b0, c0),
                        _seg_key(c0, a0),
                        _seg_key(d0, e0),
                        _seg_key(e0, f0),
                        _seg_key(f0, d0),
                    }
                )
            return segments

        def is_relevant_stmt(stmt: Statement) -> bool:
            segments = statement_ratio_segments(stmt)
            return bool(segments & target_segments)

        def add_ratio_eq(
            eq: Any,
            *,
            rule_name: str,
            source_predicates: list[str],
            dependency_stmts: list[Statement],
        ) -> None:
            records.append(
                EquationRecord(
                    eq=eq,
                    kind="ratio_log_affine",
                    source_rule=rule_name,
                    source_predicates=tuple(source_predicates),
                    dependencies=tuple(dependency_stmts),
                    free_symbols=tuple(sorted(eq.free_symbols, key=lambda s: s.name)),
                    canonical_key=str(eq),
                )
            )

        for stmt in dep_graph.hyper_graph.keys():
            if not is_relevant_stmt(stmt):
                continue
            name = stmt.predicate.NAME
            args = stmt.args
            if name == "lconst":
                p0, p1, value = args
                seg = _seg_key(p0, p1)
                add_ratio_eq(
                    sp.Eq(get_var(seg), sp.log(_length_expr(value))),
                    rule_name="lconst_log",
                    source_predicates=["lconst"],
                    dependency_stmts=[stmt],
                )
            elif name == "l2const":
                p0, p1, value = args
                seg = _seg_key(p0, p1)
                add_ratio_eq(
                    sp.Eq(2 * get_var(seg), sp.log(_length_expr(value))),
                    rule_name="l2const_log",
                    source_predicates=["l2const"],
                    dependency_stmts=[stmt],
                )
            elif name == "cong" and len(args) >= 4:
                p0, p1, p2, p3 = args[:4]
                s1 = _seg_key(p0, p1)
                s2 = _seg_key(p2, p3)
                add_ratio_eq(
                    sp.Eq(get_var(s1), get_var(s2)),
                    rule_name="cong_log",
                    source_predicates=["cong"],
                    dependency_stmts=[stmt],
                )
            elif name == "rconst":
                p0, p1, p2, p3, ratio = args
                s1 = _seg_key(p0, p1)
                s2 = _seg_key(p2, p3)
                rf = sp.Rational(ratio.numerator, ratio.denominator)
                add_ratio_eq(
                    sp.Eq(get_var(s1) - get_var(s2), sp.log(rf)),
                    rule_name="rconst_log",
                    source_predicates=["rconst"],
                    dependency_stmts=[stmt],
                )
            elif name == "r2const":
                p0, p1, p2, p3, ratio2 = args
                s1 = _seg_key(p0, p1)
                s2 = _seg_key(p2, p3)
                rf = sp.Rational(ratio2.numerator, ratio2.denominator)
                add_ratio_eq(
                    sp.Eq(2 * (get_var(s1) - get_var(s2)), sp.log(rf)),
                    rule_name="r2const_log",
                    source_predicates=["r2const"],
                    dependency_stmts=[stmt],
                )
            elif name == "eqratio" and len(args) >= 8:
                a0, a1, b0, b1, c0, c1, d0, d1 = args[:8]
                s1 = _seg_key(a0, a1)
                s2 = _seg_key(b0, b1)
                s3 = _seg_key(c0, c1)
                s4 = _seg_key(d0, d1)
                add_ratio_eq(
                    sp.Eq(get_var(s1) - get_var(s2), get_var(s3) - get_var(s4)),
                    rule_name="eqratio_log",
                    source_predicates=["eqratio"],
                    dependency_stmts=[stmt],
                )
            elif name == "midp":
                m, p0, p1 = args
                sm0 = _seg_key(m, p0)
                sm1 = _seg_key(m, p1)
                spq = _seg_key(p0, p1)
                add_ratio_eq(
                    sp.Eq(get_var(sm0), get_var(sm1)),
                    rule_name="midp_log",
                    source_predicates=["midp"],
                    dependency_stmts=[stmt],
                )
                add_ratio_eq(
                    sp.Eq(get_var(spq) - get_var(sm0), sp.log(sp.Integer(2))),
                    rule_name="midp_log",
                    source_predicates=["midp"],
                    dependency_stmts=[stmt],
                )
            elif name in {"simtri", "simtrir"} and len(args) >= 6:
                a0, b0, c0, d0, e0, f0 = args[:6]
                sab = _seg_key(a0, b0)
                sbc = _seg_key(b0, c0)
                sca = _seg_key(c0, a0)
                sde = _seg_key(d0, e0)
                sef = _seg_key(e0, f0)
                sfd = _seg_key(f0, d0)
                add_ratio_eq(
                    sp.Eq(get_var(sab) - get_var(sde), get_var(sbc) - get_var(sef)),
                    rule_name=f"{name}_log",
                    source_predicates=[name],
                    dependency_stmts=[stmt],
                )
                add_ratio_eq(
                    sp.Eq(get_var(sbc) - get_var(sef), get_var(sca) - get_var(sfd)),
                    rule_name=f"{name}_log",
                    source_predicates=[name],
                    dependency_stmts=[stmt],
                )
            elif name in {"contri", "contrir"} and len(args) >= 6:
                a0, b0, c0, d0, e0, f0 = args[:6]
                pairs = (
                    (_seg_key(a0, b0), _seg_key(d0, e0)),
                    (_seg_key(b0, c0), _seg_key(e0, f0)),
                    (_seg_key(c0, a0), _seg_key(f0, d0)),
                )
                for s1, s2 in pairs:
                    add_ratio_eq(
                        sp.Eq(get_var(s1), get_var(s2)),
                        rule_name=f"{name}_log",
                        source_predicates=[name],
                        dependency_stmts=[stmt],
                    )

        if comparison is not None:
            # Bridge only length-system records that mention a target segment.
            # This preserves the existing goal-local rcompute relevance boundary
            # while allowing AB = k * EF style affine facts to prove eqratio.
            selected_length_records: list[EquationRecord] = []
            var_to_seg: dict[Any, tuple[str, str]] = {}
            for record in dep_graph.ar.length_system.equations_by_key.values():
                record_segments: set[tuple[str, str]] = set()
                for symbol in record.free_symbols:
                    parts = getattr(symbol, "name", "").split("__")
                    if len(parts) != 3 or parts[0] != "LEN":
                        continue
                    seg = tuple(sorted((parts[1], parts[2]), key=Predicate.custom_key))
                    record_segments.add(seg)
                    var_to_seg[symbol] = seg
                    get_var(seg)
                if record_segments & target_segments:
                    selected_length_records.append(record)

            bridged_records: list[EquationRecord] = []
            for record in selected_length_records:
                ratio_record = _length_record_to_ratio_log_record(
                    record,
                    var_to_seg=var_to_seg,
                )
                if ratio_record is not None:
                    bridged_records.append(ratio_record)
            bridged_records.extend(
                _homogeneous_length_affine_ratio_records(
                    selected_length_records,
                    var_to_seg=var_to_seg,
                    max_queries=int(
                        self.config.get(
                            "length_closure_affine_ratio_bridge_max_queries",
                            200,
                        )
                    ),
                )
            )
            records.extend(bridged_records)

            deduped_records: list[EquationRecord] = []
            seen_record_keys: set[str] = set()
            for record in records:
                key = record.equation_fingerprint or record.canonical_key or str(record.eq)
                if key in seen_record_keys:
                    continue
                seen_record_keys.add(key)
                deduped_records.append(record)
            records = deduped_records

            assert comparison_left_seg is not None
            assert comparison_right_seg is not None
            target_expr = sp.simplify(
                get_var(left_seg)
                - get_var(right_seg)
                - get_var(comparison_left_seg)
                + get_var(comparison_right_seg)
            )
            ratio_affine = AffineEquationSystem("ratio_log_affine")
            ratio_affine.bulk_add(records)
            query = ratio_affine.solve_expr(target_expr, include_support=True)
            target_log_value = getattr(query, "value", None)
            target_ratio_value = None
            if target_log_value is not None:
                try:
                    target_log_value = sp.simplify(target_log_value)
                    target_ratio_value = sp.simplify(sp.exp(target_log_value))
                except Exception:
                    target_ratio_value = None

            support_dependencies = list(
                getattr(query, "support_dependencies", tuple()) or tuple()
            )
            if target_log_value is not None and not support_dependencies:
                support_dependencies = list(
                    getattr(query, "dependencies", tuple()) or tuple()
                )
            report_dict = {
                "solved": target_log_value is not None,
                "target_expression": str(target_expr),
                "target_log_value": (
                    None if target_log_value is None else str(target_log_value)
                ),
                "target_ratio_value": (
                    None if target_ratio_value is None else str(target_ratio_value)
                ),
                "record_count": len(records),
                "length_record_count": len(selected_length_records),
                "bridged_length_record_count": len(bridged_records),
                "support_equation_keys": list(
                    getattr(query, "support_equation_keys", tuple()) or tuple()
                ),
                "support_dependencies": [
                    statement.to_str() for statement in support_dependencies
                ],
                "records": [
                    {
                        "equation": str(record.eq),
                        "rule_name": record.source_rule,
                        "source_predicates": list(record.source_predicates),
                        "dependencies": [
                            statement.to_str() for statement in record.dependencies
                        ],
                    }
                    for record in records
                ],
            }
            debug["eqratio_relation_query"] = report_dict
            dep_graph.algebraic_last_report["eqratio"] = report_dict
            return RatioMessagePassingAttempt(
                report=report_dict,
                ratio_value=target_ratio_value,
                dependencies=support_dependencies,
            )

        target_symbol = sp.Symbol(f"RATIO_TARGET_{a.name}_{b.name}_{c.name}_{d.name}")
        add_ratio_eq(
            sp.Eq(target_symbol, get_var(left_seg) - get_var(right_seg)),
            rule_name="target_ratio_log",
            source_predicates=["rcompute"],
            dependency_stmts=[],
        )

        coordinator = RatioMessagePassingCoordinator()
        report = coordinator.solve(records, target_symbol=target_symbol)
        report_dict = report.to_debug_dict()
        debug["ratio_message_passing_report"] = report_dict
        debug["ratio_target_feedback"] = _build_rcompute_ratio_target_feedback(
            records=records,
            solved_values=dict(report.solved_values),
            target_ratio_value=report.target_ratio_value,
            left_seg=left_seg,
            right_seg=right_seg,
        )
        self.proof_state.dep_graph.algebraic_last_report["rcompute"] = report_dict

        deps: list[Statement] = []
        seen: set[Statement] = set()
        for record in records:
            for stmt in record.dependencies:
                if stmt in seen:
                    continue
                seen.add(stmt)
                deps.append(stmt)

        return RatioMessagePassingAttempt(
            report=report_dict,
            ratio_value=report.target_ratio_value,
            dependencies=deps,
        )

    def _solve_rcompute_via_unit_length_closure(
        self,
        *,
        goal: Statement,
        a: Point,
        b: Point,
        c: Point,
        d: Point,
        debug: dict[str, Any],
    ) -> Optional[RatioMessagePassingAttempt]:
        if sp is None or not self.config.get("rcompute_unit_length_closure", True):
            return None
        from newclid.algebraic_reasoning.closures.length_closure import (
            LengthClosureContext,
            run_length_closure,
        )

        left_seg = _seg_key(a, b)
        right_seg = _seg_key(c, d)
        left_goal = Statement.from_tokens(
            ("lcompute", left_seg[0], left_seg[1]),
            self.proof_state.dep_graph,
        )
        if left_goal is None:
            return None

        right_var = _length_system_symbol(right_seg)
        unit_eq = sp.Eq(right_var, sp.Integer(1), evaluate=False)
        unit_record = EquationRecord(
            eq=unit_eq,
            kind="length_affine",
            source_rule="rcompute_unit_denominator",
            source_predicates=("rcompute_unit_scale",),
            dependencies=tuple(),
            free_symbols=tuple(sorted(unit_eq.free_symbols, key=lambda s: s.name)),
            canonical_key=f"rcompute_unit_denominator::{right_seg[0]}::{right_seg[1]}",
        )
        relevant_names = set(self._collect_relevant_point_names(goal))
        relevant_names.update((a.name, b.name, c.name, d.name))
        result = run_length_closure(
            LengthClosureContext(
                goal=left_goal,
                solver=self,
                proof_state=self.proof_state,
                dep_graph=self.proof_state.dep_graph,
                relevant_names=relevant_names,
                config=self.config,
                debug_enabled=self.debug_enabled,
                extra_equation_records=(unit_record,),
            )
        )
        closure_debug = dict(result.debug)
        debug["unit_length_closure"] = {
            "attempted": True,
            "left_goal": left_goal.to_str(),
            "unit_segment": list(right_seg),
            "solved": bool(closure_debug.get("solved")),
            "method": closure_debug.get("method"),
            "answer": closure_debug.get("answer"),
            "unsupported_reason": closure_debug.get("unsupported_reason"),
            "closure_debug": closure_debug,
        }
        if not closure_debug.get("solved") or result.target_value is None:
            return RatioMessagePassingAttempt(
                report=debug["unit_length_closure"],
                ratio_value=None,
                dependencies=[],
            )
        try:
            ratio_value = sp.simplify(sp.nsimplify(result.target_value))
        except Exception:
            return RatioMessagePassingAttempt(
                report=debug["unit_length_closure"],
                ratio_value=None,
                dependencies=[],
            )
        if getattr(ratio_value, "free_symbols", set()):
            return RatioMessagePassingAttempt(
                report=debug["unit_length_closure"],
                ratio_value=None,
                dependencies=[],
            )
        deps: list[Statement] = []
        if result.dependency is not None and getattr(result.dependency, "why", None):
            deps = list(result.dependency.why)
        debug["unit_length_closure"]["ratio_value"] = str(ratio_value)
        return RatioMessagePassingAttempt(
            report=debug["unit_length_closure"],
            ratio_value=ratio_value,
            dependencies=deps,
        )

    def _statement_dep(self, st: Statement) -> Optional[Dependency]:
        return self.proof_state.dep_graph.hyper_graph.get(st)

    def _solve_affine_goal(
        self, goal: Statement, *, system_name: str
    ) -> NumericSolveResult:
        debug: dict[str, Any] = {
            "goal": goal.to_str(),
            "goal_type": goal.predicate.NAME,
            "method": system_name,
            "answer_type": "affine_relation",
            "answer": "0",
            "source_predicate": system_name,
            "inserted_predicate": None,
            "dependencies": [],
            "unsupported_reason": None,
            "solved": False,
            "numerically_true": False,
        }
        try:
            debug["numerically_true"] = bool(goal.check_numerical())
        except Exception as exc:
            debug["numerical_error"] = f"{type(exc).__name__}: {exc}"

        if system_name == "angle3_affine" and self.config.get("use_angle_closure", True):
            relevant = self._collect_relevant_point_names(goal)
            closure = run_angle_closure(
                AngleClosureContext(
                    goal=goal,
                    solver=self,
                    proof_state=self.proof_state,
                    dep_graph=self.proof_state.dep_graph,
                    relevant_names=relevant,
                    config=self.config,
                    debug_enabled=self.debug_enabled,
                )
            )
            debug["angle_closure_debug"] = closure.debug
            if closure.solved and goal.check():
                dep = goal.why()
                debug["method"] = "angle_closure"
                debug["dependencies"] = [st.to_str() for st in (dep.why if dep else closure.dependencies)]
                debug["inserted_predicate"] = goal.to_str()
                self._mark_strict(debug, True)
                debug["solved"] = True
                return NumericSolveResult(goal, dep, debug)

        if goal.check():
            dep = goal.why()
            debug["dependencies"] = [st.to_str() for st in dep.why] if dep else []
            debug["inserted_predicate"] = goal.to_str()
            self._mark_strict(debug, True)
            debug["solved"] = True
            return NumericSolveResult(goal, dep, debug)

        if debug.get("numerically_true"):
            debug["unsupported_reason"] = "numerically_true_but_symbolically_unproven"
        else:
            debug["unsupported_reason"] = "affine_relation_not_proven"
        debug["affine_feedback"] = self._build_affine_feedback(
            goal,
            system_name=system_name,
        )
        return NumericSolveResult(None, None, debug)

    def _length_affine_goal_expr(self, goal: Statement):
        terms, const = goal.args
        expr = sp.simplify(const)
        for term in terms:
            expr += sp.simplify(term.coeff) * _length_system_symbol(_seg_key(term.p, term.q))
        return sp.simplify(expr)

    def _angle_affine_goal_expr(self, goal: Statement):
        terms, const = goal.args
        expr = sp.simplify(const)
        for term in terms:
            expr += sp.simplify(term.coeff) * self.proof_state.dep_graph.ar.angle3_system.symbol_for_points(
                term.a, term.b, term.c
            )
        return sp.simplify(expr)

    def _area_affine_goal_expr(
        self,
        goal: Statement,
    ) -> tuple[Any, dict[str, str]]:
        terms, const = goal.args
        expr = sp.simplify(const)
        symbol_labels: dict[str, str] = {}
        for term in terms:
            sym = self.proof_state.dep_graph.ar.area3_system.symbol_for_points(
                term.a, term.b, term.c
            )
            symbol_labels[sym.name] = self._area_target_text(
                "triangle", (term.a, term.b, term.c)
            )
            expr += sp.simplify(term.coeff) * sym
        return sp.simplify(expr), symbol_labels

    def _build_area_feedback_equations(
        self,
        *,
        relevant_names: set[str],
    ) -> tuple[list[Any], list[dict[str, Any]], dict[str, str]]:
        equations: list[Any] = []
        equation_metadata: list[dict[str, Any]] = []
        area_vars: dict[tuple[str, tuple[str, ...]], Any] = {}
        area_symbol_labels: dict[str, str] = {}

        def get_area_var(shape: str, pts: tuple[Point, ...]):
            key = self._area_key(shape, pts)
            if key not in area_vars:
                if shape == "triangle" and len(pts) == 3:
                    symbol = self.proof_state.dep_graph.ar.area3_system.symbol_for_points(
                        pts[0], pts[1], pts[2]
                    )
                else:
                    label = "_".join((shape,) + key[1])
                    symbol = sp.Symbol(f"S_{label}")
                area_vars[key] = symbol
                area_symbol_labels[symbol.name] = self._area_target_text(shape, pts)
            return area_vars[key]

        def add_area_eq(
            eq: Any,
            *,
            rule_name: str,
            source_predicates: list[str],
            dependencies: list[Statement],
            canonical_key: str | None = None,
        ) -> None:
            if _is_boolean_relation(eq) or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
                return
            equations.append(eq)
            equation_metadata.append(
                {
                    "rule_name": rule_name,
                    "rule_names": [rule_name],
                    "source_predicates": list(source_predicates),
                    "equation_fingerprint": canonical_key or equation_fingerprint(eq),
                    "dependencies": [st.to_str() for st in dependencies],
                }
            )

        for st in self.proof_state.dep_graph.hyper_graph.keys():
            stmt_points = self._statement_points(st)
            if stmt_points and not all(p.name in relevant_names for p in stmt_points):
                continue
            name = st.predicate.NAME
            if name == "sconst":
                shape = st.args[0]
                pts = tuple(st.args[1:-1])
                value = st.args[-1]
                add_area_eq(
                    sp.Eq(get_area_var(shape, pts), length_expr_to_sympy(value)),
                    rule_name="sconst",
                    source_predicates=["sconst"],
                    dependencies=[st],
                    canonical_key=f"sconst::{st.to_str()}",
                )
            elif name == "teqarea":
                t1 = tuple(st.args[:3])
                t2 = tuple(st.args[3:6])
                add_area_eq(
                    sp.Eq(get_area_var("triangle", t1), get_area_var("triangle", t2)),
                    rule_name="teqarea",
                    source_predicates=["teqarea"],
                    dependencies=[st],
                    canonical_key=f"teqarea::{st.to_str()}",
                )
            elif name == "trconst":
                t1 = tuple(st.args[:3])
                t2 = tuple(st.args[3:6])
                ratio = length_expr_to_sympy(st.args[6])
                add_area_eq(
                    sp.Eq(get_area_var("triangle", t1), sp.simplify(ratio) * get_area_var("triangle", t2)),
                    rule_name="trconst",
                    source_predicates=["trconst"],
                    dependencies=[st],
                    canonical_key=f"trconst::{st.to_str()}",
                )
            elif name in {"contri", "contrir"}:
                t1 = tuple(st.args[:3])
                t2 = tuple(st.args[3:6])
                add_area_eq(
                    sp.Eq(get_area_var("triangle", t1), get_area_var("triangle", t2)),
                    rule_name=name,
                    source_predicates=[name],
                    dependencies=[st],
                    canonical_key=f"{name}::{st.to_str()}",
                )
            elif name == "area3_affine":
                expr, extra_deps, reason = self.proof_state.dep_graph.ar.area3_system.build_formula_affine_expr(st)
                if expr is None:
                    continue
                deps = [st]
                for dep_stmt in extra_deps:
                    if dep_stmt not in deps:
                        deps.append(dep_stmt)
                add_area_eq(
                    sp.Eq(expr, 0),
                    rule_name="area3_affine_formula",
                    source_predicates=["area3_affine"],
                    dependencies=deps,
                    canonical_key=f"area3_affine_formula::{st.to_str()}::{reason or ''}",
                )
            elif name == "midp":
                m, p, q = st.args
                for r in self._all_points():
                    if r.name not in relevant_names or r.name in {m.name, p.name, q.name}:
                        continue
                    add_area_eq(
                        sp.Eq(
                            get_area_var("triangle", (r, p, m)),
                            get_area_var("triangle", (r, m, q)),
                        ),
                        rule_name="midpoint_equal_area",
                        source_predicates=["midp"],
                        dependencies=[st],
                        canonical_key=f"midpoint_equal_area::{st.to_str()}::{r.name}",
                    )
                    add_area_eq(
                        sp.Eq(
                            get_area_var("triangle", (r, p, q)),
                            get_area_var("triangle", (r, p, m))
                            + get_area_var("triangle", (r, m, q)),
                        ),
                        rule_name="triangle_split_area",
                        source_predicates=["midp"],
                        dependencies=[st],
                        canonical_key=f"triangle_split_area::{st.to_str()}::{r.name}",
                    )

        return equations, equation_metadata, area_symbol_labels

    def _build_length_affine_feedback(self, goal: Statement) -> dict[str, Any]:
        terms, _const = goal.args
        target_symbols = [
            _length_system_symbol(_seg_key(term.p, term.q))
            for term in terms
        ]
        records = list(self.proof_state.dep_graph.ar.length_system.equations_by_key.values())
        equations = [record.eq for record in records]
        equation_metadata = [
            {
                "rule_name": record.source_rule,
                "rule_names": [record.source_rule] if record.source_rule else [],
                "source_predicates": list(record.source_predicates),
                "equation_fingerprint": record.equation_fingerprint or record.canonical_key,
                "dependencies": [st.to_str() for st in record.dependencies],
            }
            for record in records
        ]
        context = _collect_relation_context(
            equations=equations,
            equation_metadata=equation_metadata,
            target_symbols=target_symbols,
            equation_formatter=lambda eq, target_set: _format_generic_relation_equation(
                eq,
                target_symbols=target_set,
                expr_formatter=_format_length_expr_for_feedback,
            ),
            symbol_formatter=_format_length_expr_for_feedback,
            value_formatter=_format_length_expr_for_feedback,
        )
        relation_expr = self._length_affine_goal_expr(goal)
        return {
            "target_type": "length_affine",
            "relation": f"{_format_length_expr_for_feedback(relation_expr)} = 0",
            "system": "length",
            "status": "not_proven",
            "related_relations": context["related_relations"],
            "known_values": context["known_values"],
            "unconnected_terms": context["unconnected_terms"],
        }

    def _build_angle_affine_feedback(self, goal: Statement) -> dict[str, Any]:
        terms, _const = goal.args
        target_symbols = [
            self.proof_state.dep_graph.ar.angle3_system.symbol_for_points(
                term.a, term.b, term.c
            )
            for term in terms
        ]
        records = list(self.proof_state.dep_graph.ar.angle3_system._all_records())
        equations = [record.eq for record in records]
        equation_metadata = [
            {
                "rule_name": record.source_rule,
                "rule_names": [record.source_rule] if record.source_rule else [],
                "source_predicates": list(record.source_predicates),
                "equation_fingerprint": record.equation_fingerprint or record.canonical_key,
                "dependencies": [st.to_str() for st in record.dependencies],
            }
            for record in records
        ]
        context = _collect_relation_context(
            equations=equations,
            equation_metadata=equation_metadata,
            target_symbols=target_symbols,
            equation_formatter=lambda eq, target_set: _format_generic_relation_equation(
                eq,
                target_symbols=target_set,
                expr_formatter=_format_angle_expr_for_feedback,
            ),
            symbol_formatter=_format_angle_expr_for_feedback,
            value_formatter=_format_angle_expr_for_feedback,
        )
        relation_expr = self._angle_affine_goal_expr(goal)
        return {
            "target_type": "angle3_affine",
            "relation": f"{_format_angle_expr_for_feedback(relation_expr)} = 0",
            "system": "angle",
            "status": "not_proven",
            "related_relations": context["related_relations"],
            "known_values": context["known_values"],
            "unconnected_terms": context["unconnected_terms"],
        }

    def _build_area_affine_feedback(self, goal: Statement) -> dict[str, Any]:
        terms, _const = goal.args
        relevant_names = self._collect_relevant_point_names(goal)
        target_symbols = [
            self.proof_state.dep_graph.ar.area3_system.symbol_for_points(
                term.a, term.b, term.c
            )
            for term in terms
        ]
        equations, equation_metadata, area_symbol_labels = self._build_area_feedback_equations(
            relevant_names=relevant_names,
        )
        relation_expr, goal_symbol_labels = self._area_affine_goal_expr(goal)
        area_symbol_labels.update(goal_symbol_labels)
        expr_formatter = lambda expr: _format_area_expr_for_feedback(
            expr,
            symbol_labels=area_symbol_labels,
        )
        context = _collect_relation_context(
            equations=equations,
            equation_metadata=equation_metadata,
            target_symbols=target_symbols,
            equation_formatter=lambda eq, target_set: _format_generic_relation_equation(
                eq,
                target_symbols=target_set,
                expr_formatter=expr_formatter,
            ),
            symbol_formatter=expr_formatter,
            value_formatter=expr_formatter,
        )
        return {
            "target_type": "area3_affine",
            "relation": f"{expr_formatter(relation_expr)} = 0",
            "system": "area",
            "status": "not_proven",
            "related_relations": context["related_relations"],
            "known_values": context["known_values"],
            "unconnected_terms": context["unconnected_terms"],
        }

    def _build_scompute_affine_expression_text(self, goal: Statement) -> str:
        terms, const = goal.args
        expr = sp.simplify(const)
        symbol_labels: dict[str, str] = {}
        for idx, (shape, points, coeff) in enumerate(terms):
            sym = sp.Symbol(f"AFF_AREA_TERM_{idx}")
            symbol_labels[sym.name] = self._area_target_text(shape, tuple(points))
            expr += sp.simplify(coeff) * sym
        return _format_area_expr_for_feedback(expr, symbol_labels=symbol_labels)

    def _build_affine_feedback(
        self,
        goal: Statement,
        *,
        system_name: str,
    ) -> dict[str, Any]:
        if sp is None:
            return {
                "target_type": system_name,
                "status": "not_proven",
                "related_relations": [],
                "known_values": [],
                "unconnected_terms": [],
            }
        if system_name == "length_affine":
            return self._build_length_affine_feedback(goal)
        if system_name == "angle3_affine":
            return self._build_angle_affine_feedback(goal)
        if system_name == "area3_affine":
            return self._build_area_affine_feedback(goal)
        return {
            "target_type": system_name,
            "status": "not_proven",
            "related_relations": [],
            "known_values": [],
            "unconnected_terms": [],
        }

    def _find_lconst(self, a: Point, b: Point) -> Optional[Statement]:
        target = _seg_key(a, b)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "lconst":
                continue
            p, q, _ = st.args
            if _seg_key(p, q) == target:
                return st
        return None

    def _find_l2const(self, a: Point, b: Point) -> Optional[Statement]:
        target = _seg_key(a, b)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "l2const":
                continue
            p, q, _ = st.args
            if _seg_key(p, q) == target:
                return st
        return None

    def _find_rconst(self, a: Point, b: Point, c: Point, d: Point) -> tuple[Optional[Statement], Optional[Fraction]]:
        line1 = _line_key(a, b)
        line2 = _line_key(c, d)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "rconst":
                continue
            p0, p1, p2, p3, r = st.args
            s1 = _line_key(p0, p1)
            s2 = _line_key(p2, p3)
            if s1 == line1 and s2 == line2:
                return st, r
            if s1 == line2 and s2 == line1 and r != 0:
                return st, Fraction(1, 1) / r
        return None, None

    def _find_aconst(self, a: Point, b: Point, c: Point, d: Point) -> tuple[Optional[Statement], Optional[Fraction]]:
        line1 = _line_key(a, b)
        line2 = _line_key(c, d)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "aconst":
                continue
            p0, p1, p2, p3, ang = st.args
            s1 = _line_key(p0, p1)
            s2 = _line_key(p2, p3)
            if s1 == line1 and s2 == line2:
                return st, ang % 1
            if s1 == line2 and s2 == line1:
                return st, (-ang) % 1
        return None, None

    def _find_angle3_const(
        self, a: Point, b: Point, c: Point
    ) -> tuple[Optional[Statement], Optional[Fraction]]:
        target = tuple(sorted((a.name, c.name), key=_name_key)) + (b.name,)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "angle3_const":
                continue
            p0, p1, p2, value = st.args
            current = tuple(sorted((p0.name, p2.name), key=_name_key)) + (p1.name,)
            if current == target:
                return st, value
        return None, None

    def _find_angle3_value(
        self, a: Point, b: Point, c: Point
    ) -> tuple[Optional[Statement], Optional[Any]]:
        target = tuple(sorted((a.name, c.name), key=_name_key)) + (b.name,)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "angle3_value":
                continue
            p0, p1, p2, value = st.args
            current = tuple(sorted((p0.name, p2.name), key=_name_key)) + (p1.name,)
            if current == target:
                return st, value
        return None, None

    def _finalize_strict_angle_result(
        self,
        *,
        goal: Statement,
        method: str,
        result_value: Any,
        dependencies: list[Statement],
        debug: dict[str, Any],
        source_predicate: str,
    ) -> NumericSolveResult:
        rational_value = maybe_rational(result_value)
        debug["method"] = method
        debug["answer_type"] = "ordinary_angle" if rational_value is not None else "angle_expr"
        debug["answer"] = (
            fraction_to_ordinary_angle(rational_value)
            if rational_value is not None
            else _angle_expr_token(result_value)
        )
        debug["exact_answer"] = _angle_expr_token(result_value)
        degree_display = _angle_degree_display(result_value)
        if degree_display is not None:
            debug["display_answer"] = degree_display
        debug["source_predicate"] = source_predicate
        debug["dependencies"] = [st.to_str() for st in dependencies]
        self._mark_strict(debug, True)
        if rational_value is not None:
            return self._insert_exact_statement(
                goal=goal,
                method=method,
                tokens=(
                    "angle3_const",
                    goal.args[0].name,
                    goal.args[1].name,
                    goal.args[2].name,
                    fraction_to_ordinary_angle(rational_value),
                ),
                dependencies=dependencies,
                debug=debug,
            )
        return self._insert_exact_statement(
            goal=goal,
            method=method,
            tokens=(
                "angle3_value",
                goal.args[0].name,
                goal.args[1].name,
                goal.args[2].name,
                _angle_expr_token(result_value),
            ),
            dependencies=dependencies,
            debug=debug,
        )

    def _build_angle3_target_feedback(
        self,
        goal: Statement,
        *,
        keep_pure_triangle_sum: bool = False,
    ) -> dict[str, Any]:
        a, b, c = goal.args
        target = _angle_target_label(a, b, c)
        self._write_numeric_trace(
            "angle3_target_feedback_start",
            goal,
            keep_pure_triangle_sum=keep_pure_triangle_sum,
        )
        if sp is None:
            return {
                "target": target,
                "target_symbol": None,
                "target_in_angle_system": False,
                "target_const": None,
                "target_local_relations": [],
            }

        stage_t0 = time.perf_counter()
        self._write_numeric_trace("angle3_target_feedback_records_start", goal)
        target_var = self.proof_state.dep_graph.ar.angle3_system.symbol_for_points(a, b, c)
        records = list(self.proof_state.dep_graph.ar.angle3_system._all_records())
        target_const: str | None = None
        equations = [record.eq for record in records]
        self._write_numeric_trace(
            "angle3_target_feedback_records_collect_end",
            goal,
            elapsed_time_s=time.perf_counter() - stage_t0,
            record_count=len(records),
            equation_count=len(equations),
        )
        stage_t0 = time.perf_counter()
        self._write_numeric_trace("angle3_target_feedback_metadata_build_start", goal)
        equation_metadata = [
            {
                "rule_names": [record.source_rule],
                "source_predicates": list(record.source_predicates),
                # Keep metadata lightweight here. Full human-readable formatting
                # is only needed for the small set of target-related relations
                # selected later by _collect_angle_target_local_relations().
                "equation_fingerprint": record.equation_fingerprint
                or record.canonical_key,
            }
            for record in records
        ]
        self._write_numeric_trace(
            "angle3_target_feedback_records_end",
            goal,
            elapsed_time_s=time.perf_counter() - stage_t0,
            record_count=len(records),
            equation_count=len(equations),
        )

        stage_t0 = time.perf_counter()
        self._write_numeric_trace("angle3_target_feedback_subset_start", goal)
        selected_indices, support_symbols, subset_debug = _select_angle_feedback_subset(
            equations=equations,
            equation_metadata=equation_metadata,
            target_var=target_var,
        )
        selected_equations = [equations[idx] for idx in selected_indices]
        selected_equation_metadata = [equation_metadata[idx] for idx in selected_indices]
        self._write_numeric_trace(
            "angle3_target_feedback_subset_end",
            goal,
            elapsed_time_s=time.perf_counter() - stage_t0,
            selected_equation_count=len(selected_equations),
            selected_support_symbol_count=len(support_symbols),
            **subset_debug,
        )

        stage_t0 = time.perf_counter()
        self._write_numeric_trace("angle3_target_feedback_substitutions_start", goal)
        constant_known_values = self._collect_feedback_known_system_values(
            self.proof_state.dep_graph,
            equations=selected_equations,
            include_ratio=False,
            simplify_values=False,
        )
        constant_substitutions, constant_resolved_values = (
            self._build_feedback_constant_substitutions(
                known_values=constant_known_values,
                target_var=target_var,
                equation_formatter=_format_angle_support_equation_fast,
                simplify_values=False,
            )
        )
        if self.config.get("angle3_feedback_substitutions", False):
            feedback_support_substitutions = _extract_angle_feedback_substitutions(
                equations=selected_equations,
                target_var=target_var,
                candidate_symbols=support_symbols,
            )
            feedback_resolved_values = _compute_feedback_resolved_values(
                feedback_support_substitutions
            )
            feedback_support_substitutions = _augment_angle_feedback_substitutions_with_resolved_values(
                feedback_support_substitutions,
                resolved_values=feedback_resolved_values,
                target_var=target_var,
            )
            feedback_support_substitutions = self._merge_feedback_substitution_rows(
                feedback_support_substitutions,
                constant_substitutions,
            )
            feedback_resolved_values.update(constant_resolved_values)
        else:
            feedback_support_substitutions = constant_substitutions
            feedback_resolved_values = constant_resolved_values
        feedback_resolved_symbols = set(feedback_resolved_values)
        self._write_numeric_trace(
            "angle3_target_feedback_substitutions_end",
            goal,
            elapsed_time_s=time.perf_counter() - stage_t0,
            substitution_count=len(feedback_support_substitutions),
            resolved_symbol_count=len(feedback_resolved_symbols),
            skipped=not self.config.get("angle3_feedback_substitutions", False),
        )

        stage_t0 = time.perf_counter()
        self._write_numeric_trace("angle3_target_feedback_relations_start", goal)
        relations = _collect_angle_target_local_relations(
            equations=selected_equations,
            equation_metadata=selected_equation_metadata,
            target_var=target_var,
            support_substitutions=feedback_support_substitutions,
            resolved_symbols=feedback_resolved_symbols,
            max_relations=12,
        )
        relations = _filter_generic_angle_feedback_relations(
            relations,
            keep_pure_triangle_sum=keep_pure_triangle_sum,
        )
        self._write_numeric_trace(
            "angle3_target_feedback_relations_end",
            goal,
            elapsed_time_s=time.perf_counter() - stage_t0,
            relation_count=len(relations),
        )

        stage_t0 = time.perf_counter()
        self._write_numeric_trace("angle3_target_feedback_target_const_start", goal)
        for eq in selected_equations:
            if target_var not in getattr(eq, "free_symbols", set()):
                continue
            solved = _solve_target_angle_expr(eq, target_var=target_var)
            if solved is None:
                continue
            simplified, _ = _apply_angle_feedback_substitution_steps_fast(
                solved,
                substitutions=feedback_support_substitutions,
                resolved_symbols=feedback_resolved_symbols,
                target_var=target_var,
            )
            if not getattr(simplified, "free_symbols", set()):
                target_const = _angle_constant_text_fast(simplified)
                if target_const is None:
                    target_const = _format_angle_expr_for_feedback_fast(simplified)
                break
        self._write_numeric_trace(
            "angle3_target_feedback_target_const_end",
            goal,
            elapsed_time_s=time.perf_counter() - stage_t0,
            target_const=target_const,
        )

        payload = {
            "target": target,
            "target_symbol": getattr(target_var, "name", str(target_var)),
            "target_in_angle_system": bool(relations),
            "target_const": target_const,
            "target_local_relations": relations,
            "feedback_support_substitutions": [
                row["equation"] for row in feedback_support_substitutions
            ],
            "feedback_resolved_symbols": [
                _format_angle_expr_for_feedback(sym)
                for sym in sorted(feedback_resolved_symbols, key=lambda s: s.name)
            ],
        }
        self._write_numeric_trace(
            "angle3_target_feedback_end",
            goal,
            target_in_angle_system=payload["target_in_angle_system"],
            target_const=target_const,
            relation_count=len(relations),
        )
        return payload

    def _find_line_relation(
        self, predicate_name: str, a: Point, b: Point, c: Point, d: Point
    ) -> Optional[Statement]:
        return find_strict_line_relation_equivalent(
            self.proof_state.dep_graph, predicate_name, a, b, c, d
        )

    def _has_direct_length_const(self, a: Point, b: Point) -> bool:
        return self._find_lconst(a, b) is not None or self._find_l2const(a, b) is not None

    def _angle3_trig_fallback_ready(
        self,
        trig_compute_name: str,
        a: Point,
        b: Point,
        c: Point,
    ) -> tuple[bool, str]:
        analysis = self._analyze_angle3_trig_fallback_candidate(
            trig_compute_name, a, b, c
        )
        return bool(analysis.get("ready")), str(
            analysis.get("reason") or "insufficient_known_quantities"
        )

    def _explicit_triangle_branch_for_angle(
        self,
        a: Point,
        b: Point,
        c: Point,
    ) -> tuple[str | None, tuple[Statement, ...]]:
        target_names = {a.name, b.name, c.name}
        deps: list[Statement] = []
        for st in tuple(self.proof_state.dep_graph.hyper_graph.keys()):
            if st.predicate.NAME != "perp" or len(st.args) != 4:
                continue
            triple = _shared_vertex_on_two_lines(*st.args)
            if triple is None:
                continue
            left, vertex, right = triple
            if {left.name, vertex.name, right.name} != target_names:
                continue
            deps.append(st)
            if vertex.name == b.name:
                return "right", (st,)
            if b.name in {left.name, right.name}:
                return "acute", (st,)
        return None, tuple(deps[:1])

    def _angle3_trig_bridge_unique(
        self,
        trig_compute_name: str,
        a: Point,
        b: Point,
        c: Point,
    ) -> tuple[bool, str]:
        if trig_compute_name == "cos_compute":
            return True, "cos_bridge_unique"
        if trig_compute_name != "sin_compute":
            return False, "unsupported_trig_bridge"
        branch, _ = self._explicit_triangle_branch_for_angle(a, b, c)
        if branch == "acute":
            return True, "sin_acute_branch_unique"
        if branch == "right":
            return True, "sin_right_angle_unique"
        return False, "sin_bridge_not_unique"

    def _prepare_trig_goal_formula_residuals(
        self,
        goal: Statement,
        *,
        trig_kind: str,
    ) -> dict[str, Any]:
        if sp is None:
            return {
                "ready": False,
                "unsupported_reason": "sympy_not_available",
            }
        from newclid.algebraic_reasoning.closures.length_closure import (
            LengthClosureContext,
            LengthEquationExtractor,
        )

        stage_t0 = time.perf_counter()
        self._write_numeric_trace("trig_goal_formula_start", goal)
        relevant_names = self._collect_relevant_point_names(goal)
        bundle = LengthEquationExtractor(
            LengthClosureContext(
                goal=goal,
                solver=self,
                proof_state=self.proof_state,
                dep_graph=self.proof_state.dep_graph,
                relevant_names=relevant_names,
                config=self.config,
                debug_enabled=self.debug_enabled,
            )
        ).extract()
        self._write_numeric_trace(
            "trig_goal_formula_extract_end",
            goal,
            elapsed_time_s=time.perf_counter() - stage_t0,
            equation_count=len(bundle.equations),
        )
        a, b, c = goal.args
        target_symbol = trig_symbol(trig_kind, a, b, c)
        target_rows: list[tuple[Any, list[Statement]]] = []
        for idx, eq in enumerate(bundle.equations):
            if target_symbol not in getattr(eq, "free_symbols", set()):
                continue
            deps = (
                bundle.equation_dependency_lists[idx]
                if idx < len(bundle.equation_dependency_lists)
                else []
            )
            target_rows.append((eq, deps))
        max_target_equations = int(
            self.config.get("trig_goal_formula_max_target_equations", 12)
        )
        if max_target_equations > 0:
            target_rows = target_rows[:max_target_equations]
        target_equations = [eq for eq, _ in target_rows]
        target_dependencies = [deps for _, deps in target_rows]
        base_debug: dict[str, Any] = {
            "goal_formula_extraction": bundle.debug,
            "goal_formula_target_symbol": str(target_symbol),
            "goal_formula_equation_count": len(bundle.equations),
            "goal_formula_target_equation_count": len(target_equations),
        }
        if not target_equations:
            base_debug["goal_formula_ready_equation_count"] = 0
            base_debug["unsupported_reason"] = "goal_formula_no_target_equation"
            return {
                "ready": False,
                "target_symbol": target_symbol,
                "target_equations": [],
                "target_dependencies": [],
                "known_values": {},
                "known_value_dependencies": {},
                "ready_equations": [],
                "ready_dependencies": [],
                "debug": base_debug,
            }

        stage_t0 = time.perf_counter()
        known_values, known_value_dependencies = self._collect_known_formula_values(
            self.proof_state.dep_graph,
            equations=target_equations,
        )
        self._write_numeric_trace(
            "trig_goal_formula_known_values_end",
            goal,
            elapsed_time_s=time.perf_counter() - stage_t0,
            known_value_count=len(known_values),
        )
        ready_equations: list[Any] = []
        ready_dependencies: list[list[Statement]] = []
        for eq, deps in zip(target_equations, target_dependencies):
            try:
                lhs = sp.simplify(eq.lhs.subs(known_values))
                rhs = sp.simplify(eq.rhs.subs(known_values))
                delta_symbols = set(getattr(sp.simplify(lhs - rhs), "free_symbols", set()))
            except Exception:
                continue
            if delta_symbols and delta_symbols.issubset({target_symbol}):
                ready_equations.append(sp.Eq(lhs, rhs, evaluate=False))
                ready_dependencies.append(deps)
        base_debug["goal_formula_known_values"] = {
            str(sym): _length_token(val) for sym, val in known_values.items()
        }
        base_debug["goal_formula_known_value_dependencies"] = {
            str(sym): [st.to_str() for st in known_value_dependencies.get(sym, [])]
            for sym in known_values
        }
        base_debug["goal_formula_ready_equation_count"] = len(ready_equations)
        if not ready_equations:
            base_debug["unsupported_reason"] = "goal_formula_not_ready"
        return {
            "ready": bool(ready_equations),
            "target_symbol": target_symbol,
            "target_equations": target_equations,
            "target_dependencies": target_dependencies,
            "known_values": known_values,
            "known_value_dependencies": known_value_dependencies,
            "ready_equations": ready_equations,
            "ready_dependencies": ready_dependencies,
            "debug": base_debug,
        }

    def _analyze_angle3_trig_fallback_candidate(
        self,
        trig_compute_name: str,
        a: Point,
        b: Point,
        c: Point,
    ) -> dict[str, Any]:
        analysis: dict[str, Any] = {
            "trig_compute_name": trig_compute_name,
            "ready": False,
            "reason": "insufficient_known_quantities",
            "score": 0,
        }
        if trig_compute_name not in {"cos_compute", "sin_compute"}:
            analysis["reason"] = "unsupported_trig_fallback"
            return analysis

        bridge_unique, bridge_reason = self._angle3_trig_bridge_unique(
            trig_compute_name, a, b, c
        )
        analysis["bridge_unique"] = bridge_unique
        analysis["bridge_reason"] = bridge_reason
        if trig_compute_name == "sin_compute" and not bridge_unique:
            analysis["reason"] = bridge_reason
            return analysis

        direct_trig_st, direct_trig_value = self._find_direct_trig_const(
            trig_compute_name, a, b, c
        )
        if direct_trig_st is not None and direct_trig_value is not None:
            analysis["ready"] = True
            analysis["reason"] = "direct_trig_const"
            analysis["score"] = 1000
            analysis["direct_trig_value"] = _length_token(direct_trig_value)
            analysis["dependencies"] = [direct_trig_st.to_str()]
            return analysis

        trig_goal = Statement.from_tokens(
            (trig_compute_name, a.name, b.name, c.name),
            self.proof_state.dep_graph,
        )
        if trig_goal is None:
            analysis["reason"] = "trig_goal_parse_failed"
            return analysis

        right_expr, right_deps, right_reason = self._right_triangle_trig_expr(
            trig_compute_name, a, b, c
        )
        analysis["right_triangle_reason"] = right_reason
        if right_expr is not None:
            analysis["ready"] = True
            analysis["reason"] = "right_triangle_definition_ready"
            analysis["score"] = 800
            analysis["dependencies"] = [st.to_str() for st in right_deps]
            return analysis

        trig_kind = "cos" if trig_compute_name == "cos_compute" else "sin"
        residual_info = self._prepare_trig_goal_formula_residuals(
            trig_goal,
            trig_kind=trig_kind,
        )
        residual_debug = residual_info.get("debug") or {}
        analysis["goal_formula_debug"] = residual_debug
        known_values = residual_info.get("known_values") or {}
        ready_equations = residual_info.get("ready_equations") or []
        if ready_equations:
            analysis["ready"] = True
            analysis["reason"] = "goal_formula_ready"
            analysis["score"] = 500 + 10 * len(ready_equations) + min(len(known_values), 9)
        else:
            analysis["reason"] = str(
                residual_debug.get("unsupported_reason") or "goal_formula_not_ready"
            )
        return analysis

    def _rank_angle3_trig_fallback_candidates(
        self,
        a: Point,
        b: Point,
        c: Point,
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for trig_compute_name in ("cos_compute", "sin_compute"):
            candidates.append(
                self._analyze_angle3_trig_fallback_candidate(
                    trig_compute_name, a, b, c
                )
            )
        candidates.sort(
            key=lambda item: (
                1 if item.get("ready") else 0,
                int(item.get("score") or 0),
                1 if item.get("trig_compute_name") == "cos_compute" else 0,
            ),
            reverse=True,
        )
        return candidates


    def _find_cong(self, a: Point, b: Point, c: Point, d: Point) -> Optional[Statement]:
        target = {_seg_key(a, b), _seg_key(c, d)}
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "cong":
                continue
            p0, p1, p2, p3 = st.args[:4]
            if {_seg_key(p0, p1), _seg_key(p2, p3)} == target:
                return st
        return None

    def _find_shape_statement(
        self, shape_name: str, points: tuple[Point, ...]
    ) -> Optional[Statement]:
        target = (shape_name,) + tuple(p.name for p in points)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "shape":
                continue
            st_shape = st.args[0]
            st_points = st.args[1:]
            if (st_shape,) + tuple(p.name for p in st_points) == target:
                return st
        return None

    def _shape_declaration_dependencies(
        self, shape_name: str, points: tuple[Point, ...]
    ) -> list[Statement]:
        st = self._find_shape_statement(shape_name, points)
        if st is not None:
            return [st]

        if shape_name == "kite" and len(points) == 4:
            a, b, c, d = points
            first = self._find_cong(a, b, a, d)
            second = self._find_cong(c, b, c, d)
            if first is not None and second is not None:
                return [first, second]
            alt_first = self._find_cong(a, b, b, c)
            alt_second = self._find_cong(c, d, d, a)
            if alt_first is not None and alt_second is not None:
                return [alt_first, alt_second]

        point_names = tuple(p.name for p in points)
        accepted: dict[str, tuple[str, ...]] = {
            "rectangle": ("rectangle",),
            "square": ("square", "isquare"),
            "parallelogram": ("parallelogram",),
            "rhombus": ("rhombus",),
            "trapezoid": ("trapezoid", "iso_trapezoid", "r_trapezoid"),
            "kite": ("kite",),
        }
        allowed = accepted.get(shape_name, ())
        if not allowed:
            return []
        for sentence_name, sentence_args in self._construction_sentences():
            if sentence_name not in allowed:
                continue
            if tuple(sentence_args[: len(point_names)]) == point_names:
                return []
        return []

    def _has_shape_declaration(self, shape_name: str, points: tuple[Point, ...]) -> bool:
        deps = self._shape_declaration_dependencies(shape_name, points)
        if deps:
            return True
        if shape_name == "parallelogram" and len(points) == 4:
            a, b, c, d = points
            if (
                self._find_line_relation("para", a, b, c, d) is not None
                and self._find_line_relation("para", b, c, d, a) is not None
            ):
                return True
        if shape_name == "trapezoid" and len(points) == 4:
            a, b, c, d = points
            if self._find_line_relation("para", a, b, c, d) is not None:
                return True
        point_names = tuple(p.name for p in points)
        accepted: dict[str, tuple[str, ...]] = {
            "rectangle": ("rectangle",),
            "square": ("square", "isquare"),
            "parallelogram": ("parallelogram",),
            "trapezoid": ("trapezoid", "iso_trapezoid", "r_trapezoid"),
            "kite": ("kite",),
        }
        allowed = accepted.get(shape_name, ())
        if not allowed:
            return False
        for sentence_name, sentence_args in self._construction_sentences():
            if sentence_name in allowed and tuple(sentence_args[: len(point_names)]) == point_names:
                return True
        return False

    def _direct_length_expr(
        self, a: Point, b: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        st = self._find_lconst(a, b)
        if st is not None:
            return st.args[2], [st], None
        st2 = self._find_l2const(a, b)
        if st2 is not None and sp is not None:
            value = length_expr_to_sympy(st2.args[2])
            return sp.simplify(sp.sqrt(value)), [st2], None
        expr, deps, reason = self._incenter_radius_expr(a, b)
        if expr is not None:
            return expr, deps, reason
        return None, [], "missing_length"

    def _computed_length_expr(
        self, a: Point, b: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        expr, deps, reason = self._direct_length_expr(a, b)
        if expr is not None:
            return expr, deps, reason
        lookup = self._ensure_lconst(a, b)
        if lookup.value is not None and lookup.statement is not None:
            return lookup.value, [lookup.statement], None
        return None, [], lookup.reason or reason

    def _direct_angle_fraction(
        self, a: Point, b: Point, c: Point, d: Point
    ) -> tuple[Optional[Fraction], list[Statement], Optional[str]]:
        st, ang = self._find_aconst(a, b, c, d)
        if st is not None and ang is not None:
            return ang, [st], None
        st = self._find_line_relation("perp", a, b, c, d)
        if st is not None:
            return Fraction(1, 2), [st], None
        st = self._find_line_relation("para", a, b, c, d)
        if st is not None:
            return Fraction(0, 1), [st], None
        return None, [], "missing_angle"

    def _all_points(self) -> list[Point]:
        return list(self.proof_state.symbols_graph.nodes_of_type(Point))

    def _circle_centers_for_points(self, points: tuple[Point, ...]) -> list[tuple[Point, Statement]]:
        target = {p.name for p in points}
        centers: list[tuple[Point, Statement]] = []
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "circle" or len(st.args) < len(points) + 1:
                continue
            center = st.args[0]
            members = {p.name for p in st.args[1:]}
            if target.issubset(members):
                centers.append((center, st))
        return centers

    def _incenter_radius_expr(
        self, a: Point, b: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        target = _seg_key(a, b)
        def build_formula(
            incenter_st: Statement,
            p: Point,
            q: Point,
            r: Point,
            extra_deps: list[Statement],
        ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
            area_expr, area_deps, area_reason = self._triangle_area_expr(p, q, r)
            if area_expr is None:
                return None, [incenter_st] + extra_deps, area_reason or "missing_triangle_area_relation"
            perimeter_expr = sp.Integer(0)
            perimeter_deps: list[Statement] = []
            for u, v in ((p, q), (q, r), (r, p)):
                side_expr, side_deps, side_reason = self._computed_length_expr(u, v)
                if side_expr is None:
                    return None, [incenter_st] + extra_deps + perimeter_deps, side_reason or "missing_perimeter_side"
                perimeter_expr += length_expr_to_sympy(side_expr)
                perimeter_deps.extend(side_deps)
            if sp.simplify(perimeter_expr) == 0:
                return None, [incenter_st] + extra_deps + area_deps + perimeter_deps, "degenerate_perimeter"
            expr = sp.simplify(2 * length_expr_to_sympy(area_expr) / perimeter_expr)
            deps = [incenter_st] + extra_deps + area_deps + perimeter_deps
            unique_deps: list[Statement] = []
            seen: set[Statement] = set()
            for dep in deps:
                if dep in seen:
                    continue
                seen.add(dep)
                unique_deps.append(dep)
            return expr, unique_deps, "incenter_radius_formula"

        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "incenter2" or len(st.args) != 7:
                continue
            x, y, z, i, p, q, r = st.args
            if target not in {_seg_key(i, x), _seg_key(i, y), _seg_key(i, z)}:
                continue
            return build_formula(st, p, q, r, [])
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "incenter" or len(st.args) != 4:
                continue
            i, p, q, r = st.args
            side_specs = (
                (q, r),
                (r, p),
                (p, q),
            )
            for u, v in side_specs:
                for foot in self._all_points():
                    if target != _seg_key(i, foot):
                        continue
                    coll_st = None
                    for maybe_coll in self.proof_state.dep_graph.hyper_graph.keys():
                        if maybe_coll.predicate.NAME != "coll":
                            continue
                        if {pt.name for pt in maybe_coll.args} == {u.name, v.name, foot.name}:
                            coll_st = maybe_coll
                            break
                    if coll_st is None:
                        continue
                    perp_st = self._find_line_relation("perp", i, foot, u, v)
                    if perp_st is None:
                        perp_st = self._find_line_relation("perp", i, foot, u, foot)
                    if perp_st is None:
                        perp_st = self._find_line_relation("perp", i, foot, foot, v)
                    if perp_st is None:
                        continue
                    return build_formula(st, p, q, r, [coll_st, perp_st])
        return None, [], "missing_incenter_radius_relation"

    def _triangle_height_expr(
        self, base0: Point, base1: Point, vertex: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        for witness in find_triangle_height_witnesses(
            self.proof_state.dep_graph, base0, base1, vertex
        ):
            expr, deps, _ = self._computed_length_expr(vertex, witness.foot)
            if expr is not None:
                return expr, list(witness.dependencies) + deps, None
            return (
                _length_system_symbol(_seg_key(vertex, witness.foot)),
                list(witness.dependencies),
                "symbolic_height_segment",
            )
        return None, [], "missing_height"

    def _parallel_base_height_expr(
        self, base0: Point, base1: Point, other0: Point, other1: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str], Optional[tuple[Point, Point]]]:
        fallback: (
            tuple[Optional[Any], list[Statement], Optional[str], Optional[tuple[Point, Point]]]
            | None
        ) = None
        for witness in find_parallel_base_height_witnesses(
            self.proof_state.dep_graph, base0, base1, other0, other1
        ):
            expr, deps, _ = self._computed_length_expr(witness.start, witness.end)
            all_deps = list(witness.dependencies) + deps
            if expr is not None:
                return expr, all_deps, None, (witness.start, witness.end)
            if fallback is None:
                fallback = (
                    _length_system_symbol(_seg_key(witness.start, witness.end)),
                    all_deps,
                    "symbolic_height_segment",
                    (witness.start, witness.end),
                )
        if fallback is not None:
            return fallback
        return None, [], "missing_height", None

    def _expr_is_fully_numeric(self, expr: Any) -> bool:
        if sp is None:
            try:
                float(expr)
                return True
            except Exception:
                return False
        try:
            return not sp.sympify(expr).free_symbols
        except Exception:
            return False

    def _feedback_unresolved_symbols(self, expr: Any) -> list[str]:
        if sp is None:
            return []
        try:
            symbols = sorted(sp.sympify(expr).free_symbols, key=lambda sym: str(sym))
        except Exception:
            return []
        out: list[str] = []
        for sym in symbols:
            name = str(sym)
            if name.startswith("LEN__"):
                parts = [part for part in name.split("__")[1:] if part]
                if len(parts) == 2:
                    out.append("".join(parts))
                    continue
            out.append(name)
        return out

    def _strict_trig_expr(
        self, trig_name: str, a: Point, b: Point, c: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        if sp is None:
            return None, [], "sympy_not_available"
        direct_st, direct_val = self._find_direct_trig_const(trig_name, a, b, c)
        if direct_st is not None and direct_val is not None:
            return (
                _trig_value_expr(direct_val),
                [direct_st],
                None,
            )
        trig_goal = Statement.from_tokens((trig_name, a.name, b.name, c.name), self.proof_state.dep_graph)
        if trig_goal is None:
            return None, [], "trig_goal_parse_failed"
        trig_result = self._solve_trig_compute(trig_goal)
        if trig_result.debug.get("solved") is not True:
            return None, [], trig_result.debug.get("unsupported_reason") or "missing_trig"
        if trig_result.debug.get("strict_validation") is False:
            return None, [], "coordinate_model_only"
        answer = trig_result.debug.get("answer")
        if not answer:
            return None, [], "missing_trig"
        try:
            value = length_expr_to_sympy(str_to_length_expr(str(answer)))
        except Exception:
            return None, [], "trig_value_parse_failed"
        deps = [trig_result.inserted_statement] if trig_result.inserted_statement else []
        return sp.simplify(value), deps, None

    def _triangle_sine_area_expr(
        self, a: Point, b: Point, c: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        if sp is None:
            return None, [], "sympy_not_available"
        for x, v, y in ((b, a, c), (a, b, c), (a, c, b)):
            side1, deps1, reason1 = self._computed_length_expr(v, x)
            if side1 is None:
                continue
            side2, deps2, reason2 = self._computed_length_expr(v, y)
            if side2 is None:
                continue
            sin_expr, sin_deps, sin_reason = self._strict_trig_expr("sin_compute", x, v, y)
            if sin_expr is None:
                continue
            expr = sp.simplify(
                length_expr_to_sympy(side1) * length_expr_to_sympy(side2) * sin_expr / 2
            )
            return expr, deps1 + deps2 + sin_deps, "triangle_sine_area"
        return None, [], "missing_triangle_sine_area_relation"

    def _triangle_inradius_witnesses(
        self, a: Point, b: Point, c: Point
    ) -> list[tuple[Point, Point, list[Statement]]]:
        target = {a.name, b.name, c.name}
        out: list[tuple[Point, Point, list[Statement]]] = []
        seen: set[tuple[str, str]] = set()

        def add(center: Point, foot: Point, deps: list[Statement]) -> None:
            key = (center.name, foot.name)
            if key in seen:
                return
            seen.add(key)
            out.append((center, foot, deps))

        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME == "incenter2" and len(st.args) == 7:
                x, y, z, i, p, q, r = st.args
                if {p.name, q.name, r.name} != target:
                    continue
                add(i, x, [st])
                add(i, y, [st])
                add(i, z, [st])
            elif st.predicate.NAME == "incenter" and len(st.args) == 4:
                i, p, q, r = st.args
                if {p.name, q.name, r.name} != target:
                    continue
                for u, v in ((q, r), (r, p), (p, q)):
                    for foot in self._all_points():
                        coll_st = None
                        for maybe_coll in self.proof_state.dep_graph.hyper_graph.keys():
                            if maybe_coll.predicate.NAME != "coll":
                                continue
                            if {pt.name for pt in maybe_coll.args} == {u.name, v.name, foot.name}:
                                coll_st = maybe_coll
                                break
                        if coll_st is None:
                            continue
                        perp_st = self._find_line_relation("perp", i, foot, u, v)
                        if perp_st is None:
                            perp_st = self._find_line_relation("perp", i, foot, u, foot)
                        if perp_st is None:
                            perp_st = self._find_line_relation("perp", i, foot, foot, v)
                        if perp_st is None:
                            continue
                        add(i, foot, [st, coll_st, perp_st])
        return out

    def _triangle_inradius_expr(
        self, a: Point, b: Point, c: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        if sp is None:
            return None, [], "sympy_not_available"
        witnesses = self._triangle_inradius_witnesses(a, b, c)
        if not witnesses:
            return None, [], "missing_incenter_radius_relation"
        for center, foot, deps in witnesses:
            st = self._find_lconst(center, foot)
            if st is not None:
                return st.args[2], deps + [st], "triangle_inradius_formula"
            st2 = self._find_l2const(center, foot)
            if st2 is not None:
                value = length_expr_to_sympy(st2.args[2])
                return sp.simplify(sp.sqrt(value)), deps + [st2], "triangle_inradius_formula"
        dep_list: list[Statement] = []
        seen: set[Statement] = set()
        for _center, _foot, deps in witnesses:
            for dep in deps:
                if dep in seen:
                    continue
                seen.add(dep)
                dep_list.append(dep)
        return None, dep_list, "missing_inradius_length"

    def _build_triangle_scompute_feedback(
        self, a: Point, b: Point, c: Point
    ) -> dict[str, Any]:
        def segment_label(p: Point, q: Point) -> str:
            names = sorted((p.name.upper(), q.name.upper()), key=lambda name: (name.lower(), name))
            return "".join(names)

        def length_info(p: Point, q: Point) -> tuple[str, Any | None]:
            label = segment_label(p, q)
            expr, _deps, _reason = self._computed_length_expr(p, q)
            return label, expr

        def known_entry(label: str, expr: Any) -> str:
            text = _length_token(sp.simplify(expr) if sp is not None else expr)
            if text.endswith("/1") and text.count("/") == 1:
                text = text[:-2]
            return f"{label} = {text}"

        candidates: list[dict[str, Any]] = []
        base_height_variants: list[dict[str, Any]] = []
        sine_variants: list[dict[str, Any]] = []

        for idx, (base0, base1, vertex) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
            base_label, base_expr = length_info(base0, base1)
            height_label = f"h_{base_label}"
            height_expr, _height_deps, _height_reason = self._triangle_height_expr(base0, base1, vertex)
            known: list[str] = []
            missing: list[str] = []
            if base_expr is not None:
                known.append(known_entry(base_label, base_expr))
            else:
                missing.append(base_label)
            if height_expr is not None:
                known.append(known_entry(height_label, height_expr))
            else:
                missing.append(height_label)
            base_height_variants.append(
                {
                    "formula_name": "base_height",
                    "formula_label": "base_height",
                    "formula": f"S = 1/2 * {base_label} * {height_label}",
                    "known": known,
                    "missing": missing,
                    "base_label": base_label,
                    "height_label": height_label,
                    "height_vertex": vertex.name.upper(),
                    "_known_count": len(known),
                    "_priority": 0,
                    "_variant": idx,
                }
            )

        for idx, (x, v, y) in enumerate(((b, a, c), (a, b, c), (a, c, b))):
            side1_label, side1_expr = length_info(v, x)
            side2_label, side2_expr = length_info(v, y)
            angle_label = _angle_target_label(x, v, y)
            sin_label = f"sin{angle_label}"
            sin_expr, _sin_deps, _sin_reason = self._strict_trig_expr("sin_compute", x, v, y)
            known = []
            missing = []
            if side1_expr is not None:
                known.append(known_entry(side1_label, side1_expr))
            else:
                missing.append(side1_label)
            if side2_expr is not None:
                known.append(known_entry(side2_label, side2_expr))
            else:
                missing.append(side2_label)
            if sin_expr is not None:
                known.append(known_entry(sin_label, sin_expr))
            else:
                missing.append(sin_label)
            sine_variants.append(
                {
                    "formula_name": "sine_area",
                    "formula_label": "sine_area",
                    "formula": f"S = 1/2 * {side1_label} * {side2_label} * {sin_label}",
                    "known": known,
                    "missing": missing,
                    "angle_label": angle_label,
                    "_known_count": len(known),
                    "_priority": 1,
                    "_variant": idx,
                }
            )

        if base_height_variants:
            base_height_variants.sort(
                key=lambda item: (
                    -int(item.get("_known_count", 0)),
                    int(item.get("_variant", 0)),
                )
            )
            candidates.append(base_height_variants[0])
        if sine_variants:
            sine_variants.sort(
                key=lambda item: (
                    -int(item.get("_known_count", 0)),
                    int(item.get("_variant", 0)),
                )
            )
            candidates.append(sine_variants[0])

        ab_label, ab_expr = length_info(a, b)
        bc_label, bc_expr = length_info(b, c)
        ca_label, ca_expr = length_info(c, a)
        heron_known: list[str] = []
        heron_missing: list[str] = []
        for label, expr in ((ab_label, ab_expr), (bc_label, bc_expr), (ca_label, ca_expr)):
            if expr is not None:
                heron_known.append(known_entry(label, expr))
            else:
                heron_missing.append(label)
        candidates.append(
            {
                "formula_name": "heron",
                "formula_label": "heron",
                "formula": f"S = sqrt(s(s-{ab_label})(s-{bc_label})(s-{ca_label})), s = ({ab_label} + {bc_label} + {ca_label}) / 2",
                "known": heron_known,
                "missing": heron_missing,
                "_known_count": len(heron_known),
                "_priority": 2,
                "_variant": 0,
            }
        )

        inradius_expr, _inradius_deps, inradius_reason = self._triangle_inradius_expr(a, b, c)
        inradius_known = list(heron_known)
        inradius_missing = list(heron_missing)
        if inradius_expr is not None:
            inradius_known.append(known_entry("r", inradius_expr))
        else:
            inradius_missing.append("r")
        candidates.append(
            {
                "formula_name": "inradius",
                "formula_label": "inradius",
                "formula": f"S = 1/2 * ({ab_label} + {bc_label} + {ca_label}) * r",
                "known": inradius_known,
                "missing": inradius_missing,
                "inradius_reason": inradius_reason,
                "_known_count": len(inradius_known),
                "_priority": 3,
                "_variant": 0,
            }
        )

        candidates.sort(
            key=lambda item: (
                -int(item.get("_known_count", 0)),
                int(item.get("_priority", 99)),
                int(item.get("_variant", 0)),
            )
        )
        informative = [item for item in candidates if int(item.get("_known_count", 0)) > 0]
        top = informative[:3]
        for item in top:
            item.pop("_known_count", None)
            item.pop("_priority", None)
            item.pop("_variant", None)
        return {
            "target": "S",
            "shape": "triangle",
            "points": [a.name.upper(), b.name.upper(), c.name.upper()],
            "formula_candidates": top,
            "fallback": None if top else "no_formula_entry",
            "missing_summary": [
                "side_lengths",
                "altitudes",
                "included_angle_sine",
                "triangle_inradius",
                "area_relations",
            ],
        }

    def _feedback_scalar_text(self, expr: Any) -> str:
        value = sp.simplify(expr) if sp is not None else expr
        text = _length_token(value)
        if text.endswith("/1") and text.count("/") == 1:
            text = text[:-2]
        return text

    def _feedback_known_entry(self, label: str, expr: Any) -> str:
        if sp is not None:
            try:
                expr = sp.simplify(expr)
            except Exception:
                pass
        return f"{label} = {_format_length_expr_for_feedback(expr)}"

    def _area_target_text(self, shape_name: str, points: tuple[Point, ...]) -> str:
        return f"S({shape_name} {self._point_cycle_name(points)})"

    def _find_area_const(
        self,
        shape_name: str,
        points: tuple[Point, ...],
    ) -> Optional[Statement]:
        target_key = self._area_key(shape_name, points)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "sconst" or st.args[0] != shape_name:
                continue
            stmt_points = tuple(st.args[1:-1])
            if self._area_key(shape_name, stmt_points) == target_key:
                return st
        return None

    def _polygon_subtriangles(
        self, points: tuple[Point, ...]
    ) -> list[tuple[Point, Point, Point]]:
        if len(points) < 3:
            return []
        return [(points[0], points[i], points[i + 1]) for i in range(1, len(points) - 1)]

    def _candidate_area_relation_priority(self, rule_name: str) -> int:
        priorities = {
            "sconst": 0,
            "teqarea": 0,
            "trconst": 1,
            "contri": 1,
            "contrir": 1,
            "midpoint_equal_area": 2,
            "midpoint_split_area": 3,
            "triangle_split_area": 3,
            "area3_affine_formula": 4,
        }
        return priorities.get(rule_name, 99)

    def _build_scompute_area_relation_feedback(
        self,
        *,
        shape_name: str,
        points: tuple[Point, ...],
        target_var: Any,
        equation_details: list[dict[str, Any]],
        symbol_labels: dict[str, str],
    ) -> dict[str, Any]:
        target_label = self._area_target_text(shape_name, points)
        relations: list[dict[str, Any]] = []
        seen_equations: set[str] = set()
        for detail in equation_details:
            rule_name = str(detail.get("rule_name") or "")
            if rule_name == "shape_triangulation":
                continue
            symbols = [str(item) for item in detail.get("symbols") or [] if item]
            if getattr(target_var, "name", "") not in symbols:
                continue
            equation_text = str(detail.get("equation_display") or detail.get("equation") or "")
            if not equation_text or equation_text in seen_equations:
                continue
            seen_equations.add(equation_text)
            missing = [symbol_labels.get(name, name) for name in symbols if name != target_var.name]
            relations.append(
                {
                    "relation_name": rule_name,
                    "equation": equation_text,
                    "known": [],
                    "missing": missing,
                    "_missing_count": len(missing),
                    "_priority": self._candidate_area_relation_priority(rule_name),
                }
            )
        relations.sort(
            key=lambda item: (
                int(item.get("_missing_count", 0)),
                int(item.get("_priority", 99)),
                str(item.get("equation") or ""),
            )
        )
        top = relations[:3]
        for item in top:
            item.pop("_missing_count", None)
            item.pop("_priority", None)
        return {
            "target": target_label,
            "shape": shape_name,
            "points": [p.name.upper() for p in points],
            "target_in_area_system": bool(top),
            "area_system_relations": top,
        }

    def _build_general_scompute_feedback(
        self,
        shape_name: str,
        points: tuple[Point, ...],
        *,
        area_system_feedback: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if shape_name == "triangle" and len(points) == 3:
            payload = self._build_triangle_scompute_feedback(points[0], points[1], points[2])
        else:
            payload = {
                "target": self._area_target_text(shape_name, points),
                "shape": shape_name,
                "points": [p.name.upper() for p in points],
                "formula_candidates": self._build_nontriangle_scompute_candidates(shape_name, points),
                "fallback": None,
            }
            if not payload["formula_candidates"]:
                payload["fallback"] = "no_formula_entry"

        relation_payload = area_system_feedback or {}
        area_relations = list(relation_payload.get("area_system_relations") or [])
        if area_relations:
            return {
                "target": relation_payload.get("target") or payload.get("target"),
                "shape": shape_name,
                "points": payload.get("points") or [p.name.upper() for p in points],
                "target_in_area_system": True,
                "area_system_relations": area_relations,
                "formula_candidates": [],
                "fallback": None,
            }

        if not payload.get("target") or payload.get("target") == "S":
            payload["target"] = self._area_target_text(shape_name, points)
        payload["shape"] = shape_name
        payload["points"] = payload.get("points") or [p.name.upper() for p in points]
        payload["target_in_area_system"] = False
        payload["area_system_relations"] = []
        return payload

    def _build_nontriangle_scompute_candidates(
        self,
        shape_name: str,
        points: tuple[Point, ...],
    ) -> list[dict[str, Any]]:
        if len(points) < 1:
            return []

        def segment_info(p: Point, q: Point) -> tuple[str, Any | None]:
            label = self._segment_display_name(p, q)
            expr, _deps, _reason = self._computed_length_expr(p, q)
            return label, expr

        def add_candidate(
            out: list[dict[str, Any]],
            *,
            formula_name: str,
            formula: str,
            known: list[str],
            missing: list[str],
            priority: int,
            extra: dict[str, Any] | None = None,
        ) -> None:
            row: dict[str, Any] = {
                "formula_name": formula_name,
                "formula_label": formula_name,
                "formula": formula,
                "known": known,
                "missing": missing,
                "_known_count": len(known),
                "_missing_count": len(missing),
                "_priority": priority,
            }
            if extra:
                row.update(extra)
            out.append(row)

        candidates: list[dict[str, Any]] = []

        if shape_name == "circle":
            if len(points) == 1:
                center = points[0]
                radius_expr, _radius_deps, _radius_reason = self._radius_expr(center)
                radius_label = self._radius_target_text(center)
                known = (
                    [self._feedback_known_entry(radius_label, radius_expr)]
                    if radius_expr is not None
                    else []
                )
                missing = [] if radius_expr is not None else [radius_label]
                add_candidate(
                    candidates,
                    formula_name="circle_area",
                    formula=f"S = π * {radius_label}**2",
                    known=known,
                    missing=missing,
                    priority=0,
                )
            elif len(points) >= 2:
                oa_label, oa_expr = segment_info(points[0], points[1])
                known = [self._feedback_known_entry(oa_label, oa_expr)] if oa_expr is not None else []
                missing = [] if oa_expr is not None else [oa_label]
                add_candidate(
                    candidates,
                    formula_name="circle_area",
                    formula=f"S = π * {oa_label}**2",
                    known=known,
                    missing=missing,
                    priority=0,
                )

        elif shape_name == "sector" and len(points) >= 3:
            a, o, b = points[:3]
            radius_label = self._radius_target_text(o)
            radius_expr, _radius_deps, _radius_reason = self._direct_length_expr(o, a)
            if radius_expr is None:
                radius_expr, _radius_deps, _radius_reason = self._direct_length_expr(o, b)
            if radius_expr is None:
                radius_expr, _radius_deps, _radius_reason = self._radius_expr(o)
            angle_label = _angle_target_label(a, o, b)
            arc_label = self._arc_measure_target_text(o, (a, b))
            arc_frac, _arc_deps, _arc_reason = self._arc_measure_symbolic_fraction(o, (a, b))
            angle_frac, _angle_deps, _angle_reason = self._direct_angle_fraction(a, o, o, b)
            known = []
            missing = []
            if radius_expr is not None:
                known.append(self._feedback_known_entry(radius_label, radius_expr))
            else:
                missing.append(radius_label)
            if arc_frac is not None:
                known.append(f"{arc_label} = π*{_frac_token(arc_frac)}")
            elif angle_frac is not None:
                known.append(f"{angle_label} = π*{_frac_token(angle_frac)}")
            else:
                missing.append(f"{angle_label} 或 {arc_label}")
            add_candidate(
                candidates,
                formula_name="sector_area",
                formula=f"S = 1/2 * {radius_label}**2 * {angle_label}",
                known=known,
                missing=missing,
                priority=0,
            )

        elif shape_name == "rectangle" and len(points) >= 4:
            ab_label, ab_expr = segment_info(points[0], points[1])
            bc_label, bc_expr = segment_info(points[1], points[2])
            known: list[str] = []
            missing: list[str] = []
            if ab_expr is not None:
                known.append(self._feedback_known_entry(ab_label, ab_expr))
            else:
                missing.append(ab_label)
            if bc_expr is not None:
                known.append(self._feedback_known_entry(bc_label, bc_expr))
            else:
                missing.append(bc_label)
            add_candidate(
                candidates,
                formula_name="rectangle_area",
                formula=f"S = {ab_label} * {bc_label}",
                known=known,
                missing=missing,
                priority=0,
            )

        elif shape_name == "square" and len(points) >= 2:
            ab_label, ab_expr = segment_info(points[0], points[1])
            known = [self._feedback_known_entry(ab_label, ab_expr)] if ab_expr is not None else []
            missing = [] if ab_expr is not None else [ab_label]
            add_candidate(
                candidates,
                formula_name="square_area",
                formula=f"S = {ab_label}**2",
                known=known,
                missing=missing,
                priority=0,
            )

        elif shape_name == "parallelogram" and len(points) >= 4:
            variants = (
                (points[0], points[1], points[2], points[3], points[2], points[3]),
                (points[1], points[2], points[3], points[0], points[0], points[3]),
            )
            for base0, base1, other0, other1, v0, v1 in variants:
                base_label, base_expr = segment_info(base0, base1)
                height_label = f"h_{base_label}"
                height_expr, _height_deps, _height_reason, height_points = (
                    self._parallel_base_height_expr(base0, base1, other0, other1)
                )
                if height_points is not None:
                    height_label = self._segment_display_name(*height_points)
                if height_expr is None:
                    height_expr, _height_deps, _height_reason = self._triangle_height_expr(base0, base1, v0)
                if height_expr is None:
                    height_expr, _height_deps, _height_reason = self._triangle_height_expr(base0, base1, v1)
                known = []
                missing = []
                if base_expr is not None:
                    known.append(self._feedback_known_entry(base_label, base_expr))
                else:
                    missing.append(base_label)
                if height_expr is not None:
                    known.append(self._feedback_known_entry(height_label, height_expr))
                else:
                    missing.append(height_label)
                add_candidate(
                    candidates,
                    formula_name="base_height",
                    formula=f"S = {base_label} * {height_label}",
                    known=known,
                    missing=missing,
                    priority=2,
                )

        elif shape_name == "rhombus" and len(points) >= 4:
            ac_label, ac_expr = segment_info(points[0], points[2])
            bd_label, bd_expr = segment_info(points[1], points[3])
            diag_known = []
            diag_missing = []
            if ac_expr is not None:
                diag_known.append(self._feedback_known_entry(ac_label, ac_expr))
            else:
                diag_missing.append(ac_label)
            if bd_expr is not None:
                diag_known.append(self._feedback_known_entry(bd_label, bd_expr))
            else:
                diag_missing.append(bd_label)
            add_candidate(
                candidates,
                formula_name="diagonal_area",
                formula=f"S = {ac_label} * {bd_label} / 2",
                known=diag_known,
                missing=diag_missing,
                priority=1,
            )
            ab_label, ab_expr = segment_info(points[0], points[1])
            height_label = f"h_{ab_label}"
            height_expr, _height_deps, _height_reason = self._triangle_height_expr(points[0], points[1], points[2])
            if height_expr is None:
                height_expr, _height_deps, _height_reason = self._triangle_height_expr(points[0], points[1], points[3])
            known = []
            missing = []
            if ab_expr is not None:
                known.append(self._feedback_known_entry(ab_label, ab_expr))
            else:
                missing.append(ab_label)
            if height_expr is not None:
                known.append(self._feedback_known_entry(height_label, height_expr))
            else:
                missing.append(height_label)
            add_candidate(
                candidates,
                formula_name="base_height",
                formula=f"S = {ab_label} * {height_label}",
                known=known,
                missing=missing,
                priority=2,
            )

        elif shape_name == "trapezoid" and len(points) >= 4:
            trapezoid_variants = (
                ((points[0], points[1]), (points[2], points[3]), (points[2], points[3]), "h_AB"),
                ((points[1], points[2]), (points[3], points[0]), (points[0], points[2]), "h_BC"),
            )
            for (b0, b1), (c0, c1), (v0, v1), height_label in trapezoid_variants:
                base_a_label, base_a_expr = segment_info(b0, b1)
                base_b_label, base_b_expr = segment_info(c0, c1)
                height_expr, _height_deps, _height_reason, height_points = (
                    self._parallel_base_height_expr(b0, b1, c0, c1)
                )
                if height_points is not None:
                    height_label = self._segment_display_name(*height_points)
                if height_expr is None:
                    height_expr, _height_deps, _height_reason = self._triangle_height_expr(b0, b1, v0)
                if height_expr is None:
                    height_expr, _height_deps, _height_reason = self._triangle_height_expr(b0, b1, v1)
                known = []
                missing = []
                if base_a_expr is not None:
                    known.append(self._feedback_known_entry(base_a_label, base_a_expr))
                else:
                    missing.append(base_a_label)
                if base_b_expr is not None:
                    known.append(self._feedback_known_entry(base_b_label, base_b_expr))
                else:
                    missing.append(base_b_label)
                if height_expr is not None:
                    known.append(self._feedback_known_entry(height_label, height_expr))
                else:
                    missing.append(height_label)
                add_candidate(
                    candidates,
                    formula_name="trapezoid_area",
                    formula=f"S = ({base_a_label} + {base_b_label}) * {height_label} / 2",
                    known=known,
                    missing=missing,
                    priority=3,
                )

        elif shape_name == "kite" and len(points) >= 4:
            ac_label, ac_expr = segment_info(points[0], points[2])
            bd_label, bd_expr = segment_info(points[1], points[3])
            known = []
            missing = []
            if ac_expr is not None:
                known.append(self._feedback_known_entry(ac_label, ac_expr))
            else:
                missing.append(ac_label)
            if bd_expr is not None:
                known.append(self._feedback_known_entry(bd_label, bd_expr))
            else:
                missing.append(bd_label)
            add_candidate(
                candidates,
                formula_name="diagonal_area",
                formula=f"S = {ac_label} * {bd_label} / 2",
                known=known,
                missing=missing,
                priority=1,
            )

        elif shape_name == "regular_polygon" and len(points) >= 3:
            n = len(points)
            side_label, side_expr = segment_info(points[0], points[1])
            side_known = [self._feedback_known_entry(side_label, side_expr)] if side_expr is not None else []
            side_missing = [] if side_expr is not None else [side_label]
            add_candidate(
                candidates,
                formula_name="regular_polygon_side",
                formula=f"S = {n} * {side_label}**2 / (4 * tan(pi/{n}))",
                known=side_known,
                missing=side_missing,
                priority=4,
            )

            radius_expr: Any | None = None
            for center, _circle_st in self._circle_centers_for_points(points):
                for vertex in points:
                    radius_expr, _radius_deps, _radius_reason = self._direct_length_expr(center, vertex)
                    if radius_expr is not None:
                        break
                if radius_expr is not None:
                    break
            radius_known = [self._feedback_known_entry("R", radius_expr)] if radius_expr is not None else []
            radius_missing = [] if radius_expr is not None else ["R"]
            add_candidate(
                candidates,
                formula_name="regular_polygon_radius",
                formula=f"S = {n} * R**2 * sin(2pi/{n}) / 2",
                known=radius_known,
                missing=radius_missing,
                priority=5,
            )

            apothem_expr: Any | None = None
            for center, _circle_st in self._circle_centers_for_points(points):
                for i in range(n):
                    apothem_expr, _ap_deps, _ap_reason = self._triangle_height_expr(
                        points[i], points[(i + 1) % n], center
                    )
                    if apothem_expr is not None:
                        break
                if apothem_expr is not None:
                    break
            apothem_known = list(side_known)
            apothem_missing = list(side_missing)
            if apothem_expr is not None:
                apothem_known.append(self._feedback_known_entry("apothem", apothem_expr))
            else:
                apothem_missing.append("apothem")
            add_candidate(
                candidates,
                formula_name="regular_polygon_apothem",
                formula=f"S = {n} * {side_label} * apothem / 2",
                known=apothem_known,
                missing=apothem_missing,
                priority=6,
            )

        elif shape_name in {"polygon", "quadrilateral"} and len(points) >= 3:
            subtris = self._polygon_subtriangles(points)
            known = []
            missing = []
            formula_terms: list[str] = []
            for tri in subtris:
                tri_points = tuple(tri)
                area_label = self._area_target_text("triangle", tri_points)
                formula_terms.append(area_label)
                st = self._find_area_const("triangle", tri_points)
                if st is not None:
                    known.append(f"{area_label} = {self._feedback_scalar_text(st.args[-1])}")
                else:
                    missing.append(area_label)
            add_candidate(
                candidates,
                formula_name="polygon_triangulation",
                formula=f"{self._area_target_text(shape_name, points)} = {' + '.join(formula_terms)}",
                known=known,
                missing=missing,
                priority=7,
            )

        candidates.sort(
            key=lambda item: (
                -int(item.get("_known_count", 0)),
                int(item.get("_missing_count", 0)),
                int(item.get("_priority", 99)),
                str(item.get("formula") or ""),
            )
        )
        if not candidates:
            return []

        if all(int(item.get("_known_count", 0)) == 0 for item in candidates):
            selected = [candidates[0]]
        else:
            selected = candidates[:3]

        for item in selected:
            item.pop("_known_count", None)
            item.pop("_missing_count", None)
            item.pop("_priority", None)
        return selected

    def _triangle_area_expr(
        self, a: Point, b: Point, c: Point
    ) -> tuple[Optional[Any], list[Statement], str]:
        candidates: list[tuple[Any, list[Statement], str]] = []

        def add_candidate(expr: Any, deps: list[Statement], reason: str) -> None:
            candidates.append((sp.simplify(expr), deps, reason))

        for base0, base1, vertex in ((a, b, c), (b, c, a), (c, a, b)):
            base_expr, base_deps, _ = self._computed_length_expr(base0, base1)
            if base_expr is None:
                continue
            height_expr, height_deps, _ = self._triangle_height_expr(base0, base1, vertex)
            if height_expr is None:
                continue
            add_candidate(
                base_expr * height_expr / 2,
                base_deps + height_deps,
                "triangle_base_height",
            )

        sine_expr, sine_deps, sine_reason = self._triangle_sine_area_expr(a, b, c)
        if sine_expr is not None:
            add_candidate(sine_expr, sine_deps, "triangle_sine_area")

        ab, deps_ab, _ = self._computed_length_expr(a, b)
        bc, deps_bc, _ = self._computed_length_expr(b, c)
        ca, deps_ca, _ = self._computed_length_expr(c, a)
        if ab is not None and bc is not None and ca is not None and sp is not None:
            s = sp.simplify((ab + bc + ca) / 2)
            add_candidate(
                sp.sqrt(s * (s - ab) * (s - bc) * (s - ca)),
                deps_ab + deps_bc + deps_ca,
                "triangle_heron",
            )
        inradius_expr, inradius_deps, _inradius_reason = self._triangle_inradius_expr(a, b, c)
        if ab is not None and bc is not None and ca is not None and inradius_expr is not None and sp is not None:
            perimeter = sp.simplify(
                length_expr_to_sympy(ab) + length_expr_to_sympy(bc) + length_expr_to_sympy(ca)
            )
            add_candidate(
                perimeter * length_expr_to_sympy(inradius_expr) / 2,
                deps_ab + deps_bc + deps_ca + inradius_deps,
                "triangle_inradius_area",
            )
        if candidates:
            numeric_candidates = [
                candidate for candidate in candidates if self._expr_is_fully_numeric(candidate[0])
            ]
            return (numeric_candidates or candidates)[0]
        return None, [], "missing_triangle_area_relation"

    def _sector_area_expr(
        self, a: Point, o: Point, b: Point
    ) -> tuple[Optional[Any], list[Statement], str]:
        r_expr, r_deps, _ = self._direct_length_expr(o, a)
        if r_expr is None:
            r_expr, r_deps, _ = self._direct_length_expr(o, b)
        if r_expr is None:
            r_expr, r_deps, _ = self._radius_expr(o)
        if r_expr is None:
            return None, [], "missing_radius"
        ang_frac, ang_deps, _ = self._arc_measure_symbolic_fraction(o, (a, b))
        if ang_frac is None:
            ang_frac, ang_deps, _ = self._direct_angle_fraction(a, o, o, b)
        if ang_frac is None or sp is None:
            return None, [], "missing_sector_angle"
        ang_expr = sp.Rational(ang_frac.numerator, ang_frac.denominator) * sp.pi
        return (
            sp.simplify(length_expr_to_sympy(r_expr) ** 2 * ang_expr / 2),
            r_deps + ang_deps,
            "sector_formula",
        )

    def _shape_area_expr(
        self, shape_name: str, points: tuple[Point, ...]
    ) -> tuple[Optional[Any], list[Statement], str]:
        if sp is None:
            return None, [], "sympy_not_available"
        if shape_name == "circle":
            if len(points) == 1:
                r_expr, deps, _ = self._radius_expr(points[0])
                if r_expr is None:
                    return None, [], "missing_radius"
                return sp.simplify(sp.pi * (length_expr_to_sympy(r_expr) ** 2)), deps, "circle_formula"
            if len(points) != 2:
                return None, [], "invalid_circle_arity"
            o, a = points
            r_expr, deps, _ = self._computed_length_expr(o, a)
            if r_expr is None:
                return None, [], "missing_radius"
            return sp.simplify(sp.pi * (length_expr_to_sympy(r_expr) ** 2)), deps, "circle_formula"
        if shape_name == "sector":
            if len(points) != 3:
                return None, [], "invalid_sector_arity"
            return self._sector_area_expr(points[0], points[1], points[2])
        if shape_name == "triangle":
            if len(points) != 3:
                return None, [], "invalid_triangle_arity"
            return self._triangle_area_expr(points[0], points[1], points[2])
        if shape_name == "rectangle":
            if len(points) != 4 or not self._has_shape_declaration("rectangle", points):
                return None, [], "missing_rectangle_relation"
            for i in range(4):
                side_a, deps_a, _ = self._computed_length_expr(points[i], points[(i + 1) % 4])
                side_b, deps_b, _ = self._computed_length_expr(
                    points[(i + 1) % 4], points[(i + 2) % 4]
                )
                if side_a is None or side_b is None:
                    continue
                return (
                    sp.simplify(length_expr_to_sympy(side_a) * length_expr_to_sympy(side_b)),
                    deps_a + deps_b,
                    "rectangle_formula",
                )
            return None, [], "missing_rectangle_side"
        if shape_name == "square":
            if len(points) != 4 or not self._has_shape_declaration("square", points):
                return None, [], "missing_square_relation"
            ab, deps_ab, _ = self._direct_length_expr(points[0], points[1])
            if ab is None:
                return None, [], "missing_square_side"
            return sp.simplify(ab ** 2), deps_ab, "square_formula"
        if shape_name == "parallelogram":
            if len(points) != 4 or not self._has_shape_declaration("parallelogram", points):
                return None, [], "missing_parallelogram_relation"
            parallel_height_fallback: tuple[Any, list[Statement], str] | None = None
            for base0, base1, other0, other1 in (
                (points[0], points[1], points[2], points[3]),
                (points[1], points[2], points[3], points[0]),
            ):
                base_expr, base_deps, _ = self._computed_length_expr(base0, base1)
                if base_expr is None:
                    continue
                height_expr, height_deps, _, _ = self._parallel_base_height_expr(
                    base0, base1, other0, other1
                )
                if height_expr is not None:
                    candidate = (
                        sp.simplify(base_expr * height_expr),
                        base_deps + height_deps,
                        "parallelogram_formula",
                    )
                    if self._expr_is_fully_numeric(height_expr):
                        return candidate
                    if parallel_height_fallback is None:
                        parallel_height_fallback = candidate
            for base0, base1, v0, v1 in (
                (points[0], points[1], points[2], points[3]),
                (points[1], points[2], points[0], points[3]),
            ):
                base_expr, base_deps, _ = self._computed_length_expr(base0, base1)
                if base_expr is None:
                    continue
                height_expr, height_deps, _ = self._triangle_height_expr(base0, base1, v0)
                if height_expr is None:
                    height_expr, height_deps, _ = self._triangle_height_expr(base0, base1, v1)
                if height_expr is None:
                    continue
                return sp.simplify(base_expr * height_expr), base_deps + height_deps, "parallelogram_formula"
            if parallel_height_fallback is not None:
                return parallel_height_fallback
            for i, vertex in enumerate(points):
                prev_point = points[(i - 1) % 4]
                next_point = points[(i + 1) % 4]
                side_a, deps_a, _ = self._computed_length_expr(vertex, prev_point)
                if side_a is None:
                    continue
                side_b, deps_b, _ = self._computed_length_expr(vertex, next_point)
                if side_b is None:
                    continue
                sin_expr, sin_deps, _ = self._strict_trig_expr(
                    "sin_compute", prev_point, vertex, next_point
                )
                if sin_expr is None:
                    continue
                return (
                    sp.simplify(
                        length_expr_to_sympy(side_a)
                        * length_expr_to_sympy(side_b)
                        * sin_expr
                    ),
                    deps_a + deps_b + sin_deps,
                    "parallelogram_sine_formula",
                )
            return None, [], "missing_parallelogram_height"
        if shape_name == "rhombus":
            if len(points) != 4 or not self._has_shape_declaration("rhombus", points):
                return None, [], "missing_rhombus_relation"
            ac, deps_ac, _ = self._computed_length_expr(points[0], points[2])
            bd, deps_bd, _ = self._computed_length_expr(points[1], points[3])
            if ac is not None and bd is not None:
                return sp.simplify(ac * bd / 2), deps_ac + deps_bd, "rhombus_diagonals"
            return self._shape_area_expr("parallelogram", points)
        if shape_name == "trapezoid":
            if len(points) != 4 or not self._has_shape_declaration("trapezoid", points):
                return None, [], "missing_trapezoid_relation"
            base_pairs = []
            if self._find_line_relation("para", points[0], points[1], points[2], points[3]) is not None:
                base_pairs.append(((points[0], points[1]), (points[2], points[3]), points[2], points[3]))
            if self._find_line_relation("para", points[1], points[2], points[3], points[0]) is not None:
                base_pairs.append(((points[1], points[2]), (points[3], points[0]), points[0], points[2]))
            if not base_pairs:
                base_pairs.append(((points[0], points[1]), (points[2], points[3]), points[2], points[3]))
            for (b0, b1), (c0, c1), v0, v1 in base_pairs:
                base_a, deps_a, _ = self._computed_length_expr(b0, b1)
                base_b, deps_b, _ = self._computed_length_expr(c0, c1)
                if base_a is None or base_b is None:
                    continue
                height, deps_h, _, _ = self._parallel_base_height_expr(b0, b1, c0, c1)
                if height is None:
                    height, deps_h, _ = self._triangle_height_expr(b0, b1, v1)
                if height is None:
                    continue
                return sp.simplify((base_a + base_b) * height / 2), deps_a + deps_b + deps_h, "trapezoid_formula"
            return None, [], "missing_trapezoid_height"
        if shape_name == "kite":
            if len(points) != 4 or not self._has_shape_declaration("kite", points):
                return None, [], "missing_kite_relation"
            ac, deps_ac, _ = self._direct_length_expr(points[0], points[2])
            bd, deps_bd, _ = self._direct_length_expr(points[1], points[3])
            if ac is None or bd is None:
                return None, [], "missing_kite_diagonal"
            return sp.simplify(ac * bd / 2), deps_ac + deps_bd, "kite_diagonals"
        if shape_name == "regular_polygon":
            if len(points) < 3 or not self._has_shape_declaration("regular_polygon", points):
                return None, [], "missing_regular_polygon_relation"
            n = len(points)
            side, deps_side, _ = self._direct_length_expr(points[0], points[1])
            if side is not None:
                return (
                    sp.simplify(n * (side ** 2) / (4 * sp.tan(sp.pi / n))),
                    deps_side,
                    "regular_polygon_side_formula",
                )
            for center, circle_st in self._circle_centers_for_points(points):
                for vertex in points:
                    radius, deps_radius, _ = self._direct_length_expr(center, vertex)
                    if radius is None:
                        continue
                    return (
                        sp.simplify(n * (radius ** 2) * sp.sin(2 * sp.pi / n) / 2),
                        [circle_st] + deps_radius,
                        "regular_polygon_circumradius_formula",
                    )
                for i in range(n):
                    p0 = points[i]
                    p1 = points[(i + 1) % n]
                    apothem, ap_deps, _ = self._triangle_height_expr(p0, p1, center)
                    if apothem is None:
                        continue
                    return (
                        sp.simplify(n * (apothem ** 2) * sp.tan(sp.pi / n)),
                        [circle_st] + ap_deps,
                        "regular_polygon_apothem_only_formula",
                    )
            for center in self._all_points():
                for i in range(n):
                    p0 = points[i]
                    p1 = points[(i + 1) % n]
                    apothem, ap_deps, _ = self._triangle_height_expr(p0, p1, center)
                    if apothem is None:
                        continue
                    side, side_deps, _ = self._direct_length_expr(p0, p1)
                    if side is None:
                        return (
                            sp.simplify(n * (apothem ** 2) * sp.tan(sp.pi / n)),
                            ap_deps,
                            "regular_polygon_apothem_only_formula",
                        )
                    return (
                        sp.simplify(n * side * apothem / 2),
                        side_deps + ap_deps,
                        "regular_polygon_apothem_formula",
                    )
            return None, [], "missing_regular_polygon_measure"
        if shape_name == "quadrilateral":
            shape_name = "polygon"
        if shape_name == "polygon":
            if len(points) < 3:
                return None, [], "invalid_polygon_arity"
            total = sp.Integer(0)
            deps: list[Statement] = []
            for i in range(1, len(points) - 1):
                tri_expr, tri_deps, _ = self._triangle_area_expr(points[0], points[i], points[i + 1])
                if tri_expr is None:
                    return None, [], "unsupported_polygon_triangulation"
                total += tri_expr
                deps.extend(tri_deps)
            return sp.simplify(total), deps, "polygon_triangulation"
        return None, [], "unsupported_area_shape"

    def _area_key(self, shape_name: str, points: tuple[Point, ...]) -> tuple[str, tuple[str, ...]]:
        if shape_name == "triangle":
            names = tuple(sorted((p.name for p in points), key=_name_key))
            return shape_name, names
        return shape_name, tuple(p.name for p in points)

    def _solve_scompute_via_relations(
        self, goal: Statement, debug: dict[str, Any]
    ) -> NumericSolveResult:
        if sp is None:
            debug["unsupported_reason"] = "sympy_not_available"
            return NumericSolveResult(None, None, debug)

        shape_name = goal.args[0]
        points = tuple(goal.args[1:])
        relevant_names = self._collect_relevant_point_names(goal)
        area_vars: dict[tuple[str, tuple[str, ...]], Any] = {}
        area_symbol_labels: dict[str, str] = {}
        equations: list[Any] = []
        dependencies: list[Statement] = []
        equation_details: list[dict[str, Any]] = []

        def get_area_var(shape: str, pts: tuple[Point, ...]):
            key = self._area_key(shape, pts)
            if key not in area_vars:
                label = "_".join((shape,) + key[1])
                symbol = sp.Symbol(f"S_{label}")
                area_vars[key] = symbol
                area_symbol_labels[symbol.name] = self._area_target_text(shape, pts)
            return area_vars[key]

        def add_area_eq(eq: Any, rule_name: str, deps: list[Statement]) -> None:
            equations.append(eq)
            dependencies.extend(deps)
            symbols = sorted((sym.name for sym in getattr(eq, "free_symbols", set())), key=str)
            equation_details.append(
                {
                    "rule_name": rule_name,
                    "equation": str(eq),
                    "equation_display": _format_area_equation_for_feedback(
                        eq,
                        symbol_labels=area_symbol_labels,
                    ),
                    "symbols": symbols,
                    "dependencies": [s.to_str() for s in deps],
                }
            )

        target_var = get_area_var(shape_name, points)

        for st in self.proof_state.dep_graph.hyper_graph.keys():
            stmt_points = self._statement_points(st)
            if stmt_points and not all(p.name in relevant_names for p in stmt_points):
                continue
            if st.predicate.NAME == "sconst":
                sshape = st.args[0]
                spts = tuple(st.args[1:-1])
                sval = st.args[-1]
                add_area_eq(
                    sp.Eq(get_area_var(sshape, spts), length_expr_to_sympy(sval)),
                    "sconst",
                    [st],
                )
            elif st.predicate.NAME == "teqarea":
                t1 = tuple(st.args[:3])
                t2 = tuple(st.args[3:6])
                add_area_eq(
                    sp.Eq(get_area_var("triangle", t1), get_area_var("triangle", t2)),
                    "teqarea",
                    [st],
                )
            elif st.predicate.NAME == "trconst":
                t1 = tuple(st.args[:3])
                t2 = tuple(st.args[3:6])
                ratio = length_expr_to_sympy(st.args[6])
                add_area_eq(
                    sp.Eq(get_area_var("triangle", t1), ratio * get_area_var("triangle", t2)),
                    "trconst",
                    [st],
                )
            elif st.predicate.NAME in {"contri", "contrir"}:
                t1 = tuple(st.args[:3])
                t2 = tuple(st.args[3:6])
                add_area_eq(
                    sp.Eq(get_area_var("triangle", t1), get_area_var("triangle", t2)),
                    st.predicate.NAME,
                    [st],
                )
            elif st.predicate.NAME == "area3_affine":
                expr, extra_deps, reason = self.proof_state.dep_graph.ar.area3_system.build_formula_affine_expr(st)
                if expr is not None:
                    deps = [st]
                    for dep_stmt in extra_deps:
                        if dep_stmt not in deps:
                            deps.append(dep_stmt)
                    add_area_eq(
                        sp.Eq(expr, 0),
                        "area3_affine_formula",
                        deps,
                    )
                else:
                    equation_details.append(
                        {
                            "rule_name": "area3_affine_formula",
                            "equation": None,
                            "dependencies": [st.to_str()],
                            "skip_reason": reason or "missing_area_formula",
                        }
                    )
            elif st.predicate.NAME == "midp":
                m, p, q = st.args
                for r in self._all_points():
                    if r.name not in relevant_names or r.name in {m.name, p.name, q.name}:
                        continue
                    add_area_eq(
                        sp.Eq(
                            get_area_var("triangle", (r, p, m)),
                            get_area_var("triangle", (r, m, q)),
                        ),
                        "midpoint_equal_area",
                        [st],
                    )
                    add_area_eq(
                        sp.Eq(
                            get_area_var("triangle", (r, p, q)),
                            get_area_var("triangle", (r, p, m))
                            + get_area_var("triangle", (r, m, q)),
                        ),
                        "midpoint_split_area",
                        [st],
                    )
            elif st.predicate.NAME == "coll" and len(st.args) == 3:
                x, y, z = st.args
                split: Optional[tuple[Point, Point, Point]] = None
                if _collinear_between(x, y, z):
                    split = (x, y, z)
                elif _collinear_between(y, x, z):
                    split = (y, x, z)
                elif _collinear_between(x, z, y):
                    split = (x, z, y)
                if split is None:
                    continue
                p, m, q = split
                for r in self._all_points():
                    if r.name not in relevant_names or r.name in {m.name, p.name, q.name}:
                        continue
                    add_area_eq(
                        sp.Eq(
                            get_area_var("triangle", (r, p, q)),
                            get_area_var("triangle", (r, p, m))
                            + get_area_var("triangle", (r, m, q)),
                        ),
                        "triangle_split_area",
                        [st],
                    )

        seen_shape_links: set[tuple[str, tuple[str, ...]]] = set()

        def maybe_link_shape(shape: str, pts: tuple[Point, ...], deps: list[Statement]) -> None:
            if len(pts) < 4:
                return
            key = self._area_key(shape, pts)
            if key in seen_shape_links:
                return
            seen_shape_links.add(key)
            total = sp.Integer(0)
            for i in range(1, len(pts) - 1):
                total += get_area_var("triangle", (pts[0], pts[i], pts[i + 1]))
            add_area_eq(
                sp.Eq(get_area_var(shape, pts), total),
                "shape_triangulation",
                deps,
            )

        for st in self.proof_state.dep_graph.hyper_graph.keys():
            stmt_points = self._statement_points(st)
            if stmt_points and not all(p.name in relevant_names for p in stmt_points):
                continue
            if st.predicate.NAME == "shape":
                maybe_link_shape(st.args[0], tuple(st.args[1:]), [st])
            elif st.predicate.NAME == "sconst":
                maybe_link_shape(st.args[0], tuple(st.args[1:-1]), [st])

        if len(points) >= 4:
            maybe_link_shape(shape_name, points, [])

        construction_shape_names = {
            "rectangle": "rectangle",
            "square": "square",
            "isquare": "square",
            "parallelogram": "parallelogram",
            "trapezoid": "trapezoid",
            "iso_trapezoid": "trapezoid",
            "r_trapezoid": "trapezoid",
        }
        for sentence_name, sentence_args in self._construction_sentences():
            shape = construction_shape_names.get(sentence_name)
            if shape is None:
                continue
            pts = []
            ok = True
            for name in sentence_args[:4]:
                p = self.proof_state.symbols_graph.name2node.get(name)
                if not isinstance(p, Point) or p.name not in relevant_names:
                    ok = False
                    break
                pts.append(p)
            if ok and len(pts) == 4:
                maybe_link_shape(shape, tuple(pts), [])

        area_relation_feedback = self._build_scompute_area_relation_feedback(
            shape_name=shape_name,
            points=points,
            target_var=target_var,
            equation_details=equation_details,
            symbol_labels=area_symbol_labels,
        )

        debug["area_relation_equations"] = [
            _format_area_equation_for_feedback(eq, symbol_labels=area_symbol_labels)
            for eq in equations
        ]
        debug["area_relation_details"] = equation_details
        debug["area_relation_variables"] = [sym.name for sym in area_vars.values()]
        debug["scompute_area_system_feedback"] = area_relation_feedback

        if not equations:
            debug["unsupported_reason"] = "missing_area_relation"
            return NumericSolveResult(None, None, debug)

        try:
            sols = sp.solve(equations, list(area_vars.values()), dict=True)
        except Exception as exc:
            debug["unsupported_reason"] = "area_symbolic_solver_failed"
            debug["solve_error"] = str(exc)
            return NumericSolveResult(None, None, debug)

        candidate_values: list[Any] = []
        for sol in sols:
            if target_var not in sol:
                continue
            value = sp.simplify(sol[target_var])
            if value.is_real is False:
                continue
            try:
                if float(value) <= 0:
                    continue
            except Exception:
                continue
            candidate_values.append(value)

        if not candidate_values:
            for eq in equations:
                if target_var in getattr(eq, "free_symbols", set()) and len(eq.free_symbols) == 1:
                    for value in sp.solve(eq, target_var):
                        value = sp.simplify(value)
                        try:
                            if float(value) > 0:
                                candidate_values.append(value)
                        except Exception:
                            continue

        unique_values: list[Any] = []
        for value in candidate_values:
            if any(sp.simplify(value - seen) == 0 for seen in unique_values):
                continue
            unique_values.append(value)

        if not unique_values:
            debug["unsupported_reason"] = "missing_area_relation"
            return NumericSolveResult(None, None, debug)

        if len(unique_values) > 1:
            debug["unsupported_reason"] = "multiple_area_solutions"
            debug["candidate_values"] = [_length_token(v) for v in unique_values]
            return NumericSolveResult(None, None, debug)

        expr = sp.simplify(unique_values[0])
        debug["selected_solution"] = _length_token(expr)
        debug["answer"] = _length_token(expr)
        tokens = ("sconst", shape_name) + tuple(p.name for p in points) + (_length_token(expr),)
        unique_deps: list[Statement] = []
        seen_dep: set[Statement] = set()
        for st in dependencies:
            if st in seen_dep:
                continue
            seen_dep.add(st)
            unique_deps.append(st)
        return self._insert_exact_statement(
            goal=goal,
            method="area_relations",
            tokens=tokens,
            dependencies=unique_deps,
            debug=debug,
        )

    def _goal_triplet(self, a: Point, b: Point, c: Point, d: Point) -> Optional[tuple[Point, Point, Point]]:
        line1 = (a, b)
        line2 = (c, d)
        common = {line1[0].name, line1[1].name} & {line2[0].name, line2[1].name}
        if len(common) != 1:
            return None
        common_name = next(iter(common))
        v = line1[0] if line1[0].name == common_name else line1[1]
        x = line1[1] if line1[0].name == common_name else line1[0]
        y = line2[1] if line2[0].name == common_name else line2[0]
        return x, v, y

    def _trig_standard_angle(self, pred_name: str, value: Any) -> Optional[Fraction]:
        if sp is None:
            if pred_name == "cosconst":
                mapping = {
                    Fraction(1, 1): Fraction(0, 1),
                    Fraction(1, 2): Fraction(1, 3),
                    Fraction(0, 1): Fraction(1, 2),
                    Fraction(-1, 2): Fraction(2, 3),
                    Fraction(-1, 1): Fraction(0, 1),
                }
                return mapping.get(value)
            if pred_name == "sinconst":
                mapping = {
                    Fraction(0, 1): Fraction(0, 1),
                    Fraction(1, 2): Fraction(1, 6),
                    Fraction(1, 1): Fraction(1, 2),
                }
                return mapping.get(value)
            mapping = {
                Fraction(0, 1): Fraction(0, 1),
                Fraction(1, 1): Fraction(1, 4),
                Fraction(-1, 1): Fraction(3, 4),
            }
            return mapping.get(value)

        expr = _trig_value_expr(value)
        special_map: dict[str, list[tuple[Any, Fraction]]] = {
            "cosconst": [
                (sp.Integer(1), Fraction(0, 1)),
                (sp.sqrt(3) / 2, Fraction(1, 6)),
                (sp.sqrt(2) / 2, Fraction(1, 4)),
                (sp.Rational(1, 2), Fraction(1, 3)),
                (sp.Integer(0), Fraction(1, 2)),
                (-sp.Rational(1, 2), Fraction(2, 3)),
                (-sp.sqrt(2) / 2, Fraction(3, 4)),
                (-sp.sqrt(3) / 2, Fraction(5, 6)),
                (-sp.Integer(1), Fraction(1, 1)),
            ],
            "sinconst": [
                (sp.Integer(0), Fraction(0, 1)),
                (sp.Rational(1, 2), Fraction(1, 6)),
                (sp.sqrt(2) / 2, Fraction(1, 4)),
                (sp.sqrt(3) / 2, Fraction(1, 3)),
                (sp.Integer(1), Fraction(1, 2)),
            ],
            "tanconst": [
                (sp.Integer(0), Fraction(0, 1)),
                (sp.sqrt(3) / 3, Fraction(1, 6)),
                (sp.Integer(1), Fraction(1, 4)),
                (sp.sqrt(3), Fraction(1, 3)),
                (-sp.sqrt(3), Fraction(2, 3)),
                (-sp.Integer(1), Fraction(3, 4)),
                (-sp.sqrt(3) / 3, Fraction(5, 6)),
            ],
        }
        for target_value, target_angle in special_map.get(pred_name, []):
            try:
                if sp.simplify(expr - target_value) == 0:
                    return target_angle
            except Exception:
                continue
        return None

    def _find_trig_source(
        self, x: Point, v: Point, y: Point
    ) -> tuple[Optional[Statement], Optional[Fraction], Optional[str]]:
        for name in ("cosconst", "sinconst", "tanconst"):
            for st in self.proof_state.dep_graph.hyper_graph.keys():
                if st.predicate.NAME != name:
                    continue
                a, b, c, val = st.args
                if b.name != v.name:
                    continue
                # direct orientation
                if a.name == x.name and c.name == y.name:
                    return st, val, name
                # reverse orientation
                if a.name == y.name and c.name == x.name:
                    if name == "cosconst":
                        return st, val, name
                    return st, -val, name
        return None, None, None

    def _ensure_lconst(self, a: Point, b: Point) -> LengthLookup:
        st = self._find_lconst(a, b)
        if st is not None:
            return LengthLookup(value=st.args[2], statement=st, reason=None, sub_debug=None)

        lcompute_goal = Statement.from_tokens(("lcompute", a.name, b.name), self.proof_state.dep_graph)
        if lcompute_goal is None:
            return LengthLookup(
                value=None,
                statement=None,
                reason="missing_length_for_ratio",
                sub_debug=None,
            )

        sub = self._solve_lcompute(lcompute_goal)
        st = self._find_lconst(a, b)
        if st is None:
            return LengthLookup(
                value=None,
                statement=None,
                reason="missing_length_for_ratio",
                sub_debug=sub.debug,
            )
        return LengthLookup(value=st.args[2], statement=st, reason=None, sub_debug=sub.debug)

    def _degenerate_cosconst_equations(
        self,
        p: Point,
        q: Point,
        r: Point,
        value: Any,
        stmt: Statement,
        *,
        ensure_numeric_stmt,
        get_var,
    ) -> list[tuple[Any, str, list[str], list[Statement]]]:
        if sp is None:
            return []
        try:
            rv = sp.simplify(sp.Rational(value.numerator, value.denominator))
        except Exception:
            try:
                rv = sp.simplify(value)
            except Exception:
                return []
        seg_pr = get_var(_seg_key(p, r))
        seg_pq = get_var(_seg_key(p, q))
        seg_qr = get_var(_seg_key(q, r))

        if rv == 0:
            perp_stmt = ensure_numeric_stmt(("perp", p.name, q.name, q.name, r.name))
            if perp_stmt is None:
                perp_stmt = ensure_numeric_stmt(
                    ("perp", q.name, p.name, q.name, r.name)
                )
            if perp_stmt is None:
                return []
            return [
                (
                    sp.Eq(seg_pr**2, seg_pq**2 + seg_qr**2),
                    "pythagorean",
                    ["cosconst", "perp"],
                    [stmt, perp_stmt],
                )
            ]

        if rv == -1:
            opp_stmt = ensure_numeric_stmt(("opp_ray", p.name, q.name, r.name))
            if opp_stmt is None:
                return []
            return [
                (
                    sp.Eq(seg_pr, seg_pq + seg_qr),
                    "degenerate_cosconst_collinear",
                    ["cosconst", "opp_ray"],
                    [stmt, opp_stmt],
                )
            ]

        if rv == 1:
            same_stmt = ensure_numeric_stmt(("same_ray", p.name, q.name, r.name))
            if same_stmt is None or q.num is None or p.num is None or r.num is None:
                return []
            dist_qp = q.num.distance(p.num)
            dist_qr = q.num.distance(r.num)
            if close_enough(dist_qp, dist_qr):
                return []
            if dist_qp > dist_qr:
                eq = sp.Eq(seg_pq, seg_pr + seg_qr)
            else:
                eq = sp.Eq(seg_qr, seg_pr + seg_pq)
            return [
                (
                    eq,
                    "degenerate_cosconst_collinear",
                    ["cosconst", "same_ray"],
                    [stmt, same_stmt],
                )
            ]
        return []

    def _statement_points(self, st: Statement) -> tuple[Point, ...]:
        out: list[Point] = []
        seen: set[Point] = set()

        def visit(obj: Any) -> None:
            if isinstance(obj, Point):
                if obj not in seen:
                    seen.add(obj)
                    out.append(obj)
                return
            if isinstance(obj, (tuple, list)):
                for item in obj:
                    visit(item)
                return
            for attr in ("p", "q", "a", "b", "c"):
                value = getattr(obj, attr, None)
                if isinstance(value, Point):
                    visit(value)

        for arg in st.args:
            visit(arg)
        return tuple(out)

    def _collect_relevant_point_names(self, goal: Statement) -> set[str]:
        dep_graph = self.proof_state.dep_graph
        hops = max(0, int(self.max_hops))
        frontier = {p.name for p in self._statement_points(goal)}
        relevant = set(frontier)
        if hops == 0:
            return relevant
        for _ in range(hops):
            new_names: set[str] = set()
            for st in dep_graph.hyper_graph.keys():
                pts = {p.name for p in self._statement_points(st)}
                if pts & frontier:
                    new_names |= pts
            new_frontier = new_names - relevant
            if not new_frontier:
                break
            relevant |= new_frontier
            frontier = new_frontier
        return relevant

    def _stmt_in_relevant(self, st: Statement, relevant_names: set[str]) -> bool:
        pts = self._statement_points(st)
        if not pts:
            return False
        return all(p.name in relevant_names for p in pts)

    def _is_algebraic_feedback_reason(self, reason: Any) -> bool:
        return "method=algebraic_feedback" in str(reason or "")

    def _is_angle_family_length_input_predicate(self, name: str) -> bool:
        return name in {
            "perp",
            "eqangle",
            "angle3_const",
            "angle3_eq",
            "angle3_supp",
            "angle3_value",
            "aconst",
            "same_ray",
            "opp_ray",
            "between",
        }

    def _statement_has_algebraic_feedback_ancestor(
        self,
        st: Statement,
        memo: Optional[dict[Statement, bool]] = None,
    ) -> bool:
        dep_graph = self.proof_state.dep_graph
        dep = dep_graph.hyper_graph.get(st)
        if dep is None:
            return False
        cache = memo if memo is not None else {}
        cached = cache.get(st)
        if cached is not None:
            return cached
        if self._is_algebraic_feedback_reason(dep.reason):
            cache[st] = True
            return True
        cache[st] = False
        for premise in dep.why:
            if self._statement_has_algebraic_feedback_ancestor(premise, cache):
                cache[st] = True
                return True
        return False

    def _statement_leaf_reasons(
        self,
        st: Statement,
        memo: Optional[dict[Statement, set[str]]] = None,
    ) -> set[str]:
        dep_graph = self.proof_state.dep_graph
        if st in getattr(dep_graph, "explicit_premise_statements", set()):
            return {IN_PREMISES}
        dep = dep_graph.hyper_graph.get(st)
        if dep is None:
            return set()
        cache = memo if memo is not None else {}
        cached = cache.get(st)
        if cached is not None:
            return cached
        if not dep.why:
            reasons = {str(dep.reason)}
            cache[st] = reasons
            return reasons
        reasons: set[str] = set()
        cache[st] = reasons
        for premise in dep.why:
            reasons |= self._statement_leaf_reasons(premise, cache)
        cache[st] = reasons
        return reasons

    def _statement_is_formally_grounded_angle_input(
        self,
        st: Statement,
        memo: Optional[dict[Statement, set[str]]] = None,
    ) -> bool:
        if st in getattr(
            self.proof_state.dep_graph,
            "explicit_premise_statements",
            set(),
        ):
            return True
        dep = self.proof_state.dep_graph.hyper_graph.get(st)
        if dep is None:
            return True
        if dep.reason == IN_PREMISES:
            return True
        leaf_reasons = self._statement_leaf_reasons(st, memo)
        if not leaf_reasons:
            return True
        return NUMERICAL_CHECK not in leaf_reasons

    def _stmt_usable_as_length_input(
        self,
        st: Statement,
        relevant_names: set[str],
        memo: Optional[dict[Statement, bool]] = None,
    ) -> bool:
        if not self._stmt_in_relevant(st, relevant_names):
            return False
        if self._statement_has_algebraic_feedback_ancestor(st, memo):
            return False
        if self._is_angle_family_length_input_predicate(st.predicate.NAME):
            return self._statement_is_formally_grounded_angle_input(st)
        return True

    def _right_triangle_from_perp(
        self, st: Statement
    ) -> Optional[tuple[Point, Point, Point]]:
        if st.predicate.NAME != "perp":
            return None
        a, b, c, d = st.args[:4]
        line1 = {a.name, b.name}
        line2 = {c.name, d.name}
        common = line1 & line2
        if len(common) != 1:
            return None
        v_name = next(iter(common))
        v = a if a.name == v_name else b if b.name == v_name else c if c.name == v_name else d
        p = b if a.name == v_name else a
        q = d if c.name == v_name else c
        if len({v.name, p.name, q.name}) != 3:
            return None
        return (v, p, q)

    def _construction_sentences(self) -> list[tuple[str, tuple[str, ...]]]:
        clauses = []
        seen = set()
        for p in self.proof_state.symbols_graph.nodes_of_type(Point):
            clause = getattr(p, "clause", None)
            if clause is None:
                continue
            key = repr(clause)
            if key in seen:
                continue
            seen.add(key)
            clauses.append(clause)

        out: list[tuple[str, tuple[str, ...]]] = []
        for cl in clauses:
            for s in cl.sentences:
                if len(s) > 0:
                    out.append((s[0], tuple(s[1:])))
        return out

    def _construction_clauses(self) -> list[Any]:
        clauses = []
        seen = set()
        for p in self.proof_state.symbols_graph.nodes_of_type(Point):
            clause = getattr(p, "clause", None)
            if clause is None:
                continue
            key = repr(clause)
            if key in seen:
                continue
            seen.add(key)
            clauses.append(clause)
        return clauses

    def _solve_rcompute(self, goal: Statement) -> NumericSolveResult:
        a, b, c, d = goal.args
        a = a
        b = b
        c = c
        d = d
        debug: dict[str, Any] = {
            "goal": goal.to_str(),
            "goal_type": "rcompute",
            "method": "unsupported",
            "answer": None,
            "inserted_predicate": None,
            "dependencies": [],
            "unsupported_reason": None,
            "solved": False,
        }

        direct_st, direct_val = self._find_rconst(a, b, c, d)
        if direct_st is not None and direct_val is not None:
            debug["method"] = "direct_rconst"
            debug["answer"] = _frac_token(direct_val)
            debug["dependencies"] = [direct_st.to_str()]
            self._mark_strict(debug, True)
            debug["solved"] = True
            return NumericSolveResult(direct_st, self._statement_dep(direct_st), debug)

        # Optional r2const path not implemented in current parser/predicate set.
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME == "r2const":
                debug["method"] = "r2const_sqrt"
                debug["unsupported_reason"] = "unsupported_sqrt_ratio"
                return NumericSolveResult(None, None, debug)

        ratio_attempt = self._solve_rcompute_via_message_passing(
            goal=goal,
            a=a,
            b=b,
            c=c,
            d=d,
            debug=debug,
        )
        if ratio_attempt is not None and ratio_attempt.ratio_value is not None and sp is not None:
            ratio_expr = sp.simplify(sp.nsimplify(ratio_attempt.ratio_value))
            if getattr(ratio_expr, "is_Rational", False):
                num, den = ratio_expr.as_numer_denom()
                ratio = Fraction(int(num), int(den))
                debug["method"] = "ratio_message_passing"
                debug["answer"] = _frac_token(ratio)
                debug["dependencies"] = [st.to_str() for st in ratio_attempt.dependencies]
                self._mark_strict(debug, True)
                return self._insert_statement(
                    goal=goal,
                    method="ratio_message_passing",
                    tokens=("rconst", a.name, b.name, c.name, d.name, _frac_token(ratio)),
                    dependencies=ratio_attempt.dependencies,
                    debug=debug,
                )
            debug["ratio_message_passing_non_rational"] = str(ratio_expr)

        unit_attempt = self._solve_rcompute_via_unit_length_closure(
            goal=goal,
            a=a,
            b=b,
            c=c,
            d=d,
            debug=debug,
        )
        if unit_attempt is not None and unit_attempt.ratio_value is not None and sp is not None:
            ratio_expr = sp.simplify(sp.nsimplify(unit_attempt.ratio_value))
            if getattr(ratio_expr, "is_Rational", False):
                num, den = ratio_expr.as_numer_denom()
                ratio = Fraction(int(num), int(den))
                debug["method"] = "unit_length_closure"
                debug["answer"] = _frac_token(ratio)
                debug["dependencies"] = [st.to_str() for st in unit_attempt.dependencies]
                self._mark_strict(debug, True)
                return self._insert_statement(
                    goal=goal,
                    method="unit_length_closure",
                    tokens=("rconst", a.name, b.name, c.name, d.name, _frac_token(ratio)),
                    dependencies=unit_attempt.dependencies,
                    debug=debug,
                )
            debug["unit_length_closure_non_rational"] = str(ratio_expr)

        ab = self._ensure_lconst(a, b)
        cd = self._ensure_lconst(c, d)
        if ab.value is None or cd.value is None or ab.statement is None or cd.statement is None:
            debug["method"] = "unsupported"
            debug["dependencies"] = [
                x.to_str()
                for x in (ab.statement, cd.statement)
                if x is not None
            ]
            has_symbolic = any(
                st.predicate.NAME
                in {"eqratio", "simtri", "simtrir", "contri", "contrir", "midp"}
                for st in self.proof_state.dep_graph.hyper_graph.keys()
            )
            debug["unsupported_reason"] = (
                "unsupported_symbolic_ratio" if has_symbolic else "missing_length_for_ratio"
            )
            debug["length_sub_debug"] = [ab.sub_debug, cd.sub_debug]
            return NumericSolveResult(None, None, debug)

        if cd.value == 0:
            debug["method"] = "length_ratio"
            debug["dependencies"] = [ab.statement.to_str(), cd.statement.to_str()]
            debug["unsupported_reason"] = "denominator_length_zero"
            return NumericSolveResult(None, None, debug)

        ratio = _length_expr(ab.value) / _length_expr(cd.value)
        if sp is not None:
            ratio = sp.simplify(ratio)
            if not getattr(ratio, "is_Rational", False):
                debug["method"] = "length_ratio"
                debug["dependencies"] = [ab.statement.to_str(), cd.statement.to_str()]
                debug["unsupported_reason"] = "unsupported_algebraic_ratio"
                return NumericSolveResult(None, None, debug)
            ratio = Fraction(int(ratio.as_numer_denom()[0]), int(ratio.as_numer_denom()[1]))
        debug["method"] = "length_ratio"
        debug["answer"] = _frac_token(ratio)
        debug["dependencies"] = [ab.statement.to_str(), cd.statement.to_str()]
        return self._insert_statement(
            goal=goal,
            method="length_ratio",
            tokens=("rconst", a.name, b.name, c.name, d.name, _frac_token(ratio)),
            dependencies=[ab.statement, cd.statement],
            debug=debug,
        )

    def _solve_acompute(self, goal: Statement) -> NumericSolveResult:
        a, b, c, d = goal.args
        debug: dict[str, Any] = {
            "goal": goal.to_str(),
            "goal_type": "acompute",
            "method": "unsupported",
            "answer_type": "unsupported",
            "answer": None,
            "source_predicate": None,
            "inserted_predicate": None,
            "dependencies": [],
            "unsupported_reason": None,
            "solved": False,
        }

        direct_st, direct_ang = self._find_aconst(a, b, c, d)
        if direct_st is not None and direct_ang is not None:
            debug["method"] = "direct_aconst"
            debug["answer_type"] = "standard_angle"
            debug["answer"] = fraction_to_angle(direct_ang)
            debug["source_predicate"] = "aconst"
            debug["dependencies"] = [direct_st.to_str()]
            self._mark_strict(debug, True)
            debug["solved"] = True
            return NumericSolveResult(direct_st, self._statement_dep(direct_st), debug)

        para_st = self._find_line_relation("para", a, b, c, d)
        if para_st is not None:
            debug["method"] = "para"
            debug["answer_type"] = "standard_angle"
            debug["answer"] = "0pi/1"
            debug["source_predicate"] = "para"
            debug["dependencies"] = [para_st.to_str()]
            self._mark_strict(debug, True)
            return self._insert_statement(
                goal=goal,
                method="para",
                tokens=("aconst", a.name, b.name, c.name, d.name, "0pi/1"),
                dependencies=[para_st],
                debug=debug,
            )

        perp_st = self._find_line_relation("perp", a, b, c, d)
        if perp_st is not None:
            debug["method"] = "perp"
            debug["answer_type"] = "standard_angle"
            debug["answer"] = "1pi/2"
            debug["source_predicate"] = "perp"
            debug["dependencies"] = [perp_st.to_str()]
            self._mark_strict(debug, True)
            return self._insert_statement(
                goal=goal,
                method="perp",
                tokens=("aconst", a.name, b.name, c.name, d.name, "1pi/2"),
                dependencies=[perp_st],
                debug=debug,
            )

        triplet = self._goal_triplet(a, b, c, d)
        if triplet is not None:
            x, v, y = triplet
            trig_st, trig_val, trig_name = self._find_trig_source(x, v, y)
            if trig_st is not None and trig_val is not None and trig_name is not None:
                debug["source_predicate"] = trig_name
                debug["dependencies"] = [trig_st.to_str()]
                standard_ang = self._trig_standard_angle(trig_name, trig_val)
                if standard_ang is not None:
                    debug["method"] = "trig_standard_angle"
                    debug["answer_type"] = "standard_angle"
                    debug["answer"] = fraction_to_angle(standard_ang)
                    self._mark_strict(debug, True)
                    inserted = self._insert_statement(
                        goal=goal,
                        method="trig_standard_angle",
                        tokens=(
                            "aconst",
                            a.name,
                            b.name,
                            c.name,
                            d.name,
                            fraction_to_angle(standard_ang),
                        ),
                        dependencies=[trig_st],
                        debug=debug,
                    )
                    if inserted.inserted_statement is not None:
                        return inserted
                    debug["solved"] = True
                    debug["inserted_predicate"] = None
                    debug["unsupported_reason"] = None
                    debug[
                        "note"
                    ] = "Returned standard trig angle; not inserted into aconst because the current aconst orientation semantics did not pass numerical validation for this token."
                    return NumericSolveResult(None, None, debug)

                debug["method"] = "inverse_trig_expression"
                debug["answer_type"] = "inverse_trig_expression"
                debug["answer"] = _inv_trig_expr(trig_name, trig_val)
                self._mark_strict(debug, True)
                debug["solved"] = True
                debug["inserted_predicate"] = None
                debug[
                    "note"
                ] = "Returned symbolic inverse-trig expression; not inserted into aconst because aconst parser does not support inverse trig yet."
                return NumericSolveResult(None, None, debug)

        if any(p.num is None for p in (a, b, c, d)):
            debug["method"] = "unsupported"
            debug["unsupported_reason"] = "missing_coordinate_model"
            return NumericSolveResult(None, None, debug)

        debug["source_predicate"] = "coordinate_model"
        try:
            ang = ((c.num - d.num).angle() - (a.num - b.num).angle()) % pi
            if close_enough(ang, pi):
                ang = 0.0
            frac = get_quotient(ang / pi) % 1
        except Exception:
            debug["method"] = "unsupported"
            debug["unsupported_reason"] = "coordinate_angle_not_rationalizable"
            return NumericSolveResult(None, None, debug)

        debug["method"] = "coordinate_rationalized"
        debug["answer_type"] = "coordinate_angle"
        debug["answer"] = fraction_to_angle(frac)
        self._mark_strict(debug, False, "coordinate_model_only")
        return self._insert_statement(
            goal=goal,
            method="coordinate_rationalized",
            tokens=("aconst", a.name, b.name, c.name, d.name, fraction_to_angle(frac)),
            dependencies=[],
            debug=debug,
        )

    def _solve_angle3_compute(self, goal: Statement) -> NumericSolveResult:
        a, b, c = goal.args
        debug: dict[str, Any] = {
            "goal": goal.to_str(),
            "goal_type": "angle3_compute",
            "method": "unsupported",
            "answer_type": "unsupported",
            "answer": None,
            "source_predicate": None,
            "inserted_predicate": None,
            "dependencies": [],
            "unsupported_reason": None,
            "solved": False,
        }
        if self.config.get("use_angle_closure", True):
            self._write_numeric_trace("angle3_compute_angle_closure_start", goal)
            relevant = self._collect_relevant_point_names(goal)
            closure = run_angle_closure(
                AngleClosureContext(
                    goal=goal,
                    solver=self,
                    proof_state=self.proof_state,
                    dep_graph=self.proof_state.dep_graph,
                    relevant_names=relevant,
                    config=self.config,
                    debug_enabled=self.debug_enabled,
                )
            )
            debug["angle_closure_debug"] = closure.debug
            self._write_numeric_trace(
                "angle3_compute_angle_closure_end",
                goal,
                solved=closure.solved,
                target_value=str(closure.target_value) if closure.target_value is not None else None,
                unsupported_reason=closure.debug.get("unsupported_reason"),
            )
        self._write_numeric_trace("angle3_compute_feedback_build_start", goal)
        debug["angle3_target_feedback"] = self._build_angle3_target_feedback(
            goal,
            keep_pure_triangle_sum=True,
        )
        self._write_numeric_trace(
            "angle3_compute_feedback_build_end",
            goal,
            target_in_angle_system=debug["angle3_target_feedback"].get("target_in_angle_system"),
            target_const=debug["angle3_target_feedback"].get("target_const"),
            relation_count=len(debug["angle3_target_feedback"].get("target_local_relations") or []),
        )
        if self.config.get("use_angle_closure", True):
            if closure.solved and closure.target_value is not None:
                debug["method"] = "angle_closure"
                debug["answer_type"] = "ordinary_angle"
                debug["answer"] = fraction_to_ordinary_angle(closure.target_value)
                debug["source_predicate"] = "angle_closure"
                debug["dependencies"] = [st.to_str() for st in closure.dependencies]
                self._mark_strict(debug, True)
                return self._insert_exact_statement(
                    goal=goal,
                    method="angle_closure",
                    tokens=(
                        "angle3_const",
                        a.name,
                        b.name,
                        c.name,
                        fraction_to_ordinary_angle(closure.target_value),
                    ),
                    dependencies=list(closure.dependencies),
                    debug=debug,
                )

        self._write_numeric_trace("angle3_compute_direct_lookup_start", goal)
        lookup_t0 = time.perf_counter()
        direct_st, direct_ang = self._find_angle3_const(a, b, c)
        self._write_numeric_trace(
            "angle3_compute_direct_lookup_angle3_const_end",
            goal,
            elapsed_time_s=time.perf_counter() - lookup_t0,
            found=direct_st is not None and direct_ang is not None,
        )
        if direct_st is not None and direct_ang is not None:
            self._write_numeric_trace(
                "angle3_compute_direct_lookup_hit",
                goal,
                source="angle3_const",
            )
            debug["method"] = "direct_angle3_const"
            debug["answer_type"] = "ordinary_angle"
            debug["answer"] = fraction_to_ordinary_angle(direct_ang)
            debug["exact_answer"] = _angle_expr_token(direct_ang)
            debug["display_answer"] = _angle_degree_display(direct_ang)
            debug["source_predicate"] = "angle3_const"
            debug["dependencies"] = [direct_st.to_str()]
            self._mark_strict(debug, True)
            debug["solved"] = True
            return NumericSolveResult(direct_st, self._statement_dep(direct_st), debug)

        lookup_t0 = time.perf_counter()
        direct_value_st, direct_value = self._find_angle3_value(a, b, c)
        self._write_numeric_trace(
            "angle3_compute_direct_lookup_angle3_value_end",
            goal,
            elapsed_time_s=time.perf_counter() - lookup_t0,
            found=direct_value_st is not None and direct_value is not None,
        )
        if direct_value_st is not None and direct_value is not None:
            self._write_numeric_trace(
                "angle3_compute_direct_lookup_hit",
                goal,
                source="angle3_value",
            )
            debug["method"] = "direct_angle3_value"
            debug["answer_type"] = "angle_expr"
            debug["answer"] = _angle_expr_token(direct_value)
            debug["exact_answer"] = _angle_expr_token(direct_value)
            debug["display_answer"] = _angle_degree_display(direct_value)
            debug["source_predicate"] = "angle3_value"
            debug["dependencies"] = [direct_value_st.to_str()]
            self._mark_strict(debug, True)
            debug["solved"] = True
            return NumericSolveResult(
                direct_value_st,
                self._statement_dep(direct_value_st),
                debug,
            )

        self._write_numeric_trace("angle3_compute_compute_expr_value_start", goal)
        expr_value_t0 = time.perf_counter()
        angle3_result = self.proof_state.dep_graph.ar.angle3_system.compute_expr_value(
            goal,
            include_support=self._want_premise_support(),
        )
        self._write_numeric_trace(
            "angle3_compute_compute_expr_value_end",
            goal,
            elapsed_time_s=time.perf_counter() - expr_value_t0,
            has_value=angle3_result.value is not None,
            support_key_count=len(angle3_result.support_equation_keys),
            support_dep_count=len(angle3_result.support_dependencies),
        )
        if angle3_result.value is not None:
            if self._want_premise_support():
                debug["support_equation_keys"] = list(angle3_result.support_equation_keys)
                debug["support_dependencies"] = [st.to_str() for st in angle3_result.support_dependencies]
                all_records = {
                    record.canonical_key: record
                    for record in self.proof_state.dep_graph.ar.angle3_system._all_records()
                }
                support_metadata = [
                    {
                        "equation_key": key,
                        "equation": str(all_records[key].eq),
                        "rule_name": all_records[key].source_rule,
                        "source_predicates": list(all_records[key].source_predicates),
                        "dependencies": [st.to_str() for st in all_records[key].dependencies],
                    }
                    for key in angle3_result.support_equation_keys
                    if key in all_records
                ]
                debug["support_equation_metadata"] = support_metadata
                debug["primary_equation_metadata"] = self._primary_support_metadata(support_metadata)
            return self._finalize_strict_angle_result(
                goal=goal,
                method="angle3_affine",
                result_value=angle3_result.value,
                dependencies=list(angle3_result.dependencies),
                debug=debug,
                source_predicate="angle3_affine",
            )

        fallback_candidates = self._rank_angle3_trig_fallback_candidates(a, b, c)
        debug["angle3_trig_fallback_candidates"] = fallback_candidates
        max_fallback_attempts = max(
            1,
            int(self.config.get("angle3_compute_trig_fallback_max_attempts", 2)),
        )
        fallback_attempts = 0
        for candidate in fallback_candidates:
            trig_compute_name = str(candidate.get("trig_compute_name"))
            ready = bool(candidate.get("ready"))
            ready_reason = str(candidate.get("reason") or "insufficient_known_quantities")
            debug[f"{trig_compute_name}_fallback_skipped"] = {
                "skipped": not ready,
                "reason": ready_reason,
                "score": candidate.get("score"),
            }
            if not ready:
                self._write_numeric_trace(
                    "angle3_compute_trig_fallback_skipped",
                    goal,
                    trig_compute_name=trig_compute_name,
                    reason=ready_reason,
                )
                continue
            if fallback_attempts >= max_fallback_attempts:
                break
            fallback_attempts += 1
            trig_goal = Statement.from_tokens(
                (trig_compute_name, a.name, b.name, c.name),
                self.proof_state.dep_graph,
            )
            if trig_goal is None:
                continue
            self._write_numeric_trace(
                "angle3_compute_trig_fallback_selected",
                goal,
                trig_compute_name=trig_compute_name,
                reason=ready_reason,
                score=candidate.get("score"),
                attempt=fallback_attempts,
            )
            trig_result = self._solve_trig_compute(
                trig_goal,
                _allow_angle_fallback=False,
            )
            debug[f"{trig_compute_name}_fallback"] = {
                "candidate_analysis": candidate,
                "solve_debug": trig_result.debug,
            }
            direct_st, direct_ang = self._find_angle3_const(a, b, c)
            if direct_st is not None and direct_ang is not None:
                debug["method"] = (
                    "goal_formula_trig_bridge"
                    if trig_compute_name == "cos_compute"
                    else "goal_trig_bridge"
                )
                debug["answer_type"] = "ordinary_angle"
                debug["answer"] = fraction_to_ordinary_angle(direct_ang)
                debug["exact_answer"] = _angle_expr_token(direct_ang)
                debug["display_answer"] = _angle_degree_display(direct_ang)
                debug["source_predicate"] = "angle3_const"
                debug["dependencies"] = [direct_st.to_str()]
                self._mark_strict(debug, True)
                debug["solved"] = True
                return NumericSolveResult(
                    direct_st,
                    self._statement_dep(direct_st),
                    debug,
                )
            direct_value_st, direct_value = self._find_angle3_value(a, b, c)
            if direct_value_st is not None and direct_value is not None:
                debug["method"] = (
                    "goal_formula_trig_bridge"
                    if trig_compute_name == "cos_compute"
                    else "goal_trig_bridge"
                )
                debug["answer_type"] = "angle_expr"
                debug["answer"] = _angle_expr_token(direct_value)
                debug["exact_answer"] = _angle_expr_token(direct_value)
                debug["display_answer"] = _angle_degree_display(direct_value)
                debug["source_predicate"] = "angle3_value"
                debug["dependencies"] = [direct_value_st.to_str()]
                self._mark_strict(debug, True)
                debug["solved"] = True
                return NumericSolveResult(
                    direct_value_st,
                    self._statement_dep(direct_value_st),
                    debug,
                )
            angle3_result = self.proof_state.dep_graph.ar.angle3_system.compute_expr_value(
                goal,
                include_support=self._want_premise_support(),
            )
            if angle3_result.value is not None:
                return self._finalize_strict_angle_result(
                    goal=goal,
                    method=(
                        "goal_formula_trig_bridge"
                        if trig_compute_name == "cos_compute"
                        else "goal_trig_bridge"
                    ),
                    result_value=angle3_result.value,
                    dependencies=list(angle3_result.dependencies),
                    debug=debug,
                    source_predicate="angle3_value",
                )

        if any(p.num is None for p in (a, b, c)):
            self._write_numeric_trace(
                "angle3_compute_coordinate_fallback_blocked",
                goal,
                reason="missing_coordinate_model",
            )
            debug["method"] = "unsupported"
            debug["unsupported_reason"] = "missing_coordinate_model"
            return NumericSolveResult(None, None, debug)

        self._write_numeric_trace("angle3_compute_coordinate_fallback_start", goal)
        ang = ordinary_angle(a.num, b.num, c.num)
        if ang is None:
            self._write_numeric_trace(
                "angle3_compute_coordinate_fallback_failed",
                goal,
                reason="coordinate_angle_not_rationalizable",
            )
            debug["method"] = "unsupported"
            debug["unsupported_reason"] = "coordinate_angle_not_rationalizable"
            return NumericSolveResult(None, None, debug)
        frac = get_quotient(ang / pi)
        self._write_numeric_trace(
            "angle3_compute_coordinate_fallback_end",
            goal,
            answer=fraction_to_ordinary_angle(frac),
        )
        debug["method"] = "coordinate_rationalized"
        debug["answer_type"] = "ordinary_angle"
        debug["answer"] = fraction_to_ordinary_angle(frac)
        self._mark_strict(debug, False, "coordinate_model_only")
        return self._insert_statement(
            goal=goal,
            method="coordinate_rationalized",
            tokens=("angle3_const", a.name, b.name, c.name, fraction_to_ordinary_angle(frac)),
            dependencies=[],
            debug=debug,
        )

    def _scompute_failure_suggestions(
        self, shape_name: str, points: tuple[Point, ...], reason: str | None
    ) -> list[str]:
        if reason in {"missing_parallelogram_height", "missing_area_height"} and len(points) == 4:
            a, b, c, d = points
            return [
                f"lcompute {a.name} {b.name}",
                f"lcompute {c.name} <foot_on_{a.name}{b.name}>",
                f"lcompute {b.name} {c.name}",
                f"lcompute {a.name} <foot_on_{b.name}{c.name}>",
                (
                    "If no foot exists, add H on the base line and assume "
                    f"perp {c.name} H {a.name} {b.name}"
                ),
            ]
        if reason == "missing_trapezoid_height" and len(points) == 4:
            a, b, c, d = points
            return [
                f"lcompute {a.name} {b.name}",
                f"lcompute {c.name} {d.name}",
                f"lcompute {c.name} <foot_on_{a.name}{b.name}>",
                (
                    "If no foot exists, add H on a base line and assume "
                    f"perp {c.name} H {a.name} {b.name}"
                ),
            ]
        if reason in {"missing_rectangle_side", "missing_square_side"} and len(points) >= 2:
            return [f"lcompute {points[0].name} {points[1].name}"]
        if reason == "missing_kite_diagonal" and len(points) == 4:
            a, b, c, d = points
            return [f"lcompute {a.name} {c.name}", f"lcompute {b.name} {d.name}"]
        return []

    def _polygon_edges(self, points: tuple[Point, ...]) -> tuple[tuple[Point, Point], ...]:
        if len(points) < 2:
            return tuple()
        return tuple((points[i], points[(i + 1) % len(points)]) for i in range(len(points)))

    def _segment_display_name(self, a: Point, b: Point) -> str:
        return f"{a.name}{b.name}".upper()

    def _point_cycle_name(self, points: tuple[Point, ...]) -> str:
        return "".join(p.name.upper() for p in points)

    def _length_lookup_status(self, a: Point, b: Point) -> tuple[LengthLookup, str]:
        lookup = self._ensure_lconst(a, b)
        if lookup.statement is not None and lookup.value is not None:
            return lookup, "known"
        sub_debug = lookup.sub_debug or {}
        if isinstance(sub_debug, dict) and sub_debug.get("target_in_length_system"):
            return lookup, "entered"
        return lookup, "missing"

    def _build_perimeter_feedback(
        self,
        *,
        shape_name: str,
        points: tuple[Point, ...],
    ) -> dict[str, Any]:
        edges = self._polygon_edges(points)
        edge_labels = [self._segment_display_name(a, b) for a, b in edges]
        known_lengths: list[str] = []
        missing_lengths: list[str] = []
        for a, b in edges:
            _, status = self._length_lookup_status(a, b)
            label = self._segment_display_name(a, b)
            if status == "known":
                known_lengths.append(label)
            else:
                missing_lengths.append(label)
        polygon_name = self._point_cycle_name(points)
        return {
            "target": f"P({polygon_name})",
            "shape": shape_name,
            "points": [p.name.upper() for p in points],
            "target_in_perimeter_formula": True,
            "formula": f"P({polygon_name}) = {' + '.join(edge_labels)}" if edge_labels else f"P({polygon_name})",
            "rule_names": ["perimeter_definition"],
            "related_quantities": edge_labels,
            "known_lengths": known_lengths,
            "missing_lengths": missing_lengths,
        }

    def _solve_pcompute_via_length_closure(
        self,
        goal: Statement,
        debug: dict[str, Any],
    ) -> Optional[NumericSolveResult]:
        if sp is None or not self.config.get("use_length_closure", True):
            return None
        from newclid.algebraic_reasoning.closures.length_closure import (
            LengthClosureContext,
            run_length_closure,
        )

        shape_name = goal.args[0]
        points = tuple(goal.args[1:])
        result = run_length_closure(
            LengthClosureContext(
                goal=goal,
                solver=self,
                proof_state=self.proof_state,
                dep_graph=self.proof_state.dep_graph,
                relevant_names=self._collect_relevant_point_names(goal),
                config=self.config,
                debug_enabled=self.debug_enabled,
            )
        )
        closure_debug = dict(result.debug)
        debug["perimeter_length_closure"] = closure_debug
        if not closure_debug.get("solved") or result.target_value is None:
            return None
        try:
            value = sp.simplify(sp.nsimplify(result.target_value))
        except Exception:
            return None
        if getattr(value, "free_symbols", set()):
            return None
        if not self._is_positive_real_expr(value):
            debug["perimeter_length_closure_rejected_reason"] = "non_positive_value"
            return None

        deps = (
            list(result.dependency.why)
            if result.dependency is not None and getattr(result.dependency, "why", None)
            else []
        )
        debug["selected_solution"] = _length_token(value)
        debug["answer"] = _length_token(value)
        return self._insert_exact_statement(
            goal=goal,
            method="perimeter_length_closure",
            tokens=("pconst", shape_name)
            + tuple(p.name for p in points)
            + (_length_token(value),),
            dependencies=deps,
            debug=debug,
        )

    def _construction_circle_members(self, o: Point) -> list[Point]:
        members: list[Point] = []
        for sentence_name, sentence_args in self._construction_sentences():
            if sentence_name != "circle" or len(sentence_args) < 2:
                continue
            center_name = sentence_args[0]
            if center_name != o.name:
                continue
            for name in sentence_args[1:]:
                point = self.proof_state.symbols_graph.name2node.get(name)
                if isinstance(point, Point) and point.name != o.name and point not in members:
                    members.append(point)
        return members

    def _construction_on_circle_members(self, o: Point) -> list[Point]:
        members: list[Point] = []
        for sentence_name, sentence_args in self._construction_sentences():
            if sentence_name != "on_circle" or len(sentence_args) < 3:
                continue
            point_name, center_name, radius_name = sentence_args[:3]
            if center_name != o.name:
                continue
            for name in (point_name, radius_name):
                point = self.proof_state.symbols_graph.name2node.get(name)
                if isinstance(point, Point) and point.name != o.name and point not in members:
                    members.append(point)
        return members

    def _merge_simple_feedback_relations(
        self, relations: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        for relation in relations:
            key = relation.get("equation") or ""
            row = merged.get(key)
            if row is None:
                merged[key] = relation
                continue
            for field in ("rule_names", "source_predicates", "related_quantities"):
                for item in relation.get(field) or []:
                    if item and item not in row[field]:
                        row[field].append(item)
        return list(merged.values())

    def _build_radius_feedback(self, o: Point) -> dict[str, Any]:
        center_label = o.name.upper()
        radius_const = self._find_radius_const(o)
        relations: list[dict[str, Any]] = []
        known_lengths: list[str] = []
        missing_lengths: list[str] = []
        known_radius: str | None = None

        if radius_const is not None:
            known_radius = _length_token(radius_const.args[1])
            relations.append(
                {
                    "equation": f"r({center_label}) = {known_radius}",
                    "rule_names": ["radius_const"],
                    "source_predicates": ["radius_const"],
                    "related_quantities": [],
                    "length_status": "known",
                }
            )

        member_points: list[Point] = []
        for point in (
            self._circle_member_points(o)
            + self._construction_circle_members(o)
            + self._construction_on_circle_members(o)
        ):
            if point not in member_points:
                member_points.append(point)

        for point in member_points:
            segment_label = self._segment_display_name(o, point)
            _, status = self._length_lookup_status(o, point)
            relations.append(
                {
                    "equation": f"r({center_label}) = {segment_label}",
                    "rule_names": ["circle_radius"],
                    "source_predicates": ["circle_radius"],
                    "related_quantities": [segment_label],
                    "length_status": status,
                }
            )
            if status == "known":
                if segment_label not in known_lengths:
                    known_lengths.append(segment_label)
            else:
                if segment_label not in missing_lengths:
                    missing_lengths.append(segment_label)

        relations = self._merge_simple_feedback_relations(relations)
        return {
            "target": f"r({center_label})",
            "center": center_label,
            "target_in_radius_system": bool(relations),
            "known_radius": known_radius,
            "relations": relations,
            "known_lengths": known_lengths,
            "missing_lengths": missing_lengths,
        }

    def _build_circumference_feedback(self, o: Point) -> dict[str, Any]:
        center_label = o.name.upper()
        radius_feedback = self._build_radius_feedback(o)
        if radius_feedback.get("known_radius") is not None:
            radius_status = "known"
        elif radius_feedback.get("target_in_radius_system"):
            radius_status = "entered"
        else:
            radius_status = "missing"
        return {
            "target": f"C({center_label})",
            "center": center_label,
            "target_in_circumference_formula": True,
            "formula": f"C({center_label}) = 2π*r({center_label})",
            "rule_names": ["circumference_formula"],
            "radius_status": radius_status,
            "radius_feedback": radius_feedback,
        }

    def _arc_path_label(self, points: tuple[Point, ...]) -> str:
        labels = [p.name.upper() for p in points]
        if len(labels) <= 2:
            return "".join(labels)
        return "-".join(labels)

    def _arc_measure_target_text(self, o: Point, points: tuple[Point, ...]) -> str:
        return f"m(arc_{o.name.upper()} {self._arc_path_label(points)})"

    def _arc_length_target_text(self, o: Point, points: tuple[Point, ...]) -> str:
        return f"L(arc_{o.name.upper()} {self._arc_path_label(points)})"

    def _radius_target_text(self, o: Point) -> str:
        return f"r({o.name.upper()})"

    def _build_arc_measure_feedback(
        self,
        o: Point,
        points: tuple[Point, ...],
        *,
        unsupported_reason: str | None = None,
    ) -> dict[str, Any]:
        target = self._arc_measure_target_text(o, points)
        arc_length_target = self._arc_length_target_text(o, points)
        radius_target = self._radius_target_text(o)
        radius_expr, _radius_deps, _radius_reason = self._radius_expr(o)
        arc_length_stmt = self._find_arc_length_const(o, points)
        relations: list[dict[str, Any]] = []
        missing_quantities: list[str] = []
        suggested_next_goals: list[str] = []

        if arc_length_stmt is not None:
            missing_for_relation: list[str] = []
            if radius_expr is None:
                missing_for_relation.append(radius_target)
                missing_quantities.append(radius_target)
                suggested_next_goals.append(f"radius_compute {o.name}")
            relations.append(
                {
                    "equation": f"{target} = {arc_length_target} / (pi*{radius_target})",
                    "rule_names": ["arc_length_radius_formula"],
                    "source_predicates": ["arc_length_const"],
                    "related_quantities": [arc_length_target, radius_target],
                    "missing_quantities": missing_for_relation,
                }
            )

        relations = self._merge_simple_feedback_relations(relations)
        missing_arc_order = unsupported_reason == "missing_arc_order"
        target_in_relations = bool(relations)
        angle_fallback_goal = None
        if not target_in_relations and not missing_arc_order and len(points) >= 2:
            angle_fallback_goal = f"angle3_compute {points[0].name} {o.name} {points[-1].name}"

        return {
            "target": target,
            "center": o.name.upper(),
            "points": [p.name.upper() for p in points],
            "target_in_arc_measure_relations": target_in_relations,
            "relations": relations,
            "missing_quantities": list(dict.fromkeys(missing_quantities)),
            "angle_fallback_goal": angle_fallback_goal,
            "missing_arc_order": missing_arc_order,
            "suggested_next_goals": list(dict.fromkeys(suggested_next_goals)),
        }

    def _build_arc_length_feedback(
        self,
        o: Point,
        points: tuple[Point, ...],
        *,
        unsupported_reason: str | None = None,
    ) -> dict[str, Any]:
        target = self._arc_length_target_text(o, points)
        radius_target = self._radius_target_text(o)
        measure_target = self._arc_measure_target_text(o, points)
        radius_expr, _radius_deps, _radius_reason = self._radius_expr(o)
        direct_arc_measure = self._find_arc_measure_const(o, points)

        radius_status = "known" if radius_expr is not None else "missing"
        if unsupported_reason == "missing_arc_order":
            arc_measure_status = "missing_order"
        elif direct_arc_measure is not None:
            arc_measure_status = "known"
        else:
            arc_measure_status = "missing"

        missing_quantities: list[str] = []
        suggested_next_goals: list[str] = []
        if radius_status == "missing":
            missing_quantities.append(radius_target)
            suggested_next_goals.append(f"radius_compute {o.name}")
        if arc_measure_status == "missing":
            missing_quantities.append(measure_target)
            suggested_next_goals.append(
                " ".join(("arc_measure_compute", o.name) + tuple(p.name for p in points))
            )

        return {
            "target": target,
            "center": o.name.upper(),
            "points": [p.name.upper() for p in points],
            "target_in_arc_length_formula": True,
            "formula": f"{target} = pi*{radius_target}*{measure_target}",
            "radius_status": radius_status,
            "arc_measure_status": arc_measure_status,
            "missing_quantities": list(dict.fromkeys(missing_quantities)),
            "suggested_next_goals": list(dict.fromkeys(suggested_next_goals)),
        }

    def _solve_pcompute(self, goal: Statement) -> NumericSolveResult:
        shape_name = goal.args[0]
        points = tuple(goal.args[1:])
        debug: dict[str, Any] = {
            "goal": goal.to_str(),
            "goal_type": "pcompute",
            "shape": shape_name,
            "points": [p.name for p in points],
            "selected_solution": None,
            "inserted_predicate": None,
            "solved": False,
        }
        debug["perimeter_feedback"] = self._build_perimeter_feedback(
            shape_name=shape_name,
            points=points,
        )
        if goal.check():
            dep = goal.why()
            return NumericSolveResult(dep.statement if dep else None, dep, {**debug, "path": "existing-check", "solved": True})
        if sp is None:
            debug["unsupported_reason"] = "sympy_not_available"
            return NumericSolveResult(None, None, debug)
        closure_result = self._solve_pcompute_via_length_closure(goal, debug)
        if closure_result is not None and closure_result.debug.get("solved"):
            return closure_result
        total = sp.Integer(0)
        deps: list[Statement] = []
        missing: list[str] = []
        for a, b in self._polygon_edges(points):
            expr, edge_deps, reason = self._computed_length_expr(a, b)
            if expr is None:
                missing.append(f"{a.name}{b.name}:{reason or 'missing_length'}")
                continue
            total += length_expr_to_sympy(expr)
            deps.extend(edge_deps)
        if missing:
            debug["unsupported_reason"] = "missing_perimeter_side"
            debug["missing_edges"] = missing
            actual = numeric_perimeter_for_shape(shape_name, points)
            if actual is not None:
                debug["numeric_perimeter_hint"] = actual
            return NumericSolveResult(None, None, debug)
        value = sp.simplify(total)
        debug["selected_solution"] = _length_token(value)
        debug["answer"] = _length_token(value)
        return self._insert_exact_statement(
            goal=goal,
            method="perimeter_sum",
            tokens=("pconst", shape_name) + tuple(p.name for p in points) + (_length_token(value),),
            dependencies=deps,
            debug=debug,
        )

    def _find_radius_const(self, o: Point) -> Optional[Statement]:
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "radius_const":
                continue
            center, _ = st.args
            if center.name == o.name:
                return st
        return None

    def _circle_member_points(self, o: Point) -> list[Point]:
        members: list[Point] = []
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "circle":
                continue
            center = st.args[0]
            if center.name != o.name:
                continue
            for point in st.args[1:]:
                if point.name != o.name and point not in members:
                    members.append(point)
        return members

    def _circle_statements_for_center(self, o: Point) -> list[Statement]:
        out: list[Statement] = []
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME == "circle" and len(st.args) >= 2 and st.args[0].name == o.name:
                out.append(st)
        return out

    def _rectangle_circumradius_expr(
        self, o: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        if sp is None:
            return None, [], "sympy_not_available"
        members = self._circle_member_points(o)
        member_names = {p.name for p in members}
        if len(member_names) < 4:
            return None, [], "missing_rectangle_circumradius_relation"

        circle_support = self._circle_statements_for_center(o)
        candidates: list[tuple[tuple[Point, ...], list[Statement]]] = []
        seen: set[tuple[str, ...]] = set()

        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "shape" or st.args[0] not in {"rectangle", "square"}:
                continue
            pts = tuple(st.args[1:])
            if len(pts) != 4 or any(p.name not in member_names for p in pts):
                continue
            key = tuple(p.name for p in pts)
            if key in seen:
                continue
            seen.add(key)
            candidates.append((pts, [st]))

        for sentence_name, sentence_args in self._construction_sentences():
            if sentence_name not in {"rectangle", "square", "isquare"}:
                continue
            pts: list[Point] = []
            ok = True
            for name in sentence_args[:4]:
                point = self.proof_state.symbols_graph.name2node.get(name)
                if not isinstance(point, Point) or point.name not in member_names:
                    ok = False
                    break
                pts.append(point)
            if not ok or len(pts) != 4:
                continue
            key = tuple(p.name for p in pts)
            if key in seen:
                continue
            seen.add(key)
            candidates.append((tuple(pts), []))

        for pts, deps in candidates:
            support = deps[:]
            for st in circle_support:
                st_members = {p.name for p in st.args[1:]}
                if all(p.name in st_members for p in pts):
                    support.append(st)
                    break
            for i in range(4):
                side_a, deps_a, _ = self._computed_length_expr(pts[i], pts[(i + 1) % 4])
                side_b, deps_b, _ = self._computed_length_expr(
                    pts[(i + 1) % 4], pts[(i + 2) % 4]
                )
                if side_a is None or side_b is None:
                    continue
                expr = sp.simplify(
                    sp.sqrt(length_expr_to_sympy(side_a) ** 2 + length_expr_to_sympy(side_b) ** 2)
                    / 2
                )
                return expr, support + deps_a + deps_b, "rectangle_circumradius_formula"

        return None, [], "missing_rectangle_circumradius_relation"

    def _diameter_radius_expr(
        self, o: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        if sp is None:
            return None, [], "sympy_not_available"
        members = self._circle_member_points(o)
        if len(members) < 2:
            return None, [], "missing_diameter_relation"
        circle_support = self._circle_statements_for_center(o)

        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                coll_dep: Optional[Statement] = None
                for st in self.proof_state.dep_graph.hyper_graph.keys():
                    if st.predicate.NAME != "coll":
                        continue
                    if {p.name for p in st.args} != {a.name, o.name, b.name}:
                        continue
                    if _collinear_between(a, o, b):
                        coll_dep = st
                        break
                if coll_dep is None:
                    continue

                support: list[Statement] = [coll_dep]
                for st in circle_support:
                    st_members = {p.name for p in st.args[1:]}
                    if {a.name, b.name}.issubset(st_members):
                        support.append(st)
                        break

                diameter, diameter_deps, _ = self._computed_length_expr(a, b)
                if diameter is not None:
                    return (
                        sp.simplify(length_expr_to_sympy(diameter) / 2),
                        support + diameter_deps,
                        "diameter_half_formula",
                    )

                for c in members:
                    if c.name in {a.name, b.name}:
                        continue
                    ac, deps_ac, _ = self._computed_length_expr(a, c)
                    bc, deps_bc, _ = self._computed_length_expr(b, c)
                    if ac is None or bc is None:
                        continue
                    expr = sp.simplify(
                        sp.sqrt(length_expr_to_sympy(ac) ** 2 + length_expr_to_sympy(bc) ** 2) / 2
                    )
                    return expr, support + deps_ac + deps_bc, "diameter_right_triangle_formula"

        return None, [], "missing_diameter_relation"

    def _radius_expr(self, o: Point) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        st = self._find_radius_const(o)
        if st is not None:
            return st.args[1], [st], None
        for point in self._circle_member_points(o):
            expr, deps, reason = self._computed_length_expr(o, point)
            if expr is not None:
                return expr, deps, None
        expr, deps = self._radius_from_arc_metric(o)
        if expr is not None:
            return expr, deps, None
        expr, deps, _ = self._rectangle_circumradius_expr(o)
        if expr is not None:
            return expr, deps, None
        expr, deps, _ = self._diameter_radius_expr(o)
        if expr is not None:
            return expr, deps, None
        return None, [], "missing_radius"

    def _arc_statement_matches(
        self, st: Statement, o: Point, points: tuple[Point, ...]
    ) -> bool:
        st_points = st.args[:-1]
        if len(st_points) != len(points) + 1:
            return False
        if st_points[0].name != o.name:
            return False
        current = tuple(p.name for p in st_points[1:])
        target = tuple(p.name for p in points)
        if len(target) == 2:
            return set(current) == set(target)
        return current == target

    def _find_arc_measure_const(
        self, o: Point, points: tuple[Point, ...]
    ) -> Optional[Statement]:
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME == "arc_measure_const" and self._arc_statement_matches(st, o, points):
                return st
        return None

    def _find_arc_length_const(
        self, o: Point, points: tuple[Point, ...]
    ) -> Optional[Statement]:
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME == "arc_length_const" and self._arc_statement_matches(st, o, points):
                return st
        return None

    def _sympy_fraction(self, value: Any) -> Optional[Fraction]:
        if sp is None:
            return None
        try:
            value = sp.simplify(value)
            if not value.is_Rational:
                value = sp.nsimplify(value)
            if value.is_Rational:
                return Fraction(int(value.p), int(value.q))
        except Exception:
            return None
        return None

    def _arc_metric_measure_from_length(
        self, o: Point, points: tuple[Point, ...]
    ) -> tuple[Optional[Fraction], list[Statement]]:
        if sp is None:
            return None, []
        arc_length = self._find_arc_length_const(o, points)
        if arc_length is None:
            return None, []
        radius, radius_deps, _ = self._radius_expr(o)
        if radius is None:
            return None, []
        length_value = length_expr_to_sympy(arc_length.args[-1])
        radius_value = length_expr_to_sympy(radius)
        if radius_value == 0:
            return None, []
        frac = self._sympy_fraction(sp.simplify(length_value / (sp.pi * radius_value)))
        if frac is None:
            return None, []
        return frac, [arc_length] + radius_deps

    def _radius_from_arc_metric(self, o: Point) -> tuple[Optional[Any], list[Statement]]:
        if sp is None:
            return None, []
        for arc_length in self.proof_state.dep_graph.hyper_graph.keys():
            if arc_length.predicate.NAME != "arc_length_const":
                continue
            st_points = arc_length.args[:-1]
            if len(st_points) < 3 or st_points[0].name != o.name:
                continue
            points = tuple(st_points[1:])
            arc_measure = self._find_arc_measure_const(o, points)
            if arc_measure is None:
                continue
            measure = self._sympy_fraction(length_expr_to_sympy(arc_measure.args[-1]))
            if measure is None or measure == 0:
                continue
            length_value = length_expr_to_sympy(arc_length.args[-1])
            radius = sp.simplify(length_value / (sp.pi * sp.Rational(measure.numerator, measure.denominator)))
            return radius, [arc_length, arc_measure]
        return None, []

    def _solve_radius_compute(self, goal: Statement) -> NumericSolveResult:
        (o,) = goal.args
        debug = {
            "goal": goal.to_str(),
            "goal_type": "radius_compute",
            "center": o.name,
            "inserted_predicate": None,
            "solved": False,
        }
        debug["radius_feedback"] = self._build_radius_feedback(o)
        expr, deps, reason = self._radius_expr(o)
        if expr is None:
            debug["unsupported_reason"] = reason
            return NumericSolveResult(None, None, debug)
        value = sp.simplify(length_expr_to_sympy(expr)) if sp is not None else expr
        debug["answer"] = _length_token(value)
        return self._insert_exact_statement(
            goal=goal,
            method="radius_from_circle",
            tokens=("radius_const", o.name, _length_token(value)),
            dependencies=deps,
            debug=debug,
        )

    def _solve_circumference_compute(self, goal: Statement) -> NumericSolveResult:
        (o,) = goal.args
        debug = {
            "goal": goal.to_str(),
            "goal_type": "circumference_compute",
            "center": o.name,
            "inserted_predicate": None,
            "solved": False,
        }
        debug["circumference_feedback"] = self._build_circumference_feedback(o)
        if sp is None:
            debug["unsupported_reason"] = "sympy_not_available"
            return NumericSolveResult(None, None, debug)
        radius, deps, reason = self._radius_expr(o)
        if radius is None:
            debug["unsupported_reason"] = reason
            return NumericSolveResult(None, None, debug)
        value = sp.simplify(2 * sp.pi * length_expr_to_sympy(radius))
        debug["answer"] = _length_token(value)
        return self._insert_exact_statement(
            goal=goal,
            method="circumference_formula",
            tokens=("circumference_const", o.name, _length_token(value)),
            dependencies=deps,
            debug=debug,
        )

    def _arc_angle_fraction(
        self, o: Point, a: Point, b: Point
    ) -> tuple[Optional[Fraction], list[Statement], Optional[str]]:
        diameter_deps: list[Statement] = []
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME == "coll" and {p.name for p in st.args} == {a.name, o.name, b.name}:
                if _collinear_between(a, o, b):
                    diameter_deps.append(st)
                    break
        if diameter_deps:
            cong = self._find_cong(o, a, o, b)
            if cong is not None:
                return Fraction(1, 1), diameter_deps + [cong], "diameter_arc"
        angle_goal = Statement.from_tokens(("angle3_compute", a.name, o.name, b.name), self.proof_state.dep_graph)
        if angle_goal is None:
            return None, [], "angle_goal_parse_failed"
        angle_result = self._solve_angle3_compute(angle_goal)
        answer = angle_result.debug.get("answer")
        if answer:
            try:
                strict = angle_result.debug.get("strict_validation") is not False
                return (
                    str_to_fraction(str(answer)),
                    [angle_result.inserted_statement] if strict and angle_result.inserted_statement else [],
                    None if strict else "coordinate_model_only",
                )
            except Exception:
                pass
        if all(getattr(p, "num", None) is not None for p in (a, o, b)):
            ang = ordinary_angle(a.num, o.num, b.num)
            if ang is not None:
                return get_quotient(ang / pi), [], "coordinate_rationalized"
        return None, [], angle_result.debug.get("unsupported_reason") or "missing_arc_angle"

    def _all_graph_points(self) -> list[Point]:
        return list(self.proof_state.dep_graph.symbols_graph.nodes_of_type(Point))

    def _unique_deps(self, deps: list[Statement]) -> tuple[Statement, ...]:
        return tuple(dict.fromkeys(deps))

    def _line_names(self, a: Point, b: Point) -> frozenset[str]:
        return frozenset((a.name, b.name))

    def _same_line_pair(self, pair1: tuple[Point, Point], pair2: tuple[Point, Point]) -> bool:
        return self._line_names(*pair1) == self._line_names(*pair2)

    def _find_coll_fact(self, *points: Point) -> Statement | None:
        names = {p.name for p in points}
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME == "coll" and names <= {p.name for p in st.args}:
                return st
        return None

    def _line_has_graph_support(self, a: Point, b: Point) -> Statement | None:
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME == "coll" and {a.name, b.name} <= {p.name for p in st.args}:
                return st
        return None

    def _line_circle_member_count(
        self,
        a: Point,
        b: Point,
        circle_member_names: set[str],
        line_dep: Statement | None,
    ) -> int | None:
        if line_dep is not None and line_dep.predicate.NAME == "coll":
            return len({p.name for p in line_dep.args} & circle_member_names)
        if all(getattr(p, "num", None) is not None for p in (a, b)):
            count = 0
            for point in self._all_graph_points():
                if point.name not in circle_member_names:
                    continue
                if self._numeric_collinear(a, b, point):
                    count += 1
            return count
        return None

    def _line_has_visible_support(self, a: Point, b: Point) -> bool:
        dep_graph = self.proof_state.dep_graph
        if not getattr(dep_graph, "use_visual_segments", True):
            return False
        if not getattr(dep_graph, "visible_segments", set()):
            return False
        return dep_graph.has_visible_segment(a, b)

    def _find_perp_fact(self, a: Point, b: Point, c: Point, d: Point) -> Statement | None:
        left = self._line_names(a, b)
        right = self._line_names(c, d)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "perp":
                continue
            x, y, z, w = st.args
            st_left = self._line_names(x, y)
            st_right = self._line_names(z, w)
            if (st_left == left and st_right == right) or (
                st_left == right and st_right == left
            ):
                return st
        return None

    def _line_equivalence_deps(
        self, target_a: Point, target_b: Point, line_a: Point, line_b: Point
    ) -> list[Statement] | None:
        if self._line_names(target_a, target_b) == self._line_names(line_a, line_b):
            return []
        deps: list[Statement] = []
        for point in (line_a, line_b):
            if point.name in {target_a.name, target_b.name}:
                continue
            dep = self._find_coll_fact(target_a, target_b, point)
            if dep is not None:
                deps.append(dep)
                continue
            if not self._numeric_collinear(target_a, target_b, point):
                return None
        return deps

    def _find_perp_between_lines(
        self, a: Point, b: Point, c: Point, d: Point
    ) -> list[Statement] | None:
        direct = self._find_perp_fact(a, b, c, d)
        if direct is not None:
            return [direct]
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "perp":
                continue
            x, y, z, w = st.args
            left_deps = self._line_equivalence_deps(a, b, x, y)
            right_deps = self._line_equivalence_deps(c, d, z, w)
            if left_deps is not None and right_deps is not None:
                return self._unique_deps([st] + left_deps + right_deps)
            left_deps = self._line_equivalence_deps(a, b, z, w)
            right_deps = self._line_equivalence_deps(c, d, x, y)
            if left_deps is not None and right_deps is not None:
                return self._unique_deps([st] + left_deps + right_deps)
        if self._numeric_perpendicular(a, b, c, d):
            return []
        return None

    def _numeric_collinear(self, a: Point, b: Point, c: Point, tol: float = 2e-2) -> bool:
        if any(getattr(p, "num", None) is None for p in (a, b, c)):
            return False
        try:
            ab = b.num - a.num
            ac = c.num - a.num
            denom = max((ab.dot(ab) * ac.dot(ac)) ** 0.5, 1e-8)
            return abs(ab.x * ac.y - ab.y * ac.x) / denom <= tol
        except Exception:
            return False

    def _numeric_perpendicular(
        self, a: Point, b: Point, c: Point, d: Point, tol: float = 3e-2
    ) -> bool:
        if any(getattr(p, "num", None) is None for p in (a, b, c, d)):
            return False
        try:
            u = a.num - b.num
            v = c.num - d.num
            denom = max((u.dot(u) * v.dot(v)) ** 0.5, 1e-8)
            return abs(u.dot(v)) / denom <= tol
        except Exception:
            return False

    def _numeric_point_between(self, a: Point, m: Point, b: Point) -> bool:
        if any(getattr(p, "num", None) is None for p in (a, m, b)):
            return False
        if not self._numeric_collinear(a, m, b):
            return False
        return _collinear_between(a, m, b)

    def _circle_member_dependencies(self, o: Point) -> dict[str, list[Statement]]:
        members: dict[str, list[Statement]] = defaultdict(list)
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "circle" or not st.args:
                continue
            center = st.args[0]
            if center.name != o.name:
                continue
            for point in st.args[1:]:
                members[point.name].append(st)
        return members

    def _find_tangent_candidates(
        self, o: Point, tangent_point: Point | None = None, line_point: Point | None = None
    ) -> list[TangentCandidate]:
        out: list[TangentCandidate] = []
        seen: set[tuple[str, str, str]] = set()

        def add(candidate: TangentCandidate) -> None:
            key = (
                candidate.center.name,
                candidate.tangent_point.name,
                candidate.line_point.name,
            )
            if key in seen:
                return
            seen.add(key)
            out.append(candidate)

        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "tangent":
                continue
            so, stp, spoint = st.args
            if so.name != o.name:
                continue
            if tangent_point is not None and stp.name != tangent_point.name:
                continue
            if line_point is not None and spoint.name != line_point.name:
                continue
            add(TangentCandidate(so, stp, spoint, (st,), "explicit_tangent"))

        circle_members = self._circle_member_dependencies(o)
        if not circle_members:
            return out
        circle_member_names = set(circle_members)
        all_points = self._all_graph_points()
        for t_name, circle_deps in circle_members.items():
            t = circle_deps[0].dep_graph.symbols_graph.name2node.get(t_name)
            if not isinstance(t, Point):
                continue
            if tangent_point is not None and t.name != tangent_point.name:
                continue
            for p in all_points:
                if p.name in {o.name, t.name}:
                    continue
                if line_point is not None and p.name != line_point.name:
                    continue
                line_dep = self._line_has_graph_support(t, p)
                visible = self._line_has_visible_support(t, p)
                if line_dep is None and not visible:
                    continue
                if self._find_coll_fact(o, t, p) is not None or self._numeric_collinear(o, t, p):
                    continue
                perp_dep = self._find_perp_fact(o, t, t, p)
                line_circle_count = self._line_circle_member_count(
                    t, p, circle_member_names, line_dep
                )
                single_circle_touch = line_circle_count == 1
                if (
                    perp_dep is None
                    and not self._numeric_perpendicular(o, t, t, p)
                    and not single_circle_touch
                ):
                    continue
                deps = list(circle_deps)
                if line_dep is not None:
                    deps.append(line_dep)
                if perp_dep is not None:
                    deps.append(perp_dep)
                    source = "derived_tangent_from_perp"
                elif single_circle_touch:
                    source = "derived_tangent_from_single_circle_touch"
                else:
                    source = "derived_tangent_from_visible_coordinates"
                add(TangentCandidate(o, t, p, self._unique_deps(deps), source))
        return out

    def _find_secant_candidates(
        self, o: Point, external: Point | None = None
    ) -> list[SecantCandidate]:
        out: list[SecantCandidate] = []
        seen: set[tuple[str, str, str, str]] = set()

        def add(candidate: SecantCandidate) -> None:
            a_name, b_name = sorted(
                (candidate.a.name, candidate.b.name), key=lambda name: (name.lower(), name)
            )
            key = (candidate.center.name, a_name, b_name, candidate.external.name)
            if key in seen:
                return
            seen.add(key)
            out.append(candidate)

        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "secant":
                continue
            so, a, b, p = st.args
            if so.name != o.name:
                continue
            if external is not None and p.name != external.name:
                continue
            add(SecantCandidate(so, a, b, p, (st,), "explicit_secant"))

        circle_members = self._circle_member_dependencies(o)
        if len(circle_members) < 2:
            return out
        points_by_name = {
            point.name: point for point in self.proof_state.dep_graph.symbols_graph.nodes_of_type(Point)
        }
        member_points = [
            points_by_name[name]
            for name in circle_members
            if name in points_by_name and name != o.name
        ]
        all_points = self._all_graph_points()
        for a, b in combinations(member_points, 2):
            for p in all_points:
                if p.name in {o.name, a.name, b.name}:
                    continue
                if p.name in circle_members:
                    continue
                if external is not None and p.name != external.name:
                    continue
                coll_dep = self._find_coll_fact(p, a, b)
                visible_line = self._line_has_visible_support(p, a) and self._line_has_visible_support(p, b)
                if coll_dep is None and not visible_line and not self._numeric_collinear(p, a, b):
                    continue
                if self._numeric_point_between(a, p, b):
                    continue
                deps = list(circle_members[a.name]) + list(circle_members[b.name])
                if coll_dep is not None:
                    deps.append(coll_dep)
                    source = "derived_secant_from_coll"
                elif visible_line:
                    source = "derived_secant_from_visible_line"
                else:
                    source = "derived_secant_from_coordinates"
                add(SecantCandidate(o, a, b, p, self._unique_deps(deps), source))
        return out

    def _angle_fraction_at(
        self, a: Point, vertex: Point, c: Point
    ) -> tuple[Optional[Fraction], list[Statement], Optional[str]]:
        angle_goal = Statement.from_tokens(
            ("angle3_compute", a.name, vertex.name, c.name),
            self.proof_state.dep_graph,
        )
        if angle_goal is None:
            return None, [], "angle_goal_parse_failed"
        result = self._solve_angle3_compute(angle_goal)
        answer = result.debug.get("answer")
        if not answer:
            return None, [], result.debug.get("unsupported_reason") or "missing_angle"
        if result.debug.get("strict_validation") is False:
            return None, [], "coordinate_model_only"
        try:
            return str_to_fraction(str(answer)), [result.inserted_statement] if result.inserted_statement else [], None
        except Exception:
            return None, [], "angle_value_parse_failed"

    def _near_far_on_secant(self, secant: SecantCandidate) -> tuple[Point, Point, Point] | None:
        a, b, p = secant.a, secant.b, secant.external
        if any(getattr(x, "num", None) is None for x in (a, b, p)):
            return None
        try:
            da = p.num.distance(a.num)
            db = p.num.distance(b.num)
        except Exception:
            return None
        return (a, b, p) if da <= db else (b, a, p)

    def _arc_measure_from_tangent_chord(
        self, o: Point, points: tuple[Point, ...]
    ) -> tuple[Optional[Fraction], list[Statement], Optional[str]]:
        if len(points) != 3:
            return None, [], None
        start, through, _end = points
        for tangent in self._find_tangent_candidates(o, tangent_point=start):
            tangent_point = tangent.tangent_point
            line_point = tangent.line_point
            if through.name == line_point.name:
                continue
            angle, angle_deps, reason = self._angle_fraction_at(line_point, tangent_point, through)
            if angle is None:
                angle, angle_deps, reason = self._angle_fraction_at(through, tangent_point, line_point)
            if angle is None:
                continue
            deps = list(tangent.dependencies) + angle_deps
            return 2 * angle, deps, "tangent_chord_arc"
        return None, [], None

    def _arc_measure_from_tangent_secant(
        self, o: Point, points: tuple[Point, ...]
    ) -> tuple[Optional[Fraction], list[Statement], Optional[str]]:
        if len(points) not in {2, 3}:
            return None, [], None
        target_names = {p.name for p in points}
        for tangent in self._find_tangent_candidates(o):
            tangent_point = tangent.tangent_point
            external = tangent.line_point
            for secant in self._find_secant_candidates(o, external=external):
                order = self._near_far_on_secant(secant)
                if order is None:
                    continue
                near, far, p = order
                if {far.name, tangent_point.name} != {points[0].name, points[-1].name}:
                    continue
                angle, angle_deps, _ = self._angle_fraction_at(near, p, tangent_point)
                if angle is None:
                    angle, angle_deps, _ = self._angle_fraction_at(tangent_point, p, near)
                if angle is None:
                    continue
                near_arc = self._find_arc_measure_const(o, (near, tangent_point))
                if near_arc is None:
                    continue
                near_value = near_arc.args[-1]
                far_value = Fraction(near_value.numerator, near_value.denominator) + 2 * angle
                if len(points) == 3 and points[1].name == near.name:
                    far_value = Fraction(2, 1) - far_value
                deps = (
                    list(tangent.dependencies)
                    + list(secant.dependencies)
                    + [near_arc]
                    + angle_deps
                )
                return far_value, deps, "tangent_secant_arc"
        return None, [], None

    def _arc_measure_from_arc_addition(
        self, o: Point, points: tuple[Point, ...]
    ) -> tuple[Optional[Fraction], list[Statement], Optional[str]]:
        if len(points) != 3:
            return None, [], None
        a, middle, b = points
        left = self._find_arc_measure_const(o, (a, middle))
        right = self._find_arc_measure_const(o, (middle, b))
        if left is not None and right is not None:
            left_value = left.args[-1]
            right_value = right.args[-1]
            value = Fraction(left_value.numerator, left_value.denominator) + Fraction(
                right_value.numerator, right_value.denominator
            )
            return value, [left, right], "three_point_arc_addition"
        return None, [], None

    def _perpendicular_radius_bisects_arc_deps(
        self, o: Point, a: Point, middle: Point, b: Point
    ) -> list[Statement] | None:
        circle_members = self._circle_member_dependencies(o)
        if not {a.name, middle.name, b.name} <= set(circle_members):
            return None
        if len({o.name, a.name, middle.name, b.name}) < 4:
            return None
        perp_deps = self._find_perp_between_lines(o, middle, a, b)
        if perp_deps is None:
            return None
        deps: list[Statement] = []
        deps.extend(circle_members[a.name])
        deps.extend(circle_members[middle.name])
        deps.extend(circle_members[b.name])
        deps.extend(perp_deps)
        return list(self._unique_deps(deps))

    def _arc_measure_from_perpendicular_radius_bisector(
        self, o: Point, points: tuple[Point, ...]
    ) -> tuple[Optional[Fraction], list[Statement], Optional[str]]:
        if len(points) != 2:
            return None, [], None
        a, middle = points
        circle_members = self._circle_member_dependencies(o)
        for b_name in sorted(circle_members, key=_name_key):
            if b_name in {o.name, a.name, middle.name}:
                continue
            b = circle_members[b_name][0].dep_graph.symbols_graph.name2node.get(b_name)
            if not isinstance(b, Point):
                continue
            bisect_deps = self._perpendicular_radius_bisects_arc_deps(o, a, middle, b)
            if bisect_deps is None:
                continue
            for arc_points in ((a, middle, b), (b, middle, a)):
                direct_three = self._find_arc_measure_const(o, arc_points)
                if direct_three is not None:
                    value = direct_three.args[-1]
                    return (
                        Fraction(value.numerator, value.denominator) / 2,
                        [direct_three] + bisect_deps,
                        "perpendicular_radius_bisects_arc",
                    )
            direct_two = self._find_arc_measure_const(o, (a, b))
            if direct_two is not None:
                value = direct_two.args[-1]
                return (
                    Fraction(value.numerator, value.denominator) / 2,
                    [direct_two] + bisect_deps,
                    "perpendicular_radius_bisects_arc",
                )
        return None, [], None

    def _arc_measure_symbolic_fraction(
        self, o: Point, points: tuple[Point, ...]
    ) -> tuple[Optional[Fraction], list[Statement], Optional[str]]:
        direct = self._find_arc_measure_const(o, points)
        if direct is not None:
            value = direct.args[-1]
            return Fraction(value.numerator, value.denominator), [direct], "direct_arc_measure_const"
        metric_frac, metric_deps = self._arc_metric_measure_from_length(o, points)
        if metric_frac is not None:
            return metric_frac, metric_deps, "arc_length_radius_formula"
        frac, deps, reason = self._arc_measure_from_arc_addition(o, points)
        if frac is not None:
            return frac, deps, reason
        frac, deps, reason = self._arc_measure_from_perpendicular_radius_bisector(o, points)
        if frac is not None:
            return frac, deps, reason
        frac, deps, reason = self._arc_measure_from_tangent_secant(o, points)
        if frac is not None:
            return frac, deps, reason
        frac, deps, reason = self._arc_measure_from_tangent_chord(o, points)
        if frac is not None:
            return frac, deps, reason
        return None, [], None

    def _solve_arc_measure_compute(self, goal: Statement) -> NumericSolveResult:
        o, a, *middle_or_b = goal.args
        middle = middle_or_b[0] if len(middle_or_b) == 2 else None
        b = middle_or_b[-1]
        arc_points = tuple(goal.args[1:])
        debug = {
            "goal": goal.to_str(),
            "goal_type": "arc_measure_compute",
            "center": o.name,
            "points": [p.name for p in goal.args[1:]],
            "inserted_predicate": None,
            "solved": False,
        }
        frac, deps, reason = self._arc_measure_symbolic_fraction(o, arc_points)
        strict = True
        if frac is None:
            frac, deps, reason = self._arc_angle_fraction(o, a, b)
            strict = reason != "coordinate_model_only"
        if frac is None:
            debug["unsupported_reason"] = reason or "missing_arc_measure"
            debug["arc_measure_feedback"] = self._build_arc_measure_feedback(
                o,
                arc_points,
                unsupported_reason=debug["unsupported_reason"],
            )
            debug["suggested_next_goals"] = [
                f"angle3_compute {a.name} {o.name} {b.name}",
                f"arc_measure_const {o.name} {a.name} {b.name} <pi_fraction>",
                f"tangent {o.name} <tangent_point> <line_point>",
                f"secant {o.name} <near_point> <far_point> <external_point>",
            ]
            return NumericSolveResult(None, None, debug)
        if middle is not None and reason not in {
            "direct_arc_measure_const",
            "arc_length_radius_formula",
            "three_point_arc_addition",
            "perpendicular_radius_bisects_arc",
            "tangent_chord_arc",
            "tangent_secant_arc",
        }:
            contains = self._minor_arc_contains(o, a, middle, b)
            if contains is None:
                debug["unsupported_reason"] = "missing_arc_order"
                debug["arc_measure_feedback"] = self._build_arc_measure_feedback(
                    o,
                    arc_points,
                    unsupported_reason="missing_arc_order",
                )
                debug["suggested_next_goals"] = [
                    f"arc_measure_const {o.name} {a.name} {middle.name} {b.name} <pi_fraction>",
                    "Provide a point/order condition that identifies the requested major or minor arc.",
                ]
                return NumericSolveResult(None, None, debug)
            if not contains:
                frac = Fraction(2, 1) - frac
            debug["arc_branch"] = "minor_through_middle" if contains else "major_through_middle"
        debug["answer"] = _frac_token(frac)
        no_writeback_reasons = {
            "three_point_arc_addition",
            "perpendicular_radius_bisects_arc",
            "tangent_chord_arc",
            "tangent_secant_arc",
        }
        if middle is not None:
            self._mark_strict(debug, strict, None if strict else "coordinate_model_only")
            if not strict:
                debug["arc_measure_feedback"] = self._build_arc_measure_feedback(
                    o,
                    arc_points,
                    unsupported_reason="coordinate_model_only",
                )
            debug["method"] = reason or "central_angle"
            debug["candidate_predicate"] = " ".join(
                ("arc_measure_const",) + tuple(p.name for p in goal.args) + (_frac_token(frac),)
            )
            debug["solved"] = True
            return NumericSolveResult(None, None, debug)
        if reason in no_writeback_reasons:
            self._mark_strict(debug, True)
            debug["method"] = reason or "central_angle"
            debug["candidate_predicate"] = " ".join(
                ("arc_measure_const",) + tuple(p.name for p in goal.args) + (_frac_token(frac),)
            )
            debug["inserted_predicate"] = None
            debug["reference_only"] = True
            debug["writeback_enabled"] = False
            debug["writeback_blocked_reason"] = "symbolic_arc_relation_may_not_match_coordinate_branch"
            debug["solved"] = True
            return NumericSolveResult(None, None, debug)
        if strict:
            return self._insert_exact_statement(
                goal=goal,
                method=reason or "central_angle",
                tokens=("arc_measure_const",) + tuple(p.name for p in goal.args) + (_frac_token(frac),),
                dependencies=deps,
                debug=debug,
            )
        self._mark_strict(debug, False, "coordinate_model_only")
        debug["arc_measure_feedback"] = self._build_arc_measure_feedback(
            o,
            arc_points,
            unsupported_reason="coordinate_model_only",
        )
        return self._insert_statement(
            goal=goal,
            method=reason or "central_angle",
            tokens=("arc_measure_const",) + tuple(p.name for p in goal.args) + (_frac_token(frac),),
            dependencies=deps,
            debug=debug,
        )

    def _solve_arc_length_compute(self, goal: Statement) -> NumericSolveResult:
        o, a, *middle_or_b = goal.args
        middle = middle_or_b[0] if len(middle_or_b) == 2 else None
        b = middle_or_b[-1]
        arc_points = tuple(goal.args[1:])
        debug = {
            "goal": goal.to_str(),
            "goal_type": "arc_length_compute",
            "center": o.name,
            "points": [p.name for p in goal.args[1:]],
            "inserted_predicate": None,
            "solved": False,
        }
        if sp is None:
            debug["unsupported_reason"] = "sympy_not_available"
            return NumericSolveResult(None, None, debug)
        direct = self._find_arc_length_const(o, tuple(goal.args[1:]))
        if direct is not None:
            value = length_expr_to_sympy(direct.args[-1])
            debug["answer"] = _length_token(value)
            debug["method"] = "direct_arc_length_const"
            self._mark_strict(debug, True)
            debug["solved"] = True
            return NumericSolveResult(direct, self._statement_dep(direct), debug)
        radius, radius_deps, radius_reason = self._radius_expr(o)
        if radius is None:
            debug["unsupported_reason"] = "missing_arc_radius"
            debug["arc_length_feedback"] = self._build_arc_length_feedback(
                o,
                arc_points,
                unsupported_reason="missing_arc_radius",
            )
            debug["subgoals"] = [
                {
                    "goal": f"radius_compute {o.name}",
                    "status": "failed",
                    "reason": radius_reason or "missing_radius",
                }
            ]
            debug["suggested_next_goals"] = [
                f"radius_compute {o.name}",
                f"lcompute {o.name} <point_on_circle_{o.name}>",
                f"radius_const {o.name} <length>",
            ]
            return NumericSolveResult(None, None, debug)
        frac, angle_deps, angle_reason = self._arc_measure_symbolic_fraction(o, tuple(goal.args[1:]))
        strict = True
        if frac is None:
            frac, angle_deps, angle_reason = self._arc_angle_fraction(o, a, b)
            strict = angle_reason != "coordinate_model_only"
        if frac is None:
            debug["unsupported_reason"] = "missing_arc_measure"
            debug["arc_length_feedback"] = self._build_arc_length_feedback(
                o,
                arc_points,
                unsupported_reason="missing_arc_measure",
            )
            debug["subgoals"] = [
                {"goal": f"radius_compute {o.name}", "status": "solved"},
                {
                    "goal": " ".join(("arc_measure_compute",) + tuple(p.name for p in goal.args)),
                    "status": "failed",
                    "reason": angle_reason or "missing_arc_measure",
                },
            ]
            debug["suggested_next_goals"] = [
                f"angle3_compute {a.name} {o.name} {b.name}",
                f"arc_measure_const {o.name} {' '.join(p.name for p in goal.args[1:])} <pi_fraction>",
                f"tangent {o.name} <tangent_point> <line_point>",
                f"secant {o.name} <near_point> <far_point> <external_point>",
            ]
            return NumericSolveResult(None, None, debug)
        if middle is not None and angle_reason not in {
            "direct_arc_measure_const",
            "arc_length_radius_formula",
            "three_point_arc_addition",
            "perpendicular_radius_bisects_arc",
            "tangent_chord_arc",
            "tangent_secant_arc",
        }:
            contains = self._minor_arc_contains(o, a, middle, b)
            if contains is None:
                debug["unsupported_reason"] = "missing_arc_order"
                debug["arc_length_feedback"] = self._build_arc_length_feedback(
                    o,
                    arc_points,
                    unsupported_reason="missing_arc_order",
                )
                debug["suggested_next_goals"] = [
                    f"arc_measure_const {o.name} {a.name} {middle.name} {b.name} <pi_fraction>",
                    "Provide a point/order condition that identifies the requested major or minor arc.",
                ]
                return NumericSolveResult(None, None, debug)
            if not contains:
                frac = Fraction(2, 1) - frac
            debug["arc_branch"] = "minor_through_middle" if contains else "major_through_middle"
        value = sp.simplify(length_expr_to_sympy(radius) * sp.pi * sp.Rational(frac.numerator, frac.denominator))
        debug["answer"] = _length_token(value)
        no_writeback_reasons = {
            "three_point_arc_addition",
            "perpendicular_radius_bisects_arc",
            "tangent_chord_arc",
            "tangent_secant_arc",
        }
        if middle is not None:
            self._mark_strict(debug, strict, None if strict else "coordinate_model_only")
            if not strict:
                debug["arc_length_feedback"] = self._build_arc_length_feedback(
                    o,
                    arc_points,
                    unsupported_reason="coordinate_model_only",
                )
            debug["method"] = "arc_length_formula"
            debug["candidate_predicate"] = " ".join(
                ("arc_length_const",) + tuple(p.name for p in goal.args) + (_length_token(value),)
            )
            debug["solved"] = True
            return NumericSolveResult(None, None, debug)
        if angle_reason in no_writeback_reasons:
            self._mark_strict(debug, True)
            debug["method"] = "arc_length_formula"
            debug["candidate_predicate"] = " ".join(
                ("arc_length_const",) + tuple(p.name for p in goal.args) + (_length_token(value),)
            )
            debug["inserted_predicate"] = None
            debug["reference_only"] = True
            debug["writeback_enabled"] = False
            debug["writeback_blocked_reason"] = "symbolic_arc_relation_may_not_match_coordinate_branch"
            debug["solved"] = True
            return NumericSolveResult(None, None, debug)
        if strict:
            return self._insert_exact_statement(
                goal=goal,
                method="arc_length_formula",
                tokens=("arc_length_const",) + tuple(p.name for p in goal.args) + (_length_token(value),),
                dependencies=radius_deps + angle_deps,
                debug=debug,
            )
        self._mark_strict(debug, False, "coordinate_model_only")
        debug["arc_length_feedback"] = self._build_arc_length_feedback(
            o,
            arc_points,
            unsupported_reason="coordinate_model_only",
        )
        return self._insert_statement(
            goal=goal,
            method="arc_length_formula",
            tokens=("arc_length_const",) + tuple(p.name for p in goal.args) + (_length_token(value),),
            dependencies=radius_deps + angle_deps,
            debug=debug,
        )

    def _minor_arc_contains(self, o: Point, a: Point, m: Point, b: Point) -> bool | None:
        if any(getattr(p, "num", None) is None for p in (o, a, m, b)):
            return None
        try:
            tau = 2 * float(pi)
            ta = float((a.num - o.num).angle()) % tau
            tm = float((m.num - o.num).angle()) % tau
            tb = float((b.num - o.num).angle()) % tau
        except Exception:
            return None

        def ccw_delta(start: float, end: float) -> float:
            return (end - start) % tau

        ab = ccw_delta(ta, tb)
        eps = 1e-7
        if ab <= float(pi):
            return ccw_delta(ta, tm) <= ab + eps
        return ccw_delta(tb, tm) <= (tau - ab) + eps

    def _right_triangle_trig_expr(
        self, trig_name: str, a: Point, b: Point, c: Point
    ) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        vertices = (a, b, c)
        right_vertex: Point | None = None
        right_dep: Statement | None = None
        for candidate in vertices:
            others = [p for p in vertices if p.name != candidate.name]
            dep = self._find_line_relation("perp", candidate, others[0], candidate, others[1])
            if dep is not None:
                right_vertex = candidate
                right_dep = dep
                break
        if right_vertex is None or right_dep is None:
            return None, [], "missing_right_angle_for_trig_triangle"

        if b.name == right_vertex.name:
            if trig_name == "sin_compute":
                return sp.Integer(1), [right_dep], None
            if trig_name == "cos_compute":
                return sp.Integer(0), [right_dep], None
            return None, [right_dep], "tan_of_right_angle_undefined"

        hyp_points = [p for p in vertices if p.name != right_vertex.name]
        opposite_points = [p for p in vertices if p.name != b.name]
        adjacent_other = right_vertex

        hyp, hyp_deps, hyp_reason = self._computed_length_expr(hyp_points[0], hyp_points[1])
        if hyp is None:
            return None, [right_dep], hyp_reason or "missing_hypotenuse"

        opposite, opp_deps, opp_reason = self._computed_length_expr(opposite_points[0], opposite_points[1])
        adjacent, adj_deps, adj_reason = self._computed_length_expr(b, adjacent_other)

        if trig_name == "sin_compute":
            if opposite is None:
                return None, [right_dep] + hyp_deps, opp_reason or "missing_opposite_side"
            return (
                sp.simplify(length_expr_to_sympy(opposite) / length_expr_to_sympy(hyp)),
                [right_dep] + opp_deps + hyp_deps,
                None,
            )
        if trig_name == "cos_compute":
            if adjacent is None:
                return None, [right_dep] + hyp_deps, adj_reason or "missing_adjacent_side"
            return (
                sp.simplify(length_expr_to_sympy(adjacent) / length_expr_to_sympy(hyp)),
                [right_dep] + adj_deps + hyp_deps,
                None,
            )
        if adjacent is None:
            return None, [right_dep], adj_reason or "missing_adjacent_side"
        if opposite is None:
            return None, [right_dep], opp_reason or "missing_opposite_side"
        return (
            sp.simplify(length_expr_to_sympy(opposite) / length_expr_to_sympy(adjacent)),
            [right_dep] + opp_deps + adj_deps,
            None,
        )

    def _trig_expr_from_angle(self, trig_name: str, a: Point, b: Point, c: Point) -> tuple[Optional[Any], list[Statement], Optional[str]]:
        if sp is None:
            return None, [], "sympy_not_available"
        angle_goal = Statement.from_tokens(("angle3_compute", a.name, b.name, c.name), self.proof_state.dep_graph)
        if angle_goal is None:
            return None, [], "angle_goal_parse_failed"
        angle_result = self._solve_angle3_compute(angle_goal)
        answer = angle_result.debug.get("answer")
        if not answer:
            return None, [], angle_result.debug.get("unsupported_reason") or "missing_angle"
        angle_ratio = _angle_expr_from_answer_token(answer)
        if angle_ratio is None:
            return None, [], "angle_not_fraction"
        angle = sp.pi * length_expr_to_sympy(angle_ratio)
        if trig_name == "cos_compute":
            expr = sp.cos(angle)
        elif trig_name == "sin_compute":
            expr = sp.sin(angle)
        else:
            expr = sp.tan(angle)
        if expr in (sp.zoo, sp.oo, -sp.oo):
            return None, [], "trig_undefined"
        deps = [angle_result.inserted_statement] if angle_result.inserted_statement else []
        if angle_result.debug.get("strict_validation") is False:
            return (
                sp.simplify(expr),
                deps,
                str(angle_result.debug.get("strict_validation_reason") or "coordinate_model_only"),
            )
        return sp.simplify(expr), deps, None

    def _trig_target_text(
        self,
        trig_name: str,
        *,
        a: Point | None = None,
        b: Point | None = None,
        c: Point | None = None,
        vertex: Point | None = None,
    ) -> str:
        func = trig_name.split("_", 1)[0]
        if vertex is not None:
            return f"{func}({vertex.name.upper()})"
        if a is None or b is None or c is None:
            return func
        return f"{func}{_angle_target_label(a, b, c)}"

    def _segment_text(self, a: Point, b: Point) -> str:
        return f"{a.name}{b.name}".upper()

    def _has_known_length_for_feedback(self, a: Point, b: Point) -> bool:
        expr, _, _ = self._direct_length_expr(a, b)
        if expr is not None:
            return True
        return self._find_lconst(a, b) is not None

    def _find_direct_trig_const(
        self,
        trig_name: str,
        a: Point,
        b: Point,
        c: Point,
    ) -> tuple[Statement | None, Any | None]:
        target_pred = {
            "sin_compute": "sinconst",
            "cos_compute": "cosconst",
            "tan_compute": "tanconst",
        }[trig_name]
        for st in self.proof_state.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != target_pred:
                continue
            x, v, y, val = st.args
            if v.name != b.name:
                continue
            if x.name == a.name and y.name == c.name:
                return st, val
            if x.name == c.name and y.name == a.name:
                return st, val
        return None, None

    def _collect_known_length_values(
        self,
        dep_graph,
        *,
        equations: list[Any] | None = None,
    ) -> dict[Any, Any]:
        if sp is None:
            return {}
        known: dict[Any, Any] = dict(dep_graph.ar.length_system.export_known_values())
        candidate_symbols = set(known)
        if equations:
            for eq in equations:
                candidate_symbols.update(
                    sym
                    for sym in getattr(eq, "free_symbols", set())
                    if getattr(sym, "name", "").startswith("LEN__")
                )
        for sym in sorted(candidate_symbols, key=lambda item: item.name):
            if sym in known:
                continue
            try:
                result = dep_graph.ar.length_system.solve_expr(
                    sym,
                    include_support=self._want_premise_support(),
                )
            except Exception:
                continue
            if result.value is None:
                continue
            value = sp.simplify(result.value)
            if self._is_positive_real_expr(value):
                known[sym] = value
        return known

    def _export_known_length_constants(self, dep_graph) -> dict[Any, Any]:
        if sp is None:
            return {}
        return dict(dep_graph.ar.length_system.export_known_values())

    def _export_feedback_length_constants(self, dep_graph) -> dict[Any, Any]:
        if sp is None:
            return {}
        return dict(dep_graph.ar.length_system.export_feedback_known_values())

    def _export_known_angle_constants(self, dep_graph) -> dict[Any, Any]:
        if sp is None:
            return {}
        return dict(dep_graph.ar.angle3_system.export_known_values())

    def _export_feedback_angle_constants(self, dep_graph) -> dict[Any, Any]:
        if sp is None:
            return {}
        return dict(dep_graph.ar.angle3_system.export_feedback_known_values())

    def _export_known_area_constants(self, dep_graph) -> dict[Any, Any]:
        if sp is None:
            return {}
        return dict(dep_graph.ar.area3_system.export_known_values())

    def _export_feedback_area_constants(self, dep_graph) -> dict[Any, Any]:
        if sp is None:
            return {}
        return dict(dep_graph.ar.area3_system.export_feedback_known_values())

    def _export_known_ratio_constants(self, dep_graph) -> dict[Any, Any]:
        if sp is None:
            return {}
        return dict(dep_graph.ar.ratio_system.export_known_values())

    def _export_feedback_ratio_constants(self, dep_graph) -> dict[Any, Any]:
        if sp is None:
            return {}
        return dict(dep_graph.ar.ratio_system.export_feedback_known_values())

    def _collect_feedback_known_system_values(
        self,
        dep_graph,
        *,
        equations: list[Any] | None = None,
        include_ratio: bool = False,
        simplify_values: bool = True,
    ) -> dict[Any, Any]:
        if sp is None:
            return {}
        relevant_symbols: set[Any] | None = None
        if equations:
            relevant_symbols = set()
            for eq in equations:
                relevant_symbols.update(getattr(eq, "free_symbols", set()))
        if not relevant_symbols:
            return {}
        names = {getattr(sym, "name", "") for sym in relevant_symbols}
        sources = []
        if any(name.startswith("LEN__") for name in names):
            sources.append(self._export_feedback_length_constants(dep_graph))
        if any(name.startswith(("ANG3__", "ANGLE3__")) for name in names):
            sources.append(self._export_feedback_angle_constants(dep_graph))
        if any(name.startswith("AREA3__") for name in names):
            sources.append(self._export_feedback_area_constants(dep_graph))
        if include_ratio and any(
            name.startswith(("Q_", "RATIO_TARGET_")) for name in names
        ):
            sources.append(self._export_feedback_ratio_constants(dep_graph))
        known: dict[Any, Any] = {}
        for source in sources:
            for sym, value in source.items():
                if relevant_symbols is not None and sym not in relevant_symbols:
                    continue
                if simplify_values:
                    try:
                        value = sp.simplify(value)
                    except Exception:
                        continue
                if getattr(value, "free_symbols", set()):
                    continue
                known[sym] = value
        return known

    def _build_feedback_constant_substitutions(
        self,
        *,
        known_values: dict[Any, Any],
        target_var: Any,
        equation_formatter,
        simplify_values: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[Any, Any]]:
        substitutions: list[dict[str, Any]] = []
        resolved: dict[Any, Any] = {}
        if sp is None:
            return substitutions, resolved
        for lhs in sorted(known_values, key=lambda sym: getattr(sym, "name", str(sym))):
            if lhs == target_var:
                continue
            rhs = known_values[lhs]
            if simplify_values:
                try:
                    rhs = sp.simplify(rhs)
                except Exception:
                    continue
            if getattr(rhs, "free_symbols", set()):
                continue
            substitutions.append(
                {
                    "lhs": lhs,
                    "rhs": rhs,
                    "equation": equation_formatter(lhs, rhs),
                }
            )
            resolved[lhs] = rhs
        return substitutions, resolved

    def _merge_feedback_substitution_rows(
        self,
        base_rows: list[dict[str, Any]],
        extra_rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if sp is None:
            return list(base_rows) + list(extra_rows)
        merged: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for row in list(base_rows) + list(extra_rows):
            lhs = row.get("lhs")
            rhs = row.get("rhs")
            if lhs is None or rhs is None:
                continue
            key = (getattr(lhs, "name", str(lhs)), sp.srepr(_feedback_normalize_expr(rhs)))
            if key in seen:
                continue
            seen.add(key)
            merged.append(row)
        return merged

    def _parse_triangle_area_formula_symbol(
        self, symbol: Any
    ) -> tuple[str, str, str] | None:
        name = getattr(symbol, "name", "")
        if not name.startswith("AREA__triangle__"):
            return None
        parts = name.split("__")
        if len(parts) != 5 or parts[1] != "triangle":
            return None
        return (parts[2], parts[3], parts[4])

    def _parse_trig_formula_symbol(
        self, symbol: Any
    ) -> tuple[str, tuple[str, str, str]] | None:
        name = getattr(symbol, "name", "")
        parts = name.split("__")
        if len(parts) != 4:
            return None
        prefix = parts[0]
        kind = {
            "SIN": "sin",
            "COS": "cos",
            "TAN": "tan",
        }.get(prefix)
        if kind is None:
            return None
        return kind, (parts[1], parts[2], parts[3])

    def _parse_angle3_formula_symbol(
        self, symbol: Any
    ) -> tuple[str, str, str] | None:
        name = getattr(symbol, "name", "")
        parts = name.split("__")
        if len(parts) != 4 or parts[0] not in {"ANG3", "ANGLE3"}:
            return None
        return (parts[1], parts[2], parts[3])

    def _unique_statement_list(self, items: list[Statement]) -> list[Statement]:
        out: list[Statement] = []
        seen: set[Statement] = set()
        for stmt in items:
            if stmt in seen:
                continue
            seen.add(stmt)
            out.append(stmt)
        return out

    def _lookup_known_formula_symbol(
        self,
        dep_graph,
        symbol: Any,
    ) -> tuple[Any | None, list[Statement]]:
        if sp is None:
            return None, []
        name = getattr(symbol, "name", "")
        if name.startswith("LEN__"):
            for known_sym, value in self._collect_known_length_values(
                dep_graph, equations=[sp.Eq(symbol, 0, evaluate=False)]
            ).items():
                if known_sym == symbol:
                    deps: list[Statement] = []
                    parts = name.split("__")
                    if len(parts) == 3:
                        pa = self.proof_state.symbols_graph.name2node.get(parts[1])
                        pb = self.proof_state.symbols_graph.name2node.get(parts[2])
                        if isinstance(pa, Point) and isinstance(pb, Point):
                            direct = self._find_lconst(pa, pb) or self._find_l2const(pa, pb)
                            if direct is not None:
                                deps.append(direct)
                            else:
                                result = dep_graph.ar.length_system.solve_expr(
                                    symbol,
                                    include_support=self._want_premise_support(),
                                )
                                deps.extend(result.dependencies)
                    return value, self._unique_statement_list(deps)
            return None, []

        area_names = self._parse_triangle_area_formula_symbol(symbol)
        if area_names is not None:
            a = self.proof_state.symbols_graph.name2node.get(area_names[0])
            b = self.proof_state.symbols_graph.name2node.get(area_names[1])
            c = self.proof_state.symbols_graph.name2node.get(area_names[2])
            if isinstance(a, Point) and isinstance(b, Point) and isinstance(c, Point):
                area3_symbol = dep_graph.ar.area3_system.symbol_for_names(*area_names)
                known_value = dep_graph.ar.area3_system.export_known_values().get(area3_symbol)
                if known_value is not None:
                    return sp.simplify(known_value), []
                result = dep_graph.ar.area3_system.system.solve_expr(area3_symbol)
                if result.value is not None and not getattr(result.value, "free_symbols", set()):
                    return sp.simplify(result.value), list(result.dependencies)
            return None, []

        trig_info = self._parse_trig_formula_symbol(symbol)
        if trig_info is not None:
            kind, (x_name, y_name, z_name) = trig_info
            x = self.proof_state.symbols_graph.name2node.get(x_name)
            y = self.proof_state.symbols_graph.name2node.get(y_name)
            z = self.proof_state.symbols_graph.name2node.get(z_name)
            if isinstance(x, Point) and isinstance(y, Point) and isinstance(z, Point):
                direct_stmt, direct_val = self._find_direct_trig_const(
                    f"{kind}_compute", x, y, z
                )
                if direct_stmt is not None and direct_val is not None:
                    return sp.simplify(length_expr_to_sympy(direct_val)), [direct_stmt]
                angle_const_stmt, angle_const = self._find_angle3_const(x, y, z)
                if angle_const_stmt is not None and angle_const is not None:
                    value = trig_expr(kind, angle_const)
                    if value is not None:
                        return sp.simplify(value), [angle_const_stmt]
                angle_value_stmt, angle_value = self._find_angle3_value(x, y, z)
                if angle_value_stmt is not None and angle_value is not None:
                    value = trig_expr(kind, angle_value)
                    if value is not None:
                        return sp.simplify(value), [angle_value_stmt]
                angle_goal = Statement.from_tokens(
                    ("angle3_compute", x.name, y.name, z.name),
                    dep_graph,
                )
                if angle_goal is not None:
                    result = dep_graph.ar.angle3_system.compute_expr_value(
                        angle_goal,
                        include_support=self._want_premise_support(),
                    )
                    if result.value is not None:
                        value = trig_expr(kind, result.value)
                        if value is not None and not getattr(value, "free_symbols", set()):
                            return sp.simplify(value), list(result.dependencies)
            return None, []

        angle_names = self._parse_angle3_formula_symbol(symbol)
        if angle_names is not None:
            a = self.proof_state.symbols_graph.name2node.get(angle_names[0])
            b = self.proof_state.symbols_graph.name2node.get(angle_names[1])
            c = self.proof_state.symbols_graph.name2node.get(angle_names[2])
            if isinstance(a, Point) and isinstance(b, Point) and isinstance(c, Point):
                angle_symbol = dep_graph.ar.angle3_system.symbol_for_points(a, b, c)
                known_value = dep_graph.ar.angle3_system.export_known_values().get(angle_symbol)
                if known_value is not None and not getattr(known_value, "free_symbols", set()):
                    return sp.simplify(known_value), []
                angle_goal = Statement.from_tokens(
                    ("angle3_compute", a.name, b.name, c.name),
                    dep_graph,
                )
                if angle_goal is not None:
                    result = dep_graph.ar.angle3_system.compute_expr_value(
                        angle_goal,
                        include_support=self._want_premise_support(),
                    )
                    if result.value is not None and not getattr(result.value, "free_symbols", set()):
                        return sp.simplify(result.value), list(result.dependencies)
            return None, []

        return None, []

    def _collect_known_formula_values(
        self,
        dep_graph,
        *,
        equations: list[Any] | None = None,
    ) -> tuple[dict[Any, Any], dict[Any, list[Statement]]]:
        if sp is None:
            return {}, {}
        candidate_symbols: set[Any] = set()
        for eq in equations or []:
            candidate_symbols.update(getattr(eq, "free_symbols", set()))
        known_values: dict[Any, Any] = {}
        known_deps: dict[Any, list[Statement]] = {}
        for sym in sorted(candidate_symbols, key=lambda item: item.name):
            value, deps = self._lookup_known_formula_symbol(dep_graph, sym)
            if value is None:
                continue
            value = sp.simplify(value)
            if getattr(value, "free_symbols", set()):
                continue
            known_values[sym] = value
            known_deps[sym] = self._unique_statement_list(deps)
        return known_values, known_deps

    def _formula_symbol_value_is_valid(self, symbol: Any, value: Any) -> bool:
        if sp is None:
            return False
        value = sp.simplify(value)
        if getattr(value, "free_symbols", set()):
            return False
        name = getattr(symbol, "name", "")
        if name.startswith("LEN__"):
            return self._is_positive_real_expr(value)
        if name.startswith("AREA__") or name.startswith("AREA3__"):
            return self._is_nonnegative_real_expr(value)
        if name.startswith("SIN__"):
            if value.is_real is False:
                return False
            try:
                fv = float(value)
            except Exception:
                return False
            return -1e-9 <= fv <= 1 + 1e-9
        if name.startswith("COS__"):
            if value.is_real is False:
                return False
            try:
                fv = float(value)
            except Exception:
                return False
            return -1 - 1e-9 <= fv <= 1 + 1e-9
        if name.startswith("TAN__"):
            return value.is_real is not False and value not in (sp.zoo, sp.oo, -sp.oo, sp.nan)
        if name.startswith(("ANG3__", "ANGLE3__")):
            return self._is_nonnegative_real_expr(value) and self._angle_expr_leq_one(value)
        return value.is_real is not False

    def _angle_expr_leq_one(self, value: Any) -> bool:
        if sp is None:
            return False
        value = sp.simplify(value)
        if getattr(value, "free_symbols", set()):
            return False
        try:
            return float(value) <= 1 + 1e-9
        except Exception:
            return False

    def _is_nonnegative_real_expr(self, value: Any) -> bool:
        if sp is None:
            try:
                return float(value) >= 0
            except Exception:
                return False
        value = sp.simplify(value)
        if value.free_symbols:
            return False
        if value.is_real is False:
            return False
        try:
            return float(value) >= 0
        except Exception:
            return False

    def _solve_symbol_from_residuals(
        self,
        target_symbol: Any,
        equations: list[Any],
        known_values: dict[Any, Any],
        *,
        equation_dependencies: list[list[Statement]] | None = None,
        known_value_dependencies: dict[Any, list[Statement]] | None = None,
        max_rounds: int = 6,
    ) -> tuple[Any | None, list[Statement], dict[str, Any]]:
        if sp is None:
            return None, [], {"unsupported_reason": "sympy_not_available"}
        known_value_dependencies = known_value_dependencies or {}
        active_rows: list[tuple[Any, list[Statement]]] = []
        for idx, eq in enumerate(equations):
            deps = equation_dependencies[idx] if equation_dependencies and idx < len(equation_dependencies) else []
            active_rows.append((eq, list(deps)))
        current_known = dict(known_values)
        current_known_deps = {
            sym: self._unique_statement_list(list(deps))
            for sym, deps in known_value_dependencies.items()
        }
        rounds = 0
        solved_symbols: list[str] = []
        if target_symbol in current_known:
            return (
                current_known[target_symbol],
                current_known_deps.get(target_symbol, []),
                {
                    "rounds": rounds,
                    "initial_known_count": len(current_known),
                    "solved_symbols": solved_symbols,
                    "remaining_equation_count": len(active_rows),
                },
            )
        for round_idx in range(1, max_rounds + 1):
            rounds = round_idx
            progress = False
            next_rows: list[tuple[Any, list[Statement]]] = []
            for raw_eq, raw_deps in active_rows:
                if not hasattr(raw_eq, "lhs") or not hasattr(raw_eq, "rhs"):
                    continue
                supporting_known_deps: list[Statement] = []
                for sym in getattr(raw_eq, "free_symbols", set()):
                    supporting_known_deps.extend(current_known_deps.get(sym, []))
                lhs = sp.simplify(raw_eq.lhs.subs(current_known))
                rhs = sp.simplify(raw_eq.rhs.subs(current_known))
                delta = sp.simplify(lhs - rhs)
                if delta == 0:
                    continue
                eq = sp.Eq(lhs, rhs, evaluate=False)
                free_symbols = tuple(sorted(getattr(delta, "free_symbols", set()), key=lambda s: s.name))
                if len(free_symbols) == 1:
                    symbol = free_symbols[0]
                    try:
                        candidates = sp.solve(eq, symbol)
                    except Exception:
                        next_rows.append((eq, raw_deps))
                        continue
                    unique: list[Any] = []
                    for candidate in candidates:
                        candidate = sp.simplify(candidate)
                        if getattr(candidate, "free_symbols", set()):
                            continue
                        if not self._formula_symbol_value_is_valid(symbol, candidate):
                            continue
                        if any(sp.simplify(candidate - existing) == 0 for existing in unique):
                            continue
                        unique.append(candidate)
                    if len(unique) == 1:
                        if symbol not in current_known:
                            merged_deps = self._unique_statement_list(
                                list(raw_deps) + supporting_known_deps
                            )
                            current_known[symbol] = unique[0]
                            current_known_deps[symbol] = merged_deps
                            solved_symbols.append(symbol.name)
                            progress = True
                        continue
                next_rows.append((eq, raw_deps))
            active_rows = next_rows
            if target_symbol in current_known:
                return (
                    current_known[target_symbol],
                    current_known_deps.get(target_symbol, []),
                    {
                        "rounds": rounds,
                        "initial_known_count": len(known_values),
                        "final_known_count": len(current_known),
                        "solved_symbols": solved_symbols,
                        "remaining_equation_count": len(active_rows),
                    },
                )
            if not progress:
                break
        return (
            None,
            [],
            {
                "rounds": rounds,
                "initial_known_count": len(known_values),
                "final_known_count": len(current_known),
                "solved_symbols": solved_symbols,
                "remaining_equation_count": len(active_rows),
            },
        )

    def _solve_trig_compute_via_goal_formula(
        self,
        goal: Statement,
        *,
        trig_kind: str,
    ) -> tuple[Any | None, list[Statement], dict[str, Any]]:
        residual_info = self._prepare_trig_goal_formula_residuals(
            goal,
            trig_kind=trig_kind,
        )
        debug = dict(residual_info.get("debug") or {})
        ready_equations = list(residual_info.get("ready_equations") or [])
        ready_dependencies = list(residual_info.get("ready_dependencies") or [])
        known_values = dict(residual_info.get("known_values") or {})
        known_value_dependencies = dict(
            residual_info.get("known_value_dependencies") or {}
        )
        target_dependencies = list(residual_info.get("target_dependencies") or [])
        target_symbol = residual_info.get("target_symbol")
        if target_symbol is None:
            return None, [], debug
        if not ready_equations:
            return None, [], debug
        stage_t0 = time.perf_counter()
        value, value_deps, residual_debug = self._solve_symbol_from_residuals(
            target_symbol,
            ready_equations,
            known_values,
            equation_dependencies=ready_dependencies,
            known_value_dependencies=known_value_dependencies,
        )
        self._write_numeric_trace(
            "trig_goal_formula_residual_solve_end",
            goal,
            elapsed_time_s=time.perf_counter() - stage_t0,
            solved=value is not None,
        )
        debug["goal_formula_residual_debug"] = residual_debug
        all_target_deps: list[Statement] = []
        for deps in target_dependencies:
            all_target_deps.extend(deps)
        all_deps = self._unique_statement_list(all_target_deps + value_deps)
        return value, all_deps, debug

    def _build_trig_failure_feedback(
        self,
        trig_name: str,
        *,
        a: Point | None = None,
        b: Point | None = None,
        c: Point | None = None,
        vertex: Point | None = None,
        single_vertex_ambiguous: bool = False,
        candidate_neighbors: list[str] | None = None,
        tan_right_angle_undefined: bool = False,
        trig_relation: dict[str, Any] | None = None,
        angle_fallback_goal: str | None = None,
    ) -> dict[str, Any]:
        angle_text = _angle_target_label(a, b, c) if a is not None and b is not None and c is not None else None
        payload: dict[str, Any] = {
            "target": self._trig_target_text(trig_name, a=a, b=b, c=c, vertex=vertex),
            "target_kind": trig_name.split("_", 1)[0],
            "angle": angle_text,
            "target_in_trig_relations": bool(trig_relation),
            "target_local_relations": [trig_relation] if trig_relation else [],
            "angle_fallback_goal": angle_fallback_goal,
            "single_vertex_ambiguous": bool(single_vertex_ambiguous),
            "candidate_neighbors": candidate_neighbors or [],
        }
        if tan_right_angle_undefined:
            payload["undefined_reason"] = "tan_of_right_angle_undefined"
        return payload

    def _build_right_triangle_trig_relation(
        self,
        trig_name: str,
        a: Point,
        b: Point,
        c: Point,
    ) -> tuple[dict[str, Any] | None, str | None]:
        vertices = (a, b, c)
        right_vertex: Point | None = None
        right_dep: Statement | None = None
        for candidate in vertices:
            others = [p for p in vertices if p.name != candidate.name]
            dep = self._find_line_relation("perp", candidate, others[0], candidate, others[1])
            if dep is not None:
                right_vertex = candidate
                right_dep = dep
                break
        if right_vertex is None or right_dep is None:
            return None, "missing_right_angle_for_trig_triangle"

        if b.name == right_vertex.name:
            if trig_name == "tan_compute":
                return (
                    {
                        "equation": f"{self._trig_target_text(trig_name, a=a, b=b, c=c)} is undefined",
                        "rule_names": ["right_triangle_definition"],
                        "source_predicates": ["perp"],
                        "related_quantities": [],
                        "missing_quantities": [],
                    },
                    "tan_of_right_angle_undefined",
                )
            return None, None

        hyp_a, hyp_b = [p for p in vertices if p.name != right_vertex.name]
        opp_a, opp_b = [p for p in vertices if p.name != b.name]
        adj_a, adj_b = b, right_vertex

        if trig_name == "sin_compute":
            num_label = self._segment_text(opp_a, opp_b)
            den_label = self._segment_text(hyp_a, hyp_b)
            checks = [(opp_a, opp_b, num_label), (hyp_a, hyp_b, den_label)]
        elif trig_name == "cos_compute":
            num_label = self._segment_text(adj_a, adj_b)
            den_label = self._segment_text(hyp_a, hyp_b)
            checks = [(adj_a, adj_b, num_label), (hyp_a, hyp_b, den_label)]
        else:
            num_label = self._segment_text(opp_a, opp_b)
            den_label = self._segment_text(adj_a, adj_b)
            checks = [(opp_a, opp_b, num_label), (adj_a, adj_b, den_label)]

        missing = [
            label
            for p0, p1, label in checks
            if not self._has_known_length_for_feedback(p0, p1)
        ]
        return (
            {
                "equation": (
                    f"{self._trig_target_text(trig_name, a=a, b=b, c=c)}"
                    f" = {num_label} / {den_label}"
                ),
                "rule_names": ["right_triangle_definition"],
                "source_predicates": ["perp"],
                "related_quantities": [num_label, den_label],
                "missing_quantities": list(dict.fromkeys(missing)),
            },
            None,
        )

    def _solve_trig_compute(
        self,
        goal: Statement,
        *,
        _allow_angle_fallback: bool = True,
    ) -> NumericSolveResult:
        if len(goal.args) == 1:
            expanded = self._expand_single_vertex_trig_goal(goal)
            if expanded is None:
                vertex = goal.args[0]
                neighbors = [p.name.upper() for p in self._trig_vertex_neighbors(vertex)]
                return NumericSolveResult(
                    None,
                    None,
                    {
                        "goal": goal.to_str(),
                        "goal_type": goal.predicate.NAME,
                        "method": "unsupported",
                        "answer_type": "unsupported",
                        "answer": None,
                        "unsupported_reason": "single_vertex_angle_ambiguous",
                        "vertex": vertex.name,
                        "candidate_neighbors": neighbors,
                        "trig_target_feedback": self._build_trig_failure_feedback(
                            goal.predicate.NAME,
                            vertex=vertex,
                            single_vertex_ambiguous=True,
                            candidate_neighbors=neighbors,
                        ),
                        "solved": False,
                    },
                )
            goal = expanded
        a, b, c = goal.args
        trig_name = goal.predicate.NAME
        const_name = {
            "cos_compute": "cosconst",
            "sin_compute": "sinconst",
            "tan_compute": "tanconst",
        }[trig_name]
        debug: dict[str, Any] = {
            "goal": goal.to_str(),
            "goal_type": trig_name,
            "method": "unsupported",
            "answer_type": "trig_ratio",
            "answer": None,
            "inserted_predicate": None,
            "dependencies": [],
            "solved": False,
        }
        if sp is None:
            debug["unsupported_reason"] = "sympy_not_available"
            return NumericSolveResult(None, None, debug)

        self._write_numeric_trace(
            "trig_compute_start",
            goal,
            trig_name=trig_name,
            allow_angle_fallback=_allow_angle_fallback,
        )
        stage_t0 = time.perf_counter()
        direct_st, direct_val = self._find_direct_trig_const(trig_name, a, b, c)
        self._write_numeric_trace(
            "trig_compute_direct_const_end",
            goal,
            trig_name=trig_name,
            elapsed_time_s=time.perf_counter() - stage_t0,
            found=direct_st is not None and direct_val is not None,
        )
        if direct_st is not None and direct_val is not None:
            value = sp.simplify(length_expr_to_sympy(direct_val))
            debug["method"] = "direct_trig_const"
            debug["answer"] = _length_token(value)
            debug["selected_solution"] = _length_token(value)
            debug["dependencies"] = [direct_st.to_str()]
            debug["source_predicate"] = direct_st.predicate.NAME
            debug["candidate_predicate"] = direct_st.to_str()
            self._mark_strict(debug, True)
            debug["solved"] = True
            return NumericSolveResult(direct_st, self._statement_dep(direct_st), debug)

        stage_t0 = time.perf_counter()
        angle_st, angle_value = self._find_angle3_const(a, b, c)
        self._write_numeric_trace(
            "trig_compute_angle_bridge_lookup_end",
            goal,
            trig_name=trig_name,
            elapsed_time_s=time.perf_counter() - stage_t0,
            found=angle_st is not None and angle_value is not None,
        )
        if angle_st is not None and angle_value is not None:
            angle_based_value = trig_expr(const_name.replace("const", ""), angle_value)
            if angle_based_value is not None:
                debug["method"] = "angle3_const_bridge"
                debug["answer"] = _length_token(angle_based_value)
                debug["selected_solution"] = _length_token(angle_based_value)
                debug["dependencies"] = [angle_st.to_str()]
                self._mark_strict(debug, True)
                return self._insert_exact_statement(
                    goal=goal,
                    method="angle3_const_bridge",
                    tokens=(
                        const_name,
                        a.name,
                        b.name,
                        c.name,
                        trig_value_to_token(angle_based_value),
                    ),
                    dependencies=[angle_st],
                    debug=debug,
                )

        stage_t0 = time.perf_counter()
        expr, deps, reason = self._right_triangle_trig_expr(trig_name, a, b, c)
        self._write_numeric_trace(
            "trig_compute_right_triangle_expr_end",
            goal,
            trig_name=trig_name,
            elapsed_time_s=time.perf_counter() - stage_t0,
            has_expr=expr is not None,
            reason=reason,
        )
        method = "right_triangle_definition"
        trig_relation, trig_relation_reason = self._build_right_triangle_trig_relation(
            trig_name, a, b, c
        )
        if expr is None and reason == "tan_of_right_angle_undefined":
            debug["unsupported_reason"] = reason
            debug["trig_target_feedback"] = self._build_trig_failure_feedback(
                trig_name,
                a=a,
                b=b,
                c=c,
                tan_right_angle_undefined=True,
                trig_relation=trig_relation,
            )
            return NumericSolveResult(None, None, debug)
        if expr is None:
            debug["right_triangle_reason"] = reason
            if trig_name in {"cos_compute", "sin_compute"}:
                self._write_numeric_trace(
                    "trig_compute_goal_formula_branch_start",
                    goal,
                    trig_name=trig_name,
                )
                formula_value, formula_deps, formula_debug = self._solve_trig_compute_via_goal_formula(
                    goal,
                    trig_kind="cos" if trig_name == "cos_compute" else "sin",
                )
                debug["goal_formula_debug"] = formula_debug
                self._write_numeric_trace(
                    "trig_compute_goal_formula_branch_end",
                    goal,
                    trig_name=trig_name,
                    solved=formula_value is not None,
                )
                if formula_value is not None:
                    value = sp.simplify(formula_value)
                    debug["method"] = (
                        "goal_formula_cosine_law"
                        if trig_name == "cos_compute"
                        else "goal_formula_trig_residual"
                    )
                    debug["answer"] = _length_token(value)
                    debug["selected_solution"] = _length_token(value)
                    debug["dependencies"] = [st.to_str() for st in formula_deps]
                    self._mark_strict(debug, True)
                    return self._insert_exact_statement(
                        goal=goal,
                        method=debug["method"],
                        tokens=(
                            const_name,
                            a.name,
                            b.name,
                            c.name,
                            trig_value_to_token(value),
                        ),
                        dependencies=formula_deps,
                        debug=debug,
                    )
            if _allow_angle_fallback:
                stage_t0 = time.perf_counter()
                expr, deps, reason = self._trig_expr_from_angle(trig_name, a, b, c)
                self._write_numeric_trace(
                    "trig_compute_angle_fallback_end",
                    goal,
                    trig_name=trig_name,
                    elapsed_time_s=time.perf_counter() - stage_t0,
                    has_expr=expr is not None,
                    reason=reason,
                )
                method = "angle_trig_function"
        if expr is None:
            self._write_numeric_trace(
                "trig_compute_end",
                goal,
                trig_name=trig_name,
                solved=False,
                reason=reason,
            )
            debug["unsupported_reason"] = reason
            debug["trig_target_feedback"] = self._build_trig_failure_feedback(
                trig_name,
                a=a,
                b=b,
                c=c,
                trig_relation=trig_relation if trig_relation_reason != "tan_of_right_angle_undefined" else None,
                angle_fallback_goal=(
                    None
                    if trig_relation
                    else f"angle3_compute {a.name.upper()} {b.name.upper()} {c.name.upper()}"
                ),
            )
            return NumericSolveResult(None, None, debug)

        value = sp.simplify(expr)
        debug["method"] = method
        debug["answer"] = _length_token(value)
        debug["selected_solution"] = _length_token(value)
        debug["dependencies"] = [st.to_str() for st in deps if st is not None]
        strict = reason in {None, ""}
        self._mark_strict(debug, strict, None if strict else str(reason))
        debug["solved"] = True
        self._write_numeric_trace(
            "trig_compute_end",
            goal,
            trig_name=trig_name,
            solved=True,
            method=method,
            strict_validation=strict,
            strict_validation_reason=None if strict else str(reason),
        )
        if value.is_Rational:
            debug["candidate_predicate"] = (
                f"{const_name} {a.name} {b.name} {c.name} "
                f"{int(value.p)}/{int(value.q)}"
            )
        return self._insert_exact_statement(
            goal=goal,
            method=method,
            tokens=(
                const_name,
                a.name,
                b.name,
                c.name,
                trig_value_to_token(value),
            ),
            dependencies=[st for st in deps if st is not None],
            debug=debug,
        )

    def _trig_vertex_neighbors(self, vertex: Point) -> list[Point]:
        neighbors: dict[str, Point] = {}

        def add(point: Point) -> None:
            if point.name != vertex.name:
                neighbors[point.name] = point

        for st in self.proof_state.dep_graph.hyper_graph.keys():
            name = st.predicate.NAME
            args = st.args
            if name == "coll" and vertex in args:
                for point in args:
                    if isinstance(point, Point):
                        add(point)
            elif name in {"lconst", "l2const", "lcompute", "cong"}:
                pairs = [(args[0], args[1])]
                if name == "cong":
                    pairs.append((args[2], args[3]))
                for p, q in pairs:
                    if p.name == vertex.name:
                        add(q)
                    elif q.name == vertex.name:
                        add(p)
            elif name in {"para", "perp", "npara", "nperp"}:
                for p, q in ((args[0], args[1]), (args[2], args[3])):
                    if p.name == vertex.name:
                        add(q)
                    elif q.name == vertex.name:
                        add(p)
            elif name == "circle":
                center = args[0]
                if center.name == vertex.name:
                    for point in args[1:]:
                        add(point)
                elif vertex in args[1:]:
                    add(center)
            elif name == "shape" and vertex in args[1:]:
                pts = list(args[1:])
                idx = next((i for i, p in enumerate(pts) if p.name == vertex.name), None)
                if idx is not None and len(pts) >= 2:
                    add(pts[(idx - 1) % len(pts)])
                    add(pts[(idx + 1) % len(pts)])
        return [neighbors[name] for name in sorted(neighbors, key=_name_key)]

    def _expand_single_vertex_trig_goal(self, goal: Statement) -> Statement | None:
        vertex = goal.args[0]
        neighbors = self._trig_vertex_neighbors(vertex)
        if len(neighbors) != 2:
            return None
        return Statement.from_tokens(
            (goal.predicate.NAME, neighbors[0].name, vertex.name, neighbors[1].name),
            self.proof_state.dep_graph,
        )

    def _solve_scompute_affine(self, goal: Statement) -> NumericSolveResult:
        terms, const = goal.args
        debug: dict[str, Any] = {
            "goal": goal.to_str(),
            "goal_type": "scompute_affine",
            "method": "area_affine_formula",
            "answer_type": "area",
            "answer": None,
            "inserted_predicate": None,
            "dependencies": [],
            "term_details": [],
            "solved": False,
        }
        if sp is None:
            debug["unsupported_reason"] = "sympy_not_available"
            return NumericSolveResult(None, None, debug)
        total = length_expr_to_sympy(const)
        deps: list[Statement] = []
        missing: list[dict[str, Any]] = []
        for shape, points, coeff in terms:
            expr, term_deps, reason = self._shape_area_expr(shape, tuple(points))
            detail = {
                "shape": shape,
                "points": [p.name for p in points],
                "coeff": _length_token(coeff),
                "method": reason,
            }
            if expr is None:
                detail["unsupported_reason"] = reason
                missing.append(detail)
                debug["term_details"].append(detail)
                continue
            total += length_expr_to_sympy(coeff) * expr
            deps.extend(term_deps)
            detail["area_expr"] = _length_token(sp.simplify(expr))
            debug["term_details"].append(detail)
        if missing:
            debug["unsupported_reason"] = "missing_area_affine_term"
            debug["missing_terms"] = missing
            known_terms: list[str] = []
            missing_terms: list[str] = []
            seen_known: set[str] = set()
            seen_missing: set[str] = set()
            for detail in debug["term_details"]:
                label = self._area_target_text(
                    str(detail["shape"]),
                    tuple(
                        self.proof_state.symbols_graph.name2node[name]
                        for name in detail["points"]
                    ),
                )
                if "area_expr" in detail:
                    entry = f"{label} = {detail['area_expr']}"
                    if entry not in seen_known:
                        seen_known.add(entry)
                        known_terms.append(entry)
                    continue
                if label not in seen_missing:
                    seen_missing.add(label)
                    missing_terms.append(label)
            debug["affine_feedback"] = {
                "target_type": "scompute_affine",
                "expression": self._build_scompute_affine_expression_text(goal),
                "status": "missing_area_terms",
                "known_terms": known_terms,
                "missing_terms": missing_terms,
            }
            return NumericSolveResult(None, None, debug)
        value = sp.simplify(total)
        debug["answer"] = _length_token(value)
        debug["selected_solution"] = _length_token(value)
        debug["dependencies"] = [st.to_str() for st in deps]
        self._mark_strict(debug, True)
        debug["solved"] = True
        return NumericSolveResult(None, None, debug)

    def _attach_scompute_expression_feedback(
        self,
        debug: dict[str, Any],
        shape_name: str,
        points: tuple[Point, ...],
        expr: Any,
        reason: str,
    ) -> None:
        expression_text = _format_length_expr_for_feedback(sp.simplify(expr) if sp is not None else expr)
        target_text = self._area_target_text(shape_name, points)
        unresolved = self._feedback_unresolved_symbols(expr)
        debug["partial_expression"] = f"{target_text} = {expression_text}"
        debug["partial_expression_reason"] = reason
        debug["unresolved_symbols"] = unresolved
        feedback = self._build_general_scompute_feedback(shape_name, points)
        feedback["partial_expression"] = debug["partial_expression"]
        feedback["partial_expression_reason"] = reason
        feedback["unresolved_symbols"] = unresolved
        debug["scompute_feedback"] = feedback

    def _solve_scompute(self, goal: Statement) -> NumericSolveResult:
        shape_name = goal.args[0]
        points = tuple(goal.args[1:])

        if goal.check():
            dep = goal.why()
            return NumericSolveResult(
                inserted_statement=dep.statement if dep else None,
                dependency=dep,
                debug={"goal": goal.to_str(), "path": "existing-check", "solved": True},
            )

        debug: dict[str, Any] = {
            "goal": goal.to_str(),
            "goal_type": "scompute",
            "shape": shape_name,
            "points": [p.name for p in points],
            "selected_solution": None,
            "inserted_predicate": None,
            "solved": False,
        }
        expr, deps, reason = self._shape_area_expr(shape_name, points)
        if expr is None:
            relation_result = self._solve_scompute_via_relations(goal, debug)
            if relation_result.debug.get("unsupported_reason") is None:
                return relation_result
            retry_expr, retry_deps, retry_reason = self._shape_area_expr(shape_name, points)
            if retry_expr is not None:
                debug["direct_formula_reason"] = reason
                debug["direct_formula_retry_reason"] = retry_reason
                expr = sp.simplify(retry_expr)
                debug.pop("unsupported_reason", None)
                debug.pop("reason", None)
                debug["selected_solution"] = _length_token(expr)
                debug["answer"] = _length_token(expr)
                tokens = (
                    "sconst",
                    shape_name,
                ) + tuple(p.name for p in points) + (_length_token(expr),)
                result = self._insert_exact_statement(
                    goal=goal,
                    method=retry_reason,
                    tokens=tokens,
                    dependencies=retry_deps,
                    debug=debug,
                )
                if result.debug.get("unsupported_reason") == "inserted_predicate_numerically_false":
                    self._attach_scompute_expression_feedback(
                        result.debug,
                        shape_name,
                        points,
                        expr,
                        retry_reason,
                    )
                return result
            if relation_result.debug.get("unsupported_reason") not in {
                "missing_area_relation",
                "multiple_area_solutions",
                "area_symbolic_solver_failed",
            }:
                return relation_result
            debug["direct_formula_reason"] = reason
            debug.update(relation_result.debug)
            if debug.get("unsupported_reason") in {
                "missing_area_relation",
                "multiple_area_solutions",
                "area_symbolic_solver_failed",
            }:
                debug["unsupported_reason"] = reason
            debug.setdefault(
                "suggested_next_goals",
                self._scompute_failure_suggestions(
                    shape_name, points, debug.get("unsupported_reason")
                ),
            )
            actual = numeric_area_for_shape(shape_name, points)
            if actual is not None:
                debug["numeric_area_hint"] = actual
            debug["scompute_feedback"] = self._build_general_scompute_feedback(
                shape_name,
                points,
                area_system_feedback=debug.get("scompute_area_system_feedback"),
            )
            return NumericSolveResult(None, None, debug)

        expr = sp.simplify(expr)
        debug["selected_solution"] = _length_token(expr)
        debug["answer"] = _length_token(expr)
        tokens = ("sconst", shape_name) + tuple(p.name for p in points) + (_length_token(expr),)
        result = self._insert_exact_statement(
            goal=goal,
            method=reason,
            tokens=tokens,
            dependencies=deps,
            debug=debug,
        )
        if result.debug.get("unsupported_reason") == "inserted_predicate_numerically_false":
            self._attach_scompute_expression_feedback(
                result.debug,
                shape_name,
                points,
                expr,
                reason,
            )
        return result

    def _collect_relevant_angle_keys(
        self, relevant_names: set[str]
    ) -> set[tuple[str, str, str]]:
        dep_graph = self.proof_state.dep_graph
        out: set[tuple[str, str, str]] = set()
        for stmt in dep_graph.hyper_graph.keys():
            if not self._stmt_in_relevant(stmt, relevant_names):
                continue
            name = stmt.predicate.NAME
            if name in {"cosconst", "sinconst", "tanconst"}:
                a, b, c, _ = stmt.args
                out.add(dep_graph.ar.angle3_system.canonical_names(a.name, b.name, c.name))
            elif name == "angle3_const":
                a, b, c, _ = stmt.args
                out.add(dep_graph.ar.angle3_system.canonical_names(a.name, b.name, c.name))
            elif name in {"angle3_eq", "angle3_supp"}:
                a, b, c, d, e, f = stmt.args
                out.add(dep_graph.ar.angle3_system.canonical_names(a.name, b.name, c.name))
                out.add(dep_graph.ar.angle3_system.canonical_names(d.name, e.name, f.name))
            elif name == "angle3_affine":
                terms, _ = stmt.args
                for term in terms:
                    out.add(
                        dep_graph.ar.angle3_system.canonical_names(
                            term.a.name, term.b.name, term.c.name
                        )
                    )
        return out

    def _symbol_domain(self, sym: Any) -> str | None:
        name = getattr(sym, "name", "")
        if name.startswith("LEN__"):
            return "length"
        if name.startswith("ANG3__"):
            return "angle"
        if name.startswith("AREA3__"):
            return "area"
        return None

    def _symbol_support_points(self, sym: Any) -> tuple[str, ...]:
        name = getattr(sym, "name", "")
        if name.startswith("LEN__"):
            parts = name.split("__")
            if len(parts) == 3:
                return (parts[1], parts[2])
        if name.startswith(("ANG3__", "AREA3__")):
            parts = name.split("__")
            if len(parts) == 4:
                return (parts[1], parts[2], parts[3])
        return tuple()

    def _build_affine_info(self, eq: Any) -> dict[str, Any] | None:
        if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
            return None
        expr = sp.expand(eq.lhs - eq.rhs)
        symbols = tuple(sorted(eq.free_symbols, key=lambda s: s.name))
        if not symbols:
            return None
        domains = {self._symbol_domain(sym) for sym in symbols}
        if None in domains or len(domains) != 1:
            return None
        try:
            poly = sp.Poly(expr, *symbols)
        except Exception:
            return None
        if poly.total_degree() != 1:
            return None
        coeffs: dict[Any, Any] = {}
        for sym in symbols:
            coeff = sp.simplify(poly.coeff_monomial(sym))
            if getattr(coeff, "free_symbols", None):
                return None
            coeffs[sym] = coeff
        zeros = {sym: sp.Integer(0) for sym in symbols}
        const = sp.simplify(expr.subs(zeros))
        if getattr(const, "free_symbols", None):
            return None
        support_points = set[str]()
        for sym in symbols:
            support_points.update(self._symbol_support_points(sym))
        canonical_expr = sp.Integer(0)
        for sym in symbols:
            canonical_expr += coeffs[sym] * sym
        canonical_expr += const
        return {
            "domain": next(iter(domains)),
            "symbols": symbols,
            "coeffs": coeffs,
            "const": const,
            "expr": sp.expand(canonical_expr),
            "support_points": tuple(sorted(support_points, key=_name_key)),
        }

    def _length_one_hop_symbols(
        self,
        affine_infos: list[dict[str, Any]],
        target_var: Any,
    ) -> set[Any]:
        graph: dict[Any, set[Any]] = defaultdict(set)
        for info in affine_infos:
            if info.get("domain") != "length":
                continue
            syms = list(info["symbols"])
            for i, sym_i in enumerate(syms):
                for sym_j in syms[i + 1 :]:
                    graph[sym_i].add(sym_j)
                    graph[sym_j].add(sym_i)
        return set(graph.get(target_var, set()))

    def _score_promotable_affine_equation(
        self,
        *,
        goal: Statement,
        affine_info: dict[str, Any],
        dependencies: list[Statement],
        relevant_names: set[str],
        target_var: Any | None,
        one_hop_length_symbols: set[Any],
    ) -> int:
        score = 0
        symbols = set(affine_info["symbols"])
        support_points = set(affine_info["support_points"])
        goal_points = {p.name for p in self._statement_points(goal)}
        if target_var is not None and target_var in symbols:
            score += 6
        if affine_info["domain"] == "length" and symbols & one_hop_length_symbols:
            score += 4
        overlap_goal = len(support_points & goal_points)
        score += min(overlap_goal, 2) * 2
        if support_points and support_points.issubset(relevant_names):
            score += 2
        overlap_relevant = len(support_points & relevant_names)
        if overlap_relevant >= 2:
            score += 1
        relevant_dep_count = 0
        for dep in dependencies:
            if self._stmt_in_relevant(dep, relevant_names):
                relevant_dep_count += 1
        score += min(relevant_dep_count, 2)
        return score

    def _partition_lcompute_equations(
        self,
        *,
        goal: Statement,
        equations: list[Any],
        equation_metadata: list[dict[str, Any]],
        equation_dependency_lists: list[list[Statement]],
        relevant_names: set[str],
        target_var: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        affine_infos: list[dict[str, Any] | None] = [
            self._build_affine_info(eq) for eq in equations
        ]
        one_hop_length_symbols = self._length_one_hop_symbols(
            [info for info in affine_infos if info is not None],
            target_var,
        )
        promotable: list[dict[str, Any]] = []
        local_only: list[dict[str, Any]] = []
        for eq, meta, deps, affine_info in zip(
            equations, equation_metadata, equation_dependency_lists, affine_infos
        ):
            row = {
                "equation": eq,
                "metadata": meta,
                "dependencies": deps,
                "affine_info": affine_info,
            }
            if affine_info is None:
                local_only.append(row)
                continue
            score = self._score_promotable_affine_equation(
                goal=goal,
                affine_info=affine_info,
                dependencies=deps,
                relevant_names=relevant_names,
                target_var=target_var,
                one_hop_length_symbols=one_hop_length_symbols,
            )
            row["relevance_score"] = score
            if score >= 3:
                promotable.append(row)
            else:
                local_only.append(row)
        return promotable, local_only

    def _promote_relevant_affine_equations(
        self,
        *,
        goal: Statement,
        promotable_rows: list[dict[str, Any]],
        debug: dict[str, Any],
        target_ar: Any | None = None,
    ) -> int:
        if sp is None:
            return 0
        dep_graph = self.proof_state.dep_graph
        equation_sink = target_ar if target_ar is not None else dep_graph.ar
        inserted = 0
        promoted_debug: list[dict[str, Any]] = []
        for row in promotable_rows:
            eq = row["equation"]
            meta = row["metadata"]
            deps = tuple(sorted(set(row["dependencies"]), key=repr))
            info = row["affine_info"]
            if info is None:
                continue
            domain = info["domain"]
            record = EquationRecord(
                eq=sp.Eq(sp.expand(info["expr"]), sp.Integer(0)),
                kind=(
                    "length_affine"
                    if domain == "length"
                    else "angle3_affine"
                    if domain == "angle"
                    else "area3_affine"
                ),
                source_rule=f"promoted::{meta['rule_name']}",
                source_predicates=tuple(meta["source_predicates"]),
                dependencies=deps,
                free_symbols=tuple(sorted(eq.free_symbols, key=lambda s: s.name)),
                canonical_key=f"promoted::{domain}::{str(sp.expand(info['expr']))}",
                promoted_from_residual=True,
            )
            if domain == "length":
                ok = equation_sink.length_system.add_equation(record)
            elif domain == "angle":
                for sym in info["symbols"]:
                    pts = self._symbol_support_points(sym)
                    if len(pts) == 3:
                        p_objs = dep_graph.symbols_graph.names2points(list(pts))
                        equation_sink.angle3_system.ensure_triangle_sum_points(
                            p_objs[0], p_objs[1], p_objs[2], dep_graph
                        )
                ok = equation_sink.angle3_system.system.add_equation(record)
            else:
                ok = equation_sink.area3_system.system.add_equation(record)
            if ok:
                inserted += 1
                promoted_debug.append(
                    {
                        "domain": domain,
                        "equation": str(record.eq),
                        "source_rule": meta["rule_name"],
                        "relevance_score": row.get("relevance_score"),
                    }
                )
        if promoted_debug:
            debug["promoted_affine_equations"] = promoted_debug
        return inserted

    def _propagate_system_feedback(
        self,
        *,
        goal: Statement,
        promotable_rows: list[dict[str, Any]],
        vars_by_seg: dict[tuple[str, str], Any],
        relevant_names: set[str],
        debug: dict[str, Any],
    ) -> int:
        if not self.allow_symbolic_feedback or sp is None:
            return 0
        dep_graph = self.proof_state.dep_graph
        inserted = 0

        seg_values: dict[tuple[str, str], Any] = {}
        relevant_length_symbols: set[Any] = set(vars_by_seg.values())
        relevant_angle_keys: set[tuple[str, str, str]] = self._collect_relevant_angle_keys(
            relevant_names
        )
        relevant_area_keys: set[tuple[str, str, str]] = set()

        for row in promotable_rows:
            info = row["affine_info"]
            if info is None:
                continue
            if info["domain"] == "length":
                relevant_length_symbols.update(info["symbols"])
            elif info["domain"] == "angle":
                for sym in info["symbols"]:
                    pts = self._symbol_support_points(sym)
                    if len(pts) == 3:
                        relevant_angle_keys.add((pts[0], pts[1], pts[2]))
            elif info["domain"] == "area":
                for sym in info["symbols"]:
                    pts = self._symbol_support_points(sym)
                    if len(pts) == 3:
                        relevant_area_keys.add((pts[0], pts[1], pts[2]))

        for seg, var in vars_by_seg.items():
            result = dep_graph.ar.length_system.solve_expr(
                _length_system_symbol(seg),
                include_support=self._want_premise_support(),
            )
            if result.value is not None:
                val = sp.simplify(result.value)
                if not val.free_symbols and self._is_positive_real_expr(val):
                    seg_values[seg] = val

        inserted += self._propagate_symbolic_length_values(
            goal=goal,
            seg_values=seg_values,
            dependencies=[],
            debug=debug,
        )

        length_feedback_inserted: list[str] = []
        length_syms = sorted(relevant_length_symbols, key=lambda s: s.name)
        for i, s1 in enumerate(length_syms):
            for s2 in length_syms[i + 1 :]:
                result = dep_graph.ar.length_system.solve_expr(
                    sp.simplify(s1 - s2),
                    include_support=self._want_premise_support(),
                )
                if result.value is None or sp.simplify(result.value) != 0:
                    continue
                p1 = self._symbol_support_points(s1)
                p2 = self._symbol_support_points(s2)
                if len(p1) != 2 or len(p2) != 2:
                    continue
                tokens = ("cong", p1[0], p1[1], p2[0], p2[1])
                if self._insert_algebraic_feedback_statement(
                    goal=goal,
                    tokens=tokens,
                    dependencies=list(result.dependencies),
                    debug=debug,
                ):
                    inserted += 1
                    length_feedback_inserted.append(" ".join(tokens))

        inferred = dep_graph.ar.angle3_system.infer_simple_facts(dep_graph, relevant_angle_keys)
        angle_feedback_inserted: list[str] = []
        for tokens, deps in inferred:
            if self._insert_algebraic_feedback_statement(
                goal=goal,
                tokens=tokens,
                dependencies=list(deps),
                debug=debug,
            ):
                inserted += 1
                angle_feedback_inserted.append(" ".join(tokens))

        area_feedback_inserted: list[str] = []
        area_syms = sorted(
            {
                dep_graph.ar.area3_system.symbol_for_names(*key)
                for key in relevant_area_keys
            },
            key=lambda s: s.name,
        )
        for i, s1 in enumerate(area_syms):
            for s2 in area_syms[i + 1 :]:
                result = dep_graph.ar.area3_system.system.solve_expr(
                    sp.simplify(s1 - s2),
                    include_support=self._want_premise_support(),
                )
                if result.value is None or sp.simplify(result.value) != 0:
                    continue
                p1 = self._symbol_support_points(s1)
                p2 = self._symbol_support_points(s2)
                if len(p1) != 3 or len(p2) != 3:
                    continue
                tokens = ("teqarea", p1[0], p1[1], p1[2], p2[0], p2[1], p2[2])
                if self._insert_algebraic_feedback_statement(
                    goal=goal,
                    tokens=tokens,
                    dependencies=list(result.dependencies),
                    debug=debug,
                ):
                    inserted += 1
                    area_feedback_inserted.append(" ".join(tokens))

        if length_feedback_inserted:
            debug["length_system_feedback_inserted"] = length_feedback_inserted
        if angle_feedback_inserted:
            debug["angle_system_feedback_inserted"] = angle_feedback_inserted
        if area_feedback_inserted:
            debug["area_system_feedback_inserted"] = area_feedback_inserted
        return inserted

    def _propagate_symbolic_angle_facts(
        self,
        *,
        goal: Statement,
        relevant_names: set[str],
        debug: dict[str, Any],
        max_rounds: int = 2,
    ) -> int:
        if not self.allow_symbolic_feedback:
            return 0
        dep_graph = self.proof_state.dep_graph
        inserted_total = 0
        all_inserted: list[str] = []
        round_logs: list[dict[str, Any]] = []
        for _ in range(max_rounds):
            angle_keys = self._collect_relevant_angle_keys(relevant_names)
            inferred = dep_graph.ar.angle3_system.infer_simple_facts(dep_graph, angle_keys)
            inserted_round = 0
            inserted_tokens: list[str] = []
            for tokens, deps in inferred:
                if self._insert_algebraic_feedback_statement(
                    goal=goal,
                    tokens=tokens,
                    dependencies=list(deps),
                    debug=debug,
                ):
                    inserted_round += 1
                    inserted_tokens.append(" ".join(tokens))
            round_logs.append(
                {
                    "candidate_angle_keys": [
                        "__".join(key) for key in sorted(angle_keys)
                    ],
                    "inserted": inserted_tokens,
                }
            )
            inserted_total += inserted_round
            all_inserted.extend(inserted_tokens)
            if inserted_round == 0:
                break
        if round_logs:
            debug["angle_feedback_rounds"] = round_logs
        if all_inserted:
            debug["angle_feedback_inserted_predicates"] = all_inserted
        return inserted_total

    def _solve_lcompute(self, goal: Statement) -> NumericSolveResult:
        if self.config.get("use_length_closure", True):
            return self._solve_lcompute_via_length_closure(goal)
        return self._solve_lcompute_legacy(goal)

    def _solve_lcompute_via_length_closure(self, goal: Statement) -> NumericSolveResult:
        from newclid.algebraic_reasoning.closures.length_closure import (
            LengthClosureContext,
            run_length_closure,
        )

        relevant_names = self._collect_relevant_point_names(goal)
        result = run_length_closure(
            LengthClosureContext(
                goal=goal,
                solver=self,
                proof_state=self.proof_state,
                dep_graph=self.proof_state.dep_graph,
                relevant_names=relevant_names,
                config=self.config,
                debug_enabled=self.debug_enabled,
            )
        )
        if result.debug.get("solved") and result.target_value is not None:
            a, b = goal.args
            debug = dict(result.debug)
            dependencies = list(result.dependency.why) if result.dependency and result.dependency.why else []
            return self._finalize_lcompute_selected_solution(
                goal=goal,
                target_seg=_seg_key(a, b),
                selected_expr=sp.simplify(result.target_value),
                dependencies=dependencies,
                debug=debug,
            )
        if not result.debug.get("solved"):
            if not self.config.get("lcompute_legacy_fallback", False):
                debug = dict(result.debug)
                debug["lcompute_legacy_fallback"] = {
                    "enabled": False,
                    "reason": "disabled_by_default_after_length_closure",
                }
                if result.blockers and "closure_blockers" not in debug:
                    debug["closure_blockers"] = result.blockers
                return NumericSolveResult(
                    inserted_statement=result.inserted_statement,
                    dependency=result.dependency,
                    debug=debug,
                )
            legacy = self._solve_lcompute_legacy(goal)
            legacy_debug = dict(legacy.debug)
            pending_formula_hints = list(result.debug.get("pending_formula_hints") or [])
            if pending_formula_hints:
                legacy_debug["pending_formula_hints"] = pending_formula_hints
            closure_relations = list(result.debug.get("target_local_relations") or [])
            if closure_relations:
                merged_relations = list(closure_relations)
                for relation in legacy_debug.get("target_local_relations") or []:
                    if relation not in merged_relations:
                        merged_relations.append(relation)
                legacy_debug["target_local_relations"] = merged_relations
                legacy_debug["target_in_length_system"] = True
            legacy_debug["length_closure"] = {
                "path": "attempted_before_legacy_fallback",
                "closure_debug": result.debug,
                "closure_blockers": result.blockers,
            }
            return NumericSolveResult(
                inserted_statement=legacy.inserted_statement,
                dependency=legacy.dependency,
                debug=legacy_debug,
            )
        return NumericSolveResult(
            inserted_statement=result.inserted_statement,
            dependency=result.dependency,
            debug=result.debug,
        )

    def _solve_lcompute_legacy(self, goal: Statement) -> NumericSolveResult:
        a, b = goal.args
        target_seg = _seg_key(a, b)
        dep_graph = self.proof_state.dep_graph

        # Fast path: goal already checkable via existing AR pipeline.
        if goal.check():
            dep = goal.why()
            return NumericSolveResult(
                inserted_statement=dep.statement if dep else None,
                dependency=dep,
                debug={"goal": goal.to_str(), "path": "existing-check", "solved": True},
            )

        if sp is None and self.use_sympy:
            return NumericSolveResult(
                inserted_statement=None,
                dependency=None,
                debug={"goal": goal.to_str(), "error": "sympy not available", "solved": False},
            )

        equations = []
        nonlinear_equations = []
        dependencies: list[Statement] = []
        equation_dependency_lists: list[list[Statement]] = []
        vars_by_seg: dict[tuple[str, str], Any] = {}
        equation_index_by_text: dict[str, int] = {}
        equation_index_by_fingerprint: dict[str, int] = {}
        coll_triples: list[tuple[Point, Point, Point, Statement]] = []
        para_stmts: list[Statement] = []
        angle_bisector_stmts: list[Statement] = []
        shape_stmts: list[Statement] = []
        circle_stmts: list[Statement] = []
        equation_metadata: list[dict[str, Any]] = []
        equation_count_by_rule: dict[str, int] = defaultdict(int)
        skip_logs: list[dict[str, Any]] = []
        relevant_names = self._collect_relevant_point_names(goal)
        pre_debug: dict[str, Any] = {}
        formal_input_filter_memo: dict[Statement, bool] = {}

        self._propagate_symbolic_angle_facts(
            goal=goal,
            relevant_names=relevant_names,
            debug=pre_debug,
        )

        segment_parent: dict[tuple[str, str], tuple[str, str]] = {}

        def seg_name_key(seg: tuple[str, str]) -> tuple[Any, Any]:
            return (Predicate.custom_key(seg[0]), Predicate.custom_key(seg[1]))

        def register_seg(seg: tuple[str, str]) -> tuple[str, str]:
            canonical = tuple(sorted(seg, key=Predicate.custom_key))
            segment_parent.setdefault(canonical, canonical)
            return canonical

        def canonical_seg(seg: tuple[str, str]) -> tuple[str, str]:
            seg = register_seg(seg)
            parent = segment_parent[seg]
            if parent != seg:
                parent = canonical_seg(parent)
                segment_parent[seg] = parent
            return parent

        def union_seg(left: tuple[str, str], right: tuple[str, str]) -> None:
            left_root = canonical_seg(left)
            right_root = canonical_seg(right)
            if left_root == right_root:
                return
            if seg_name_key(left_root) <= seg_name_key(right_root):
                segment_parent[right_root] = left_root
            else:
                segment_parent[left_root] = right_root

        def get_var(seg: tuple[str, str]):
            seg = canonical_seg(seg)
            if seg not in vars_by_seg:
                vars_by_seg[seg] = sp.Symbol(f"L_{seg[0]}_{seg[1]}")
            return vars_by_seg[seg]

        def get_ang_var(a0: Point, b0: Point, c0: Point):
            return dep_graph.ar.angle3_system.symbol_for_points(a0, b0, c0)

        def log_skip(rule_name: str, reason: str, context: Optional[dict[str, Any]] = None):
            if not self.debug_enabled:
                return
            row = {"rule_name": rule_name, "skip_reason": reason}
            if context:
                row["context"] = context
            skip_logs.append(row)

        def add_eq(
            eq,
            *,
            rule_name: str,
            source_predicates: list[str],
            dependency_stmts: list[Statement],
        ):
            if _is_boolean_relation(eq) or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
                log_skip(
                    rule_name,
                    "non_equation_relation",
                    {
                        "equation": str(eq),
                        "dependencies": [s.to_str() for s in dependency_stmts],
                    },
                )
                return
            eq = sp.Eq(
                canonicalize_length_expr(eq.lhs),
                canonicalize_length_expr(eq.rhs),
            )
            unique_deps = list(dict.fromkeys(dependency_stmts))
            eq_text = str(eq)
            fingerprint = ""
            if sp is not None:
                try:
                    fingerprint = equation_fingerprint(eq)
                except Exception:
                    fingerprint = ""
            existing_idx = None
            if fingerprint:
                existing_idx = equation_index_by_fingerprint.get(fingerprint)
            if existing_idx is None:
                existing_idx = equation_index_by_text.get(eq_text)
            if existing_idx is not None:
                prior_deps = equation_dependency_lists[existing_idx]
                merged_deps = list(dict.fromkeys(prior_deps + unique_deps))
                equation_dependency_lists[existing_idx] = merged_deps
                meta = equation_metadata[existing_idx]
                meta["dependencies"] = [s.to_str() for s in merged_deps]
                meta["source_predicates"] = list(
                    dict.fromkeys(list(meta.get("source_predicates", [])) + source_predicates)
                )
                alt_rules = list(meta.get("alternate_rule_names", []))
                if rule_name != meta.get("rule_name") and rule_name not in alt_rules:
                    alt_rules.append(rule_name)
                    meta["alternate_rule_names"] = alt_rules
                for dep in unique_deps:
                    if dep not in dependencies:
                        dependencies.append(dep)
                return
            equations.append(eq)
            if getattr(eq, "free_symbols", None):
                try:
                    p = sp.Poly(eq.lhs - eq.rhs, *sorted(eq.free_symbols, key=lambda s: s.name))
                    if p.total_degree() > 1:
                        nonlinear_equations.append(eq)
                except Exception:
                    nonlinear_equations.append(eq)
            dependencies.extend(unique_deps)
            equation_dependency_lists.append(unique_deps)
            equation_metadata.append(
                {
                    "rule_name": rule_name,
                    "source_predicates": source_predicates,
                    "equation": eq_text,
                    "dependencies": [s.to_str() for s in unique_deps],
                }
            )
            equation_index_by_text[eq_text] = len(equations) - 1
            if fingerprint:
                equation_index_by_fingerprint[fingerprint] = len(equations) - 1
            equation_count_by_rule[rule_name] += 1

        def stmt_dep_list(stmt: Statement) -> list[Statement]:
            return [stmt]

        def names_to_points(*names: str) -> Optional[tuple[Point, ...]]:
            out = []
            for name in names:
                p = self.proof_state.symbols_graph.name2node.get(name)
                if not isinstance(p, Point):
                    return None
                out.append(p)
            return tuple(out)

        def is_relevant_points(*points: Point) -> bool:
            return all(p.name in relevant_names for p in points)

        def is_relevant_stmt(stmt: Statement) -> bool:
            return self._stmt_usable_as_length_input(
                stmt,
                relevant_names,
                formal_input_filter_memo,
            )

        def maybe_equal_length_affine_pair(
            terms: tuple[Any, ...], const: Any
        ) -> Optional[tuple[tuple[str, str], tuple[str, str]]]:
            if len(terms) != 2:
                return None
            if sp is not None:
                try:
                    if sp.simplify(const) != 0:
                        return None
                except Exception:
                    return None
            else:
                try:
                    if float(const) != 0.0:
                        return None
                except Exception:
                    return None
            t0, t1 = terms
            if (
                (affine_coeff_is_local(t0.coeff, 1) and affine_coeff_is_local(t1.coeff, -1))
                or (affine_coeff_is_local(t0.coeff, -1) and affine_coeff_is_local(t1.coeff, 1))
            ):
                return (_seg_key(t0.p, t0.q), _seg_key(t1.p, t1.q))
            return None

        def build_length_union_find() -> None:
            for stmt in dep_graph.hyper_graph.keys():
                if not is_relevant_stmt(stmt):
                    continue
                name = stmt.predicate.NAME
                args = stmt.args
                if name == "cong" and len(args) >= 4:
                    p0, p1, p2, p3 = args[:4]
                    union_seg(_seg_key(p0, p1), _seg_key(p2, p3))
                elif name == "circle" and len(args) >= 3:
                    center = args[0]
                    members = [point for point in args[1:] if point.name in relevant_names]
                    if center.name not in relevant_names or len(members) < 2:
                        continue
                    base_seg = _seg_key(center, members[0])
                    for point in members[1:]:
                        union_seg(base_seg, _seg_key(center, point))
                elif name == "length_affine":
                    maybe_pair = maybe_equal_length_affine_pair(args[0], args[1])
                    if maybe_pair is None:
                        continue
                    left_seg, right_seg = maybe_pair
                    if not set(left_seg + right_seg).issubset(relevant_names):
                        continue
                    union_seg(left_seg, right_seg)

        def canonicalize_length_expr(expr):
            if sp is None:
                return expr
            subs: dict[Any, Any] = {}
            for sym in getattr(expr, "free_symbols", set()):
                name = getattr(sym, "name", "")
                if not name.startswith("LEN__"):
                    continue
                parts = name.split("__")
                if len(parts) != 3:
                    continue
                canonical = get_var((parts[1], parts[2]))
                if canonical != sym:
                    subs[sym] = canonical
            return sp.simplify(expr.subs(subs)) if subs else expr

        def ensure_numeric_stmt(tokens: tuple[str, ...]) -> Optional[Statement]:
            stmt = Statement.from_tokens(tokens, dep_graph)
            if stmt is None or not stmt.check_numerical():
                return None
            if stmt not in dep_graph.hyper_graph:
                try:
                    Dependency.mk(stmt, NUMERICAL_CHECK, tuple()).add()
                except Exception:
                    return None
            return stmt

        def canonical_angle_names_local(
            left_name: str, vertex_name: str, right_name: str
        ) -> tuple[str, str, str]:
            if Predicate.compare(left_name, right_name) <= 0:
                return (left_name, vertex_name, right_name)
            return (right_name, vertex_name, left_name)

        def affine_coeff_is_local(value: Any, target: int) -> bool:
            if sp is None:
                try:
                    return float(value) == float(target)
                except Exception:
                    return False
            try:
                return sp.simplify(value - target) == 0
            except Exception:
                return False

        build_length_union_find()

        # Fast path through the canonical affine length system.
        length_query = dep_graph.ar.length_system.solve_expr(
            _length_system_symbol(target_seg),
            include_support=self._want_premise_support(),
        )
        if length_query.value is not None:
            candidate = sp.simplify(length_query.value)
            if not candidate.free_symbols and self._is_positive_real_expr(candidate):
                debug = {
                    "goal": goal.to_str(),
                    "goal_type": "lcompute",
                    "method": "length_system_affine_query",
                    "answer": _length_token(candidate),
                    "answer_type": "exact_symbolic",
                    "dependencies": [st.to_str() for st in length_query.dependencies],
                    "solved": True,
                }
                self._mark_strict(debug, True)
                if self._want_premise_support():
                    debug.update(
                        {
                            "support_equation_keys": list(length_query.support_equation_keys),
                            "support_dependencies": [
                                st.to_str() for st in length_query.support_dependencies
                            ],
                        }
                    )
                    all_records = dep_graph.ar.length_system.equations_by_key
                    support_metadata = [
                        {
                            "equation_key": key,
                            "equation": str(all_records[key].eq),
                            "rule_name": all_records[key].source_rule,
                            "source_predicates": list(all_records[key].source_predicates),
                            "dependencies": [st.to_str() for st in all_records[key].dependencies],
                        }
                        for key in length_query.support_equation_keys
                        if key in all_records
                    ]
                    debug["support_equation_metadata"] = support_metadata
                    debug["primary_equation_metadata"] = self._primary_support_metadata(support_metadata)
                return self._finalize_lcompute_selected_solution(
                    goal=goal,
                    target_seg=target_seg,
                    selected_expr=candidate,
                    dependencies=list(length_query.dependencies),
                    debug=debug,
                )

        # Pre-index statements used by multi-statement rules.
        relevant_perp: list[Statement] = []
        relevant_midp: list[Statement] = []
        relevant_trig: list[Statement] = []
        relevant_angle3_const: list[Statement] = []
        relevant_angle3_eq: list[Statement] = []
        relevant_angle3_supp: list[Statement] = []
        relevant_angle3_affine: list[Statement] = []
        synthetic_angle3_eq: list[
            tuple[tuple[str, str, str], tuple[str, str, str], list[Statement]]
        ] = []
        synthetic_angle3_supp: list[
            tuple[tuple[str, str, str], tuple[str, str, str], list[Statement]]
        ] = []
        trig_candidates: list[tuple[Any, list[Statement]]] = []
        angle_relation_candidates: set[tuple[str, str, str]] = set()
        has_diameter_hint: set[tuple[str, str]] = set()

        for st in dep_graph.hyper_graph.keys():
            if not is_relevant_stmt(st):
                continue
            n = st.predicate.NAME
            if n == "perp":
                relevant_perp.append(st)
            elif n == "midp":
                relevant_midp.append(st)
            elif n in {"cosconst", "sinconst", "tanconst"}:
                relevant_trig.append(st)
            elif n == "angle3_const":
                relevant_angle3_const.append(st)
            elif n == "angle3_eq":
                relevant_angle3_eq.append(st)
                a0, b0, c0, d0, e0, f0 = st.args
                angle_relation_candidates.add(
                    tuple(sorted((a0.name, c0.name), key=_name_key)) + (b0.name,)
                )
                angle_relation_candidates.add(
                    tuple(sorted((d0.name, f0.name), key=_name_key)) + (e0.name,)
                )
            elif n == "angle3_supp":
                relevant_angle3_supp.append(st)
                a0, b0, c0, d0, e0, f0 = st.args
                angle_relation_candidates.add(
                    tuple(sorted((a0.name, c0.name), key=_name_key)) + (b0.name,)
                )
                angle_relation_candidates.add(
                    tuple(sorted((d0.name, f0.name), key=_name_key)) + (e0.name,)
                )
            elif n == "angle3_affine":
                relevant_angle3_affine.append(st)
                terms, _const = st.args
                for term in terms:
                    angle_relation_candidates.add(
                        tuple(sorted((term.a.name, term.c.name), key=_name_key))
                        + (term.b.name,)
                    )

        for affine_stmt in relevant_angle3_affine:
            terms, const = affine_stmt.args
            if len(terms) != 2:
                continue
            if sp is not None:
                const_ok_zero = sp.simplify(const) == 0
                const_ok_minus_one = sp.simplify(const + 1) == 0
                const_ok_plus_one = sp.simplify(const - 1) == 0
            else:
                try:
                    const_ok_zero = float(const) == 0.0
                    const_ok_minus_one = float(const) == -1.0
                    const_ok_plus_one = float(const) == 1.0
                except Exception:
                    continue
            t0, t1 = terms
            k0 = canonical_angle_names_local(t0.a.name, t0.b.name, t0.c.name)
            k1 = canonical_angle_names_local(t1.a.name, t1.b.name, t1.c.name)
            c0 = t0.coeff
            c1 = t1.coeff
            if (
                const_ok_zero
                and (
                    (affine_coeff_is_local(c0, 1) and affine_coeff_is_local(c1, -1))
                    or (affine_coeff_is_local(c0, -1) and affine_coeff_is_local(c1, 1))
                )
            ):
                synthetic_angle3_eq.append((k0, k1, [affine_stmt]))
            elif (
                (
                    (affine_coeff_is_local(c0, 1) and affine_coeff_is_local(c1, 1) and const_ok_minus_one)
                    or (affine_coeff_is_local(c0, -1) and affine_coeff_is_local(c1, -1) and const_ok_plus_one)
                )
            ):
                synthetic_angle3_supp.append((k0, k1, [affine_stmt]))

        right_triangles: list[tuple[Point, Point, Point, Statement]] = []
        perp_candidates: list[tuple[Statement, Statement]] = [
            (perp_stmt, perp_stmt) for perp_stmt in relevant_perp
        ]
        for args in iter_strict_line_relation_candidates(dep_graph, "perp"):
            stmt = Statement.from_tokens(("perp",) + args, dep_graph)
            if stmt is None:
                continue
            a, b, c, d = stmt.args[:4]
            equivalent = (
                stmt
                if stmt in dep_graph.hyper_graph
                else find_strict_line_relation_equivalent(dep_graph, "perp", a, b, c, d)
            )
            if equivalent is None:
                continue
            perp_candidates.append((stmt, equivalent))
        seen_right_triangles: set[tuple[str, str, str]] = set()
        for perp_stmt, dep_stmt in perp_candidates:
            tri = self._right_triangle_from_perp(perp_stmt)
            if tri is None:
                log_skip("pythagorean", "perp_without_shared_vertex", {"perp": perp_stmt.to_str()})
                continue
            v, p, q = tri
            if not is_relevant_points(v, p, q):
                continue
            if not (dep_graph.has_visible_segment(v, p) and dep_graph.has_visible_segment(v, q)):
                continue
            key = (
                v.name,
                min(p.name, q.name, key=_name_key),
                max(p.name, q.name, key=_name_key),
            )
            if key in seen_right_triangles:
                continue
            seen_right_triangles.add(key)
            right_triangles.append((v, p, q, dep_stmt))

        trig_candidate_keys: set[tuple[Any, ...]] = set()

        def add_trig_candidate(
            pred_name: str,
            x_name: str,
            y_name: str,
            z_name: str,
            value: Any,
            deps: list[Statement],
        ) -> None:
            if _is_degenerate_trig_value(pred_name, value):
                return
            points = names_to_points(x_name, y_name, z_name)
            if points is None or len(points) != 3:
                return
            stmt = _TrigCandidateStatement(pred_name, points[0], points[1], points[2], value)
            key = (
                pred_name,
                stmt.args[0].name,
                stmt.args[1].name,
                stmt.args[2].name,
                *_trig_value_key(value),
            )
            if key in trig_candidate_keys:
                return
            trig_candidate_keys.add(key)
            trig_candidates.append((stmt, deps))

        active_right_triangle_angle_keys: set[tuple[str, str, str]] = set()
        for v, p, q, _perp_stmt in right_triangles:
            active_right_triangle_angle_keys.add(
                canonical_angle_names_local(v.name, p.name, q.name)
            )
            active_right_triangle_angle_keys.add(
                canonical_angle_names_local(v.name, q.name, p.name)
            )

        for angle_stmt in relevant_angle3_const:
            x, y, z, angle = angle_stmt.args
            base_key = canonical_angle_names_local(x.name, y.name, z.name)
            angle_relation_candidates.add(base_key)
            if base_key not in active_right_triangle_angle_keys:
                continue
            for pred_name, trig_value in _angle_trig_values(angle):
                add_trig_candidate(pred_name, x.name, y.name, z.name, trig_value, [angle_stmt])

        for trig_stmt in relevant_trig:
            x, y, z, rv = trig_stmt.args
            if _is_degenerate_trig_value(trig_stmt.predicate.NAME, rv):
                continue
            base_key = canonical_angle_names_local(x.name, y.name, z.name)
            angle_relation_candidates.add(base_key)
            add_trig_candidate(
                trig_stmt.predicate.NAME,
                x.name,
                y.name,
                z.name,
                rv,
                [trig_stmt],
            )
            if base_key not in active_right_triangle_angle_keys:
                continue
            for p in dep_graph.symbols_graph.nodes_of_type(Point):
                if p.name not in relevant_names or p.name in {x.name, y.name, z.name}:
                    continue
                for side in ("left", "right"):
                    source = x if side == "left" else z
                    same = ensure_numeric_stmt(
                        ("same_ray", source.name, y.name, p.name)
                    )
                    opp = ensure_numeric_stmt(("opp_ray", source.name, y.name, p.name))
                    alias_names = (
                        (p.name, y.name, z.name)
                        if side == "left"
                        else (x.name, y.name, p.name)
                    )
                    if same is not None:
                        add_trig_candidate(
                            trig_stmt.predicate.NAME,
                            alias_names[0],
                            alias_names[1],
                            alias_names[2],
                            rv,
                            [trig_stmt, same],
                        )
                    if opp is not None:
                        alias_value = rv
                        if trig_stmt.predicate.NAME in {"cosconst", "tanconst"}:
                            alias_value = -rv
                        add_trig_candidate(
                            trig_stmt.predicate.NAME,
                            alias_names[0],
                            alias_names[1],
                            alias_names[2],
                            alias_value,
                            [trig_stmt, opp],
                        )
            for eq_stmt in relevant_angle3_eq:
                a0, b0, c0, d0, e0, f0 = eq_stmt.args
                left_key = canonical_angle_names_local(a0.name, b0.name, c0.name)
                right_key = canonical_angle_names_local(d0.name, e0.name, f0.name)
                if base_key == left_key:
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        d0.name,
                        e0.name,
                        f0.name,
                        rv,
                        [trig_stmt, eq_stmt],
                    )
                elif base_key == right_key:
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        a0.name,
                        b0.name,
                        c0.name,
                        rv,
                        [trig_stmt, eq_stmt],
                    )
            for left_key, right_key, rel_deps in synthetic_angle3_eq:
                if base_key == left_key:
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        right_key[0],
                        right_key[1],
                        right_key[2],
                        rv,
                        [trig_stmt] + rel_deps,
                    )
                elif base_key == right_key:
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        left_key[0],
                        left_key[1],
                        left_key[2],
                        rv,
                        [trig_stmt] + rel_deps,
                    )
            for supp_stmt in relevant_angle3_supp:
                a0, b0, c0, d0, e0, f0 = supp_stmt.args
                left_key = canonical_angle_names_local(a0.name, b0.name, c0.name)
                right_key = canonical_angle_names_local(d0.name, e0.name, f0.name)
                if base_key == left_key:
                    alias_value = rv
                    if trig_stmt.predicate.NAME in {"cosconst", "tanconst"}:
                        alias_value = -rv
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        d0.name,
                        e0.name,
                        f0.name,
                        alias_value,
                        [trig_stmt, supp_stmt],
                    )
                elif base_key == right_key:
                    alias_value = rv
                    if trig_stmt.predicate.NAME in {"cosconst", "tanconst"}:
                        alias_value = -rv
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        a0.name,
                        b0.name,
                        c0.name,
                        alias_value,
                        [trig_stmt, supp_stmt],
                    )
            for left_key, right_key, rel_deps in synthetic_angle3_supp:
                if base_key == left_key:
                    alias_value = rv
                    if trig_stmt.predicate.NAME in {"cosconst", "tanconst"}:
                        alias_value = -rv
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        right_key[0],
                        right_key[1],
                        right_key[2],
                        alias_value,
                        [trig_stmt] + rel_deps,
                    )
                elif base_key == right_key:
                    alias_value = rv
                    if trig_stmt.predicate.NAME in {"cosconst", "tanconst"}:
                        alias_value = -rv
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        left_key[0],
                        left_key[1],
                        left_key[2],
                        alias_value,
                        [trig_stmt] + rel_deps,
                    )
            for affine_stmt in relevant_angle3_affine:
                terms, const = affine_stmt.args
                if len(terms) != 2:
                    continue
                if sp is not None:
                    if sp.simplify(const) != 0:
                        continue
                else:
                    try:
                        if float(const) != 0.0:
                            continue
                    except Exception:
                        continue
                t0, t1 = terms
                k0 = canonical_angle_names_local(t0.a.name, t0.b.name, t0.c.name)
                k1 = canonical_angle_names_local(t1.a.name, t1.b.name, t1.c.name)
                c0 = t0.coeff
                c1 = t1.coeff
                if not (
                    (affine_coeff_is_local(c0, 1) and affine_coeff_is_local(c1, -1))
                    or (affine_coeff_is_local(c0, -1) and affine_coeff_is_local(c1, 1))
                ):
                    continue
                if base_key == k0:
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        t1.a.name,
                        t1.b.name,
                        t1.c.name,
                        rv,
                        [trig_stmt, affine_stmt],
                    )
                elif base_key == k1:
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        t0.a.name,
                        t0.b.name,
                        t0.c.name,
                        rv,
                        [trig_stmt, affine_stmt],
                    )
            for cand in sorted(angle_relation_candidates):
                if cand == base_key:
                    continue
                eq_stmt = Statement.from_tokens(
                    (
                        "angle3_eq",
                        base_key[0],
                        base_key[1],
                        base_key[2],
                        cand[0],
                        cand[1],
                        cand[2],
                    ),
                    dep_graph,
                )
                if eq_stmt is not None and eq_stmt.check():
                    eq_dep = eq_stmt.why()
                    deps = [trig_stmt]
                    if eq_dep is not None:
                        deps.extend(eq_dep.why or (eq_dep.statement,))
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        cand[0],
                        cand[1],
                        cand[2],
                        rv,
                        deps,
                    )
                    continue
                supp_stmt = Statement.from_tokens(
                    (
                        "angle3_supp",
                        base_key[0],
                        base_key[1],
                        base_key[2],
                        cand[0],
                        cand[1],
                        cand[2],
                    ),
                    dep_graph,
                )
                if supp_stmt is not None and supp_stmt.check():
                    alias_value = rv
                    if trig_stmt.predicate.NAME in {"cosconst", "tanconst"}:
                        alias_value = -rv
                    supp_dep = supp_stmt.why()
                    deps = [trig_stmt]
                    if supp_dep is not None:
                        deps.extend(supp_dep.why or (supp_dep.statement,))
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        cand[0],
                        cand[1],
                        cand[2],
                        alias_value,
                        deps,
                    )

        def convert_length_system_expr(expr):
            if sp is None:
                return expr
            subs: dict[Any, Any] = {}
            for sym in getattr(expr, "free_symbols", set()):
                name = getattr(sym, "name", "")
                if not name.startswith("LEN__"):
                    continue
                parts = name.split("__")
                if len(parts) != 3:
                    continue
                subs[sym] = get_var((parts[1], parts[2]))
            return sp.simplify(expr.subs(subs)) if subs else expr

        for record in dep_graph.ar.length_system.equations_by_key.values():
            eq = record.eq
            if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
                continue
            all_seg_names: set[str] = set()
            unsupported = False
            for sym in getattr(eq, "free_symbols", set()):
                name = getattr(sym, "name", "")
                if not name.startswith("LEN__"):
                    unsupported = True
                    break
                parts = name.split("__")
                if len(parts) != 3:
                    unsupported = True
                    break
                all_seg_names.update((parts[1], parts[2]))
            if unsupported or (all_seg_names and not all(n in relevant_names for n in all_seg_names)):
                continue
            add_eq(
                sp.Eq(
                    convert_length_system_expr(eq.lhs),
                    convert_length_system_expr(eq.rhs),
                ),
                rule_name=record.source_rule or "length_affine_system",
                source_predicates=list(record.source_predicates),
                dependency_stmts=list(record.dependencies),
            )

        # Build equations from current proof state.
        for stmt, _dep in dep_graph.hyper_graph.items():
            if not is_relevant_stmt(stmt):
                continue
            name = stmt.predicate.NAME
            args = stmt.args

            if name == "lconst":
                p, q, v = args
                seg = _seg_key(p, q)
                add_eq(
                    sp.Eq(
                        get_var(seg),
                        _length_expr(v),
                    ),
                    rule_name="lconst",
                    source_predicates=["lconst"],
                    dependency_stmts=stmt_dep_list(stmt),
                )
            elif name == "l2const":
                p, q, v = args
                seg = _seg_key(p, q)
                add_eq(
                    sp.Eq(
                        get_var(seg) ** 2,
                        _length_expr(v),
                    ),
                    rule_name="l2const",
                    source_predicates=["l2const"],
                    dependency_stmts=stmt_dep_list(stmt),
                )
            elif name == "cong":
                if len(args) >= 4:
                    p0, p1, p2, p3 = args[:4]
                    seg1 = _seg_key(p0, p1)
                    seg2 = _seg_key(p2, p3)
                    add_eq(
                        sp.Eq(get_var(seg1), get_var(seg2)),
                        rule_name="cong",
                        source_predicates=["cong"],
                        dependency_stmts=stmt_dep_list(stmt),
                    )
            elif name == "length_affine":
                terms, const = args
                expr = sp.simplify(const)
                term_count = 0
                for term in terms:
                    if not is_relevant_points(term.p, term.q):
                        continue
                    expr += sp.simplify(term.coeff) * get_var(_seg_key(term.p, term.q))
                    term_count += 1
                if term_count:
                    add_eq(
                        sp.Eq(expr, 0),
                        rule_name="length_affine",
                        source_predicates=["length_affine"],
                        dependency_stmts=stmt_dep_list(stmt),
                    )
            elif name == "angle3_affine":
                terms, const = args
                expr = sp.simplify(const)
                term_count = 0
                for term in terms:
                    if not is_relevant_points(term.a, term.b, term.c):
                        continue
                    expr += sp.simplify(term.coeff) * get_ang_var(term.a, term.b, term.c)
                    term_count += 1
                if term_count:
                    add_eq(
                        sp.Eq(expr, 0),
                        rule_name="angle3_affine",
                        source_predicates=["angle3_affine"],
                        dependency_stmts=stmt_dep_list(stmt),
                    )
            elif name == "area3_affine":
                expr, extra_deps, reason = dep_graph.ar.area3_system.build_formula_affine_expr(stmt)
                if expr is None:
                    log_skip(
                        "area3_affine_formula",
                        reason or "missing_area_formula",
                        {"statement": stmt.to_str()},
                    )
                else:
                    deps = [stmt]
                    for dep_stmt in extra_deps:
                        if dep_stmt not in deps:
                            deps.append(dep_stmt)
                    add_eq(
                        sp.Eq(expr, 0),
                        rule_name="area3_affine_formula",
                        source_predicates=["area3_affine"],
                        dependency_stmts=deps,
                    )
            elif name == "rconst":
                p0, p1, p2, p3, r = args
                seg1 = _seg_key(p0, p1)
                seg2 = _seg_key(p2, p3)
                rf = sp.Rational(r.numerator, r.denominator)
                add_eq(
                    sp.Eq(get_var(seg1), rf * get_var(seg2)),
                    rule_name="rconst",
                    source_predicates=["rconst"],
                    dependency_stmts=stmt_dep_list(stmt),
                )
            elif name == "r2const":
                p0, p1, p2, p3, r2 = args
                seg1 = _seg_key(p0, p1)
                seg2 = _seg_key(p2, p3)
                rf = sp.Rational(r2.numerator, r2.denominator)
                add_eq(
                    sp.Eq(get_var(seg1) ** 2, rf * (get_var(seg2) ** 2)),
                    rule_name="r2const",
                    source_predicates=["r2const"],
                    dependency_stmts=stmt_dep_list(stmt),
                )
            elif name == "eqratio":
                if len(args) >= 8:
                    a0, a1, b0, b1, c0, c1, d0, d1 = args[:8]
                    s1 = _seg_key(a0, a1)
                    s2 = _seg_key(b0, b1)
                    s3 = _seg_key(c0, c1)
                    s4 = _seg_key(d0, d1)
                    add_eq(
                        sp.Eq(get_var(s1) * get_var(s4), get_var(s2) * get_var(s3)),
                        rule_name="eqratio",
                        source_predicates=["eqratio"],
                        dependency_stmts=stmt_dep_list(stmt),
                    )
            elif name == "midp":
                m, p, q = args
                spm = _seg_key(p, m)
                smq = _seg_key(m, q)
                spq = _seg_key(p, q)
                add_eq(
                    sp.Eq(get_var(spm), get_var(smq)),
                    rule_name="midp",
                    source_predicates=["midp"],
                    dependency_stmts=stmt_dep_list(stmt),
                )
                add_eq(
                    sp.Eq(get_var(spq), get_var(spm) + get_var(smq)),
                    rule_name="midp",
                    source_predicates=["midp"],
                    dependency_stmts=stmt_dep_list(stmt),
                )
            elif name == "coll":
                if len(args) == 3:
                    p, m, q = args
                    coll_triples.append((p, m, q, stmt))
            elif name == "para":
                if len(args) >= 4:
                    para_stmts.append(stmt)
            elif name == "angle_bisector":
                if len(args) >= 4:
                    angle_bisector_stmts.append(stmt)
            elif name == "shape":
                shape_stmts.append(stmt)
            elif name == "cosconst":
                p, q, r, v = args
                specialized = self._degenerate_cosconst_equations(
                    p,
                    q,
                    r,
                    v,
                    stmt,
                    ensure_numeric_stmt=ensure_numeric_stmt,
                    get_var=get_var,
                )
                if specialized:
                    for eq, special_rule, special_preds, deps in specialized:
                        add_eq(
                            eq,
                            rule_name=special_rule,
                            source_predicates=special_preds,
                            dependency_stmts=deps,
                        )
                else:
                    # cosine law in triangle p-q-r at angle pqr.
                    sqr = _seg_key(p, r)
                    spq = _seg_key(p, q)
                    sqr2 = _seg_key(q, r)
                    rv = _trig_value_expr(v)
                    add_eq(
                        sp.Eq(
                            get_var(sqr) ** 2,
                            get_var(spq) ** 2
                            + get_var(sqr2) ** 2
                            - 2 * get_var(spq) * get_var(sqr2) * rv,
                        ),
                        rule_name="cosine_law",
                        source_predicates=["cosconst"],
                        dependency_stmts=stmt_dep_list(stmt),
                    )
            elif name == "circle":
                if len(args) < 3:
                    log_skip("circle_radius", "insufficient_circle_points")
                    continue
                circle_stmts.append(stmt)
                o = args[0]
                p0 = args[1]
                for p1 in args[2:]:
                    if not is_relevant_points(o, p0, p1):
                        continue
                    add_eq(
                        sp.Eq(get_var(_seg_key(o, p0)), get_var(_seg_key(o, p1))),
                        rule_name="circle_radius",
                        source_predicates=["circle"],
                        dependency_stmts=stmt_dep_list(stmt),
                    )
            elif name in {"simtri", "simtrir"} and len(args) >= 6:
                a0, b0, c0, d0, e0, f0 = args[:6]
                sab = _seg_key(a0, b0)
                sbc = _seg_key(b0, c0)
                sca = _seg_key(c0, a0)
                sde = _seg_key(d0, e0)
                sef = _seg_key(e0, f0)
                sfd = _seg_key(f0, d0)
                add_eq(
                    sp.Eq(get_var(sab) * get_var(sef), get_var(sbc) * get_var(sde)),
                    rule_name=name,
                    source_predicates=[name],
                    dependency_stmts=stmt_dep_list(stmt),
                )
                add_eq(
                    sp.Eq(get_var(sbc) * get_var(sfd), get_var(sca) * get_var(sef)),
                    rule_name=name,
                    source_predicates=[name],
                    dependency_stmts=stmt_dep_list(stmt),
                )
            elif name in {"contri", "contrir"} and len(args) >= 6:
                a0, b0, c0, d0, e0, f0 = args[:6]
                add_eq(
                    sp.Eq(get_var(_seg_key(a0, b0)), get_var(_seg_key(d0, e0))),
                    rule_name=name,
                    source_predicates=[name],
                    dependency_stmts=stmt_dep_list(stmt),
                )
                add_eq(
                    sp.Eq(get_var(_seg_key(b0, c0)), get_var(_seg_key(e0, f0))),
                    rule_name=name,
                    source_predicates=[name],
                    dependency_stmts=stmt_dep_list(stmt),
                )
                add_eq(
                    sp.Eq(get_var(_seg_key(c0, a0)), get_var(_seg_key(f0, d0))),
                    rule_name=name,
                    source_predicates=[name],
                    dependency_stmts=stmt_dep_list(stmt),
                )

        # Add collinear segment-addition equations when we can confirm between numerically.
        for p, m, q, stmt in coll_triples:
            if _collinear_between(p, m, q):
                spm = _seg_key(p, m)
                smq = _seg_key(m, q)
                spq = _seg_key(p, q)
                add_eq(
                    sp.Eq(get_var(spq), get_var(spm) + get_var(smq)),
                    rule_name="coll_between",
                    source_predicates=["coll"],
                    dependency_stmts=stmt_dep_list(stmt),
                )
            elif _collinear_between(m, p, q):
                smp = _seg_key(m, p)
                spq = _seg_key(p, q)
                smq = _seg_key(m, q)
                add_eq(
                    sp.Eq(get_var(smq), get_var(smp) + get_var(spq)),
                    rule_name="coll_between",
                    source_predicates=["coll"],
                    dependency_stmts=stmt_dep_list(stmt),
                )
            elif _collinear_between(p, q, m):
                spq = _seg_key(p, q)
                sqm = _seg_key(q, m)
                spm = _seg_key(p, m)
                add_eq(
                    sp.Eq(get_var(spm), get_var(spq) + get_var(sqm)),
                    rule_name="coll_between",
                    source_predicates=["coll"],
                    dependency_stmts=stmt_dep_list(stmt),
                )
            else:
                log_skip(
                    "coll_between",
                    "between_not_confirmed",
                    {"coll": stmt.to_str()},
                )

        collinear_groups: list[tuple[set[str], Statement]] = [
            ({p.name, m.name, q.name}, stmt) for p, m, q, stmt in coll_triples
        ]

        def line_group(a: Point, b: Point) -> tuple[set[str], Statement] | None:
            names = {a.name, b.name}
            for group, dep in collinear_groups:
                if names <= group:
                    return group, dep
            return None

        def known_collinear(a: Point, b: Point, c: Point) -> Statement | None:
            names = {a.name, b.name, c.name}
            for group, dep in collinear_groups:
                if names <= group:
                    return dep
            return None

        for circle_stmt in circle_stmts:
            o = circle_stmt.args[0]
            members = list(circle_stmt.args[1:])
            for i, a in enumerate(members):
                for c in members[i + 1 :]:
                    for p, m, q, coll_stmt in coll_triples:
                        if {p.name, q.name} != {a.name, c.name}:
                            continue
                        if m.name in {o.name, a.name, c.name}:
                            continue
                        perp_stmt = ensure_numeric_stmt(
                            ("perp", o.name, m.name, a.name, c.name)
                        )
                        if perp_stmt is None:
                            perp_stmt = ensure_numeric_stmt(
                                ("perp", o.name, m.name, c.name, a.name)
                            )
                        if perp_stmt is None:
                            perp_stmt = find_strict_line_relation_equivalent(
                                dep_graph, "perp", o, m, a, c
                            )
                        if perp_stmt is None:
                            log_skip(
                                "perpendicular_radius_bisects_chord",
                                "missing_perpendicular_radius_to_chord",
                                {"circle": circle_stmt.to_str(), "coll": coll_stmt.to_str()},
                            )
                            continue
                        deps = [circle_stmt, coll_stmt, perp_stmt]
                        add_eq(
                            sp.Eq(get_var(_seg_key(a, m)), get_var(_seg_key(m, c))),
                            rule_name="perpendicular_radius_bisects_chord",
                            source_predicates=["circle", "coll", "perp"],
                            dependency_stmts=deps,
                        )
                        add_eq(
                            sp.Eq(
                                get_var(_seg_key(a, c)),
                                get_var(_seg_key(a, m)) + get_var(_seg_key(m, c)),
                            ),
                            rule_name="perpendicular_radius_bisects_chord",
                            source_predicates=["circle", "coll", "perp"],
                            dependency_stmts=deps,
                        )

        for stmt in angle_bisector_stmts:
            x, a, b, c = stmt.args
            side_dep = known_collinear(a, x, c)
            if side_dep is None:
                log_skip(
                    "angle_bisector_length",
                    "bisector_point_not_on_opposite_side",
                    {"angle_bisector": stmt.to_str()},
                )
                continue
            add_eq(
                sp.Eq(
                    get_var(_seg_key(a, x)) * get_var(_seg_key(b, c)),
                    get_var(_seg_key(x, c)) * get_var(_seg_key(a, b)),
                ),
                rule_name="angle_bisector_theorem",
                source_predicates=["angle_bisector", "coll"],
                dependency_stmts=[stmt, side_dep],
            )

        for para_stmt in para_stmts:
            p, q, r, s = para_stmt.args[:4]
            left_group = line_group(p, q) or ({p.name, q.name}, para_stmt)
            right_group = line_group(r, s) or ({r.name, s.name}, para_stmt)
            left_points = [
                dep_graph.symbols_graph.name2node[name]
                for name in sorted(left_group[0], key=_name_key)
                if name in dep_graph.symbols_graph.name2node
            ]
            right_points = [
                dep_graph.symbols_graph.name2node[name]
                for name in sorted(right_group[0], key=_name_key)
                if name in dep_graph.symbols_graph.name2node
            ]
            bridges: list[tuple[Point, Point, Point, Statement]] = []
            for u in left_points:
                for v in right_points:
                    if u.name == v.name:
                        continue
                    for group, dep in collinear_groups:
                        if {u.name, v.name} <= group:
                            for center_name in group - {u.name, v.name}:
                                center = dep_graph.symbols_graph.name2node.get(center_name)
                                if center is not None:
                                    bridges.append((center, u, v, dep))
            for i, (center, u, v, dep_uv) in enumerate(bridges):
                for center2, w, z, dep_wz in bridges[i + 1 :]:
                    if center2.name != center.name or u.name == w.name or v.name == z.name:
                        continue
                    add_eq(
                        sp.Eq(
                            get_var(_seg_key(u, w)) * get_var(_seg_key(center, v)),
                            get_var(_seg_key(v, z)) * get_var(_seg_key(center, u)),
                        ),
                        rule_name="parallel_transversal_similarity",
                        source_predicates=["para", "coll"],
                        dependency_stmts=[para_stmt, dep_uv, dep_wz],
                    )
                    add_eq(
                        sp.Eq(
                            get_var(_seg_key(u, w)) * get_var(_seg_key(center, z)),
                            get_var(_seg_key(v, z)) * get_var(_seg_key(center, w)),
                        ),
                        rule_name="parallel_transversal_similarity",
                        source_predicates=["para", "coll"],
                        dependency_stmts=[para_stmt, dep_uv, dep_wz],
                    )

        for shape_stmt in shape_stmts:
            if (
                not shape_stmt.args
                or shape_stmt.args[0] != "trapezoid"
                or len(shape_stmt.args) != 5
            ):
                continue
            _, a, b, c, d = shape_stmt.args
            for base1, base2, leg1, leg2 in (
                ((a, b), (c, d), (a, d), (b, c)),
                ((b, c), (d, a), (a, b), (c, d)),
            ):
                mids1 = [
                    st.args[0]
                    for st in relevant_midp
                    if {st.args[1].name, st.args[2].name}
                    == {leg1[0].name, leg1[1].name}
                ]
                mids2 = [
                    st.args[0]
                    for st in relevant_midp
                    if {st.args[1].name, st.args[2].name}
                    == {leg2[0].name, leg2[1].name}
                ]
                for m0 in mids1:
                    for n0 in mids2:
                        add_eq(
                            sp.Eq(
                                2 * get_var(_seg_key(m0, n0)),
                                get_var(_seg_key(*base1)) + get_var(_seg_key(*base2)),
                            ),
                            rule_name="trapezoid_midline",
                            source_predicates=["shape", "midp"],
                            dependency_stmts=[shape_stmt] + relevant_midp,
                        )

        midpoint_by_side: dict[frozenset[str], list[tuple[Point, Statement]]] = defaultdict(list)
        for midp_stmt in relevant_midp:
            m0, p0, q0 = midp_stmt.args
            midpoint_by_side[frozenset((p0.name, q0.name))].append((m0, midp_stmt))
        goal_pair: frozenset[str] | None = None
        if goal.predicate.NAME in {"lcompute", "lconst", "l2const"}:
            goal_pair = frozenset((goal.args[0].name, goal.args[1].name))
        candidate_names = sorted(
            {
                name
                for group, _dep in collinear_groups
                for name in group
                if name in dep_graph.symbols_graph.name2node
            },
            key=_name_key,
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
                    for x, x_dep in x_items:
                        for y, y_dep in y_items:
                            for z, z_dep in z_items:
                                centers = [
                                    dep_graph.symbols_graph.name2node[name]
                                    for name in candidate_names
                                    if name not in {a_name, b_name, c_name, x.name, y.name, z.name}
                                    and known_collinear(a, x, dep_graph.symbols_graph.name2node[name])
                                    and known_collinear(b, y, dep_graph.symbols_graph.name2node[name])
                                    and known_collinear(c, z, dep_graph.symbols_graph.name2node[name])
                                ]
                                for center in centers:
                                    deps = [
                                        dep
                                        for dep in (
                                            x_dep,
                                            y_dep,
                                            z_dep,
                                            known_collinear(a, x, center),
                                            known_collinear(b, y, center),
                                            known_collinear(c, z, center),
                                        )
                                        if dep is not None
                                    ]
                                    for vertex, foot in ((a, x), (b, y), (c, z)):
                                        median_pairs = {
                                            frozenset((vertex.name, center.name)),
                                            frozenset((center.name, foot.name)),
                                            frozenset((vertex.name, foot.name)),
                                        }
                                        if goal_pair is not None and goal_pair not in median_pairs:
                                            continue
                                        add_eq(
                                            sp.Eq(
                                                get_var(_seg_key(vertex, center)),
                                                2 * get_var(_seg_key(center, foot)),
                                            ),
                                            rule_name="centroid_median_ratio",
                                            source_predicates=["midp", "coll"],
                                            dependency_stmts=deps,
                                        )
                                        add_eq(
                                            sp.Eq(
                                                3 * get_var(_seg_key(vertex, center)),
                                                2 * get_var(_seg_key(vertex, foot)),
                                            ),
                                            rule_name="centroid_median_ratio",
                                            source_predicates=["midp", "coll"],
                                            dependency_stmts=deps,
                                        )

        # Pythagorean equations from perpendicular lines sharing a vertex.
        for v, p, q, perp_stmt in right_triangles:
            add_eq(
                sp.Eq(
                    get_var(_seg_key(p, q)) ** 2,
                    get_var(_seg_key(v, p)) ** 2 + get_var(_seg_key(v, q)) ** 2,
                ),
                rule_name="pythagorean",
                source_predicates=["perp"],
                dependency_stmts=[perp_stmt],
            )

        # Hypotenuse midpoint theorem on right triangles.
        for v, p, q, perp_stmt in right_triangles:
            matched_midp = False
            for midp_stmt in relevant_midp:
                m, a0, b0 = midp_stmt.args
                if {a0.name, b0.name} != {p.name, q.name}:
                    continue
                matched_midp = True
                add_eq(
                    sp.Eq(2 * get_var(_seg_key(v, m)), get_var(_seg_key(p, q))),
                    rule_name="hypotenuse_midpoint",
                    source_predicates=["perp", "midp"],
                    dependency_stmts=[perp_stmt, midp_stmt],
                )
                add_eq(
                    sp.Eq(2 * get_var(_seg_key(p, m)), get_var(_seg_key(p, q))),
                    rule_name="hypotenuse_midpoint",
                    source_predicates=["perp", "midp"],
                    dependency_stmts=[perp_stmt, midp_stmt],
                )
                add_eq(
                    sp.Eq(2 * get_var(_seg_key(q, m)), get_var(_seg_key(p, q))),
                    rule_name="hypotenuse_midpoint",
                    source_predicates=["perp", "midp"],
                    dependency_stmts=[perp_stmt, midp_stmt],
                )
            if not matched_midp:
                log_skip(
                    "hypotenuse_midpoint",
                    "no_midpoint_on_hypotenuse",
                    {"perp": perp_stmt.to_str()},
                )

        # Right-triangle trig proportional equations from trigconst + perpendicular guards.
        right_vertex_map: dict[tuple[str, str, str], Statement] = {}
        for v, p, q, perp_stmt in right_triangles:
            right_vertex_map[(v.name, p.name, q.name)] = perp_stmt
            right_vertex_map[(v.name, q.name, p.name)] = perp_stmt
        for trig_stmt, trig_deps in trig_candidates:
            x, y, z, rv = trig_stmt.args
            rv_sp = _trig_value_expr(rv)
            right_at_z = right_vertex_map.get((z.name, x.name, y.name))
            right_at_x = right_vertex_map.get((x.name, y.name, z.name))
            right_at_y = right_vertex_map.get((y.name, x.name, z.name))
            if right_at_y is not None:
                log_skip(
                    "right_triangle_trig",
                    "angle_vertex_is_right_angle",
                    {"trig": trig_stmt.to_str()},
                )
                continue
            if right_at_z is None and right_at_x is None:
                log_skip(
                    "right_triangle_trig",
                    "missing_right_angle_for_trig_triangle",
                    {"trig": trig_stmt.to_str()},
                )
                continue
            deps = trig_deps + [right_at_z or right_at_x]  # type: ignore[list-item]
            tname = trig_stmt.predicate.NAME
            if right_at_z is not None:
                if tname == "cosconst":
                    add_eq(
                        sp.Eq(get_var(_seg_key(y, z)), rv_sp * get_var(_seg_key(y, x))),
                        rule_name="right_triangle_trig",
                        source_predicates=["cosconst", "perp"],
                        dependency_stmts=deps,
                    )
                elif tname == "sinconst":
                    add_eq(
                        sp.Eq(get_var(_seg_key(x, z)), rv_sp * get_var(_seg_key(y, x))),
                        rule_name="right_triangle_trig",
                        source_predicates=["sinconst", "perp"],
                        dependency_stmts=deps,
                    )
                elif tname == "tanconst":
                    add_eq(
                        sp.Eq(get_var(_seg_key(x, z)), rv_sp * get_var(_seg_key(y, z))),
                        rule_name="right_triangle_trig",
                        source_predicates=["tanconst", "perp"],
                        dependency_stmts=deps,
                    )
            elif right_at_x is not None:
                if tname == "cosconst":
                    add_eq(
                        sp.Eq(get_var(_seg_key(y, x)), rv_sp * get_var(_seg_key(y, z))),
                        rule_name="right_triangle_trig",
                        source_predicates=["cosconst", "perp"],
                        dependency_stmts=deps,
                    )
                elif tname == "sinconst":
                    add_eq(
                        sp.Eq(get_var(_seg_key(x, z)), rv_sp * get_var(_seg_key(y, z))),
                        rule_name="right_triangle_trig",
                        source_predicates=["sinconst", "perp"],
                        dependency_stmts=deps,
                    )
                elif tname == "tanconst":
                    add_eq(
                        sp.Eq(get_var(_seg_key(x, z)), rv_sp * get_var(_seg_key(y, x))),
                        rule_name="right_triangle_trig",
                        source_predicates=["tanconst", "perp"],
                        dependency_stmts=deps,
                    )

        # Construction-trace rules (safe guarded, no all-graph brute force).
        for sentence_name, sentence_args in self._construction_sentences():
            if sentence_name in {"on_dia", "dia"}:
                if len(sentence_args) < 2:
                    log_skip("thales_on_diameter", "insufficient_construction_args", {"sentence": sentence_name})
                    continue
                if sentence_name == "on_dia":
                    if len(sentence_args) < 3:
                        log_skip("thales_on_diameter", "insufficient_on_dia_args", {"args": sentence_args})
                        continue
                    pts = names_to_points(sentence_args[0], sentence_args[1], sentence_args[2])
                    if pts is None:
                        log_skip("thales_on_diameter", "unknown_point_in_on_dia", {"args": sentence_args})
                        continue
                    x, p0, p1 = pts
                    if is_relevant_points(x, p0, p1):
                        add_eq(
                            sp.Eq(
                                get_var(_seg_key(p0, p1)) ** 2,
                                get_var(_seg_key(p0, x)) ** 2 + get_var(_seg_key(p1, x)) ** 2,
                            ),
                            rule_name="thales_on_diameter",
                            source_predicates=["on_dia"],
                            dependency_stmts=[],
                        )
                    has_diameter_hint.add(tuple(sorted((p0.name, p1.name))))
                else:
                    p0 = sentence_args[0]
                    p1 = sentence_args[1]
                    has_diameter_hint.add(tuple(sorted((p0, p1))))
            elif sentence_name == "on_circle":
                if len(sentence_args) < 3:
                    log_skip("circle_radius", "insufficient_on_circle_args", {"args": sentence_args})
                    continue
                pts = names_to_points(sentence_args[0], sentence_args[1], sentence_args[2])
                if pts is None:
                    log_skip("circle_radius", "unknown_point_in_on_circle", {"args": sentence_args})
                    continue
                x, o, r = pts
                if not is_relevant_points(x, o, r):
                    continue
                add_eq(
                    sp.Eq(get_var(_seg_key(o, x)), get_var(_seg_key(o, r))),
                    rule_name="circle_radius",
                    source_predicates=["on_circle"],
                    dependency_stmts=[],
                )
            elif sentence_name in {"square", "isquare", "rectangle", "parallelogram"}:
                if len(sentence_args) < 4:
                    log_skip(
                        sentence_name,
                        "construction_trace_missing_explicit_vertices",
                        {"args": sentence_args},
                    )
                    continue
                pts = names_to_points(
                    sentence_args[0],
                    sentence_args[1],
                    sentence_args[2],
                    sentence_args[3],
                )
                if pts is None:
                    log_skip(sentence_name, "unknown_point_in_construction", {"args": sentence_args})
                    continue
                p0, p1, p2, p3 = pts
                if not is_relevant_points(p0, p1, p2, p3):
                    continue
                if sentence_name in {"square", "isquare"}:
                    add_eq(
                        sp.Eq(get_var(_seg_key(p0, p1)), get_var(_seg_key(p1, p2))),
                        rule_name="square",
                        source_predicates=[sentence_name],
                        dependency_stmts=[],
                    )
                    add_eq(
                        sp.Eq(get_var(_seg_key(p1, p2)), get_var(_seg_key(p2, p3))),
                        rule_name="square",
                        source_predicates=[sentence_name],
                        dependency_stmts=[],
                    )
                    add_eq(
                        sp.Eq(get_var(_seg_key(p2, p3)), get_var(_seg_key(p3, p0))),
                        rule_name="square",
                        source_predicates=[sentence_name],
                        dependency_stmts=[],
                    )
                    add_eq(
                        sp.Eq(
                            get_var(_seg_key(p0, p2)) ** 2,
                            2 * (get_var(_seg_key(p0, p1)) ** 2),
                        ),
                        rule_name="square",
                        source_predicates=[sentence_name],
                        dependency_stmts=[],
                    )
                    add_eq(
                        sp.Eq(
                            get_var(_seg_key(p1, p3)) ** 2,
                            2 * (get_var(_seg_key(p0, p1)) ** 2),
                        ),
                        rule_name="square",
                        source_predicates=[sentence_name],
                        dependency_stmts=[],
                    )
                elif sentence_name == "rectangle":
                    add_eq(
                        sp.Eq(get_var(_seg_key(p0, p1)), get_var(_seg_key(p2, p3))),
                        rule_name="rectangle",
                        source_predicates=["rectangle"],
                        dependency_stmts=[],
                    )
                    add_eq(
                        sp.Eq(get_var(_seg_key(p1, p2)), get_var(_seg_key(p0, p3))),
                        rule_name="rectangle",
                        source_predicates=["rectangle"],
                        dependency_stmts=[],
                    )
                    add_eq(
                        sp.Eq(
                            get_var(_seg_key(p0, p2)) ** 2,
                            get_var(_seg_key(p0, p1)) ** 2 + get_var(_seg_key(p1, p2)) ** 2,
                        ),
                        rule_name="rectangle",
                        source_predicates=["rectangle"],
                        dependency_stmts=[],
                    )
                    add_eq(
                        sp.Eq(
                            get_var(_seg_key(p1, p3)) ** 2,
                            get_var(_seg_key(p0, p1)) ** 2 + get_var(_seg_key(p1, p2)) ** 2,
                        ),
                        rule_name="rectangle",
                        source_predicates=["rectangle"],
                        dependency_stmts=[],
                    )
                elif sentence_name == "parallelogram":
                    add_eq(
                        sp.Eq(get_var(_seg_key(p0, p1)), get_var(_seg_key(p2, p3))),
                        rule_name="parallelogram",
                        source_predicates=["parallelogram"],
                        dependency_stmts=[],
                    )
                    add_eq(
                        sp.Eq(get_var(_seg_key(p1, p2)), get_var(_seg_key(p0, p3))),
                        rule_name="parallelogram",
                        source_predicates=["parallelogram"],
                        dependency_stmts=[],
                    )
            elif sentence_name in {"eq_triangle", "ieq_triangle"}:
                if len(sentence_args) < 3:
                    log_skip(sentence_name, "insufficient_triangle_args", {"args": sentence_args})
                    continue
                pts = names_to_points(sentence_args[0], sentence_args[1], sentence_args[2])
                if pts is None:
                    log_skip(sentence_name, "unknown_point_in_triangle", {"args": sentence_args})
                    continue
                p0, p1, p2 = pts
                if not is_relevant_points(p0, p1, p2):
                    continue
                add_eq(
                    sp.Eq(get_var(_seg_key(p0, p1)), get_var(_seg_key(p1, p2))),
                    rule_name="equilateral_triangle",
                    source_predicates=[sentence_name],
                    dependency_stmts=[],
                )
                add_eq(
                    sp.Eq(get_var(_seg_key(p1, p2)), get_var(_seg_key(p2, p0))),
                    rule_name="equilateral_triangle",
                    source_predicates=[sentence_name],
                    dependency_stmts=[],
                )
            elif sentence_name == "angle_bisector":
                # angle_bisector x a b c -> BD/DC = AB/AC style is not direct here;
                # this construction is around vertex b, so we only keep the hook.
                log_skip("angle_bisector", "construction_present_but_length_rule_not_inferred", {"args": sentence_args})

        # Midpoint on explicit diameter hint.
        for midp_stmt in relevant_midp:
            m, p0, p1 = midp_stmt.args
            diam_key = tuple(sorted((p0.name, p1.name)))
            if diam_key not in has_diameter_hint:
                continue
            add_eq(
                sp.Eq(get_var(_seg_key(p0, p1)), 2 * get_var(_seg_key(m, p0))),
                rule_name="diameter_midpoint",
                source_predicates=["midp", "dia/on_dia"],
                dependency_stmts=[midp_stmt],
            )
            add_eq(
                sp.Eq(get_var(_seg_key(p0, p1)), 2 * get_var(_seg_key(m, p1))),
                rule_name="diameter_midpoint",
                source_predicates=["midp", "dia/on_dia"],
                dependency_stmts=[midp_stmt],
            )

        # Merge duplicate equations while preserving every source that generated
        # the same relation.
        merged_equations: dict[str, dict[str, Any]] = {}
        nonlinear_keys = {
            _length_equation_merge_key(eq) if hasattr(eq, "lhs") else str(eq)
            for eq in nonlinear_equations
        }
        for eq, dep_list, meta in zip(
            equations, equation_dependency_lists, equation_metadata
        ):
            key = _length_equation_merge_key(eq)
            deps_unique = list(dict.fromkeys(dep_list))
            row = merged_equations.get(key)
            if row is None:
                merged_equations[key] = {
                    "equation": eq,
                    "dependency_list": deps_unique,
                    "metadata": {
                        "rule_name": meta.get("rule_name"),
                        "rule_names": list(
                            dict.fromkeys(
                                meta.get("rule_names") or [meta.get("rule_name")]
                            )
                        ),
                        "source_predicates": list(
                            dict.fromkeys(meta.get("source_predicates", []))
                        ),
                        "equation": meta.get("equation", str(eq)),
                        "dependencies": list(
                            dict.fromkeys(meta.get("dependencies", []))
                        ),
                    },
                    "nonlinear": key in nonlinear_keys,
                }
                continue

            for dep in deps_unique:
                if dep not in row["dependency_list"]:
                    row["dependency_list"].append(dep)
            row_meta = row["metadata"]
            for rule_name in meta.get("rule_names") or [meta.get("rule_name")]:
                if rule_name and rule_name not in row_meta["rule_names"]:
                    row_meta["rule_names"].append(rule_name)
            if row_meta.get("rule_name") is None and meta.get("rule_name") is not None:
                row_meta["rule_name"] = meta.get("rule_name")
            for source_predicate in meta.get("source_predicates", []):
                if source_predicate and source_predicate not in row_meta["source_predicates"]:
                    row_meta["source_predicates"].append(source_predicate)
            for dependency_text in meta.get("dependencies", []):
                if dependency_text and dependency_text not in row_meta["dependencies"]:
                    row_meta["dependencies"].append(dependency_text)
            row["nonlinear"] = row["nonlinear"] or key in nonlinear_keys

        equations = []
        equation_dependency_lists = []
        equation_metadata = []
        nonlinear_equations = []
        dependencies = []
        for row in merged_equations.values():
            equations.append(row["equation"])
            equation_dependency_lists.append(row["dependency_list"])
            equation_metadata.append(row["metadata"])
            dependencies.extend(row["dependency_list"])
            if row["nonlinear"]:
                nonlinear_equations.append(row["equation"])

        target_var = get_var(target_seg)
        all_symbols = sorted(
            {sym for eq in equations for sym in eq.free_symbols},
            key=lambda s: s.name,
        )
        if target_var not in all_symbols:
            all_symbols.append(target_var)

        feedback_support_substitutions = _extract_length_feedback_substitutions(
            equations=equations,
            target_var=target_var,
        )
        feedback_resolved_values = _compute_feedback_resolved_values(
            feedback_support_substitutions
        )
        constant_known_values = self._collect_feedback_known_system_values(
            dep_graph,
            equations=equations,
            include_ratio=True,
        )
        constant_substitutions, constant_resolved_values = (
            self._build_feedback_constant_substitutions(
                known_values=constant_known_values,
                target_var=target_var,
                equation_formatter=_format_feedback_support_equation,
            )
        )
        feedback_support_substitutions = (
            _augment_feedback_substitutions_with_resolved_values(
                feedback_support_substitutions,
                resolved_values=feedback_resolved_values,
                target_var=target_var,
            )
        )
        feedback_support_substitutions = self._merge_feedback_substitution_rows(
            feedback_support_substitutions,
            constant_substitutions,
        )
        feedback_resolved_values.update(constant_resolved_values)
        feedback_resolved_symbols = set(feedback_resolved_values)

        target_local_relations = _collect_target_local_relations(
            equations=equations,
            equation_metadata=equation_metadata,
            target_var=target_var,
            support_substitutions=feedback_support_substitutions,
            resolved_symbols=feedback_resolved_symbols,
        )
        target_variable_name = _length_system_symbol(target_seg).name

        debug = {
            "goal": goal.to_str(),
            "goal_type": "lcompute",
            "target_segment": [name.upper() for name in target_seg],
            "target_variable": target_variable_name,
            "target_in_length_system": bool(target_local_relations),
            "target_local_relations": target_local_relations,
            "feedback_support_substitutions": [
                row["equation"] for row in feedback_support_substitutions
            ],
            "feedback_resolved_symbols": [
                _format_length_expr_for_feedback(sym)
                for sym in sorted(feedback_resolved_symbols, key=lambda s: s.name)
            ],
            "relevant_point_names": sorted(relevant_names),
            "trig_candidates": [
                {
                    "statement": stmt.to_str(),
                    "dependencies": [dep.to_str() for dep in deps],
                }
                for stmt, deps in trig_candidates
            ],
            "extracted_variables": [s.name for s in all_symbols],
            "extracted_equations": [str(eq) for eq in equations],
            "extracted_equation_details": equation_metadata,
            "extracted_equation_count_by_rule": dict(equation_count_by_rule),
            "nonlinear_equations": [str(eq) for eq in nonlinear_equations],
            "selected_solution": None,
            "inserted_predicate": None,
            "solved": False,
        }
        debug.update(pre_debug)
        if self.debug_enabled and skip_logs:
            debug["rule_skip_reasons"] = skip_logs

        if not equations:
            debug["unsupported_reason"] = "missing_length_relation"
            return NumericSolveResult(None, None, debug)

        promotable_rows, local_only_rows = self._partition_lcompute_equations(
            goal=goal,
            equations=equations,
            equation_metadata=equation_metadata,
            equation_dependency_lists=equation_dependency_lists,
            relevant_names=relevant_names,
            target_var=target_var,
        )
        debug["promotable_affine_equation_count"] = len(promotable_rows)
        debug["local_only_equation_count"] = len(local_only_rows)
        if self.debug_enabled:
            debug["promotable_affine_equations"] = [
                {
                    "equation": str(row["equation"]),
                    "domain": row["affine_info"]["domain"] if row["affine_info"] else None,
                    "relevance_score": row.get("relevance_score"),
                    "rule_name": row["metadata"]["rule_name"],
                }
                for row in promotable_rows
            ]
            debug["local_only_equations"] = [
                {
                    "equation": str(row["equation"]),
                    "rule_name": row["metadata"]["rule_name"],
                }
                for row in local_only_rows
            ]

        promoted_count = self._promote_relevant_affine_equations(
            goal=goal,
            promotable_rows=promotable_rows,
            debug=debug,
        )
        feedback_inserted = self._propagate_system_feedback(
            goal=goal,
            promotable_rows=promotable_rows,
            vars_by_seg=vars_by_seg,
            relevant_names=relevant_names,
            debug=debug,
        )
        debug["promoted_affine_equation_inserted_count"] = promoted_count
        debug["system_feedback_inserted_count"] = feedback_inserted

        message_passing_attempt = self._solve_lcompute_via_message_passing(
            goal=goal,
            target_var=target_var,
            equations=equations,
            equation_metadata=equation_metadata,
            equation_dependency_lists=equation_dependency_lists,
            vars_by_seg=vars_by_seg,
            debug=debug,
        )
        if (
            message_passing_attempt is not None
            and message_passing_attempt.target_value is not None
        ):
            selected_expr = sp.simplify(
                sp.nsimplify(message_passing_attempt.target_value)
            )
            if self._is_positive_real_expr(selected_expr):
                debug["method"] = "algebraic_message_passing"
                debug["answer"] = _length_token(selected_expr)
                debug["answer_type"] = "exact_symbolic"
                self._mark_strict(debug, True)
                debug.update(
                    self._build_local_affine_support(
                        system_name="length_affine",
                        expr=target_var,
                        equations=equations,
                        equation_metadata=equation_metadata,
                        equation_dependency_lists=equation_dependency_lists,
                        known_values=message_passing_attempt.solved_values,
                    )
                )
                return self._finalize_lcompute_selected_solution(
                    goal=goal,
                    target_seg=target_seg,
                    selected_expr=selected_expr,
                    dependencies=dependencies,
                    debug=debug,
                )

        try:
            sols = sp.solve(equations, all_symbols, dict=True)
        except Exception as exc:
            debug["solve_error"] = str(exc)
            debug["unsupported_reason"] = "symbolic_solver_failed"
            if nonlinear_equations:
                debug["nonlinear_solve_failed"] = True
                debug["equations_involved"] = [str(eq) for eq in nonlinear_equations]
                debug["target"] = target_var.name
                known_values = {}
                for st in dep_graph.hyper_graph.keys():
                    if st.predicate.NAME == "lconst" and is_relevant_stmt(st):
                        p0, p1, v = st.args
                        known_values[f"L_{_seg_key(p0, p1)[0]}_{_seg_key(p0, p1)[1]}"] = _length_token(v)
                debug["known_values"] = known_values
            return NumericSolveResult(None, None, debug)

        self._propagate_symbolic_length_facts(
            goal=goal,
            sols=sols,
            vars_by_seg=vars_by_seg,
            dependencies=dependencies,
            debug=debug,
        )

        candidate_values: list[sp.Expr] = []
        fallback_candidate_values: list[sp.Expr] = []
        saw_parametric_target_branch = False
        for sol in sols:
            if target_var not in sol:
                saw_parametric_target_branch = True
                continue
            val = sol[target_var]
            if getattr(val, "free_symbols", set()):
                saw_parametric_target_branch = True
                continue
            # keep only positive real values
            if val.is_real is False:
                continue
            try:
                if float(val) <= 0:
                    continue
            except Exception:
                continue
            candidate_values.append(sp.simplify(val))

        if saw_parametric_target_branch:
            debug["parametric_target_branch_detected"] = True
            candidate_values = []
            fallback_candidate_values = []

        # fallback for direct one-variable target equations only when the global
        # symbolic solve did not expose a parametric target branch.
        if not candidate_values and not saw_parametric_target_branch:
            for eq in equations:
                if target_var in eq.free_symbols and len(eq.free_symbols) == 1:
                    one = sp.solve(eq, target_var)
                    for v in one:
                        try:
                            if float(v) > 0:
                                simplified_v = sp.simplify(v)
                                candidate_values.append(simplified_v)
                                fallback_candidate_values.append(simplified_v)
                        except Exception:
                            pass
            if fallback_candidate_values:
                unique_fallback: list[sp.Expr] = []
                for value in fallback_candidate_values:
                    if any(sp.simplify(value - seen) == 0 for seen in unique_fallback):
                        continue
                    unique_fallback.append(value)
                if len(unique_fallback) == 1:
                    self._propagate_symbolic_length_values(
                        goal=goal,
                        seg_values={target_seg: unique_fallback[0]},
                        dependencies=dependencies,
                        debug=debug,
                    )

        if not candidate_values:
            if nonlinear_equations:
                debug["nonlinear_solve_failed"] = True
                debug["equations_involved"] = [str(eq) for eq in nonlinear_equations]
                debug["target"] = target_var.name
                known_values = {}
                for st in dep_graph.hyper_graph.keys():
                    if st.predicate.NAME == "lconst" and is_relevant_stmt(st):
                        p0, p1, v = st.args
                        known_values[f"L_{_seg_key(p0, p1)[0]}_{_seg_key(p0, p1)[1]}"] = _length_token(v)
                debug["known_values"] = known_values
            debug["unsupported_reason"] = "missing_length_relation"
            return NumericSolveResult(None, None, debug)

        unique_candidate_values: list[sp.Expr] = []
        for value in candidate_values:
            if any(sp.simplify(value - seen) == 0 for seen in unique_candidate_values):
                continue
            unique_candidate_values.append(value)
        if len(unique_candidate_values) == 1:
            self._propagate_symbolic_length_values(
                goal=goal,
                seg_values={target_seg: unique_candidate_values[0]},
                dependencies=dependencies,
                debug=debug,
            )
            selection_mode = "unique_symbolic_solution"
        else:
            selection_mode = "coordinate_disambiguation"

        # choose a candidate consistent with current numerical coordinates
        numeric_target = a.num.distance(b.num)
        selected = None
        for v in candidate_values:
            try:
                if close_enough(float(v), float(numeric_target)):
                    selected = v
                    break
            except Exception:
                continue
        if selected is None:
            selected = min(
                candidate_values,
                key=lambda v: abs(float(v) - float(numeric_target)),
            )

        selected_expr = sp.simplify(sp.nsimplify(selected))
        debug["method"] = "legacy_global_solve"
        debug["answer"] = _length_token(selected_expr)
        debug["answer_type"] = "exact_symbolic"
        debug["selection_mode"] = selection_mode
        debug.update(
            self._build_local_affine_support(
                system_name="length_affine",
                expr=target_var,
                equations=equations,
                equation_metadata=equation_metadata,
                equation_dependency_lists=equation_dependency_lists,
            )
        )
        if selection_mode == "unique_symbolic_solution":
            self._mark_strict(debug, True)
        else:
            self._mark_strict(
                debug,
                False,
                "multiple_symbolic_candidates_require_coordinate_choice",
            )
        return self._finalize_lcompute_selected_solution(
            goal=goal,
            target_seg=target_seg,
            selected_expr=selected_expr,
            dependencies=dependencies,
            debug=debug,
        )
