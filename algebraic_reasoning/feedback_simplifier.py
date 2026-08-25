from __future__ import annotations

from typing import Any

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def feedback_label_for_symbol(symbol: Any) -> str:
    name = getattr(symbol, "name", str(symbol))
    parts = name.split("__")
    if len(parts) >= 3 and parts[0] == "LEN":
        return "".join(part.upper() for part in parts[1:3])
    if len(parts) >= 4 and parts[0] in {"SIN", "COS", "TAN"}:
        return f"{parts[0].lower()}({''.join(part.upper() for part in parts[1:4])})"
    if len(parts) >= 2 and parts[0] == "AREA":
        return "S(" + " ".join(part.upper() for part in parts[1:]) + ")"
    return name


def normalize_feedback_expr(expr: Any) -> Any:
    if sp is None:
        return expr
    try:
        return sp.simplify(sp.cancel(sp.together(expr)))
    except Exception:
        try:
            return sp.simplify(expr)
        except Exception:
            return expr


def format_feedback_expr(expr: Any) -> str:
    if sp is None:
        return str(expr)
    expr = normalize_feedback_expr(expr)
    replacements = {
        symbol: sp.Symbol(feedback_label_for_symbol(symbol))
        for symbol in getattr(expr, "free_symbols", set())
    }
    try:
        expr = expr.xreplace(replacements)
    except Exception:
        pass
    return sp.sstr(expr)


def format_feedback_equation(eq: Any) -> str:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    return f"{format_feedback_expr(eq.lhs)} = {format_feedback_expr(eq.rhs)}"


def is_trivial_equation(eq: Any) -> bool:
    if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return False
    if sp is not None:
        try:
            return sp.simplify(eq.lhs - eq.rhs) == 0
        except Exception:
            pass
    return format_feedback_expr(eq.lhs) == format_feedback_expr(eq.rhs)


def _operator_count(expr: Any) -> int:
    if sp is None:
        return 0
    try:
        return int(sp.count_ops(expr, visual=False))
    except Exception:
        return 0


def _tree_depth(expr: Any) -> int:
    args = tuple(getattr(expr, "args", ()) or ())
    if not args:
        return 1
    return 1 + max(_tree_depth(arg) for arg in args)


def _expr_score(
    expr: Any,
    *,
    resolved_symbols: set[Any],
    target_var: Any | None,
) -> tuple[int, int, int, int, int]:
    free_symbols = {
        sym for sym in getattr(expr, "free_symbols", set()) if sym != target_var
    }
    unresolved = {sym for sym in free_symbols if sym not in resolved_symbols}
    return (
        len(unresolved),
        len(free_symbols),
        _operator_count(expr),
        _tree_depth(expr),
        len(format_feedback_expr(expr)),
    )


def solve_target_expr(eq: Any, *, target_var: Any) -> Any | None:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None
    if target_var not in getattr(eq, "free_symbols", set()):
        return None
    try:
        solutions = sp.solve(eq, target_var, dict=False)
    except Exception:
        return None
    if not isinstance(solutions, list) or not solutions:
        return None
    normalized: list[Any] = []
    for value in solutions:
        value = normalize_feedback_expr(value)
        if target_var in getattr(value, "free_symbols", set()):
            continue
        if any(normalize_feedback_expr(value - seen) == 0 for seen in normalized):
            continue
        normalized.append(value)
    if len(normalized) == 1:
        return normalized[0]

    nonzero = []
    for value in normalized:
        try:
            if normalize_feedback_expr(value) == 0:
                continue
        except Exception:
            pass
        nonzero.append(value)
    if len(nonzero) == 1:
        return nonzero[0]
    return None


def _format_target_equation(eq: Any, *, target_var: Any) -> str:
    solved = solve_target_expr(eq, target_var=target_var)
    if solved is not None:
        return f"{feedback_label_for_symbol(target_var)} = {format_feedback_expr(solved)}"
    return format_feedback_equation(eq)


def _is_non_informative_target_factor_relation(eq: Any, *, target_var: Any) -> bool:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return False
    try:
        delta = normalize_feedback_expr(eq.lhs - eq.rhs)
        if target_var not in getattr(delta, "free_symbols", set()):
            return False
        poly = sp.Poly(sp.expand(delta), target_var)
        terms = [(monom, coeff) for monom, coeff in poly.terms() if coeff != 0]
    except Exception:
        return False
    if not terms:
        return False
    min_degree = min(int(monom[0]) for monom, _ in terms)
    if min_degree <= 0:
        return False
    try:
        residual = normalize_feedback_expr(delta / (target_var**min_degree))
    except Exception:
        return False
    return target_var not in getattr(residual, "free_symbols", set())


def _apply_substitution_steps(
    expr: Any,
    *,
    substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[Any, list[str]]:
    if sp is None:
        return expr, []
    current = normalize_feedback_expr(expr)
    used: list[str] = []
    for _ in range(4):
        changed = False
        for row in substitutions:
            lhs = row.get("lhs")
            rhs = row.get("rhs")
            if lhs is None or rhs is None or lhs == target_var:
                continue
            if lhs not in getattr(current, "free_symbols", set()):
                continue
            try:
                candidate = normalize_feedback_expr(current.xreplace({lhs: rhs}))
            except Exception:
                continue
            if normalize_feedback_expr(candidate - current) == 0:
                continue
            if _expr_score(
                candidate,
                resolved_symbols=resolved_symbols,
                target_var=target_var,
            ) > _expr_score(
                current,
                resolved_symbols=resolved_symbols,
                target_var=target_var,
            ):
                continue
            current = candidate
            equation = row.get("equation")
            if equation and equation not in used:
                used.append(equation)
            changed = True
        if not changed:
            break
    return current, used


def _cancel_common_symbol_factors(
    lhs: Any,
    rhs: Any,
    *,
    target_var: Any,
    resolved_symbols: set[Any],
) -> tuple[Any, Any]:
    if sp is None:
        return lhs, rhs
    lhs = normalize_feedback_expr(lhs)
    rhs = normalize_feedback_expr(rhs)
    try:
        common_symbols = {
            sym
            for sym in getattr(lhs, "free_symbols", set())
            if sym != target_var and sym in getattr(rhs, "free_symbols", set())
        }
        common = sp.Integer(1)
        for sym in sorted(common_symbols, key=lambda item: item.name):
            common *= sym
        if common == 1:
            return lhs, rhs
        new_lhs = normalize_feedback_expr(lhs / common)
        new_rhs = normalize_feedback_expr(rhs / common)
    except Exception:
        return lhs, rhs
    old_score = _expr_score(lhs, resolved_symbols=resolved_symbols, target_var=target_var)
    old_score = tuple(a + b for a, b in zip(old_score, _expr_score(rhs, resolved_symbols=resolved_symbols, target_var=target_var)))
    new_score = _expr_score(new_lhs, resolved_symbols=resolved_symbols, target_var=target_var)
    new_score = tuple(a + b for a, b in zip(new_score, _expr_score(new_rhs, resolved_symbols=resolved_symbols, target_var=target_var)))
    if new_score <= old_score:
        return new_lhs, new_rhs
    return lhs, rhs


def _simplify_relation(
    eq: Any,
    *,
    support_substitutions: list[dict[str, Any]],
    resolved_symbols: set[Any],
    target_var: Any,
) -> tuple[str | None, list[str], set[Any] | None, bool]:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return None, [], None, False
    solved = solve_target_expr(eq, target_var=target_var)
    if solved is not None:
        simplified, support = _apply_substitution_steps(
            solved,
            substitutions=support_substitutions,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        if _expr_score(
            simplified,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        ) < _expr_score(
            solved,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        ):
            return (
                f"{feedback_label_for_symbol(target_var)} = {format_feedback_expr(simplified)}",
                support,
                set(getattr(simplified, "free_symbols", set())),
                False,
            )

    lhs = normalize_feedback_expr(eq.lhs)
    rhs = normalize_feedback_expr(eq.rhs)
    lhs_simplified, lhs_support = _apply_substitution_steps(
        lhs,
        substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    rhs_simplified, rhs_support = _apply_substitution_steps(
        rhs,
        substitutions=support_substitutions,
        resolved_symbols=resolved_symbols,
        target_var=target_var,
    )
    lhs_simplified, rhs_simplified = _cancel_common_symbol_factors(
        lhs_simplified,
        rhs_simplified,
        target_var=target_var,
        resolved_symbols=resolved_symbols,
    )
    try:
        if normalize_feedback_expr(lhs_simplified - rhs_simplified) == 0:
            return None, [], None, True
    except Exception:
        pass
    support = []
    for item in lhs_support + rhs_support:
        if item not in support:
            support.append(item)
    text = f"{format_feedback_expr(lhs_simplified)} = {format_feedback_expr(rhs_simplified)}"
    original = format_feedback_equation(eq)
    display_symbols = set(getattr(lhs_simplified, "free_symbols", set())) | set(
        getattr(rhs_simplified, "free_symbols", set())
    )
    if text == original:
        return None, [], display_symbols, False
    return text, support, display_symbols, False


def build_feedback_substitutions(known_values: dict[Any, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if sp is None:
        return rows
    for symbol, value in sorted(known_values.items(), key=lambda item: item[0].name):
        if not getattr(symbol, "is_Symbol", False):
            continue
        normalized = normalize_feedback_expr(value)
        if getattr(normalized, "free_symbols", set()):
            continue
        rows.append(
            {
                "lhs": symbol,
                "rhs": normalized,
                "equation": (
                    f"{feedback_label_for_symbol(symbol)} = {format_feedback_expr(normalized)}"
                ),
            }
        )
    return rows


def _related_quantities(symbols: set[Any], *, target_var: Any) -> list[str]:
    labels: list[str] = []
    for symbol in sorted(symbols, key=lambda item: item.name):
        if symbol == target_var:
            continue
        label = feedback_label_for_symbol(symbol)
        if label and label not in labels:
            labels.append(label)
    return labels


def _rule_names(meta: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for name in meta.get("rule_names") or [meta.get("rule_name")]:
        if name and name not in out:
            out.append(str(name))
    return out


def _relation_score(row: dict[str, Any]) -> tuple[int, int, int, str]:
    equation = str(row.get("simplified_equation") or row.get("equation") or "")
    rule_names = {str(name) for name in row.get("rule_names") or []}
    support_rank = 0 if row.get("simplification_support") else 1
    priority = 0
    if any("cosine" in name for name in rule_names):
        priority = -2
    elif any("sine" in name for name in rule_names):
        priority = -1
    return (support_rank + priority, len(row.get("related_quantities") or []), len(equation), equation)


def collect_target_local_relations(
    *,
    equations: list[Any],
    equation_metadata: list[dict[str, Any]],
    target_var: Any,
    support_substitutions: list[dict[str, Any]] | None = None,
    resolved_symbols: set[Any] | None = None,
    max_relations: int | None = None,
    require_known_anchor_if_available: bool = False,
) -> list[dict[str, Any]]:
    support_substitutions = support_substitutions or []
    resolved_symbols = resolved_symbols or set()
    merged: dict[str, dict[str, Any]] = {}
    for eq, meta in zip(equations, equation_metadata):
        free_symbols = set(getattr(eq, "free_symbols", set()))
        if (
            target_var not in free_symbols
            or is_trivial_equation(eq)
            or _is_non_informative_target_factor_relation(eq, target_var=target_var)
        ):
            continue
        formatted = _format_target_equation(eq, target_var=target_var)
        simplified, support, display_symbols, became_trivial = _simplify_relation(
            eq,
            support_substitutions=support_substitutions,
            resolved_symbols=resolved_symbols,
            target_var=target_var,
        )
        if became_trivial:
            continue
        display_symbols = display_symbols or free_symbols
        key = simplified or formatted
        row = merged.setdefault(
            key,
            {
                "equation": formatted,
                "simplified_equation": simplified,
                "simplification_support": [],
                "rule_names": [],
                "source_predicates": [],
                "related_quantities": _related_quantities(
                    set(display_symbols), target_var=target_var
                ),
                "_known_anchor": bool(support),
            },
        )
        if simplified and not row.get("simplified_equation"):
            row["simplified_equation"] = simplified
        for item in support:
            if item and item not in row["simplification_support"]:
                row["simplification_support"].append(item)
                row["_known_anchor"] = True
        for name in _rule_names(meta):
            if name not in row["rule_names"]:
                row["rule_names"].append(name)
        for predicate_name in meta.get("source_predicates", []):
            if predicate_name and predicate_name not in row["source_predicates"]:
                row["source_predicates"].append(predicate_name)
        if not row["related_quantities"]:
            row["related_quantities"] = _related_quantities(
                set(display_symbols), target_var=target_var
            )
    rows = list(merged.values())
    if require_known_anchor_if_available:
        anchored = [
            row for row in rows if row.get("simplification_support") or row.get("_known_anchor")
        ]
        if anchored:
            rows = anchored
    rows = sorted(rows, key=_relation_score)
    for row in rows:
        row.pop("_known_anchor", None)
    if max_relations is not None:
        return rows[:max_relations]
    return rows
