"""Exact event-driven propagation over discovery formula pools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from newclid.data_generation.compute_symbol_map import domain_for_symbol, goal_for_symbol, symbol_name
from newclid.data_generation.compute_types import (
    ConstantSource,
    ConstantEvent,
    FormulaPool,
    KnownConstant,
    RelativeFact,
)

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


@dataclass(frozen=True)
class PropagationResult:
    known_constants: dict[Any, KnownConstant]
    events: tuple[ConstantEvent, ...]
    residual_formula_ids: tuple[str, ...]
    inconsistent_formula_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "known_constants": [
                constant.to_dict()
                for _, constant in sorted(
                    self.known_constants.items(), key=lambda item: symbol_name(item[0])
                )
            ],
            "events": [event.to_dict() for event in self.events],
            "residual_formula_ids": list(self.residual_formula_ids),
            "inconsistent_formula_ids": list(self.inconsistent_formula_ids),
        }


def _canonical_symbol(symbol: Any, symbols_by_name: Mapping[str, Any]) -> Any:
    return symbols_by_name.get(symbol_name(symbol), symbol)


def _known_by_name(constants: Mapping[Any, KnownConstant]) -> dict[str, KnownConstant]:
    return {symbol_name(symbol): constant for symbol, constant in constants.items()}


def _valid_candidate(symbol: Any, value: Any) -> bool:
    if sp is None:
        return False
    value = sp.simplify(value)
    if value in (sp.nan, sp.zoo, sp.oo, -sp.oo) or value.free_symbols:
        return False
    domain = domain_for_symbol(symbol)
    name = symbol_name(symbol)
    if domain in {"length", "area", "perimeter", "radius", "arc"}:
        return value.is_real is not False and value.is_positive is True
    if name.startswith(("SIN__", "COS__")):
        lower = sp.simplify(value + 1)
        upper = sp.simplify(1 - value)
        return lower.is_nonnegative is True and upper.is_nonnegative is True
    if name.startswith("ANG3__") or name.startswith("ANGLE3__"):
        return value.is_real is not False and value.is_positive is True and (1 - value).is_positive is True
    return value.is_real is not False


def _equation_substitutions(
    equation: Any,
    constants: Mapping[Any, KnownConstant],
    relative_facts: Iterable[RelativeFact],
) -> dict[Any, Any]:
    symbols_by_name = {symbol_name(symbol): symbol for symbol in equation.free_symbols}
    substitutions: dict[Any, Any] = {}
    for constant in constants.values():
        target = symbols_by_name.get(symbol_name(constant.symbol))
        if target is not None:
            substitutions[target] = constant.value
    for fact in relative_facts:
        target = symbols_by_name.get(symbol_name(fact.lhs))
        if target is None or target in substitutions:
            continue
        rhs_replacements = {
            rhs_symbol: _canonical_symbol(rhs_symbol, symbols_by_name)
            for rhs_symbol in getattr(fact.rhs, "free_symbols", set())
        }
        rhs = fact.rhs.xreplace(rhs_replacements) if rhs_replacements else fact.rhs
        if target not in getattr(rhs, "free_symbols", set()):
            substitutions[target] = rhs
    return substitutions


def _solve_single_symbol(equation: Any, symbol: Any) -> Any | None:
    if sp is None:
        return None
    try:
        candidates = sp.solve(equation, symbol)
    except Exception:
        return None
    valid: list[Any] = []
    for candidate in candidates:
        candidate = sp.simplify(candidate)
        if _valid_candidate(symbol, candidate) and all(
            sp.simplify(candidate - existing) != 0 for existing in valid
        ):
            valid.append(candidate)
    return valid[0] if len(valid) == 1 else None


def propagate_formula_pool(
    *,
    initial_constants: Mapping[Any, KnownConstant],
    formula_pool: FormulaPool,
    relative_facts: Iterable[RelativeFact] = (),
    branch: str,
    initial_events: Iterable[ConstantEvent] = (),
    max_rounds: int = 16,
    source_for_new_constants: ConstantSource = "discovery",
) -> PropagationResult:
    """Substitute exact facts until no cross-domain formula yields a new constant."""

    if sp is None:
        raise RuntimeError("sympy is required for compute propagation")
    constants = dict(initial_constants)
    events = list(initial_events)
    event_by_symbol = {symbol_name(event.constant.symbol): event for event in events}
    residual: set[str] = set(formula_pool.instances)
    inconsistent: set[str] = set()

    for round_index in range(1, max_rounds + 1):
        changed = False
        known_names = _known_by_name(constants)
        for formula_id in sorted(tuple(residual)):
            instance = formula_pool.instances[formula_id]
            substitutions = _equation_substitutions(
                instance.equation,
                constants,
                relative_facts,
            )
            try:
                lhs = sp.simplify(instance.equation.lhs.subs(substitutions))
                rhs = sp.simplify(instance.equation.rhs.subs(substitutions))
                delta = sp.simplify(lhs - rhs)
            except Exception:
                continue
            if delta == 0:
                residual.discard(formula_id)
                continue
            free_symbols = tuple(sorted(delta.free_symbols, key=symbol_name))
            if not free_symbols:
                inconsistent.add(formula_id)
                residual.discard(formula_id)
                continue
            unknown = tuple(
                symbol for symbol in free_symbols if symbol_name(symbol) not in known_names
            )
            if len(unknown) != 1:
                continue
            target = unknown[0]
            target_domain = domain_for_symbol(target)
            if target_domain is None or target_domain not in instance.allowed_output_domains:
                continue
            value = _solve_single_symbol(sp.Eq(lhs, rhs, evaluate=False), target)
            if value is None:
                continue
            goal = goal_for_symbol(target)
            support_events = tuple(
                sorted(
                    {
                        event_by_symbol[symbol_name(symbol)].event_id
                        for symbol in instance.symbols
                        if symbol_name(symbol) in event_by_symbol
                    }
                )
            )
            constant = KnownConstant(
                symbol=target,
                value=value,
                domain=target_domain,
                source=source_for_new_constants,
                compute_goal=goal.display if goal is not None else None,
                provenance_ids=(formula_id,),
            )
            constants[target] = constant
            event = ConstantEvent(
                event_id=f"{branch}:{round_index:02d}:{symbol_name(target)}",
                constant=constant,
                branch=branch,
                round_index=round_index,
                witness_formula_id=formula_id,
                support_event_ids=support_events,
                known_names_before=tuple(sorted(known_names)),
                effective_input_symbols=tuple(
                    symbol_name(symbol)
                    for symbol in sorted(instance.symbols, key=symbol_name)
                    if symbol != target and symbol_name(symbol) in known_names
                ),
            )
            events.append(event)
            event_by_symbol[symbol_name(target)] = event
            residual.discard(formula_id)
            known_names[symbol_name(target)] = constant
            changed = True
        if not changed:
            break
    return PropagationResult(
        known_constants=constants,
        events=tuple(events),
        residual_formula_ids=tuple(sorted(residual)),
        inconsistent_formula_ids=tuple(sorted(inconsistent)),
    )
