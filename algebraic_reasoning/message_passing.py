from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from newclid.algebraic_reasoning.affine_system import AffineEquationSystem
from newclid.algebraic_reasoning.equation_record import EquationRecord
from newclid.algebraic_reasoning.residual_pool import ResidualEquationPool

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def legacy_global_solve(
    equations: Iterable["sp.Equality"],
    symbols: Iterable["sp.Symbol"],
) -> list[dict["sp.Symbol", "sp.Expr"]]:
    if sp is None:
        return []
    return sp.solve(list(equations), list(symbols), dict=True)


def classify_length_equation_kind(eq: "sp.Equality") -> str:
    if sp is None:
        return "residual"
    free_symbols = tuple(sorted(eq.free_symbols, key=lambda s: s.name))
    if not free_symbols:
        return "length_affine"
    if not all(_is_length_symbol(symbol) for symbol in free_symbols):
        return "residual"
    try:
        poly = sp.Poly(sp.expand(eq.lhs - eq.rhs), *free_symbols)
    except Exception:
        return "residual"
    return "length_affine" if poly.total_degree() <= 1 else "residual"


def _is_length_symbol(symbol: "sp.Symbol") -> bool:
    return getattr(symbol, "name", "").startswith("LEN__")


@dataclass
class LengthMessagePassingReport:
    solved_values: dict["sp.Symbol", "sp.Expr"]
    rounds: int
    promoted_equations: int
    solved_residual_equations: int
    remaining_residual_count: int
    affine_equation_count: int

    def to_debug_dict(self) -> dict[str, object]:
        return {
            "solved_values": {sym.name: str(val) for sym, val in self.solved_values.items()},
            "rounds": self.rounds,
            "promoted_equations": self.promoted_equations,
            "solved_residual_equations": self.solved_residual_equations,
            "remaining_residual_count": self.remaining_residual_count,
            "affine_equation_count": self.affine_equation_count,
        }


class LengthMessagePassingCoordinator:
    def __init__(self, *, max_rounds: int = 5, small_residual_max_vars: int = 2):
        self.max_rounds = max_rounds
        self.small_residual_max_vars = small_residual_max_vars

    def solve(
        self,
        records: list[EquationRecord],
        *,
        positive_symbols: set["sp.Symbol"] | None = None,
    ) -> LengthMessagePassingReport:
        affine = AffineEquationSystem("length_affine")
        residual = ResidualEquationPool()
        for record in records:
            if record.kind == "length_affine":
                affine.add_equation(record)
            else:
                residual.upsert(record)

        known: dict["sp.Symbol", "sp.Expr"] = {}
        total_promoted = 0
        total_residual_solved = 0
        positive_symbols = positive_symbols or set()

        for round_idx in range(1, self.max_rounds + 1):
            changed = False

            affine.substitute_knowns(known)
            affine_values = affine.solve_exact()
            new_affine = {
                sym: value
                for sym, value in affine_values.items()
                if sym not in known and not value.free_symbols
            }
            if new_affine:
                known.update(new_affine)
                changed = True

            if residual.substitute_knowns(known):
                changed = True

            promoted = residual.pop_promotable_linear_records(
                symbol_filter=_is_length_symbol
            )
            if promoted:
                total_promoted += affine.bulk_add(promoted)
                changed = True

            residual_values, solved_count = residual.solve_single_symbol_equations(
                positive_symbols=positive_symbols,
                max_vars=self.small_residual_max_vars,
                symbol_filter=_is_length_symbol,
            )
            new_residual = {
                sym: value
                for sym, value in residual_values.items()
                if sym not in known and not value.free_symbols
            }
            if new_residual:
                known.update(new_residual)
                total_residual_solved += solved_count
                changed = True

            if not changed:
                return LengthMessagePassingReport(
                    solved_values=known,
                    rounds=round_idx,
                    promoted_equations=total_promoted,
                    solved_residual_equations=total_residual_solved,
                    remaining_residual_count=len(residual.active),
                    affine_equation_count=len(affine.equations_by_key),
                )

        return LengthMessagePassingReport(
            solved_values=known,
            rounds=self.max_rounds,
            promoted_equations=total_promoted,
            solved_residual_equations=total_residual_solved,
            remaining_residual_count=len(residual.active),
            affine_equation_count=len(affine.equations_by_key),
        )


@dataclass
class RatioMessagePassingReport:
    solved_values: dict["sp.Symbol", "sp.Expr"]
    target_log_value: "sp.Expr | None"
    target_ratio_value: "sp.Expr | None"
    rounds: int
    affine_equation_count: int

    def to_debug_dict(self) -> dict[str, object]:
        return {
            "solved_values": {sym.name: str(val) for sym, val in self.solved_values.items()},
            "target_log_value": None if self.target_log_value is None else str(self.target_log_value),
            "target_ratio_value": None if self.target_ratio_value is None else str(self.target_ratio_value),
            "rounds": self.rounds,
            "affine_equation_count": self.affine_equation_count,
        }


class RatioMessagePassingCoordinator:
    def solve(
        self,
        records: list[EquationRecord],
        *,
        target_symbol: "sp.Symbol",
    ) -> RatioMessagePassingReport:
        affine = AffineEquationSystem("ratio_log_affine")
        affine.bulk_add(records)
        solved = affine.solve_exact()

        target_log_value = solved.get(target_symbol)
        target_ratio_value = None
        if target_log_value is not None and sp is not None:
            try:
                target_ratio_value = sp.simplify(sp.exp(target_log_value))
            except Exception:
                target_ratio_value = None

        return RatioMessagePassingReport(
            solved_values=solved,
            target_log_value=target_log_value,
            target_ratio_value=target_ratio_value,
            rounds=1,
            affine_equation_count=len(affine.equations_by_key),
        )
