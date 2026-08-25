from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from newclid.algebraic_reasoning.equation_record import EquationRecord

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


@dataclass
class ResidualEquationPool:
    active: dict[str, EquationRecord] = field(default_factory=dict)

    def upsert(self, record: EquationRecord) -> bool:
        if record.canonical_key in self.active:
            return False
        self.active[record.canonical_key] = record
        return True

    def bulk_add(self, records: list[EquationRecord]) -> int:
        inserted = 0
        for record in records:
            if self.upsert(record):
                inserted += 1
        return inserted

    def substitute_knowns(self, mapping: dict["sp.Symbol", "sp.Expr"]) -> bool:
        if sp is None or not mapping:
            return False
        changed = False
        updated: dict[str, EquationRecord] = {}
        for key, record in self.active.items():
            new_eq = sp.Eq(
                sp.simplify(record.eq.lhs.subs(mapping)),
                sp.simplify(record.eq.rhs.subs(mapping)),
            )
            if new_eq in (True, sp.true):
                changed = True
                continue
            if new_eq in (False, sp.false):
                updated[key] = record
                continue
            if sp.simplify(new_eq.lhs - new_eq.rhs) == 0:
                changed = True
                continue
            new_symbols = tuple(sorted(new_eq.free_symbols, key=lambda s: s.name))
            new_key = str(new_eq)
            updated[new_key] = EquationRecord(
                eq=new_eq,
                kind=record.kind,
                source_rule=record.source_rule,
                source_predicates=record.source_predicates,
                dependencies=record.dependencies,
                free_symbols=new_symbols,
                canonical_key=new_key,
                promoted_from_residual=record.promoted_from_residual,
            )
            if new_key != key:
                changed = True
        if changed:
            self.active = updated
        return changed

    def pop_promotable_linear_records(
        self,
        *,
        symbol_filter: Callable[["sp.Symbol"], bool] | None = None,
    ) -> list[EquationRecord]:
        if sp is None:
            return []
        promoted: list[EquationRecord] = []
        kept: dict[str, EquationRecord] = {}
        for key, record in self.active.items():
            free_symbols = tuple(sorted(record.eq.free_symbols, key=lambda s: s.name))
            if symbol_filter is not None and not all(
                symbol_filter(symbol) for symbol in free_symbols
            ):
                kept[key] = record
                continue
            if free_symbols:
                try:
                    poly = sp.Poly(sp.expand(record.eq.lhs - record.eq.rhs), *free_symbols)
                    if poly.total_degree() <= 1:
                        promoted.append(
                            EquationRecord(
                                eq=record.eq,
                                kind="length_affine",
                                source_rule=record.source_rule,
                                source_predicates=record.source_predicates,
                                dependencies=record.dependencies,
                                free_symbols=free_symbols,
                                canonical_key=record.canonical_key,
                                promoted_from_residual=True,
                            )
                        )
                        continue
                except Exception:
                    pass
            kept[key] = record
        self.active = kept
        return promoted

    def solve_single_symbol_equations(
        self,
        *,
        positive_symbols: set["sp.Symbol"] | None = None,
        max_vars: int = 2,
        symbol_filter: Callable[["sp.Symbol"], bool] | None = None,
    ) -> tuple[dict["sp.Symbol", "sp.Expr"], int]:
        if sp is None:
            return {}, 0
        solved: dict["sp.Symbol", "sp.Expr"] = {}
        consumed = 0
        kept: dict[str, EquationRecord] = {}
        positive_symbols = positive_symbols or set()
        for key, record in self.active.items():
            free_symbols = tuple(sorted(record.eq.free_symbols, key=lambda s: s.name))
            if len(free_symbols) != 1 or len(free_symbols) > max_vars:
                kept[key] = record
                continue
            symbol = free_symbols[0]
            if symbol_filter is not None and not symbol_filter(symbol):
                kept[key] = record
                continue
            try:
                candidates = sp.solve(record.eq, symbol)
            except Exception:
                kept[key] = record
                continue
            valid: list[sp.Expr] = []
            for value in candidates:
                value = sp.simplify(value)
                if value.free_symbols:
                    continue
                if symbol in positive_symbols:
                    if value.is_real is False:
                        continue
                    try:
                        if float(value) <= 0:
                            continue
                    except Exception:
                        if value.is_positive is not True:
                            continue
                valid.append(value)
            unique: list[sp.Expr] = []
            for value in valid:
                if any(sp.simplify(value - seen) == 0 for seen in unique):
                    continue
                unique.append(value)
            if len(unique) != 1:
                kept[key] = record
                continue
            solved[symbol] = unique[0]
            consumed += 1
        self.active = kept
        return solved, consumed
