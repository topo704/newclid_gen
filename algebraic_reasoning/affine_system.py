from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from newclid.algebraic_reasoning.equation_record import EquationRecord

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.statement import Statement


@dataclass(frozen=True)
class AffineQueryResult:
    value: "sp.Expr | None"
    dependencies: tuple["Statement", ...]
    support_equation_keys: tuple[str, ...] = tuple()
    support_dependencies: tuple["Statement", ...] = tuple()


@dataclass
class AffineEquationSystem:
    name: str
    equations_by_key: dict[str, EquationRecord] = field(default_factory=dict)
    equation_key_by_fingerprint: dict[str, str] = field(default_factory=dict)
    committed_known_values: dict["sp.Symbol", "sp.Expr"] = field(default_factory=dict)
    solved_values: dict["sp.Symbol", "sp.Expr"] = field(default_factory=dict)
    _solve_exact_cache_signature: tuple[str, ...] | None = field(default=None, init=False, repr=False)
    _solve_exact_cache_result: dict["sp.Symbol", "sp.Expr"] = field(default_factory=dict, init=False, repr=False)

    def _invalidate_solve_cache(self) -> None:
        self._solve_exact_cache_signature = None
        self._solve_exact_cache_result = {}

    def remember_known_value(
        self,
        symbol: "sp.Symbol",
        value: "sp.Expr",
        *,
        committed: bool = False,
    ) -> None:
        if sp is None:
            return
        try:
            value = sp.simplify(value)
        except Exception:
            return
        if getattr(value, "free_symbols", set()):
            return
        self.solved_values[symbol] = value
        if committed:
            self.committed_known_values[symbol] = value

    def export_known_values(self) -> dict["sp.Symbol", "sp.Expr"]:
        return dict(self.committed_known_values)

    def export_feedback_known_values(self) -> dict["sp.Symbol", "sp.Expr"]:
        return dict(self.solved_values)

    def _equation_signature(self) -> tuple[str, ...]:
        return tuple(sorted(self.equations_by_key.keys()))

    def _merge_records(self, existing: EquationRecord, incoming: EquationRecord) -> EquationRecord:
        return EquationRecord(
            eq=existing.eq,
            kind=existing.kind,
            source_rule=existing.source_rule,
            source_predicates=tuple(
                sorted(set(existing.source_predicates) | set(incoming.source_predicates))
            ),
            dependencies=tuple(
                sorted(set(existing.dependencies) | set(incoming.dependencies), key=repr)
            ),
            free_symbols=existing.free_symbols,
            canonical_key=existing.canonical_key,
            promoted_from_residual=(
                existing.promoted_from_residual or incoming.promoted_from_residual
            ),
            equation_fingerprint=existing.equation_fingerprint,
        )

    def _is_trivial_equation(self, eq) -> bool:
        if eq in (True, False):
            return True
        if sp is None:
            return False
        if eq in (sp.true, sp.false):
            return True
        try:
            return bool(sp.simplify(eq.lhs - eq.rhs) == 0)
        except Exception:
            return False

    def add_equation(self, record: EquationRecord) -> bool:
        if self._is_trivial_equation(record.eq):
            return False
        if record.canonical_key in self.equations_by_key:
            return False
        if record.equation_fingerprint:
            existing_key = self.equation_key_by_fingerprint.get(record.equation_fingerprint)
            if existing_key is not None:
                existing = self.equations_by_key.get(existing_key)
                if existing is not None:
                    merged = self._merge_records(existing, record)
                    if merged != existing:
                        self.equations_by_key[existing_key] = merged
                    return False
        self.equations_by_key[record.canonical_key] = record
        if record.equation_fingerprint:
            self.equation_key_by_fingerprint[record.equation_fingerprint] = record.canonical_key
        self._invalidate_solve_cache()
        return True

    def bulk_add(self, records: list[EquationRecord]) -> int:
        inserted = 0
        for record in records:
            if self.add_equation(record):
                inserted += 1
        return inserted

    def substitute_knowns(self, mapping: dict["sp.Symbol", "sp.Expr"]) -> bool:
        if sp is None or not mapping:
            return False
        changed = False
        updated: list[EquationRecord] = []
        for key, record in self.equations_by_key.items():
            new_eq = sp.Eq(
                sp.simplify(record.eq.lhs.subs(mapping)),
                sp.simplify(record.eq.rhs.subs(mapping)),
            )
            if new_eq in (True, sp.true):
                changed = True
                continue
            if new_eq in (False, sp.false):
                updated.append(record)
                continue
            if sp.simplify(new_eq.lhs - new_eq.rhs) == 0:
                changed = True
                continue
            new_symbols = tuple(sorted(new_eq.free_symbols, key=lambda s: s.name))
            new_key = str(new_eq)
            updated.append(
                EquationRecord(
                eq=new_eq,
                kind=record.kind,
                source_rule=record.source_rule,
                source_predicates=record.source_predicates,
                dependencies=record.dependencies,
                free_symbols=new_symbols,
                canonical_key=new_key,
                promoted_from_residual=record.promoted_from_residual,
                )
            )
            if new_key != key:
                changed = True
        if changed:
            self.equations_by_key = {}
            self.equation_key_by_fingerprint = {}
            for record in updated:
                self.add_equation(record)
            self._invalidate_solve_cache()
        return changed

    def solve_exact(self) -> dict["sp.Symbol", "sp.Expr"]:
        if sp is None or not self.equations_by_key:
            return {}
        signature = self._equation_signature()
        if self._solve_exact_cache_signature == signature:
            self.solved_values.update(self._solve_exact_cache_result)
            return dict(self._solve_exact_cache_result)
        equations = [record.eq for record in self.equations_by_key.values()]
        symbols = sorted(
            {sym for eq in equations for sym in eq.free_symbols},
            key=lambda s: s.name,
        )
        if not symbols:
            self._solve_exact_cache_signature = signature
            self._solve_exact_cache_result = {}
            return {}
        try:
            matrix, rhs = sp.linear_eq_to_matrix(
                [sp.expand(eq.lhs - eq.rhs) for eq in equations], symbols
            )
            solutions = sp.linsolve((matrix, rhs), symbols)
        except Exception:
            self._solve_exact_cache_signature = signature
            self._solve_exact_cache_result = {}
            return {}
        if not solutions:
            self._solve_exact_cache_signature = signature
            self._solve_exact_cache_result = {}
            return {}
        try:
            solution_tuple = next(iter(solutions))
        except StopIteration:
            self._solve_exact_cache_signature = signature
            self._solve_exact_cache_result = {}
            return {}

        exact: dict["sp.Symbol", "sp.Expr"] = {}
        symbol_set = set(symbols)
        for symbol, value in zip(symbols, solution_tuple):
            value = sp.simplify(value)
            if value.free_symbols & symbol_set:
                continue
            exact[symbol] = value
        self.solved_values.update(exact)
        self._solve_exact_cache_signature = signature
        self._solve_exact_cache_result = dict(exact)
        return exact

    def _dependencies(self) -> tuple["Statement", ...]:
        deps: list["Statement"] = []
        for record in self.equations_by_key.values():
            deps.extend(record.dependencies)
        return tuple(sorted(set(deps), key=repr))

    def _relation_expr_matches_record(self, relation_expr, record: EquationRecord) -> bool:
        if sp is None:
            return False
        try:
            record_expr = sp.simplify(record.eq.lhs - record.eq.rhs)
            relation_expr = sp.simplify(relation_expr)
        except Exception:
            return False
        if record_expr == 0 or relation_expr == 0:
            return False
        try:
            if sp.simplify(record_expr - relation_expr) == 0:
                return True
            if sp.simplify(record_expr + relation_expr) == 0:
                return True
            ratio = sp.simplify(record_expr / relation_expr)
            return bool(ratio != 0 and not getattr(ratio, "free_symbols", set()))
        except Exception:
            return False

    def _support_records_for_relation(self, relation_expr) -> tuple[EquationRecord, ...]:
        if sp is None:
            return tuple()
        matches: list[EquationRecord] = []
        for record in self.equations_by_key.values():
            if self._relation_expr_matches_record(relation_expr, record):
                matches.append(record)
        return tuple(matches)

    def _linear_support_records_for_value(self, expr, value) -> tuple[EquationRecord, ...]:
        if sp is None or not self.equations_by_key:
            return tuple()
        records = list(self.equations_by_key.values())
        symbols = sorted(
            {
                sym
                for record in records
                for sym in record.eq.free_symbols
            }
            | set(getattr(expr, "free_symbols", set())),
            key=lambda s: s.name,
        )
        if not symbols:
            return tuple()
        try:
            lhs_exprs = [sp.expand(record.eq.lhs - record.eq.rhs) for record in records]
            matrix, rhs = sp.linear_eq_to_matrix(lhs_exprs, symbols)
            expr_matrix, expr_rhs = sp.linear_eq_to_matrix([sp.expand(expr)], symbols)
        except Exception:
            return tuple()
        if expr_matrix.rows != 1:
            return tuple()
        coeff_row = expr_matrix.row(0)
        target_rhs = sp.simplify(value - expr_rhs[0])
        try:
            lambdas = sp.MatrixSymbol("lambda", matrix.rows, 1)
        except Exception:
            lambdas = None
        try:
            lambda_symbols = sp.symbols(f"lam0:{matrix.rows}", real=True)
            lambda_col = sp.Matrix(lambda_symbols)
            support_equations = []
            for col_idx in range(matrix.cols):
                support_equations.append(
                    sp.Eq(
                        sp.simplify((matrix.T * lambda_col)[col_idx]),
                        sp.simplify(coeff_row[col_idx]),
                    )
                )
            support_equations.append(
                sp.Eq(
                    sp.simplify((rhs.T * lambda_col)[0]),
                    sp.simplify(target_rhs),
                )
            )
            solutions = sp.solve(support_equations, lambda_symbols, dict=True)
        except Exception:
            return tuple()
        # ``solve`` often leaves a family of lambda values when the equation
        # system is redundant.  A free coefficient is not an obstacle to a
        # certificate: set its remaining parameters to zero and retain the
        # resulting exact linear combination.  The old code discarded the
        # entire witness in that common case, which turned valid Angle/Ratio
        # Chasing conclusions into opaque DDAR labels.
        if not solutions:
            try:
                raw_solutions = sp.linsolve(support_equations, lambda_symbols)
                solutions = [
                    dict(zip(lambda_symbols, tuple(solution)))
                    for solution in raw_solutions
                ]
            except Exception:
                return tuple()
        for sol in solutions:
            free_params = set()
            for value in sol.values():
                free_params.update(getattr(value, "free_symbols", set()))
            # Parameters introduced by SymPy's underdetermined solve can be
            # set to zero without changing the validity of the system.
            normalized = {
                symbol: sp.simplify(value.subs({param: 0 for param in free_params}))
                for symbol, value in sol.items()
            }
            support: list[EquationRecord] = []
            for idx, symbol in enumerate(lambda_symbols):
                coeff = sp.simplify(normalized.get(symbol, 0))
                if coeff == 0:
                    continue
                if coeff.free_symbols:
                    support = []
                    break
                support.append(records[idx])
            if support:
                return tuple(support)
        return tuple()

    def solve_expr(self, expr, *, include_support: bool = True) -> AffineQueryResult:
        if sp is None:
            return AffineQueryResult(None, tuple())
        tmp = AffineEquationSystem(f"{self.name}_query")
        tmp.bulk_add(list(self.equations_by_key.values()))
        target = sp.Symbol(f"{self.name.upper()}__TARGET", real=True)
        query_eq = sp.Eq(target, expr)
        tmp.add_equation(
            EquationRecord(
                eq=query_eq,
                kind=self.name if self.name in {"length_affine", "ratio_log_affine", "angle3_affine", "area3_affine"} else "residual",
                source_rule=f"{self.name}_query",
                source_predicates=(f"{self.name}_query",),
                dependencies=tuple(),
                free_symbols=tuple(sorted(query_eq.free_symbols, key=lambda s: s.name)),
                canonical_key=f"{self.name}_query::{sp.srepr(expr)}",
            )
        )
        solved = tmp.solve_exact()
        value = solved.get(target)
        if value is None:
            return AffineQueryResult(None, tuple())
        value = sp.simplify(value)
        if value.free_symbols:
            return AffineQueryResult(None, tuple())
        if getattr(expr, "is_Symbol", False):
            self.remember_known_value(expr, value)
        support_keys: tuple[str, ...] = tuple()
        dedup_support_deps: tuple["Statement", ...] = tuple()
        if include_support:
            support_records = self._linear_support_records_for_value(expr, value)
            if not support_records:
                relation_expr = sp.simplify(expr - value)
                support_records = self._support_records_for_relation(relation_expr)
            support_keys = tuple(record.canonical_key for record in support_records)
            support_deps: list["Statement"] = []
            for record in support_records:
                support_deps.extend(record.dependencies)
            dedup_support_deps = tuple(sorted(set(support_deps), key=repr))
        return AffineQueryResult(
            value,
            self._dependencies(),
            support_equation_keys=support_keys,
            support_dependencies=dedup_support_deps,
        )
