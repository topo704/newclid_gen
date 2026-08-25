from __future__ import annotations

from dataclasses import dataclass
import os
from typing import TYPE_CHECKING, Literal

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.statement import Statement


EquationKind = Literal[
    "length_affine", "ratio_log_affine", "angle3_affine", "area3_affine", "residual"
]


def equation_fingerprint_dedup_enabled() -> bool:
    return os.getenv("GENESISGEO_EQUATION_FINGERPRINT_DEDUP", "1") == "1"


def normalize_equation_expr(eq: "sp.Equality"):
    if sp is None:
        raise RuntimeError("sympy is required for equation normalization")
    if eq in (True, False, sp.true, sp.false):
        return sp.Integer(0)
    expr = sp.expand(sp.together(sp.simplify(eq.lhs - eq.rhs)))
    if expr == 0:
        return sp.Integer(0)
    symbols = tuple(sorted(expr.free_symbols, key=lambda s: s.name))
    if not symbols:
        return sp.Integer(1)
    try:
        poly = sp.Poly(expr, *symbols, domain="EX")
        terms = poly.terms()
    except Exception:
        terms = []
    if not terms:
        return sp.expand(sp.together(sp.simplify(expr)))
    lead_coeff = sp.simplify(terms[0][1])
    if lead_coeff == 0:
        return sp.Integer(0)
    return sp.expand(sp.together(sp.simplify(expr / lead_coeff)))


def equation_fingerprint(eq: "sp.Equality") -> str:
    if sp is None:
        raise RuntimeError("sympy is required for equation fingerprints")
    if not equation_fingerprint_dedup_enabled():
        return ""
    if eq in (True, False, sp.true, sp.false):
        return ""
    normalized = normalize_equation_expr(eq)
    return sp.srepr(normalized)


@dataclass(frozen=True)
class EquationRecord:
    eq: "sp.Equality"
    kind: EquationKind
    source_rule: str
    source_predicates: tuple[str, ...]
    dependencies: tuple["Statement", ...]
    free_symbols: tuple["sp.Symbol", ...]
    canonical_key: str
    promoted_from_residual: bool = False
    equation_fingerprint: str = ""

    def __post_init__(self) -> None:
        if sp is None:
            return
        if not self.equation_fingerprint:
            fingerprint = equation_fingerprint(self.eq)
            if fingerprint:
                object.__setattr__(self, "equation_fingerprint", fingerprint)
