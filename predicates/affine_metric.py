from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from newclid.algebraic_reasoning.equation_record import EquationRecord
from newclid.algebraic_reasoning.tables import Shortcut_Derivation
from newclid.dependencies.dependency import Dependency
from newclid.numerical import close_enough
from newclid.numerical.ordinary_angles import ordinary_angle
from newclid.predicates.predicate import Predicate
from newclid.tools import fraction_to_len, str_to_length_expr

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.algebraic_reasoning.affine_system import AffineQueryResult
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.dependencies.symbols import Point
    from newclid.statement import Statement


@dataclass(frozen=True)
class LengthAffineTerm:
    p: "Point"
    q: "Point"
    coeff: Any


@dataclass(frozen=True)
class Angle3AffineTerm:
    a: "Point"
    b: "Point"
    c: "Point"
    coeff: Any


@dataclass(frozen=True)
class Area3AffineTerm:
    a: "Point"
    b: "Point"
    c: "Point"
    coeff: Any


def _simplify_numeric(token: str) -> Any:
    if sp is None:
        return str_to_length_expr(token)
    return sp.simplify(str_to_length_expr(token))


def _expr_to_token(expr: Any) -> str:
    return fraction_to_len(expr)


def _triangle_area_numeric(a: "Point", b: "Point", c: "Point") -> float:
    return abs(
        (b.num.x - a.num.x) * (c.num.y - a.num.y)
        - (b.num.y - a.num.y) * (c.num.x - a.num.x)
    ) / 2.0


def _canonical_angle_names(cls: type[Predicate], a: str, b: str, c: str) -> Optional[tuple[str, str, str]]:
    if len({a, b, c}) < 3:
        return None
    if cls.compare(a, c) <= 0:
        return (a, b, c)
    return (c, b, a)


def _canonical_triangle_names(cls: type[Predicate], a: str, b: str, c: str) -> Optional[tuple[str, str, str]]:
    if len({a, b, c}) < 3:
        return None
    return tuple(sorted((a, b, c), key=cls.custom_key))


def length_symbol_for_points(a: "Point", b: "Point"):
    if sp is None:
        raise RuntimeError("sympy is required for length affine support")
    x, y = sorted((a.name, b.name), key=Predicate.custom_key)
    return sp.Symbol(f"LEN__{x}__{y}", real=True)


def build_length_affine_expr(terms: tuple[LengthAffineTerm, ...], const: Any):
    if sp is None:
        raise RuntimeError("sympy is required for length affine support")
    expr = sp.Integer(0)
    for term in terms:
        expr += sp.simplify(term.coeff) * length_symbol_for_points(term.p, term.q)
    expr += sp.simplify(const)
    return sp.simplify(expr)


def add_length_affine_statement(statement: "Statement") -> bool:
    if sp is None:
        return False
    terms, const = statement.args
    expr = build_length_affine_expr(terms, const)
    record = statement.dep_graph.ar.length_system.add_equation(
        EquationRecord(
            eq=sp.Eq(expr, 0),
            kind="length_affine",
            source_rule="length_affine",
            source_predicates=("length_affine",),
            dependencies=(statement,),
            free_symbols=tuple(sorted(expr.free_symbols, key=lambda s: s.name)),
            canonical_key=f"length_affine::{statement.to_str()}",
        )
    )
    return record


def check_length_affine_statement(statement: "Statement") -> bool:
    if sp is None:
        return False
    terms, const = statement.args
    result = statement.dep_graph.ar.length_system.solve_expr(build_length_affine_expr(terms, const))
    return result.value == 0


def why_length_affine_statement(statement: "Statement") -> tuple["Statement", ...]:
    if sp is None:
        return tuple()
    terms, const = statement.args
    result = statement.dep_graph.ar.length_system.solve_expr(build_length_affine_expr(terms, const))
    return result.dependencies


class _AffinePredicateBase(Predicate):
    TERM_SIZE: int
    TERM_CLS: Any
    PRETTY_NAME: str

    @classmethod
    def _parse_count(cls, args: tuple[str, ...]) -> int:
        body = len(args) - 1
        if body < cls.TERM_SIZE or body % cls.TERM_SIZE != 0:
            raise ValueError(
                f"{cls.NAME} expects n terms of size {cls.TERM_SIZE} followed by one const; got {len(args)} tokens"
            )
        return body // cls.TERM_SIZE

    @classmethod
    def _format_affine(cls, statement: "Statement") -> str:
        terms, const = statement.args
        parts: list[str] = []
        for term in terms:
            coeff = _expr_to_token(term.coeff)
            if isinstance(term, LengthAffineTerm):
                atom = f"|{term.p.name}{term.q.name}|"
            elif isinstance(term, Angle3AffineTerm):
                atom = f"angle({term.a.name},{term.b.name},{term.c.name})"
            else:
                atom = f"area({term.a.name},{term.b.name},{term.c.name})"
            parts.append(f"{coeff}*{atom}")
        parts.append(_expr_to_token(const))
        return " + ".join(parts) + " = 0"


class LengthAffine(_AffinePredicateBase):
    NAME = "length_affine"
    TERM_SIZE = 3
    TERM_CLS = LengthAffineTerm
    PRETTY_NAME = "length affine"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        n_terms = cls._parse_count(args)
        merged: dict[tuple[str, str], Any] = {}
        for i in range(n_terms):
            p, q, coeff = args[3 * i : 3 * i + 3]
            if p == q:
                return None
            a, b = sorted((p, q), key=cls.custom_key)
            merged[(a, b)] = sp.simplify(merged.get((a, b), 0) + _simplify_numeric(coeff)) if sp is not None else merged.get((a, b), 0) + _simplify_numeric(coeff)
        const = _simplify_numeric(args[-1])
        terms: list[str] = []
        for (a, b), coeff in sorted(merged.items(), key=lambda kv: (cls.custom_key(kv[0][0]), cls.custom_key(kv[0][1]))):
            if sp is not None and sp.simplify(coeff) == 0:
                continue
            terms.extend((a, b, _expr_to_token(coeff)))
        if not terms:
            terms = [args[0], args[1], "0"]
        return tuple(terms + [_expr_to_token(const)])

    @classmethod
    def parse(cls, args: tuple[str, ...], dep_graph: "DependencyGraph") -> Optional[tuple[Any, ...]]:
        preparsed = cls.preparse(args)
        if not preparsed:
            return None
        n_terms = (len(preparsed) - 1) // 3
        terms: list[LengthAffineTerm] = []
        for i in range(n_terms):
            p, q, coeff = preparsed[3 * i : 3 * i + 3]
            pp, qq = dep_graph.symbols_graph.names2points((p, q))
            terms.append(LengthAffineTerm(pp, qq, _simplify_numeric(coeff)))
        return (tuple(terms), _simplify_numeric(preparsed[-1]))

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        terms, const = statement.args
        total = sum(float(term.coeff) * term.p.num.distance(term.q.num) for term in terms) + float(const)
        return close_enough(total, 0.0)

    @classmethod
    def add(cls, dep: Dependency) -> None:
        add_length_affine_statement(dep.statement)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return check_length_affine_statement(statement)

    @classmethod
    def why(cls, statement: "Statement") -> Optional[Dependency]:
        deps = why_length_affine_statement(statement)
        return Dependency.mk(statement, "Length Affine", deps) if deps else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        terms, const = args
        out: list[str] = []
        for term in terms:
            out.extend((term.p.name, term.q.name, _expr_to_token(term.coeff)))
        out.append(_expr_to_token(const))
        return tuple(out)

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        return cls._format_affine(statement)

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))


class Angle3Affine(_AffinePredicateBase):
    NAME = "angle3_affine"
    TERM_SIZE = 4
    TERM_CLS = Angle3AffineTerm
    PRETTY_NAME = "angle affine"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        n_terms = cls._parse_count(args)
        merged: dict[tuple[str, str, str], Any] = {}
        for i in range(n_terms):
            a, b, c, coeff = args[4 * i : 4 * i + 4]
            triple = _canonical_angle_names(cls, a, b, c)
            if triple is None:
                return None
            merged[triple] = sp.simplify(merged.get(triple, 0) + _simplify_numeric(coeff)) if sp is not None else merged.get(triple, 0) + _simplify_numeric(coeff)
        const = _simplify_numeric(args[-1])
        terms: list[str] = []
        for triple, coeff in sorted(merged.items(), key=lambda kv: tuple(cls.custom_key(v) for v in kv[0])):
            if sp is not None and sp.simplify(coeff) == 0:
                continue
            terms.extend(triple + (_expr_to_token(coeff),))
        if not terms:
            terms = [args[0], args[1], args[2], "0"]
        return tuple(terms + [_expr_to_token(const)])

    @classmethod
    def parse(cls, args: tuple[str, ...], dep_graph: "DependencyGraph") -> Optional[tuple[Any, ...]]:
        preparsed = cls.preparse(args)
        if not preparsed:
            return None
        n_terms = (len(preparsed) - 1) // 4
        terms: list[Angle3AffineTerm] = []
        for i in range(n_terms):
            a, b, c, coeff = preparsed[4 * i : 4 * i + 4]
            pa, pb, pc = dep_graph.symbols_graph.names2points((a, b, c))
            terms.append(Angle3AffineTerm(pa, pb, pc, _simplify_numeric(coeff)))
        return (tuple(terms), _simplify_numeric(preparsed[-1]))

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        terms, const = statement.args
        total = float(const)
        for term in terms:
            ang = ordinary_angle(term.a.num, term.b.num, term.c.num)
            if ang is None:
                return False
            total += float(term.coeff) * float(ang) / float(sp.pi if sp is not None else 3.141592653589793)
        return close_enough(total, 0.0)

    @classmethod
    def add(cls, dep: Dependency) -> None:
        dep.statement.dep_graph.ar.angle3_system.add_affine(dep.statement)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return statement.dep_graph.ar.angle3_system.check_affine(statement)

    @classmethod
    def why(cls, statement: "Statement") -> Optional[Dependency]:
        deps = statement.dep_graph.ar.angle3_system.why_affine(statement)
        return Dependency.mk(statement, "Angle3 Affine", deps) if deps else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        terms, const = args
        out: list[str] = []
        for term in terms:
            out.extend((term.a.name, term.b.name, term.c.name, _expr_to_token(term.coeff)))
        out.append(_expr_to_token(const))
        return tuple(out)

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        return cls._format_affine(statement)

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))


class Area3Affine(_AffinePredicateBase):
    NAME = "area3_affine"
    TERM_SIZE = 4
    TERM_CLS = Area3AffineTerm
    PRETTY_NAME = "area affine"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        n_terms = cls._parse_count(args)
        merged: dict[tuple[str, str, str], Any] = {}
        for i in range(n_terms):
            a, b, c, coeff = args[4 * i : 4 * i + 4]
            triple = _canonical_triangle_names(cls, a, b, c)
            if triple is None:
                return None
            merged[triple] = sp.simplify(merged.get(triple, 0) + _simplify_numeric(coeff)) if sp is not None else merged.get(triple, 0) + _simplify_numeric(coeff)
        const = _simplify_numeric(args[-1])
        terms: list[str] = []
        for triple, coeff in sorted(merged.items(), key=lambda kv: tuple(cls.custom_key(v) for v in kv[0])):
            if sp is not None and sp.simplify(coeff) == 0:
                continue
            terms.extend(triple + (_expr_to_token(coeff),))
        if not terms:
            terms = [args[0], args[1], args[2], "0"]
        return tuple(terms + [_expr_to_token(const)])

    @classmethod
    def parse(cls, args: tuple[str, ...], dep_graph: "DependencyGraph") -> Optional[tuple[Any, ...]]:
        preparsed = cls.preparse(args)
        if not preparsed:
            return None
        n_terms = (len(preparsed) - 1) // 4
        terms: list[Area3AffineTerm] = []
        for i in range(n_terms):
            a, b, c, coeff = preparsed[4 * i : 4 * i + 4]
            pa, pb, pc = dep_graph.symbols_graph.names2points((a, b, c))
            terms.append(Area3AffineTerm(pa, pb, pc, _simplify_numeric(coeff)))
        return (tuple(terms), _simplify_numeric(preparsed[-1]))

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        terms, const = statement.args
        total = float(const)
        for term in terms:
            area = _triangle_area_numeric(term.a, term.b, term.c)
            total += float(term.coeff) * float(area)
        return close_enough(total, 0.0)

    @classmethod
    def add(cls, dep: Dependency) -> None:
        dep.statement.dep_graph.ar.area3_system.add_affine(dep.statement)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return statement.dep_graph.ar.area3_system.check_affine(statement)

    @classmethod
    def why(cls, statement: "Statement") -> Optional[Dependency]:
        deps = statement.dep_graph.ar.area3_system.why_affine(statement)
        return Dependency.mk(statement, Shortcut_Derivation, deps) if deps else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        terms, const = args
        out: list[str] = []
        for term in terms:
            out.extend((term.a.name, term.b.name, term.c.name, _expr_to_token(term.coeff)))
        out.append(_expr_to_token(const))
        return tuple(out)

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        return cls._format_affine(statement)

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))
