from __future__ import annotations
from typing import TYPE_CHECKING, Any, Optional

from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.predicates.predicate import Predicate
from newclid.predicates.affine_metric import (
    LengthAffine,
    LengthAffineTerm,
    length_symbol_for_points,
)
from newclid.algebraic_reasoning.tables import Ratio_Chase
from newclid.tools import fraction_to_len, str_to_length_expr
from newclid.dependencies.dependency import Dependency

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.algebraic_reasoning.tables import Table
    from newclid.algebraic_reasoning.tables import SumCV
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


class ConstantLength(Predicate):
    """lconst A B L -
    Represent that the length of segment AB is L

    L should be given as a float.
    """

    NAME = "lconst"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, b, length = args
        if a == b:
            return None
        a, b = sorted((a, b), key=lambda pair: [cls.custom_key(arg) for arg in pair])
        return (a, b, fraction_to_len(str_to_length_expr(length)))

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: DependencyGraph
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        a, b, length = preparse
        return tuple(dep_graph.symbols_graph.names2points((a, b))) + (
            str_to_length_expr(length),
        )

    @classmethod
    def check_numerical(cls, statement: Statement) -> bool:
        args: tuple[Point, Point, Any] = statement.args
        a, b, length = args
        return close_enough(a.num.distance(b.num), float(length))

    @classmethod
    def _prep_ar(cls, statement: Statement) -> tuple[list[SumCV], Table]:
        args: tuple[Point, Point, str] = statement.args
        p0, p1, _ = args
        table = statement.dep_graph.ar.rtable

        return [table.get_equal_elements(table.get_length(p0, p1))], table

    @classmethod
    def add(cls, dep: Dependency) -> None:
        eqs, table = cls._prep_ar(dep.statement)
        for eq in eqs:
            table.add_expr(eq, dep)
        a, b, length = dep.statement.args
        affine = dep.statement.with_new(
            LengthAffine,
            (
                (
                    LengthAffineTerm(a, b, str_to_length_expr("1")),
                ),
                -length,
            ),
        )
        dep.with_new(affine).add(skip_numerical_check=True)
        if sp is not None:
            dep.statement.dep_graph.ar.length_system.remember_known_value(
                length_symbol_for_points(a, b),
                length,
                committed=True,
            )

    @classmethod
    def check(cls, statement: Statement) -> bool:
        eqs, table = cls._prep_ar(statement)
        if all(table.expr_delta(eq) for eq in eqs):
            return True
        a, b, length = statement.args
        affine = statement.with_new(
            LengthAffine,
            (
                (
                    LengthAffineTerm(a, b, str_to_length_expr("1")),
                ),
                -length,
            ),
        )
        return affine.check()

    @classmethod
    def why(cls, statement: Statement) -> Dependency:
        eqs, table = cls._prep_ar(statement)
        why: list[Dependency] = []
        try:
            for eq in eqs:
                why.extend(table.why(eq))
        except Exception:
            why = []
        if not why:
            a, b, length = statement.args
            affine = statement.with_new(
                LengthAffine,
                (
                    (
                        LengthAffineTerm(a, b, str_to_length_expr("1")),
                    ),
                    -length,
                ),
            )
            dep = affine.why()
            if dep is not None:
                return Dependency.mk(statement, Ratio_Chase, dep.why)
        return Dependency.mk(
            statement, Ratio_Chase, tuple(dep.statement for dep in why)
        )

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return (args[0].name, args[1].name, fraction_to_len(args[2]))

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        a, b, length = statement.args
        return f"{a.pretty_name}{b.pretty_name} = {fraction_to_len(length)}"


class ConstantLengthSquared(Predicate):
    """l2const A B V -
    Represent that squared length AB^2 is V.
    """

    NAME = "l2const"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, b, value = args
        if a == b:
            return None
        a, b = sorted((a, b), key=lambda pair: [cls.custom_key(arg) for arg in pair])
        return (a, b, fraction_to_len(str_to_length_expr(value)))

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: DependencyGraph
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        a, b, value = preparse
        return tuple(dep_graph.symbols_graph.names2points((a, b))) + (
            str_to_length_expr(value),
        )

    @classmethod
    def check_numerical(cls, statement: Statement) -> bool:
        a, b, value = statement.args
        return close_enough((a.num.distance(b.num) ** 2), float(value))

    @classmethod
    def check(cls, statement: Statement) -> bool:
        return False

    @classmethod
    def add(cls, dep: Dependency) -> None:
        if sp is None:
            return
        a, b, value = dep.statement.args
        try:
            root_value = sp.simplify(sp.sqrt(value))
            if getattr(root_value, "free_symbols", set()):
                return
            if float(root_value) <= 0:
                return
        except Exception:
            return
        affine = dep.statement.with_new(
            LengthAffine,
            (
                (
                    LengthAffineTerm(a, b, str_to_length_expr("1")),
                ),
                -root_value,
            ),
        )
        dep.with_new(affine).add(skip_numerical_check=True)
        dep.statement.dep_graph.ar.length_system.remember_known_value(
            length_symbol_for_points(a, b),
            root_value,
            committed=True,
        )

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        a, b, value = args
        return (a.name, b.name, fraction_to_len(value))

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        a, b, value = statement.args
        return f"{a.pretty_name}{b.pretty_name}² = {fraction_to_len(value)}"


class LCompute(Predicate):
    """lcompute A B"""

    NAME = "lcompute"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, b = args
        if a == b:
            return None
        return tuple(sorted((a, b), key=cls.custom_key))

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: DependencyGraph
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        return (
            tuple(dep_graph.symbols_graph.names2points(preparse)) if preparse else None
        )

    @classmethod
    def check_numerical(cls, statement: Statement) -> bool:
        a, b = statement.args
        return close_enough(a.num.distance(b.num), a.num.distance(b.num))

    @classmethod
    def _find_existing_lconst(cls, statement: Statement) -> Optional[Statement]:
        a, b = statement.args
        target = tuple(sorted((a.name, b.name), key=cls.custom_key))
        for st in statement.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "lconst":
                continue
            p, q, _ = st.args
            if tuple(sorted((p.name, q.name), key=cls.custom_key)) == target:
                return st
        return None

    @classmethod
    def check(cls, statement: Statement) -> bool:
        existing = cls._find_existing_lconst(statement)
        return bool(existing and existing.check())

    @classmethod
    def why(cls, statement: Statement):
        existing = cls._find_existing_lconst(statement)
        return existing.why() if existing else None

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        a, b = statement.args
        existing = cls._find_existing_lconst(statement)
        if existing:
            _, _, length = existing.args
            return f"{a.pretty_name}{b.pretty_name} = {fraction_to_len(length)}"
        return f"{a.pretty_name}{b.pretty_name} = {a.num.distance(b.num):.6g}"
