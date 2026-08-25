from __future__ import annotations
import logging
from typing import TYPE_CHECKING, Any, Optional

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

from newclid.predicates.constant_length import ConstantLength, ConstantLengthSquared
from newclid.dependencies.dependency import Dependency
from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.predicates.perpendicularity import Perp
from newclid.predicates.predicate import Predicate
from newclid.tools import fraction_to_len, length_expr_to_sympy

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement

PythagorasVerification = "Pythagoras Verification"


def _seg_key(a: Point, b: Point) -> tuple[str, str]:
    return tuple(sorted((a.name, b.name)))


def _find_exact_length_statements(statement: Statement, p: Point, q: Point) -> tuple[Optional[Statement], Optional[Statement]]:
    dep_graph = statement.dep_graph
    target = _seg_key(p, q)
    lconst_stmt = None
    l2const_stmt = None
    for st in dep_graph.hyper_graph.keys():
        if st.predicate.NAME not in {"lconst", "l2const"}:
            continue
        a0, b0, _ = st.args
        if _seg_key(a0, b0) != target:
            continue
        if st.predicate.NAME == "lconst":
            lconst_stmt = st
        else:
            l2const_stmt = st
    return lconst_stmt, l2const_stmt


def _known_square(statement: Statement, p: Point, q: Point) -> tuple[Optional[Any], list[Statement]]:
    lconst_stmt, l2const_stmt = _find_exact_length_statements(statement, p, q)
    deps: list[Statement] = []
    if l2const_stmt is not None:
        deps.append(l2const_stmt)
        return length_expr_to_sympy(l2const_stmt.args[2]), deps
    if lconst_stmt is not None:
        deps.append(lconst_stmt)
        expr = length_expr_to_sympy(lconst_stmt.args[2])
        return sp.simplify(expr ** 2) if sp is not None else expr ** 2, deps
    return None, deps


def _mk_length_statement(
    statement: Statement,
    predicate: type[Predicate],
    p: Point,
    q: Point,
    value: Any,
) -> Optional[Statement]:
    token = fraction_to_len(value)
    return statement.with_new(predicate, (p, q, token))


class PythagoreanPremises(Predicate):
    """PythagoreanPremises a b c
    abc is in the form of a right angled triangle. ab is perpendicular to ac
    """

    NAME = "PythagoreanPremises"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, b, c = args
        if a == b or a == c:
            return None
        b, c = sorted((b, c), key=cls.custom_key)
        return (a, b, c)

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
        args: tuple[Point, ...] = statement.args
        a, b, c = args
        return close_enough(abs((a.num - b.num).dot(a.num - c.num)), 0)

    @classmethod
    def check(cls, statement: Statement) -> bool:
        return statement.why() is not None

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        args: tuple[Point, ...] = statement.args
        a, b, c = args
        return f"Pythagorean Theorem's premises on {a.pretty_name}, {b.pretty_name}, {c.pretty_name} are satisfied"

    @classmethod
    def why(cls, statement: Statement) -> Optional[Dependency]:
        args: tuple[Point, ...] = statement.args
        a, b, c = args
        perp = statement.with_new(Perp, (a, b, a, c))
        perp_check = perp.check()
        if not perp_check:
            return None

        deps: list[Statement] = [perp]
        known_count = 0
        for p0, p1 in ((a, b), (a, c), (b, c)):
            _, stmt_deps = _known_square(statement, p0, p1)
            if stmt_deps:
                known_count += 1
                deps.extend(stmt_deps)
        if known_count < 2:
            return None
        return Dependency.mk(statement, PythagorasVerification, tuple(deps))


class PythagoreanConclusions(Predicate):
    NAME = "PythagoreanConclusions"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        return PythagoreanPremises.preparse(args)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: DependencyGraph
    ) -> Optional[tuple[Any, ...]]:
        return PythagoreanPremises.parse(args, dep_graph)

    @classmethod
    def check_numerical(cls, statement: Statement) -> bool:
        return PythagoreanPremises.check_numerical(statement)

    @classmethod
    def add(cls, dep: Dependency):
        statement = dep.statement
        args: tuple[Point, ...] = statement.args
        a, b, c = args
        perp = statement.with_new(Perp, (a, b, a, c))
        perp_check = perp.check()
        if not perp_check:
            dep.with_new(perp).add()
        if sp is None:
            return

        ab2, _ = _known_square(statement, a, b)
        ac2, _ = _known_square(statement, a, c)
        bc2, _ = _known_square(statement, b, c)

        derived: list[tuple[Point, Point, Any]] = []
        if ab2 is None and bc2 is not None and ac2 is not None:
            derived.append((a, b, sp.simplify(bc2 - ac2)))
            ab2 = sp.simplify(bc2 - ac2)
        if ac2 is None and bc2 is not None and ab2 is not None:
            derived.append((a, c, sp.simplify(bc2 - ab2)))
            ac2 = sp.simplify(bc2 - ab2)
        if bc2 is None and ab2 is not None and ac2 is not None:
            derived.append((b, c, sp.simplify(ab2 + ac2)))
            bc2 = sp.simplify(ab2 + ac2)

        for p0, p1, sq_expr in derived:
            if sq_expr is None:
                continue
            l2_stmt = _mk_length_statement(statement, ConstantLengthSquared, p0, p1, sq_expr)
            if l2_stmt is not None and not l2_stmt.check():
                dep.with_new(l2_stmt).add()

            len_expr = sp.simplify(sp.sqrt(sq_expr))
            l_stmt = _mk_length_statement(statement, ConstantLength, p0, p1, len_expr)
            if l_stmt is not None and not l_stmt.check():
                dep.with_new(l_stmt).add()
