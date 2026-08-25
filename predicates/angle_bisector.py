from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from matplotlib.axes import Axes
from numpy.random import Generator

from newclid.algebraic_reasoning.tables import Shortcut_Derivation
from newclid.dependencies.dependency import Dependency
from newclid.numerical.draw_figure import draw_segment
from newclid.predicates.equal_angles import EqAngle
from newclid.predicates.predicate import Predicate
from newclid.predicates.three_point_angle import Angle3Eq

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.dependencies.symbols import Point
    from newclid.statement import Statement


class AngleBisector(Predicate):
    """angle_bisector X A B C -
    Represent that BX bisects angle ABC.

    Equivalent to eqangle B A B X B X B C.
    """

    NAME = "angle_bisector"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(set(args)) != 4:
            return None
        x, a, b, c = args
        if cls.compare(a, c) > 0:
            a, c = c, a
        return (x, a, b, c)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: DependencyGraph
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        return (
            tuple(dep_graph.symbols_graph.names2points(preparse)) if preparse else None
        )

    @classmethod
    def _eqangle_args(cls, args: tuple[Any, ...]) -> tuple[Any, ...]:
        x, a, b, c = args
        return (b, a, b, x, b, x, b, c)

    @classmethod
    def _eqangle_stmt(cls, statement: Statement) -> Statement:
        return statement.with_new(EqAngle, cls._eqangle_args(statement.args))

    @classmethod
    def _angle3_eq_args(cls, args: tuple[Any, ...]) -> tuple[Any, ...]:
        x, a, b, c = args
        return (a, b, x, x, b, c)

    @classmethod
    def _angle3_eq_stmt(cls, statement: Statement) -> Statement:
        return statement.with_new(Angle3Eq, cls._angle3_eq_args(statement.args))

    @classmethod
    def check_numerical(cls, statement: Statement) -> bool:
        return cls._eqangle_stmt(statement).check_numerical()

    @classmethod
    def check(cls, statement: Statement) -> bool:
        return cls._eqangle_stmt(statement).check()

    @classmethod
    def add(cls, dep: Dependency) -> None:
        eqangle_stmt = dep.statement.with_new(EqAngle, cls._eqangle_args(dep.statement.args))
        dep.with_new(eqangle_stmt).add()
        angle3_eq_stmt = dep.statement.with_new(Angle3Eq, cls._angle3_eq_args(dep.statement.args))
        dep.with_new(angle3_eq_stmt).add()

    @classmethod
    def why(cls, statement: Statement) -> Dependency:
        return Dependency.mk(
            statement,
            Shortcut_Derivation,
            (cls._eqangle_stmt(statement),),
        )

    @classmethod
    def to_constructive(cls, point: str, args: tuple[str, ...]) -> str:
        x, a, b, c = args
        return f"angle_bisector {x} {a} {b} {c}"

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        x, a, b, c = statement.args
        return (
            f"{b.pretty_name}{x.pretty_name} bisects angle "
            f"{a.pretty_name}{b.pretty_name}{c.pretty_name}"
        )

    @classmethod
    def draw(
        cls,
        ax: Axes,
        args: tuple[Any, ...],
        dep_graph: DependencyGraph,
        rng: Generator,
        draw_annotations: bool = True,
    ) -> None:
        x, a, b, c = args
        draw_segment(ax, b, a)
        draw_segment(ax, b, x)
        draw_segment(ax, b, c)
