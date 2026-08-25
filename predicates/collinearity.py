from __future__ import annotations
from itertools import combinations
from typing import TYPE_CHECKING, Any, Optional

from matplotlib.axes import Axes
from newclid.dependencies.dependency import NUMERICAL_CHECK, Dependency
from newclid.dependencies.symbols import Line, Point
from newclid.numerical import close_enough
from newclid.numerical.draw_figure import draw_segment
from newclid.numerical.geometries import LineNum
from newclid.predicates.angle_bridge import apply_predicate_bridges
from newclid.predicates.derived_area_relations import TriangleSplitArea
from newclid.predicates.predicate import Predicate
from numpy.random import Generator

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


def _collinear_between(a: Point, m: Point, b: Point) -> bool:
    am = m.num - a.num
    bm = m.num - b.num
    return am.dot(bm) < 0 or close_enough(am.dot(bm), 0.0)


class Coll(Predicate):
    """coll A B C ... -
    Represent that the 3 (or more) points in the arguments are collinear."""

    NAME = "coll"

    @classmethod
    def preparse(cls, args: tuple[str, ...]):
        if len(args) <= 2 or len(args) != len(set(args)):
            return None
        return tuple(sorted(args, key=cls.custom_key))

    @classmethod
    def parse(cls, args: tuple[str, ...], dep_graph: DependencyGraph):
        preparse = cls.preparse(args)
        return (
            tuple(dep_graph.symbols_graph.names2points(preparse)) if preparse else None
        )

    @classmethod
    def check_numerical(cls, statement: Statement) -> bool:
        points: tuple[Point, ...] = tuple(statement.args)
        try:
            line = LineNum(points[0].num, points[1].num)
        except Exception:
            return False
        return all(line.point_at(p.num.x, p.num.y) is not None for p in points[2:])

    @classmethod
    def check(cls, statement: Statement) -> bool:
        try:
            return Line.check_coll(statement.args)
        except Exception:
            return False

    @classmethod
    def why(cls, statement: Statement) -> Dependency:
        return Line.why_coll(statement)

    @classmethod
    def add(cls, dep: Dependency):
        rep, merged = Line.make_coll(dep.statement.args, dep)
        table = dep.statement.dep_graph.ar.atable
        for line in merged:
            table.add_expr(table.get_equal_elements_up_to(rep.name, line.name), dep)
        apply_predicate_bridges(dep)
        all_points = dep.statement.dep_graph.symbols_graph.nodes_of_type(Point)
        for x, y, z in combinations(dep.statement.args, 3):
            split: tuple[Point, Point, Point] | None = None
            if _collinear_between(x, y, z):
                split = (x, y, z)
            elif _collinear_between(y, x, z):
                split = (y, x, z)
            elif _collinear_between(x, z, y):
                split = (x, z, y)
            if split is None:
                continue
            p, m, q = split
            for r in all_points:
                if r.name in {p.name, m.name, q.name}:
                    continue
                split_area = dep.statement.with_new(TriangleSplitArea, (r, p, m, q))
                dep.with_new(split_area).add(skip_numerical_check=True)

    @classmethod
    def to_constructive(cls, point: str, args: tuple[str, ...]) -> str:
        a, b, c = args
        if point == b:
            a, b = b, a
        if point == c:
            a, b, c = c, a, b
        return f"on_line {a} {b} {c}"

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        return f"{', '.join(p.pretty_name for p in statement.args)} are collinear"

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)

    @classmethod
    def draw(
        cls,
        ax: Axes,
        args: tuple[Any, ...],
        dep_graph: DependencyGraph,
        rng: Generator,
        draw_annotations: bool = True,
    ):
        for k in range(len(args) - 1):
            draw_segment(ax, args[k], args[k + 1])


class NColl(Predicate):
    """ncoll A B C ... -
    Represent that any of the 3 (or mo}re) points is not aligned with the others.

    Numerical only.
    """

    NAME = "ncoll"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        return Coll.preparse(args)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: DependencyGraph
    ) -> Optional[tuple[Any, ...]]:
        return Coll.parse(args, dep_graph)

    @classmethod
    def check_numerical(cls, statement: Statement) -> bool:
        return not Coll.check_numerical(statement)

    @classmethod
    def check(cls, statement: Statement) -> bool:
        return True

    @classmethod
    def why(cls, statement: Statement) -> Dependency:
        return Dependency.mk(statement, NUMERICAL_CHECK, tuple())

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        return f"{', '.join(p.pretty_name for p in statement.args)} are not collinear"
