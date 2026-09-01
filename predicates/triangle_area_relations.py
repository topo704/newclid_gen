from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from newclid.numerical import close_enough
from newclid.predicates.affine_metric import Area3Affine, Area3AffineTerm
from newclid.predicates.constant_area import numeric_area_for_shape
from newclid.predicates.predicate import Predicate
from newclid.tools import fraction_to_len, str_to_length_expr

if TYPE_CHECKING:
    from newclid.dependencies.symbols import Point
    from newclid.statement import Statement
    from newclid.dependencies.dependency_graph import DependencyGraph


def _canon_triangle_names(cls: type[Predicate], names: tuple[str, str, str]) -> tuple[str, str, str]:
    return tuple(sorted(names, key=cls.custom_key))


class TriangleEqualArea(Predicate):
    NAME = "teqarea"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) != 6:
            return None
        t1 = args[:3]
        t2 = args[3:]
        if len(set(t1)) != 3 or len(set(t2)) != 3:
            return None
        t1 = _canon_triangle_names(cls, t1)
        t2 = _canon_triangle_names(cls, t2)
        if cls.compare(t1, t2) > 0:
            t1, t2 = t2, t1
        return t1 + t2

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        return tuple(dep_graph.symbols_graph.names2points(preparse))

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, b, c, p, q, r = statement.args
        s1 = numeric_area_for_shape("triangle", (a, b, c))
        s2 = numeric_area_for_shape("triangle", (p, q, r))
        if s1 is None or s2 is None:
            return False
        return close_enough(s1, s2)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        a, b, c, p, q, r = statement.args
        affine = statement.with_new(
            Area3Affine,
            (((Area3AffineTerm(a, b, c, 1), Area3AffineTerm(p, q, r, -1)), 0)),
        )
        return affine.check()

    @classmethod
    def add(cls, dep):
        a, b, c, p, q, r = dep.statement.args
        affine = dep.statement.with_new(
            Area3Affine,
            (((Area3AffineTerm(a, b, c, 1), Area3AffineTerm(p, q, r, -1)), 0)),
        )
        dep.with_new(affine).add(skip_numerical_check=True)

    @classmethod
    def why(cls, statement: "Statement"):
        a, b, c, p, q, r = statement.args
        affine = statement.with_new(
            Area3Affine,
            (((Area3AffineTerm(a, b, c, 1), Area3AffineTerm(p, q, r, -1)), 0)),
        )
        dep = affine.why()
        return dep.with_new(statement) if dep else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        a, b, c, p, q, r = statement.args
        return f"[{a.pretty_name}{b.pretty_name}{c.pretty_name}] = [{p.pretty_name}{q.pretty_name}{r.pretty_name}]"


class TriangleAreaRatio(Predicate):
    NAME = "trconst"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) != 7:
            return None
        t1 = args[:3]
        t2 = args[3:6]
        if len(set(t1)) != 3 or len(set(t2)) != 3:
            return None
        ratio = fraction_to_len(str_to_length_expr(args[6]))
        t1 = _canon_triangle_names(cls, t1)
        t2 = _canon_triangle_names(cls, t2)
        if cls.compare(t1, t2) > 0:
            t1, t2 = t2, t1
            ratio = fraction_to_len(1 / str_to_length_expr(ratio))
        return t1 + t2 + (ratio,)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        points = tuple(dep_graph.symbols_graph.names2points(preparse[:6]))
        return points + (str_to_length_expr(preparse[6]),)

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, b, c, p, q, r, ratio = statement.args
        s1 = numeric_area_for_shape("triangle", (a, b, c))
        s2 = numeric_area_for_shape("triangle", (p, q, r))
        if s1 is None or s2 is None or close_enough(s2, 0.0):
            return False
        return close_enough(s1 / s2, float(ratio))

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        a, b, c, p, q, r, ratio = statement.args
        affine = statement.with_new(
            Area3Affine,
            (
                (
                    Area3AffineTerm(a, b, c, 1),
                    Area3AffineTerm(p, q, r, -ratio),
                ),
                0,
            ),
        )
        return affine.check()

    @classmethod
    def add(cls, dep):
        a, b, c, p, q, r, ratio = dep.statement.args
        affine = dep.statement.with_new(
            Area3Affine,
            (
                (
                    Area3AffineTerm(a, b, c, 1),
                    Area3AffineTerm(p, q, r, -ratio),
                ),
                0,
            ),
        )
        dep.with_new(affine).add(skip_numerical_check=True)

    @classmethod
    def why(cls, statement: "Statement"):
        a, b, c, p, q, r, ratio = statement.args
        affine = statement.with_new(
            Area3Affine,
            (
                (
                    Area3AffineTerm(a, b, c, 1),
                    Area3AffineTerm(p, q, r, -ratio),
                ),
                0,
            ),
        )
        dep = affine.why()
        return dep.with_new(statement) if dep else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args[:6]) + (fraction_to_len(args[6]),)

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        a, b, c, p, q, r, ratio = statement.args
        return (
            f"[{a.pretty_name}{b.pretty_name}{c.pretty_name}]"
            f"/[{p.pretty_name}{q.pretty_name}{r.pretty_name}] = {fraction_to_len(ratio)}"
        )
