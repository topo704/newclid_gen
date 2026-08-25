from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from newclid.numerical import close_enough
from newclid.predicates.affine_metric import Area3Affine, Area3AffineTerm
from newclid.predicates.constant_area import numeric_area_for_shape
from newclid.predicates.predicate import Predicate

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


def _triangle_area(points: tuple[Any, Any, Any]) -> Optional[float]:
    area = numeric_area_for_shape("triangle", points)
    return None if area is None else float(area)


def _affine_for_midpoint_equal_area(statement: "Statement") -> "Statement":
    r, p, m, q = statement.args
    return statement.with_new(
        Area3Affine,
        (
            (
                Area3AffineTerm(r, p, m, 1),
                Area3AffineTerm(r, m, q, -1),
            ),
            0,
        ),
    )


def _affine_for_midpoint_split_area(statement: "Statement") -> "Statement":
    r, p, m, q = statement.args
    return statement.with_new(
        Area3Affine,
        (
            (
                Area3AffineTerm(r, p, q, 1),
                Area3AffineTerm(r, p, m, -1),
                Area3AffineTerm(r, m, q, -1),
            ),
            0,
        ),
    )


def _affine_for_triangle_split_area(statement: "Statement") -> "Statement":
    r, p, m, q = statement.args
    return statement.with_new(
        Area3Affine,
        (
            (
                Area3AffineTerm(r, p, q, 1),
                Area3AffineTerm(r, p, m, -1),
                Area3AffineTerm(r, m, q, -1),
            ),
            0,
        ),
    )


class _DerivedAreaRelationBase(Predicate):
    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) != 4 or len(set(args)) != 4:
            return None
        return args

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        return (
            tuple(dep_graph.symbols_graph.names2points(preparse)) if preparse else None
        )

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)


class MidpointEqualArea(_DerivedAreaRelationBase):
    NAME = "midpoint_equal_area"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        r, p, m, q = statement.args
        left = _triangle_area((r, p, m))
        right = _triangle_area((r, m, q))
        if left is None or right is None:
            return False
        return close_enough(left, right)

    @classmethod
    def add(cls, dep) -> None:
        dep.with_new(_affine_for_midpoint_equal_area(dep.statement)).add(
            skip_numerical_check=True
        )

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return _affine_for_midpoint_equal_area(statement).check()

    @classmethod
    def why(cls, statement: "Statement"):
        dep = _affine_for_midpoint_equal_area(statement).why()
        return dep.with_new(statement) if dep else None

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        r, p, m, q = statement.args
        return (
            f"[{r.pretty_name}{p.pretty_name}{m.pretty_name}]"
            f" = [{r.pretty_name}{m.pretty_name}{q.pretty_name}]"
        )


class MidpointSplitArea(_DerivedAreaRelationBase):
    NAME = "midpoint_split_area"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        r, p, m, q = statement.args
        whole = _triangle_area((r, p, q))
        left = _triangle_area((r, p, m))
        right = _triangle_area((r, m, q))
        if whole is None or left is None or right is None:
            return False
        return close_enough(whole, left + right)

    @classmethod
    def add(cls, dep) -> None:
        dep.with_new(_affine_for_midpoint_split_area(dep.statement)).add(
            skip_numerical_check=True
        )

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return _affine_for_midpoint_split_area(statement).check()

    @classmethod
    def why(cls, statement: "Statement"):
        dep = _affine_for_midpoint_split_area(statement).why()
        return dep.with_new(statement) if dep else None

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        r, p, m, q = statement.args
        return (
            f"[{r.pretty_name}{p.pretty_name}{q.pretty_name}]"
            f" = [{r.pretty_name}{p.pretty_name}{m.pretty_name}]"
            f" + [{r.pretty_name}{m.pretty_name}{q.pretty_name}]"
        )


class TriangleSplitArea(_DerivedAreaRelationBase):
    NAME = "triangle_split_area"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        r, p, m, q = statement.args
        whole = _triangle_area((r, p, q))
        left = _triangle_area((r, p, m))
        right = _triangle_area((r, m, q))
        if whole is None or left is None or right is None:
            return False
        return close_enough(whole, left + right)

    @classmethod
    def add(cls, dep) -> None:
        dep.with_new(_affine_for_triangle_split_area(dep.statement)).add(
            skip_numerical_check=True
        )

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return _affine_for_triangle_split_area(statement).check()

    @classmethod
    def why(cls, statement: "Statement"):
        dep = _affine_for_triangle_split_area(statement).why()
        return dep.with_new(statement) if dep else None

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        r, p, m, q = statement.args
        return (
            f"[{r.pretty_name}{p.pretty_name}{q.pretty_name}]"
            f" = [{r.pretty_name}{p.pretty_name}{m.pretty_name}]"
            f" + [{r.pretty_name}{m.pretty_name}{q.pretty_name}]"
        )
