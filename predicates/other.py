from __future__ import annotations
from typing import TYPE_CHECKING, Any, Optional
from newclid.dependencies.dependency import Dependency
from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.predicates.predicate import Predicate


if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


class Secant(Predicate):
    NAME = "secant"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        o, a, b, p = args
        a, b = sorted((a, b), key=cls.custom_key)
        return (o, a, b, p)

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
        o, a, b, p = statement.args
        if any(x.num is None for x in (o, a, b, p)):
            return False
        if a == b:
            radius = o.num - a.num
            tangent = p.num - a.num
            return close_enough(radius.dot(tangent), 0.0)
        try:
            coll_stmt = statement.from_tokens(
                ("coll", p.name, a.name, b.name), statement.dep_graph
            )
            cong_stmt = statement.from_tokens(
                ("cong", o.name, a.name, o.name, b.name), statement.dep_graph
            )
        except Exception:
            return False
        return bool(
            coll_stmt
            and cong_stmt
            and coll_stmt.check_numerical()
            and cong_stmt.check_numerical()
        )

    @classmethod
    def _definition_statements(
        cls, statement: Statement,
    ) -> tuple[Statement | None, Statement | None]:
        o, a, b, p = statement.args
        if a == b:
            perp_stmt = statement.from_tokens(
                ("perp", o.name, a.name, a.name, p.name), statement.dep_graph
            )
            cong_stmt = statement.from_tokens(
                ("cong", o.name, a.name, o.name, b.name), statement.dep_graph
            )
            return perp_stmt, cong_stmt
        coll_stmt = statement.from_tokens(
            ("coll", p.name, a.name, b.name), statement.dep_graph
        )
        cong_stmt = statement.from_tokens(
            ("cong", o.name, a.name, o.name, b.name), statement.dep_graph
        )
        return coll_stmt, cong_stmt

    @classmethod
    def check(cls, statement: Statement) -> bool:
        left, right = cls._definition_statements(statement)
        return bool(left and right and left.check() and right.check())

    @classmethod
    def why(cls, statement: Statement) -> Optional[Dependency]:
        left, right = cls._definition_statements(statement)
        if not (left and right and left.check() and right.check()):
            return None
        reason = "Definition of secant"
        return Dependency.mk(statement, reason, (left, right))

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        args: tuple[Point, ...] = statement.args
        o, a, b, p = args
        return f"secant {a.pretty_name}{b.pretty_name} of ⊙{o.pretty_name} through {p.pretty_name}"

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)


class Tangent(Predicate):
    NAME = "tangent"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        return args if len(args) == 3 else None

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
        o, t, p = statement.args
        if any(x.num is None for x in (o, t, p)):
            return False
        return close_enough((o.num - t.num).dot(p.num - t.num), 0.0)

    @classmethod
    def _supporting_circle(cls, statement: Statement) -> Statement | None:
        o, t, _p = statement.args
        candidates: list[Statement] = []
        for st in statement.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "circle" or len(st.args) < 3:
                continue
            center = st.args[0]
            if center.name != o.name:
                continue
            if any(point.name == t.name for point in st.args[1:]):
                candidates.append(st)
        if not candidates:
            return None
        return min(candidates, key=lambda st: (len(st.args), st.to_str()))

    @classmethod
    def _definition_statements(
        cls, statement: Statement,
    ) -> tuple[Statement | None, Statement | None]:
        o, t, p = statement.args
        circle_stmt = cls._supporting_circle(statement)
        perp_stmt = statement.from_tokens(
            ("perp", o.name, t.name, t.name, p.name), statement.dep_graph
        )
        return circle_stmt, perp_stmt

    @classmethod
    def check(cls, statement: Statement) -> bool:
        circle_stmt, perp_stmt = cls._definition_statements(statement)
        return bool(
            circle_stmt
            and perp_stmt
            and circle_stmt.check()
            and perp_stmt.check()
        )

    @classmethod
    def why(cls, statement: Statement) -> Optional[Dependency]:
        circle_stmt, perp_stmt = cls._definition_statements(statement)
        if not (
            circle_stmt
            and perp_stmt
            and circle_stmt.check()
            and perp_stmt.check()
        ):
            return None
        return Dependency.mk(
            statement,
            "Definition of tangent",
            (circle_stmt, perp_stmt),
        )

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        o, t, p = statement.args
        return f"{t.pretty_name}{p.pretty_name} is tangent to circle {o.pretty_name} at {t.pretty_name}"

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)


class ConstLine(Predicate):
    NAME = "constline"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, p, q = args
        p, q = sorted((p, q), key=cls.custom_key)
        return (a, p, q)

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
        # args: tuple[Point, ...] = statement.args
        return True

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        args: tuple[Point, ...] = statement.args
        a, p, q = args
        return f"{a.pretty_name}{p.pretty_name} is same line with {a.pretty_name}{q.pretty_name}"


class EqPoint(Predicate):
    NAME = "eqpoint"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, b = args
        a, b = sorted((a, b), key=cls.custom_key)
        return (a, b)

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
        # args: tuple[Point, ...] = statement.args
        return True

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        args: tuple[Point, ...] = statement.args
        a, b = args
        return f"{a.pretty_name} is same point as {b.pretty_name}"
