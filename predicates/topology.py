from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from newclid.dependencies.dependency import DIAGRAM_TOPOLOGY, NUMERICAL_CHECK, Dependency
from newclid.dependencies.symbols import Point
from newclid.numerical import nearly_zero
from newclid.numerical.geometries import LineNum
from newclid.predicates.angle_bridge import apply_predicate_bridges
from newclid.predicates.collinearity import Coll
from newclid.predicates.predicate import Predicate
from newclid.symbolic_fallback import trusted_coordinate_topology_statement

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


def _canon_endpoint_pair(cls: type[Predicate], a: str, c: str) -> tuple[str, str]:
    if cls.compare(a, c) <= 0:
        return (a, c)
    return (c, a)


class Between(Predicate):
    NAME = "between"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, b, c = args
        if len({a, b, c}) < 3:
            return None
        a, c = _canon_endpoint_pair(cls, a, c)
        return (a, b, c)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        return (
            tuple(dep_graph.symbols_graph.names2points(preparse)) if preparse else None
        )

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, b, c = statement.args
        if not Coll.check_numerical(statement.with_new(Coll, (a, b, c))):
            return False
        return (a.num - b.num).dot(c.num - b.num) <= 0

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return True

    @classmethod
    def why(cls, statement: "Statement") -> Dependency:
        reason = (
            DIAGRAM_TOPOLOGY
            if trusted_coordinate_topology_statement(statement)
            else NUMERICAL_CHECK
        )
        return Dependency.mk(statement, reason, tuple())

    @classmethod
    def add(cls, dep: Dependency) -> None:
        apply_predicate_bridges(dep)
        dep.statement.dep_graph.close_visible_segments_by_between()

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)


class SameRay(Predicate):
    NAME = "same_ray"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, o, b = args
        if len({a, o, b}) < 3:
            return None
        a, b = _canon_endpoint_pair(cls, a, b)
        return (a, o, b)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        return (
            tuple(dep_graph.symbols_graph.names2points(preparse)) if preparse else None
        )

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, o, b = statement.args
        coll_stmt = statement.with_new(Coll, (a, o, b))
        if not coll_stmt.check_numerical():
            return False
        return (a.num - o.num).dot(b.num - o.num) > 0

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return True

    @classmethod
    def why(cls, statement: "Statement") -> Dependency:
        reason = (
            DIAGRAM_TOPOLOGY
            if trusted_coordinate_topology_statement(statement)
            else NUMERICAL_CHECK
        )
        return Dependency.mk(statement, reason, tuple())

    @classmethod
    def add(cls, dep: Dependency) -> None:
        apply_predicate_bridges(dep)

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)


class OppRay(Predicate):
    NAME = "opp_ray"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        return SameRay.preparse(args)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        return SameRay.parse(args, dep_graph)

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, o, b = statement.args
        coll_stmt = statement.with_new(Coll, (a, o, b))
        if not coll_stmt.check_numerical():
            return False
        return (a.num - o.num).dot(b.num - o.num) < 0

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return True

    @classmethod
    def why(cls, statement: "Statement") -> Dependency:
        reason = (
            DIAGRAM_TOPOLOGY
            if trusted_coordinate_topology_statement(statement)
            else NUMERICAL_CHECK
        )
        return Dependency.mk(statement, reason, tuple())

    @classmethod
    def add(cls, dep: Dependency) -> None:
        apply_predicate_bridges(dep)

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)


class SameSideLine(Predicate):
    NAME = "same_side_line"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, b, c, d = args
        if len({a, b, c, d}) < 4:
            return None
        a, b = _canon_endpoint_pair(cls, a, b)
        c, d = _canon_endpoint_pair(cls, c, d)
        head = (a, b, c, d)
        tail = (a, b, d, c)
        return head if cls.compare(head, tail) <= 0 else tail

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        return (
            tuple(dep_graph.symbols_graph.names2points(preparse)) if preparse else None
        )

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, b, c, d = statement.args
        try:
            line = LineNum(c.num, d.num)
        except Exception:
            return False
        return line.same_side(a.num, b.num)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return True

    @classmethod
    def why(cls, statement: "Statement") -> Dependency:
        return Dependency.mk(statement, NUMERICAL_CHECK, tuple())

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)


class OppSideLine(Predicate):
    NAME = "opp_side_line"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        return SameSideLine.preparse(args)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        return SameSideLine.parse(args, dep_graph)

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, b, c, d = statement.args
        try:
            line = LineNum(c.num, d.num)
        except Exception:
            return False
        return line.diff_side(a.num, b.num)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return True

    @classmethod
    def why(cls, statement: "Statement") -> Dependency:
        return Dependency.mk(statement, NUMERICAL_CHECK, tuple())

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)
