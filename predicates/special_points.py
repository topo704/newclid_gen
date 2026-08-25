from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from newclid.predicates.predicate import Predicate

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


class _PointTuplePredicate(Predicate):
    ARITY = 0

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) != cls.ARITY:
            return None
        if len(set(args)) != len(args):
            return None
        return args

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
        return True

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return False

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))


class Incenter(_PointTuplePredicate):
    NAME = "incenter"
    ARITY = 4


class Incenter2(_PointTuplePredicate):
    NAME = "incenter2"
    ARITY = 7
