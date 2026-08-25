from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from newclid.numerical import close_enough
from newclid.predicates.predicate import Predicate
from newclid.tools import fraction_to_len, str_to_length_expr

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.dependencies.symbols import Point
    from newclid.statement import Statement


def _perimeter_edges(shape: str, points: tuple["Point", ...]) -> tuple[tuple["Point", "Point"], ...]:
    if len(points) < 2:
        return tuple()
    return tuple((points[i], points[(i + 1) % len(points)]) for i in range(len(points)))


def numeric_perimeter_for_shape(shape: str, points: tuple["Point", ...]) -> Optional[float]:
    if any(getattr(p, "num", None) is None for p in points):
        return None
    edges = _perimeter_edges(shape, points)
    if not edges:
        return None
    return sum(a.num.distance(b.num) for a, b in edges)


class PerimeterConstant(Predicate):
    NAME = "pconst"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) < 4:
            return None
        shape = args[0]
        value = args[-1]
        points = args[1:-1]
        if len(points) < 3 or len(points) != len(set(points)):
            return None
        return (shape,) + points + (fraction_to_len(str_to_length_expr(value)),)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        shape = preparse[0]
        points = tuple(dep_graph.symbols_graph.names2points(preparse[1:-1]))
        return (shape,) + points + (str_to_length_expr(preparse[-1]),)

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        shape = statement.args[0]
        points = statement.args[1:-1]
        value = statement.args[-1]
        actual = numeric_perimeter_for_shape(shape, points)
        return bool(actual is not None and close_enough(actual, float(value)))

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return statement in statement.dep_graph.hyper_graph

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        shape = args[0]
        points = args[1:-1]
        value = args[-1]
        return (shape,) + tuple(p.name for p in points) + (fraction_to_len(value),)

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        shape = statement.args[0]
        points = statement.args[1:-1]
        value = statement.args[-1]
        return f"perimeter({shape} {' '.join(p.pretty_name for p in points)}) = {fraction_to_len(value)}"


class PCompute(Predicate):
    NAME = "pcompute"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) < 4:
            return None
        shape = args[0]
        points = args[1:]
        if len(points) < 3 or len(points) != len(set(points)):
            return None
        return (shape,) + points

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        shape = preparse[0]
        points = tuple(dep_graph.symbols_graph.names2points(preparse[1:]))
        return (shape,) + points

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        shape = statement.args[0]
        points = statement.args[1:]
        return numeric_perimeter_for_shape(shape, points) is not None

    @classmethod
    def _find_existing_pconst(cls, statement: "Statement") -> Optional["Statement"]:
        shape = statement.args[0]
        points = statement.args[1:]
        target = (shape,) + tuple(p.name for p in points)
        for st in statement.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "pconst":
                continue
            st_shape = st.args[0]
            st_points = st.args[1:-1]
            if (st_shape,) + tuple(p.name for p in st_points) == target:
                return st
        return None

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        existing = cls._find_existing_pconst(statement)
        return bool(existing and existing.check())

    @classmethod
    def why(cls, statement: "Statement"):
        existing = cls._find_existing_pconst(statement)
        return existing.why() if existing else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        shape = args[0]
        points = args[1:]
        return (shape,) + tuple(p.name for p in points)

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        shape = statement.args[0]
        points = statement.args[1:]
        return f"compute perimeter({shape} {' '.join(p.pretty_name for p in points)})"
