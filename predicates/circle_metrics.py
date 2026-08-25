from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from newclid.numerical import close_enough
from newclid.numerical.ordinary_angles import ordinary_angle
from newclid.predicates.predicate import Predicate
from newclid.tools import fraction_to_len, str_to_length_expr

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


def _length_value_token(value: str) -> str:
    return fraction_to_len(str_to_length_expr(value))


def _arc_angle_radians(points: tuple[Any, ...]) -> float | None:
    if sp is None:
        return None
    o, a, *middle_or_b = points
    b = middle_or_b[-1]
    angle = ordinary_angle(a.num, o.num, b.num)
    if angle is None:
        return None
    if len(middle_or_b) == 1:
        return float(angle)
    m = middle_or_b[0]
    try:
        tau = 2 * float(sp.pi)
        ta = float((a.num - o.num).angle()) % tau
        tm = float((m.num - o.num).angle()) % tau
        tb = float((b.num - o.num).angle()) % tau
    except Exception:
        return None

    def ccw_delta(start: float, end: float) -> float:
        return (end - start) % tau

    ab = ccw_delta(ta, tb)
    if ab <= float(sp.pi):
        contains = ccw_delta(ta, tm) <= ab + 1e-7
    else:
        contains = ccw_delta(tb, tm) <= (tau - ab) + 1e-7
    return float(angle) if contains else tau - float(angle)


class _OnePointValuePredicate(Predicate):
    NAME = ""

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) != 2:
            return None
        return (args[0], _length_value_token(args[1]))

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        point = dep_graph.symbols_graph.names2points((preparse[0],))[0]
        return (point, str_to_length_expr(preparse[1]))

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return (args[0].name, fraction_to_len(args[1]))

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return statement in statement.dep_graph.hyper_graph


class _OnePointComputePredicate(Predicate):
    NAME = ""

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        return args if len(args) == 1 else None

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        return tuple(dep_graph.symbols_graph.names2points(preparse))

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return (args[0].name,)

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return False


class RadiusConstant(_OnePointValuePredicate):
    NAME = "radius_const"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        o, value = statement.args
        for st in statement.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "circle":
                continue
            center = st.args[0]
            if center.name != o.name:
                continue
            for p in st.args[1:]:
                if close_enough(o.num.distance(p.num), float(value)):
                    return True
        return False

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        o, value = statement.args
        return f"radius({o.pretty_name}) = {fraction_to_len(value)}"


class RadiusCompute(_OnePointComputePredicate):
    NAME = "radius_compute"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        return True

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        return f"compute radius({statement.args[0].pretty_name})"


class CircumferenceConstant(_OnePointValuePredicate):
    NAME = "circumference_const"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        if sp is None:
            return False
        o, value = statement.args
        for st in statement.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "circle":
                continue
            center = st.args[0]
            if center.name != o.name:
                continue
            for p in st.args[1:]:
                actual = 2 * sp.pi * o.num.distance(p.num)
                if close_enough(float(actual), float(value)):
                    return True
        return False

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        o, value = statement.args
        return f"circumference({o.pretty_name}) = {fraction_to_len(value)}"


class CircumferenceCompute(_OnePointComputePredicate):
    NAME = "circumference_compute"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        return True

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        return f"compute circumference({statement.args[0].pretty_name})"


class _ArcValuePredicate(Predicate):
    NAME = ""

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) not in {4, 5}:
            return None
        *raw_points, value = args
        if len(set(raw_points)) != len(raw_points):
            return None
        if len(raw_points) == 3:
            o, a, b = raw_points
            a, b = sorted((a, b), key=cls.custom_key)
            raw_points = [o, a, b]
        return (*raw_points, _length_value_token(value))

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        points = tuple(dep_graph.symbols_graph.names2points(preparse[:-1]))
        return (*points, str_to_length_expr(preparse[-1]))

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        *points, value = args
        return (*(p.name for p in points), fraction_to_len(value))

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return statement in statement.dep_graph.hyper_graph


class _ArcComputePredicate(Predicate):
    NAME = ""

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) not in {3, 4}:
            return None
        if len(set(args)) != len(args):
            return None
        if len(args) == 3:
            o, a, b = args
            a, b = sorted((a, b), key=cls.custom_key)
            return (o, a, b)
        return args

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        return tuple(dep_graph.symbols_graph.names2points(preparse)) if preparse else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return False


class ArcMeasureConstant(_ArcValuePredicate):
    NAME = "arc_measure_const"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        *points, value = statement.args
        angle = _arc_angle_radians(tuple(points))
        if angle is None:
            return False
        return close_enough(float(angle) / float(sp.pi), float(value)) if sp is not None else False

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        *points, value = statement.args
        o = points[0]
        arc = "".join(p.pretty_name for p in points[1:])
        return f"arc_measure({arc} on {o.pretty_name}) = {fraction_to_len(value)}"


class ArcMeasureCompute(_ArcComputePredicate):
    NAME = "arc_measure_compute"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        o, a, *middle_or_b = statement.args
        b = middle_or_b[-1]
        return ordinary_angle(a.num, o.num, b.num) is not None

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        o = statement.args[0]
        arc = "".join(p.pretty_name for p in statement.args[1:])
        return f"compute arc_measure({arc} on {o.pretty_name})"


class ArcLengthConstant(_ArcValuePredicate):
    NAME = "arc_length_const"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        *points, value = statement.args
        o, a = points[:2]
        angle = _arc_angle_radians(tuple(points))
        if angle is None:
            return False
        return close_enough(o.num.distance(a.num) * float(angle), float(value))

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        *points, value = statement.args
        o = points[0]
        arc = "".join(p.pretty_name for p in points[1:])
        return f"arc_length({arc} on {o.pretty_name}) = {fraction_to_len(value)}"


class ArcLengthCompute(_ArcComputePredicate):
    NAME = "arc_length_compute"

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        o, a, *middle_or_b = statement.args
        b = middle_or_b[-1]
        return ordinary_angle(a.num, o.num, b.num) is not None

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        o = statement.args[0]
        arc = "".join(p.pretty_name for p in statement.args[1:])
        return f"compute arc_length({arc} on {o.pretty_name})"
