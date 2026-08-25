from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING, Any, Optional

from newclid.dependencies.dependency import Dependency
from newclid.numerical import close_enough
from newclid.predicates.predicate import Predicate
from newclid.tools import fraction_to_ordinary_angle

if TYPE_CHECKING:
    from newclid.dependencies.symbols import Point
    from newclid.statement import Statement
    from newclid.dependencies.dependency_graph import DependencyGraph


SUPPORTED_SHAPES = {
    "rectangle",
    "square",
    "parallelogram",
    "rhombus",
    "trapezoid",
    "kite",
    "regular_polygon",
    "polygon",
    "quadrilateral",
}

SHAPE_DEFINITION = "ShapeDefinition"


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _dot(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def _parallel(p0: "Point", p1: "Point", p2: "Point", p3: "Point") -> bool:
    v1x = p1.num.x - p0.num.x
    v1y = p1.num.y - p0.num.y
    v2x = p3.num.x - p2.num.x
    v2y = p3.num.y - p2.num.y
    return close_enough(_cross(v1x, v1y, v2x, v2y), 0.0)


def _perp(p0: "Point", p1: "Point", p2: "Point", p3: "Point") -> bool:
    v1x = p1.num.x - p0.num.x
    v1y = p1.num.y - p0.num.y
    v2x = p3.num.x - p2.num.x
    v2y = p3.num.y - p2.num.y
    return close_enough(_dot(v1x, v1y, v2x, v2y), 0.0)


def _dist2(p0: "Point", p1: "Point") -> float:
    return p0.num.distance2(p1.num)


def _orient(p0: "Point", p1: "Point", p2: "Point") -> float:
    return _cross(
        p1.num.x - p0.num.x,
        p1.num.y - p0.num.y,
        p2.num.x - p0.num.x,
        p2.num.y - p0.num.y,
    )


def _on_segment(p0: "Point", p1: "Point", p2: "Point") -> bool:
    return (
        min(p0.num.x, p1.num.x) - 1e-9 <= p2.num.x <= max(p0.num.x, p1.num.x) + 1e-9
        and min(p0.num.y, p1.num.y) - 1e-9 <= p2.num.y <= max(p0.num.y, p1.num.y) + 1e-9
    )


def _segments_intersect(a0: "Point", a1: "Point", b0: "Point", b1: "Point") -> bool:
    o1 = _orient(a0, a1, b0)
    o2 = _orient(a0, a1, b1)
    o3 = _orient(b0, b1, a0)
    o4 = _orient(b0, b1, a1)

    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    if close_enough(o1, 0.0) and _on_segment(a0, a1, b0):
        return True
    if close_enough(o2, 0.0) and _on_segment(a0, a1, b1):
        return True
    if close_enough(o3, 0.0) and _on_segment(b0, b1, a0):
        return True
    if close_enough(o4, 0.0) and _on_segment(b0, b1, a1):
        return True
    return False


def _is_simple_polygon(points: tuple["Point", ...]) -> bool:
    n = len(points)
    if n < 3:
        return False
    for i in range(n):
        a0 = points[i]
        a1 = points[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i:
                continue
            if (j + 1) % n == i or (i + 1) % n == j:
                continue
            if i == 0 and j == n - 1:
                continue
            b0 = points[j]
            b1 = points[(j + 1) % n]
            if _segments_intersect(a0, a1, b0, b1):
                return False
    return True


def _is_strictly_convex_polygon(points: tuple["Point", ...]) -> bool:
    n = len(points)
    if n < 3:
        return False
    sign = 0
    for i in range(n):
        prev = points[(i - 1) % n]
        curr = points[i]
        nxt = points[(i + 1) % n]
        turn = _orient(prev, curr, nxt)
        if close_enough(turn, 0.0):
            return False
        current_sign = 1 if turn > 0 else -1
        if sign == 0:
            sign = current_sign
        elif sign != current_sign:
            return False
    return True


def _has_equal_turn_angles(points: tuple["Point", ...], side2: float) -> bool:
    if len(points) < 3:
        return False
    ref_dot = None
    for i in range(len(points)):
        prev = points[(i - 1) % len(points)]
        curr = points[i]
        nxt = points[(i + 1) % len(points)]
        v0x = prev.num.x - curr.num.x
        v0y = prev.num.y - curr.num.y
        v1x = nxt.num.x - curr.num.x
        v1y = nxt.num.y - curr.num.y
        dot = _dot(v0x, v0y, v1x, v1y)
        cross = _cross(v0x, v0y, v1x, v1y)
        if close_enough(cross, 0.0):
            return False
        if ref_dot is None:
            ref_dot = dot
        elif not close_enough(ref_dot, dot):
            return False
        if not close_enough(v0x * v0x + v0y * v0y, side2):
            return False
        if not close_enough(v1x * v1x + v1y * v1y, side2):
            return False
    return True


class Shape(Predicate):
    NAME = "shape"

    @classmethod
    def _derived_statements(cls, statement: "Statement") -> tuple["Statement", ...]:
        derived: list["Statement"] = []
        for tokens in cls._derive_tokens(statement):
            child = statement.from_tokens(tokens, statement.dep_graph)
            if child is None:
                return ()
            derived.append(child)
        return tuple(derived)

    @classmethod
    def _derive_tokens(cls, statement: "Statement") -> tuple[tuple[str, ...], ...]:
        shape = statement.args[0]
        pts = statement.args[1:]
        names = tuple(p.name for p in pts)
        if shape == "regular_polygon":
            if len(names) < 3:
                return ()
            interior = fraction_to_ordinary_angle(Fraction(len(names) - 2, len(names)))
            derived: list[tuple[str, ...]] = []
            for i in range(len(names)):
                p0 = names[i]
                p1 = names[(i + 1) % len(names)]
                p2 = names[(i + 2) % len(names)]
                derived.append(("cong", p0, p1, p1, p2))
            for i in range(len(names)):
                prev = names[(i - 1) % len(names)]
                curr = names[i]
                nxt = names[(i + 1) % len(names)]
                derived.append(("angle3_const", prev, curr, nxt, interior))
            return tuple(derived)
        if len(names) != 4:
            return ()
        a, b, c, d = names
        if shape == "parallelogram":
            return (
                ("para", a, b, c, d),
                ("para", a, d, b, c),
                ("cong", a, b, c, d),
                ("cong", a, d, b, c),
            )
        if shape == "rectangle":
            return (
                ("shape", "parallelogram", a, b, c, d),
                ("para", a, b, c, d),
                ("para", a, d, b, c),
                ("perp", a, b, b, c),
                ("cong", a, b, c, d),
                ("cong", b, c, a, d),
                ("cong", a, c, b, d),
            )
        if shape == "square":
            return (
                ("shape", "parallelogram", a, b, c, d),
                ("para", a, b, c, d),
                ("para", a, d, b, c),
                ("perp", a, b, b, c),
                ("cong", a, b, b, c),
                ("cong", b, c, c, d),
                ("cong", c, d, a, d),
                ("cong", a, c, b, d),
                ("perp", a, c, b, d),
            )
        if shape == "rhombus":
            return (
                ("shape", "parallelogram", a, b, c, d),
                ("para", a, b, c, d),
                ("para", a, d, b, c),
                ("cong", a, b, b, c),
                ("cong", b, c, c, d),
                ("cong", c, d, a, d),
                ("perp", a, c, b, d),
            )
        if shape == "trapezoid":
            return (("para", a, b, c, d),)
        if shape == "kite":
            return (
                ("cong", a, b, a, d),
                ("cong", c, b, c, d),
                ("perp", a, c, b, d),
            )
        return ()

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) < 3:
            return None
        shape = args[0]
        if shape not in SUPPORTED_SHAPES:
            return None
        points = args[1:]
        if len(points) != len(set(points)):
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
        if any(getattr(p, "num", None) is None for p in points):
            return False
        if shape == "rectangle":
            if len(points) != 4:
                return False
            a, b, c, d = points
            return _parallel(a, b, c, d) and _parallel(b, c, d, a) and _perp(a, b, b, c)
        if shape == "square":
            if len(points) != 4:
                return False
            a, b, c, d = points
            side2 = _dist2(a, b)
            return (
                _parallel(a, b, c, d)
                and _parallel(b, c, d, a)
                and _perp(a, b, b, c)
                and close_enough(side2, _dist2(b, c))
                and close_enough(side2, _dist2(c, d))
                and close_enough(side2, _dist2(d, a))
            )
        if shape == "parallelogram":
            if len(points) != 4:
                return False
            a, b, c, d = points
            return _parallel(a, b, c, d) and _parallel(b, c, d, a)
        if shape == "rhombus":
            if len(points) != 4:
                return False
            a, b, c, d = points
            side2 = _dist2(a, b)
            return (
                _parallel(a, b, c, d)
                and _parallel(b, c, d, a)
                and close_enough(side2, _dist2(b, c))
            )
        if shape == "trapezoid":
            if len(points) != 4:
                return False
            a, b, c, d = points
            return _parallel(a, b, c, d) or _parallel(b, c, d, a)
        if shape == "kite":
            if len(points) != 4:
                return False
            a, b, c, d = points
            # The data-generation convention fixes AC as the symmetry axis.
            return (
                close_enough(_dist2(a, b), _dist2(a, d))
                and close_enough(_dist2(c, b), _dist2(c, d))
                and _perp(a, c, b, d)
            )
        if shape == "regular_polygon":
            if len(points) < 3:
                return False
            if not statement.dep_graph.has_visible_polygon_edges(points):
                return False
            if not _is_simple_polygon(points) or not _is_strictly_convex_polygon(points):
                return False
            side2 = _dist2(points[0], points[1])
            if close_enough(side2, 0.0):
                return False
            for i in range(len(points)):
                if not close_enough(side2, _dist2(points[i], points[(i + 1) % len(points)])):
                    return False
            return _has_equal_turn_angles(points, side2)
        if shape in {"polygon", "quadrilateral"}:
            return len(points) >= 3 and statement.dep_graph.has_visible_polygon_edges(points)
        return False

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        derived = cls._derived_statements(statement)
        return bool(derived) and all(child.check() for child in derived)

    @classmethod
    def add(cls, dep: Dependency) -> None:
        statement = dep.statement
        dep_graph = statement.dep_graph
        for tokens in cls._derive_tokens(statement):
            derived = statement.from_tokens(tokens, dep_graph)
            if derived is None or derived.check():
                continue
            dep_graph.check_numerical[derived] = True
            dep.with_new(derived).add(skip_numerical_check=True)

    @classmethod
    def why(cls, statement: "Statement") -> Optional[Dependency]:
        derived = cls._derived_statements(statement)
        if not derived or not all(child.check() for child in derived):
            return None
        for child in derived:
            child.why(materialize=True)
        return Dependency.mk(statement, SHAPE_DEFINITION, derived)

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        shape = args[0]
        return (shape,) + tuple(p.name for p in args[1:])

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        shape = statement.args[0]
        pts = "".join(p.pretty_name for p in statement.args[1:])
        return f"{pts} is a {shape}"
