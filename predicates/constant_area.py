from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from newclid.numerical import close_enough
from newclid.predicates.affine_metric import Area3Affine, Area3AffineTerm
from newclid.predicates.predicate import Predicate
from newclid.tools import fraction_to_len, str_to_length_expr

if TYPE_CHECKING:
    from newclid.dependencies.symbols import Point
    from newclid.statement import Statement
    from newclid.dependencies.dependency_graph import DependencyGraph


def _triangle_area(a: "Point", b: "Point", c: "Point") -> float:
    return abs(
        (b.num.x - a.num.x) * (c.num.y - a.num.y)
        - (b.num.y - a.num.y) * (c.num.x - a.num.x)
    ) / 2.0


def _polygon_area(points: tuple["Point", ...]) -> float:
    area2 = 0.0
    for i, p in enumerate(points):
        q = points[(i + 1) % len(points)]
        area2 += p.num.x * q.num.y - p.num.y * q.num.x
    return abs(area2) / 2.0


def numeric_area_for_shape(shape: str, points: tuple["Point", ...]) -> Optional[float]:
    if any(getattr(p, "num", None) is None for p in points):
        return None
    if shape == "circle":
        if len(points) != 2:
            return None
        o, a = points
        r = o.num.distance(a.num)
        return 3.141592653589793 * r * r
    if shape == "sector":
        if len(points) != 3:
            return None
        a, o, b = points
        r = o.num.distance(a.num)
        if not close_enough(r, o.num.distance(b.num)):
            return None
        ang = ((a.num - o.num).angle() - (b.num - o.num).angle()) % 3.141592653589793
        return r * r * ang / 2.0
    if shape == "triangle":
        if len(points) != 3:
            return None
        return _triangle_area(points[0], points[1], points[2])
    if shape in {
        "rectangle",
        "square",
        "parallelogram",
        "rhombus",
        "trapezoid",
        "kite",
        "quadrilateral",
        "polygon",
        "regular_polygon",
    }:
        if len(points) < 3:
            return None
        return _polygon_area(points)
    return None


def _numeric_circle_area_with_dep_graph(
    points: tuple["Point", ...],
    dep_graph: "DependencyGraph",
) -> Optional[float]:
    if not points:
        return None
    if len(points) == 2:
        return numeric_area_for_shape("circle", points)
    if len(points) != 1:
        return None
    o = points[0]
    for st in dep_graph.hyper_graph.keys():
        if st.predicate.NAME == "radius_const" and st.args[0].name == o.name:
            try:
                r = float(st.args[1])
            except Exception:
                continue
            return 3.141592653589793 * r * r
    for st in dep_graph.hyper_graph.keys():
        if st.predicate.NAME != "circle" or len(st.args) < 2 or st.args[0].name != o.name:
            continue
        for point in st.args[1:]:
            if getattr(point, "num", None) is None or getattr(o, "num", None) is None:
                continue
            r = o.num.distance(point.num)
            return 3.141592653589793 * r * r
    return None


def _numeric_area_with_dep_graph(
    shape: str,
    points: tuple["Point", ...],
    dep_graph: "DependencyGraph",
) -> Optional[float]:
    actual = numeric_area_for_shape(shape, points)
    if actual is not None:
        return actual
    if shape == "circle":
        return _numeric_circle_area_with_dep_graph(points, dep_graph)
    return None


def _area3_affine_for_sconst(statement: "Statement") -> Optional["Statement"]:
    shape = statement.args[0]
    points = statement.args[1:-1]
    value = statement.args[-1]
    if shape in {"circle", "sector"} or len(points) < 3:
        return None
    terms = tuple(
        Area3AffineTerm(points[0], points[i], points[i + 1], 1)
        for i in range(1, len(points) - 1)
    )
    if not terms:
        return None
    return statement.with_new(Area3Affine, ((terms, -value)))


class AreaConstant(Predicate):
    NAME = "sconst"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) < 3:
            return None
        shape = args[0]
        value = args[-1]
        points = args[1:-1]
        min_points = 1 if shape == "circle" else 2
        if len(points) < min_points or len(points) != len(set(points)):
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
        actual = _numeric_area_with_dep_graph(shape, points, statement.dep_graph)
        if actual is None:
            return False
        return close_enough(actual, float(value))

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        affine = _area3_affine_for_sconst(statement)
        return bool(affine and affine.check())

    @classmethod
    def add(cls, dep):
        affine = _area3_affine_for_sconst(dep.statement)
        if affine is not None:
            dep.with_new(affine).add(skip_numerical_check=True)
        shape = dep.statement.args[0]
        if shape == "triangle" and len(dep.statement.args) == 5:
            a, b, c, value = dep.statement.args[1:]
            dep.statement.dep_graph.ar.area3_system.remember_known_value(
                dep.statement.dep_graph.ar.area3_system.symbol_for_points(a, b, c),
                value,
                committed=True,
            )

    @classmethod
    def why(cls, statement: "Statement"):
        affine = _area3_affine_for_sconst(statement)
        if affine is not None:
            dep = affine.why()
            if dep is not None:
                return dep.with_new(statement)
        return None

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
        return f"area({shape} {' '.join(p.pretty_name for p in points)}) = {fraction_to_len(value)}"


class SCompute(Predicate):
    NAME = "scompute"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) < 2:
            return None
        shape = args[0]
        points = args[1:]
        min_points = 1 if shape == "circle" else 2
        if len(points) < min_points or len(points) != len(set(points)):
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
        return _numeric_area_with_dep_graph(shape, points, statement.dep_graph) is not None

    @classmethod
    def _find_existing_sconst(cls, statement: "Statement") -> Optional["Statement"]:
        shape = statement.args[0]
        points = statement.args[1:]
        target = (shape,) + tuple(p.name for p in points)
        for st in statement.dep_graph.hyper_graph.keys():
            if st.predicate.NAME != "sconst":
                continue
            st_shape = st.args[0]
            st_points = st.args[1:-1]
            if (st_shape,) + tuple(p.name for p in st_points) == target:
                return st
        return None

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        existing = cls._find_existing_sconst(statement)
        return bool(existing and existing.check())

    @classmethod
    def why(cls, statement: "Statement"):
        existing = cls._find_existing_sconst(statement)
        return existing.why() if existing else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        shape = args[0]
        return (shape,) + tuple(p.name for p in args[1:])

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        existing = cls._find_existing_sconst(statement)
        shape = statement.args[0]
        points = statement.args[1:]
        if existing:
            return existing.pretty()
        actual = numeric_area_for_shape(shape, points)
        if actual is None:
            return f"area({shape} {' '.join(p.pretty_name for p in points)})"
        return f"area({shape} {' '.join(p.pretty_name for p in points)}) = {actual:.6g}"


class SComputeAffine(Predicate):
    NAME = "scompute_affine"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) < 5:
            return None
        out: list[str] = []
        i = 0
        while i < len(args) - 1:
            shape = args[i]
            try:
                n_points = int(args[i + 1])
            except ValueError:
                return None
            if n_points < 1:
                return None
            term_end = i + 2 + n_points + 1
            if term_end > len(args) - 1:
                return None
            pts = args[i + 2 : i + 2 + n_points]
            if len(pts) != len(set(pts)):
                return None
            coeff = args[i + 2 + n_points]
            try:
                str_to_length_expr(coeff)
            except Exception:
                return None
            out.extend((shape, str(n_points), *pts, fraction_to_len(str_to_length_expr(coeff))))
            i = term_end
        if i != len(args) - 1:
            return None
        try:
            const = fraction_to_len(str_to_length_expr(args[-1]))
        except Exception:
            return None
        return tuple(out + [const])

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        parsed_terms: list[tuple[str, tuple[Any, ...], Any]] = []
        i = 0
        while i < len(preparse) - 1:
            shape = preparse[i]
            n_points = int(preparse[i + 1])
            point_names = preparse[i + 2 : i + 2 + n_points]
            points = tuple(dep_graph.symbols_graph.names2points(point_names))
            coeff = str_to_length_expr(preparse[i + 2 + n_points])
            parsed_terms.append((shape, points, coeff))
            i += 2 + n_points + 1
        return (tuple(parsed_terms), str_to_length_expr(preparse[-1]))

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        return True

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return False

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        terms, const = args
        tokens: list[str] = []
        for shape, points, coeff in terms:
            tokens.extend(
                (
                    shape,
                    str(len(points)),
                    *(p.name for p in points),
                    fraction_to_len(coeff),
                )
            )
        tokens.append(fraction_to_len(const))
        return tuple(tokens)

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        terms, const = statement.args
        pieces = [
            f"{fraction_to_len(coeff)}*area({shape} {' '.join(p.pretty_name for p in points)})"
            for shape, points, coeff in terms
        ]
        if const:
            pieces.append(fraction_to_len(const))
        return "compute " + " + ".join(pieces)
