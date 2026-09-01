from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING, Any, Optional

from matplotlib.axes import Axes
from numpy import pi
from numpy.random import Generator

from newclid.algebraic_reasoning.algebraic_manipulator import config as ar_config
from newclid.dependencies.dependency import Dependency, NUMERIC_COMPUTE
from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.numerical.draw_figure import PALETTE, draw_angle, draw_segment
from newclid.numerical.ordinary_angles import ordinary_angle
from newclid.predicates.affine_metric import Angle3Affine, Angle3AffineTerm
from newclid.predicates.angle_bridge import apply_predicate_bridges
from newclid.predicates.predicate import Predicate
from newclid.symbolic_fallback import fallback_correctness_policy_enabled
from newclid.tools import (
    fraction_to_len,
    fraction_to_ordinary_angle,
    get_quotient,
    length_expr_to_sympy,
    str_to_length_expr,
    str_to_ordinary_angle_fraction,
)

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def _emit_angle3_semantic_affine() -> bool:
    return bool(ar_config.get("emit_angle3_semantic_affine", False))


def _canonical_angle_names(
    cls: type[Predicate], a: str, b: str, c: str
) -> Optional[tuple[str, str, str]]:
    if len({a, b, c}) < 3:
        return None
    if cls.compare(a, c) <= 0:
        return (a, b, c)
    return (c, b, a)


def _add_neighbor(adjacency: dict[str, set[str]], a: str, b: str) -> None:
    if a == b:
        return
    adjacency.setdefault(a, set()).add(b)
    adjacency.setdefault(b, set()).add(a)


def _single_vertex_angle_names(
    vertex: str, dep_graph: "DependencyGraph"
) -> Optional[tuple[str, str, str]]:
    adjacency: dict[str, set[str]] = {}
    for st in dep_graph.hyper_graph.keys():
        name = st.predicate.NAME
        args = st.args
        if name == "coll" and len(args) >= 3:
            names = [p.name for p in args]
            for i, a in enumerate(names):
                for b in names[i + 1 :]:
                    _add_neighbor(adjacency, a, b)
        elif name in {"lconst", "l2const", "lcompute"} and len(args) >= 2:
            _add_neighbor(adjacency, args[0].name, args[1].name)
        elif name == "cong" and len(args) >= 4:
            _add_neighbor(adjacency, args[0].name, args[1].name)
            _add_neighbor(adjacency, args[2].name, args[3].name)
        elif name in {"para", "perp", "npara", "nperp"} and len(args) >= 4:
            _add_neighbor(adjacency, args[0].name, args[1].name)
            _add_neighbor(adjacency, args[2].name, args[3].name)
        elif name == "circle" and len(args) >= 3:
            center = args[0].name
            for point in args[1:]:
                _add_neighbor(adjacency, center, point.name)
        elif name == "shape" and len(args) >= 4:
            points = args[1:]
            for i, point in enumerate(points):
                _add_neighbor(adjacency, point.name, points[(i + 1) % len(points)].name)
    neighbors = sorted(adjacency.get(vertex, set()), key=Predicate.custom_key)
    if len(neighbors) != 2:
        return None
    return (neighbors[0], vertex, neighbors[1])


def _ordinary_angle_fraction(a: Point, b: Point, c: Point) -> Optional[Fraction]:
    ang = ordinary_angle(a.num, b.num, c.num)
    if ang is None:
        return None
    return get_quotient(ang / pi)


def _angle_value_expr_to_token(value: Any) -> str:
    return fraction_to_len(length_expr_to_sympy(value))


def _angle_value_degree_text(value: Any) -> str | None:
    try:
        expr = length_expr_to_sympy(value)
        degree_value = float(expr * 180)
    except Exception:
        return None
    return f"{degree_value:.2f}\N{DEGREE SIGN}"


def _angle_value_pretty_text(value: Any) -> str:
    expr_token = _angle_value_expr_to_token(value)
    degree_text = _angle_value_degree_text(value)
    if degree_text is None:
        return expr_token
    return f"{expr_token} ≈ {degree_text}"


class Angle3Const(Predicate):
    NAME = "angle3_const"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) == 2:
            return (args[0], fraction_to_ordinary_angle(str_to_ordinary_angle_fraction(args[1])))
        if len(args) != 4:
            return None
        a, b, c, value = args
        canonical = _canonical_angle_names(cls, a, b, c)
        if canonical is None:
            return None
        return canonical + (fraction_to_ordinary_angle(str_to_ordinary_angle_fraction(value)),)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        if len(preparse) == 2:
            vertex, value = preparse
            expanded = _single_vertex_angle_names(vertex, dep_graph)
            if expanded is None:
                return None
            a, b, c = expanded
            return tuple(dep_graph.symbols_graph.names2points((a, b, c))) + (
                str_to_ordinary_angle_fraction(value),
            )
        a, b, c, value = preparse
        return tuple(dep_graph.symbols_graph.names2points((a, b, c))) + (
            str_to_ordinary_angle_fraction(value),
        )

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, b, c, value = statement.args
        ang = ordinary_angle(a.num, b.num, c.num)
        return ang is not None and close_enough(float(value) * pi, ang)

    @classmethod
    def add(cls, dep: Dependency) -> None:
        dep.statement.dep_graph.ar.angle3_system.add_const(dep.statement)
        if _emit_angle3_semantic_affine():
            a, b, c, value = dep.statement.args
            affine = dep.statement.with_new(
                Angle3Affine,
                (((Angle3AffineTerm(a, b, c, 1),), -value)),
            )
            dep.with_new(affine).add(skip_numerical_check=True)
        # A solved angle3_compute goal is a terminal exact fact. Eagerly
        # lowering it to line-angle/trig/topology aliases can recursively fan
        # out through every visible ray and dominate the entire solve time.
        # Keep normal premise/theorem bridges unchanged; compute consumers can
        # read the exact angle3_const directly from the dependency graph.
        suppress_fallback_compute_bridges = (
            fallback_correctness_policy_enabled(dep.statement.dep_graph)
            and dep.reason.startswith(f"{NUMERIC_COMPUTE}|goal=angle3_compute")
        )
        if not suppress_fallback_compute_bridges:
            apply_predicate_bridges(dep)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        if statement.dep_graph.ar.angle3_system.check_const(statement):
            return True
        a, b, c, value = statement.args
        affine = statement.with_new(
            Angle3Affine,
            (((Angle3AffineTerm(a, b, c, 1),), -value)),
        )
        return affine.check()

    @classmethod
    def why(cls, statement: "Statement") -> Optional[Dependency]:
        why = statement.dep_graph.ar.angle3_system.why_const(statement)
        if why:
            return Dependency.mk(statement, "Angle3 Affine", why)
        a, b, c, value = statement.args
        affine = statement.with_new(
            Angle3Affine,
            (((Angle3AffineTerm(a, b, c, 1),), -value)),
        )
        dep = affine.why()
        return Dependency.mk(statement, "Angle3 Affine", dep.why) if dep else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        a, b, c, value = args
        return (a.name, b.name, c.name, fraction_to_ordinary_angle(value))

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        a, b, c, value = statement.args
        return f"{cls.NAME} {a.name} {b.name} {c.name} {fraction_to_ordinary_angle(value)}"

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        a, b, c, value = statement.args
        return f"∠{a.pretty_name}{b.pretty_name}{c.pretty_name} = {fraction_to_ordinary_angle(value)}"

    @classmethod
    def draw(
        cls,
        ax: Axes,
        args: tuple[Any, ...],
        dep_graph: "DependencyGraph",
        rng: Generator,
        draw_annotations: bool = True,
    ):
        a, b, c, _ = args
        setattr(ax, "angle3_color", (getattr(ax, "angle3_color", 0) + 1) % len(PALETTE))
        color = PALETTE[ax.angle3_color]  # type: ignore
        if draw_annotations:
            draw_angle(ax, b, a, c, rng=rng, color=color, alpha=0.5)
        draw_segment(ax, b, a)
        draw_segment(ax, b, c)


class Angle3Value(Predicate):
    NAME = "angle3_value"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) == 2:
            vertex, value = args
            try:
                expr = str_to_length_expr(value)
            except Exception:
                return None
            return (vertex, _angle_value_expr_to_token(expr))
        if len(args) != 4:
            return None
        a, b, c, value = args
        canonical = _canonical_angle_names(cls, a, b, c)
        if canonical is None:
            return None
        try:
            expr = str_to_length_expr(value)
        except Exception:
            return None
        return canonical + (_angle_value_expr_to_token(expr),)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        if len(preparse) == 2:
            vertex, value = preparse
            expanded = _single_vertex_angle_names(vertex, dep_graph)
            if expanded is None:
                return None
            a, b, c = expanded
            return tuple(dep_graph.symbols_graph.names2points((a, b, c))) + (
                length_expr_to_sympy(value),
            )
        a, b, c, value = preparse
        return tuple(dep_graph.symbols_graph.names2points((a, b, c))) + (
            length_expr_to_sympy(value),
        )

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, b, c, value = statement.args
        ang = ordinary_angle(a.num, b.num, c.num)
        if ang is None:
            return False
        try:
            target = float(length_expr_to_sympy(value) * pi)
        except Exception:
            return False
        return close_enough(target, ang)

    @classmethod
    def add(cls, dep: Dependency) -> None:
        dep.statement.dep_graph.ar.angle3_system.add_value(dep.statement)
        suppress_fallback_compute_bridges = (
            fallback_correctness_policy_enabled(dep.statement.dep_graph)
            and dep.reason.startswith(f"{NUMERIC_COMPUTE}|goal=angle3_compute")
        )
        if not suppress_fallback_compute_bridges:
            apply_predicate_bridges(dep)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        try:
            result = statement.dep_graph.ar.angle3_system.compute_expr_value(
                statement,
                include_support=False,
            )
        except Exception:
            return False
        if result.value is None:
            return False
        _, _, _, value = statement.args
        try:
            return length_expr_to_sympy(result.value - value) == 0
        except Exception:
            return False

    @classmethod
    def why(cls, statement: "Statement") -> Optional[Dependency]:
        why = statement.dep_graph.ar.angle3_system.why_value(statement)
        if why:
            return Dependency.mk(statement, "Angle3 Value", why)
        return None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        a, b, c, value = args
        return (a.name, b.name, c.name, _angle_value_expr_to_token(value))

    @classmethod
    def to_str(cls, statement: "Statement") -> str:
        a, b, c, value = statement.args
        return f"{cls.NAME} {a.name} {b.name} {c.name} {_angle_value_expr_to_token(value)}"

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        a, b, c, value = statement.args
        return f"∠{a.pretty_name}{b.pretty_name}{c.pretty_name} = {_angle_value_pretty_text(value)}"

    @classmethod
    def draw(
        cls,
        ax: Axes,
        args: tuple[Any, ...],
        dep_graph: "DependencyGraph",
        rng: Generator,
        draw_annotations: bool = True,
    ):
        a, b, c, _ = args
        setattr(ax, "angle3_color", (getattr(ax, "angle3_color", 0) + 1) % len(PALETTE))
        color = PALETTE[ax.angle3_color]  # type: ignore
        if draw_annotations:
            draw_angle(ax, b, a, c, rng=rng, color=color, alpha=0.5)
        draw_segment(ax, b, a)
        draw_segment(ax, b, c)


class Angle3Eq(Predicate):
    NAME = "angle3_eq"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, b, c, d, e, f = args
        left = _canonical_angle_names(cls, a, b, c)
        right = _canonical_angle_names(cls, d, e, f)
        if left is None or right is None:
            return None
        if cls.compare(left, right) <= 0:
            return left + right
        return right + left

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
        a, b, c, d, e, f = statement.args
        left = ordinary_angle(a.num, b.num, c.num)
        right = ordinary_angle(d.num, e.num, f.num)
        return left is not None and right is not None and close_enough(left, right)

    @classmethod
    def add(cls, dep: Dependency) -> None:
        dep.statement.dep_graph.ar.angle3_system.add_eq(dep.statement)
        if _emit_angle3_semantic_affine():
            a, b, c, d, e, f = dep.statement.args
            affine = dep.statement.with_new(
                Angle3Affine,
                (((Angle3AffineTerm(a, b, c, 1), Angle3AffineTerm(d, e, f, -1)), 0)),
            )
            dep.with_new(affine).add(skip_numerical_check=True)
        apply_predicate_bridges(dep)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        if statement.dep_graph.ar.angle3_system.check_eq(statement):
            return True
        a, b, c, d, e, f = statement.args
        affine = statement.with_new(
            Angle3Affine,
            (((Angle3AffineTerm(a, b, c, 1), Angle3AffineTerm(d, e, f, -1)), 0)),
        )
        return affine.check()

    @classmethod
    def why(cls, statement: "Statement") -> Optional[Dependency]:
        why = statement.dep_graph.ar.angle3_system.why_eq(statement)
        if why:
            return Dependency.mk(statement, "Angle3 Affine", why)
        a, b, c, d, e, f = statement.args
        affine = statement.with_new(
            Angle3Affine,
            (((Angle3AffineTerm(a, b, c, 1), Angle3AffineTerm(d, e, f, -1)), 0)),
        )
        dep = affine.why()
        return Dependency.mk(statement, "Angle3 Affine", dep.why) if dep else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        a, b, c, d, e, f = statement.args
        return f"∠{a.pretty_name}{b.pretty_name}{c.pretty_name} = ∠{d.pretty_name}{e.pretty_name}{f.pretty_name}"

    @classmethod
    def draw(
        cls,
        ax: Axes,
        args: tuple[Any, ...],
        dep_graph: "DependencyGraph",
        rng: Generator,
        draw_annotations: bool = True,
    ):
        setattr(ax, "angle3_color", (getattr(ax, "angle3_color", 0) + 1) % len(PALETTE))
        color = PALETTE[ax.angle3_color]  # type: ignore
        a, b, c, d, e, f = args
        if draw_annotations:
            draw_angle(ax, b, a, c, rng=rng, color=color, alpha=0.5)
            draw_angle(ax, e, d, f, rng=rng, color=color, alpha=0.5)
        draw_segment(ax, b, a)
        draw_segment(ax, b, c)
        draw_segment(ax, e, d)
        draw_segment(ax, e, f)


class Angle3Supp(Predicate):
    NAME = "angle3_supp"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        a, b, c, d, e, f = args
        left = _canonical_angle_names(cls, a, b, c)
        right = _canonical_angle_names(cls, d, e, f)
        if left is None or right is None:
            return None
        if cls.compare(left, right) <= 0:
            return left + right
        return right + left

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
        a, b, c, d, e, f = statement.args
        left = ordinary_angle(a.num, b.num, c.num)
        right = ordinary_angle(d.num, e.num, f.num)
        return left is not None and right is not None and close_enough(left + right, pi)

    @classmethod
    def add(cls, dep: Dependency) -> None:
        dep.statement.dep_graph.ar.angle3_system.add_supp(dep.statement)
        if _emit_angle3_semantic_affine():
            a, b, c, d, e, f = dep.statement.args
            affine = dep.statement.with_new(
                Angle3Affine,
                (((Angle3AffineTerm(a, b, c, 1), Angle3AffineTerm(d, e, f, 1)), -1)),
            )
            dep.with_new(affine).add(skip_numerical_check=True)
        apply_predicate_bridges(dep)

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        if statement.dep_graph.ar.angle3_system.check_supp(statement):
            return True
        a, b, c, d, e, f = statement.args
        affine = statement.with_new(
            Angle3Affine,
            (((Angle3AffineTerm(a, b, c, 1), Angle3AffineTerm(d, e, f, 1)), -1)),
        )
        return affine.check()

    @classmethod
    def why(cls, statement: "Statement") -> Optional[Dependency]:
        why = statement.dep_graph.ar.angle3_system.why_supp(statement)
        if why:
            return Dependency.mk(statement, "Angle3 Affine", why)
        a, b, c, d, e, f = statement.args
        affine = statement.with_new(
            Angle3Affine,
            (((Angle3AffineTerm(a, b, c, 1), Angle3AffineTerm(d, e, f, 1)), -1)),
        )
        dep = affine.why()
        return Dependency.mk(statement, "Angle3 Affine", dep.why) if dep else None

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        a, b, c, d, e, f = statement.args
        return f"∠{a.pretty_name}{b.pretty_name}{c.pretty_name} + ∠{d.pretty_name}{e.pretty_name}{f.pretty_name} = 180°"

    @classmethod
    def draw(
        cls,
        ax: Axes,
        args: tuple[Any, ...],
        dep_graph: "DependencyGraph",
        rng: Generator,
        draw_annotations: bool = True,
    ):
        setattr(ax, "angle3_color", (getattr(ax, "angle3_color", 0) + 1) % len(PALETTE))
        color = PALETTE[ax.angle3_color]  # type: ignore
        a, b, c, d, e, f = args
        if draw_annotations:
            draw_angle(ax, b, a, c, rng=rng, color=color, alpha=0.5)
            draw_angle(ax, e, d, f, rng=rng, color=color, alpha=0.5)
        draw_segment(ax, b, a)
        draw_segment(ax, b, c)
        draw_segment(ax, e, d)
        draw_segment(ax, e, f)


class Angle3Compute(Predicate):
    NAME = "angle3_compute"

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) == 1:
            return args
        if len(args) != 3:
            return None
        a, b, c = args
        return _canonical_angle_names(cls, a, b, c)

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: "DependencyGraph"
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if preparse and len(preparse) == 1:
            expanded = _single_vertex_angle_names(preparse[0], dep_graph)
            preparse = _canonical_angle_names(cls, *expanded) if expanded else None
        return (
            tuple(dep_graph.symbols_graph.names2points(preparse)) if preparse else None
        )

    @classmethod
    def check_numerical(cls, statement: "Statement") -> bool:
        a, b, c = statement.args
        return _ordinary_angle_fraction(a, b, c) is not None

    @classmethod
    def check(cls, statement: "Statement") -> bool:
        return statement.dep_graph.ar.angle3_system.compute_expr_value(
            statement,
            include_support=False,
        ).value is not None

    @classmethod
    def why(cls, statement: "Statement") -> Optional[Dependency]:
        a, b, c = statement.args
        result = statement.dep_graph.ar.angle3_system.compute_expr_value(statement)
        if result.value is None:
            return None
        fraction_value = statement.dep_graph.ar.angle3_system._expr_to_fraction(result.value)
        if fraction_value is not None:
            dep = statement.with_new(Angle3Const, (a, b, c, fraction_value)).why()
        else:
            dep = statement.with_new(Angle3Value, (a, b, c, result.value)).why()
        return dep.with_new(statement) if dep else None

    @classmethod
    def pretty(cls, statement: "Statement") -> str:
        a, b, c = statement.args
        result = statement.dep_graph.ar.angle3_system.compute_expr_value(
            statement,
            include_support=False,
        )
        if result.value is not None:
            return f"∠{a.pretty_name}{b.pretty_name}{c.pretty_name} = {_angle_value_pretty_text(result.value)}"
        value = _ordinary_angle_fraction(a, b, c)
        if value is None:
            return f"∠{a.pretty_name}{b.pretty_name}{c.pretty_name} = unknown"
        return f"∠{a.pretty_name}{b.pretty_name}{c.pretty_name} = {float(value * 180):.2f}\N{DEGREE SIGN}"
