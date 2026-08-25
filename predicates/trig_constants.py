from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING, Any, Optional

from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.predicates.predicate import Predicate
from newclid.tools import (
    fraction_to_len,
    length_expr_to_sympy,
    sp,
    str_to_fraction,
    str_to_length_expr,
)

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


def parse_trig_value(text: str) -> Any:
    expr = str_to_length_expr(text)
    return length_expr_to_sympy(expr)


def trig_value_to_token(expr: Any) -> str:
    return fraction_to_len(length_expr_to_sympy(expr))


def trig_expr(kind: str, theta_value: Any) -> Any:
    if sp is None:
        return None
    theta = sp.pi * length_expr_to_sympy(theta_value)
    if kind == "cos":
        return sp.simplify(sp.cos(theta))
    if kind == "sin":
        return sp.simplify(sp.sin(theta))
    if kind == "tan":
        value = sp.simplify(sp.tan(theta))
        if value in (sp.zoo, sp.oo, -sp.oo, sp.nan):
            return None
        return value
    raise ValueError(f"Unsupported trig kind: {kind}")


def maybe_rational(expr: Any) -> Optional[Fraction]:
    if sp is None:
        return None
    simplified = sp.simplify(expr)
    if simplified in (sp.zoo, sp.oo, -sp.oo, sp.nan):
        return None
    if getattr(simplified, "is_Rational", False):
        numer, denom = simplified.as_numer_denom()
        return Fraction(int(numer), int(denom))
    return None


def angle_from_cos_expr(value: Any) -> Any:
    if sp is None:
        return None
    expr = length_expr_to_sympy(value)
    return sp.simplify(sp.acos(expr) / sp.pi)


def angle_from_tan_expr(value: Any) -> Any:
    if sp is None:
        return None
    expr = length_expr_to_sympy(value)
    if expr in (sp.zoo, sp.oo, -sp.oo, sp.nan):
        return None
    if expr.is_zero:
        return None
    if expr.is_positive:
        theta = sp.simplify(sp.atan(expr) / sp.pi)
    elif expr.is_negative:
        theta = sp.simplify(1 + sp.atan(expr) / sp.pi)
    else:
        return None
    return sp.simplify(theta)


def angle_from_sin_expr(value: Any, *, branch: str | None = None) -> Any:
    if sp is None:
        return None
    expr = length_expr_to_sympy(value)
    if sp.simplify(expr - 1) == 0:
        return sp.Rational(1, 2)
    if branch == "acute":
        if expr in (sp.zoo, sp.oo, -sp.oo, sp.nan):
            return None
        return sp.simplify(sp.asin(expr) / sp.pi)
    if branch == "obtuse":
        if expr in (sp.zoo, sp.oo, -sp.oo, sp.nan):
            return None
        return sp.simplify(1 - sp.asin(expr) / sp.pi)
    return None


class _TrigConstBase(Predicate):
    VALUE_NAME = ""

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) != 4:
            return None
        a, b, c, v = args
        if len({a, b, c}) < 3:
            return None
        try:
            value = parse_trig_value(v)
        except Exception:
            return None
        return (a, b, c, trig_value_to_token(value))

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: DependencyGraph
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        a, b, c, v = preparse
        return tuple(dep_graph.symbols_graph.names2points((a, b, c))) + (
            parse_trig_value(v),
        )

    @classmethod
    def check_numerical(cls, statement: Statement) -> bool:
        a, b, c, value = statement.args
        a: Point
        b: Point
        c: Point
        ba = a.num - b.num
        bc = c.num - b.num
        den = abs(ba) * abs(bc)
        if close_enough(den, 0.0):
            return False
        try:
            target = float(value)
        except Exception:
            return False
        sin_abs = abs(ba.x * bc.y - ba.y * bc.x) / den
        cos_v = ba.dot(bc) / den
        if cls.VALUE_NAME == "cos":
            return close_enough(cos_v, target)
        if cls.VALUE_NAME == "sin":
            return close_enough(sin_abs, target)
        if cls.VALUE_NAME == "tan":
            if close_enough(cos_v, 0.0):
                return False
            got = sin_abs / cos_v
            return close_enough(got, target)
        return False

    @classmethod
    def check(cls, statement: Statement) -> bool:
        if sp is None:
            return False
        from newclid.statement import Statement

        a, b, c, value = statement.args
        angle_stmt = Statement.from_tokens(
            ("angle3_compute", a.name, b.name, c.name), statement.dep_graph
        )
        if angle_stmt is None:
            return False
        angle_result = statement.dep_graph.ar.angle3_system.compute_expr_value(
            angle_stmt,
            include_support=False,
        )
        theta = angle_result.value
        if theta is None:
            return False
        expected = trig_expr(cls.VALUE_NAME, theta)
        if expected is None:
            return False
        return sp.simplify(expected - length_expr_to_sympy(value)) == 0

    @classmethod
    def add(cls, dep) -> None:
        from newclid.predicates.angle_bridge import apply_predicate_bridges

        apply_predicate_bridges(dep)

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        a, b, c, value = args
        return (a.name, b.name, c.name, trig_value_to_token(value))

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        a, b, c, value = statement.args
        return (
            f"{cls.VALUE_NAME}∠{a.pretty_name}{b.pretty_name}{c.pretty_name}"
            f" = {trig_value_to_token(value)}"
        )


class CosConst(_TrigConstBase):
    NAME = "cosconst"
    VALUE_NAME = "cos"


class SinConst(_TrigConstBase):
    NAME = "sinconst"
    VALUE_NAME = "sin"


class TanConst(_TrigConstBase):
    NAME = "tanconst"
    VALUE_NAME = "tan"


class _TrigComputeBase(Predicate):
    VALUE_NAME = ""

    @classmethod
    def preparse(cls, args: tuple[str, ...]) -> Optional[tuple[str, ...]]:
        if len(args) == 1:
            return args
        if len(args) != 3:
            return None
        a, b, c = args
        if len({a, b, c}) < 3:
            return None
        return args

    @classmethod
    def parse(
        cls, args: tuple[str, ...], dep_graph: DependencyGraph
    ) -> Optional[tuple[Any, ...]]:
        preparse = cls.preparse(args)
        if not preparse:
            return None
        return tuple(dep_graph.symbols_graph.names2points(preparse))

    @classmethod
    def check_numerical(cls, statement: Statement) -> bool:
        return True

    @classmethod
    def check(cls, statement: Statement) -> bool:
        if sp is None or len(statement.args) != 3:
            return False
        from newclid.statement import Statement

        a, b, c = statement.args
        angle_stmt = Statement.from_tokens(
            ("angle3_compute", a.name, b.name, c.name), statement.dep_graph
        )
        if angle_stmt is None:
            return False
        angle_result = statement.dep_graph.ar.angle3_system.compute_expr_value(
            angle_stmt,
            include_support=False,
        )
        if angle_result.value is None:
            return False
        value = trig_expr(cls.VALUE_NAME, angle_result.value)
        if value is None:
            return False
        pred_name = {
            "cos": "cosconst",
            "sin": "sinconst",
            "tan": "tanconst",
        }[cls.VALUE_NAME]
        trig_stmt = Statement.from_tokens(
            (pred_name, a.name, b.name, c.name, trig_value_to_token(value)),
            statement.dep_graph,
        )
        return trig_stmt is not None and trig_stmt.check()

    @classmethod
    def to_tokens(cls, args: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(p.name for p in args)

    @classmethod
    def to_str(cls, statement: Statement) -> str:
        return cls.NAME + " " + " ".join(cls.to_tokens(statement.args))

    @classmethod
    def pretty(cls, statement: Statement) -> str:
        return f"compute {cls.VALUE_NAME}({''.join(p.pretty_name for p in statement.args)})"


class CosCompute(_TrigComputeBase):
    NAME = "cos_compute"
    VALUE_NAME = "cos"


class SinCompute(_TrigComputeBase):
    NAME = "sin_compute"
    VALUE_NAME = "sin"


class TanCompute(_TrigComputeBase):
    NAME = "tan_compute"
    VALUE_NAME = "tan"
