#!/usr/bin/env python3
"""Convert Geometry3K / PGPS9K annotations to Newclid problem text.

The converter targets the annotated JSON format used by InterGPS/Geometry3K and
PGPS9K releases: examples contain ``point_instances``, optional
``point_positions``, and logic-form fields such as ``diagram_logic_forms``,
``text_logic_forms``, or ``logic_forms_annotated``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Iterator
from zipfile import ZipFile

import sympy as sp


POINT_RE = re.compile(r"^[A-Z][A-Za-z0-9_]*$")
NUMBER_RE = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)$")
SYMBOLIC_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class LFNode:
    name: str
    args: tuple["LFValue", ...] = ()


LFValue = LFNode | str


@dataclass(frozen=True)
class LinearExpr:
    coeffs: dict[str, Fraction]
    const: Fraction = Fraction(0)

    @property
    def is_symbolic(self) -> bool:
        return any(value != 0 for value in self.coeffs.values())

    def scaled(self, factor: Fraction) -> "LinearExpr":
        return LinearExpr(
            {name: coeff * factor for name, coeff in self.coeffs.items()},
            self.const * factor,
        )


@dataclass(frozen=True)
class SymbolicQuantity:
    kind: str
    points: tuple[str, ...]
    expr: LinearExpr
    source: str


@dataclass
class ConvertReport:
    converted: int = 0
    skipped_empty: int = 0
    skipped_no_goal: int = 0
    ignored_forms: Counter[str] = field(default_factory=Counter)
    unsupported_forms: Counter[str] = field(default_factory=Counter)
    unsupported_goals: Counter[str] = field(default_factory=Counter)
    parse_errors: list[dict[str, str]] = field(default_factory=list)
    problem_warnings: list[dict[str, Any]] = field(default_factory=list)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "converted": self.converted,
            "skipped_empty": self.skipped_empty,
            "skipped_no_goal": self.skipped_no_goal,
            "ignored_forms": dict(self.ignored_forms.most_common()),
            "unsupported_forms": dict(self.unsupported_forms.most_common()),
            "unsupported_goals": dict(self.unsupported_goals.most_common()),
            "parse_errors": self.parse_errors,
            "problem_warnings": self.problem_warnings,
        }


class LogicParser:
    def __init__(self, text: str) -> None:
        self.text = text.strip()
        self.i = 0

    def parse(self) -> LFNode:
        node = self._parse_value()
        self._skip_ws()
        if self.i != len(self.text):
            raise ValueError(f"trailing text at {self.i}: {self.text[self.i:]}")
        if not isinstance(node, LFNode):
            raise ValueError(f"expected predicate call, got {node!r}")
        return node

    def _parse_value(self) -> LFValue:
        self._skip_ws()
        start = self.i
        depth = 0
        while self.i < len(self.text):
            ch = self.text[self.i]
            if depth == 0 and ch in ",)":
                break
            if ch == "(":
                if depth == 0:
                    name = self.text[start:self.i].strip()
                    self.i += 1
                    args = self._parse_args()
                    return LFNode(name, tuple(args))
                depth += 1
            elif ch == ")":
                if depth == 0:
                    break
                depth -= 1
            self.i += 1
        token = self.text[start:self.i].strip()
        if not token:
            raise ValueError(f"empty token at {start}")
        return token

    def _parse_args(self) -> list[LFValue]:
        args: list[LFValue] = []
        while True:
            self._skip_ws()
            if self.i >= len(self.text):
                raise ValueError("unclosed '('")
            if self.text[self.i] == ")":
                self.i += 1
                return args
            args.append(self._parse_value())
            self._skip_ws()
            if self.i < len(self.text) and self.text[self.i] == ",":
                self.i += 1

    def _skip_ws(self) -> None:
        while self.i < len(self.text) and self.text[self.i].isspace():
            self.i += 1


def parse_logic_form(text: str) -> LFNode:
    return LogicParser(text).parse()


def parse_logic_form_lenient(text: str) -> LFNode:
    current = text.strip()
    last_error: ValueError | None = None
    while current:
        try:
            return parse_logic_form(current)
        except ValueError as exc:
            last_error = exc
            if not current.endswith(")"):
                break
            current = current[:-1].rstrip()
    if last_error is not None:
        raise last_error
    raise ValueError("empty logic form")


def node_name(value: LFValue) -> str | None:
    return value.name if isinstance(value, LFNode) else str(value)


def point_name(value: LFValue) -> str | None:
    if isinstance(value, LFNode):
        if value.name == "Point" and len(value.args) == 1:
            return point_name(value.args[0])
        return None
    text = normalize_point_token(str(value).strip())
    return text if POINT_RE.match(text) and "_" not in text else None


def normalize_point_token(text: str) -> str:
    prime_count = len(text) - len(text.rstrip("'"))
    if prime_count:
        text = text.rstrip("'") + ("p" * prime_count)
    return text


def line_points(value: LFValue) -> tuple[str, str] | None:
    if isinstance(value, LFNode):
        if value.name == "Line" and len(value.args) == 2:
            a = point_name(value.args[0])
            b = point_name(value.args[1])
            if a and b and a != b:
                return a, b
        return None
    text = str(value).strip()
    if len(text) == 2 and text.isalpha() and text.isupper() and text[0] != text[1]:
        return text[0], text[1]
    return None


def canonical_line(line: tuple[str, str]) -> tuple[str, str]:
    a, b = line
    return (a, b) if a <= b else (b, a)


def angle_points(value: LFValue) -> tuple[str, str, str] | None:
    if not isinstance(value, LFNode) or value.name != "Angle" or len(value.args) != 3:
        return None
    pts = tuple(point_name(arg) for arg in value.args)
    if all(pts) and len(set(pts)) == 3:
        return pts  # type: ignore[return-value]
    return None


def angle_vertex(value: LFValue) -> str | None:
    if isinstance(value, LFNode) and value.name == "Angle" and len(value.args) == 1:
        return point_name(value.args[0])
    return None


def angle_label(value: LFValue) -> str | None:
    if isinstance(value, LFNode) and value.name == "Angle" and len(value.args) == 1:
        raw = node_name(value.args[0])
        if raw is not None and re.fullmatch(r"\d+", str(raw).strip()):
            return str(raw).strip()
    if not isinstance(value, LFNode):
        text = str(value).strip()
        m = re.fullmatch(r"[Aa]ngle\s+(\d+)", text)
        if m:
            return m.group(1)
    return None


def arc_points(value: LFValue) -> tuple[str, ...] | None:
    if isinstance(value, LFNode) and value.name == "Arc" and len(value.args) in {2, 3}:
        pts = tuple(point_name(arg) for arg in value.args)
        if all(pts) and len(set(pts)) == len(pts):
            return pts  # type: ignore[return-value]
    return None


POLYGON_NAMES = {
    "Triangle": "triangle",
    "Quadrilateral": "quadrilateral",
    "Parallelogram": "parallelogram",
    "Rectangle": "rectangle",
    "Square": "square",
    "Rhombus": "rhombus",
    "Trapezoid": "trapezoid",
    "Kite": "kite",
    "Pentagon": "polygon",
    "Hexagon": "polygon",
    "Heptagon": "polygon",
    "Octagon": "polygon",
    "Nonagon": "polygon",
    "Decagon": "polygon",
    "Polygon": "polygon",
}


def polygon_points(value: LFValue) -> tuple[str, tuple[str, ...]] | None:
    if not isinstance(value, LFNode):
        return None
    if value.name not in POLYGON_NAMES:
        if value.name in {"Isosceles", "Equilateral", "Regular"} and value.args:
            return polygon_points(value.args[0])
        return None
    pts = tuple(point_name(arg) for arg in value.args)
    if len(pts) >= 3 and all(pts):
        return POLYGON_NAMES[value.name], pts  # type: ignore[return-value]
    return None


def regular_polygon_points(value: LFValue) -> tuple[str, ...] | None:
    if not isinstance(value, LFNode) or not value.args:
        return None
    if value.name == "Regular":
        poly = polygon_points(value.args[0])
        return poly[1] if poly else None
    if value.name == "Equilateral":
        poly = polygon_points(value.args[0])
        if poly and len(poly[1]) == 3:
            return poly[1]
    return None


def equilateral_polygon_points(value: LFValue) -> tuple[str, ...] | None:
    if isinstance(value, LFNode) and value.name == "Equilateral" and value.args:
        poly = polygon_points(value.args[0])
        return poly[1] if poly else None
    return None


def side_line(value: LFValue) -> tuple[str, str] | None:
    if isinstance(value, LFNode) and value.name == "SideOf" and len(value.args) == 1:
        poly = polygon_points(value.args[0])
        if poly and len(poly[1]) >= 2:
            return poly[1][0], poly[1][1]
    return None


def circle_center(value: LFValue) -> str | None:
    if isinstance(value, LFNode) and value.name == "Circle" and value.args:
        return point_name(value.args[0])
    return None


def radius_center(value: LFValue) -> str | None:
    if isinstance(value, LFNode) and value.name == "RadiusOf" and len(value.args) == 1:
        return circle_center(value.args[0])
    return None


def diameter_center(value: LFValue) -> str | None:
    if isinstance(value, LFNode) and value.name == "DiameterOf" and len(value.args) == 1:
        return circle_center(value.args[0])
    return None


def circle_radius_metric(value: LFValue) -> tuple[str, Fraction] | None:
    center = radius_center(value)
    if center:
        return center, Fraction(1)
    center = diameter_center(value)
    if center:
        return center, Fraction(2)
    if isinstance(value, LFNode) and value.name == "Mul" and len(value.args) == 2:
        left_value = normalize_value(value.args[0])
        right = circle_radius_metric(value.args[1])
        if left_value and right:
            factor = parse_numeric_fraction(left_value)
            if factor is not None:
                return right[0], right[1] * factor
        right_value = normalize_value(value.args[1])
        left = circle_radius_metric(value.args[0])
        if right_value and left:
            factor = parse_numeric_fraction(right_value)
            if factor is not None:
                return left[0], left[1] * factor
    if isinstance(value, LFNode) and value.name == "HalfOf" and len(value.args) == 1:
        inner = circle_radius_metric(value.args[0])
        if inner:
            return inner[0], inner[1] / 2
    return None


def circumference_center(value: LFValue) -> str | None:
    if isinstance(value, LFNode) and value.name == "CircumferenceOf" and len(value.args) == 1:
        return circle_center(value.args[0])
    return None


def is_numeric(text: str) -> bool:
    return bool(NUMBER_RE.match(text))


def normalize_value(value: LFValue) -> str | None:
    if isinstance(value, LFNode):
        return None
    text = str(value).strip()
    text = text.replace(" ", "")
    text = text.replace("\\sqrt", "sqrt")
    text = text.replace("{", "(").replace("}", ")")
    text = text.replace("\\frac", "")
    text = re.sub(r"\(([^()]+)\)\(([^()]+)\)", r"(\1)/(\2)", text)
    text = text.replace("^", "**")
    if re.fullmatch(r"[A-Za-z]", text) or is_numeric(text):
        return text
    if not SYMBOLIC_RE.search(text) or re.fullmatch(r"[0-9A-Za-z+\-*/().]+", text):
        return text
    return None


def _sympy_expr_text(text: str) -> str:
    text = text.replace("^", "**")
    text = re.sub(r"(?<=\d)(?=[A-Za-z])", "*", text)
    text = re.sub(r"(?<=[A-Za-z])(?=\d)", "*", text)
    text = re.sub(r"(?<=\))(?=[A-Za-z])", "*", text)
    text = re.sub(r"(?<=[A-Za-z])(?=\()", "*", text)
    return text


def parse_linear_expr(text: str) -> LinearExpr | None:
    try:
        expr = sp.sympify(_sympy_expr_text(text))
    except (sp.SympifyError, TypeError, ValueError):
        return None
    symbols = sorted(expr.free_symbols, key=lambda sym: sym.name)
    if any(not re.fullmatch(r"[a-zA-Z]", sym.name) for sym in symbols):
        return None
    if symbols:
        poly = sp.Poly(expr, *symbols)
        if poly.total_degree() > 1:
            return None
    coeffs: dict[str, Fraction] = {}
    try:
        for sym in symbols:
            coeff = sp.Rational(sp.expand(expr).coeff(sym))
            coeffs[sym.name] = Fraction(int(coeff.p), int(coeff.q))
        const_expr = sp.Rational(sp.expand(expr).subs({sym: 0 for sym in symbols}))
    except (TypeError, ValueError):
        return None
    return LinearExpr(coeffs, Fraction(int(const_expr.p), int(const_expr.q)))


def fraction_token(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def parse_numeric_fraction(value: str) -> Fraction | None:
    expr = parse_linear_expr(value)
    if expr is None or expr.is_symbolic:
        return None
    return expr.const


def half_value_token(value: str) -> str | None:
    expr = parse_linear_expr(value)
    if expr is None:
        return None
    expr = expr.scaled(Fraction(1, 2))
    if expr.is_symbolic:
        pieces: list[str] = []
        for name, coeff in sorted(expr.coeffs.items()):
            if coeff == 0:
                continue
            coeff_text = "" if coeff == 1 else "-" if coeff == -1 else fraction_token(coeff)
            pieces.append(f"{coeff_text}{name}")
        if expr.const:
            pieces.append(fraction_token(expr.const))
        return "+".join(pieces).replace("+-", "-") if pieces else "0"
    return fraction_token(expr.const)


def degrees_to_pi_fraction(value: str) -> str | None:
    if not is_numeric(value):
        return None
    frac = Fraction(value) / 180
    return f"{frac.numerator}/{frac.denominator}"


def dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def pred_key(node: LFNode) -> str:
    if node.name in {"Find", "Prove"} and node.args and isinstance(node.args[0], LFNode):
        return f"{node.name}:{node.args[0].name}"
    return node.name


AffineTerms = list[tuple[tuple[str, ...], Fraction]]


def _merge_kind(left: str | None, right: str | None) -> str | None:
    if left is None:
        return right
    if right is None:
        return left
    return left if left == right else None


def _scale_affine(
    parsed: tuple[str | None, AffineTerms, Fraction], factor: Fraction
) -> tuple[str | None, AffineTerms, Fraction]:
    kind, terms, const = parsed
    return kind, [(points, coeff * factor) for points, coeff in terms], const * factor


def _combine_affine(
    left: tuple[str | None, AffineTerms, Fraction],
    right: tuple[str | None, AffineTerms, Fraction],
    sign: Fraction,
) -> tuple[str | None, AffineTerms, Fraction] | None:
    l_kind, l_terms, l_const = left
    r_kind, r_terms, r_const = right
    kind = _merge_kind(l_kind, r_kind)
    if kind is None and (l_kind is not None or r_kind is not None):
        return None
    return kind, l_terms + [(points, coeff * sign) for points, coeff in r_terms], l_const + sign * r_const


def parse_metric_affine_expr(value: LFValue) -> tuple[str | None, AffineTerms, Fraction] | None:
    """Parse a linear metric expression over lengths, angles, or areas.

    Numeric constants are kept in their source unit here. The caller converts
    angle constants from degrees to pi-fractions once the expression kind is known.
    """

    l_len = length_line(value)
    if l_len:
        return "length", [(l_len, Fraction(1))], Fraction(0)
    l_ang = measure_angle(value)
    if l_ang:
        return "angle", [(l_ang, Fraction(1))], Fraction(0)
    l_area = area_shape(value)
    if l_area:
        _, pts = l_area
        return "area", [(pts, Fraction(1))], Fraction(0)
    val = normalize_value(value)
    if val and parse_linear_expr(val) is not None:
        expr = parse_linear_expr(val)
        if expr is not None and not expr.is_symbolic:
            return None, [], expr.const
        return None

    if not isinstance(value, LFNode):
        return None
    name = value.name
    args = value.args
    if name == "Add" and len(args) >= 2:
        parsed = parse_metric_affine_expr(args[0])
        if parsed is None:
            return None
        for arg in args[1:]:
            rhs = parse_metric_affine_expr(arg)
            if rhs is None:
                return None
            parsed = _combine_affine(parsed, rhs, Fraction(1))
            if parsed is None:
                return None
        return parsed
    if name == "Sub" and len(args) == 2:
        left = parse_metric_affine_expr(args[0])
        right = parse_metric_affine_expr(args[1])
        if left is None or right is None:
            return None
        return _combine_affine(left, right, Fraction(-1))
    if name == "HalfOf" and len(args) == 1:
        parsed = parse_metric_affine_expr(args[0])
        return _scale_affine(parsed, Fraction(1, 2)) if parsed is not None else None
    if name == "Mul" and len(args) == 2:
        left = parse_metric_affine_expr(args[0])
        right = parse_metric_affine_expr(args[1])
        if left is None or right is None:
            return None
        if left[0] is None and not left[1]:
            return _scale_affine(right, left[2])
        if right[0] is None and not right[1]:
            return _scale_affine(left, right[2])
        return None
    return None


def metric_affine_relation(left: LFValue, right: LFValue) -> tuple[str, AffineTerms, Fraction] | None:
    l_expr = parse_metric_affine_expr(left)
    r_expr = parse_metric_affine_expr(right)
    if l_expr is None or r_expr is None:
        return None
    combined = _combine_affine(l_expr, r_expr, Fraction(-1))
    if combined is None:
        return None
    kind, terms, const = combined
    if kind is None or not terms:
        return None
    if kind == "angle":
        const *= Fraction(1, 180)
    merged: dict[tuple[str, ...], Fraction] = {}
    for points, coeff in terms:
        merged[points] = merged.get(points, Fraction(0)) + coeff
    terms = [(points, coeff) for points, coeff in merged.items() if coeff]
    if not terms:
        return None
    return kind, terms, const


AreaAffineTerms = list[tuple[str, tuple[str, ...], Fraction]]


def parse_area_affine_expr(value: LFValue) -> tuple[AreaAffineTerms, Fraction] | None:
    area = area_shape(value)
    if area:
        shape, pts = area
        return [(shape, pts, Fraction(1))], Fraction(0)

    val = normalize_value(value)
    if val and parse_linear_expr(val) is not None:
        expr = parse_linear_expr(val)
        if expr is not None and not expr.is_symbolic:
            return [], expr.const
        return None

    if not isinstance(value, LFNode):
        return None
    name = value.name
    args = value.args
    if name == "Add" and len(args) >= 2:
        parsed = parse_area_affine_expr(args[0])
        if parsed is None:
            return None
        terms, const = parsed
        terms = list(terms)
        for arg in args[1:]:
            rhs = parse_area_affine_expr(arg)
            if rhs is None:
                return None
            r_terms, r_const = rhs
            terms.extend(r_terms)
            const += r_const
        return terms, const
    if name == "Sub" and len(args) == 2:
        left = parse_area_affine_expr(args[0])
        right = parse_area_affine_expr(args[1])
        if left is None or right is None:
            return None
        l_terms, l_const = left
        r_terms, r_const = right
        return list(l_terms) + [(shape, pts, -coeff) for shape, pts, coeff in r_terms], l_const - r_const
    if name == "HalfOf" and len(args) == 1:
        parsed = parse_area_affine_expr(args[0])
        if parsed is None:
            return None
        terms, const = parsed
        return [(shape, pts, coeff / 2) for shape, pts, coeff in terms], const / 2
    if name == "Mul" and len(args) == 2:
        left = parse_area_affine_expr(args[0])
        right = parse_area_affine_expr(args[1])
        if left is None or right is None:
            return None
        if not left[0]:
            factor = left[1]
            terms, const = right
            return [(shape, pts, coeff * factor) for shape, pts, coeff in terms], const * factor
        if not right[0]:
            factor = right[1]
            terms, const = left
            return [(shape, pts, coeff * factor) for shape, pts, coeff in terms], const * factor
    return None


def format_scompute_affine_goal(terms: AreaAffineTerms, const: Fraction) -> str | None:
    merged: dict[tuple[str, tuple[str, ...]], Fraction] = {}
    for shape, pts, coeff in terms:
        merged[(shape, pts)] = merged.get((shape, pts), Fraction(0)) + coeff
    tokens = ["scompute_affine"]
    for (shape, pts), coeff in merged.items():
        if coeff == 0:
            continue
        tokens.extend((shape, str(len(pts)), *pts, fraction_token(coeff)))
    if len(tokens) == 1:
        return None
    tokens.append(fraction_token(const))
    return " ".join(tokens)


def trig_goal(value: LFValue) -> tuple[str, tuple[str, ...] | str] | None:
    if isinstance(value, LFNode) and value.name == "RatioOf" and len(value.args) == 1:
        value = value.args[0]
    if not isinstance(value, LFNode) or value.name not in {"SinOf", "CosOf", "TanOf"} or len(value.args) != 1:
        return None
    pred = {"SinOf": "sin_compute", "CosOf": "cos_compute", "TanOf": "tan_compute"}[value.name]
    arg = value.args[0]
    if isinstance(arg, LFNode) and arg.name == "MeasureOf" and len(arg.args) == 1:
        arg = arg.args[0]
    angle = angle_points(arg)
    if angle:
        return pred, angle
    vertex = angle_vertex(arg)
    if vertex:
        return pred, vertex
    label = angle_label(arg)
    if label:
        return pred, f"label:{label}"
    return None


def ratio_line_pair(value: LFValue) -> tuple[tuple[str, str], tuple[str, str]] | None:
    if not isinstance(value, LFNode) or value.name != "RatioOf" or len(value.args) != 2:
        return None
    left = length_line(value.args[0]) or line_points(value.args[0]) or side_line(value.args[0])
    right = length_line(value.args[1]) or line_points(value.args[1]) or side_line(value.args[1])
    if left and right:
        return left, right
    return None


def ratio_angle_pair(value: LFValue) -> tuple[tuple[str, str, str], tuple[str, str, str]] | None:
    if not isinstance(value, LFNode) or value.name != "RatioOf" or len(value.args) != 2:
        return None
    left = measure_angle(value.args[0]) or angle_points(value.args[0])
    right = measure_angle(value.args[1]) or angle_points(value.args[1])
    if left and right:
        return left, right
    return None


def side_congruence_statements(pts: tuple[str, ...]) -> list[str]:
    if len(pts) < 3:
        return []
    return [
        f"cong {pts[i]} {pts[(i + 1) % len(pts)]} {pts[(i + 1) % len(pts)]} {pts[(i + 2) % len(pts)]}"
        for i in range(len(pts))
    ]


def circumcircle_statements(center: str, pts: tuple[str, ...]) -> list[str]:
    if len(pts) < 2:
        return []
    out = [f"circle {center} {' '.join(pts)}"]
    first = pts[0]
    for p in pts[1:]:
        out.append(f"cong {center} {first} {center} {p}")
    return out


def regular_center_angle_statements(center: str, pts: tuple[str, ...]) -> list[str]:
    if len(pts) < 3:
        return []
    step = fraction_token(Fraction(2, len(pts)))
    return [
        f"angle3_const {pts[i]} {center} {pts[(i + 1) % len(pts)]} {step}"
        for i in range(len(pts))
    ]


def similar_polygon_statements(p1: tuple[str, ...], p2: tuple[str, ...]) -> list[str]:
    if len(p1) != len(p2) or len(p1) < 3:
        return []
    n = len(p1)
    out: list[str] = []
    for i in range(n):
        out.append(
            "angle3_eq "
            f"{p1[(i - 1) % n]} {p1[i]} {p1[(i + 1) % n]} "
            f"{p2[(i - 1) % n]} {p2[i]} {p2[(i + 1) % n]}"
        )
    for i in range(n):
        out.append(
            "eqratio "
            f"{p1[i]} {p1[(i + 1) % n]} {p1[(i + 1) % n]} {p1[(i + 2) % n]} "
            f"{p2[i]} {p2[(i + 1) % n]} {p2[(i + 1) % n]} {p2[(i + 2) % n]}"
        )
    return out


class NewclidConverter:
    def __init__(
        self, *, prefer_annotated: bool = True, include_coordinates: bool = False
    ) -> None:
        self.prefer_annotated = prefer_annotated
        self.include_coordinates = include_coordinates
        self._circle_members: dict[str, set[str]] = {}
        self._circle_radii: dict[str, str] = {}
        self._angle_aliases: dict[str, tuple[str, str, str]] = {}
        self._point_on_lines: dict[str, list[tuple[str, str]]] = {}
        self._midpoints: set[tuple[str, str, str]] = set()
        self._perpendiculars: list[tuple[tuple[str, str], tuple[str, str]]] = []
        self._symbolic_quantities: list[SymbolicQuantity] = []
        self._inferred_assumptions: list[str] = []
        self._conversion_warnings: list[str] = []
        self._created_construction = False
        self._record_line_instances: list[tuple[str, str]] = []
        self._record_point_positions: dict[str, tuple[float, float]] = {}

    def convert_record(
        self, problem_id: str, record: dict[str, Any], report: ConvertReport
    ) -> str | None:
        points = self._collect_points(record)
        assumptions: list[str] = []
        goals: list[str] = []
        constructions: list[str] = []
        warnings: list[str] = []
        self._circle_members = {}
        self._circle_radii = {}
        self._angle_aliases = {}
        self._point_on_lines = {}
        self._midpoints = set()
        self._perpendiculars = []
        self._symbolic_quantities = []
        self._inferred_assumptions = []
        self._conversion_warnings = []
        self._created_construction = False
        self._record_point_positions = self._normalized_record_positions(record)
        self._record_line_instances = [
            canonical_line(line)
            for raw in (record.get("line_instances") or [])
            if (line := line_points(str(raw)))
        ]

        for form in self._logic_forms(record):
            if not form or not form.strip():
                continue
            try:
                node = parse_logic_form_lenient(form)
            except ValueError as exc:
                report.parse_errors.append(
                    {"problem": problem_id, "form": form, "error": str(exc)}
                )
                continue
            self._created_construction = False
            converted = self._convert_node(node, points)
            if node.name in {"Find", "Prove"}:
                if converted:
                    goals.extend(converted)
                elif converted == []:
                    report.ignored_forms[pred_key(node)] += 1
                else:
                    report.unsupported_goals[pred_key(node)] += 1
                    warnings.append(f"unsupported goal: {form}")
            elif converted:
                assumptions.extend(converted)
                points.update(extract_points_from_tokens(converted))
            elif converted == []:
                if self._created_construction:
                    continue
                report.ignored_forms[pred_key(node)] += 1
            else:
                report.unsupported_forms[pred_key(node)] += 1

        assumptions.extend(self._symbolic_affine_assumptions())
        assumptions.extend(self._text_variable_value_assumptions(record, points))
        assumptions.extend(self._inferred_assumptions)
        assumptions.extend(self._regular_polygon_apothem_assumptions(assumptions, points))
        assumptions.extend(self._inferred_centroid_assumptions(points))
        assumptions.extend(self._inferred_chord_distance_perpendiculars(points))
        assumptions.extend(self._inferred_coordinate_perpendiculars(points))
        assumptions.extend(self._circle_assumptions())
        assumptions = self._regular_triangle_incircle_radius_rewrite(assumptions, points)
        # Keep circle-line relations conservative at conversion time.
        #
        # Tangent/secant are higher-level semantic predicates.  Inferring them
        # from visible line groups here can over-constrain the metric build
        # stage: a chord midpoint on a circle line can look like an external
        # secant point, and a radius line can be mistaken for a tangent.  Newclid
        # now derives tangent/secant candidates on demand when arc theorems need
        # them, using the built graph and visible segments without committing
        # those guesses as premises.
        constructions.extend(self._base_constructions(record, sorted(points)))
        assumptions = [a for a in dedupe(assumptions) if not self._is_shape_duplicate(a)]
        goals = dedupe(goals)
        warnings.extend(self._conversion_warnings)

        if not constructions and not assumptions and not goals:
            report.skipped_empty += 1
            return None
        if not goals:
            report.skipped_no_goal += 1
            if warnings:
                report.problem_warnings.append({"problem": problem_id, "warnings": warnings})
            return None

        if warnings:
            report.problem_warnings.append({"problem": problem_id, "warnings": warnings})

        left = "; ".join(constructions + [f"assume {a}" for a in assumptions])
        right = "; ".join(goals)
        problem = f"{left} ? {right}" if right else left
        report.converted += 1
        return f"{problem_id}\n{problem}"

    def _logic_forms(self, record: dict[str, Any]) -> list[str]:
        if self.prefer_annotated and record.get("logic_forms_annotated"):
            forms = list(record["logic_forms_annotated"])

            def three_point_arc_replacement_key(form: str) -> tuple[str, str, str] | None:
                try:
                    node = parse_logic_form_lenient(form)
                except ValueError:
                    return None
                if node.name == "Equals" and len(node.args) == 2:
                    left_arc = measure_arc(node.args[0])
                    right_arc = measure_arc(node.args[1])
                    left_value = normalize_value(node.args[1])
                    right_value = normalize_value(node.args[0])
                    if left_arc and len(left_arc) == 3 and left_value:
                        return ("Equals", left_arc[0], left_arc[-1])
                    if right_arc and len(right_arc) == 3 and right_value:
                        return ("Equals", right_arc[0], right_arc[-1])
                if node.name in {"Find", "Prove"} and node.args:
                    target = node.args[0]
                    if isinstance(target, LFNode) and target.name == "Equals" and len(target.args) == 2:
                        for side in target.args:
                            arc = measure_arc(side)
                            if arc and len(arc) == 3:
                                return (node.name, arc[0], arc[-1])
                    arc = measure_arc(target)
                    if arc and len(arc) == 3:
                        return (node.name, arc[0], arc[-1])
                return None

            def two_point_arc_key(form: str) -> tuple[str, str, str] | None:
                try:
                    node = parse_logic_form_lenient(form)
                except ValueError:
                    return None
                if node.name == "Equals" and len(node.args) == 2:
                    left_arc = measure_arc(node.args[0])
                    right_arc = measure_arc(node.args[1])
                    left_value = normalize_value(node.args[1])
                    right_value = normalize_value(node.args[0])
                    if left_arc and len(left_arc) == 2 and left_value:
                        return ("Equals", left_arc[0], left_arc[-1])
                    if right_arc and len(right_arc) == 2 and right_value:
                        return ("Equals", right_arc[0], right_arc[-1])
                if node.name in {"Find", "Prove"} and node.args:
                    target = node.args[0]
                    arc = measure_arc(target)
                    if arc and len(arc) == 2:
                        return (node.name, arc[0], arc[-1])
                return None

            for text_form in record.get("text_logic_forms") or []:
                key = three_point_arc_replacement_key(text_form)
                if key is None or text_form in forms:
                    continue
                forms = [
                    form
                    for form in forms
                    if two_point_arc_key(form) != key
                ]
                forms.append(text_form)
            return forms
        forms: list[str] = []
        forms.extend(record.get("diagram_logic_forms") or [])
        forms.extend(record.get("text_logic_forms") or [])
        return forms

    def _collect_points(self, record: dict[str, Any]) -> set[str]:
        points = {name for p in record.get("point_instances") or [] if (name := point_name(str(p)))}
        for key in ("point_positions", "point_coordinates"):
            value = record.get(key)
            if isinstance(value, dict):
                points.update(name for p in value if (name := point_name(str(p))))
        for line in record.get("line_instances") or []:
            pts = line_points(str(line))
            if pts:
                points.update(pts)
        return points

    def _base_constructions(self, record: dict[str, Any], points: list[str]) -> list[str]:
        positions = record.get("point_positions")
        normalized_positions = {
            name: coords
            for raw_name, coords in (positions.items() if isinstance(positions, dict) else [])
            if (name := point_name(str(raw_name)))
        }
        free_constructions: list[str] = []
        dependent_constructions: list[str] = []
        for p in points:
            token = p
            if self.include_coordinates and p in normalized_positions:
                coords = normalized_positions[p]
                if isinstance(coords, (list, tuple)) and len(coords) >= 2:
                    token = f"{p}@{fmt_number(coords[0])}_{fmt_number(coords[1])}"
            on_lines = self._point_on_lines.get(p)
            if on_lines:
                a, b = on_lines[0]
                dependent_constructions.append(f"{token} = on_line {p} {a} {b}")
            else:
                free_constructions.append(f"{token} = free {p}")
        return free_constructions + dependent_constructions

    def _add_symbolic_quantity(
        self,
        *,
        kind: str,
        points: tuple[str, ...],
        value: str,
        source: str,
        angle_degrees: bool = False,
    ) -> bool:
        expr = parse_linear_expr(value)
        if expr is None or not expr.is_symbolic:
            return False
        if angle_degrees:
            expr = expr.scaled(Fraction(1, 180))
        self._symbolic_quantities.append(
            SymbolicQuantity(kind=kind, points=points, expr=expr, source=source)
        )
        return True

    def _circle_center_for_arc(self, *arc: str) -> str | None:
        if len(arc) < 2:
            return None
        candidates = [
            center
            for center, members in self._circle_members.items()
            if all(point in members for point in arc)
        ]
        return candidates[0] if len(candidates) == 1 else None

    def _points_known_on_line(self, line: tuple[str, str]) -> set[str]:
        canonical = canonical_line(line)
        points = set(canonical)
        for point, lines in self._point_on_lines.items():
            if canonical in lines:
                points.add(point)
        return points

    def _line_matches(self, line: tuple[str, str], target: tuple[str, str]) -> bool:
        known = self._points_known_on_line(target)
        return line[0] in known and line[1] in known

    def _record_midpoint_from_congruent_segments(
        self, left: tuple[str, str], right: tuple[str, str]
    ) -> None:
        shared = sorted(set(left) & set(right))
        if len(shared) != 1:
            return
        midpoint = shared[0]
        a = left[0] if left[1] == midpoint else left[1]
        b = right[0] if right[1] == midpoint else right[1]
        if a == b:
            return
        if midpoint not in self._points_known_on_line((a, b)):
            return
        e0, e1 = sorted((a, b), key=lambda p: (p.lower(), p))
        self._midpoints.add((midpoint, e0, e1))

    def _side_midpoint(self, a: str, b: str) -> str | None:
        target = set((a, b))
        candidates = [
            midpoint
            for midpoint, e0, e1 in self._midpoints
            if {e0, e1} == target
        ]
        return sorted(candidates, key=lambda p: (p.lower(), p))[0] if candidates else None

    def _median_foot_for_centroid(
        self, center: str, vertex: str, side: tuple[str, str]
    ) -> str | None:
        candidates: list[str] = []
        for point in self._points_known_on_line(side):
            if point in {center, vertex, *side}:
                continue
            if center in self._points_known_on_line((vertex, point)):
                candidates.append(point)
        return sorted(candidates, key=lambda p: (p.lower(), p))[0] if candidates else None

    def _centroid_statement_for(self, center: str, triangle: tuple[str, str, str]) -> str | None:
        a, b, c = triangle
        x = self._median_foot_for_centroid(center, a, (b, c))
        y = self._median_foot_for_centroid(center, b, (c, a))
        z = self._median_foot_for_centroid(center, c, (a, b))
        if x and y and z:
            return f"centroid {x} {y} {z} {center} {a} {b} {c}"
        return None

    def _inferred_centroid_assumptions(self, points: set[str]) -> list[str]:
        assumptions: list[str] = []
        point_list = sorted(points, key=lambda p: (p.lower(), p))
        for a, b, c in itertools.combinations(point_list, 3):
            x = self._side_midpoint(b, c)
            y = self._side_midpoint(c, a)
            z = self._side_midpoint(a, b)
            if not (x and y and z):
                continue
            medians = [
                self._points_known_on_line((a, x)),
                self._points_known_on_line((b, y)),
                self._points_known_on_line((c, z)),
            ]
            common = set.intersection(*medians)
            common -= {a, b, c, x, y, z}
            for center in sorted(common, key=lambda p: (p.lower(), p)):
                assumptions.append(f"centroid {x} {y} {z} {center} {a} {b} {c}")
        return dedupe(assumptions)

    def _normalized_record_positions(self, record: dict[str, Any]) -> dict[str, tuple[float, float]]:
        raw = record.get("point_positions")
        if not isinstance(raw, dict):
            return {}
        positions: dict[str, tuple[float, float]] = {}
        for raw_name, xy in raw.items():
            name = point_name(str(raw_name))
            if not name or not isinstance(xy, (list, tuple)) or len(xy) < 2:
                continue
            try:
                positions[name] = (float(xy[0]), float(xy[1]))
            except (TypeError, ValueError):
                continue
        return positions

    def _visual_regular_polygon_center(self, pts: tuple[str, ...]) -> str | None:
        if len(pts) < 3 or not self._record_point_positions:
            return None
        vertex_positions = [self._record_point_positions.get(p) for p in pts]
        if any(pos is None for pos in vertex_positions):
            return None
        vertices = [pos for pos in vertex_positions if pos is not None]
        cx = sum(x for x, _ in vertices) / len(vertices)
        cy = sum(y for _, y in vertices) / len(vertices)
        xs = [x for x, _ in vertices]
        ys = [y for _, y in vertices]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
        best: tuple[float, str] | None = None
        for name, (x, y) in self._record_point_positions.items():
            if name in pts:
                continue
            dists = [((x - vx) ** 2 + (y - vy) ** 2) ** 0.5 for vx, vy in vertices]
            avg = sum(dists) / len(dists)
            if avg <= 1e-6:
                continue
            spread = (max(dists) - min(dists)) / avg
            center_offset = (((x - cx) ** 2 + (y - cy) ** 2) ** 0.5) / span
            score = spread + center_offset
            if spread <= 0.12 and center_offset <= 0.08 and (best is None or score < best[0]):
                best = (score, name)
        return best[1] if best else None

    def _regular_polygon_visual_circle_assumption(self, pts: tuple[str, ...]) -> str | None:
        center = self._visual_regular_polygon_center(pts)
        if center is None:
            return None
        existing_members = self._circle_members.get(center, set())
        if existing_members and not existing_members.issubset(set(pts)):
            return None
        return f"circle {center} {' '.join(pts)}"

    def _has_perpendicular_from_point_to_side(
        self, center: str, foot: str, side: tuple[str, str]
    ) -> bool:
        radial = canonical_line((center, foot))
        for left, right in self._perpendiculars:
            if left == radial and self._line_matches(right, side):
                return True
            if right == radial and self._line_matches(left, side):
                return True
        return False

    def _incenter_foot_for_side(self, center: str, side: tuple[str, str]) -> str | None:
        candidates: list[str] = []
        for point in self._points_known_on_line(side):
            if point in {center, *side}:
                continue
            if self._has_perpendicular_from_point_to_side(center, point, side) or self._coords_line_perpendicular((center, point), side):
                candidates.append(point)
        return sorted(candidates, key=lambda p: (p.lower(), p))[0] if candidates else None

    def _incenter_statement_for(self, center: str, triangle: tuple[str, str, str]) -> str:
        a, b, c = triangle
        x = self._incenter_foot_for_side(center, (b, c))
        y = self._incenter_foot_for_side(center, (c, a))
        z = self._incenter_foot_for_side(center, (a, b))
        if x and y and z:
            return f"incenter2 {x} {y} {z} {center} {a} {b} {c}"
        return f"incenter {center} {a} {b} {c}"

    def _regular_polygon_apothem_assumptions(
        self, assumptions: list[str], points: set[str]
    ) -> list[str]:
        out: list[str] = []
        seen: set[tuple[str, tuple[str, ...], str, str]] = set()
        for assumption in assumptions:
            tokens = assumption.split()
            if len(tokens) < 5 or tokens[:2] != ["shape", "regular_polygon"]:
                continue
            polygon = tuple(tokens[2:])
            center = self._visual_regular_polygon_center(polygon)
            if center is None:
                continue
            members = self._circle_members.get(center, set())
            if not members:
                continue
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                side = canonical_line((a, b))
                for foot in sorted(self._points_known_on_line(side), key=lambda p: (p.lower(), p)):
                    if foot in {center, a, b} or foot not in members:
                        continue
                    points.update((center, foot, a, b))
                    radial = canonical_line((center, foot))
                    if not any(
                        (left == radial and self._line_matches(right, side))
                        or (right == radial and self._line_matches(left, side))
                        for left, right in self._perpendiculars
                    ):
                        self._perpendiculars.append((radial, side))
                    key = (center, polygon, foot, f"{a}:{b}")
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(f"perp {center} {foot} {a} {b}")
        return dedupe(out)

    def _regular_triangle_incircle_radius_rewrite(
        self, assumptions: list[str], points: set[str]
    ) -> list[str]:
        shape_triangles: set[tuple[str, str, str]] = set()
        side_values: dict[frozenset[str], str] = {}
        incenter_rows: list[tuple[int, str, tuple[str, str, str]]] = []
        for idx, assumption in enumerate(assumptions):
            tokens = assumption.split()
            if len(tokens) == 5 and tokens[:2] == ["shape", "regular_polygon"]:
                shape_triangles.add(tuple(tokens[2:5]))
            elif len(tokens) == 4 and tokens[0] == "lconst":
                side_values[frozenset(tokens[1:3])] = tokens[3]
            elif len(tokens) == 5 and tokens[0] == "incenter":
                incenter_rows.append((idx, tokens[1], tuple(tokens[2:5])))

        to_remove: set[int] = set()
        rewritten_centers: set[str] = set()
        additions: list[str] = []
        for idx, center, triangle in incenter_rows:
            if triangle not in shape_triangles:
                continue
            side_value = None
            for u, v in (
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ):
                side_value = side_values.get(frozenset((u, v)))
                if side_value is not None:
                    break
            if side_value is None:
                continue
            points.update((center, *triangle))
            additions.append(f"radius_const {center} ({side_value})*sqrt(3)/6")
            to_remove.add(idx)
            rewritten_centers.add(center)

        if rewritten_centers:
            triangle_side_sets = {
                frozenset((triangle[0], triangle[1])),
                frozenset((triangle[1], triangle[2])),
                frozenset((triangle[2], triangle[0])),
            } if len(shape_triangles) == 1 else set()
            for idx, assumption in enumerate(assumptions):
                if idx in to_remove:
                    continue
                tokens = assumption.split()
                if not tokens:
                    continue
                if tokens[0] == "circle" and len(tokens) >= 3 and tokens[1] in rewritten_centers:
                    to_remove.add(idx)
                    continue
                if tokens[0] == "perp" and len(tokens) == 5 and tokens[0 + 1] in rewritten_centers:
                    to_remove.add(idx)
                    continue
                if (
                    tokens[0] == "perp"
                    and len(tokens) == 5
                    and tokens[4] in rewritten_centers
                    and frozenset(tokens[1:3]) in triangle_side_sets
                ):
                    to_remove.add(idx)

        rewritten = [
            assumption for idx, assumption in enumerate(assumptions) if idx not in to_remove
        ]
        rewritten.extend(additions)
        return dedupe(rewritten)

    def _symbolic_goal_for_variable(self, variable: str) -> list[str] | None:
        exact: list[SymbolicQuantity] = []
        fallback: list[SymbolicQuantity] = []
        for quantity in self._symbolic_quantities:
            coeff = quantity.expr.coeffs.get(variable, Fraction(0))
            if coeff == 0:
                continue
            other_vars = {
                name: value
                for name, value in quantity.expr.coeffs.items()
                if name != variable and value != 0
            }
            if other_vars:
                continue
            if coeff == 1 and quantity.expr.const == 0:
                exact.append(quantity)
            else:
                fallback.append(quantity)
        candidates = exact or fallback
        if not candidates:
            return None
        quantity = candidates[0]
        if quantity.kind == "length" and len(quantity.points) == 2:
            if quantity.expr.coeffs.get(variable) != 1 or quantity.expr.const != 0:
                self._conversion_warnings.append(
                    f"proxy goal for Find({variable}): lcompute {' '.join(quantity.points)} "
                    f"represents {quantity.source}; recover {variable} from the solved length expression."
                )
            return [f"lcompute {quantity.points[0]} {quantity.points[1]}"]
        if quantity.kind == "angle" and len(quantity.points) == 3:
            self._conversion_warnings.append(
                f"proxy goal for Find({variable}): angle3_compute {' '.join(quantity.points)} "
                f"represents {quantity.source}; solver output is a pi-fraction angle and must be "
                f"converted to degrees before recovering {variable}."
            )
            return [f"angle3_compute {' '.join(quantity.points)}"]
        if quantity.kind == "area" and len(quantity.points) >= 3:
            if quantity.expr.coeffs.get(variable) != 1 or quantity.expr.const != 0:
                self._conversion_warnings.append(
                    f"proxy goal for Find({variable}): scompute triangle {' '.join(quantity.points[:3])} "
                    f"represents {quantity.source}; recover {variable} from the solved area expression."
                )
            return [f"scompute triangle {' '.join(quantity.points[:3])}"]
        return None

    def _text_variable_value_assumptions(
        self, record: dict[str, Any], points: set[str]
    ) -> list[str]:
        text = " ".join(
            str(record.get(key) or "")
            for key in ("problem_text", "compact_text", "annotat_text")
        )
        if not text:
            return []
        bindings: dict[str, str] = {}
        for match in re.finditer(r"\b([A-Za-z])\s*=\s*(-?(?:\d+(?:\.\d*)?|\.\d+))\b", text):
            var, raw_value = match.groups()
            value = parse_numeric_fraction(raw_value)
            if value is not None:
                bindings[var] = fraction_token(value)
        if not bindings:
            return []

        assumptions: list[str] = []
        for quantity in self._symbolic_quantities:
            vars_in_quantity = {
                name: coeff
                for name, coeff in quantity.expr.coeffs.items()
                if coeff != 0
            }
            if len(vars_in_quantity) != 1:
                continue
            variable, coeff = next(iter(vars_in_quantity.items()))
            if variable not in bindings or coeff == 0:
                continue
            bound = parse_numeric_fraction(bindings[variable])
            if bound is None:
                continue
            value = coeff * bound + quantity.expr.const
            token = fraction_token(value)
            if quantity.kind == "length" and len(quantity.points) == 2:
                a, b = quantity.points
                points.update((a, b))
                assumptions.append(f"lconst {a} {b} {token}")
            elif quantity.kind == "angle" and len(quantity.points) == 3:
                assumptions.append(f"angle3_const {' '.join(quantity.points)} {token}")
                points.update(quantity.points)
        return dedupe(assumptions)

    def _coords_line_perpendicular(
        self, line1: tuple[str, str], line2: tuple[str, str]
    ) -> bool:
        positions = self._record_point_positions
        if not all(p in positions for p in (*line1, *line2)):
            return False
        x1, y1 = positions[line1[0]]
        x2, y2 = positions[line1[1]]
        x3, y3 = positions[line2[0]]
        x4, y4 = positions[line2[1]]
        vx, vy = x2 - x1, y2 - y1
        wx, wy = x4 - x3, y4 - y3
        nv = (vx * vx + vy * vy) ** 0.5
        nw = (wx * wx + wy * wy) ** 0.5
        if nv <= 1e-6 or nw <= 1e-6:
            return False
        return abs(vx * wx + vy * wy) / (nv * nw) <= 0.04

    def _inferred_chord_distance_perpendiculars(self, points: set[str]) -> list[str]:
        assumptions: list[str] = []
        for center, members in self._circle_members.items():
            member_list = sorted(members, key=lambda p: (p.lower(), p))
            for a, b in itertools.combinations(member_list, 2):
                chord_line = canonical_line((a, b))
                for foot in sorted(self._points_known_on_line(chord_line), key=lambda p: (p.lower(), p)):
                    if foot in {center, a, b}:
                        continue
                    if not self._coords_line_perpendicular((center, foot), (a, b)):
                        continue
                    radial = canonical_line((center, foot))
                    if any(
                        (left == radial and self._line_matches(right, chord_line))
                        or (right == radial and self._line_matches(left, chord_line))
                        for left, right in self._perpendiculars
                    ):
                        continue
                    points.update((center, foot, a, b))
                    self._perpendiculars.append((radial, chord_line))
                    assumptions.append(f"perp {center} {foot} {a} {b}")
        return dedupe(assumptions)

    def _inferred_coordinate_perpendiculars(self, points: set[str]) -> list[str]:
        assumptions: list[str] = []
        for i, left in enumerate(self._record_line_instances):
            for right in self._record_line_instances[i + 1 :]:
                if not (set(left) & set(right)):
                    continue
                if not self._coords_line_perpendicular(left, right):
                    continue
                left_key = canonical_line(left)
                right_key = canonical_line(right)
                if any(
                    (known_left == left_key and known_right == right_key)
                    or (known_left == right_key and known_right == left_key)
                    for known_left, known_right in self._perpendiculars
                ):
                    continue
                points.update((*left, *right))
                self._perpendiculars.append((left_key, right_key))
                assumptions.append(f"perp {left[0]} {left[1]} {right[0]} {right[1]}")
        return dedupe(assumptions)

    def _symbolic_affine_assumptions(self) -> list[str]:
        assumptions: list[str] = []
        for kind in ("length", "angle", "area"):
            quantities = [q for q in self._symbolic_quantities if q.kind == kind]
            if len(quantities) < 2:
                continue
            variables = sorted(
                {
                    name
                    for quantity in quantities
                    for name, coeff in quantity.expr.coeffs.items()
                    if coeff != 0
                }
            )
            if not variables:
                continue
            matrix = sp.Matrix(
                [
                    [
                        sp.Rational(
                            quantity.expr.coeffs.get(variable, Fraction(0)).numerator,
                            quantity.expr.coeffs.get(variable, Fraction(0)).denominator,
                        )
                        for quantity in quantities
                    ]
                    for variable in variables
                ]
            )
            for basis in matrix.nullspace():
                coeffs = [Fraction(int(value.p), int(value.q)) for value in basis]
                nonzero = [(quantity, coeff) for quantity, coeff in zip(quantities, coeffs) if coeff]
                if len(nonzero) < 2:
                    continue
                const = -sum((coeff * quantity.expr.const for quantity, coeff in nonzero), Fraction(0))
                statement = self._format_affine_assumption(kind, nonzero, const)
                if statement:
                    assumptions.append(statement)
        return dedupe(assumptions)

    def _format_affine_assumption(
        self,
        kind: str,
        terms: list[tuple[SymbolicQuantity, Fraction]],
        const: Fraction,
    ) -> str | None:
        if kind == "length":
            tokens = ["length_affine"]
        elif kind == "angle":
            tokens = ["angle3_affine"]
        elif kind == "area":
            tokens = ["area3_affine"]
        else:
            return None
        for quantity, coeff in terms:
            tokens.extend((*quantity.points, fraction_token(coeff)))
        tokens.append(fraction_token(const))
        return " ".join(tokens)

    def _format_direct_affine_assumption(
        self,
        kind: str,
        terms: AffineTerms,
        const: Fraction,
    ) -> str | None:
        if kind == "length":
            tokens = ["length_affine"]
        elif kind == "angle":
            tokens = ["angle3_affine"]
        elif kind == "area":
            tokens = ["area3_affine"]
        else:
            return None
        for points, coeff in terms:
            tokens.extend((*points, fraction_token(coeff)))
        tokens.append(fraction_token(const))
        return " ".join(tokens)

    def _format_perimeter_affine_assumption(self, shape: str, pts: tuple[str, ...], value: str) -> str | None:
        numeric_value = normalize_value(value)
        if not numeric_value:
            return None
        parsed_value = parse_numeric_fraction(numeric_value)
        if parsed_value is None:
            return None
        if len(pts) < 2:
            return None
        tokens = ["length_affine"]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            tokens.extend((a, b, "1"))
        tokens.append(fraction_token(-parsed_value))
        return " ".join(tokens)

    def _convert_node(self, node: LFNode, points: set[str]) -> list[str] | None:
        name = node.name
        args = node.args

        if name in {"Point", "Line", "Angle", "Shape", "Arc", "Sector", "UseTheorem"}:
            return []
        regular_pts = regular_polygon_points(node)
        if regular_pts:
            points.update(regular_pts)
            out = [f"shape regular_polygon {' '.join(regular_pts)}"]
            circle = self._regular_polygon_visual_circle_assumption(regular_pts)
            if circle:
                out.append(circle)
            return out
        equilateral_pts = equilateral_polygon_points(node)
        if equilateral_pts:
            points.update(equilateral_pts)
            return side_congruence_statements(equilateral_pts)
        if name in POLYGON_NAMES:
            poly = polygon_points(node)
            if poly:
                shape, pts = poly
                points.update(pts)
                if shape in {
                    "quadrilateral",
                    "parallelogram",
                    "rectangle",
                    "square",
                    "rhombus",
                    "trapezoid",
                    "kite",
                    "polygon",
                }:
                    return [f"shape {shape} {' '.join(pts)}"]
                return []
            return None
        if name == "Circle":
            center = circle_center(node)
            if center:
                points.add(center)
            return []

        if name == "InscribedIn" and len(args) == 2:
            poly = polygon_points(args[0])
            center = circle_center(args[1])
            if poly and center:
                shape, pts = poly
                points.update((center, *pts))
                out: list[str] = []
                if regular_polygon_points(args[0]) or equilateral_polygon_points(args[0]):
                    out.append(f"shape regular_polygon {' '.join(pts)}")
                    out.extend(regular_center_angle_statements(center, pts))
                elif shape == "square" and len(pts) == 4:
                    out.append(f"shape {shape} {' '.join(pts)}")
                    out.extend(regular_center_angle_statements(center, pts))
                elif shape == "rectangle" and len(pts) == 4:
                    out.append(f"shape {shape} {' '.join(pts)}")
                elif shape == "rhombus" and len(pts) == 4:
                    out.append(f"shape rhombus {' '.join(pts)}")
                    out.append(f"shape square {' '.join(pts)}")
                    out.extend(regular_center_angle_statements(center, pts))
                elif shape in {"quadrilateral", "polygon"}:
                    out.append(f"shape {shape} {' '.join(pts)}")
                out.extend(circumcircle_statements(center, pts))
                self._circle_members.setdefault(center, set()).update(pts)
                return dedupe(out)
            return None

        if name == "CircumscribedTo" and len(args) == 2:
            poly = polygon_points(args[0])
            center = circle_center(args[1])
            if poly and center:
                shape, pts = poly
                points.update((center, *pts))
                if shape == "triangle" and len(pts) == 3:
                    return [self._incenter_statement_for(center, pts)]
                if regular_polygon_points(args[0]) or equilateral_polygon_points(args[0]):
                    return [f"shape regular_polygon {' '.join(pts)}"]
                if shape in {"square", "rhombus", "rectangle", "quadrilateral", "polygon"}:
                    return [f"shape {shape} {' '.join(pts)}"]
            return None

        if name == "PointLiesOnLine" and len(args) == 2:
            p = point_name(args[0])
            line = line_points(args[1])
            if p and line:
                if p in line:
                    return []
                points.update((p, *line))
                line = canonical_line(line)
                known_lines = self._point_on_lines.setdefault(p, [])
                if line not in known_lines:
                    known_lines.append(line)
                if len(known_lines) == 1:
                    self._created_construction = True
                    return []
                return [f"coll {p} {line[0]} {line[1]}"]
            return None

        if name == "PointLiesOnCircle" and len(args) == 2:
            p = point_name(args[0])
            center = circle_center(args[1])
            if p and center:
                points.update((p, center))
                self._circle_members.setdefault(center, set()).add(p)
                return []
            return None

        if name in {"Parallel", "Perpendicular", "Perpnedicular"} and len(args) == 2:
            l1 = line_points(args[0])
            l2 = line_points(args[1])
            if l1 and l2:
                points.update((*l1, *l2))
                pred = "para" if name == "Parallel" else "perp"
                if pred == "perp":
                    self._perpendiculars.append((canonical_line(l1), canonical_line(l2)))
                return [f"{pred} {l1[0]} {l1[1]} {l2[0]} {l2[1]}"]
            return None

        if name == "Tangent" and len(args) in {2, 3}:
            line = next((line_points(arg) for arg in args if line_points(arg)), None)
            center = next((circle_center(arg) for arg in args if circle_center(arg)), None)
            tangent_point = next((point_name(arg) for arg in args if point_name(arg)), None)
            if line and center:
                members = self._circle_members.get(center, set())
                on_line_points = self._points_known_on_line(line)
                on_line_members = sorted(on_line_points & members, key=lambda p: (p.lower(), p))
                if tangent_point is None and len(on_line_members) == 1:
                    tangent_point = on_line_members[0]
                if tangent_point and tangent_point in on_line_points:
                    candidates = [p for p in line if p != tangent_point and p != center]
                    other = candidates[0] if candidates else None
                    if other is None:
                        other = next(
                            (p for p in on_line_points if p not in {tangent_point, center}),
                            None,
                        )
                    if other is None:
                        return None
                    points.update((center, tangent_point, other))
                    return [f"tangent {center} {tangent_point} {other}"]
            return None

        if name == "Secant" and len(args) == 2:
            line = next((line_points(arg) for arg in args if line_points(arg)), None)
            center = next((circle_center(arg) for arg in args if circle_center(arg)), None)
            if line and center:
                members = self._circle_members.get(center, set())
                on_line_points = self._points_known_on_line(line)
                circle_points = sorted(on_line_points & members, key=lambda p: (p.lower(), p))
                external_points = [p for p in line if p not in members and p != center]
                if len(circle_points) >= 2 and external_points:
                    points.update((center, *line, *circle_points))
                    return [f"secant {center} {circle_points[0]} {circle_points[1]} {external_points[0]}"]
            return None

        if name == "Equals" and len(args) == 2:
            return self._convert_equals(args[0], args[1], points)

        if name == "IsCentroidOf" and len(args) == 2:
            center = point_name(args[0])
            tri = polygon_points(args[1])
            if center and tri and tri[0] == "triangle" and len(tri[1]) == 3:
                points.update((center, *tri[1]))
                statement = self._centroid_statement_for(center, tri[1])
                return [statement] if statement else [f"centroid {center} {' '.join(tri[1])}"]
            return None

        if name == "IsIncenterOf" and len(args) == 2:
            center = point_name(args[0])
            tri = polygon_points(args[1])
            if center and tri and tri[0] == "triangle" and len(tri[1]) == 3:
                points.update((center, *tri[1]))
                return [self._incenter_statement_for(center, tri[1])]
            return None

        if name == "IsMidsegmentOf" and len(args) == 2:
            line = line_points(args[0])
            tri = polygon_points(args[1])
            if line and tri and tri[0] == "triangle" and len(tri[1]) == 3:
                points.update((*line, *tri[1]))
                return [f"midsegment {line[0]} {line[1]} {' '.join(tri[1])}"]
            return None

        if name in {"Find", "Prove"} and args:
            target = args[0]
            if isinstance(target, LFNode) and target.name == "Equals" and len(target.args) == 2:
                return self._convert_equals(target.args[0], target.args[1], points, goal=True)
            return self._convert_goal(target, points)

        if name == "IsMidpointOf" and len(args) == 2:
            p = point_name(args[0])
            line = line_points(args[1])
            if p and line:
                points.update((p, *line))
                return [f"midp {p} {line[0]} {line[1]}"]
            return None

        if name == "IsDiameterOf" and len(args) == 2:
            line = line_points(args[0])
            center = circle_center(args[1])
            if line and center:
                points.update((*line, center))
                return [f"coll {line[0]} {center} {line[1]}", f"cong {center} {line[0]} {center} {line[1]}"]
            return None

        if name == "IsPerpendicularBisectorOf" and len(args) == 2:
            bisector = line_points(args[0])
            target = line_points(args[1])
            if bisector and target:
                shared = [p for p in bisector if p in target]
                out = [f"perp {bisector[0]} {bisector[1]} {target[0]} {target[1]}"]
                if shared:
                    out.append(f"midp {shared[0]} {target[0]} {target[1]}")
                points.update((*bisector, *target))
                return out
            return None

        if name == "BisectsAngle" and len(args) == 2:
            line = line_points(args[0])
            angle = angle_points(args[1])
            if line and angle:
                vertex = angle[1]
                other = line[0] if line[1] == vertex else line[1] if line[0] == vertex else None
                if other:
                    points.update((*line, *angle))
                    return [
                        f"angle_bisector {other} {angle[0]} {vertex} {angle[2]}",
                        f"angle3_eq {angle[0]} {vertex} {other} {other} {vertex} {angle[2]}",
                    ]
            return None

        if name == "IntersectAt" and len(args) == 3:
            l1 = line_points(args[0])
            l2 = line_points(args[1])
            p = point_name(args[2])
            if l1 and l2 and p:
                points.update((*l1, *l2, p))
                return [f"coll {p} {l1[0]} {l1[1]}", f"coll {p} {l2[0]} {l2[1]}"]
            return None

        if name in {"Similar", "Congruent"} and len(args) == 2:
            p1 = polygon_points(args[0])
            p2 = polygon_points(args[1])
            if p1 and p2 and p1[0] == "triangle" and p2[0] == "triangle":
                pred = "simtri" if name == "Similar" else "contri"
                points.update((*p1[1], *p2[1]))
                return [f"{pred} {' '.join(p1[1])} {' '.join(p2[1])}"]
            if name == "Similar" and p1 and p2 and len(p1[1]) == len(p2[1]) and len(p1[1]) >= 4:
                points.update((*p1[1], *p2[1]))
                return similar_polygon_statements(p1[1], p2[1])
            return None

        if name == "RightAngle" and len(args) == 1:
            angle = angle_points(args[0])
            if angle:
                points.update(angle)
                return [f"angle3_const {angle[0]} {angle[1]} {angle[2]} 1/2"]
            return None

        return None

    def _convert_equals(
        self, left: LFValue, right: LFValue, points: set[str], *, goal: bool = False
    ) -> list[str] | None:
        l_len = length_line(left)
        r_len = length_line(right)
        l_ang = measure_angle(left)
        r_ang = measure_angle(right)
        l_ang_vertex = measure_angle_vertex(left)
        r_ang_vertex = measure_angle_vertex(right)
        l_ang_label = measure_angle_label(left)
        r_ang_label = measure_angle_label(right)
        l_arc_measure = measure_arc(left)
        r_arc_measure = measure_arc(right)
        l_arc_length = length_arc(left)
        r_arc_length = length_arc(right)
        l_area = area_shape(left)
        r_area = area_shape(right)
        l_perimeter = perimeter_shape(left)
        r_perimeter = perimeter_shape(right)
        l_val = normalize_value(left)
        r_val = normalize_value(right)
        l_radius = radius_center(left)
        r_radius = radius_center(right)
        l_diameter = diameter_center(left)
        r_diameter = diameter_center(right)
        l_circle_metric = circle_radius_metric(left)
        r_circle_metric = circle_radius_metric(right)
        l_circumference = circumference_center(left)
        r_circumference = circumference_center(right)
        l_ratio = ratio_line_pair(left)
        r_ratio = ratio_line_pair(right)
        l_angle_ratio = ratio_angle_pair(left)
        r_angle_ratio = ratio_angle_pair(right)

        if l_radius and r_val:
            points.add(l_radius)
            self._circle_radii[l_radius] = r_val
            return [f"radius_const {l_radius} {r_val}"]
        if r_radius and l_val:
            points.add(r_radius)
            self._circle_radii[r_radius] = l_val
            return [f"radius_const {r_radius} {l_val}"]
        if l_diameter and r_val:
            radius_value = half_value_token(r_val)
            if radius_value:
                points.add(l_diameter)
                self._circle_radii[l_diameter] = radius_value
                return [f"radius_const {l_diameter} {radius_value}"]
        if r_diameter and l_val:
            radius_value = half_value_token(l_val)
            if radius_value:
                points.add(r_diameter)
                self._circle_radii[r_diameter] = radius_value
                return [f"radius_const {r_diameter} {radius_value}"]
        if l_circle_metric and r_circle_metric:
            l_center, l_scale = l_circle_metric
            r_center, r_scale = r_circle_metric
            if l_center in self._circle_radii and r_scale:
                known = parse_numeric_fraction(self._circle_radii[l_center])
                if known is not None:
                    inferred = known * l_scale / r_scale
                    points.add(r_center)
                    token = fraction_token(inferred)
                    self._circle_radii[r_center] = token
                    return [f"radius_const {r_center} {token}"]
            if r_center in self._circle_radii and l_scale:
                known = parse_numeric_fraction(self._circle_radii[r_center])
                if known is not None:
                    inferred = known * r_scale / l_scale
                    points.add(l_center)
                    token = fraction_token(inferred)
                    self._circle_radii[l_center] = token
                    return [f"radius_const {l_center} {token}"]
        if l_circumference and r_val:
            points.add(l_circumference)
            return [f"circumference_const {l_circumference} {r_val}"]
        if r_circumference and l_val:
            points.add(r_circumference)
            return [f"circumference_const {r_circumference} {l_val}"]

        if l_ratio and r_ratio:
            (a, b), (c, d) = l_ratio
            (e, f), (g, h) = r_ratio
            points.update((a, b, c, d, e, f, g, h))
            return [f"eqratio {a} {b} {c} {d} {e} {f} {g} {h}"]
        if l_ratio and r_val and parse_numeric_fraction(r_val) is not None:
            (a, b), (c, d) = l_ratio
            points.update((a, b, c, d))
            return [f"rconst {a} {b} {c} {d} {r_val}"]
        if r_ratio and l_val and parse_numeric_fraction(l_val) is not None:
            (a, b), (c, d) = r_ratio
            points.update((a, b, c, d))
            return [f"rconst {a} {b} {c} {d} {l_val}"]
        if l_angle_ratio and r_val and parse_numeric_fraction(r_val) is not None:
            left_angle, right_angle = l_angle_ratio
            coeff = fraction_token(-parse_numeric_fraction(r_val))  # type: ignore[arg-type]
            points.update((*left_angle, *right_angle))
            return [
                "angle3_affine "
                f"{' '.join(left_angle)} 1 {' '.join(right_angle)} {coeff} 0"
            ]
        if r_angle_ratio and l_val and parse_numeric_fraction(l_val) is not None:
            left_angle, right_angle = r_angle_ratio
            coeff = fraction_token(-parse_numeric_fraction(l_val))  # type: ignore[arg-type]
            points.update((*left_angle, *right_angle))
            return [
                "angle3_affine "
                f"{' '.join(left_angle)} 1 {' '.join(right_angle)} {coeff} 0"
            ]

        if l_len and r_len:
            points.update((*l_len, *r_len))
            self._record_midpoint_from_congruent_segments(l_len, r_len)
            return [f"cong {l_len[0]} {l_len[1]} {r_len[0]} {r_len[1]}"]
        if l_len and r_val:
            points.update(l_len)
            if self._add_symbolic_quantity(
                kind="length",
                points=l_len,
                value=r_val,
                source=f"Equals(LengthOf(Line({l_len[0]},{l_len[1]})),{r_val})",
            ):
                return []
            return [f"lconst {l_len[0]} {l_len[1]} {r_val}"]
        if r_len and l_val:
            points.update(r_len)
            if self._add_symbolic_quantity(
                kind="length",
                points=r_len,
                value=l_val,
                source=f"Equals({l_val},LengthOf(Line({r_len[0]},{r_len[1]})))",
            ):
                return []
            return [f"lconst {r_len[0]} {r_len[1]} {l_val}"]

        if l_ang and r_ang:
            points.update((*l_ang, *r_ang))
            return [f"angle3_eq {' '.join(l_ang)} {' '.join(r_ang)}"]
        if l_ang and r_ang_label:
            self._angle_aliases[r_ang_label] = l_ang
            points.update(l_ang)
            return []
        if r_ang and l_ang_label:
            self._angle_aliases[l_ang_label] = r_ang
            points.update(r_ang)
            return []
        if l_ang_label and r_ang_label and l_ang_label in self._angle_aliases and r_ang_label in self._angle_aliases:
            l_alias = self._angle_aliases[l_ang_label]
            r_alias = self._angle_aliases[r_ang_label]
            points.update((*l_alias, *r_alias))
            return [f"angle3_eq {' '.join(l_alias)} {' '.join(r_alias)}"]
        if l_ang and r_val:
            frac = degrees_to_pi_fraction(r_val)
            if frac:
                points.update(l_ang)
                return [f"angle3_const {' '.join(l_ang)} {frac}"]
            if self._add_symbolic_quantity(
                kind="angle",
                points=l_ang,
                value=r_val,
                source=f"Equals(MeasureOf(Angle({','.join(l_ang)})),{r_val})",
                angle_degrees=True,
            ):
                points.update(l_ang)
                return []
        if r_ang and l_val:
            frac = degrees_to_pi_fraction(l_val)
            if frac:
                points.update(r_ang)
                return [f"angle3_const {' '.join(r_ang)} {frac}"]
            if self._add_symbolic_quantity(
                kind="angle",
                points=r_ang,
                value=l_val,
                source=f"Equals({l_val},MeasureOf(Angle({','.join(r_ang)})))",
                angle_degrees=True,
            ):
                points.update(r_ang)
                return []
        if l_ang_vertex and r_val:
            frac = degrees_to_pi_fraction(r_val)
            if frac:
                points.add(l_ang_vertex)
                return [f"angle3_const {l_ang_vertex} {frac}"]
        if r_ang_vertex and l_val:
            frac = degrees_to_pi_fraction(l_val)
            if frac:
                points.add(r_ang_vertex)
                return [f"angle3_const {r_ang_vertex} {frac}"]
        if l_ang_label and r_val and l_ang_label in self._angle_aliases:
            frac = degrees_to_pi_fraction(r_val)
            if frac:
                alias = self._angle_aliases[l_ang_label]
                points.update(alias)
                return [f"angle3_const {' '.join(alias)} {frac}"]
        if r_ang_label and l_val and r_ang_label in self._angle_aliases:
            frac = degrees_to_pi_fraction(l_val)
            if frac:
                alias = self._angle_aliases[r_ang_label]
                points.update(alias)
                return [f"angle3_const {' '.join(alias)} {frac}"]

        if l_arc_measure and r_val:
            center = self._circle_center_for_arc(*l_arc_measure)
            frac = degrees_to_pi_fraction(r_val)
            if center and frac:
                points.update((*l_arc_measure, center))
                return [f"arc_measure_const {center} {' '.join(l_arc_measure)} {frac}"]
        if r_arc_measure and l_val:
            center = self._circle_center_for_arc(*r_arc_measure)
            frac = degrees_to_pi_fraction(l_val)
            if center and frac:
                points.update((*r_arc_measure, center))
                return [f"arc_measure_const {center} {' '.join(r_arc_measure)} {frac}"]

        if l_arc_length and r_val:
            center = self._circle_center_for_arc(*l_arc_length)
            if center:
                points.update((*l_arc_length, center))
                return [f"arc_length_const {center} {' '.join(l_arc_length)} {r_val}"]
        if r_arc_length and l_val:
            center = self._circle_center_for_arc(*r_arc_length)
            if center:
                points.update((*r_arc_length, center))
                return [f"arc_length_const {center} {' '.join(r_arc_length)} {l_val}"]

        if l_area and r_val:
            shape, pts = l_area
            points.update(pts)
            if shape in {
                "quadrilateral",
                "parallelogram",
                "rectangle",
                "square",
                "rhombus",
                "trapezoid",
                "kite",
                "polygon",
                "regular_polygon",
            }:
                self._inferred_assumptions.append(f"shape {shape} {' '.join(pts)}")
                if shape == "regular_polygon":
                    circle = self._regular_polygon_visual_circle_assumption(pts)
                    if circle:
                        self._inferred_assumptions.append(circle)
            if shape == "triangle" and self._add_symbolic_quantity(
                kind="area",
                points=pts,
                value=r_val,
                source=f"Equals(AreaOf({shape}),{r_val})",
            ):
                return []
            return [f"sconst {shape} {' '.join(pts)} {r_val}"]
        if r_area and l_val:
            shape, pts = r_area
            points.update(pts)
            if shape in {
                "quadrilateral",
                "parallelogram",
                "rectangle",
                "square",
                "rhombus",
                "trapezoid",
                "kite",
                "polygon",
                "regular_polygon",
            }:
                self._inferred_assumptions.append(f"shape {shape} {' '.join(pts)}")
            if shape == "triangle" and self._add_symbolic_quantity(
                kind="area",
                points=pts,
                value=l_val,
                source=f"Equals({l_val},AreaOf({shape}))",
            ):
                return []
            return [f"sconst {shape} {' '.join(pts)} {l_val}"]

        if l_perimeter and r_val:
            shape, pts = l_perimeter
            points.update(pts)
            return [f"pconst {shape} {' '.join(pts)} {r_val}"]
        if r_perimeter and l_val:
            shape, pts = r_perimeter
            points.update(pts)
            return [f"pconst {shape} {' '.join(pts)} {l_val}"]

        affine_relation = metric_affine_relation(left, right)
        if affine_relation:
            kind, terms, const = affine_relation
            for term_points, _ in terms:
                points.update(term_points)
            statement = self._format_direct_affine_assumption(kind, terms, const)
            if statement:
                return [statement]

        return None

    def _convert_goal(self, target: LFValue, points: set[str]) -> list[str] | None:
        if isinstance(target, str):
            variable = normalize_value(target)
            if variable and re.fullmatch(r"[A-Za-z]", variable):
                return self._symbolic_goal_for_variable(variable)
            return None
        trig = trig_goal(target)
        if trig:
            pred, angle = trig
            if isinstance(angle, tuple):
                points.update(angle)
                return [f"{pred} {' '.join(angle)}"]
            if angle.startswith("label:"):
                label = angle.split(":", 1)[1]
                if label in self._angle_aliases:
                    alias = self._angle_aliases[label]
                    points.update(alias)
                    return [f"{pred} {' '.join(alias)}"]
                return None
            points.add(angle)
            return [f"{pred} {angle}"]
        ratio = ratio_line_pair(target)
        if ratio:
            (a, b), (c, d) = ratio
            points.update((a, b, c, d))
            return [f"rcompute {a} {b} {c} {d}"]
        area_affine = parse_area_affine_expr(target)
        if area_affine:
            terms, const = area_affine
            if len(terms) > 1 or const:
                for shape, pts, _ in terms:
                    points.update(pts)
                    if shape in {
                        "quadrilateral",
                        "parallelogram",
                        "rectangle",
                        "square",
                        "rhombus",
                        "trapezoid",
                        "kite",
                        "polygon",
                        "regular_polygon",
                    }:
                        self._inferred_assumptions.append(f"shape {shape} {' '.join(pts)}")
                statement = format_scompute_affine_goal(terms, const)
                if statement:
                    return [statement]
        if target.name == "LengthOf" and len(target.args) == 1:
            line = line_points(target.args[0]) or side_line(target.args[0])
            if line:
                points.update(line)
                return [f"lcompute {line[0]} {line[1]}"]
            arc = arc_points(target.args[0])
            if arc:
                center = self._circle_center_for_arc(*arc)
                if center:
                    points.update((*arc, center))
                    return [f"arc_length_compute {center} {' '.join(arc)}"]
        if target.name == "MeasureOf" and len(target.args) == 1:
            angle = angle_points(target.args[0])
            if angle:
                points.update(angle)
                return [f"angle3_compute {' '.join(angle)}"]
            vertex = angle_vertex(target.args[0])
            if vertex:
                points.add(vertex)
                return [f"angle3_compute {vertex}"]
            label = angle_label(target.args[0])
            if label and label in self._angle_aliases:
                alias = self._angle_aliases[label]
                points.update(alias)
                return [f"angle3_compute {' '.join(alias)}"]
            arc = arc_points(target.args[0])
            if arc:
                center = self._circle_center_for_arc(*arc)
                if center:
                    points.update((*arc, center))
                    return [f"arc_measure_compute {center} {' '.join(arc)}"]
        if target.name == "AreaOf" and len(target.args) == 1:
            area = area_shape(target)
            if area:
                shape, pts = area
                points.update(pts)
                if shape in {
                    "quadrilateral",
                    "parallelogram",
                    "rectangle",
                    "square",
                    "rhombus",
                    "trapezoid",
                    "kite",
                    "polygon",
                    "regular_polygon",
                }:
                    self._inferred_assumptions.append(f"shape {shape} {' '.join(pts)}")
                    if shape == "regular_polygon":
                        circle = self._regular_polygon_visual_circle_assumption(pts)
                        if circle:
                            self._inferred_assumptions.append(circle)
                return [f"scompute {shape} {' '.join(pts)}"]
        if target.name == "PerimeterOf" and len(target.args) == 1:
            perimeter = perimeter_shape(target)
            if perimeter:
                shape, pts = perimeter
                points.update(pts)
                if shape in {
                    "quadrilateral",
                    "parallelogram",
                    "rectangle",
                    "square",
                    "rhombus",
                    "trapezoid",
                    "kite",
                    "polygon",
                    "regular_polygon",
                }:
                    self._inferred_assumptions.append(f"shape {shape} {' '.join(pts)}")
                    if shape == "regular_polygon":
                        circle = self._regular_polygon_visual_circle_assumption(pts)
                        if circle:
                            self._inferred_assumptions.append(circle)
                return [f"pcompute {shape} {' '.join(pts)}"]
        if target.name == "RadiusOf" and len(target.args) == 1:
            center = circle_center(target.args[0])
            if center:
                points.add(center)
                return [f"radius_compute {center}"]
        if target.name == "CircumferenceOf" and len(target.args) == 1:
            center = circle_center(target.args[0])
            if center:
                points.add(center)
                return [f"circumference_compute {center}"]
        return None

    def _is_shape_duplicate(self, assumption: str) -> bool:
        return assumption.split(" ", 1)[0] in {
            "triangle",
            "quadrangle",
            "quadrilateral",
            "parallelogram",
            "rectangle",
            "rhombus",
            "trapezoid",
            "kite",
            "square",
            "pentagon",
            "polygon",
            "regular_polygon",
        }

    def _merged_visible_line_groups(self) -> list[set[str]]:
        groups: list[set[str]] = []

        def add_group(points: Iterable[str]) -> None:
            group = {p for p in points if point_name(p)}
            if len(group) >= 2:
                groups.append(group)

        for a, b in self._record_line_instances:
            add_group((a, b))
        for point, lines in self._point_on_lines.items():
            for a, b in lines:
                add_group((point, a, b))

        changed = True
        while changed:
            changed = False
            merged: list[set[str]] = []
            for group in groups:
                for existing in merged:
                    if len(group & existing) >= 2:
                        existing.update(group)
                        changed = True
                        break
                else:
                    merged.append(set(group))
            groups = merged
        return groups

    def _point_has_secant_line(
        self, point: str, groups: list[set[str]], members: set[str]
    ) -> bool:
        for group in groups:
            if point in group and len(group & members) >= 2:
                return True
        return False

    def _infer_tangent_for_line(
        self,
        center: str,
        tangent_point: str,
        line_point: str,
        groups: list[set[str]],
        members: set[str],
        positions: dict[str, Any] | None,
    ) -> bool:
        if self._point_has_secant_line(line_point, groups, members):
            return True
        if self._point_has_secant_line(tangent_point, groups, members):
            return True
        if isinstance(positions, dict):
            try:
                ox, oy = positions[center]
                tx, ty = positions[tangent_point]
                px, py = positions[line_point]
                radius = (ox - tx, oy - ty)
                tangent = (px - tx, py - ty)
                denom = (
                    (radius[0] ** 2 + radius[1] ** 2)
                    * (tangent[0] ** 2 + tangent[1] ** 2)
                ) ** 0.5
                if denom:
                    return abs(radius[0] * tangent[0] + radius[1] * tangent[1]) / denom < 0.08
            except Exception:
                return False
        return False

    def _inferred_circle_line_assumptions(self, record: dict[str, Any]) -> list[str]:
        groups = self._merged_visible_line_groups()
        positions = record.get("point_positions")
        assumptions: list[str] = []
        for center, members in sorted(self._circle_members.items()):
            if len(members) < 2:
                continue
            for group in groups:
                circle_points = sorted(group & members)
                external_points = sorted(group - members - {center})
                if len(circle_points) >= 2:
                    a, b = circle_points[:2]
                    for p in external_points:
                        assumptions.append(f"secant {center} {a} {b} {p}")
                elif len(circle_points) == 1:
                    tangent_point = circle_points[0]
                    for p in external_points:
                        if self._infer_tangent_for_line(
                            center, tangent_point, p, groups, members, positions
                        ):
                            assumptions.append(f"tangent {center} {tangent_point} {p}")
        return dedupe(assumptions)

    def _circle_assumptions(self) -> list[str]:
        assumptions: list[str] = []
        centers = sorted(set(self._circle_members) | set(self._circle_radii))
        for center in centers:
            pts = sorted(self._circle_members.get(center, set()))
            if len(pts) >= 2:
                assumptions.append(f"circle {center} {' '.join(pts)}")
            radius = self._circle_radii.get(center)
            if radius:
                assumptions.append(f"radius_const {center} {radius}")
        return assumptions


def length_line(value: LFValue) -> tuple[str, str] | None:
    if isinstance(value, LFNode) and value.name == "LengthOf" and len(value.args) == 1:
        return line_points(value.args[0]) or side_line(value.args[0])
    return side_line(value)


def measure_angle(value: LFValue) -> tuple[str, str, str] | None:
    if isinstance(value, LFNode) and value.name == "MeasureOf" and len(value.args) == 1:
        return angle_points(value.args[0])
    return None


def measure_angle_vertex(value: LFValue) -> str | None:
    if isinstance(value, LFNode) and value.name == "MeasureOf" and len(value.args) == 1:
        return angle_vertex(value.args[0])
    return None


def measure_angle_label(value: LFValue) -> str | None:
    if isinstance(value, LFNode) and value.name == "MeasureOf" and len(value.args) == 1:
        return angle_label(value.args[0])
    return None


def measure_arc(value: LFValue) -> tuple[str, ...] | None:
    if isinstance(value, LFNode) and value.name == "MeasureOf" and len(value.args) == 1:
        return arc_points(value.args[0])
    return None


def length_arc(value: LFValue) -> tuple[str, ...] | None:
    if isinstance(value, LFNode) and value.name == "LengthOf" and len(value.args) == 1:
        return arc_points(value.args[0])
    return None


def area_shape(value: LFValue) -> tuple[str, tuple[str, ...]] | None:
    node = value
    if isinstance(node, LFNode) and node.name == "AreaOf" and len(node.args) == 1:
        node = node.args[0]
    regular_pts = regular_polygon_points(node)
    if regular_pts:
        return "regular_polygon", regular_pts
    if isinstance(node, LFNode) and node.name == "Sector" and len(node.args) == 3:
        pts = tuple(point_name(arg) for arg in node.args)
        if all(pts) and len(set(pts)) == 3:
            return "sector", pts  # type: ignore[return-value]
    poly = polygon_points(node)
    if poly:
        return poly
    if isinstance(node, LFNode) and node.name == "Circle":
        center = circle_center(node)
        if center:
            return "circle", (center,)
    return None


def perimeter_shape(value: LFValue) -> tuple[str, tuple[str, ...]] | None:
    if isinstance(value, LFNode) and value.name == "PerimeterOf" and len(value.args) == 1:
        regular_pts = regular_polygon_points(value.args[0])
        if regular_pts:
            return "regular_polygon", regular_pts
        return polygon_points(value.args[0])
    return None


def extract_points_from_tokens(sentences: Iterable[str]) -> set[str]:
    points: set[str] = set()
    for sentence in sentences:
        for tok in sentence.split()[1:]:
            if point_name(tok):
                points.add(tok)
    return points


def fmt_number(value: Any) -> str:
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)


def normalize_point_positions(record: dict[str, Any]) -> dict[str, list[float]]:
    positions = record.get("point_positions")
    if not isinstance(positions, dict):
        return {}
    parsed: dict[str, tuple[float, float]] = {}
    for raw_name, pos in positions.items():
        name = point_name(str(raw_name))
        if not name or not isinstance(pos, (list, tuple)) or len(pos) < 2:
            continue
        try:
            parsed[name] = (float(pos[0]), float(pos[1]))
        except (TypeError, ValueError):
            continue
    if not parsed:
        return {}

    xs = [xy[0] for xy in parsed.values()]
    ys = [xy[1] for xy in parsed.values()]
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    scale = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    return {
        name: [
            round((x - cx) / scale, 8),
            round((cy - y) / scale, 8),
        ]
        for name, (x, y) in sorted(parsed.items())
    }


def iter_records(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    if path.is_dir():
        for child in sorted(path.iterdir()):
            if child.suffix.lower() in {".json", ".jsonl"}:
                yield from iter_records(child)
        return
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            names = sorted(
                name
                for name in archive.namelist()
                if name.lower().endswith((".json", ".jsonl"))
            )
            for name in names:
                if name.lower().endswith(".jsonl"):
                    for idx, raw in enumerate(archive.read(name).decode("utf-8").splitlines()):
                        if not raw.strip():
                            continue
                        record = json.loads(raw)
                        yield record_id(record, idx), record
                else:
                    data = json.loads(archive.read(name).decode("utf-8"))
                    yield from iter_json_records(data)
        return
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                record = json.loads(line)
                yield record_id(record, idx), record
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    yield from iter_json_records(data)


def iter_json_records(data: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    if isinstance(data, dict):
        for key, record in data.items():
            if isinstance(record, dict):
                yield record_id(record, key), record
    elif isinstance(data, list):
        for idx, record in enumerate(data):
            if isinstance(record, dict):
                yield record_id(record, idx), record
    else:
        raise ValueError(f"Unsupported JSON root: {type(data).__name__}")


def record_id(record: dict[str, Any], fallback: Any) -> str:
    return str(
        record.get("problem_id")
        or record.get("question_id")
        or record.get("data_id")
        or fallback
    )


def convert_file(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    prefer_annotated: bool,
    include_coordinates: bool,
    prior_json_path: Path | None = None,
) -> None:
    converter = NewclidConverter(
        prefer_annotated=prefer_annotated, include_coordinates=include_coordinates
    )
    report = ConvertReport()
    blocks: list[str] = []
    priors: dict[str, dict[str, list[float]]] = {}
    for problem_id, record in iter_records(input_path):
        block = converter.convert_record(problem_id, record, report)
        if block:
            blocks.append(block)
            if prior_json_path is not None:
                normalized_positions = normalize_point_positions(record)
                if normalized_positions:
                    priors[problem_id] = {
                        "normalized_point_positions": normalized_positions
                    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report.to_jsonable(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if prior_json_path is not None:
        prior_json_path.parent.mkdir(parents=True, exist_ok=True)
        prior_json_path.write_text(
            json.dumps(priors, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Geometry3K / PGPS9K annotated JSON to Newclid .txt problems."
    )
    parser.add_argument("--input", required=True, type=Path, help="Dataset JSON, JSONL, or directory.")
    parser.add_argument("--output", required=True, type=Path, help="Newclid problems .txt output.")
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="JSON conversion report. Defaults to OUTPUT.with_suffix('.report.json').",
    )
    parser.add_argument(
        "--no-prefer-annotated",
        action="store_true",
        help="Use diagram_logic_forms + text_logic_forms even when logic_forms_annotated exists.",
    )
    parser.add_argument(
        "--include-coordinates",
        action="store_true",
        help=(
            "Emit point_positions as fixed Newclid coordinates. Disabled by default "
            "because dataset pixel coordinates usually do not match numeric lengths."
        ),
    )
    parser.add_argument(
        "--prior-json",
        type=Path,
        default=None,
        help=(
            "Write normalized point_positions as metric prior JSON for "
            "--metric-prior-json. This keeps the problem DSL free of hard pixel coordinates."
        ),
    )
    args = parser.parse_args()
    report = args.report or args.output.with_suffix(".report.json")
    convert_file(
        args.input,
        args.output,
        report,
        not args.no_prefer_annotated,
        args.include_coordinates,
        args.prior_json,
    )


if __name__ == "__main__":
    main()
