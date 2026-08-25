from __future__ import annotations

from typing import Any

from newclid.predicates.predicate import Predicate

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def point_name(p: Any) -> str:
    return p if isinstance(p, str) else p.name


def ordered_seg_key(a: Any, b: Any) -> tuple[str, str]:
    return tuple(
        sorted((point_name(a), point_name(b)), key=Predicate.custom_key)
    )


def _canonical_angle_names(a: Any, b: Any, c: Any) -> tuple[str, str, str]:
    left = point_name(a)
    vertex = point_name(b)
    right = point_name(c)
    if Predicate.compare(left, right) <= 0:
        return (left, vertex, right)
    return (right, vertex, left)


def length_symbol(a: Any, b: Any):
    if sp is None:
        raise RuntimeError("sympy is required for formula symbols")
    x, y = ordered_seg_key(a, b)
    return sp.Symbol(f"LEN__{x}__{y}", real=True)


def trig_symbol(kind: str, a: Any, b: Any, c: Any):
    if sp is None:
        raise RuntimeError("sympy is required for formula symbols")
    x, y, z = _canonical_angle_names(a, b, c)
    prefix = {
        "cos": "COS",
        "sin": "SIN",
        "tan": "TAN",
    }[kind]
    return sp.Symbol(f"{prefix}__{x}__{y}__{z}", real=True)


def angle3_symbol(a: Any, b: Any, c: Any):
    if sp is None:
        raise RuntimeError("sympy is required for formula symbols")
    x, y, z = _canonical_angle_names(a, b, c)
    return sp.Symbol(f"ANGLE3__{x}__{y}__{z}", real=True)


def _ordered_shape_point_names(shape: str, points: tuple[Any, ...]) -> tuple[str, ...]:
    names = tuple(point_name(p) for p in points)
    if shape == "triangle" and len(names) == 3 and len(set(names)) == 3:
        return tuple(sorted(names, key=Predicate.custom_key))
    return names


def area_symbol(shape_or_a: Any, *points: Any):
    if sp is None:
        raise RuntimeError("sympy is required for formula symbols")
    if isinstance(shape_or_a, str):
        shape = shape_or_a
        shape_points = points
    else:
        shape = "triangle"
        shape_points = (shape_or_a,) + points
    ordered = _ordered_shape_point_names(shape, shape_points)
    suffix = "__".join((shape, *ordered))
    return sp.Symbol(f"AREA__{suffix}", real=True)


def perimeter_symbol(shape: str, *points: Any):
    if sp is None:
        raise RuntimeError("sympy is required for formula symbols")
    ordered = tuple(point_name(p) for p in points)
    suffix = "__".join((shape, *ordered))
    return sp.Symbol(f"PERIM__{suffix}", real=True)


def radius_symbol(o: Any):
    if sp is None:
        raise RuntimeError("sympy is required for formula symbols")
    return sp.Symbol(f"RADIUS__{point_name(o)}", real=True)


def circumference_symbol(o: Any):
    if sp is None:
        raise RuntimeError("sympy is required for formula symbols")
    return sp.Symbol(f"CIRC__{point_name(o)}", real=True)


def arc_measure_symbol(o: Any, *arc_points: Any):
    if sp is None:
        raise RuntimeError("sympy is required for formula symbols")
    ordered = (point_name(o),) + tuple(point_name(p) for p in arc_points)
    return sp.Symbol(f"ARCMEASURE__{'__'.join(ordered)}", real=True)


def arc_length_symbol(o: Any, *arc_points: Any):
    if sp is None:
        raise RuntimeError("sympy is required for formula symbols")
    ordered = (point_name(o),) + tuple(point_name(p) for p in arc_points)
    return sp.Symbol(f"ARCLEN__{'__'.join(ordered)}", real=True)
