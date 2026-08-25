"""Stable mappings between discovery symbols and executable compute goals."""

from __future__ import annotations

from typing import Any

from newclid.data_generation.compute_types import ComputeDomain, ComputeGoalSpec


def symbol_name(symbol: Any) -> str:
    return getattr(symbol, "name", None) or str(symbol)


def domain_for_symbol(symbol: Any) -> ComputeDomain | None:
    prefix = symbol_name(symbol).split("__", 1)[0]
    return {
        "LEN": "length",
        "ANGLE3": "angle3",
        "ANG3": "angle3",
        "SIN": "trig",
        "COS": "trig",
        "TAN": "trig",
        "AREA": "area",
        "AREA3": "area",
        "PERIM": "perimeter",
        "RADIUS": "radius",
        "CIRC": "radius",
        "ARCMEASURE": "arc",
        "ARCLEN": "arc",
    }.get(prefix)


def goal_for_symbol(symbol: Any) -> ComputeGoalSpec | None:
    parts = symbol_name(symbol).split("__")
    prefix = parts[0]
    args = parts[1:]
    goal: str | None = None
    if prefix == "LEN" and len(args) == 2:
        goal = f"lcompute {args[0]} {args[1]}"
    elif prefix in {"ANGLE3", "ANG3"} and len(args) == 3:
        goal = f"angle3_compute {args[0]} {args[1]} {args[2]}"
    elif prefix in {"SIN", "COS", "TAN"} and len(args) == 3:
        goal = f"{prefix.lower()}_compute {args[0]} {args[1]} {args[2]}"
    elif prefix == "AREA" and len(args) >= 2:
        goal = f"scompute {' '.join(args)}"
    elif prefix == "AREA3" and len(args) == 3:
        goal = f"scompute triangle {' '.join(args)}"
    elif prefix == "PERIM" and len(args) >= 2:
        goal = f"pcompute {' '.join(args)}"
    elif prefix == "RADIUS" and len(args) == 1:
        goal = f"radius_compute {args[0]}"
    elif prefix == "CIRC" and len(args) == 1:
        goal = f"circumference_compute {args[0]}"
    elif prefix == "ARCMEASURE" and len(args) >= 3:
        goal = f"arc_measure_compute {' '.join(args)}"
    elif prefix == "ARCLEN" and len(args) >= 3:
        goal = f"arc_length_compute {' '.join(args)}"
    if goal is None:
        return None
    try:
        return ComputeGoalSpec.from_text(goal)
    except ValueError:
        return None
