"""Visible-segment implications of explicit geometric predicates.

The dependency graph keeps a small set of line segments as visual/topology
hints.  Those hints are deliberately derived from *explicit* DSL premises,
not from DDAR-derived statements.  This module contains the predicate-to-edge
mapping in one place so that the parser-facing and statement-facing code use
the same geometry semantics.

The functions are generic over the point representation: callers may pass
point names (the precompiler/script path) or :class:`Point` objects (the
dependency-graph path).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import TypeVar


T = TypeVar("T")


# These are the predicates for which an explicit premise names one or more
# concrete line segments.  The set is documentation as well as a cheap guard
# for callers that want to report which predicates are bridgeable.
EXPLICIT_VISIBLE_SEGMENT_PREDICATES = frozenset(
    {
        "coll",
        "midp",
        "midpoint",
        "cong",
        "para",
        "perp",
        "eqangle",
        "eqratio",
        "eqratio3",
        "angle3_value",
        "angle3_eq",
        "angle3_supp",
        "angle_bisector",
        "between",
        "same_ray",
        "opp_ray",
        "shape",
        "simtri",
        "simtrir",
        "similar",
        "contri",
        "contrir",
        "congruent",
    }
)


# ``coll``/``midp`` are the legacy precompile-time repair subset.  Keeping
# this separate is intentional: the full bridge must not be fed to metric
# precompilation, because the resulting visual hints are not metric
# constraints and should not alter coordinate optimization.
PRECOMPILE_VISIBLE_SEGMENT_PREDICATES = frozenset(
    {"coll", "midp", "midpoint"}
)


def _pairs(points: Sequence[T]) -> tuple[tuple[T, T], ...]:
    """Return consecutive pairs from a flattened segment list."""

    if len(points) < 2 or len(points) % 2:
        return ()
    return tuple((points[i], points[i + 1]) for i in range(0, len(points), 2))


def _grouped_line_pairs(
    points: Sequence[T], group_size: int
) -> tuple[tuple[T, T], ...]:
    """Return the two line segments encoded by each fixed-size group."""

    if group_size < 4 or len(points) < group_size or len(points) % group_size:
        return ()
    segments: list[tuple[T, T]] = []
    for start in range(0, len(points), group_size):
        group = points[start : start + group_size]
        segments.extend(((group[0], group[1]), (group[2], group[3])))
    return tuple(segments)


def _angle_edges(points: Sequence[T]) -> tuple[tuple[T, T], ...]:
    """Return the two rays for every flattened three-point angle."""

    if len(points) < 3 or len(points) % 3:
        return ()
    segments: list[tuple[T, T]] = []
    for start in range(0, len(points), 3):
        a, vertex, c = points[start : start + 3]
        segments.extend(((a, vertex), (vertex, c)))
    return tuple(segments)


def _polygon_edges(points: Sequence[T]) -> tuple[tuple[T, T], ...]:
    if len(points) < 3:
        return ()
    return tuple(
        (points[index], points[(index + 1) % len(points)])
        for index in range(len(points))
    )


def _triangle_edges(points: Sequence[T]) -> tuple[tuple[T, T], ...]:
    if len(points) != 3:
        return ()
    return _polygon_edges(points)


def visible_segments_for_predicate(
    predicate: str, args: Sequence[T]
) -> tuple[tuple[T, T], ...]:
    """Return segment endpoints implied by one explicit predicate statement.

    ``args`` excludes the predicate token.  Invalid/incomplete arities return
    an empty tuple; parsing/validation remains the responsibility of the
    caller.  In particular, the two-token single-vertex angle shorthand is
    intentionally not expanded here because its rays are only known after
    angle-adjacency preprocessing.
    """

    name = str(predicate).casefold()

    if name == "coll" and len(args) >= 3:
        return tuple(combinations(args, 2))

    if name in {"midp", "midpoint"} and len(args) >= 3:
        midpoint, left, right = args[:3]
        return ((midpoint, left), (midpoint, right), (left, right))

    # Cong/para use a flattened list of segment endpoints (A B C D ...), not
    # a fixed four-argument record.  Perp currently accepts one pair of lines,
    # but handling the same flattened form is harmless and future-proof.
    if name in {"cong", "para", "perp"}:
        return _pairs(args)

    if name in {"eqangle", "eqratio"}:
        return _grouped_line_pairs(args, 4)

    if name == "eqratio3" and len(args) == 6:
        return _pairs(args)

    # Parsed angle3_value statements have three points followed by a value;
    # the value is deliberately ignored here.  Accepting three points as well
    # keeps this helper useful for callers that already stripped the value.
    if name == "angle3_value" and len(args) >= 3:
        a, vertex, c = args[:3]
        return ((a, vertex), (vertex, c))

    if name in {"angle3_eq", "angle3_supp"}:
        return _angle_edges(args)

    if name == "angle_bisector" and len(args) == 4:
        x, a, vertex, c = args
        return ((vertex, a), (vertex, x), (vertex, c))

    if name == "between" and len(args) == 3:
        a, middle, c = args
        return ((a, middle), (middle, c), (a, c))

    if name in {"same_ray", "opp_ray"} and len(args) == 3:
        a, origin, b = args
        return ((a, origin), (origin, b))

    if name == "shape" and len(args) >= 4:
        # Shape statements encode the shape name first, followed by boundary
        # points.  Only the boundary cycle is visual; the shape name is not a
        # point and must never be passed to add_visible_segments.
        return _polygon_edges(args[1:])

    if name in {
        "simtri",
        "simtrir",
        "similar",
        "contri",
        "contrir",
        "congruent",
    } and len(args) == 6:
        return _triangle_edges(args[:3]) + _triangle_edges(args[3:])

    return ()
