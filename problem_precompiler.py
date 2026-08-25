from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
import math
import os
from typing import Any, Iterable, Mapping

from newclid.formulations.clause import Clause
from newclid.formulations.problem import ProblemJGEX


SKELETON_TAGS = {
    "free",
    "segment",
    "triangle",
    "quadrangle",
    "square",
    "rectangle",
    "parallelogram",
    "r_triangle",
    "iso_triangle",
    "r_trapezoid",
    "iso_trapezoid",
    "eq_triangle",
    "eq_quadrangle",
    "eqdia_quadrangle",
    "pentagon",
}

POINT_ON_TAGS = {
    "midpoint",
    "on_line",
    "on_circle",
    "on_pline",
    "on_tline",
    "foot",
    "mirror",
    "on_bline",
    "eqdistance",
}

FULL_SHAPE_LOWERINGS = {
    "parallelogram": "triangle",
}

NONDEGENERATE_TRIANGLE_TAGS = {
    "triangle",
    "r_triangle",
    "iso_triangle",
    "eq_triangle",
}

SKELETON_AREA_RATIO_TOL = 1e-3

INTERSECTION_TAGS = {
    "intersection_ll",
    "intersection_lc",
    "intersection_cc",
    "intersection_lt",
    "intersection_lp",
    "intersection_pp",
    "intersection_tt",
}


def _strip_point(token: str) -> str:
    return token.split("@")[0]


def _auto_ncoll_enabled() -> bool:
    raw = os.getenv("GENESISGEO_PRECOMPILER_AUTO_NCOLL", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _coords_from_point_token(token: str) -> tuple[str, tuple[float, float]] | None:
    if "@" not in token:
        return None
    name, raw_coords = token.split("@", 1)
    if not name or "_" not in raw_coords:
        return None
    raw_x, raw_y = raw_coords.split("_", 1)
    try:
        return _strip_point(name), (float(raw_x), float(raw_y))
    except ValueError:
        return None


def _is_symbol_token(token: str) -> bool:
    if not token:
        return False
    head = token[0]
    return head.isalpha()


def _clause_point_map(problem: ProblemJGEX) -> dict[str, Clause]:
    mp: dict[str, Clause] = {}
    for clause in problem.constructions:
        for token in clause.points:
            mp[_strip_point(token)] = clause
    return mp


def _single_point_free_clause(clause: Clause) -> bool:
    return (
        len(clause.points) == 1
        and len(clause.sentences) == 1
        and clause.sentences[0]
        and clause.sentences[0][0] == "free"
    )


def _replace_single_point_clause(
    constructions: list[Clause], point_name: str, new_clause: Clause
) -> bool:
    for idx, clause in enumerate(constructions):
        if len(clause.points) != 1:
            continue
        if _strip_point(clause.points[0]) != point_name:
            continue
        constructions[idx] = new_clause
        return True
    return False


def _make_single_point_clause(original: Clause, sentence: tuple[str, ...]) -> Clause:
    return Clause(points=original.points, sentences=(sentence,))


def _find_free_point_candidate(
    names: Iterable[str],
    point2clause: dict[str, Clause],
) -> str | None:
    free_points = [name for name in names if name in point2clause and _single_point_free_clause(point2clause[name])]
    if len(free_points) != 1:
        return None
    return free_points[0]


def _promote_assumption(
    assumption: tuple[str, ...],
    point2clause: dict[str, Clause],
    constructions: list[Clause],
) -> bool:
    tag = assumption[0]
    args = assumption[1:]

    if tag == "midp" and len(args) == 3:
        x = args[0]
        clause = point2clause.get(x)
        if clause and _single_point_free_clause(clause):
            return _replace_single_point_clause(
                constructions,
                x,
                _make_single_point_clause(clause, ("midpoint", x, args[1], args[2])),
            )

    return False


def _construction_priority(clause: Clause) -> int:
    if not clause.sentences or not clause.sentences[0]:
        return 99
    tag = clause.sentences[0][0]
    if tag in SKELETON_TAGS:
        return 0
    if tag in POINT_ON_TAGS:
        return 1
    if tag in INTERSECTION_TAGS:
        return 3
    return 2


def _clause_dependencies(clause: Clause, known_point_names: set[str]) -> set[str]:
    produced = {_strip_point(token) for token in clause.points}
    deps: set[str] = set()
    for sentence in clause.sentences:
        for token in sentence[1:]:
            if not _is_symbol_token(token):
                continue
            if token in known_point_names and token not in produced:
                deps.add(token)
    return deps


def _reorder_constructions(constructions: list[Clause]) -> list[Clause]:
    point_names = {_strip_point(token) for clause in constructions for token in clause.points}
    pending = list(enumerate(constructions))
    built_points: set[str] = set()
    ordered: list[Clause] = []

    while pending:
        ready: list[tuple[int, int, Clause]] = []
        for original_idx, clause in pending:
            deps = _clause_dependencies(clause, point_names)
            if deps <= built_points:
                ready.append((_construction_priority(clause), original_idx, clause))
        if not ready:
            ordered.extend(clause for _, clause in pending)
            break
        ready.sort(key=lambda row: (row[0], row[1]))
        _, picked_original_idx, picked = ready[0]
        ordered.append(picked)
        built_points.update(_strip_point(token) for token in picked.points)
        pending = [
            (idx, clause)
            for idx, clause in pending
            if idx != picked_original_idx
        ]
    return ordered


@dataclass(frozen=True)
class PrecompileReport:
    assumption_promotions: tuple[str, ...]
    full_shape_lowerings: tuple[str, ...]
    skeleton_ncoll_lowerings: tuple[str, ...]
    metric_predicate_lowerings: tuple[str, ...]
    metric_predicate_unresolved: tuple[str, ...]
    single_vertex_angle_expansions: tuple[str, ...]
    single_vertex_angle_unresolved: tuple[str, ...]
    reordered: bool


def _lower_full_shape_clause(clause: Clause) -> tuple[list[Clause], str | None]:
    if len(clause.sentences) != 1:
        return [clause], None
    sentence = clause.sentences[0]
    if not sentence:
        return [clause], None
    tag = sentence[0]
    seed_tag = FULL_SHAPE_LOWERINGS.get(tag)
    if seed_tag is None:
        return [clause], None
    args = sentence[1:]
    if len(args) != len(clause.points) or len(args) < 4:
        return [clause], None
    clause_names = tuple(_strip_point(token) for token in clause.points)
    if tuple(args) != clause_names:
        return [clause], None

    seed_points = clause.points[:-1]
    constructed_point = clause.points[-1]
    lowered = [
        Clause(
            points=tuple(seed_points),
            sentences=((seed_tag, *(_strip_point(token) for token in seed_points)),),
        ),
        Clause(
            points=(constructed_point,),
            sentences=(sentence,),
        ),
    ]
    return lowered, f"{clause} -> {'; '.join(str(item) for item in lowered)}"


def _lower_full_shape_clauses(constructions: list[Clause]) -> tuple[list[Clause], list[str]]:
    lowered_constructions: list[Clause] = []
    reports: list[str] = []
    for clause in constructions:
        lowered, report = _lower_full_shape_clause(clause)
        lowered_constructions.extend(lowered)
        if report:
            reports.append(report)
    return lowered_constructions, reports


def _add_edge(adjacency: dict[str, set[str]], a: str, b: str) -> None:
    a = _strip_point(a)
    b = _strip_point(b)
    if not a or not b or a == b:
        return
    adjacency[a].add(b)
    adjacency[b].add(a)


def _add_clique(adjacency: dict[str, set[str]], names: Iterable[str]) -> None:
    clean = [_strip_point(name) for name in names if _is_symbol_token(_strip_point(name))]
    for i, a in enumerate(clean):
        for b in clean[i + 1 :]:
            _add_edge(adjacency, a, b)


def _add_polygon_edges(adjacency: dict[str, set[str]], names: tuple[str, ...]) -> None:
    if len(names) < 2:
        return
    for i, a in enumerate(names):
        _add_edge(adjacency, a, names[(i + 1) % len(names)])


def _negated_value_token(value: str) -> str:
    return value[1:] if value.startswith("-") else f"-{value}"


def _circle_members_by_center(statements: Iterable[tuple[str, ...]]) -> dict[str, set[str]]:
    members: dict[str, set[str]] = defaultdict(set)
    for statement in statements:
        if not statement or statement[0] != "circle" or len(statement) < 4:
            continue
        center = statement[1]
        for point in statement[2:]:
            if point != center:
                members[center].add(point)
    return members


def _lower_metric_constant_assumptions(
    assumptions: list[tuple[str, ...]],
) -> tuple[list[tuple[str, ...]], list[str], list[str]]:
    circle_members = _circle_members_by_center(assumptions)
    lowered_assumptions: list[tuple[str, ...]] = []
    reports: list[str] = []
    unresolved: list[str] = []
    seen: set[tuple[str, ...]] = set()

    def append(statement: tuple[str, ...]) -> None:
        if statement not in seen:
            lowered_assumptions.append(statement)
            seen.add(statement)

    def append_lowering(source: tuple[str, ...], lowered: tuple[str, ...]) -> None:
        append(lowered)
        reports.append(f"{' '.join(source)} -> {' '.join(lowered)}")

    def append_length_affine(source: tuple[str, ...], *terms: tuple[str, str, str], const: str = "0") -> None:
        tokens: list[str] = ["length_affine"]
        for a, b, coeff in terms:
            tokens.extend((a, b, coeff))
        tokens.append(const)
        append_lowering(source, tuple(tokens))

    for assumption in assumptions:
        if not assumption:
            append(assumption)
            continue
        tag = assumption[0]
        args = assumption[1:]
        if tag not in {"centroid", "incenter2", "midsegment"}:
            append(assumption)

        if tag == "radius_const" and len(args) == 2:
            center, radius = args
            members = sorted(circle_members.get(center, set()))
            if not members:
                unresolved.append(f"{' '.join(assumption)} has no circle members to lower to lconst")
                continue
            for point in members:
                append_lowering(assumption, ("lconst", center, point, radius))

        elif tag == "circumference_const" and len(args) == 2:
            center, circumference = args
            members = sorted(circle_members.get(center, set()))
            if not members:
                unresolved.append(f"{' '.join(assumption)} has no circle members to lower to lconst")
                continue
            radius = f"({circumference})/(2*pi)"
            for point in members:
                append_lowering(assumption, ("lconst", center, point, radius))

        elif tag == "arc_measure_const" and len(args) == 4:
            center, a, b, measure = args
            append_lowering(assumption, ("angle3_const", a, center, b, measure))

        elif tag == "tangent" and len(args) == 3:
            center, tangent_point, line_point = args
            append_lowering(
                assumption,
                ("perp", center, tangent_point, tangent_point, line_point),
            )

        elif tag == "pconst" and len(args) >= 5:
            shape = args[0]
            points = args[1:-1]
            value = args[-1]
            if len(points) < 3:
                unresolved.append(f"{' '.join(assumption)} has fewer than three perimeter points")
                continue
            tokens: list[str] = ["length_affine"]
            for idx, point in enumerate(points):
                tokens.extend((point, points[(idx + 1) % len(points)], "1"))
            tokens.append(_negated_value_token(value))
            append_lowering(assumption, tuple(tokens))

        elif tag == "centroid" and len(args) == 7:
            x, y, z, i, a, b, c = args
            append_lowering(assumption, ("midp", x, b, c))
            append_lowering(assumption, ("midp", y, c, a))
            append_lowering(assumption, ("midp", z, a, b))
            append_lowering(assumption, ("coll", a, x, i))
            append_lowering(assumption, ("coll", b, y, i))
            append_lowering(assumption, ("coll", c, z, i))
            # The 2:1 metric ratios are injected by the length closure instead
            # of the construction builder, so approximate coordinates do not
            # over-constrain metric construction.

        elif tag == "incenter" and len(args) == 4:
            i, a, b, c = args
            append_lowering(assumption, ("angle_bisector", i, b, a, c))
            append_lowering(assumption, ("angle_bisector", i, a, b, c))
            append_lowering(assumption, ("angle_bisector", i, a, c, b))

        elif tag == "incenter2" and len(args) == 7:
            x, y, z, i, a, b, c = args
            append_lowering(assumption, ("angle_bisector", i, b, a, c))
            append_lowering(assumption, ("angle_bisector", i, a, b, c))
            append_lowering(assumption, ("angle_bisector", i, a, c, b))
            append_lowering(assumption, ("coll", x, b, c))
            append_lowering(assumption, ("coll", y, c, a))
            append_lowering(assumption, ("coll", z, a, b))
            append_lowering(assumption, ("perp", i, x, b, c))
            append_lowering(assumption, ("perp", i, y, c, a))
            append_lowering(assumption, ("perp", i, z, a, b))
            # An incenter has equal perpendicular distances to all three sides.
            append_length_affine(assumption, (i, x, "1"), (i, y, "-1"))
            append_length_affine(assumption, (i, x, "1"), (i, z, "-1"))
            # Tangent segments from the same triangle vertex to the incircle are equal.
            append_length_affine(assumption, (a, y, "1"), (a, z, "-1"))
            append_length_affine(assumption, (b, z, "1"), (b, x, "-1"))
            append_length_affine(assumption, (c, y, "1"), (c, x, "-1"))

        elif tag == "midsegment" and len(args) == 8:
            x, y, sx0, sx1, sy0, sy1, opp0, opp1 = args
            append_lowering(assumption, ("midp", x, sx0, sx1))
            append_lowering(assumption, ("midp", y, sy0, sy1))
            append_lowering(assumption, ("para", x, y, opp0, opp1))
            append_length_affine(assumption, (x, y, "2"), (opp0, opp1, "-1"))

    return lowered_assumptions, reports, unresolved


def _collect_dsl_point_coords(constructions: Iterable[Clause]) -> dict[str, tuple[float, float]]:
    coords: dict[str, tuple[float, float]] = {}
    for clause in constructions:
        for token in clause.points:
            parsed = _coords_from_point_token(token)
            if parsed is None:
                continue
            name, xy = parsed
            coords[name] = xy
    return coords


def _normalize_visual_point_coords(
    visual_point_coords: Mapping[str, Any] | None,
) -> dict[str, tuple[float, float]]:
    coords: dict[str, tuple[float, float]] = {}
    if not visual_point_coords:
        return coords
    for raw_name, raw_xy in visual_point_coords.items():
        name = _strip_point(str(raw_name))
        try:
            if isinstance(raw_xy, Mapping):
                coords[name] = (float(raw_xy["x"]), float(raw_xy["y"]))
            elif isinstance(raw_xy, (list, tuple)) and len(raw_xy) >= 2:
                coords[name] = (float(raw_xy[0]), float(raw_xy[1]))
        except (KeyError, TypeError, ValueError):
            continue
    return coords


def _dist2_from_coords(
    coords: Mapping[str, tuple[float, float]], a: str, b: str
) -> float | None:
    if a not in coords or b not in coords:
        return None
    ax, ay = coords[a]
    bx, by = coords[b]
    dx = ax - bx
    dy = ay - by
    return dx * dx + dy * dy


def _order_points_by_polar_angle(
    names: tuple[str, ...], coords: Mapping[str, tuple[float, float]]
) -> tuple[str, ...] | None:
    if any(name not in coords for name in names):
        return None
    center_x = sum(coords[name][0] for name in names) / len(names)
    center_y = sum(coords[name][1] for name in names) / len(names)
    return tuple(
        sorted(
            names,
            key=lambda name: (
                math.atan2(coords[name][1] - center_y, coords[name][0] - center_x),
                coords[name][1],
                coords[name][0],
                name,
            ),
        )
    )


def _rotate_cycle(names: tuple[str, ...], offset: int) -> tuple[str, ...]:
    return names[offset:] + names[:offset]


def _kite_cycle_score(
    cycle: tuple[str, str, str, str],
    coords: Mapping[str, tuple[float, float]],
) -> tuple[float, float]:
    a, b, c, d = cycle
    ab = _dist2_from_coords(coords, a, b)
    ad = _dist2_from_coords(coords, a, d)
    cb = _dist2_from_coords(coords, c, b)
    cd = _dist2_from_coords(coords, c, d)
    if None in {ab, ad, cb, cd}:
        return float("inf"), float("inf")
    err = abs(ab - ad) + abs(cb - cd)
    scale = max(ab, ad, cb, cd, 1.0)
    return err / scale, err


def _top_left_anchor_key(
    cycle: tuple[str, str, str, str],
    coords: Mapping[str, tuple[float, float]],
) -> tuple[float, float, str]:
    a = cycle[0]
    ax, ay = coords[a]
    return ay, ax, a


def _canonicalize_kite_points(
    names: tuple[str, ...], coords: Mapping[str, tuple[float, float]]
) -> tuple[str, ...] | None:
    if len(names) != 4:
        return None
    ordered = _order_points_by_polar_angle(names, coords)
    if ordered is None or len(set(ordered)) != 4:
        return None

    candidates: list[tuple[float, float, tuple[float, float, str], tuple[str, ...]]] = []
    for base in (ordered, tuple(reversed(ordered))):
        for offset in range(4):
            cycle = _rotate_cycle(base, offset)
            norm_err, raw_err = _kite_cycle_score(cycle, coords)
            candidates.append((norm_err, raw_err, _top_left_anchor_key(cycle, coords), cycle))
    if not candidates:
        return None
    candidates.sort(key=lambda row: (row[0], row[1], row[2]))
    return candidates[0][3]


def _canonicalize_shape_statement(
    statement: tuple[str, ...],
    coords: Mapping[str, tuple[float, float]],
) -> tuple[str, ...]:
    if not statement:
        return statement
    predicate = statement[0]
    if predicate == "shape" and len(statement) == 6 and statement[1] == "kite":
        canonical = _canonicalize_kite_points(tuple(statement[2:]), coords)
        if canonical is None:
            return statement
        return ("shape", "kite", *canonical)
    if predicate in {"scompute", "pcompute"} and len(statement) == 6 and statement[1] == "kite":
        canonical = _canonicalize_kite_points(tuple(statement[2:]), coords)
        if canonical is None:
            return statement
        return (predicate, "kite", *canonical)
    if predicate in {"sconst", "pconst"} and len(statement) == 7 and statement[1] == "kite":
        canonical = _canonicalize_kite_points(tuple(statement[2:6]), coords)
        if canonical is None:
            return statement
        return (predicate, "kite", *canonical, statement[6])
    return statement


def _canonicalize_shape_statements(
    statements: Iterable[tuple[str, ...]],
    coords: Mapping[str, tuple[float, float]],
) -> list[tuple[str, ...]]:
    return [_canonicalize_shape_statement(statement, coords) for statement in statements]


def _construction_collinear_groups(sentence: tuple[str, ...]) -> list[frozenset[str]]:
    if not sentence:
        return []

    tag = sentence[0]
    args = tuple(_strip_point(token) for token in sentence[1:])

    def group(*names: str) -> frozenset[str] | None:
        cleaned = tuple(_strip_point(name) for name in names if name)
        if len(cleaned) < 3:
            return None
        return frozenset(cleaned)

    groups: list[frozenset[str]] = []
    if tag in {"on_line", "midpoint", "midp", "mirror", "between_bound"} and len(args) >= 3:
        maybe = group(*args[:3])
        if maybe is not None:
            groups.append(maybe)
    elif tag == "foot" and len(args) >= 4:
        maybe = group(args[0], args[2], args[3])
        if maybe is not None:
            groups.append(maybe)
    elif tag in {"intersection_lc", "intersection_lp", "intersection_lt"} and len(args) >= 4:
        maybe = group(args[0], args[1], args[3])
        if maybe is not None:
            groups.append(maybe)
    elif tag == "intersection_ll" and len(args) >= 5:
        for names in ((args[0], args[1], args[2]), (args[0], args[3], args[4])):
            maybe = group(*names)
            if maybe is not None:
                groups.append(maybe)
    elif tag in {"incenter2", "excenter2"} and len(args) >= 7:
        x, y, z, _i, a, b, c = args[:7]
        for names in ((x, b, c), (y, c, a), (z, a, b)):
            maybe = group(*names)
            if maybe is not None:
                groups.append(maybe)
    elif tag == "centroid" and len(args) >= 7:
        x, y, z, i, a, b, c = args[:7]
        for names in ((x, b, c), (y, c, a), (z, a, b), (a, x, i), (b, y, i)):
            maybe = group(*names)
            if maybe is not None:
                groups.append(maybe)
    elif tag == "2l1c" and len(args) >= 8:
        x, y, z, i, a, b, c, o = args[:8]
        for names in ((x, a, c), (y, b, c), (i, o, z)):
            maybe = group(*names)
            if maybe is not None:
                groups.append(maybe)
    elif tag == "e5128" and len(args) >= 6:
        x, y, a, b, _c, d = args[:6]
        for names in ((y, a, b), (x, y, d)):
            maybe = group(*names)
            if maybe is not None:
                groups.append(maybe)
    elif tag == "3peq" and len(args) >= 6:
        x, y, z, a, b, c = args[:6]
        for names in ((z, b, c), (x, a, b), (y, a, c), (x, y, z)):
            maybe = group(*names)
            if maybe is not None:
                groups.append(maybe)
    elif tag == "trisect" and len(args) >= 5:
        x, y, a, _b, c = args[:5]
        for names in ((x, a, c), (y, a, c)):
            maybe = group(*names)
            if maybe is not None:
                groups.append(maybe)
    elif tag == "trisegment" and len(args) >= 4:
        x, y, a, b = args[:4]
        for names in ((x, a, b), (y, a, b)):
            maybe = group(*names)
            if maybe is not None:
                groups.append(maybe)
    return groups


def _assumption_collinear_groups(assumption: tuple[str, ...]) -> list[frozenset[str]]:
    if not assumption:
        return []

    tag = assumption[0]
    args = tuple(_strip_point(token) for token in assumption[1:])
    if tag in {"coll", "midp", "between", "same_ray", "opp_ray"} and len(args) >= 3:
        return [frozenset(args[:3])]
    return []


def _merge_collinear_groups(groups: Iterable[frozenset[str]]) -> list[frozenset[str]]:
    merged = [set(group) for group in groups if len(group) >= 3]
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(merged):
            j = i + 1
            while j < len(merged):
                if len(merged[i] & merged[j]) >= 2:
                    merged[i].update(merged[j])
                    del merged[j]
                    changed = True
                else:
                    j += 1
            i += 1

    unique = sorted(
        (frozenset(group) for group in merged if len(group) >= 3),
        key=lambda group: (len(group), tuple(sorted(group))),
    )
    deduped: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    for group in unique:
        if group in seen:
            continue
        deduped.append(group)
        seen.add(group)
    return deduped


def _collinear_groups(
    constructions: Iterable[Clause],
    assumptions: Iterable[tuple[str, ...]],
) -> list[frozenset[str]]:
    groups: list[frozenset[str]] = []
    for clause in constructions:
        for sentence in clause.sentences:
            groups.extend(_construction_collinear_groups(sentence))
    for assumption in assumptions:
        groups.extend(_assumption_collinear_groups(assumption))
    return _merge_collinear_groups(groups)


def _known_collinear(triple: tuple[str, str, str], groups: Iterable[frozenset[str]]) -> bool:
    names = frozenset(_strip_point(name) for name in triple)
    return any(names <= group for group in groups)


def _known_collinear_points(
    groups: Iterable[frozenset[str]], *points: str
) -> bool:
    names = frozenset(_strip_point(name) for name in points)
    return any(names <= group for group in groups)


def _canonical_line(a: str, b: str) -> tuple[str, str]:
    a = _strip_point(a)
    b = _strip_point(b)
    return tuple(sorted((a, b)))


def _cong_lines(
    assumption: tuple[str, ...],
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    if not assumption or assumption[0] != "cong" or len(assumption) < 5:
        return None
    return _canonical_line(assumption[1], assumption[2]), _canonical_line(
        assumption[3], assumption[4]
    )


def _perp_lines(assumption: tuple[str, ...]) -> tuple[tuple[str, str], tuple[str, str]] | None:
    if not assumption or assumption[0] != "perp" or len(assumption) < 5:
        return None
    return _canonical_line(assumption[1], assumption[2]), _canonical_line(
        assumption[3], assumption[4]
    )


def _record_midpoint_from_cong(
    midpoints: dict[frozenset[str], set[str]],
    groups: Iterable[frozenset[str]],
    assumption: tuple[str, ...],
) -> None:
    if not assumption or assumption[0] != "cong" or len(assumption) < 5:
        return
    left = (_strip_point(assumption[1]), _strip_point(assumption[2]))
    right = (_strip_point(assumption[3]), _strip_point(assumption[4]))
    shared = set(left) & set(right)
    if len(shared) != 1:
        return
    midpoint = next(iter(shared))
    a = left[0] if left[1] == midpoint else left[1]
    b = right[0] if right[1] == midpoint else right[1]
    if a == b:
        return
    if _known_collinear_points(groups, a, midpoint, b):
        midpoints[frozenset((a, b))].add(midpoint)


def _append_unique_statement(
    assumptions: list[tuple[str, ...]],
    seen: set[tuple[str, ...]],
    statement: tuple[str, ...],
    source: tuple[str, ...] | None,
    reports: list[str],
) -> None:
    if statement in seen:
        return
    assumptions.append(statement)
    seen.add(statement)
    if source is None:
        reports.append("inferred " + " ".join(statement))
    else:
        reports.append(f"{' '.join(source)} -> {' '.join(statement)}")


def _line_equivalence_parent(
    assumptions: Iterable[tuple[str, ...]],
) -> dict[tuple[str, str], tuple[str, str]]:
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(line: tuple[str, str]) -> tuple[str, str]:
        root = parent.setdefault(line, line)
        if root != line:
            root = find(root)
            parent[line] = root
        return root

    def union(left: tuple[str, str], right: tuple[str, str]) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for assumption in assumptions:
        lines = _cong_lines(assumption)
        if lines is None:
            continue
        union(*lines)
    return parent


def _all_lines_equivalent(
    lines: Iterable[tuple[str, str]],
    parent: Mapping[tuple[str, str], tuple[str, str]],
) -> bool:
    cache: dict[tuple[str, str], tuple[str, str]] = {}

    def find(line: tuple[str, str]) -> tuple[str, str]:
        cached = cache.get(line)
        if cached is not None:
            return cached
        root = parent.get(line, line)
        if root != line:
            root = find(root)
        cache[line] = root
        return root

    roots = {find(line) for line in lines}
    return len(roots) == 1


def _lower_polygon_regularizations(
    assumptions: list[tuple[str, ...]],
) -> tuple[list[tuple[str, ...]], list[str]]:
    parent = _line_equivalence_parent(assumptions)
    lowered: list[tuple[str, ...]] = []
    reports: list[str] = []

    for assumption in assumptions:
        if (
            assumption
            and assumption[0] == "shape"
            and len(assumption) == 7
            and assumption[1] == "polygon"
        ):
            points = tuple(_strip_point(token) for token in assumption[2:])
            edges = tuple(
                _canonical_line(points[i], points[(i + 1) % len(points)])
                for i in range(len(points))
            )
            if len(points) == 5 and _all_lines_equivalent(edges, parent):
                lowered_stmt = ("shape", "regular_polygon", *points)
                lowered.append(lowered_stmt)
                reports.append(
                    f"{' '.join(assumption)} -> {' '.join(lowered_stmt)}"
                )
                continue
        lowered.append(assumption)

    return lowered, reports


def _lower_regular_polygon_circumcenter_bisectors(
    assumptions: list[tuple[str, ...]],
) -> tuple[list[tuple[str, ...]], list[str]]:
    lowered = list(assumptions)
    seen = set(lowered)
    reports: list[str] = []

    regular_polygons: list[tuple[str, ...]] = []
    circles_by_point_set: dict[frozenset[str], list[str]] = defaultdict(list)

    for assumption in assumptions:
        if (
            assumption
            and assumption[0] == "shape"
            and len(assumption) >= 5
            and assumption[1] == "regular_polygon"
        ):
            regular_polygons.append(tuple(_strip_point(token) for token in assumption[2:]))
        elif assumption and assumption[0] == "circle" and len(assumption) >= 5:
            center = _strip_point(assumption[1])
            point_set = frozenset(_strip_point(token) for token in assumption[2:])
            if len(point_set) >= 3:
                circles_by_point_set[point_set].append(center)

    for polygon in regular_polygons:
        centers = circles_by_point_set.get(frozenset(polygon), [])
        if not centers:
            continue
        for center in centers:
            inserted: list[str] = []
            n = len(polygon)
            for idx, curr in enumerate(polygon):
                prev = polygon[(idx - 1) % n]
                nxt = polygon[(idx + 1) % n]
                bisector = ("angle_bisector", center, prev, curr, nxt)
                if bisector in seen:
                    continue
                lowered.append(bisector)
                seen.add(bisector)
                inserted.append(" ".join(bisector))
            if inserted:
                reports.append(
                    f"shape regular_polygon {' '.join(polygon)} + "
                    f"circle {center} {' '.join(polygon)} -> "
                    + ", ".join(inserted)
                )

    return lowered, reports


def _infer_incidence_metric_assumptions(
    constructions: Iterable[Clause],
    assumptions: list[tuple[str, ...]],
) -> tuple[list[tuple[str, ...]], list[str]]:
    """Infer high-level metric hooks from incidence facts before lowering.

    This pass is intentionally conservative: it only materializes facts when
    existing collinearity/perpendicular/midpoint data identifies the textbook
    configuration without choosing among ambiguous alternatives.
    """

    lowered = list(assumptions)
    reports: list[str] = []
    seen = set(lowered)
    groups = _collinear_groups(constructions, lowered)

    midpoints: dict[frozenset[str], set[str]] = defaultdict(set)
    point_names: set[str] = set()
    for clause in constructions:
        for point in clause.points:
            point_names.add(_strip_point(point))
    for assumption in lowered:
        for token in assumption[1:]:
            if _is_symbol_token(token) and _strip_point(token)[:1].isupper():
                point_names.add(_strip_point(token))
        if assumption and assumption[0] == "midp" and len(assumption) >= 4:
            m, a, b = map(_strip_point, assumption[1:4])
            midpoints[frozenset((a, b))].add(m)
        _record_midpoint_from_cong(midpoints, groups, assumption)

    # Lower generic triangle midsegment declarations to concrete side midpoints
    # and the corresponding half-opposite-side length equation.
    for assumption in list(lowered):
        if not assumption or assumption[0] != "midsegment" or len(assumption) != 6:
            continue
        x, y, a, b, c = map(_strip_point, assumption[1:6])
        sides = {
            frozenset((a, b)): (a, b),
            frozenset((b, c)): (b, c),
            frozenset((c, a)): (c, a),
        }
        x_sides = [
            side for key, side in sides.items() if _known_collinear_points(groups, x, *side)
        ]
        y_sides = [
            side for key, side in sides.items() if _known_collinear_points(groups, y, *side)
        ]
        candidates: list[tuple[tuple[str, str], tuple[str, str], tuple[str, str]]] = []
        for sx in x_sides:
            for sy in y_sides:
                if frozenset(sx) == frozenset(sy):
                    continue
                used = set(sx) | set(sy)
                common = set(sx) & set(sy)
                if len(common) != 1 or used != {a, b, c}:
                    continue
                opposite = next(side for side in sides.values() if not (set(side) & common))
                candidates.append((sx, sy, opposite))
        unique = []
        seen_candidates = set()
        for sx, sy, opposite in candidates:
            key = (frozenset(sx), frozenset(sy), frozenset(opposite))
            if key not in seen_candidates:
                unique.append((sx, sy, opposite))
                seen_candidates.add(key)
        if len(unique) == 1:
            sx, sy, opposite = unique[0]
            concrete = ("midsegment", x, y, *sx, *sy, *opposite)
            _append_unique_statement(lowered, seen, concrete, assumption, reports)

    # Infer centroid from three medians meeting at the same point.
    names = sorted(point_names, key=lambda p: (p.lower(), p))
    for a_idx, a in enumerate(names):
        for b_idx in range(a_idx + 1, len(names)):
            b = names[b_idx]
            for c in names[b_idx + 1 :]:
                x_candidates = sorted(midpoints.get(frozenset((b, c)), ()))
                y_candidates = sorted(midpoints.get(frozenset((c, a)), ()))
                z_candidates = sorted(midpoints.get(frozenset((a, b)), ()))
                if not (x_candidates and y_candidates and z_candidates):
                    continue
                for x in x_candidates:
                    for y in y_candidates:
                        for z in z_candidates:
                            common = [
                                p
                                for p in names
                                if p not in {a, b, c, x, y, z}
                                and _known_collinear_points(groups, a, x, p)
                                and _known_collinear_points(groups, b, y, p)
                                and _known_collinear_points(groups, c, z, p)
                            ]
                            for center in common:
                                statement = ("centroid", x, y, z, center, a, b, c)
                                _append_unique_statement(lowered, seen, statement, None, reports)

    # Conservative orthocenter/circumcenter hooks.  These are added as their
    # low-level consequences to avoid requiring extra predicate classes.
    perps = [item for asm in lowered if (item := _perp_lines(asm)) is not None]
    for a_idx, a in enumerate(names):
        for b_idx in range(a_idx + 1, len(names)):
            b = names[b_idx]
            for c in names[b_idx + 1 :]:
                for h in names:
                    if h in {a, b, c}:
                        continue
                    altitude_hits = []
                    for vertex, side in ((a, (b, c)), (b, (c, a)), (c, (a, b))):
                        line = _canonical_line(h, vertex)
                        side_line = _canonical_line(*side)
                        if any({line, side_line} == {p0, p1} for p0, p1 in perps):
                            altitude_hits.append(vertex)
                    if len(altitude_hits) >= 2:
                        for vertex, side in ((a, (b, c)), (b, (c, a)), (c, (a, b))):
                            statement = ("perp", h, vertex, side[0], side[1])
                            _append_unique_statement(lowered, seen, statement, None, reports)

                for o in names:
                    if o in {a, b, c}:
                        continue
                    equal_radius_count = sum(
                        1
                        for p, q in ((a, b), (b, c), (c, a))
                        if ("cong", o, p, o, q) in seen or ("cong", o, q, o, p) in seen
                    )
                    if equal_radius_count >= 2:
                        _append_unique_statement(
                            lowered, seen, ("circle", o, a, b, c), None, reports
                        )

    return lowered, reports


def _ncoll_key(statement: tuple[str, ...]) -> tuple[str, ...]:
    return (statement[0], *sorted(_strip_point(name) for name in statement[1:]))


def _append_unique_ncoll(
    assumptions: list[tuple[str, ...]],
    seen: set[tuple[str, ...]],
    a: str,
    b: str,
    c: str,
) -> tuple[str, ...] | None:
    statement = ("ncoll", _strip_point(a), _strip_point(b), _strip_point(c))
    key = _ncoll_key(statement)
    if key in seen:
        return None
    assumptions.append(statement)
    seen.add(key)
    return statement


def _visible_triangle_cycles(
    visible_segments: Iterable[tuple[str, str]] | None,
) -> list[tuple[str, str, str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for segment in visible_segments or ():
        if len(segment) < 2:
            continue
        _add_edge(adjacency, segment[0], segment[1])
    names = sorted(adjacency)
    cycles: list[tuple[str, str, str]] = []
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            if b not in adjacency[a]:
                continue
            for c in names[j + 1 :]:
                if c in adjacency[a] and c in adjacency[b]:
                    cycles.append((a, b, c))
    return cycles


def _triangle_area_ratio(
    coords: Mapping[str, tuple[float, float]],
    a: str,
    b: str,
    c: str,
) -> float | None:
    if a not in coords or b not in coords or c not in coords:
        return None
    ax, ay = coords[a]
    bx, by = coords[b]
    cx, cy = coords[c]
    area2 = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
    xs = (ax, bx, cx)
    ys = (ay, by, cy)
    scale2 = max((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2, 1.0)
    return area2 / scale2


def _lower_shape_skeletons(
    constructions: Iterable[Clause],
    assumptions: list[tuple[str, ...]],
    visible_segments: Iterable[tuple[str, str]] | None,
    visual_point_coords: Mapping[str, Any] | None,
    area_ratio_tol: float,
) -> tuple[list[tuple[str, ...]], list[str]]:
    lowered_assumptions = list(assumptions)
    reports: list[str] = []
    if not _auto_ncoll_enabled():
        return lowered_assumptions, reports

    seen_ncoll = {
        _ncoll_key(assumption)
        for assumption in lowered_assumptions
        if assumption and assumption[0] == "ncoll" and len(assumption) == 4
    }
    collinear = _collinear_groups(constructions, lowered_assumptions)

    for clause in constructions:
        for sentence in clause.sentences:
            if not sentence:
                continue
            tag = sentence[0]
            args = tuple(_strip_point(token) for token in sentence[1:])
            if tag in NONDEGENERATE_TRIANGLE_TAGS and len(args) >= 3:
                added = _append_unique_ncoll(lowered_assumptions, seen_ncoll, *args[:3])
                if added:
                    reports.append(f"explicit {tag} {' '.join(args[:3])} -> {' '.join(added)}")

    coords = _normalize_visual_point_coords(visual_point_coords)
    coords.update(_collect_dsl_point_coords(constructions))
    for a, b, c in _visible_triangle_cycles(visible_segments):
        triple = (_strip_point(a), _strip_point(b), _strip_point(c))
        if _known_collinear(triple, collinear):
            continue
        area_ratio = _triangle_area_ratio(coords, *triple)
        if area_ratio is None or area_ratio < area_ratio_tol:
            continue
        added = _append_unique_ncoll(lowered_assumptions, seen_ncoll, *triple)
        if added:
            reports.append(
                f"visible_cycle {' '.join(triple)} area_ratio={area_ratio:.6g} -> {' '.join(added)}"
            )

    return lowered_assumptions, reports


def _build_angle_adjacency(
    constructions: list[Clause],
    assumptions: list[tuple[str, ...]],
    visible_segments: Iterable[tuple[str, str]] | None,
) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for segment in visible_segments or ():
        if len(segment) >= 2:
            _add_edge(adjacency, segment[0], segment[1])

    shape_tags = {
        "segment",
        "triangle",
        "quadrangle",
        "quadrilateral",
        "square",
        "rectangle",
        "parallelogram",
        "r_triangle",
        "iso_triangle",
        "r_trapezoid",
        "iso_trapezoid",
        "eq_triangle",
        "eq_quadrangle",
        "eqdia_quadrangle",
        "pentagon",
    }
    for clause in constructions:
        for sentence in clause.sentences:
            if not sentence:
                continue
            tag = sentence[0]
            args = sentence[1:]
            if tag == "on_line" and len(args) >= 3:
                _add_clique(adjacency, args[:3])
            elif tag in shape_tags and len(args) >= 2:
                _add_polygon_edges(adjacency, tuple(args))

    for assumption in assumptions:
        if not assumption:
            continue
        tag = assumption[0]
        args = assumption[1:]
        if tag == "coll" and len(args) >= 3:
            _add_clique(adjacency, args)
        elif tag in {"lconst", "l2const", "lcompute"} and len(args) >= 2:
            _add_edge(adjacency, args[0], args[1])
        elif tag == "cong" and len(args) >= 4:
            _add_edge(adjacency, args[0], args[1])
            _add_edge(adjacency, args[2], args[3])
        elif tag in {"para", "perp", "npara", "nperp"} and len(args) >= 4:
            _add_edge(adjacency, args[0], args[1])
            _add_edge(adjacency, args[2], args[3])
        elif tag == "tangent" and len(args) == 3:
            _add_edge(adjacency, args[0], args[1])
            _add_edge(adjacency, args[1], args[2])
        elif tag == "circle" and len(args) >= 3:
            center = args[0]
            for point in args[1:]:
                _add_edge(adjacency, center, point)
        elif tag == "shape" and len(args) >= 4:
            _add_polygon_edges(adjacency, tuple(args[1:]))
    return adjacency


def _expand_single_vertex_angle_tokens(
    tokens: tuple[str, ...], adjacency: dict[str, set[str]]
) -> tuple[tuple[str, ...], str | None, str | None]:
    if not tokens:
        return tokens, None, None
    predicate = tokens[0]
    if predicate in {"angle3_compute", "cos_compute", "sin_compute", "tan_compute"} and len(tokens) == 2:
        vertex = tokens[1]
        neighbors = sorted(adjacency.get(vertex, set()))
        if len(neighbors) == 2:
            expanded = (predicate, neighbors[0], vertex, neighbors[1])
            return expanded, f"{' '.join(tokens)} -> {' '.join(expanded)}", None
        return tokens, None, f"{' '.join(tokens)} has {len(neighbors)} candidate neighbors: {', '.join(neighbors)}"
    if predicate in {"angle3_const", "angle3_value", "cosconst", "sinconst", "tanconst"} and len(tokens) == 3:
        vertex = tokens[1]
        neighbors = sorted(adjacency.get(vertex, set()))
        if len(neighbors) == 2:
            expanded = (predicate, neighbors[0], vertex, neighbors[1], tokens[2])
            return expanded, f"{' '.join(tokens)} -> {' '.join(expanded)}", None
        return tokens, None, f"{' '.join(tokens)} has {len(neighbors)} candidate neighbors: {', '.join(neighbors)}"
    return tokens, None, None


def _expand_single_vertex_angle_statements(
    statements: list[tuple[str, ...]],
    adjacency: dict[str, set[str]],
) -> tuple[list[tuple[str, ...]], list[str], list[str]]:
    expanded_statements: list[tuple[str, ...]] = []
    reports: list[str] = []
    unresolved: list[str] = []
    for statement in statements:
        expanded, report, failure = _expand_single_vertex_angle_tokens(statement, adjacency)
        expanded_statements.append(expanded)
        if report:
            reports.append(report)
        if failure:
            unresolved.append(failure)
    return expanded_statements, reports, unresolved


def precompile_problem(
    problem: ProblemJGEX,
    visible_segments: Iterable[tuple[str, str]] | None = None,
    visual_point_coords: Mapping[str, Any] | None = None,
    skeleton_area_ratio_tol: float = SKELETON_AREA_RATIO_TOL,
) -> tuple[ProblemJGEX, PrecompileReport]:
    constructions, full_shape_lowerings = _lower_full_shape_clauses(
        list(problem.constructions)
    )
    coords = _normalize_visual_point_coords(visual_point_coords)
    coords.update(_collect_dsl_point_coords(constructions))

    assumptions = _canonicalize_shape_statements(problem.assumptions, coords)
    goals = _canonicalize_shape_statements(problem.goals, coords)
    point2clause = _clause_point_map(
        ProblemJGEX(problem.name, tuple(constructions), tuple(), tuple())
    )

    kept_assumptions: list[tuple[str, ...]] = []
    promotions: list[str] = []
    for assumption in assumptions:
        promoted = _promote_assumption(assumption, point2clause, constructions)
        if promoted:
            promotions.append(" ".join(assumption))
            point2clause = _clause_point_map(
                ProblemJGEX(problem.name, tuple(constructions), tuple(), tuple())
            )
        else:
            kept_assumptions.append(assumption)

    kept_assumptions, incidence_metric_lowerings = _infer_incidence_metric_assumptions(
        constructions, kept_assumptions
    )
    kept_assumptions, shape_metric_lowerings = _lower_polygon_regularizations(
        kept_assumptions
    )
    kept_assumptions, regular_polygon_bisector_lowerings = (
        _lower_regular_polygon_circumcenter_bisectors(kept_assumptions)
    )
    kept_assumptions, metric_lowerings, metric_unresolved = (
        _lower_metric_constant_assumptions(kept_assumptions)
    )
    kept_assumptions, skeleton_lowerings = _lower_shape_skeletons(
        constructions,
        kept_assumptions,
        visible_segments,
        visual_point_coords,
        skeleton_area_ratio_tol,
    )

    adjacency = _build_angle_adjacency(constructions, kept_assumptions, visible_segments)
    kept_assumptions, angle_assumption_expansions, angle_assumption_unresolved = (
        _expand_single_vertex_angle_statements(kept_assumptions, adjacency)
    )
    goals, angle_goal_expansions, angle_goal_unresolved = (
        _expand_single_vertex_angle_statements(list(goals), adjacency)
    )

    reordered_constructions = _reorder_constructions(constructions)
    reordered = reordered_constructions != constructions

    compiled = ProblemJGEX(
        name=problem.name,
        constructions=tuple(reordered_constructions),
        assumptions=tuple(kept_assumptions),
        goals=tuple(goals),
    )
    return compiled, PrecompileReport(
        assumption_promotions=tuple(promotions),
        full_shape_lowerings=tuple(full_shape_lowerings),
        skeleton_ncoll_lowerings=tuple(skeleton_lowerings),
        metric_predicate_lowerings=tuple(
            incidence_metric_lowerings
            + shape_metric_lowerings
            + regular_polygon_bisector_lowerings
            + metric_lowerings
        ),
        metric_predicate_unresolved=tuple(metric_unresolved),
        single_vertex_angle_expansions=tuple(
            angle_assumption_expansions + angle_goal_expansions
        ),
        single_vertex_angle_unresolved=tuple(
            angle_assumption_unresolved + angle_goal_unresolved
        ),
        reordered=reordered,
    )
