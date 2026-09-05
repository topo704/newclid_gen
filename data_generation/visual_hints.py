from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Collection, Mapping, NamedTuple

from newclid.dependencies.visible_segment_bridge import (
    EXPLICIT_VISIBLE_SEGMENT_PREDICATES,
    PRECOMPILE_VISIBLE_SEGMENT_PREDICATES,
    visible_segments_for_predicate,
)


class VisualHints(NamedTuple):
    """YOLO-derived visible segments and point coordinates."""

    segments: list[tuple[str, str]]
    point_coords: dict[str, tuple[float, float]]


def _polygon_edges(points: Collection[str]) -> tuple[tuple[str, str], ...]:
    values = tuple(points)
    if len(values) < 3:
        return ()
    return tuple(
        (values[index], values[(index + 1) % len(values)])
        for index in range(len(values))
    )


def _triangle_edges(points: Collection[str]) -> tuple[tuple[str, str], ...]:
    values = tuple(points)
    return _polygon_edges(values) if len(values) == 3 else ()


def _dsl_constant_visible_segments(
    predicate: str,
    points: tuple[str, ...],
) -> tuple[tuple[str, str], ...]:
    """Return visual edges named by an explicit metric-constant premise."""

    name = predicate.casefold()
    if name in {"lconst", "l2const"} and len(points) >= 2:
        return ((points[0], points[1]),)
    if name in {"rconst", "r2const", "aconst"} and len(points) >= 4:
        return ((points[0], points[1]), (points[2], points[3]))
    if name in {"angle3_const", "sinconst", "cosconst", "tanconst"} and len(points) >= 3:
        return ((points[0], points[1]), (points[1], points[2]))
    if name == "pconst" and len(points) >= 5:
        return _polygon_edges(points[1:-1])
    if name == "sconst" and len(points) >= 4:
        shape = points[0].casefold()
        boundary = points[1:-1]
        if shape == "circle":
            return ((boundary[0], boundary[1]),) if len(boundary) >= 2 else ()
        if shape == "sector" and len(boundary) >= 3:
            return ((boundary[1], boundary[0]), (boundary[1], boundary[2]))
        return _polygon_edges(boundary)
    if name == "trconst" and len(points) >= 7:
        return _triangle_edges(points[:3]) + _triangle_edges(points[3:6])
    if name in {"arc_measure_const", "arc_length_const"} and len(points) >= 4:
        center = points[0]
        return tuple((center, point) for point in points[1:-1])
    return ()


def _dsl_implied_segments(
    problem: Any,
    *,
    render: bool,
) -> list[tuple[str, str]]:
    """Collect explicit DSL edges for either precompilation or rendering."""

    segments: list[tuple[str, str]] = []
    statement_sources = list(getattr(problem, "assumptions", ()))
    # A construction sentence is an explicit geometric fact just like an
    # ``assume`` sentence.  In particular, ``c = midpoint c m n`` is stored
    # by the parser under ``constructions`` and must contribute CM, CN, and
    # MN to the rendered skeleton.  Looking only at assumptions silently
    # drops NC even though DDAR and the reasoning layer both know the
    # midpoint relation.
    for construction in getattr(problem, "constructions", ()):
        statement_sources.extend(getattr(construction, "sentences", ()) or ())
    for raw_tokens in statement_sources:
        tokens = tuple(str(token) for token in raw_tokens)
        if not tokens:
            continue
        predicate = tokens[0].casefold()
        points = tuple(_clean_point_name(token) for token in tokens[1:])
        if predicate not in PRECOMPILE_VISIBLE_SEGMENT_PREDICATES and not render:
            continue
        candidates: Collection[tuple[str, str]]
        if render and predicate in EXPLICIT_VISIBLE_SEGMENT_PREDICATES:
            candidates = visible_segments_for_predicate(predicate, points)
        elif predicate == "coll" and len(points) >= 3:
            candidates = combinations(points, 2)
        elif predicate in {"midp", "midpoint"} and len(points) >= 3:
            midpoint, left, right = points[:3]
            candidates = ((midpoint, left), (midpoint, right), (left, right))
        elif render:
            candidates = _dsl_constant_visible_segments(predicate, points)
        else:
            continue
        for first, second in candidates:
            if first and second and first != second:
                segments.append((first, second))
    return segments


def dsl_implied_visible_segments(problem: Any) -> list[tuple[str, str]]:
    """Return the conservative edge set safe to use before metric precompilation."""

    return _dsl_implied_segments(problem, render=False)


def dsl_implied_render_segments(problem: Any) -> list[tuple[str, str]]:
    """Return all edges implied by explicit DSL predicates and constants."""

    return _dsl_implied_segments(problem, render=True)


def merge_visible_segments(
    base_segments: Collection[tuple[str, str]],
    derived_segments: Collection[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Merge visual and DSL-implied edges while preserving input order."""

    merged: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for first, second in (*base_segments, *derived_segments):
        segment = (_clean_point_name(first), _clean_point_name(second))
        if not segment[0] or not segment[1] or segment[0] == segment[1]:
            continue
        key = tuple(sorted(segment, key=lambda name: (name.casefold(), name)))
        if key in seen:
            continue
        seen.add(key)
        merged.append(segment)
    return merged


def augment_visual_hints_from_problem(
    hints: VisualHints,
    problem: Any,
) -> VisualHints:
    """Add explicit DSL edges before problem precompilation."""

    return VisualHints(
        segments=merge_visible_segments(
            hints.segments,
            dsl_implied_visible_segments(problem),
        ),
        point_coords=dict(hints.point_coords),
    )


def augment_render_visual_hints_from_problem(
    hints: VisualHints,
    problem: Any,
) -> VisualHints:
    """Add the complete explicit DSL skeleton used by the renderer.

    This is intentionally separate from :func:`augment_visual_hints_from_problem`:
    the full explicit edge set is suitable for drawing, but feeding every such
    edge into metric precompilation can change coordinate optimization.
    """

    return VisualHints(
        segments=merge_visible_segments(
            hints.segments,
            dsl_implied_render_segments(problem),
        ),
        point_coords=dict(hints.point_coords),
    )


@dataclass(frozen=True)
class VisualHintsValidation:
    missing_points: tuple[str, ...]
    extra_points: tuple[str, ...]
    invalid_coordinate_points: tuple[str, ...]
    degenerate_segments: tuple[tuple[str, str], ...]
    segments_with_unknown_points: tuple[tuple[str, str], ...]

    @property
    def valid(self) -> bool:
        return not (
            self.missing_points
            or self.invalid_coordinate_points
            or self.degenerate_segments
            or self.segments_with_unknown_points
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["valid"] = self.valid
        return payload


def _clean_point_name(name: Any) -> str:
    return str(name).strip().split("@", 1)[0]


def _segment_from_instance(instance: Any) -> tuple[str, str] | None:
    if isinstance(instance, str):
        text = instance.strip()
        if not text:
            return None
        for separator in ("-", "_", ",", " "):
            if separator not in text:
                continue
            parts = [part.strip() for part in text.split(separator) if part.strip()]
            if len(parts) == 2:
                return _clean_point_name(parts[0]), _clean_point_name(parts[1])
        letters = [character for character in text if character.isalpha()]
        if len(letters) == 2:
            return letters[0], letters[1]
        return None
    if isinstance(instance, (list, tuple)) and len(instance) == 2:
        return _clean_point_name(instance[0]), _clean_point_name(instance[1])
    return None


def _xy_from_instance(instance: Any) -> tuple[float, float] | None:
    try:
        if isinstance(instance, dict):
            if "x" in instance and "y" in instance:
                return float(instance["x"]), float(instance["y"])
            for key in ("coord", "coords", "position"):
                if key in instance:
                    return _xy_from_instance(instance[key])
        elif isinstance(instance, (list, tuple)) and len(instance) >= 2:
            return float(instance[0]), float(instance[1])
    except (TypeError, ValueError):
        return None
    return None


def _point_coord_from_instance(instance: Any) -> tuple[str, tuple[float, float]] | None:
    if isinstance(instance, dict):
        raw_name = (
            instance.get("name")
            or instance.get("label")
            or instance.get("point")
            or instance.get("id")
        )
        xy = _xy_from_instance(instance)
        if raw_name is not None and xy is not None:
            return _clean_point_name(raw_name), xy
    elif isinstance(instance, (list, tuple)) and len(instance) >= 3:
        try:
            return _clean_point_name(instance[0]), (float(instance[1]), float(instance[2]))
        except (TypeError, ValueError):
            return None
    return None


def _visual_correction_payload(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    nested = payload.get("yolo_audit_correction")
    if isinstance(nested, Mapping):
        correction = nested.get("correction")
        if isinstance(correction, Mapping):
            return correction
        return nested
    correction = payload.get("correction")
    return correction if isinstance(correction, Mapping) else None


def _correction_pairs(value: Any) -> list[tuple[str, str]]:
    if isinstance(value, Mapping):
        return [(str(source), str(target)) for source, target in value.items()]
    if not isinstance(value, list):
        return []
    pairs: list[tuple[str, str]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        source = item.get("from") or item.get("source") or item.get("old")
        target = item.get("to") or item.get("target") or item.get("new")
        if source is not None and target is not None:
            pairs.append((str(source), str(target)))
    return pairs


def _correction_coordinates(value: Any) -> list[tuple[str, tuple[float, float]]]:
    if isinstance(value, Mapping):
        items = value.items()
    elif isinstance(value, list):
        items = (
            (
                item.get("name") or item.get("label") or item.get("point"),
                item,
            )
            for item in value
            if isinstance(item, Mapping)
        )
    else:
        return []
    coordinates: list[tuple[str, tuple[float, float]]] = []
    for name, value_like in items:
        if name is None:
            continue
        xy = _xy_from_instance(value_like)
        if xy is not None:
            coordinates.append((_clean_point_name(name), xy))
    return coordinates


def apply_visual_hint_corrections(
    hints: VisualHints,
    payload: Mapping[str, Any],
) -> VisualHints:
    """Apply trusted correction metadata embedded in a visual-hints payload."""

    correction = _visual_correction_payload(payload)
    if correction is None:
        return hints

    rename_map: dict[str, str] = {}
    for source, target in _correction_pairs(correction.get("point_renames")):
        source_name = _clean_point_name(source)
        target_name = _clean_point_name(target)
        if source_name and target_name:
            rename_map[source_name] = target_name
            rename_map[source_name.casefold()] = target_name

    def rename(name: Any) -> str:
        clean_name = _clean_point_name(name)
        return rename_map.get(clean_name, rename_map.get(clean_name.casefold(), clean_name))

    renamed_coords = {
        rename(name): coords for name, coords in hints.point_coords.items()
    }
    for name, xy in _correction_coordinates(
        correction.get("point_coordinate_overrides")
    ):
        renamed_coords[rename(name)] = xy

    def segment_key(segment: tuple[str, str]) -> tuple[str, str]:
        return tuple(sorted(segment, key=lambda name: (name.casefold(), name)))

    corrected_segments = [
        (rename(first), rename(second)) for first, second in hints.segments
    ]
    remove_keys = {
        segment_key((rename(first), rename(second)))
        for item in (correction.get("remove_visible_segments") or ())
        if (segment := _segment_from_instance(item)) is not None
        for first, second in (segment,)
    }
    corrected_segments = [
        segment for segment in corrected_segments if segment_key(segment) not in remove_keys
    ]
    additions = []
    for item in (correction.get("add_visible_segments") or ()):
        segment = _segment_from_instance(item)
        if segment is not None:
            additions.append((rename(segment[0]), rename(segment[1])))
    return VisualHints(
        segments=merge_visible_segments(corrected_segments, additions),
        point_coords=renamed_coords,
    )


def load_visual_hints(
    path: Path | None,
    *,
    apply_corrections: bool = False,
) -> VisualHints:
    """Load only the canonical root-level visual-hints fields.

    The input JSON may contain audit candidates, raw detector output, and
    correction metadata.  Corrections are ignored by default for compatibility;
    callers that own the rendering boundary can opt in with
    ``apply_corrections=True``.
    """

    if path is None:
        return VisualHints(segments=[], point_coords={})
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Visual-hints JSON must contain a root object")

    raw_segments = payload.get("line_instances", [])
    if not isinstance(raw_segments, list):
        raw_segments = []
    point_coords: dict[str, tuple[float, float]] = {}

    def add_point_coord(name: str, xy: tuple[float, float]) -> None:
        clean_name = _clean_point_name(name)
        if clean_name:
            point_coords[clean_name] = xy

    root_point_coords = payload.get("point_coords", {})
    if isinstance(root_point_coords, dict):
        for name, xy_like in root_point_coords.items():
            xy = _xy_from_instance(xy_like)
            if xy is not None:
                add_point_coord(str(name), xy)
    elif isinstance(root_point_coords, list):
        for instance in root_point_coords:
            parsed = _point_coord_from_instance(instance)
            if parsed is not None:
                add_point_coord(*parsed)

    segments: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for instance in raw_segments:
        segment = _segment_from_instance(instance)
        if segment is None:
            continue
        key = tuple(sorted(segment, key=lambda name: (name.lower(), name)))
        if key in seen:
            continue
        seen.add(key)
        segments.append(segment)
    hints = VisualHints(segments=segments, point_coords=point_coords)
    if apply_corrections:
        return apply_visual_hint_corrections(hints, payload)
    return hints


def canonicalize_visual_hints(
    hints: VisualHints,
    dsl_point_names: Collection[str],
    *,
    keep_unknown: bool = True,
) -> VisualHints:
    """Map detector labels onto the exact point names used by the DSL.

    Detector/OCR output commonly uses uppercase labels while the DSL may use
    lowercase (or vice versa).  Passing both spellings to the precompiler
    creates duplicate symbolic points; the detector-created duplicate has no
    numeric coordinate and later crashes the metric solver.  Prefer an exact
    DSL spelling, then use a case-insensitive match.  Unknown labels are left
    untouched by default so validation can report them to the caller.  The
    solver boundary can set ``keep_unknown=False`` to ignore detector-only
    points and segments that are not part of the DSL problem.
    """

    exact: dict[str, str] = {}
    folded: dict[str, str] = {}
    ambiguous: set[str] = set()
    for raw_name in dsl_point_names:
        name = _clean_point_name(raw_name)
        if not name:
            continue
        exact[name] = name
        key = name.casefold()
        previous = folded.get(key)
        if previous is not None and previous != name:
            ambiguous.add(key)
        else:
            folded[key] = name

    def canonical_name(raw_name: Any) -> str:
        clean_name = _clean_point_name(raw_name)
        if clean_name in exact:
            return exact[clean_name]
        key = clean_name.casefold()
        if key not in ambiguous and key in folded:
            return folded[key]
        return clean_name

    known_names = set(exact.values())

    canonical_coords: dict[str, tuple[float, float]] = {}
    coord_priority: dict[str, int] = {}
    for raw_name, xy in hints.point_coords.items():
        clean_name = _clean_point_name(raw_name)
        name = canonical_name(clean_name)
        if not name or (not keep_unknown and name not in known_names):
            continue
        # If both spellings occur, prefer the exact spelling from the DSL.
        priority = 0 if clean_name == name else 1
        if name not in canonical_coords or priority < coord_priority[name]:
            canonical_coords[name] = xy
            coord_priority[name] = priority

    canonical_segments: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_a, raw_b in hints.segments:
        segment = (canonical_name(raw_a), canonical_name(raw_b))
        if not keep_unknown and any(name not in known_names for name in segment):
            continue
        if not segment[0] or not segment[1] or segment[0] == segment[1]:
            canonical_segments.append(segment)
            continue
        key = tuple(sorted(segment, key=lambda name: (name.casefold(), name)))
        if key in seen:
            continue
        seen.add(key)
        canonical_segments.append(segment)

    return VisualHints(segments=canonical_segments, point_coords=canonical_coords)


def load_visible_segments(path: Path | None) -> list[tuple[str, str]]:
    return load_visual_hints(path).segments


def validate_visual_hints(
    hints: VisualHints,
    dsl_point_names: Collection[str],
) -> VisualHintsValidation:
    expected = {_clean_point_name(name) for name in dsl_point_names if _clean_point_name(name)}
    supplied = set(hints.point_coords)
    invalid_coordinates = tuple(
        sorted(
            name
            for name, (x, y) in hints.point_coords.items()
            if not (math.isfinite(x) and math.isfinite(y))
        )
    )
    degenerate: list[tuple[str, str]] = []
    unknown: list[tuple[str, str]] = []
    for segment in hints.segments:
        a, b = segment
        if not a or not b or a == b:
            degenerate.append(segment)
        if a not in expected or b not in expected:
            unknown.append(segment)
    return VisualHintsValidation(
        missing_points=tuple(sorted(expected - supplied)),
        extra_points=tuple(sorted(supplied - expected)),
        invalid_coordinate_points=invalid_coordinates,
        degenerate_segments=tuple(degenerate),
        segments_with_unknown_points=tuple(unknown),
    )
