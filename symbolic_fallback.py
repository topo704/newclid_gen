from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection, Mapping

from newclid.numerical.geometries import PointNum

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.proof import ProofState
    from newclid.statement import Statement


TOPOLOGY_PREDICATES: frozenset[str] = frozenset(
    {
        "ncoll",
        "sameclock",
        "between",
        "same_ray",
        "opp_ray",
        "same_side_line",
        "opp_side_line",
        "sameside",
        "nsameside",
    }
)

# The SFT-safe coordinate authority is deliberately narrower than the full
# topology vocabulary.  It describes only point order, ray direction and
# triangle orientation in the supplied diagram.
TRUSTED_COORDINATE_TOPOLOGY_PREDICATES: frozenset[str] = frozenset(
    {"between", "same_ray", "opp_ray", "sameclock"}
)


@dataclass(frozen=True)
class SymbolicFallbackConfig:
    enabled: bool = False
    prior_json: str | Path | None = None
    point_coords: Mapping[str, Any] | None = None
    topology_tolerance: float = 1e-2


@dataclass(frozen=True)
class CoordinatePriorReport:
    available_count: int
    applied_count: int
    explicit_coordinate_count: int
    missing_points: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        total = self.applied_count + len(self.missing_points)
        payload["coverage_rate"] = self.applied_count / total if total else 0.0
        return payload


def is_topology_statement(statement: "Statement") -> bool:
    return statement.predicate.NAME in TOPOLOGY_PREDICATES


def trusted_coordinate_topology_statement(statement: "Statement") -> bool:
    """Return whether ``statement`` may cite audited input coordinates.

    This must never become a general numerical-proof escape hatch: every
    point must have had an explicit coordinate in the original DSL and the
    predicate must be an allowed topology predicate.  In particular, numeric
    eqratio/eqangle/simtri candidates and constructed auxiliary points remain
    ineligible.
    """

    dep_graph = statement.dep_graph
    if not bool(getattr(dep_graph, "trusted_coordinate_topology_enabled", False)):
        return False
    if statement.predicate.NAME not in TRUSTED_COORDINATE_TOPOLOGY_PREDICATES:
        return False
    trusted_names = {
        str(name).lower()
        for name in getattr(dep_graph, "trusted_coordinate_topology_point_names", set())
    }
    point_names = {
        str(getattr(point, "name", "")).lower()
        for point in statement.args
        if getattr(point, "name", None) is not None
    }
    if not point_names or not point_names <= trusted_names:
        return False
    try:
        if not statement.check_numerical():
            return False
    except Exception:
        return False
    dep_graph.trusted_coordinate_topology_statements.add(statement.to_str())
    return True


def fallback_correctness_policy_enabled(dep_graph: "DependencyGraph") -> bool:
    """Return whether fallback-only conservative solver semantics are active."""
    return bool(getattr(dep_graph, "symbolic_fallback_mode", False))


def explicit_coordinate_point_names(problem: Any) -> set[str]:
    names: set[str] = set()
    for construction in problem.constructions:
        for point_token in construction.points:
            if "@" in point_token:
                names.add(point_token.split("@", 1)[0])
    return names


def load_coordinate_priors(
    prior_json: str | Path | None,
    problem_name: str,
) -> dict[str, tuple[float, float]]:
    if not prior_json:
        return {}
    path = Path(prior_json)
    if not path.exists():
        return {}
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if isinstance(payload, dict) and problem_name in payload:
        payload = payload[problem_name]
    if isinstance(payload, dict):
        for key in ("normalized_point_positions", "point_positions", "points"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                payload = nested
                break
    if not isinstance(payload, dict):
        return {}

    return normalize_coordinate_priors(payload)


def normalize_coordinate_priors(
    payload: Mapping[str, Any] | None,
) -> dict[str, tuple[float, float]]:
    if not payload:
        return {}

    priors: dict[str, tuple[float, float]] = {}
    for raw_name, raw_position in payload.items():
        if isinstance(raw_position, dict):
            raw_position = (raw_position.get("x"), raw_position.get("y"))
        if not isinstance(raw_position, (list, tuple)) or len(raw_position) < 2:
            continue
        try:
            position = (float(raw_position[0]), float(raw_position[1]))
        except (TypeError, ValueError):
            continue
        name = str(raw_name)
        priors[name] = position
        priors[name.lower()] = position
    return priors


def apply_coordinate_priors(
    proof: "ProofState",
    priors: dict[str, tuple[float, float]],
    *,
    explicit_point_names: Collection[str] = (),
) -> CoordinatePriorReport:
    from newclid.dependencies.symbols import Point

    explicit = set(explicit_point_names)
    applied = 0
    missing: list[str] = []
    for point in proof.symbols_graph.nodes_of_type(Point):
        if point.name in explicit:
            continue
        prior = priors.get(point.name) or priors.get(point.name.lower())
        if prior is None:
            missing.append(point.name)
            continue
        point.num = PointNum(*prior)
        applied += 1
    return CoordinatePriorReport(
        available_count=len({name.lower() for name in priors}),
        applied_count=applied,
        explicit_coordinate_count=len(explicit),
        missing_points=tuple(sorted(missing)),
    )


def _point_num(point: Any) -> Any | None:
    num = getattr(point, "num", None)
    if num is None or not hasattr(num, "x") or not hasattr(num, "y"):
        return None
    return num


def _cross(a: Any, b: Any, c: Any) -> float:
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def _dot_from_vertex(a: Any, vertex: Any, b: Any) -> float:
    return (a.x - vertex.x) * (b.x - vertex.x) + (
        a.y - vertex.y
    ) * (b.y - vertex.y)


def _coordinate_scale(*points: Any) -> float:
    return max(
        1.0,
        *(abs(value) for point in points for value in (point.x, point.y)),
    )


def _nonzero_sign(value: float, tolerance: float) -> int | None:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return None


def _has_collinear_fact(statement: "Statement", points: tuple[Any, Any, Any]) -> bool:
    names = {point.name for point in points}
    return any(
        known.predicate.NAME == "coll"
        and names.issubset({point.name for point in known.args})
        for known in statement.dep_graph.hyper_graph
    )


def _record_topology_result(statement: "Statement", *, accepted: bool) -> None:
    dep_graph = statement.dep_graph
    dep_graph.lazy_topology_checked_count += 1
    if accepted:
        dep_graph.lazy_topology_accepted_count += 1
    else:
        dep_graph.lazy_topology_rejected_count += 1
        dep_graph.lazy_topology_rejected_statements.add(statement.to_str())


def topology_statement_ok(
    statement: "Statement",
    *,
    record: bool = True,
) -> bool:
    if not is_topology_statement(statement):
        return False
    if statement in statement.dep_graph.hyper_graph:
        return True

    tolerance = float(statement.dep_graph.symbolic_fallback_topology_tolerance)
    name = statement.predicate.NAME
    args = statement.args
    ok = False

    if name == "ncoll":
        nums = tuple(_point_num(point) for point in args[:3])
        if all(num is not None for num in nums):
            scale = _coordinate_scale(*nums)
            ok = abs(_cross(*nums)) > tolerance * scale * scale
    elif name in {"between", "same_ray", "opp_ray"}:
        a, vertex, b = args[:3]
        nums = tuple(_point_num(point) for point in (a, vertex, b))
        if all(num is not None for num in nums) and _has_collinear_fact(
            statement, (a, vertex, b)
        ):
            dot = _dot_from_vertex(*nums)
            dot_tolerance = tolerance * _coordinate_scale(*nums) ** 2
            if name == "between":
                left_distance2 = (nums[0].x - nums[1].x) ** 2 + (
                    nums[0].y - nums[1].y
                ) ** 2
                right_distance2 = (nums[2].x - nums[1].x) ** 2 + (
                    nums[2].y - nums[1].y
                ) ** 2
                ok = (
                    left_distance2 > dot_tolerance
                    and right_distance2 > dot_tolerance
                    and dot <= dot_tolerance
                )
            else:
                sign = _nonzero_sign(dot, dot_tolerance)
                ok = (name == "same_ray" and sign == 1) or (
                    name == "opp_ray" and sign == -1
                )
    elif name == "sameclock":
        nums = tuple(_point_num(point) for point in args[:6])
        if all(num is not None for num in nums):
            left = _cross(*nums[:3])
            right = _cross(*nums[3:6])
            scale = max(
                _coordinate_scale(*nums[:3]),
                _coordinate_scale(*nums[3:6]),
            )
            left_sign = _nonzero_sign(left, tolerance * scale * scale)
            right_sign = _nonzero_sign(right, tolerance * scale * scale)
            ok = left_sign is not None and left_sign == right_sign
    elif name in {"same_side_line", "opp_side_line"}:
        a, b, c, d = args[:4]
        nums = tuple(_point_num(point) for point in (a, b, c, d))
        if all(num is not None for num in nums):
            an, bn, cn, dn = nums
            scale = _coordinate_scale(*nums)
            left_sign = _nonzero_sign(
                _cross(cn, dn, an), tolerance * scale * scale
            )
            right_sign = _nonzero_sign(
                _cross(cn, dn, bn), tolerance * scale * scale
            )
            ok = left_sign is not None and right_sign is not None and (
                (name == "same_side_line" and left_sign == right_sign)
                or (name == "opp_side_line" and left_sign != right_sign)
            )
    elif name in {"sameside", "nsameside"}:
        nums = tuple(_point_num(point) for point in args[:6])
        if all(num is not None for num in nums):
            left = _dot_from_vertex(nums[1], nums[0], nums[2])
            right = _dot_from_vertex(nums[4], nums[3], nums[5])
            scale = _coordinate_scale(*nums)
            left_sign = _nonzero_sign(left, tolerance * scale * scale)
            right_sign = _nonzero_sign(right, tolerance * scale * scale)
            ok = left_sign is not None and right_sign is not None and (
                (name == "sameside" and left_sign == right_sign)
                or (name == "nsameside" and left_sign != right_sign)
            )

    if record:
        _record_topology_result(statement, accepted=ok)
    return ok


def ensure_lazy_topology_statement(
    statement: "Statement",
    *,
    reason: str,
    why: tuple["Statement", ...] = (),
) -> bool:
    if statement in statement.dep_graph.hyper_graph:
        return True
    if not topology_statement_ok(statement):
        return False

    from newclid.dependencies.dependency import Dependency

    Dependency.mk(statement, reason, why).add(skip_numerical_check=True)
    statement.dep_graph.lazy_topology_cached_count += 1
    return True


def fallback_debug_report(dep_graph: "DependencyGraph") -> dict[str, Any]:
    return {
        "build_mode": "symbolic_fallback",
        "coordinate_prior": dict(dep_graph.symbolic_fallback_prior_report),
        "lazy_topology_checked": dep_graph.lazy_topology_checked_count,
        "lazy_topology_accepted": dep_graph.lazy_topology_accepted_count,
        "lazy_topology_rejected": dep_graph.lazy_topology_rejected_count,
        "lazy_topology_cached": dep_graph.lazy_topology_cached_count,
        "lazy_topology_rejected_statements": sorted(
            dep_graph.lazy_topology_rejected_statements
        ),
    }
