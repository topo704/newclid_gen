"""Topology-driven area partitions.

This module deliberately consumes the *final* visible-segment closure on a
DependencyGraph.  The JSON visual hints are only an input to graph creation;
area reasoning must see the additional segments supplied by explicit
midpoint/collinearity/between facts as well.

The first implementation is intentionally conservative:

* faces are extracted from a planar straight-line graph rather than from all
  graph cycles;
* only simple (weakly) convex faces are accepted;
* regions are merged only across a complete shared boundary edge;
* numeric coordinates are used for embedding/validation, while returned
  relations remain explainable through the graph statements supplied by the
  caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2
from typing import TYPE_CHECKING, Iterable, Mapping

from newclid.dependencies.symbols import Point

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


_EPS = 1e-8


def _edge_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


def _cycle_key(cycle: Iterable[str]) -> tuple[str, ...]:
    values = tuple(cycle)
    if not values:
        return tuple()
    variants: list[tuple[str, ...]] = []
    for base in (values, tuple(reversed(values))):
        for offset in range(len(base)):
            variants.append(base[offset:] + base[:offset])
    return min(variants)


def canonical_region_cycle(cycle: Iterable[str]) -> tuple[str, ...]:
    """Return a rotation/reversal invariant key for a polygon boundary."""

    return _cycle_key(cycle)


def _signed_area(cycle: tuple[str, ...], coords: Mapping[str, tuple[float, float]]) -> float:
    total = 0.0
    for index, name in enumerate(cycle):
        x0, y0 = coords[name]
        x1, y1 = coords[cycle[(index + 1) % len(cycle)]]
        total += x0 * y1 - x1 * y0
    return total / 2.0


def _cross(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])


def _on_segment(
    a: tuple[float, float],
    p: tuple[float, float],
    b: tuple[float, float],
    tolerance: float = 2e-6,
) -> bool:
    if abs((p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])) > tolerance:
        return False
    return (
        min(a[0], b[0]) - tolerance <= p[0] <= max(a[0], b[0]) + tolerance
        and min(a[1], b[1]) - tolerance <= p[1] <= max(a[1], b[1]) + tolerance
    )


def _between_parameter(
    a: tuple[float, float],
    p: tuple[float, float],
    b: tuple[float, float],
) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    denominator = dx * dx + dy * dy
    if denominator <= _EPS:
        return 0.0
    return ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / denominator


def _proper_or_touching_intersection(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """Return whether two closed segments intersect, including endpoints."""

    def orientation(
        p: tuple[float, float],
        q: tuple[float, float],
        r: tuple[float, float],
    ) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = orientation(a, b, c)
    o2 = orientation(a, b, d)
    o3 = orientation(c, d, a)
    o4 = orientation(c, d, b)
    if abs(o1) <= _EPS and _on_segment(a, c, b):
        return True
    if abs(o2) <= _EPS and _on_segment(a, d, b):
        return True
    if abs(o3) <= _EPS and _on_segment(c, a, d):
        return True
    if abs(o4) <= _EPS and _on_segment(c, b, d):
        return True
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def _remove_collinear_vertices(
    cycle: tuple[str, ...],
    coords: Mapping[str, tuple[float, float]],
) -> tuple[str, ...]:
    if len(cycle) <= 3:
        return cycle
    current = list(cycle)
    changed = True
    while changed and len(current) > 3:
        changed = False
        for index in range(len(current)):
            a = coords[current[index - 1]]
            b = coords[current[index]]
            c = coords[current[(index + 1) % len(current)]]
            if abs(_cross(a, b, c)) <= 2e-6 and _on_segment(a, b, c):
                del current[index]
                changed = True
                break
    return tuple(current)


def _is_simple_cycle(
    cycle: tuple[str, ...],
    coords: Mapping[str, tuple[float, float]],
) -> bool:
    if len(cycle) < 3 or len(set(cycle)) != len(cycle):
        return False
    edges = [
        (cycle[index], cycle[(index + 1) % len(cycle)])
        for index in range(len(cycle))
    ]
    for i, (a_name, b_name) in enumerate(edges):
        for j in range(i + 1, len(edges)):
            c_name, d_name = edges[j]
            if len({a_name, b_name, c_name, d_name}) < 4:
                continue
            if _proper_or_touching_intersection(
                coords[a_name], coords[b_name], coords[c_name], coords[d_name]
            ):
                return False
    return True


def _is_convex_cycle(
    cycle: tuple[str, ...],
    coords: Mapping[str, tuple[float, float]],
) -> bool:
    if len(cycle) < 3 or not _is_simple_cycle(cycle, coords):
        return False
    signs: list[int] = []
    for index in range(len(cycle)):
        value = _cross(
            coords[cycle[index - 1]],
            coords[cycle[index]],
            coords[cycle[(index + 1) % len(cycle)]],
        )
        if abs(value) <= _EPS:
            continue
        signs.append(1 if value > 0 else -1)
    return bool(signs) and all(value == signs[0] for value in signs)


@dataclass(frozen=True)
class ConvexAreaRegion:
    """A canonical simple convex region in the final segment arrangement."""

    vertices: tuple[str, ...]
    level: int
    base_faces: tuple[tuple[str, ...], ...]

    @property
    def key(self) -> tuple[str, ...]:
        return _cycle_key(self.vertices)


@dataclass(frozen=True)
class AreaTopologyRelation:
    parent: ConvexAreaRegion
    children: tuple[ConvexAreaRegion, ...]
    rule_name: str


@dataclass(frozen=True)
class AreaTopologySnapshot:
    atomic_edges: tuple[tuple[str, str], ...]
    faces: tuple[ConvexAreaRegion, ...]
    regions: tuple[ConvexAreaRegion, ...]
    relations: tuple[AreaTopologyRelation, ...]
    rejected_cycles: tuple[tuple[str, ...], ...] = tuple()


def _point_coordinates(
    dep_graph: "DependencyGraph",
    names: set[str] | None,
) -> dict[str, tuple[float, float]]:
    result: dict[str, tuple[float, float]] = {}
    for point in dep_graph.symbols_graph.nodes_of_type(Point):
        if names is not None and point.name not in names:
            continue
        try:
            if not hasattr(point, "num"):
                continue
            result[point.name] = (float(point.num.x), float(point.num.y))
        except Exception:
            continue
    return result


def _atomic_edges(
    dep_graph: "DependencyGraph",
    coords: Mapping[str, tuple[float, float]],
) -> set[tuple[str, str]]:
    """Split the final visible support into consecutive point-to-point edges."""

    all_names = set(coords)
    result: set[tuple[str, str]] = set()
    for raw_a, raw_b in getattr(dep_graph, "visible_segments", set()):
        a, b = str(raw_a), str(raw_b)
        if a not in coords or b not in coords or a == b:
            continue
        points_on_segment = [
            name
            for name in all_names
            if _on_segment(coords[a], coords[name], coords[b])
        ]
        points_on_segment.sort(
            key=lambda name: _between_parameter(coords[a], coords[name], coords[b])
        )
        for left, right in zip(points_on_segment, points_on_segment[1:]):
            if left != right:
                result.add(_edge_key(left, right))
    return result


def _extract_faces(
    edges: set[tuple[str, str]],
    coords: Mapping[str, tuple[float, float]],
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
    adjacency: dict[str, set[str]] = {name: set() for name in coords}
    for a, b in edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    ordered_neighbors: dict[str, list[str]] = {}
    for vertex, neighbors in adjacency.items():
        x0, y0 = coords[vertex]
        ordered_neighbors[vertex] = sorted(
            neighbors,
            key=lambda other: atan2(coords[other][1] - y0, coords[other][0] - x0),
        )

    directed_edges = {(a, b) for a, b in edges} | {(b, a) for a, b in edges}
    visited: set[tuple[str, str]] = set()
    cycles: dict[tuple[str, ...], tuple[str, ...]] = {}
    for start in sorted(directed_edges):
        if start in visited:
            continue
        current = start
        path: list[str] = []
        local_seen: set[tuple[str, str]] = set()
        valid = True
        while current not in local_seen:
            local_seen.add(current)
            visited.add(current)
            origin, target = current
            path.append(origin)
            neighbors = ordered_neighbors.get(target, [])
            if origin not in neighbors or not neighbors:
                valid = False
                break
            index = neighbors.index(origin)
            next_vertex = neighbors[(index - 1) % len(neighbors)]
            current = (target, next_vertex)
        if not valid or current != start or len(path) < 3:
            continue
        cycle = tuple(path)
        key = _cycle_key(cycle)
        if key not in cycles:
            cycles[key] = cycle

    positive: list[tuple[str, ...]] = []
    rejected: list[tuple[str, ...]] = []
    for cycle in cycles.values():
        simplified = _remove_collinear_vertices(cycle, coords)
        area = _signed_area(simplified, coords)
        # The negative cycle is the unbounded exterior face for a connected
        # planar embedding; keep only bounded positive faces.
        if area <= _EPS:
            continue
        if _is_convex_cycle(simplified, coords):
            positive.append(simplified)
        else:
            rejected.append(simplified)
    return positive, rejected


def _merge_cycles(
    left: ConvexAreaRegion,
    right: ConvexAreaRegion,
    coords: Mapping[str, tuple[float, float]],
) -> tuple[str, ...] | None:
    left_edges = {
        _edge_key(left.vertices[i], left.vertices[(i + 1) % len(left.vertices)])
        for i in range(len(left.vertices))
    }
    right_edges = {
        _edge_key(right.vertices[i], right.vertices[(i + 1) % len(right.vertices)])
        for i in range(len(right.vertices))
    }
    shared = left_edges & right_edges
    if len(shared) != 1:
        return None
    shared_edge = next(iter(shared))

    # The union boundary consists of all boundary edges except the shared
    # edge.  A degree-two walk reconstructs its single outer cycle.
    boundary_edges = (left_edges | right_edges) - {shared_edge}
    adjacency: dict[str, list[str]] = {}
    for a, b in boundary_edges:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        return None

    start = min(adjacency)
    cycle = [start]
    previous: str | None = None
    current = start
    while True:
        candidates = adjacency[current]
        next_vertex = candidates[0] if candidates[0] != previous else candidates[1]
        if next_vertex == start:
            break
        if next_vertex in cycle:
            return None
        cycle.append(next_vertex)
        previous, current = current, next_vertex
        if len(cycle) > len(adjacency):
            return None

    simplified = _remove_collinear_vertices(tuple(cycle), coords)
    if not _is_convex_cycle(simplified, coords):
        return None
    return simplified


def build_area_topology(
    dep_graph: "DependencyGraph",
    *,
    relevant_names: set[str] | None = None,
    max_region_vertices: int = 8,
    max_regions: int = 256,
) -> AreaTopologySnapshot:
    """Build minimal convex faces and their bounded merge closure."""

    coords = _point_coordinates(dep_graph, relevant_names)
    edges = _atomic_edges(dep_graph, coords)
    raw_faces, rejected = _extract_faces(edges, coords)
    face_regions = [
        ConvexAreaRegion(
            vertices=tuple(face),
            level=1,
            base_faces=(_cycle_key(face),),
        )
        for face in raw_faces
    ]
    face_regions.sort(key=lambda region: region.key)

    regions: dict[tuple[str, ...], ConvexAreaRegion] = {
        region.key: region for region in face_regions
    }
    relations: dict[tuple[tuple[str, ...], tuple[tuple[str, ...], ...]], AreaTopologyRelation] = {}
    attempted_pairs: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    frontier = list(face_regions)
    while frontier and len(regions) < max_regions:
        current = frontier.pop(0)
        existing = list(regions.values())
        for other in existing:
            if current.key == other.key:
                continue
            pair_key = tuple(sorted((current.key, other.key)))
            if pair_key in attempted_pairs:
                continue
            attempted_pairs.add(pair_key)
            if len(set(current.vertices) | set(other.vertices)) > max_region_vertices:
                continue
            merged_cycle = _merge_cycles(current, other, coords)
            if merged_cycle is None:
                continue
            base_faces = tuple(sorted(set(current.base_faces + other.base_faces)))
            merged = ConvexAreaRegion(
                vertices=merged_cycle,
                level=max(current.level, other.level) + 1,
                base_faces=base_faces,
            )
            relation_key = (merged.key, tuple(sorted((current.key, other.key))))
            if relation_key not in relations:
                relations[relation_key] = AreaTopologyRelation(
                    parent=merged,
                    children=(current, other),
                    rule_name="convex_face_merge",
                )
            if merged.key not in regions:
                regions[merged.key] = merged
                frontier.append(merged)
            elif regions[merged.key].level > merged.level:
                regions[merged.key] = merged

    # Preserve a direct partition relation for every composite region.  The
    # pairwise merge relations explain how the region was assembled; this
    # direct relation is the useful flattened equation for the area solver.
    face_by_key = {face.key: face for face in face_regions}
    for region in list(regions.values()):
        if len(region.base_faces) < 3:
            continue
        children = tuple(
            face_by_key[face_key]
            for face_key in region.base_faces
            if face_key in face_by_key
        )
        if len(children) != len(region.base_faces):
            continue
        relation_key = (region.key, tuple(sorted(child.key for child in children)))
        relations.setdefault(
            relation_key,
            AreaTopologyRelation(
                parent=region,
                children=children,
                rule_name="convex_face_partition",
            ),
        )

    return AreaTopologySnapshot(
        atomic_edges=tuple(sorted(edges)),
        faces=tuple(face_regions),
        regions=tuple(sorted(regions.values(), key=lambda region: (region.level, region.key))),
        relations=tuple(
            sorted(
                relations.values(),
                key=lambda relation: (
                    relation.parent.level,
                    relation.parent.key,
                    tuple(child.key for child in relation.children),
                ),
            )
        ),
        rejected_cycles=tuple(sorted(rejected)),
    )
