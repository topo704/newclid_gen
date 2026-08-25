from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import TYPE_CHECKING, Iterable

from newclid.dependencies.dependency import Dependency, NUMERICAL_CHECK
from newclid.dependencies.symbols import Point

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.statement import Statement


@dataclass(frozen=True)
class _LineSupportGroup:
    names: frozenset[str]
    support: tuple["Statement", ...]


@dataclass(frozen=True)
class _LineRelationRecord:
    stmt: "Statement"
    left_names: frozenset[str]
    right_names: frozenset[str]


@dataclass(frozen=True)
class ParallelBaseHeightWitness:
    start: Point
    end: Point
    dependencies: tuple["Statement", ...]
    parallel: "Statement"
    perpendicular: "Statement"


@dataclass(frozen=True)
class SharedVertexPerpWitness:
    """A strict pair of perpendicular line clusters meeting at one named point."""

    left: Point
    vertex: Point
    right: Point
    perpendicular: "Statement"
    dependencies: tuple["Statement", ...]
    left_leg_visible: bool
    right_leg_visible: bool
    hypotenuse_visible: bool


@dataclass(frozen=True)
class TriangleHeightWitness:
    """A strict named altitude obtained from two perpendicular line clusters."""

    base0: Point
    base1: Point
    vertex: Point
    foot: Point
    perpendicular: "Statement"
    dependencies: tuple["Statement", ...]
    foot_is_endpoint: bool


@dataclass
class LineRelationIndex:
    signature: tuple[tuple[str, int], ...]
    groups: tuple[_LineSupportGroup, ...]
    relation_records: dict[str, tuple[_LineRelationRecord, ...]]
    support_cache: dict[
        tuple[str, str], dict[str, tuple[Point, tuple["Statement", ...]]]
    ]
    candidate_cache: dict[str, tuple[tuple[str, str, str, str], ...]]

    def collect_support_points(
        self,
        dep_graph: "DependencyGraph",
        a: Point,
        b: Point,
    ) -> dict[str, tuple[Point, tuple["Statement", ...]]]:
        key = tuple(sorted((a.name, b.name)))
        cached = self.support_cache.get(key)
        if cached is not None:
            return cached
        support = _collect_strict_line_support_points_from_groups(
            dep_graph, a, b, list(self.groups)
        )
        self.support_cache[key] = support
        return support

    def support_names(
        self,
        dep_graph: "DependencyGraph",
        a: Point,
        b: Point,
    ) -> frozenset[str]:
        return frozenset(self.collect_support_points(dep_graph, a, b).keys())

    def iter_relation_candidates(
        self,
        dep_graph: "DependencyGraph",
        predicate_name: str,
    ) -> tuple[tuple[str, str, str, str], ...]:
        cached = self.candidate_cache.get(predicate_name)
        if cached is not None:
            return cached
        if predicate_name not in {"perp", "para"}:
            raise ValueError(
                f"Unsupported strict line relation candidate: {predicate_name}"
            )
        from newclid.statement import Statement

        seen: set[tuple[str, str, str, str]] = set()
        for record in self.relation_records.get(predicate_name, ()):
            left = sorted(record.left_names)
            right = sorted(record.right_names)
            if len(left) < 2 or len(right) < 2:
                continue
            for a_name, b_name in itertools.combinations(left, 2):
                for c_name, d_name in itertools.combinations(right, 2):
                    stmt = Statement.from_tokens(
                        (predicate_name, a_name, b_name, c_name, d_name),
                        dep_graph,
                    )
                    if stmt is None:
                        continue
                    seen.add(tuple(point.name for point in stmt.args[:4]))
        result = tuple(sorted(seen))
        self.candidate_cache[predicate_name] = result
        return result


_SHARED_VERTEX_PERP_ALIAS_REASON = "LineRelationAlias[perp_shared_vertex]"


def _strip_point_name(value: object) -> str:
    if isinstance(value, Point):
        return value.name
    return str(value).split("@", 1)[0]


def _statement_dependency(stmt: "Statement") -> Dependency | None:
    dep_graph = stmt.dep_graph
    dep = dep_graph.hyper_graph.get(stmt)
    if dep is not None:
        return dep
    try:
        return stmt.predicate.why(stmt)
    except Exception:
        return None


def _dependency_leaf_reasons(
    dep_graph: "DependencyGraph",
    dep: Dependency,
    memo: dict["Statement", set[str]],
) -> set[str]:
    if dep.statement in getattr(dep_graph, "explicit_premise_statements", set()):
        return {"Premise"}
    cached = memo.get(dep.statement)
    if cached is not None:
        return cached
    if not dep.why:
        reasons = {str(dep.reason)}
        memo[dep.statement] = reasons
        return reasons
    reasons: set[str] = set()
    memo[dep.statement] = reasons
    for premise in dep.why:
        premise_dep = dep_graph.hyper_graph.get(premise)
        if premise_dep is None:
            premise_dep = _statement_dependency(premise)
        if premise_dep is None:
            continue
        reasons |= _dependency_leaf_reasons(dep_graph, premise_dep, memo)
    memo[dep.statement] = reasons
    return reasons


def _is_strict_statement(stmt: "Statement") -> bool:
    if stmt in getattr(stmt.dep_graph, "explicit_premise_statements", set()):
        return True
    dep = _statement_dependency(stmt)
    if dep is None:
        return False
    leaf_reasons = _dependency_leaf_reasons(stmt.dep_graph, dep, {})
    if not leaf_reasons:
        return True
    return NUMERICAL_CHECK not in leaf_reasons


def is_strict_statement(stmt: "Statement") -> bool:
    return _is_strict_statement(stmt)


def _is_strict_line_relation_statement(stmt: "Statement") -> bool:
    if _is_strict_statement(stmt):
        return True
    if stmt.predicate.NAME != "perp":
        return False
    return stmt in getattr(stmt.dep_graph, "metric_verified_perp_statements", set())


def _materialize_strict_coll(
    dep_graph: "DependencyGraph",
    a_name: str,
    b_name: str,
    c_name: str,
) -> "Statement" | None:
    from newclid.statement import Statement

    stmt = Statement.from_tokens(("coll", a_name, b_name, c_name), dep_graph)
    if stmt is None:
        return None
    dep = _statement_dependency(stmt)
    if dep is None:
        return None
    leaf_reasons = _dependency_leaf_reasons(dep_graph, dep, {})
    if leaf_reasons and NUMERICAL_CHECK in leaf_reasons:
        return None
    if stmt not in dep_graph.hyper_graph:
        try:
            dep.add(skip_numerical_check=True)
        except Exception:
            return None
    return stmt


def _construction_groups(dep_graph: "DependencyGraph") -> list[_LineSupportGroup]:
    groups: list[_LineSupportGroup] = []
    seen_clauses: set[int] = set()
    for point in dep_graph.symbols_graph.nodes_of_type(Point):
        clause = getattr(point, "clause", None)
        if clause is None:
            continue
        clause_id = id(clause)
        if clause_id in seen_clauses:
            continue
        seen_clauses.add(clause_id)
        for sentence in clause.sentences:
            if not sentence:
                continue
            tag = sentence[0]
            args = tuple(_strip_point_name(token) for token in sentence[1:])
            if tag == "on_line" and len(args) >= 3:
                names = args[:3]
            elif tag == "midpoint" and len(args) >= 3:
                names = args[:3]
            else:
                continue
            coll_stmt = _materialize_strict_coll(dep_graph, *names)
            support = (coll_stmt,) if coll_stmt is not None else tuple()
            groups.append(_LineSupportGroup(frozenset(names), support))
    return groups


def _graph_groups(dep_graph: "DependencyGraph") -> list[_LineSupportGroup]:
    groups: list[_LineSupportGroup] = []
    for stmt in tuple(dep_graph.hyper_graph.keys()):
        if stmt.predicate.NAME == "coll" and len(stmt.args) >= 3 and _is_strict_statement(stmt):
            names = tuple(point.name for point in stmt.args)
            groups.append(_LineSupportGroup(frozenset(names), (stmt,)))
        elif stmt.predicate.NAME == "midp" and len(stmt.args) >= 3 and _is_strict_statement(stmt):
            m, a, b = stmt.args[:3]
            groups.append(_LineSupportGroup(frozenset((m.name, a.name, b.name)), (stmt,)))
    return groups


def _merge_groups(groups: Iterable[_LineSupportGroup]) -> list[_LineSupportGroup]:
    merged = [
        (set(group.names), tuple(sorted(set(group.support), key=repr)))
        for group in groups
        if len(group.names) >= 3
    ]
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(merged):
            j = i + 1
            while j < len(merged):
                if len(merged[i][0] & merged[j][0]) >= 2:
                    merged[i] = (
                        merged[i][0] | merged[j][0],
                        tuple(sorted(set(merged[i][1]) | set(merged[j][1]), key=repr)),
                    )
                    del merged[j]
                    changed = True
                else:
                    j += 1
            i += 1
    return [
        _LineSupportGroup(frozenset(names), support)
        for names, support in merged
        if len(names) >= 3
    ]


def _merged_strict_line_support_groups(
    dep_graph: "DependencyGraph",
) -> list[_LineSupportGroup]:
    return _merge_groups(_graph_groups(dep_graph) + _construction_groups(dep_graph))


def _line_relation_index_signature(
    dep_graph: "DependencyGraph",
) -> tuple[tuple[str, int], ...]:
    epochs = getattr(dep_graph, "change_epoch_by_key", {})
    return tuple(
        (key, int(epochs.get(key, 0)))
        for key in ("line", "line_relation")
    )


def _relation_pair_key(
    predicate_name: str,
    left_names: frozenset[str],
    right_names: frozenset[str],
) -> tuple[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    left = tuple(sorted(left_names))
    right = tuple(sorted(right_names))
    if right < left:
        left, right = right, left
    return predicate_name, (left, right)


def _build_line_relation_index(dep_graph: "DependencyGraph") -> LineRelationIndex:
    groups = tuple(_merged_strict_line_support_groups(dep_graph))
    index = LineRelationIndex(
        signature=(),
        groups=groups,
        relation_records={"perp": tuple(), "para": tuple()},
        support_cache={},
        candidate_cache={},
    )
    records: dict[str, list[_LineRelationRecord]] = {"perp": [], "para": []}
    seen: set[tuple[str, tuple[tuple[str, ...], tuple[str, ...]]]] = set()
    for stmt in tuple(dep_graph.hyper_graph.keys()):
        name = stmt.predicate.NAME
        if name not in {"perp", "para"} or len(stmt.args) < 4:
            continue
        if not _is_strict_line_relation_statement(stmt):
            continue
        a, b, c, d = stmt.args[:4]
        left_names = index.support_names(dep_graph, a, b)
        right_names = index.support_names(dep_graph, c, d)
        if len(left_names) < 2 or len(right_names) < 2:
            continue
        if left_names == right_names:
            continue
        key = _relation_pair_key(name, left_names, right_names)
        if key in seen:
            continue
        seen.add(key)
        records[name].append(_LineRelationRecord(stmt, left_names, right_names))
    index.relation_records = {
        name: tuple(sorted(values, key=lambda record: repr(record.stmt)))
        for name, values in records.items()
    }
    return index


def get_line_relation_index(dep_graph: "DependencyGraph") -> LineRelationIndex:
    signature = _line_relation_index_signature(dep_graph)
    cached = getattr(dep_graph, "_line_relation_index", None)
    cached_signature = getattr(dep_graph, "_line_relation_index_signature", None)
    if cached is not None and cached_signature == signature:
        return cached
    index = _build_line_relation_index(dep_graph)
    # Building can materialize strict construction collinearities, so capture
    # the post-build signature.
    signature = _line_relation_index_signature(dep_graph)
    index.signature = signature
    dep_graph._line_relation_index = index
    dep_graph._line_relation_index_signature = signature
    return index


def _collect_strict_line_support_points_from_groups(
    dep_graph: "DependencyGraph",
    a: Point,
    b: Point,
    merged_groups: list[_LineSupportGroup],
) -> dict[str, tuple[Point, tuple["Statement", ...]]]:
    target_names = {a.name, b.name}
    members: set[str] = set(target_names)
    support: set["Statement"] = set()
    changed = True
    while changed:
        changed = False
        for group in merged_groups:
            if len(group.names & members) >= 2 and not group.names <= members:
                members |= set(group.names)
                support |= set(group.support)
                changed = True

    out: dict[str, tuple[Point, tuple["Statement", ...]]] = {}
    for name in sorted(members):
        point = dep_graph.symbols_graph.name2node.get(name)
        if not isinstance(point, Point):
            continue
        if name in target_names:
            out[name] = (point, tuple())
        else:
            out[name] = (point, tuple(sorted(support, key=repr)))
    return out


def collect_strict_line_support_points(
    dep_graph: "DependencyGraph",
    a: Point,
    b: Point,
) -> dict[str, tuple[Point, tuple[Statement, ...]]]:
    return get_line_relation_index(dep_graph).collect_support_points(dep_graph, a, b)


def iter_strict_coll_candidates(
    dep_graph: "DependencyGraph",
) -> tuple[tuple[str, str, str], ...]:
    merged_groups = get_line_relation_index(dep_graph).groups
    seen: set[tuple[str, str, str]] = set()
    for group in merged_groups:
        names = sorted(group.names)
        if len(names) < 3:
            continue
        for triple in itertools.permutations(names, 3):
            seen.add(triple)
    return tuple(sorted(seen))


def iter_strict_midp_candidates(
    dep_graph: "DependencyGraph",
) -> tuple[tuple[str, str, str], ...]:
    seen: set[tuple[str, str, str]] = set()
    for stmt in tuple(dep_graph.hyper_graph.keys()):
        if stmt.predicate.NAME != "midp" or len(stmt.args) < 3:
            continue
        if not _is_strict_statement(stmt):
            continue
        m, a, b = stmt.args[:3]
        seen.add((m.name, a.name, b.name))
        seen.add((m.name, b.name, a.name))
    return tuple(sorted(seen))


def _support_names_for_line(
    dep_graph: "DependencyGraph",
    a: Point,
    b: Point,
    cache: dict[tuple[str, str], frozenset[str]],
) -> frozenset[str]:
    key = tuple(sorted((a.name, b.name)))
    cached = cache.get(key)
    if cached is not None:
        return cached
    support = collect_strict_line_support_points(dep_graph, a, b)
    names = frozenset(support.keys())
    cache[key] = names
    return names


def find_strict_line_relation_equivalent(
    dep_graph: "DependencyGraph",
    predicate_name: str,
    a: Point,
    b: Point,
    c: Point,
    d: Point,
) -> "Statement" | None:
    if predicate_name not in {"perp", "para"}:
        raise ValueError(f"Unsupported strict line relation query: {predicate_name}")

    index = get_line_relation_index(dep_graph)
    query_left = index.support_names(dep_graph, a, b)
    query_right = index.support_names(dep_graph, c, d)

    for record in index.relation_records.get(predicate_name, ()):
        if query_left == record.left_names and query_right == record.right_names:
            return record.stmt
        if query_left == record.right_names and query_right == record.left_names:
            return record.stmt
    return None


def iter_strict_line_relation_candidates(
    dep_graph: "DependencyGraph",
    predicate_name: str,
) -> tuple[tuple[str, str, str, str], ...]:
    return get_line_relation_index(dep_graph).iter_relation_candidates(
        dep_graph, predicate_name
    )


def _point_from_name(dep_graph: "DependencyGraph", name: str) -> Point | None:
    point = dep_graph.symbols_graph.name2node.get(name)
    if isinstance(point, Point):
        return point
    return None


def _support_dependencies_for_names(
    index: LineRelationIndex,
    dep_graph: "DependencyGraph",
    a: Point,
    b: Point,
    names: Iterable[str],
) -> tuple["Statement", ...]:
    support = index.collect_support_points(dep_graph, a, b)
    deps: set["Statement"] = set()
    for name in names:
        entry = support.get(name)
        if entry is None:
            continue
        deps |= set(entry[1])
    return tuple(sorted(deps, key=repr))


def _ordered_statement_dependencies(
    *chunks: Iterable["Statement" | None],
) -> tuple["Statement", ...]:
    deps: set["Statement"] = set()
    for chunk in chunks:
        for stmt in chunk:
            if stmt is not None:
                deps.add(stmt)
    return tuple(sorted(deps, key=repr))


def find_parallel_base_height_witnesses(
    dep_graph: "DependencyGraph",
    base0: Point,
    base1: Point,
    other0: Point,
    other1: Point,
    *,
    require_visible_segment: bool = True,
) -> tuple[ParallelBaseHeightWitness, ...]:
    """Find visible perpendicular connectors between two parallel line clusters."""
    parallel = find_strict_line_relation_equivalent(
        dep_graph, "para", base0, base1, other0, other1
    )
    if parallel is None:
        return tuple()

    index = get_line_relation_index(dep_graph)
    base_names = index.support_names(dep_graph, base0, base1)
    other_names = index.support_names(dep_graph, other0, other1)
    if len(base_names) < 2 or len(other_names) < 2 or base_names == other_names:
        return tuple()

    witnesses: list[ParallelBaseHeightWitness] = []
    seen: set[tuple[str, str, str]] = set()
    for record in index.relation_records.get("perp", ()):
        height_names: frozenset[str] | None = None
        height_pair: tuple[Point, Point] | None = None

        if record.left_names == base_names:
            height_names = record.right_names
            height_pair = (record.stmt.args[2], record.stmt.args[3])
        elif record.right_names == base_names:
            height_names = record.left_names
            height_pair = (record.stmt.args[0], record.stmt.args[1])
        elif record.left_names == other_names:
            height_names = record.right_names
            height_pair = (record.stmt.args[2], record.stmt.args[3])
        elif record.right_names == other_names:
            height_names = record.left_names
            height_pair = (record.stmt.args[0], record.stmt.args[1])

        if height_names is None or height_pair is None:
            continue
        if height_names == base_names or height_names == other_names:
            continue

        base_hits = sorted(height_names & base_names)
        other_hits = sorted(height_names & other_names)
        if not base_hits or not other_hits:
            continue

        for start_name in base_hits:
            for end_name in other_hits:
                if start_name == end_name:
                    continue
                start = _point_from_name(dep_graph, start_name)
                end = _point_from_name(dep_graph, end_name)
                if start is None or end is None:
                    continue
                if require_visible_segment and not dep_graph.has_visible_segment(start, end):
                    continue
                key = (
                    min(start.name, end.name),
                    max(start.name, end.name),
                    repr(record.stmt),
                )
                if key in seen:
                    continue
                seen.add(key)
                dependencies = _ordered_statement_dependencies(
                    (parallel, record.stmt),
                    _support_dependencies_for_names(
                        index, dep_graph, base0, base1, (start.name,)
                    ),
                    _support_dependencies_for_names(
                        index, dep_graph, other0, other1, (end.name,)
                    ),
                    _support_dependencies_for_names(
                        index,
                        dep_graph,
                        height_pair[0],
                        height_pair[1],
                        (start.name, end.name),
                    ),
                )
                witnesses.append(
                    ParallelBaseHeightWitness(
                        start=start,
                        end=end,
                        dependencies=dependencies,
                        parallel=parallel,
                        perpendicular=record.stmt,
                    )
                )
    return tuple(witnesses)


def find_triangle_height_witnesses(
    dep_graph: "DependencyGraph",
    base0: Point,
    base1: Point,
    vertex: Point,
    *,
    require_visible_segment: bool = True,
) -> tuple[TriangleHeightWitness, ...]:
    """Find named altitude feet through strict perpendicular line clusters."""

    index = get_line_relation_index(dep_graph)
    base_names = index.support_names(dep_graph, base0, base1)
    if len(base_names) < 2 or vertex.name in base_names:
        return tuple()

    witnesses: list[TriangleHeightWitness] = []
    seen: set[tuple[str, str]] = set()
    for record in index.relation_records.get("perp", ()):
        height_names: frozenset[str] | None = None
        base_pair: tuple[Point, Point] | None = None
        height_pair: tuple[Point, Point] | None = None
        if record.left_names == base_names:
            base_pair = (record.stmt.args[0], record.stmt.args[1])
            height_pair = (record.stmt.args[2], record.stmt.args[3])
            height_names = record.right_names
        elif record.right_names == base_names:
            base_pair = (record.stmt.args[2], record.stmt.args[3])
            height_pair = (record.stmt.args[0], record.stmt.args[1])
            height_names = record.left_names
        if height_names is None or base_pair is None or height_pair is None:
            continue
        if vertex.name not in height_names:
            continue

        # Perpendicular lines have one named intersection. Endpoints of the
        # base are valid feet and do not need a degenerate coll(A, A, B) fact.
        foot_names = sorted(base_names & height_names)
        if len(foot_names) != 1:
            continue
        foot = _point_from_name(dep_graph, foot_names[0])
        if foot is None or foot.name == vertex.name:
            continue
        if require_visible_segment and not dep_graph.has_visible_segment(vertex, foot):
            continue
        key = (vertex.name, foot.name)
        if key in seen:
            continue
        seen.add(key)

        dependencies = _ordered_statement_dependencies(
            (record.stmt,),
            _support_dependencies_for_names(
                index,
                dep_graph,
                base0,
                base1,
                (base_pair[0].name, base_pair[1].name, foot.name),
            ),
            _support_dependencies_for_names(
                index,
                dep_graph,
                height_pair[0],
                height_pair[1],
                (vertex.name, foot.name),
            ),
        )
        witnesses.append(
            TriangleHeightWitness(
                base0=base0,
                base1=base1,
                vertex=vertex,
                foot=foot,
                perpendicular=record.stmt,
                dependencies=dependencies,
                foot_is_endpoint=foot.name in {base0.name, base1.name},
            )
        )
    return tuple(
        sorted(
            witnesses,
            key=lambda witness: (
                not witness.foot_is_endpoint,
                witness.foot.name,
                repr(witness.perpendicular),
            ),
        )
    )


def _shared_vertex_from_perp(statement: Statement) -> tuple[Point, Point, Point] | None:
    if statement.predicate.NAME != "perp" or len(statement.args) < 4:
        return None
    a, b, c, d = statement.args[:4]
    common = {a.name, b.name} & {c.name, d.name}
    if len(common) != 1:
        return None
    (vertex_name,) = tuple(common)
    mapping = {p.name: p for p in (a, b, c, d)}
    vertex = mapping[vertex_name]
    left = a if b.name == vertex_name else b
    right = c if d.name == vertex_name else d
    if len({left.name, vertex.name, right.name}) < 3:
        return None
    return (left, vertex, right)


def propagate_perp_alias(dep: Dependency) -> None:
    triple = _shared_vertex_from_perp(dep.statement)
    if triple is None:
        return
    left, vertex, right = triple
    dep_graph = dep.statement.dep_graph
    left_points = collect_strict_line_support_points(dep_graph, left, vertex)
    right_points = collect_strict_line_support_points(dep_graph, right, vertex)

    for left_name, (left_point, left_support) in left_points.items():
        if left_name == vertex.name:
            continue
        for right_name, (right_point, right_support) in right_points.items():
            if right_name == vertex.name or left_name == right_name:
                continue
            from newclid.statement import Statement

            alias_stmt = Statement.from_tokens(
                ("perp", left_point.name, vertex.name, right_point.name, vertex.name),
                dep_graph,
            )
            if alias_stmt is None or alias_stmt in dep_graph.hyper_graph:
                continue
            why = tuple(
                sorted(
                    set((dep.statement,) + left_support + right_support),
                    key=repr,
                )
            )
            try:
                Dependency.mk(alias_stmt, "LineRelationAlias[perp]", why).add(
                    skip_numerical_check=True
                )
            except Exception:
                continue


def materialize_shared_vertex_perp_aliases(
    dep_graph: "DependencyGraph",
    *,
    require_visible_legs: bool = True,
) -> int:
    """Materialize shared-vertex perpendicular aliases after line groups stabilize."""
    from newclid.statement import Statement

    inserted = 0
    for witness in iter_shared_vertex_perp_witnesses(
        dep_graph,
        require_visible_legs=require_visible_legs,
    ):
        alias_stmt = Statement.from_tokens(
            (
                "perp",
                witness.left.name,
                witness.vertex.name,
                witness.right.name,
                witness.vertex.name,
            ),
            dep_graph,
        )
        if alias_stmt is None:
            continue
        alias_dep = Dependency.mk(
            alias_stmt,
            _SHARED_VERTEX_PERP_ALIAS_REASON,
            witness.dependencies,
        )
        if alias_stmt in dep_graph.hyper_graph:
            if _is_strict_statement(alias_stmt):
                continue
            # The same perpendicular relation may already have been produced by
            # an angle/numeric bridge.  Upgrade it to the strict cluster witness.
            dep_graph.hyper_graph[alias_stmt] = alias_dep
            dep_graph.note_statement_added(alias_stmt)
            inserted += 1
            continue
        try:
            alias_dep.add(skip_numerical_check=True)
        except Exception:
            continue
        inserted += 1
    return inserted


def iter_shared_vertex_perp_witnesses(
    dep_graph: "DependencyGraph",
    *,
    require_visible_legs: bool = False,
) -> tuple[SharedVertexPerpWitness, ...]:
    """Enumerate strict shared-vertex perpendiculars without mutating the graph."""

    merged_groups = list(get_line_relation_index(dep_graph).groups)
    perps: list["Statement"] = []
    for stmt in tuple(dep_graph.hyper_graph.keys()):
        if stmt.predicate.NAME != "perp" or len(stmt.args) < 4:
            continue
        dep = dep_graph.hyper_graph.get(stmt)
        if dep is not None and str(dep.reason).startswith("LineRelationAlias[perp"):
            continue
        if _is_strict_line_relation_statement(stmt):
            perps.append(stmt)

    witnesses: dict[tuple[str, str, str], SharedVertexPerpWitness] = {}
    for stmt in sorted(perps, key=repr):
        a, b, c, d = stmt.args[:4]
        left_points = _collect_strict_line_support_points_from_groups(
            dep_graph, a, b, merged_groups
        )
        right_points = _collect_strict_line_support_points_from_groups(
            dep_graph, c, d, merged_groups
        )
        common_names = sorted(set(left_points) & set(right_points))
        if len(common_names) != 1:
            continue
        vertex_name = common_names[0]
        vertex = dep_graph.symbols_graph.name2node.get(vertex_name)
        if not isinstance(vertex, Point):
            continue
        _, vertex_left_support = left_points[vertex_name]
        _, vertex_right_support = right_points[vertex_name]

        for left_name, (left_point, left_support) in sorted(left_points.items()):
            if left_name == vertex_name:
                continue
            left_visible = dep_graph.has_visible_segment(vertex, left_point)
            if require_visible_legs and not left_visible:
                continue
            for right_name, (right_point, right_support) in sorted(right_points.items()):
                if right_name in {vertex_name, left_name}:
                    continue
                right_visible = dep_graph.has_visible_segment(vertex, right_point)
                if require_visible_legs and not right_visible:
                    continue
                endpoint_names = sorted((left_name, right_name))
                key = (vertex_name, endpoint_names[0], endpoint_names[1])
                dependencies = tuple(
                    sorted(
                        set(
                            (stmt,)
                            + left_support
                            + right_support
                            + vertex_left_support
                            + vertex_right_support
                        ),
                        key=repr,
                    )
                )
                candidate = SharedVertexPerpWitness(
                    left=left_point,
                    vertex=vertex,
                    right=right_point,
                    perpendicular=stmt,
                    dependencies=dependencies,
                    left_leg_visible=left_visible,
                    right_leg_visible=right_visible,
                    hypotenuse_visible=dep_graph.has_visible_segment(
                        left_point, right_point
                    ),
                )
                existing = witnesses.get(key)
                if existing is None or tuple(map(repr, candidate.dependencies)) < tuple(
                    map(repr, existing.dependencies)
                ):
                    witnesses[key] = candidate
    return tuple(witnesses[key] for key in sorted(witnesses))
