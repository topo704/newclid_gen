from __future__ import annotations
import logging
from itertools import combinations
from math import pi
from pathlib import Path
from typing import TYPE_CHECKING, Collection, Optional, Set
from newclid.dependencies.dependency import IN_PREMISES, NUMERICAL_CHECK, TRIVIAL
from newclid.dependencies.symbols import Point
from newclid.dependencies.symbols_graph import SymbolsGraph
from newclid.dependencies.visible_segment_bridge import (
    visible_segments_for_predicate,
)
from newclid.numerical import close_enough
from newclid.numerical.ordinary_angles import ordinary_angle
try:
    from pyvis.network import Network  # type: ignore
except Exception:  # pragma: no cover
    from newclid.tools import Network  # type: ignore
from newclid.statement import Statement
try:
    from . import geometry
except Exception:  # pragma: no cover
    class _GeometryFallback:
        @staticmethod
        def process_points(point_coords):
            return [], []

        @staticmethod
        def findeq(point_coords, ids):
            return []

        @staticmethod
        def findmidp(point_coords, ratio_ids):
            return []

        @staticmethod
        def findpara(point_coords, angle_ids):
            return []

        @staticmethod
        def findperp(point_coords, angle_ids):
            return []

        @staticmethod
        def findcong(point_coords, ratio_ids):
            return []

        @staticmethod
        def findsimitri(point_coords, eqratios):
            return [], []

    geometry = _GeometryFallback()
from collections import defaultdict, deque

from newclid.tools import add_edge, boring_statement  # type: ignore

if TYPE_CHECKING:
    from newclid.dependencies.dependency import Dependency
    from newclid.statement import Statement
    from newclid.algebraic_reasoning.algebraic_manipulator import (
        AlgebraicManipulator,
    )


def goal_filter(name: str, args: tuple[str]) -> bool:
    if name == "eqratio" or name == "eqangle":
        seg_1 = {args[0], args[1]}
        seg_2 = {args[2], args[3]}
        seg_3 = {args[4], args[5]}
        seg_4 = {args[6], args[7]}
        # case: eqratio AB/CD = DC/BA
        if seg_1 == seg_3 and seg_2 == seg_4:
            return False
        if seg_1 == seg_4 and seg_2 == seg_3:
            return False
        # AB/AB = CD/EF => cong CD = EF
        if seg_1 == seg_2 or seg_3 == seg_4:
            return False
    else:
        raise ValueError(f"Unknown goal type: {name}")
    return True


class DependencyGraph:
    """Hyper graph linking statements by dependencies as hyper-edges."""

    MAX_ANGLE3_EQ_GROUP_SIZE = 64

    def __init__(self, ar: "AlgebraicManipulator") -> None:
        self.symbols_graph = SymbolsGraph()
        self.hyper_graph: dict[Statement, Dependency] = {}
        self.ar = ar
        self.check_numerical: dict[Statement, bool] = {}
        self.token_statement: dict[tuple[str, ...], Optional[Statement]] = {}
        self.numerical_checked_eqangle: list[tuple[str, ...]] = []
        self.numerical_checked_eqratio: list[tuple[str, ...]] = []
        self.numerical_checked_midp: list[tuple[str, ...]] = []
        self.numerical_checked_simtri: list[tuple[str, ...]] = []
        self.numerical_checked_simtrir: list[tuple[str, ...]] = []
        self.numerical_checked_cong: list[tuple[str, ...]] = []
        self.numerical_checked_para: list[tuple[str, ...]] = []
        self.numerical_checked_perp: list[tuple[str, ...]] = []
        self.numerical_checked_angle3_eq: list[tuple[str, ...]] = []
        # Numeric candidate caches are an optional metric-build accelerator.
        # They must never be used as symbolic-fallback proof seeds.
        self.metric_candidate_acceleration_enabled: bool = False
        self.soft_build_mode: bool = False
        self.relax_matcher_numerical_checks: bool = False
        self.deferred_numerical_premises: set[Statement] = set()
        self.relaxed_numerical_statements: set[Statement] = set()
        self.metric_verified_perp_statements: set[Statement] = set()
        self.explicit_premise_statements: set[Statement] = set()
        self.symbolic_fallback_mode: bool = False
        self.symbolic_fallback_topology_tolerance: float = 1e-2
        self.symbolic_fallback_prior_report: dict[str, object] = {}
        # Coordinate topology has intentionally narrower authority than
        # generic numerical candidate caches: only original DSL points and
        # diagram-order predicates may use it as a proof leaf.
        self.trusted_coordinate_topology_enabled: bool = False
        self.trusted_coordinate_topology_point_names: set[str] = set()
        self.trusted_coordinate_topology_statements: set[str] = set()
        self.lazy_topology_checked_count: int = 0
        self.lazy_topology_accepted_count: int = 0
        self.lazy_topology_rejected_count: int = 0
        self.lazy_topology_cached_count: int = 0
        self.lazy_topology_rejected_statements: set[str] = set()
        self.algebraic_epoch = 0
        self.algebraic_emitted_statements: set[Statement] = set()
        self.algebraic_last_report: dict[str, object] = {}
        self.use_visual_segments: bool = True
        self.visible_segments: set[tuple[str, str]] = set()
        self.change_epoch_by_key: defaultdict[str, int] = defaultdict(int)
        self.recent_added_statements: list[Statement] = []
        self._line_relation_index = None
        self._line_relation_index_signature = None

    def _mark_change_key(self, key: str) -> None:
        self.change_epoch_by_key[key] += 1

    def note_statement_added(self, stmt: Statement) -> None:
        """Record graph changes that can invalidate matcher/index caches."""
        name = stmt.predicate.NAME
        self.recent_added_statements.append(stmt)
        self._mark_change_key("graph")
        self._mark_change_key(f"pred:{name}")
        if name in {"coll", "midp"}:
            self._mark_change_key("line")
            # Existing line relations may gain new equivalent endpoint aliases.
            self._mark_change_key("line_relation")
        elif name in {"perp", "para"}:
            self._mark_change_key("line_relation")

    def mark_metric_verified_perp(self, stmt: Statement) -> bool:
        """Allow a numerically checked algebraic right angle to act as perp."""

        if stmt.predicate.NAME != "perp":
            return False
        try:
            if not stmt.check_numerical():
                return False
        except Exception:
            return False
        if stmt not in self.metric_verified_perp_statements:
            self.metric_verified_perp_statements.add(stmt)
            self._mark_change_key("line_relation")
        return True

    def note_visible_segments_changed(self) -> None:
        self._mark_change_key("visible")

    def _visual_segment_key(self, a: str | Point, b: str | Point) -> tuple[str, str]:
        a_name = a.name if isinstance(a, Point) else str(a).split("@", 1)[0]
        b_name = b.name if isinstance(b, Point) else str(b).split("@", 1)[0]
        # Visual hints may use a different case from the normalized DSL point names.
        a_name = a_name.casefold()
        b_name = b_name.casefold()
        return tuple(sorted((a_name, b_name), key=lambda name: (name.lower(), name)))

    def add_visible_segment(self, a: str | Point, b: str | Point) -> None:
        before = len(self.visible_segments)
        if self._visual_segment_key(a, a)[0] == self._visual_segment_key(b, b)[0]:
            return
        self.visible_segments.add(self._visual_segment_key(a, b))
        self.close_visible_segments_by_between()
        if len(self.visible_segments) != before:
            self.note_visible_segments_changed()

    def add_visible_segments(self, segments: Collection[tuple[str | Point, str | Point]]) -> None:
        before = len(self.visible_segments)
        for a, b in segments:
            if self._visual_segment_key(a, a)[0] == self._visual_segment_key(b, b)[0]:
                continue
            self.visible_segments.add(self._visual_segment_key(a, b))
        self.close_visible_segments_by_between()
        if len(self.visible_segments) != before:
            self.note_visible_segments_changed()

    def ensure_visible_segments_for_explicit_constant(self, statement: "Statement") -> int:
        """Add visible edges implied by explicit metric constants in the DSL.

        Visual hints can miss labels that are nevertheless given as measured
        quantities in the statement text.  These additions are intentionally
        called only from explicit assumptions, not from derived constants.
        """

        if not self.use_visual_segments:
            return 0
        segments = self._visible_segments_implied_by_constant(statement)
        before = len(self.visible_segments)
        self.add_visible_segments(segments)
        return len(self.visible_segments) - before

    def ensure_visible_segments_for_explicit_predicate(self, statement: "Statement") -> int:
        """Add visible edges implied by explicit geometric DSL predicates.

        This is intentionally limited to explicit premises; derived facts
        should not silently change the input figure after rendering.  The
        predicate-to-edge mapping lives in ``visible_segment_bridge`` so the
        metric and non-metric build paths use identical semantics.
        """

        if not self.use_visual_segments:
            return 0
        segments = visible_segments_for_predicate(
            statement.predicate.NAME,
            statement.args,
        )
        if not segments:
            return 0
        before = len(self.visible_segments)
        self.add_visible_segments(segments)
        return len(self.visible_segments) - before

    def _visible_segments_implied_by_constant(
        self, statement: "Statement"
    ) -> tuple[tuple[Point, Point], ...]:
        name = statement.predicate.NAME
        args = statement.args

        def polygon_edges(points: tuple[Point, ...]) -> tuple[tuple[Point, Point], ...]:
            if len(points) < 2:
                return tuple()
            return tuple((points[i], points[(i + 1) % len(points)]) for i in range(len(points)))

        def triangle_edges(points: tuple[Point, Point, Point]) -> tuple[tuple[Point, Point], ...]:
            a, b, c = points
            return ((a, b), (b, c), (c, a))

        if name in {"lconst", "l2const"} and len(args) >= 2:
            return ((args[0], args[1]),)
        if name in {"rconst", "r2const", "aconst"} and len(args) >= 4:
            return ((args[0], args[1]), (args[2], args[3]))
        if name in {"angle3_const", "sinconst", "cosconst", "tanconst"} and len(args) >= 3:
            return ((args[0], args[1]), (args[1], args[2]))
        if name == "pconst" and len(args) >= 5:
            return polygon_edges(tuple(args[1:-1]))
        if name == "sconst" and len(args) >= 4:
            shape = args[0]
            points = tuple(args[1:-1])
            if shape == "circle":
                return ((points[0], points[1]),) if len(points) >= 2 else tuple()
            if shape == "sector" and len(points) >= 3:
                a, o, b = points[:3]
                return ((o, a), (o, b))
            return polygon_edges(points)
        if name == "trconst" and len(args) >= 7:
            return triangle_edges(tuple(args[:3])) + triangle_edges(tuple(args[3:6]))
        if name in {"arc_measure_const", "arc_length_const"} and len(args) >= 4:
            points = tuple(args[:-1])
            o = points[0]
            return tuple((o, p) for p in points[1:])
        if name == "length_affine":
            terms = args[0] if args else tuple()
            return tuple((term.p, term.q) for term in terms)
        if name == "angle3_affine":
            terms = args[0] if args else tuple()
            return tuple(edge for term in terms for edge in ((term.a, term.b), (term.b, term.c)))
        if name == "area3_affine":
            terms = args[0] if args else tuple()
            return tuple(edge for term in terms for edge in triangle_edges((term.a, term.b, term.c)))
        return tuple()

    def close_visible_segments_by_between(self) -> int:
        if not self.visible_segments:
            return 0
        inserted = 0
        changed = True
        while changed:
            changed = False
            for statement in list(self.hyper_graph):
                if statement.predicate.NAME != "between":
                    continue
                a, b, c = statement.args
                ac = self._visual_segment_key(a, c)
                ab = self._visual_segment_key(a, b)
                bc = self._visual_segment_key(b, c)

                new_segments: list[tuple[str, str]] = []
                if ac in self.visible_segments:
                    new_segments.extend((ab, bc))
                if ab in self.visible_segments and bc in self.visible_segments:
                    new_segments.append(ac)

                for seg in new_segments:
                    if seg in self.visible_segments:
                        continue
                    self.visible_segments.add(seg)
                    inserted += 1
                    changed = True
        return inserted

    def has_visible_segment(self, a: str | Point, b: str | Point) -> bool:
        if not self.use_visual_segments or not self.visible_segments:
            return True
        return self._visual_segment_key(a, b) in self.visible_segments

    def has_visible_polygon_edges(self, points: tuple[Point, ...]) -> bool:
        if not self.use_visual_segments or not self.visible_segments:
            return True
        if len(points) < 2:
            return False
        return all(
            self.has_visible_segment(points[i], points[(i + 1) % len(points)])
            for i in range(len(points))
        )

    def rebuild_from_atomic_premises_after_coordinate_update(self) -> int:
        """Rebuild the graph from atomic premises after point coordinates change.

        Metric solving can move points after construction-time numeric bridges have
        already populated the hyper-graph. Those numerically-derived facts may
        become stale under the updated coordinates, so we keep only atomic
        premises and replay them to regenerate predicate bridges/algebraic state
        against the current geometry.
        """

        from newclid.algebraic_reasoning.algebraic_manipulator import (
            AlgebraicManipulator,
        )

        atomic_premises = [
            dep
            for dep in self.hyper_graph.values()
            if dep.reason == IN_PREMISES and not dep.why
        ]

        self.hyper_graph.clear()
        self.check_numerical.clear()
        self.ar = AlgebraicManipulator()
        self.token_statement.clear()
        self.numerical_checked_eqangle.clear()
        self.numerical_checked_eqratio.clear()
        self.numerical_checked_midp.clear()
        self.numerical_checked_simtri.clear()
        self.numerical_checked_simtrir.clear()
        self.numerical_checked_cong.clear()
        self.numerical_checked_para.clear()
        self.numerical_checked_perp.clear()
        self.numerical_checked_angle3_eq.clear()
        self.metric_candidate_acceleration_enabled = False
        self.deferred_numerical_premises.clear()
        self.relaxed_numerical_statements.clear()
        self.metric_verified_perp_statements.clear()
        self.explicit_premise_statements = {dep.statement for dep in atomic_premises}
        self.algebraic_epoch = 0
        self.algebraic_emitted_statements.clear()
        self.algebraic_last_report = {}
        self.change_epoch_by_key.clear()
        self.recent_added_statements.clear()
        self._line_relation_index = None
        self._line_relation_index_signature = None

        replayed = 0
        for dep in atomic_premises:
            dep.add(skip_numerical_check=True)
            replayed += 1
        return replayed

    def obtain_numerical_checked_premises(self):
        points = self.symbols_graph.nodes_of_type(Point)
        # A copied DDAR state can temporarily be symbolic-only when the
        # metric builder has not produced coordinates for every point.  The
        # native geometry routines require one coordinate row per point and
        # their integer indices must stay aligned with ``points``.  Do not
        # read ``point.num`` unconditionally; strict graph facts remain
        # available to DDAR and the numeric cache can be rebuilt after a
        # successful metric materialization.
        if any(getattr(point, "num", None) is None for point in points):
            logging.debug(
                "skip numerical premise cache: %d point(s) have no coordinates",
                sum(getattr(point, "num", None) is None for point in points),
            )
            return
        point_coords = [(point.num.x, point.num.y) for point in points]

        angle_ids, ratio_ids = geometry.process_points(point_coords)

        eqangles = geometry.findeq(point_coords, angle_ids)
        for eqangle in eqangles:
            self.numerical_checked_eqangle.append(eqangle)

        midpoints = geometry.findmidp(point_coords, ratio_ids)
        for midp in midpoints:
            tokens = self._normalize_midp_candidate(points, midp)
            if tokens is not None:
                self.numerical_checked_midp.append(tokens)

        eqratios = geometry.findeq(point_coords, ratio_ids)
        for eqratio in eqratios:
            self.numerical_checked_eqratio.append(eqratio)

        simtris, simtrirs = geometry.findsimitri(point_coords, eqratios)
        for simtri in simtris:
            tokens = self._normalize_simtri_candidate("simtri", points, simtri)
            if tokens is not None:
                self.numerical_checked_simtri.append(tokens)
        for simtrir in simtrirs:
            tokens = self._normalize_simtri_candidate("simtrir", points, simtrir)
            if tokens is not None:
                self.numerical_checked_simtrir.append(tokens)

        for para in geometry.findpara(point_coords, angle_ids):
            tokens = self._normalize_simple4_candidate("para", points, para)
            if tokens is not None:
                self.numerical_checked_para.append(tokens)

        for perp in geometry.findperp(point_coords, angle_ids):
            tokens = self._normalize_simple4_candidate("perp", points, perp)
            if tokens is not None:
                self.numerical_checked_perp.append(tokens)

        for cong in geometry.findcong(point_coords, ratio_ids):
            tokens = self._normalize_simple4_candidate("cong", points, cong)
            if tokens is not None:
                self.numerical_checked_cong.append(tokens)

        self._obtain_numerical_checked_angle3_eq(points)

        self.numerical_checked_eqangle = list(set(self.numerical_checked_eqangle))
        self.numerical_checked_eqratio = list(set(self.numerical_checked_eqratio))
        self.numerical_checked_midp = list(set(self.numerical_checked_midp))
        self.numerical_checked_simtri = list(set(self.numerical_checked_simtri))
        self.numerical_checked_simtrir = list(set(self.numerical_checked_simtrir))
        self.numerical_checked_para = list(set(self.numerical_checked_para))
        self.numerical_checked_perp = list(set(self.numerical_checked_perp))
        self.numerical_checked_cong = list(set(self.numerical_checked_cong))
        self.numerical_checked_angle3_eq = list(set(self.numerical_checked_angle3_eq))

        logging.debug(
            "numerical_checked caches: eqangle=%d eqratio=%d midp=%d simtri=%d simtrir=%d para=%d perp=%d cong=%d angle3_eq=%d",
            len(self.numerical_checked_eqangle),
            len(self.numerical_checked_eqratio),
            len(self.numerical_checked_midp),
            len(self.numerical_checked_simtri),
            len(self.numerical_checked_simtrir),
            len(self.numerical_checked_para),
            len(self.numerical_checked_perp),
            len(self.numerical_checked_cong),
            len(self.numerical_checked_angle3_eq),
        )

    @staticmethod
    def _angle_is_special(angle_value: float | None) -> bool:
        if angle_value is None:
            return True
        return (
            close_enough(angle_value, 0.0)
            or close_enough(angle_value, pi / 2)
            or close_enough(angle_value, pi)
        )

    def _visible_angle_triples(
        self, points: list[Point]
    ) -> list[tuple[float, tuple[str, str, str]]]:
        if self.use_visual_segments and not self.visible_segments:
            return []
        triples: list[tuple[float, tuple[str, str, str]]] = []
        for vertex in points:
            neighbors = [
                point
                for point in points
                if point.name != vertex.name and self.has_visible_segment(point, vertex)
            ]
            if len(neighbors) < 2:
                continue
            for left, right in combinations(neighbors, 2):
                angle_value = ordinary_angle(left.num, vertex.num, right.num)
                if self._angle_is_special(angle_value):
                    continue
                triples.append(
                    (float(angle_value), (left.name, vertex.name, right.name))
                )
        return triples

    def _obtain_numerical_checked_angle3_eq(self, points: list[Point]) -> None:
        triples = sorted(self._visible_angle_triples(points), key=lambda item: item[0])
        if not triples:
            return

        groups: list[list[tuple[float, tuple[str, str, str]]]] = []
        current_group: list[tuple[float, tuple[str, str, str]]] = [triples[0]]
        for item in triples[1:]:
            if close_enough(item[0], current_group[-1][0]):
                current_group.append(item)
            else:
                groups.append(current_group)
                current_group = [item]
        groups.append(current_group)

        for group in groups:
            if len(group) > self.MAX_ANGLE3_EQ_GROUP_SIZE:
                logging.debug(
                    "skip numerical_checked_angle3_eq group: size=%d angle=%s",
                    len(group),
                    group[0][0],
                )
                continue
            for (_, left), (_, right) in combinations(group, 2):
                statement = Statement.from_tokens(("angle3_eq",) + left + right, self)
                if statement is None:
                    continue
                normalized = tuple(point.name for point in statement.args[:6])
                if len(normalized) != 6:
                    continue
                left_norm = normalized[:3]
                right_norm = normalized[3:6]
                if len(set(left_norm)) < 3 or len(set(right_norm)) < 3:
                    continue
                if left_norm == right_norm:
                    continue
                if left_norm[1] == right_norm[1] and {
                    left_norm[0],
                    left_norm[2],
                } == {right_norm[0], right_norm[2]}:
                    continue
                if not (
                    self.has_visible_segment(left_norm[0], left_norm[1])
                    and self.has_visible_segment(left_norm[1], left_norm[2])
                    and self.has_visible_segment(right_norm[0], right_norm[1])
                    and self.has_visible_segment(right_norm[1], right_norm[2])
                ):
                    continue
                left_angle = ordinary_angle(
                    self.symbols_graph.name2node[left_norm[0]].num,
                    self.symbols_graph.name2node[left_norm[1]].num,
                    self.symbols_graph.name2node[left_norm[2]].num,
                )
                right_angle = ordinary_angle(
                    self.symbols_graph.name2node[right_norm[0]].num,
                    self.symbols_graph.name2node[right_norm[1]].num,
                    self.symbols_graph.name2node[right_norm[2]].num,
                )
                if self._angle_is_special(left_angle) or self._angle_is_special(right_angle):
                    continue
                self.numerical_checked_angle3_eq.append(normalized)

    def numerically_supports_angle3_eq(
        self,
        a: str | Point,
        b: str | Point,
        c: str | Point,
        d: str | Point,
        e: str | Point,
        f: str | Point,
    ) -> bool:
        if self.use_visual_segments and not self.visible_segments:
            return False

        def _to_point(value: str | Point) -> Point | None:
            if isinstance(value, Point):
                return value
            name = str(value).split("@", 1)[0]
            point = self.symbols_graph.name2node.get(name)
            return point if isinstance(point, Point) else None

        pts = tuple(_to_point(x) for x in (a, b, c, d, e, f))
        if any(point is None for point in pts):
            return False
        p0, p1, p2, p3, p4, p5 = pts  # type: ignore[assignment]
        if not (
            self.has_visible_segment(p0, p1)
            and self.has_visible_segment(p1, p2)
            and self.has_visible_segment(p3, p4)
            and self.has_visible_segment(p4, p5)
        ):
            return False
        left_angle = ordinary_angle(p0.num, p1.num, p2.num)
        right_angle = ordinary_angle(p3.num, p4.num, p5.num)
        if self._angle_is_special(left_angle) or self._angle_is_special(right_angle):
            return False
        if not close_enough(left_angle, right_angle):  # type: ignore[arg-type]
            return False
        statement = Statement.from_tokens(
            ("angle3_eq", p0.name, p1.name, p2.name, p3.name, p4.name, p5.name),
            self,
        )
        if statement is None:
            return False
        normalized = tuple(point.name for point in statement.args[:6])
        if self.numerical_checked_angle3_eq:
            return normalized in set(self.numerical_checked_angle3_eq)
        return True

    def numeric_coll(self, a: str | Point, b: str | Point, c: str | Point) -> bool:
        statement = Statement.from_tokens(
            (
                "coll",
                a.name if isinstance(a, Point) else str(a).split("@", 1)[0],
                b.name if isinstance(b, Point) else str(b).split("@", 1)[0],
                c.name if isinstance(c, Point) else str(c).split("@", 1)[0],
            ),
            self,
        )
        return bool(statement and statement.check_numerical())

    def numerically_supports_midp(
        self,
        m: str | Point,
        a: str | Point,
        b: str | Point,
    ) -> bool:
        statement = Statement.from_tokens(
            (
                "midp",
                m.name if isinstance(m, Point) else str(m).split("@", 1)[0],
                a.name if isinstance(a, Point) else str(a).split("@", 1)[0],
                b.name if isinstance(b, Point) else str(b).split("@", 1)[0],
            ),
            self,
        )
        if statement is None:
            return False
        normalized = tuple(point.name for point in statement.args[:3])
        if self.numerical_checked_midp:
            return normalized in set(self.numerical_checked_midp)
        return statement.check_numerical()

    def numerically_supports_para(
        self,
        a: str | Point,
        b: str | Point,
        c: str | Point,
        d: str | Point,
    ) -> bool:
        statement = Statement.from_tokens(
            (
                "para",
                a.name if isinstance(a, Point) else str(a).split("@", 1)[0],
                b.name if isinstance(b, Point) else str(b).split("@", 1)[0],
                c.name if isinstance(c, Point) else str(c).split("@", 1)[0],
                d.name if isinstance(d, Point) else str(d).split("@", 1)[0],
            ),
            self,
        )
        if statement is None:
            return False
        normalized = tuple(point.name for point in statement.args[:4])
        if self.numerical_checked_para:
            return normalized in set(self.numerical_checked_para)
        return statement.check_numerical()

    def numerically_supports_perp(
        self,
        a: str | Point,
        b: str | Point,
        c: str | Point,
        d: str | Point,
    ) -> bool:
        statement = Statement.from_tokens(
            (
                "perp",
                a.name if isinstance(a, Point) else str(a).split("@", 1)[0],
                b.name if isinstance(b, Point) else str(b).split("@", 1)[0],
                c.name if isinstance(c, Point) else str(c).split("@", 1)[0],
                d.name if isinstance(d, Point) else str(d).split("@", 1)[0],
            ),
            self,
        )
        if statement is None:
            return False
        normalized = tuple(point.name for point in statement.args[:4])
        if self.numerical_checked_perp:
            return normalized in set(self.numerical_checked_perp)
        return statement.check_numerical()

    def _normalize_simple4_candidate(
        self,
        predicate_name: str,
        points: list[Point],
        raw_indices: tuple[int, int, int, int],
    ) -> tuple[str, str, str, str] | None:
        raw_tokens = tuple(points[idx].name for idx in raw_indices)
        statement = Statement.from_tokens((predicate_name,) + raw_tokens, self)
        if statement is None:
            return None
        normalized = tuple(point.name for point in statement.args[:4])
        if len(normalized) != 4:
            return None
        return normalized  # type: ignore[return-value]

    def _normalize_midp_candidate(
        self,
        points: list[Point],
        raw_indices: tuple[int, int, int],
    ) -> tuple[str, str, str] | None:
        raw_tokens = tuple(points[idx].name for idx in raw_indices)
        statement = Statement.from_tokens(("midp",) + raw_tokens, self)
        if statement is None:
            return None
        normalized = tuple(point.name for point in statement.args[:3])
        if len(normalized) != 3:
            return None
        return normalized  # type: ignore[return-value]

    def _normalize_simtri_candidate(
        self,
        predicate_name: str,
        points: list[Point],
        raw_indices: tuple[int, int, int, int, int, int],
    ) -> tuple[str, str, str, str, str, str] | None:
        raw_tokens = tuple(points[idx].name for idx in raw_indices)
        statement = Statement.from_tokens((predicate_name,) + raw_tokens, self)
        if statement is None:
            return None
        normalized = tuple(point.name for point in statement.args[:6])
        if len(normalized) != 6:
            return None
        left = set(normalized[:3])
        right = set(normalized[3:6])
        if len(left) < 3 or len(right) < 3 or left == right:
            return None
        return normalized  # type: ignore[return-value]

    def has_edge(self, dep: Dependency):
        return (
            dep.statement in self.hyper_graph and dep in self.hyper_graph[dep.statement]
        )

    def checked(self):
        return list(self.hyper_graph.keys())

    def premises(self):
        res: list[Dependency] = []
        for _, dep in self.hyper_graph.items():
            if dep.reason == IN_PREMISES:
                res.append(dep)
        return res

    def conclusions(self):
        res: list[Statement] = []
        for statement, dep in self.hyper_graph.items():
            if dep.reason != IN_PREMISES:
                res.append(statement)
        return res

    def _proof_text(
        self,
        statement: Statement,
        sub_proof: dict[Statement, tuple[Dependency, ...]],
    ) -> tuple[Dependency, ...]:
        if statement in sub_proof:
            return sub_proof[statement]
        if statement not in self.hyper_graph:
            return tuple()
        dep = self.hyper_graph[statement]
        cur_proof: tuple[Dependency, ...] = ()
        for premise in dep.why:
            cur_proof += self._proof_text(premise, sub_proof)
        sub_proof[statement] = cur_proof
        return cur_proof + (dep,)

    def proof_deps(self, goals: list[Statement]) -> tuple[Dependency, ...]:
        sub_proof: dict[Statement, tuple[Dependency, ...]] = {}
        seen: set[Dependency] = set()
        res: list[Dependency] = []
        for goal in goals:
            if goal not in self.hyper_graph and not goal.check():
                continue
            proof_of_goal = self._proof_text(goal, sub_proof)
            for s in proof_of_goal:
                if s not in seen:
                    seen.add(s)
                    res.append(s)
        return tuple(res)

    def get_proof_steps(
        self, goals: list[Statement]
    ) -> tuple[
        set[Point],
        list[Dependency],
        list[Dependency],
        list[Dependency],
        set[Point],
        list[Dependency],
        list[Dependency],
        list[Dependency],
        list[Dependency],
    ]:
        proof_deps = self.proof_deps(goals)

        possible_points: set[Point] = set()
        queue = deque()

        for goal in goals:
            for arg in goal.args:
                if isinstance(arg, Point):
                    if arg not in possible_points:
                        possible_points.add(arg)
                        queue.append(arg)

        while queue:
            q = queue.popleft()
            for p in q.clause.points:
                p_name = p.split("@")[0]
                p_point = self.symbols_graph.names2points([p_name])[0]
                if p_point not in possible_points:
                    possible_points.add(p_point)
                    queue.append(p_point)
            for p in q.rely_on:
                if p not in possible_points:
                    possible_points.add(p)
                    queue.append(p)

        points: set[Point] = set()
        premises: list[Dependency] = []
        numerical_checked_premises: list[Dependency] = []
        trivial_premises: list[Dependency] = []
        aux_points: set[Point] = set()
        aux: list[Dependency] = []
        numerical_checked_aux: list[Dependency] = []
        trivial_aux: list[Dependency] = []
        proof_steps: list[Dependency] = []

        for line in proof_deps:
            is_aux = False
            for p in line.statement.args:
                if isinstance(p, Point):
                    if p in possible_points:
                        points.add(p)
                    else:
                        aux_points.add(p)
                        is_aux = True

            reason = line.reason
            if reason == IN_PREMISES:
                (aux if is_aux else premises).append(line)
            elif reason == NUMERICAL_CHECK:
                (
                    numerical_checked_aux if is_aux else numerical_checked_premises
                ).append(line)
            elif reason == TRIVIAL:
                (trivial_aux if is_aux else trivial_premises).append(line)
            else:
                proof_steps.append(line)
                continue

        return (
            points,
            premises,
            numerical_checked_premises,
            trivial_premises,
            aux_points,
            aux,
            numerical_checked_aux,
            trivial_aux,
            proof_steps,
        )

    def get_premises_and_aux(self, goals):
        visited: Set[Statement] = set()
        top_premises: Set[Dependency] = set()

        def dfs(stmt):
            if stmt in visited:
                return
            visited.add(stmt)

            if stmt not in self.hyper_graph:
                return

            dep = self.hyper_graph[stmt]

            if not dep.why:  # 顶层
                if dep.reason == IN_PREMISES:
                    top_premises.add(dep)
                return

            for pre in dep.why:
                dfs(pre)

        for goal in goals:
            dfs(goal)

        points: Set[Point] = set()
        queue = deque()

        for goal in goals:
            for arg in goal.args:
                if isinstance(arg, Point):
                    if arg not in points:
                        points.add(arg)
                        queue.append(arg)

        while queue:
            q = queue.popleft()
            for p in q.clause.points:
                p_name = p.split("@")[0]
                p_point = self.symbols_graph.names2points([p_name])[0]
                if p_point not in points:
                    points.add(p_point)
                    queue.append(p_point)
            for p in q.rely_on:
                if p not in points:
                    points.add(p)
                    queue.append(p)

        premises = []
        aux = []

        for dep in top_premises:
            uses_aux = any(
                isinstance(p, Point) and p not in points for p in dep.statement.args
            )

            if not uses_aux:
                premises.append(dep)
            else:
                aux.append(dep)

        return premises, aux

    def save_pyvis(self, *, path: Path, stars: Collection[Statement] = []):
        if stars:
            deps = self.proof_deps(list(stars))
        else:
            deps = tuple(dep for _, dep in self.hyper_graph.items())
        net = Network("1080px", directed=True)
        for dep in deps:
            if boring_statement(dep.statement):
                continue
            shape = "dot"
            color = "#97c2fc"
            if dep.statement in stars:
                shape = "star"
                color = "gold"
            net.add_node(  # type: ignore
                dep.statement.pretty(),
                title=f"{dep.reason}",
                shape=shape,
                color=color,
                size=10,
            )
        for dep in deps:
            if boring_statement(dep.statement):
                continue
            for premise in dep.why:
                add_edge(net, premise.pretty(), dep.statement.pretty())  # type: ignore
        net.options.layout = {  # type: ignore
            "hierarchical": {
                "enabled": True,
                "direction": "LR",
                "sortMethod": "directed",
            },
        }
        net.show_buttons(filter_=["physics", "layout"])  # type: ignore
        net.write_html(str(path), notebook=False, open_browser=False)  # type: ignore
