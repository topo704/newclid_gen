"""Implements the proof state."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

from newclid.construction_validation import (
    build_construction_mapping,
    validate_construction_new_points,
)
from newclid.formulations.clause import Clause, translate_sentence
from newclid.dependencies.dependency_graph import DependencyGraph
from newclid.dependencies.symbols import Point
from newclid.numerical.draw_figure import init_figure
from newclid.numerical.geometries import (
    InvalidIntersectError,
    InvalidReduceError,
    ObjNum,
    PointNum,
    reduce,
)
from newclid.algebraic_reasoning.algebraic_manipulator import (
    AlgebraicManipulator,
)
from newclid.statement import Statement
from newclid.formulations.definition import DefinitionJGEX
from newclid.match_theorems import Matcher

from newclid.numerical.distances import (
    PointTooCloseError,
    PointTooFarError,
    check_too_far_numerical,
    check_too_close_numerical,
)
from newclid.numerical.sketch import sketch

from newclid.formulations.problem import ProblemJGEX
from newclid.dependencies.dependency import IN_PREMISES, Dependency
from newclid.formulations.rule import Rule
from newclid.tools import atomize, notNone, runtime_cache_path
from newclid.metric.problem_coordinate_builder import (
    MetricBuilderConfig,
    MetricCoordinateBuildError,
    MetricProblemCoordinateBuilder,
)


def _runner_phase_event(event: str, **fields) -> None:
    path = os.getenv("GENESISGEO_RUNNER_PHASE_LOG")
    if not path:
        return
    try:
        payload = {
            "event": event,
            "perf_time": time.perf_counter(),
            "wall_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        payload.update({k: str(v) if isinstance(v, Path) else v for k, v in fields.items()})
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        return

if TYPE_CHECKING:
    from numpy.random import Generator


class ConstructionError(Exception):
    pass


def _point_has_num(point: Point) -> bool:
    return hasattr(point, "num") and getattr(point, "num") is not None


def _statement_has_missing_point_num(statement: Statement) -> bool:
    for arg in statement.args:
        if isinstance(arg, Point) and not _point_has_num(arg):
            return True
    return False


def _strip_point_coord(name: str) -> str:
    return name.split("@", 1)[0]


def _visible_edges_from_construction(construction: Clause) -> list[tuple[str, str]]:
    edges: list[tuple[str, str]] = []

    def add_cycle(names: list[str]) -> None:
        if len(names) < 2:
            return
        for i, name in enumerate(names):
            edges.append((name, names[(i + 1) % len(names)]))

    for sentence in construction.sentences:
        if not sentence:
            continue
        name = sentence[0]
        outputs = [_strip_point_coord(p) for p in construction.points]
        args = [_strip_point_coord(p) for p in sentence[1:]]
        if name == "segment":
            pts = args if len(args) >= 2 else outputs
            if len(pts) >= 2:
                edges.append((pts[0], pts[1]))
        elif name == "triangle":
            pts = outputs if len(outputs) >= 3 else args
            add_cycle(pts[:3])
        elif name in {
            "parallelogram",
            "rectangle",
            "square",
            "isquare",
            "trapezoid",
            "r_trapezoid",
            "iso_trapezoid",
        }:
            pts = outputs if len(outputs) >= 4 else args
            add_cycle(pts[:4])
    return edges


class ProofState:
    """Object representing the proof state."""

    def __init__(
        self,
        *,
        rng: "Generator",
        dep_graph: Optional[DependencyGraph] = None,
        problem_path: Optional[Path] = None,
        goals: Optional[list[Statement]] = None,
        defs: dict[str, DefinitionJGEX],
    ):
        self.dep_graph = dep_graph or DependencyGraph(AlgebraicManipulator())
        self.symbols_graph = self.dep_graph.symbols_graph
        self.goals: list[Statement] = goals or []
        self.rng = rng

        self.problem_path = problem_path
        self.runtime_cache = runtime_cache_path(self.problem_path)
        self.matcher = Matcher(self.dep_graph, self.runtime_cache, self.rng)

        self.fig = init_figure()
        self.defs = defs

    def add_construction(self, construction: Clause):
        """Add a new clause of construction, e.g. a new excenter."""
        soft_build = bool(getattr(self.dep_graph, "soft_build_mode", False))
        adds: list[Dependency] = []
        numerics: list[tuple[str, ...]] = []
        construction_points: set[Point] = set()
        existing_points = list(self.symbols_graph.nodes_of_type(Point))
        existing_point_names = list(p.name for p in existing_points)
        point_names = validate_construction_new_points(
            construction,
            self.defs,
            existing_point_names,
        )

        for constr_sentence in construction.sentences:
            cdef = self.defs[constr_sentence[0]]
            mapping = build_construction_mapping(construction, constr_sentence, cdef)

            for premise in cdef.require.sentences:
                if len(premise) == 0:
                    continue
                statement = notNone(
                    Statement.from_tokens(
                        translate_sentence(mapping, premise), self.dep_graph
                    )
                )
                if (
                    not soft_build
                    and not _statement_has_missing_point_num(statement)
                    and not statement.check_numerical()
                ):
                    raise ConstructionError(
                        "Requirement check_numerical failed. " + str(construction)
                    )

            for arg in cdef.args:
                if mapping[arg] in existing_point_names:
                    construction_points.add(self.symbols_graph.name2node[mapping[arg]])

            for bs in cdef.basics:
                for t in bs.sentences:
                    statement = notNone(
                        Statement.from_tokens(
                            translate_sentence(mapping, t), self.dep_graph
                        )
                    )
                    adds.append(Dependency.mk(statement, IN_PREMISES, ()))

            for n in cdef.numerics:
                numerics.append(tuple(mapping[a] if a in mapping else a for a in n))

        self.dep_graph.add_visible_segments(_visible_edges_from_construction(construction))

        fix_point_postions: list[Optional[PointNum]] = []
        for s in construction.points:
            if "@" in s:
                _, pos = atomize(s, "@")
                x, y = atomize(pos, "_")
                fix_point_postions.append(PointNum(x, y))
            else:
                fix_point_postions.append(None)
        new_points = self.symbols_graph.names2points(point_names)
        for p in new_points:
            p.clause = construction

        # draw
        def draw_fn() -> tuple[PointNum, ...]:
            to_be_intersected: list[ObjNum] = []
            temp_points: dict[str, PointNum] = {}
            for n in numerics:
                args: list[Union[PointNum, str]] = []
                for t in n[1:]:
                    if str.isalpha(t[0]):  # a1 => a
                        point = self.symbols_graph.names2points([t])[0]
                        if _point_has_num(point):
                            args.append(point.num)
                        else:
                            if t not in temp_points:
                                temp_points[t] = PointNum(
                                    self.rng.uniform(-1, 1), self.rng.uniform(-1, 1)
                                )
                            args.append(temp_points[t])
                    else:
                        args.append(t)
                to_be_intersected += sketch(n[0], tuple(args), self.rng)

            return reduce(
                to_be_intersected,
                [p.num for p in existing_points],
                [p.num for p in construction_points],
                rng=self.rng,
            )

        if None in fix_point_postions:
            new_numerical_point = draw_fn()
            for p, num, num0 in zip(
                new_points, new_numerical_point, fix_point_postions
            ):
                p.num = num0 or num
        else:
            for p, num in zip(new_points, fix_point_postions):
                p.num = num
            new_numerical_point = fix_point_postions

        # check two things
        existing_numerical_points = [p.num for p in existing_points]
        if (
            not soft_build
            and check_too_close_numerical(new_numerical_point, existing_numerical_points)
        ):
            raise PointTooCloseError()
        if (
            not soft_build
            and check_too_far_numerical(new_numerical_point, existing_numerical_points)
        ):
            raise PointTooFarError()

        # draw some specific figures (to be refactored, if there are multiple branches)
        # if construction.sentences[0][0] == "triangle":
        #     (ax,) = self.fig.axes
        #     draw_segment(ax, new_points[0], new_points[1])
        #     draw_segment(ax, new_points[1], new_points[2])
        #     draw_segment(ax, new_points[2], new_points[0])
        for add in adds:
            if not soft_build and not add.statement.check_numerical():
                raise ConstructionError(
                    "This is probably because the construction itself is wrong"
                )
            add.add(skip_numerical_check=soft_build)

        # add rely for new points
        rely_dict: dict[str, list[str]] = {}
        for constr_sentence in construction.sentences:
            cdef = self.defs[constr_sentence[0]]
            if len(constr_sentence) == len(cdef.declare):
                mapping = dict(zip(cdef.declare[1:], constr_sentence[1:]))
            else:
                if len(constr_sentence) + len(construction.points) != len(cdef.declare):
                    raise ValueError("Construction definition length mismatch.")
                mapping = dict(
                    zip(cdef.declare[1:], construction.points + constr_sentence[1:])
                )
            for point, relys in cdef.rely.items():
                point = mapping[point]
                relys = [mapping[p] for p in relys]
                if point not in rely_dict:
                    rely_dict[point] = []
                rely_dict[point].extend(relys)

        for point in new_points:
            if point.name in rely_dict:
                relys = set(rely_dict[point.name])
                point.rely_on = set(self.symbols_graph.names2points(relys))
            else:
                point.rely_on = set()

        self.matcher.update()

    def add_assumptions(self, assumptions: tuple[tuple[str, ...], ...]) -> None:
        """Parse assumptions as statements and add them as premises."""
        soft_build = bool(getattr(self.dep_graph, "soft_build_mode", False))
        for tokens in assumptions:
            statement = Statement.from_tokens(tokens, self.dep_graph)
            if statement is None:
                raise ConstructionError(
                    f"Failed to parse assumption: {' '.join(tokens)}"
                )
            self.dep_graph.explicit_premise_statements.add(statement)
            self.dep_graph.ensure_visible_segments_for_explicit_constant(statement)
            if not soft_build and not statement.check_numerical():
                raise ConstructionError(
                    f"Assumption numerical check failed: {statement.to_str()}"
                )
            Dependency.mk(statement, IN_PREMISES, ()).add(
                skip_numerical_check=soft_build
            )
        self.matcher.update()

    @classmethod
    def build_problemJGEX(
        cls,
        problemJGEX: ProblemJGEX,
        defsJGEX: dict[str, DefinitionJGEX],
        problem_path: Optional[Path],
        max_attempts: int,
        metric_builder_config: Optional[MetricBuilderConfig] = None,
        use_visual_segments: bool = True,
        visible_segments: Optional[Collection[tuple[str, str]]] = None,
        *,
        rng: "Generator",
    ) -> ProofState:
        """Build a problem into a Proof state object."""

        err = ConstructionError(f"Construction failed {max_attempts} times")
        _runner_phase_event(
            "proof_build_problem_start",
            max_attempts=max_attempts,
            construction_count=len(problemJGEX.constructions),
            assumption_count=len(problemJGEX.assumptions),
            goal_count=len(problemJGEX.goals),
            metric_builder_enabled=(
                metric_builder_config is not None and metric_builder_config.enabled
            ),
        )
        for attempt_index in range(1, max_attempts + 1):
            # Search for coordinates that checks premises conditions numerically.
            try:
                attempt_started = time.perf_counter()
                _runner_phase_event("proof_attempt_start", attempt=attempt_index)
                proof = ProofState(rng=rng, defs=defsJGEX)
                proof.dep_graph.use_visual_segments = use_visual_segments
                if visible_segments:
                    proof.dep_graph.add_visible_segments(visible_segments)
                if (
                    metric_builder_config is not None
                    and (
                        metric_builder_config.enabled
                        or metric_builder_config.soft_build
                    )
                ):
                    proof.dep_graph.soft_build_mode = bool(
                        metric_builder_config.soft_build
                    )
                constructions_started = time.perf_counter()
                _runner_phase_event(
                    "proof_add_constructions_start",
                    attempt=attempt_index,
                    construction_count=len(problemJGEX.constructions),
                )
                for construction in problemJGEX.constructions:
                    proof.add_construction(construction)
                _runner_phase_event(
                    "proof_add_constructions_end",
                    attempt=attempt_index,
                    elapsed_time=time.perf_counter() - constructions_started,
                    dep_graph_size=len(proof.dep_graph.hyper_graph),
                )
                if (
                    metric_builder_config is not None
                    and metric_builder_config.enabled
                ):
                    metric_builder = MetricProblemCoordinateBuilder(
                        metric_builder_config
                    )
                    metric_started = time.perf_counter()
                    _runner_phase_event(
                        "proof_metric_solve_update_start",
                        attempt=attempt_index,
                        assumption_count=len(problemJGEX.assumptions),
                    )
                    metric_report = metric_builder.solve_and_update(proof, problemJGEX)
                    # Numeric relations are matcher accelerators only after a
                    # strict metric solve and post-solve validation succeed.
                    proof.dep_graph.metric_candidate_acceleration_enabled = bool(
                        metric_report.get("metric_report", {}).get("success", False)
                    )
                    _runner_phase_event(
                        "proof_metric_solve_update_end",
                        attempt=attempt_index,
                        elapsed_time=time.perf_counter() - metric_started,
                        dep_graph_size=len(proof.dep_graph.hyper_graph),
                    )
                    proof.dep_graph.soft_build_mode = False
                else:
                    assumptions_started = time.perf_counter()
                    _runner_phase_event(
                        "proof_add_assumptions_start",
                        attempt=attempt_index,
                        assumption_count=len(problemJGEX.assumptions),
                    )
                    proof.add_assumptions(problemJGEX.assumptions)
                    _runner_phase_event(
                        "proof_add_assumptions_end",
                        attempt=attempt_index,
                        elapsed_time=time.perf_counter() - assumptions_started,
                        dep_graph_size=len(proof.dep_graph.hyper_graph),
                    )
                if problem_path:
                    proof.problem_path = problem_path
                    matcher_started = time.perf_counter()
                    _runner_phase_event("proof_matcher_update_start", attempt=attempt_index)
                    proof.matcher.update(runtime_cache_path(problem_path))
                    _runner_phase_event(
                        "proof_matcher_update_end",
                        attempt=attempt_index,
                        elapsed_time=time.perf_counter() - matcher_started,
                        dep_graph_size=len(proof.dep_graph.hyper_graph),
                    )

            except (
                InvalidIntersectError,
                InvalidReduceError,
                ConstructionError,
                PointTooCloseError,
                PointTooFarError,
                ValueError,
                MetricCoordinateBuildError,
            ) as e:
                err = e
                _runner_phase_event(
                    "proof_attempt_error",
                    attempt=attempt_index,
                    elapsed_time=time.perf_counter() - attempt_started,
                    error=repr(e),
                )
                continue

            if not problemJGEX.goals:
                break

            all_check = True
            proof.goals = [
                notNone(Statement.from_tokens(goal, proof.dep_graph))
                for goal in problemJGEX.goals
            ]
            for goal in proof.goals:
                if not goal.check_numerical():
                    all_check = False
                    break
            if all_check:
                break

        else:
            _runner_phase_event("proof_build_problem_error", error=repr(err))
            raise Exception(f"Build failed too many times, last error: {repr(err)}")

        _runner_phase_event(
            "proof_build_problem_end",
            attempts_used=attempt_index,
            dep_graph_size=len(proof.dep_graph.hyper_graph),
        )
        return proof

    @classmethod
    def build_predicates(
        cls,
        predicates: list[Statement],
        defsJGEX: dict[str, DefinitionJGEX],
        goals_str: list[str] | None = None,
        *,
        rng: "Generator",
    ) -> ProofState:
        """Build a proof state from given predicates and points."""
        proof = ProofState(rng=rng, defs=defsJGEX)
        adds: list[Dependency] = []

        old_points = predicates[0].dep_graph.symbols_graph.nodes_of_type(Point)
        for old_point in old_points:
            proof.symbols_graph.new_node(Point, old_point.name)

        for statement in predicates:
            new_statement = notNone(
                Statement.from_tokens(
                    tuple(statement.to_str().split()), proof.dep_graph
                )
            )
            adds.append(Dependency.mk(new_statement, IN_PREMISES, ()))

        new_points = proof.symbols_graph.names2points([p.name for p in old_points])
        for p_old, p_new in zip(old_points, new_points):
            p_new.num = p_old.num
            p_new.rely_on = set(
                proof.symbols_graph.names2points([p.name for p in p_old.rely_on])
            )
            p_new.clause = p_old.clause

        for add in adds:
            if not add.statement.check_numerical():
                raise ValueError(
                    "Numerical check failed when building from predicates."
                )
            add.add()

        proof.matcher.update()

        if goals_str:
            proof.goals = [
                notNone(Statement.from_tokens(goal_str.split(), proof.dep_graph))
                for goal_str in goals_str
            ]

        return proof

    def match_theorem(self, theorem: Rule) -> list[Dependency]:
        return list(self.matcher.match_theorem(theorem))

    def apply_dep(self, dep: Dependency) -> bool:
        """Add the dependency to the proof dependency graph.

        Returns:
            True if the statment is a new one, false otherwise.
        """
        if dep.statement in dep.statement.dep_graph.hyper_graph:
            return False
        dep.add()
        return True

    def _angle3_compute_has_explicit_value_source(self, goal: Statement) -> bool:
        """Return True when the compute goal has an explicit symbolic value source.

        This intentionally avoids Predicate.check(), because angle3_compute.check()
        performs a full affine query. DDAR retry uses this lightweight path to
        decide whether theorem facts have already materialized enough information
        for the outer compute solver to run again.
        """
        if goal.predicate.NAME != "angle3_compute":
            return False
        if goal in self.dep_graph.hyper_graph:
            return True

        a, b, c = goal.args
        const_stmt = Statement.from_tokens(
            ("angle3_const", a.name, b.name, c.name, "0"), self.dep_graph
        )
        if const_stmt is not None:
            # The value is canonicalized into the statement, so scan by angle args.
            for stmt in self.dep_graph.hyper_graph:
                if stmt.predicate.NAME != "angle3_const":
                    continue
                sa, sb, sc, _ = stmt.args
                if (sa, sb, sc) == (const_stmt.args[0], const_stmt.args[1], const_stmt.args[2]):
                    return True

        value_stmt = Statement.from_tokens(
            ("angle3_value", a.name, b.name, c.name, "0"), self.dep_graph
        )
        if value_stmt is not None:
            for stmt in self.dep_graph.hyper_graph:
                if stmt.predicate.NAME != "angle3_value":
                    continue
                sa, sb, sc, _ = stmt.args
                if (sa, sb, sc) == (value_stmt.args[0], value_stmt.args[1], value_stmt.args[2]):
                    return True

        target_lines = {
            frozenset((a.name, b.name)),
            frozenset((b.name, c.name)),
        }
        for stmt in self.dep_graph.hyper_graph:
            if stmt.predicate.NAME != "aconst":
                continue
            p0, p1, p2, p3, _ = stmt.args
            stmt_lines = {
                frozenset((p0.name, p1.name)),
                frozenset((p2.name, p3.name)),
            }
            if stmt_lines == target_lines:
                return True
        return False

    def check_goal(self, goal: Statement, mode: str = "full") -> bool:
        if mode == "full":
            return goal.check()
        if mode == "logical_only":
            if goal in self.dep_graph.hyper_graph:
                return True
            if goal.predicate.NAME == "angle3_compute":
                return self._angle3_compute_has_explicit_value_source(goal)
            return False
        if mode == "none":
            return False
        raise ValueError(f"Unknown goal check mode: {mode}")

    def check_goals(self, mode: str = "full") -> bool:
        if not self.goals:
            return False
        for goal in self.goals:
            if not self.check_goal(goal, mode=mode):
                return False
        return True
