"""Implements the proof state."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Collection, Mapping, Optional, Union

from newclid.construction_validation import (
    build_construction_mapping,
    validate_construction_new_points,
)
from newclid.formulations.clause import Clause, translate_sentence
from newclid.dependencies.dependency_graph import DependencyGraph
from newclid.dependencies.visible_segment_bridge import visible_segments_for_predicate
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
from newclid.symbolic_fallback import (
    SymbolicFallbackConfig,
    apply_coordinate_priors,
    ensure_lazy_topology_statement,
    explicit_coordinate_point_names,
    is_topology_statement,
    load_coordinate_priors,
    normalize_coordinate_priors,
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


def _metric_candidate_model_is_trusted(
    proof: "ProofState",
    metric_report: object,
) -> bool:
    """Expose coordinate candidates only after a successful metric build."""

    if not isinstance(metric_report, Mapping):
        return False
    selected = metric_report.get("metric_report")
    if not isinstance(selected, Mapping) or not bool(selected.get("success")):
        return False
    dep_graph = proof.dep_graph
    if bool(getattr(dep_graph, "symbolic_fallback_mode", False)):
        return False
    for point in dep_graph.symbols_graph.nodes_of_type(Point):
        num = getattr(point, "num", None)
        if num is None:
            return False
        try:
            if not (math.isfinite(float(num.x)) and math.isfinite(float(num.y))):
                return False
        except (TypeError, ValueError, OverflowError):
            return False
    return True

if TYPE_CHECKING:
    from numpy.random import Generator


class ConstructionError(Exception):
    pass


class ProofBuildError(Exception):
    def __init__(
        self,
        *,
        phase: str,
        attempts: int,
        cause: Exception,
        build_mode: str = "strict",
    ) -> None:
        self.phase = phase
        self.attempts = attempts
        self.cause = cause
        self.build_mode = build_mode
        self.last_error_type = type(cause).__name__
        super().__init__(
            f"{build_mode} build failed after {attempts} attempts during "
            f"{phase}: {self.last_error_type}: {cause}"
        )

    @property
    def recoverable_by_symbolic_fallback(self) -> bool:
        if self.phase == "goal_numerical_check":
            return True
        if isinstance(
            self.cause,
            (
                InvalidIntersectError,
                InvalidReduceError,
                PointTooCloseError,
                PointTooFarError,
                MetricCoordinateBuildError,
            ),
        ):
            return True
        if isinstance(self.cause, ConstructionError):
            message = str(self.cause).lower()
            return "failed to parse" not in message
        return False


def is_recoverable_build_error(error: BaseException) -> bool:
    return isinstance(error, ProofBuildError) and error.recoverable_by_symbolic_fallback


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
        elif name in {"midp", "midpoint"}:
            # Midpoint constructions are explicit geometric skeleton facts,
            # not merely metric DDAR facts.  Keep both half-segments and the
            # parent segment available to the renderer/dependency graph.
            edges.extend(visible_segments_for_predicate(name, args))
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

    def add_construction(
        self,
        construction: Clause,
        *,
        update_matcher: bool = True,
    ) -> None:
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

        if update_matcher:
            self.matcher.update()

    def add_assumptions(
        self,
        assumptions: tuple[tuple[str, ...], ...],
        *,
        update_matcher: bool = True,
    ) -> None:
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
            self.dep_graph.ensure_visible_segments_for_explicit_predicate(statement)
            if not soft_build and not statement.check_numerical():
                raise ConstructionError(
                    f"Assumption numerical check failed: {statement.to_str()}"
                )
            Dependency.mk(statement, IN_PREMISES, ()).add(
                skip_numerical_check=soft_build
            )
        if update_matcher:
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
        allow_metric_candidate_acceleration: bool = False,
        trusted_coordinate_topology: bool = False,
    ) -> ProofState:
        """Build a problem into a Proof state object."""

        err: Exception = ConstructionError(
            f"Construction failed {max_attempts} times"
        )
        last_phase = "initialization"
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
            metric_report: object | None = None
            # Search for coordinates that checks premises conditions numerically.
            try:
                phase = "proof_state_initialization"
                attempt_started = time.perf_counter()
                _runner_phase_event("proof_attempt_start", attempt=attempt_index)
                proof = ProofState(rng=rng, defs=defsJGEX)
                proof.dep_graph.use_visual_segments = use_visual_segments
                if trusted_coordinate_topology:
                    proof.dep_graph.trusted_coordinate_topology_enabled = True
                    proof.dep_graph.trusted_coordinate_topology_point_names = {
                        name.lower()
                        for name in explicit_coordinate_point_names(problemJGEX)
                    }
                if visible_segments:
                    proof.dep_graph.add_visible_segments(visible_segments)
                if metric_builder_config is not None and metric_builder_config.enabled:
                    proof.dep_graph.soft_build_mode = bool(
                        metric_builder_config.soft_build
                    )
                phase = "construction"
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
                    phase = "metric_coordinate"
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
                    _runner_phase_event(
                        "proof_metric_solve_update_end",
                        attempt=attempt_index,
                        elapsed_time=time.perf_counter() - metric_started,
                        dep_graph_size=len(proof.dep_graph.hyper_graph),
                    )
                    proof.dep_graph.soft_build_mode = False
                else:
                    phase = "assumptions"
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
                    phase = "matcher_update"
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
                last_phase = phase
                _runner_phase_event(
                    "proof_attempt_error",
                    attempt=attempt_index,
                    elapsed_time=time.perf_counter() - attempt_started,
                    error=repr(e),
                )
                continue

            if not problemJGEX.goals:
                metric_candidates_trusted = False
                if (
                    allow_metric_candidate_acceleration
                    and metric_builder_config is not None
                    and metric_builder_config.enabled
                ):
                    metric_candidates_trusted = _metric_candidate_model_is_trusted(
                        proof,
                        metric_report,
                    )
                proof.dep_graph.metric_candidate_acceleration_enabled = (
                    metric_candidates_trusted
                )
                _runner_phase_event(
                    "metric_candidate_validation_end",
                    enabled=metric_candidates_trusted,
                    construction_only=True,
                )
                break

            all_check = True
            last_phase = "goal_numerical_check"
            proof.goals = [
                notNone(Statement.from_tokens(goal, proof.dep_graph))
                for goal in problemJGEX.goals
            ]
            for goal in proof.goals:
                if not goal.check_numerical():
                    all_check = False
                    err = ConstructionError(
                        f"Goal numerical check failed: {goal.to_str()}"
                    )
                    break
            if all_check:
                # A fully built and numerically validated metric model is the
                # only mode in which DDAR may use coordinate candidates as an
                # optional matching accelerator. Symbolic fallback builds keep
                # this flag false.
                proof.dep_graph.metric_candidate_acceleration_enabled = True
                break

        else:
            _runner_phase_event("proof_build_problem_error", error=repr(err))
            raise ProofBuildError(
                phase=last_phase,
                attempts=max_attempts,
                cause=err,
            ) from err

        _runner_phase_event(
            "proof_build_problem_end",
            attempts_used=attempt_index,
            dep_graph_size=len(proof.dep_graph.hyper_graph),
        )
        return proof

    @classmethod
    def build_problemJGEX_fallback(
        cls,
        problemJGEX: ProblemJGEX,
        defsJGEX: dict[str, DefinitionJGEX],
        problem_path: Optional[Path],
        max_attempts: int,
        fallback_config: SymbolicFallbackConfig,
        use_visual_segments: bool = True,
        visible_segments: Optional[Collection[tuple[str, str]]] = None,
        *,
        rng: "Generator",
    ) -> ProofState:
        """Build a fresh symbolic proof state without metric optimization.

        Explicit assumptions remain axioms. Coordinates are used later only for
        lazy topology premises that are absent from the dependency graph.
        """

        err: Exception = ConstructionError(
            f"Symbolic fallback construction failed {max_attempts} times"
        )
        last_phase = "initialization"
        explicit_names = explicit_coordinate_point_names(problemJGEX)
        priors = load_coordinate_priors(
            fallback_config.prior_json,
            problemJGEX.name,
        )
        priors.update(normalize_coordinate_priors(fallback_config.point_coords))
        _runner_phase_event(
            "proof_fallback_build_start",
            max_attempts=max_attempts,
            construction_count=len(problemJGEX.constructions),
            assumption_count=len(problemJGEX.assumptions),
            prior_count=len(priors),
        )

        for attempt_index in range(1, max_attempts + 1):
            try:
                last_phase = "proof_state_initialization"
                proof = ProofState(rng=rng, defs=defsJGEX)
                dep_graph = proof.dep_graph
                dep_graph.symbolic_fallback_mode = True
                dep_graph.metric_candidate_acceleration_enabled = False
                dep_graph.symbolic_fallback_topology_tolerance = float(
                    fallback_config.topology_tolerance
                )
                dep_graph.soft_build_mode = True
                dep_graph.use_visual_segments = use_visual_segments
                if visible_segments:
                    dep_graph.add_visible_segments(visible_segments)

                last_phase = "construction"
                for construction in problemJGEX.constructions:
                    proof.add_construction(
                        construction,
                        update_matcher=False,
                    )

                last_phase = "coordinate_prior"
                prior_report = apply_coordinate_priors(
                    proof,
                    priors,
                    explicit_point_names=explicit_names,
                )
                dep_graph.symbolic_fallback_prior_report = prior_report.to_dict()

                last_phase = "assumptions"
                proof.add_assumptions(
                    problemJGEX.assumptions,
                    update_matcher=False,
                )
                dep_graph.soft_build_mode = False

                last_phase = "goals"
                goals: list[Statement] = []
                for goal_tokens in problemJGEX.goals:
                    goal = Statement.from_tokens(goal_tokens, dep_graph)
                    if goal is None:
                        raise ConstructionError(
                            f"Failed to parse goal: {' '.join(goal_tokens)}"
                        )
                    goals.append(goal)
                proof.goals = goals

                last_phase = "matcher_update"
                if problem_path:
                    proof.problem_path = problem_path
                    proof.runtime_cache = runtime_cache_path(problem_path)
                proof.matcher.update(proof.runtime_cache)
                proof.symbolic_fallback_report = {
                    "build_mode": "symbolic_fallback",
                    "attempts_used": attempt_index,
                    "coordinate_prior": prior_report.to_dict(),
                    "dep_graph_size": len(dep_graph.hyper_graph),
                }
                _runner_phase_event(
                    "proof_fallback_build_end",
                    attempts_used=attempt_index,
                    dep_graph_size=len(dep_graph.hyper_graph),
                    prior_applied_count=prior_report.applied_count,
                )
                return proof
            except (
                InvalidIntersectError,
                InvalidReduceError,
                ConstructionError,
                PointTooCloseError,
                PointTooFarError,
                ValueError,
            ) as exc:
                err = exc
                _runner_phase_event(
                    "proof_fallback_attempt_error",
                    attempt=attempt_index,
                    phase=last_phase,
                    error=repr(exc),
                )

        _runner_phase_event(
            "proof_fallback_build_error",
            phase=last_phase,
            error=repr(err),
        )
        raise ProofBuildError(
            phase=last_phase,
            attempts=max_attempts,
            cause=err,
            build_mode="symbolic_fallback",
        ) from err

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
        symbolic_fallback_mode = bool(
            getattr(self.dep_graph, "symbolic_fallback_mode", False)
        )
        if symbolic_fallback_mode and is_topology_statement(dep.statement):
            return ensure_lazy_topology_statement(
                dep.statement,
                reason=dep.reason,
                why=dep.why,
            )
        dep.add(skip_numerical_check=symbolic_fallback_mode)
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
