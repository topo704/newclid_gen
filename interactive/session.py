from __future__ import annotations

from fractions import Fraction
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from newclid.agent.ddarn import DDARN
from newclid.algebraic_reasoning.closures.length_closure import (
    LengthClosureContext,
    run_length_closure,
)
from newclid.algebraic_reasoning.closures.angle_closure import (
    AngleClosureContext,
    run_angle_closure,
)
from newclid.dependencies.dependency import Dependency
from newclid.interactive.feedback import format_failure, format_success
from newclid.interactive.prove_feedback import analyze_prove_feedback
from newclid.numeric_solver import NumericGoalSolver
from newclid.statement import Statement
from newclid.symbolic_fallback import is_topology_statement
from newclid.tools import (
    atomize,
    fraction_to_len,
    str_to_fraction,
    str_to_length_expr,
    str_to_ordinary_angle_fraction,
)

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.dependencies.dependency import Dependency
    from newclid.formulations.rule import Rule
    from newclid.proof import ProofState


COMPUTE_GOALS = {
    "lcompute",
    "rcompute",
    "acompute",
    "angle3_compute",
    "scompute",
    "scompute_affine",
    "pcompute",
    "radius_compute",
    "circumference_compute",
    "arc_measure_compute",
    "arc_length_compute",
    "cos_compute",
    "sin_compute",
    "tan_compute",
    "length_affine",
    "angle3_affine",
    "area3_affine",
}

LENGTH_PROVE_GOALS = {
    "lconst",
    "l2const",
    "cong",
    "rconst",
    "length_affine",
}

ANGLE_PROVE_GOALS = {
    "angle3_const",
    "angle3_eq",
    "angle3_supp",
    "angle3_affine",
    "perp",
}


class InteractiveSolverSession:
    def __init__(
        self,
        proof: "ProofState",
        rules: list["Rule"],
        config: dict,
        problem: str | None = None,
    ) -> None:
        self.proof = proof
        self.rules = rules
        self.config = config or {}
        self.problem = problem
        self.proof.dep_graph.use_visual_segments = bool(
            self.config.get("use_visual_segments", True)
        )
        if not self.config.get("ddar_metric_candidate_acceleration", True):
            self.proof.dep_graph.metric_candidate_acceleration_enabled = False

    def _include_premises_in_feedback(self) -> bool:
        return bool(self.config.get("llm_include_premises", False))

    def _solve_goal_trace_enabled(self) -> bool:
        explicit = os.getenv("GENESISGEO_SOLVE_GOAL_TRACE")
        if explicit is not None:
            return explicit != "0"
        return os.getenv("GENESISGEO_RUNNER_PHASE_LOG") is not None

    def _trace_jsonable(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): self._trace_jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self._trace_jsonable(v) for v in value]
        return value

    def _write_goal_trace(self, event: str, goal: Statement | None, **payload: Any) -> None:
        if not self._solve_goal_trace_enabled():
            return
        problem_path = getattr(self.proof, "problem_path", None)
        if problem_path is None:
            return
        try:
            trace_path = Path(problem_path) / "solve_goal_trace.jsonl"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "event": event,
                "time": time.time(),
                "perf_time": time.perf_counter(),
                "goal": goal.to_str() if goal is not None else None,
                "graph_size": len(self.proof.dep_graph.hyper_graph),
            }
            record.update(payload)
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(self._trace_jsonable(record), ensure_ascii=False) + "\n")
                fh.flush()
        except Exception:
            return

    def _format_success(
        self,
        goal: Statement,
        *,
        dependency: Any = None,
        debug: Any = None,
        before_facts: Any = None,
        after_facts: Any = None,
    ) -> dict[str, Any]:
        return format_success(
            goal,
            dependency=dependency,
            debug=debug,
            before_facts=before_facts,
            after_facts=after_facts,
            include_premises=self._include_premises_in_feedback(),
        )

    def _format_failure(self, goal: Statement, payload: Any) -> dict[str, Any]:
        return format_failure(goal, payload)

    def run_goal(self, goal_text: str, mode: str = "auto", timeout: int = 10) -> dict:
        goal = Statement.from_tokens(atomize(goal_text), self.proof.dep_graph)
        if goal is None:
            return {
                "status": "failed",
                "goal": goal_text,
                "blocker": "目标语句无法解析",
                "failure_code": "goal_parse_failed",
                "suggested_next_goals": [],
            }
        self.proof.goals = [goal]
        self._write_goal_trace(
            "run_goal_start",
            goal,
            requested_mode=mode,
            timeout=timeout,
        )

        if mode == "auto":
            mode = "compute" if goal.predicate.NAME in COMPUTE_GOALS else "prove"
        self._write_goal_trace("run_goal_mode_selected", goal, mode=mode)
        if mode == "compute":
            result = self._run_compute_goal(goal, timeout=timeout)
            self._write_goal_trace(
                "run_goal_end",
                goal,
                mode=mode,
                status=result.get("status"),
                success=result.get("success"),
                failure_code=result.get("failure_code"),
            )
            return result
        if mode == "prove":
            result = self._run_prove_goal(goal, timeout=timeout)
            self._write_goal_trace(
                "run_goal_end",
                goal,
                mode=mode,
                status=result.get("status"),
                success=result.get("success"),
                failure_code=result.get("failure_code"),
            )
            return result
        result = self._format_failure(goal, {"unsupported_reason": f"unsupported_mode:{mode}"})
        self._write_goal_trace(
            "run_goal_end",
            goal,
            mode=mode,
            status=result.get("status"),
            success=result.get("success"),
            failure_code=result.get("failure_code"),
        )
        return result

    def _fact_snapshot(self) -> set[str]:
        return {statement.to_str() for statement in self.proof.dep_graph.hyper_graph}

    def _geometric_fact_snapshot(self) -> dict[str, dict[str, Any]]:
        """Keep retry diagnostics tied to the strict facts DDAR actually added."""
        snapshot: dict[str, dict[str, Any]] = {}
        for statement, dependency in self.proof.dep_graph.hyper_graph.items():
            snapshot[statement.to_str()] = {
                "statement": statement.to_str(),
                "predicate": statement.predicate.NAME,
                "reason": dependency.reason,
                "premises": [premise.to_str() for premise in dependency.why],
            }
        return snapshot

    def _equation_snapshot(self) -> dict[str, dict[str, Any]]:
        """Capture persistent algebraic records so DDAR retry gains are auditable."""
        ar = self.proof.dep_graph.ar
        systems = {
            "length": ar.length_system.equations_by_key.values(),
            "ratio": ar.ratio_system.equations_by_key.values(),
            "angle3": ar.angle3_system._all_records(),
            "area3": ar.area3_system.system.equations_by_key.values(),
            "residual": ar.residual_pool.active.values(),
        }
        snapshot: dict[str, dict[str, Any]] = {}
        for system_name, records in systems.items():
            for record in records:
                key = f"{system_name}::{record.canonical_key}"
                snapshot[key] = {
                    "system": system_name,
                    "equation_key": record.canonical_key,
                    "equation": str(record.eq),
                    "kind": record.kind,
                    "source_rule": record.source_rule,
                    "source_predicates": list(record.source_predicates),
                    "dependencies": [statement.to_str() for statement in record.dependencies],
                }
        return snapshot

    @staticmethod
    def _snapshot_delta(
        before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return [after[key] for key in sorted(after.keys() - before.keys())]

    def _goal_numerical_gate(self, goal: Statement) -> tuple[bool, str]:
        """Apply numerical checks according to the current build mode.

        Strict builds use the supplied coordinates as a validation source.  In
        symbolic fallback, ordinary metric goals must be decided by the proof
        graph/DDAR rather than by YOLO or projected coordinates.  Topological
        facts remain coordinate-guarded because their point order/orientation
        is still needed to avoid accepting an invalid fallback configuration.
        """
        fallback = bool(
            getattr(self.proof.dep_graph, "symbolic_fallback_mode", False)
        )
        if fallback and not is_topology_statement(goal):
            return True, "skipped_fallback_metric"
        if fallback:
            return goal.check_numerical(), "fallback_topology_guard"
        return goal.check_numerical(), "strict_metric_check"

    def _materialize_if_proved(self, goal: Statement) -> tuple[bool, "Dependency | None", dict[str, Any]]:
        dep_graph = self.proof.dep_graph
        if goal in dep_graph.hyper_graph:
            return True, dep_graph.hyper_graph[goal], {"path": "already_in_hyper_graph"}
        numerical_ok, numerical_mode = self._goal_numerical_gate(goal)
        if not numerical_ok:
            return False, None, {
                "path": "numerical_check",
                "numerical_check_mode": numerical_mode,
                "unsupported_reason": "numerical_check_failed",
            }
        if not goal.predicate.check(goal):
            return False, None, {"path": "predicate_check", "unsupported_reason": "predicate_check_failed"}
        dep = goal.predicate.why(goal)
        if dep is None:
            return False, None, {"path": "predicate_why", "unsupported_reason": "dependency_not_available"}
        if goal not in dep_graph.hyper_graph:
            dep.add()
        if goal.predicate.NAME == "perp":
            dep_graph.mark_metric_verified_perp(goal)
        return True, dep_graph.hyper_graph.get(goal, dep), {"path": "materialized"}

    def _run_prove_goal(self, goal: Statement, timeout: int = 10) -> dict:
        before = self._fact_snapshot()
        ok, dep, debug = self._materialize_if_proved(goal)
        if ok:
            return self._format_success(goal, dependency=dep, debug=debug, before_facts=before, after_facts=self._fact_snapshot())

        agent = DDARN()
        fallback = bool(
            getattr(self.proof.dep_graph, "symbolic_fallback_mode", False)
        )
        ddar_debug = agent.run(
            self.proof,
            self.rules,
            timeout=timeout,
            goal_check_mode="logical_only" if fallback else "full",
        )
        ok, dep, materialize_debug = self._materialize_if_proved(goal)
        if ok:
            debug = {"direct": debug, "ddar": ddar_debug, "materialize": materialize_debug}
            return self._format_success(goal, dependency=dep, debug=debug, before_facts=before, after_facts=self._fact_snapshot())

        angle_result = None
        if goal.predicate.NAME in ANGLE_PROVE_GOALS and self.config.get("use_angle_closure", True):
            angle_result = self._try_prove_by_angle_closure(goal, before)
            if angle_result.get("success"):
                return angle_result

        compute_check = self._try_prove_by_compute_check(goal)
        if compute_check.get("success"):
            return compute_check
        failure_payload = {
            "direct": debug,
            "ddar": ddar_debug,
            "materialize": materialize_debug,
            "compute_check": compute_check,
        }
        if angle_result is not None:
            failure_payload["angle_closure"] = angle_result
        if compute_check.get("reason") not in {None, "unsupported_compute_check_goal"}:
            failure_payload["reason"] = compute_check.get("reason")
            if isinstance(compute_check.get("numeric_debug"), dict):
                failure_payload["numeric_debug"] = compute_check.get("numeric_debug")
        try:
            prove_feedback = analyze_prove_feedback(
                goal,
                self.rules,
                self.proof.dep_graph,
                failure_payload,
            )
        except Exception as exc:
            prove_feedback = {"error": f"{type(exc).__name__}: {exc}"}
        if prove_feedback:
            failure_payload["prove_feedback"] = prove_feedback
        return self._format_failure(goal, failure_payload)

    def _compute_config(self) -> dict[str, Any]:
        config = dict(self.config)
        config["numeric_writeback"] = True
        config["numeric_symbolic_feedback"] = False
        return config

    def _is_strict_symbolic_debug(self, debug: dict[str, Any] | None) -> bool:
        debug = debug or {}
        if debug.get("strict_validation") is False:
            return False
        method = str(debug.get("method") or "")
        if method == "coordinate_rationalized":
            return False
        return True

    def _non_strict_failure_payload(self, debug: dict[str, Any], *, reason: str | None = None) -> dict[str, Any]:
        strict_reason = str(debug.get("strict_validation_reason") or "")
        if reason is None and strict_reason == "coordinate_model_only":
            reason = "coordinate_model_only"
        return {
            "reason": reason or "numerically_true_but_symbolically_unproven",
            "numeric_debug": debug,
            "unsupported_reason": reason or "numerically_true_but_symbolically_unproven",
        }

    def _goal_point_names(self, goal: Statement) -> set[str]:
        names: set[str] = set()
        for arg in goal.args:
            name = getattr(arg, "name", None)
            if name:
                names.add(str(name))
        return names

    def _debug_blocker_rows(self, debug: dict[str, Any]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []

        def visit(value: Any) -> None:
            if isinstance(value, dict):
                if any(
                    key in value
                    for key in (
                        "missing_core_predicates",
                        "missing_quantities",
                        "missing_lengths",
                        "missing_terms",
                        "reason",
                    )
                ):
                    rows.append(value)
                for item in value.values():
                    visit(item)
            elif isinstance(value, list):
                for item in value:
                    visit(item)

        for key in ("closure_blockers", "blockers", "length_closure_debug", "angle_closure_debug"):
            if key in debug:
                visit(debug[key])
        return rows

    def _has_goal_relevant_blocker(self, goal: Statement, debug: dict[str, Any]) -> bool:
        goal_names = self._goal_point_names(goal)
        if not goal_names:
            return False
        blockers = self._debug_blocker_rows(debug)
        if not blockers:
            return False
        for blocker in blockers:
            text = json.dumps(blocker, ensure_ascii=False, default=str)
            if any(name in text for name in goal_names):
                return True
        return False

    def _should_retry_compute_after_first_pass(
        self,
        goal: Statement,
        result: Any,
        retryable_scompute_reasons: set[str],
    ) -> tuple[bool, str]:
        if not self.config.get("compute_symbolic_retry", True):
            return False, "retry_disabled_by_config"

        retry_reason = str(result.debug.get("unsupported_reason") or "")
        retry_goal, _retry_goal_reason = self._compute_retry_goal(goal, result)
        goal_name = goal.predicate.NAME
        retryable_rcompute_reasons = {
            "missing_length_for_ratio",
            "unsupported_symbolic_ratio",
        }
        retryable_affine_reasons = {
            "affine_relation_not_proven",
            "numerically_true_but_symbolically_unproven",
        }
        should_retry_compute = (
            goal_name in {"angle3_compute", "angle3_affine"}
            or (
                goal_name == "lcompute"
                and self.config.get("compute_symbolic_retry_lcompute", False)
            )
            or (
                goal_name in {"scompute", "scompute_affine"}
                and retry_reason in retryable_scompute_reasons
                and self.config.get("compute_symbolic_retry_scompute", False)
            )
            or (
                goal_name == "rcompute"
                and retry_reason in retryable_rcompute_reasons
                and self.config.get("compute_symbolic_retry_rcompute", False)
            )
            or (
                goal_name == "pcompute"
                and retry_reason == "missing_perimeter_side"
                and self.config.get("compute_symbolic_retry_pcompute", False)
            )
            or (
                goal_name == "length_affine"
                and retry_reason in retryable_affine_reasons
                and self.config.get("compute_symbolic_retry_length_affine", False)
            )
            or (
                goal_name == "area3_affine"
                and retry_reason in retryable_affine_reasons
                and self.config.get("compute_symbolic_retry_area_affine", False)
            )
            or (
                goal_name in {"cos_compute", "sin_compute", "tan_compute"}
                and retry_goal is not None
                and self.config.get("compute_symbolic_retry_trig", False)
            )
            or (
                goal_name in {"radius_compute", "circumference_compute", "arc_length_compute"}
                and retry_reason
                in {
                    "missing_radius",
                    "missing_arc_radius",
                    "missing_arc_measure",
                    "missing_arc_order",
                    "coordinate_model_only",
                }
                and retry_goal is not None
                and self.config.get(
                    f"compute_symbolic_retry_{goal_name.removesuffix('_compute')}",
                    True,
                )
            )
            or (
                goal_name == "arc_measure_compute"
                and retry_goal is not None
            )
        )
        if not should_retry_compute:
            return False, "goal_not_retryable"

        if not result.debug.get("solved"):
            if (
                goal.predicate.NAME == "angle3_compute"
                and self.config.get("compute_symbolic_retry_require_goal_blocker", True)
                and not self._has_goal_relevant_blocker(goal, result.debug)
            ):
                return False, "skip_retry_no_goal_relevant_blocker"
            return True, "unsolved_first_pass"

        if self._is_strict_symbolic_debug(result.debug):
            return False, "already_strict_symbolic"

        method = str(result.debug.get("method") or "")
        strict_reason = str(result.debug.get("strict_validation_reason") or "")
        allow_after_coordinate_only = bool(
            self.config.get("compute_symbolic_retry_after_coordinate_only", False)
        )
        if (
            method == "coordinate_rationalized"
            and strict_reason == "coordinate_model_only"
            and not allow_after_coordinate_only
        ):
            return False, "skip_coordinate_model_only_retry"

        return True, "non_strict_first_pass"

    def _accept_strict_support_without_materialization(
        self,
        goal: Statement,
        before_facts: set[str],
        debug: dict[str, Any],
        *,
        tag: str,
    ) -> dict[str, Any]:
        success_debug = dict(debug)
        success_debug["path"] = tag
        success_debug["accepted_without_materialization"] = True
        response = self._format_success(
            goal,
            dependency=None,
            debug=success_debug,
            before_facts=before_facts,
            after_facts=self._fact_snapshot(),
        )
        response["success"] = True
        return response

    @staticmethod
    def _angle_relation_mentions_goal(statement: Statement, goal: Statement) -> bool:
        target = tuple(point.name for point in goal.args[:3])
        target_reversed = (target[2], target[1], target[0])
        args = tuple(point.name for point in statement.args if hasattr(point, "name"))
        triples: tuple[tuple[str, ...], ...]
        if statement.predicate.NAME in {"angle3_eq", "angle3_supp"} and len(args) >= 6:
            triples = (args[:3], args[3:6])
        elif statement.predicate.NAME in {"angle3_const", "angle3_value"} and len(args) >= 3:
            triples = (args[:3],)
        else:
            return False
        return any(triple in {target, target_reversed} for triple in triples)

    def _materialize_goal_relevant_angle_theorems(self, goal: Statement) -> int:
        if goal.predicate.NAME != "angle3_compute":
            return 0
        if not self.config.get("angle3_goal_relevant_theorem_pass", True):
            return 0

        angle_conclusions = {"angle3_const", "angle3_value", "angle3_eq", "angle3_supp"}
        derived_triangle_premises = {"contri", "contrir", "simtri", "simtrir"}
        added = 0
        for rule in self.rules:
            if not any(conclusion[0] in angle_conclusions for conclusion in rule.conclusions):
                continue
            # Existing congruent/similar-triangle facts are already bridged by
            # their predicates. This focused pass only runs direct angle rules.
            if rule.premises and rule.premises[0][0] in derived_triangle_premises:
                continue
            for dep in self.proof.match_theorem(rule):
                if dep.statement in self.proof.dep_graph.hyper_graph:
                    continue
                if not self._angle_relation_mentions_goal(dep.statement, goal):
                    continue
                # The conclusion is justified by strict symbolic premises; the
                # optimized drawing may only satisfy it approximately.
                dep.add(skip_numerical_check=True)
                added += 1
        return added

    def _solve_compute_goal(self, compute_goal: Statement):
        numeric_solver = NumericGoalSolver(
            proof_state=self.proof,
            problem=self.problem or "",
            goals=[compute_goal],
            config=self._compute_config(),
        )
        return numeric_solver.solve_goal(compute_goal)

    def _statement_from_tokens(self, tokens: tuple[str, ...]) -> Statement | None:
        return Statement.from_tokens(tokens, self.proof.dep_graph)

    def _compute_retry_goal(
        self,
        goal: Statement,
        result: Any,
    ) -> tuple[Statement | None, str]:
        """Return the symbolic subgoal to resolve after a DDAR retry."""
        goal_name = goal.predicate.NAME

        def parse_goal(text: Any, expected: str | None = None) -> Statement | None:
            fallback_text = str(text or "").strip()
            if not fallback_text:
                return None
            fallback_goal = self._statement_from_tokens(tuple(fallback_text.split()))
            if fallback_goal is None:
                return None
            if expected is not None and fallback_goal.predicate.NAME != expected:
                return None
            return fallback_goal

        if goal_name in {"cos_compute", "sin_compute", "tan_compute"}:
            if not self.config.get("compute_symbolic_retry_trig", True):
                return None, "trig_retry_disabled_by_config"
            feedback = result.debug.get("trig_target_feedback")
            if not isinstance(feedback, dict):
                return None, "trig_angle_fallback_missing"
            fallback_goal = parse_goal(
                feedback.get("angle_fallback_goal"), "angle3_compute"
            )
            if fallback_goal is None:
                return None, "trig_angle_fallback_missing"
            return fallback_goal, "trig_angle_fallback"

        if goal_name == "radius_compute":
            if not self.config.get("compute_symbolic_retry_radius", True):
                return None, "radius_retry_disabled_by_config"
            feedback = result.debug.get("radius_feedback")
            if not isinstance(feedback, dict):
                return None, "radius_length_fallback_missing"
            for text in feedback.get("fallback_goals") or []:
                fallback_goal = parse_goal(text, "lcompute")
                if fallback_goal is not None:
                    return fallback_goal, "radius_length_fallback"
            return None, "radius_length_fallback_missing"

        if goal_name == "circumference_compute":
            if not self.config.get("compute_symbolic_retry_circumference", True):
                return None, "circumference_retry_disabled_by_config"
            feedback = result.debug.get("circumference_feedback")
            radius_feedback = feedback.get("radius_feedback") if isinstance(feedback, dict) else None
            if isinstance(radius_feedback, dict):
                for text in radius_feedback.get("fallback_goals") or []:
                    fallback_goal = parse_goal(text, "lcompute")
                    if fallback_goal is not None:
                        return fallback_goal, "circumference_radius_length_fallback"
            if goal.args:
                fallback_goal = self._statement_from_tokens(
                    ("radius_compute", goal.args[0].name)
                )
                if fallback_goal is not None:
                    return fallback_goal, "circumference_radius_fallback"
            return None, "circumference_radius_fallback_missing"

        if goal_name == "arc_length_compute":
            if not self.config.get("compute_symbolic_retry_arc_length", True):
                return None, "arc_length_retry_disabled_by_config"
            feedback = result.debug.get("arc_length_feedback")
            if isinstance(feedback, dict) and feedback.get("radius_status") == "missing":
                for text in feedback.get("radius_fallback_goals") or []:
                    fallback_goal = parse_goal(text, "lcompute")
                    if fallback_goal is not None:
                        return fallback_goal, "arc_length_radius_length_fallback"
                if goal.args:
                    fallback_goal = self._statement_from_tokens(
                        ("radius_compute", goal.args[0].name)
                    )
                    if fallback_goal is not None:
                        return fallback_goal, "arc_length_radius_fallback"
            if isinstance(feedback, dict) and feedback.get("arc_measure_status") == "missing":
                if len(goal.args) >= 3:
                    a = goal.args[1]
                    b = goal.args[-1]
                    fallback_goal = self._statement_from_tokens(
                        ("angle3_compute", a.name, goal.args[0].name, b.name)
                    )
                    if fallback_goal is not None:
                        return fallback_goal, "arc_length_angle_fallback"
            return None, "arc_length_dependency_fallback_missing"

        if goal_name == "scompute" and result.debug.get("unsupported_reason") == "missing_radius":
            for text in result.debug.get("fallback_goals") or []:
                fallback_goal = parse_goal(text, "lcompute")
                if fallback_goal is not None:
                    return fallback_goal, "area_radius_length_fallback"
            return None, "area_radius_fallback_missing"

        if goal_name != "arc_measure_compute":
            return goal, "original_goal"
        if not self.config.get("compute_symbolic_retry_arc_measure", True):
            return None, "arc_measure_retry_disabled_by_config"
        feedback = result.debug.get("arc_measure_feedback")
        if not isinstance(feedback, dict):
            return None, "arc_measure_fallback_missing"
        fallback_text = str(feedback.get("angle_fallback_goal") or "").strip()
        if not fallback_text:
            return None, "arc_measure_fallback_missing"
        fallback_goal = parse_goal(fallback_text)
        if fallback_goal is None:
            return None, "arc_measure_fallback_parse_failed"
        if fallback_goal.predicate.NAME != "angle3_compute":
            return None, "arc_measure_fallback_unsupported"
        return fallback_goal, "arc_measure_angle_fallback"

    def _angle_value(self, value: Any, *, ordinary: bool = False) -> Fraction | None:
        if isinstance(value, Fraction):
            return value if ordinary else value % 1
        if value is None:
            return None
        try:
            return (
                str_to_ordinary_angle_fraction(str(value))
                if ordinary
                else str_to_fraction(str(value))
            )
        except Exception:
            return None

    def _length_equal(self, computed: Any, expected: Any) -> bool:
        if computed is None or expected is None:
            return False
        try:
            left = str_to_length_expr(str(computed))
            right = expected if not isinstance(expected, str) else str_to_length_expr(expected)
            if sp is not None:
                return sp.simplify(left - right) == 0
            return left == right
        except Exception:
            try:
                return float(computed) == float(expected)
            except Exception:
                return False

    def _ratio_value(self, value: Any) -> Fraction | None:
        if isinstance(value, Fraction):
            return value
        if value is None:
            return None
        try:
            return str_to_fraction(str(value))
        except Exception:
            return None

    def _compute_check_success(
        self,
        goal: Statement,
        compute_goal: Statement,
        compute_debug: dict[str, Any],
        before_facts: set[str],
        *,
        materialize_debug: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ok, dep, debug = self._materialize_if_proved(goal)
        if not ok:
            try:
                dep = goal.predicate.why(goal)
            except Exception as exc:
                return {
                    "success": False,
                    "reason": "materialize_after_compute_failed",
                    "compute_goal": compute_goal.to_str(),
                    "compute_debug": compute_debug,
                    "materialize_debug": {
                        "path": "predicate_why",
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                }
            if dep is not None:
                try:
                    dep.add()
                except Exception as exc:
                    return {
                        "success": False,
                        "reason": "materialize_after_compute_failed",
                        "compute_goal": compute_goal.to_str(),
                        "compute_debug": compute_debug,
                        "materialize_debug": {
                            "path": "dep_add",
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                    }
                ok, dep, debug = self._materialize_if_proved(goal)
        if not ok:
            return self._accept_strict_support_without_materialization(
                goal,
                before_facts,
                {
                    "compute_goal": compute_goal.to_str(),
                    "compute_debug": compute_debug,
                    "materialize_debug": materialize_debug or debug,
                },
                tag="compute_check_without_materialization",
            )
        success_debug = {
            "path": "compute_check_fallback",
            "compute_goal": compute_goal.to_str(),
            "compute_debug": compute_debug,
            "materialize_debug": materialize_debug or debug,
        }
        response = self._format_success(
            goal,
            dependency=dep,
            debug=success_debug,
            before_facts=before_facts,
            after_facts=self._fact_snapshot(),
        )
        response["success"] = True
        response["compute_check"] = success_debug
        return response

    def _run_single_compute_check(
        self,
        goal: Statement,
        compute_tokens: tuple[str, ...],
        expected: Any,
        compare_kind: str,
        before_facts: set[str],
    ) -> dict[str, Any]:
        compute_goal = self._statement_from_tokens(compute_tokens)
        if compute_goal is None:
            return {
                "success": False,
                "reason": "compute_goal_parse_failed",
                "compute_goal": " ".join(compute_tokens),
            }
        result = self._solve_compute_goal(compute_goal)
        compute_debug = dict(result.debug)
        compute_debug.setdefault("goal", compute_goal.to_str())
        compute_debug.setdefault("goal_type", compute_goal.predicate.NAME)
        if compute_debug.get("answer") is None:
            inserted = result.inserted_statement
            if inserted is not None and inserted.predicate.NAME in {"lconst", "sconst"}:
                compute_debug["answer"] = fraction_to_len(inserted.args[-1])
            elif inserted is not None and inserted.predicate.NAME == "rconst":
                compute_debug["answer"] = str(inserted.args[-1])
            elif inserted is not None and inserted.predicate.NAME in {"aconst", "angle3_const"}:
                compute_debug["answer"] = str(inserted.args[-1])
        if not compute_debug.get("solved"):
            return {
                "success": False,
                "reason": "compute_check_failed",
                "compute_goal": compute_goal.to_str(),
                "numeric_debug": compute_debug,
            }
        if not self._is_strict_symbolic_debug(compute_debug):
            return {
                "success": False,
                "reason": "numerically_true_but_symbolically_unproven",
                "compute_goal": compute_goal.to_str(),
                "numeric_debug": compute_debug,
            }

        computed = compute_debug.get("answer")
        if compare_kind == "ordinary_angle":
            got = self._angle_value(computed, ordinary=True)
            want = expected if isinstance(expected, Fraction) else self._angle_value(expected, ordinary=True)
            matched = got == want
        elif compare_kind == "angle":
            got = self._angle_value(computed)
            want = expected if isinstance(expected, Fraction) else self._angle_value(expected)
            matched = got == want
        elif compare_kind == "length":
            matched = self._length_equal(computed, expected)
        elif compare_kind == "ratio":
            matched = self._ratio_value(computed) == (
                expected if isinstance(expected, Fraction) else self._ratio_value(expected)
            )
        else:
            matched = False

        if not matched:
            return {
                "success": False,
                "reason": "compute_value_mismatch",
                "compute_goal": compute_goal.to_str(),
                "computed": computed,
                "expected": fraction_to_len(expected) if compare_kind == "length" else str(expected),
                "numeric_debug": compute_debug,
            }
        return self._compute_check_success(goal, compute_goal, compute_debug, before_facts)

    def _try_prove_cong_by_compute_check(self, goal: Statement, before_facts: set[str]) -> dict[str, Any]:
        args = goal.args
        if len(args) < 4:
            return {"success": False, "reason": "unsupported_compute_check_goal"}
        a, b, c, d = args[:4]
        affine = self._statement_from_tokens(
            ("length_affine", a.name, b.name, "1", c.name, d.name, "-1", "0")
        )
        affine_result_debug = None
        if affine is not None:
            affine_result = self._solve_compute_goal(affine)
            affine_result_debug = dict(affine_result.debug)
            if affine_result_debug.get("solved") and self._is_strict_symbolic_debug(affine_result_debug):
                ok, dep, materialize_debug = self._materialize_if_proved(goal)
                if ok:
                    success_debug = {
                        "path": "compute_check_fallback",
                        "compute_goal": affine.to_str(),
                        "compute_debug": affine_result_debug,
                        "materialize_debug": materialize_debug,
                    }
                    response = self._format_success(
                        goal,
                        dependency=dep,
                        debug=success_debug,
                        before_facts=before_facts,
                        after_facts=self._fact_snapshot(),
                    )
                    response["success"] = True
                    response["compute_check"] = success_debug
                    return response

        left = self._statement_from_tokens(("lcompute", a.name, b.name))
        right = self._statement_from_tokens(("lcompute", c.name, d.name))
        if left is None or right is None:
            return {"success": False, "reason": "compute_goal_parse_failed"}
        left_result = self._solve_compute_goal(left)
        right_result = self._solve_compute_goal(right)
        left_debug = dict(left_result.debug)
        right_debug = dict(right_result.debug)
        if not left_debug.get("solved") or not right_debug.get("solved"):
            return {
                "success": False,
                "reason": "compute_check_failed",
                "numeric_debug": {
                    "length_affine": affine_result_debug,
                    "left": left_debug,
                    "right": right_debug,
                },
            }
        if not self._is_strict_symbolic_debug(left_debug) or not self._is_strict_symbolic_debug(right_debug):
            return {
                "success": False,
                "reason": "numerically_true_but_symbolically_unproven",
                "numeric_debug": {"left": left_debug, "right": right_debug},
            }
        if not self._length_equal(left_debug.get("answer"), right_debug.get("answer")):
            return {
                "success": False,
                "reason": "compute_value_mismatch",
                "computed": [left_debug.get("answer"), right_debug.get("answer")],
                "expected": "equal lengths",
                "numeric_debug": {"left": left_debug, "right": right_debug},
            }
        compute_goal = affine or left
        return self._compute_check_success(
            goal,
            compute_goal,
            {"left": left_debug, "right": right_debug, "length_affine": affine_result_debug},
            before_facts,
        )

    def _try_prove_by_length_closure(self, goal: Statement, before_facts: set[str]) -> dict[str, Any]:
        solver = NumericGoalSolver(
            proof_state=self.proof,
            problem=self.problem or "",
            goals=[goal],
            config=self._compute_config(),
        )
        relevant_names = solver._collect_relevant_point_names(goal)
        closure_result = run_length_closure(
            LengthClosureContext(
                goal=goal,
                solver=solver,
                proof_state=self.proof,
                dep_graph=self.proof.dep_graph,
                relevant_names=relevant_names,
                config=solver.config,
                debug_enabled=solver.debug_enabled,
            )
        )
        if not closure_result.solved:
            return {
                "success": False,
                "reason": closure_result.debug.get("unsupported_reason", "length_closure_failed"),
                "length_closure_debug": closure_result.debug,
                "blockers": closure_result.blockers,
            }

        ok, dep, materialize_debug = self._materialize_if_proved(goal)
        if not ok:
            dep = None
            try:
                dep = goal.predicate.why(goal)
            except Exception:
                dep = None
            if dep is None:
                why = tuple(closure_result.dependency.why) if closure_result.dependency else tuple()
                dep = Dependency.mk(goal, "Length Closure", why)
            if goal not in self.proof.dep_graph.hyper_graph:
                dep.add()
            if goal.predicate.NAME == "perp":
                self.proof.dep_graph.mark_metric_verified_perp(goal)
            ok, dep, materialize_debug = self._materialize_if_proved(goal)
        if not ok:
            return self._accept_strict_support_without_materialization(
                goal,
                before_facts,
                {
                    "length_closure_debug": closure_result.debug,
                    "materialize_debug": materialize_debug,
                },
                tag="length_closure_without_materialization",
            )

        success_debug = {
            "path": "length_closure_fallback",
            "length_closure_debug": closure_result.debug,
            "materialize_debug": materialize_debug,
        }
        response = self._format_success(
            goal,
            dependency=dep,
            debug=success_debug,
            before_facts=before_facts,
            after_facts=self._fact_snapshot(),
        )
        response["success"] = True
        response["length_closure"] = success_debug
        return response

    def _try_prove_eqratio_by_ratio_closure(
        self,
        goal: Statement,
        before_facts: set[str],
    ) -> dict[str, Any]:
        if sp is None:
            return {"success": False, "reason": "sympy_not_available"}
        numerical_ok, numerical_mode = self._goal_numerical_gate(goal)
        if not numerical_ok:
            return {
                "success": False,
                "reason": "numerical_check_failed",
                "numerical_check_mode": numerical_mode,
            }
        if len(goal.args) < 8:
            return {"success": False, "reason": "invalid_eqratio_goal"}

        a, b, c, d, e, f, g, h = goal.args[:8]
        solver = NumericGoalSolver(
            proof_state=self.proof,
            problem=self.problem or "",
            goals=[goal],
            config=self._compute_config(),
        )
        ratio_debug: dict[str, Any] = {}
        attempt = solver._solve_rcompute_via_message_passing(
            goal=goal,
            a=a,
            b=b,
            c=c,
            d=d,
            comparison=(e, f, g, h),
            debug=ratio_debug,
        )
        if attempt is None or attempt.ratio_value is None:
            return {
                "success": False,
                "reason": "eqratio_relation_not_determined",
                "eqratio_ratio_log_debug": ratio_debug,
            }
        try:
            relation_holds = sp.simplify(attempt.ratio_value - 1) == 0
        except Exception:
            relation_holds = False
        if not relation_holds:
            return {
                "success": False,
                "reason": "eqratio_relation_not_zero",
                "computed_ratio_of_ratios": str(attempt.ratio_value),
                "eqratio_ratio_log_debug": ratio_debug,
            }
        if not attempt.dependencies:
            return {
                "success": False,
                "reason": "eqratio_relation_missing_symbolic_support",
                "eqratio_ratio_log_debug": ratio_debug,
            }

        dependency = Dependency.mk(
            goal,
            "Ratio Log Closure",
            tuple(attempt.dependencies),
        )
        if goal not in self.proof.dep_graph.hyper_graph:
            dependency.add()
        ok, materialized_dependency, materialize_debug = self._materialize_if_proved(goal)
        if not ok:
            return {
                "success": False,
                "reason": "eqratio_relation_materialization_failed",
                "materialize_debug": materialize_debug,
                "eqratio_ratio_log_debug": ratio_debug,
            }

        success_debug = {
            "path": "eqratio_ratio_log_closure",
            "computed_ratio_of_ratios": str(attempt.ratio_value),
            "eqratio_ratio_log_debug": ratio_debug,
            "materialize_debug": materialize_debug,
        }
        response = self._format_success(
            goal,
            dependency=materialized_dependency or dependency,
            debug=success_debug,
            before_facts=before_facts,
            after_facts=self._fact_snapshot(),
        )
        response["success"] = True
        response["eqratio_ratio_log_closure"] = success_debug
        return response

    def _try_prove_by_angle_closure(self, goal: Statement, before_facts: set[str]) -> dict[str, Any]:
        solver = NumericGoalSolver(
            proof_state=self.proof,
            problem=self.problem or "",
            goals=[goal],
            config=self._compute_config(),
        )
        relevant_names = solver._collect_relevant_point_names(goal)
        closure = run_angle_closure(
            AngleClosureContext(
                goal=goal,
                solver=solver,
                proof_state=self.proof,
                dep_graph=self.proof.dep_graph,
                relevant_names=relevant_names,
                config=solver.config,
                debug_enabled=solver.debug_enabled,
            )
        )
        if not closure.solved:
            return {
                "success": False,
                "reason": closure.debug.get("unsupported_reason", "angle_closure_failed"),
                "angle_closure_debug": closure.debug,
                "blockers": closure.blockers,
            }

        ok, dep, materialize_debug = self._materialize_if_proved(goal)
        if not ok:
            try:
                dep = goal.predicate.why(goal)
            except Exception:
                dep = None
            if dep is None:
                dep = Dependency.mk(goal, "Angle Closure", closure.dependencies)
            if goal not in self.proof.dep_graph.hyper_graph:
                dep.add()
            ok, dep, materialize_debug = self._materialize_if_proved(goal)
            if not ok and goal in self.proof.dep_graph.hyper_graph:
                dep = self.proof.dep_graph.hyper_graph[goal]
                ok = True
        if not ok:
            return self._accept_strict_support_without_materialization(
                goal,
                before_facts,
                {
                    "angle_closure_debug": closure.debug,
                    "materialize_debug": materialize_debug,
                },
                tag="angle_closure_without_materialization",
            )

        success_debug = {
            "path": "angle_closure_fallback",
            "angle_closure_debug": closure.debug,
            "materialize_debug": materialize_debug,
        }
        response = self._format_success(
            goal,
            dependency=dep,
            debug=success_debug,
            before_facts=before_facts,
            after_facts=self._fact_snapshot(),
        )
        response["success"] = True
        response["angle_closure"] = success_debug
        return response

    def _try_prove_by_compute_check(self, goal: Statement) -> dict:
        before = self._fact_snapshot()
        name = goal.predicate.NAME
        args = goal.args

        if name in LENGTH_PROVE_GOALS:
            closure_result = self._try_prove_by_length_closure(goal, before)
            if closure_result.get("success"):
                return closure_result

        if name == "eqratio":
            return self._try_prove_eqratio_by_ratio_closure(goal, before)

        if name == "angle3_const":
            a, b, c, value = args
            return self._run_single_compute_check(
                goal,
                ("angle3_compute", a.name, b.name, c.name),
                value,
                "ordinary_angle",
                before,
            )

        if name == "lconst":
            a, b, value = args
            return self._run_single_compute_check(
                goal, ("lcompute", a.name, b.name), value, "length", before
            )

        if name == "rconst":
            a, b, c, d, value = args
            return self._run_single_compute_check(
                goal, ("rcompute", a.name, b.name, c.name, d.name), value, "ratio", before
            )

        if name == "sconst":
            shape = args[0]
            points = args[1:-1]
            value = args[-1]
            return self._run_single_compute_check(
                goal,
                ("scompute", shape) + tuple(p.name for p in points),
                value,
                "length",
                before,
            )

        if name == "aconst":
            a, b, c, d, value = args
            return self._run_single_compute_check(
                goal,
                ("acompute", a.name, b.name, c.name, d.name),
                value,
                "angle",
                before,
            )

        if name == "perp":
            a, b, c, d = args
            result = self._run_single_compute_check(
                goal,
                ("acompute", a.name, b.name, c.name, d.name),
                Fraction(1, 2),
                "angle",
                before,
            )
            if result.get("success") or result.get("reason") != "compute_check_failed":
                return result
            return result

        if name == "cong":
            return self._try_prove_cong_by_compute_check(goal, before)

        return {"success": False, "reason": "unsupported_compute_check_goal"}

    def _run_compute_goal(self, goal: Statement, timeout: int | None = None) -> dict:
        before = self._fact_snapshot()
        focused_angle_facts = self._materialize_goal_relevant_angle_theorems(goal)
        if focused_angle_facts:
            self._write_goal_trace(
                "compute_goal_relevant_theorem_pass",
                goal,
                inserted_facts=focused_angle_facts,
            )
        self._write_goal_trace("compute_first_pass_start", goal, timeout=timeout)
        result = self._solve_compute_goal(goal)
        self._write_goal_trace(
            "compute_first_pass_end",
            goal,
            solved=result.debug.get("solved"),
            method=result.debug.get("method"),
            unsupported_reason=result.debug.get("unsupported_reason"),
            strict_validation=result.debug.get("strict_validation"),
        )
        retry_debug = None
        retryable_scompute_reasons = {
            "missing_area_affine_term",
            "missing_area_relation",
            "missing_area_height",
            "missing_parallelogram_height",
            "missing_trapezoid_height",
            "missing_rectangle_side",
            "missing_square_side",
            "missing_rhombus_relation",
            "missing_kite_diagonal",
            "unsupported_polygon_triangulation",
            "missing_radius",
        }
        should_retry, retry_decision_reason = self._should_retry_compute_after_first_pass(
            goal, result, retryable_scompute_reasons
        )
        if should_retry:
            retry_goal, retry_goal_reason = self._compute_retry_goal(goal, result)
            if retry_goal is None:
                should_retry = False
                retry_decision_reason = retry_goal_reason
        if should_retry:
            facts_before_ddar = self._geometric_fact_snapshot()
            equations_before_ddar = self._equation_snapshot()
            first_pass_debug = {
                "solved": bool(result.debug.get("solved")),
                "method": result.debug.get("method"),
                "answer": result.debug.get("answer"),
                "strict_validation": result.debug.get("strict_validation"),
                "strict_validation_reason": result.debug.get("strict_validation_reason"),
                "unsupported_reason": result.debug.get("unsupported_reason"),
            }
            retry_goal_text = retry_goal.to_str()
            retry_goal_theorem_facts = 0
            if retry_goal.predicate.NAME == "angle3_compute":
                retry_goal_theorem_facts = self._materialize_goal_relevant_angle_theorems(
                    retry_goal
                )
                if retry_goal_theorem_facts:
                    self._write_goal_trace(
                        "compute_retry_goal_relevant_theorem_pass",
                        goal,
                        retry_goal=retry_goal_text,
                        inserted_facts=retry_goal_theorem_facts,
                    )
            configured_ddar_timeout = max(
                1,
                int(self.config.get("compute_symbolic_retry_timeout", timeout or 30)),
            )
            ddar_timeout = configured_ddar_timeout
            symbolic_fallback_mode = bool(
                getattr(self.proof.dep_graph, "symbolic_fallback_mode", False)
            )
            if symbolic_fallback_mode and timeout is not None:
                ddar_timeout = min(ddar_timeout, max(1, int(timeout)))
            self._write_goal_trace(
                "compute_retry_ddar_start",
                goal,
                ddar_timeout=max(1, ddar_timeout),
                configured_ddar_timeout=configured_ddar_timeout,
                requested_goal_timeout=timeout,
                symbolic_fallback_mode=symbolic_fallback_mode,
                previous_method=result.debug.get("method"),
                previous_reason=result.debug.get("unsupported_reason"),
                retry_decision_reason=retry_decision_reason,
                retry_goal=retry_goal_text,
                retry_goal_reason=retry_goal_reason,
            )
            original_proof_goals = list(self.proof.goals)
            if retry_goal != goal:
                self.proof.goals = [retry_goal]
            try:
                retry_debug = DDARN().run(
                    self.proof,
                    self.rules,
                    timeout=max(1, ddar_timeout),
                    goal_check_mode="logical_only",
                )
            finally:
                self.proof.goals = original_proof_goals
            facts_after_ddar = self._geometric_fact_snapshot()
            equations_after_ddar = self._equation_snapshot()
            ddar_added_facts = self._snapshot_delta(facts_before_ddar, facts_after_ddar)
            ddar_added_equations = self._snapshot_delta(
                equations_before_ddar, equations_after_ddar
            )
            self._write_goal_trace(
                "compute_retry_ddar_end",
                goal,
                ddar_timeout=max(1, ddar_timeout),
                success=retry_debug.get("success"),
                timed_out=retry_debug.get("timed_out"),
                steps=retry_debug.get("steps"),
                runtime=retry_debug.get("runtime"),
                rule_profile_top10=retry_debug.get("rule_profile_top10_by_match_time"),
                added_geometry_fact_count=len(ddar_added_facts),
                added_geometry_facts=ddar_added_facts,
                added_equation_count=len(ddar_added_equations),
                added_equations=ddar_added_equations,
                retry_goal=retry_goal_text,
            )
            fallback_retry = None
            if retry_goal != goal:
                self._write_goal_trace(
                    "compute_retry_fallback_resolve_start",
                    goal,
                    retry_goal=retry_goal_text,
                )
                fallback_result = self._solve_compute_goal(retry_goal)
                fallback_retry = {
                    "goal": retry_goal_text,
                    "solved": bool(fallback_result.debug.get("solved")),
                    "method": fallback_result.debug.get("method"),
                    "answer": fallback_result.debug.get("answer"),
                    "strict_validation": fallback_result.debug.get("strict_validation"),
                    "strict_validation_reason": fallback_result.debug.get(
                        "strict_validation_reason"
                    ),
                    "unsupported_reason": fallback_result.debug.get("unsupported_reason"),
                    "inserted_predicate": fallback_result.debug.get("inserted_predicate"),
                }
                self._write_goal_trace(
                    "compute_retry_fallback_resolve_end",
                    goal,
                    retry_goal=retry_goal_text,
                    solved=fallback_retry["solved"],
                    method=fallback_retry["method"],
                    answer=fallback_retry["answer"],
                    strict_validation=fallback_retry["strict_validation"],
                    unsupported_reason=fallback_retry["unsupported_reason"],
                )
            self._write_goal_trace("compute_retry_resolve_start", goal)
            retried = self._solve_compute_goal(goal)
            equations_after_retry_solve = self._equation_snapshot()
            retry_solve_equations = self._snapshot_delta(
                equations_after_ddar, equations_after_retry_solve
            )
            retry_benefit = {
                "triggered": True,
                "retry_decision_reason": retry_decision_reason,
                "retry_goal": retry_goal_text,
                "retry_goal_reason": retry_goal_reason,
                "retry_goal_theorem_facts": retry_goal_theorem_facts,
                "first_pass": first_pass_debug,
                "ddar": {
                    "timeout_seconds": max(1, ddar_timeout),
                    "runtime_seconds": retry_debug.get("runtime"),
                    "timed_out": bool(retry_debug.get("timed_out")),
                    "steps": retry_debug.get("steps"),
                    "added_geometry_fact_count": len(ddar_added_facts),
                    "added_geometry_facts": ddar_added_facts,
                    "added_equation_count": len(ddar_added_equations),
                    "added_equations": ddar_added_equations,
                },
                "retry_solve": {
                    "added_equation_count": len(retry_solve_equations),
                    "added_equations": retry_solve_equations,
                    "solved": bool(retried.debug.get("solved")),
                    "method": retried.debug.get("method"),
                    "answer": retried.debug.get("answer"),
                    "strict_validation": retried.debug.get("strict_validation"),
                    "strict_validation_reason": retried.debug.get("strict_validation_reason"),
                    "unsupported_reason": retried.debug.get("unsupported_reason"),
                },
                "fallback_goal": fallback_retry,
            }
            retried.debug["ddar_retry"] = retry_debug
            retried.debug["ddar_retry_benefit"] = retry_benefit
            result = retried
            self._write_goal_trace(
                "compute_retry_resolve_end",
                goal,
                solved=result.debug.get("solved"),
                method=result.debug.get("method"),
                unsupported_reason=result.debug.get("unsupported_reason"),
                strict_validation=result.debug.get("strict_validation"),
                retry_benefit=retry_benefit,
            )
        else:
            self._write_goal_trace(
                "compute_retry_ddar_skipped",
                goal,
                previous_method=result.debug.get("method"),
                previous_reason=result.debug.get("unsupported_reason"),
                strict_validation=result.debug.get("strict_validation"),
                retry_decision_reason=retry_decision_reason,
            )
        if result.debug.get("solved"):
            if not self._is_strict_symbolic_debug(result.debug):
                self._write_goal_trace(
                    "compute_final_failure",
                    goal,
                    reason="non_strict_result",
                    method=result.debug.get("method"),
                    strict_validation=result.debug.get("strict_validation"),
                )
                return self._format_failure(goal, self._non_strict_failure_payload(result.debug))
            debug = dict(result.debug)
            debug["compute_result"] = result.debug.get("answer")
            debug["inserted_predicate"] = result.debug.get("inserted_predicate")
            response = self._format_success(
                goal,
                dependency=result.dependency,
                debug=debug,
                before_facts=before,
                after_facts=self._fact_snapshot(),
            )
            self._write_goal_trace(
                "compute_final_success",
                goal,
                method=result.debug.get("method"),
                answer=result.debug.get("answer"),
                inserted_predicate=result.debug.get("inserted_predicate"),
            )
            return response
        self._write_goal_trace(
            "compute_final_failure",
            goal,
            reason=result.debug.get("unsupported_reason"),
            method=result.debug.get("method"),
            strict_validation=result.debug.get("strict_validation"),
        )
        return self._format_failure(goal, result.debug)
