"""Classical Breadth-First Search based agents."""

from __future__ import annotations
import json
import os
import time
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from newclid.agent.agents_interface import (
    DeductiveAgent,
)

if TYPE_CHECKING:
    from newclid.formulations.rule import Rule
    from newclid.dependencies.dependency import Dependency
    from newclid.statement import Statement
    from newclid.proof import ProofState


class DDARN(DeductiveAgent):
    """Apply Deductive Derivation to exhaustion by Breadth-First Search.

    DDARN matches and applies all available rules level by level until
    reaching a fixpoint. A satisfied goal is reported in the final result,
    but does not short-circuit the closure.

    """

    def __init__(self):
        self.rule_buffer: list[Rule] = []
        self.application_buffer: list[Dependency] = []
        self.any_new_statement_has_been_added = True
        self.rule_match_invocation_count: dict[str, int] = {}
        self.rule_matched_dep_count: dict[str, int] = {}
        self.rule_apply_attempt_count: dict[str, int] = {}
        self.rule_apply_new_count: dict[str, int] = {}
        self.rule_apply_existing_count: dict[str, int] = {}
        self.trace_path: Path | None = None
        self.trace_run_id: str | None = None
        self.current_round_index = 0
        self.current_round_started_at = 0.0
        self.current_round_start_graph_size = 0
        self.current_round_rule_stats: dict[str, dict[str, Any]] = {}
        self.current_round_apply_stats: dict[str, dict[str, int]] = {}
        self.matcher_elapsed_time = 0.0
        self.current_phase = "idle"
        self.current_rule_name: str | None = None
        self.current_apply_reason: str | None = None
        self._last_heartbeat_at = 0.0
        self._deadline: float | None = None
        raw_heavy_rule_budget = os.getenv("GENESISGEO_DDARN_HEAVY_RULE_MIN_REMAINING")
        self._heavy_rule_min_remaining_override_s = (
            float(raw_heavy_rule_budget)
            if raw_heavy_rule_budget is not None
            else None
        )
        self._heavy_rule_min_remaining_s = 0.0
        self._heavy_rule_budget_source = "uninitialized"
        self._budget_stopped = False
        self._budget_stop_reason: str | None = None

    @staticmethod
    def _trace_enabled() -> bool:
        explicit = os.getenv("GENESISGEO_DDARN_TRACE")
        if explicit is not None:
            return explicit != "0"
        return os.getenv("GENESISGEO_RUNNER_PHASE_LOG") is not None

    def _set_heavy_rule_budget(self, timeout: int | float) -> None:
        """Reserve enough time for expensive theorem matching without starving short runs."""

        if self._heavy_rule_min_remaining_override_s is not None:
            self._heavy_rule_min_remaining_s = max(
                0.0, self._heavy_rule_min_remaining_override_s
            )
            self._heavy_rule_budget_source = "environment_override"
            return
        self._heavy_rule_min_remaining_s = min(60.0, max(2.0, float(timeout) * 0.1))
        self._heavy_rule_budget_source = "adaptive_timeout_fraction"

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): DDARN._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [DDARN._jsonable(v) for v in value]
        return value

    def _setup_trace(self, proof: "ProofState") -> None:
        self.trace_path = None
        self.trace_run_id = None
        if not self._trace_enabled():
            return
        problem_path = getattr(proof, "problem_path", None)
        if problem_path is None:
            return
        try:
            problem_path = Path(problem_path)
            problem_path.mkdir(parents=True, exist_ok=True)
            self.trace_path = problem_path / "ddarn_trace.jsonl"
            self.trace_run_id = f"{int(time.time() * 1000)}-{id(self)}"
        except Exception:
            self.trace_path = None
            self.trace_run_id = None

    def _trace(self, event: str, **payload: Any) -> None:
        if self.trace_path is None:
            return
        record = {
            "event": event,
            "run_id": self.trace_run_id,
            "time": time.time(),
            "perf_time": time.perf_counter(),
            "round": self.current_round_index,
            "phase": self.current_phase,
            "current_rule": self.current_rule_name,
            "current_apply_reason": self.current_apply_reason,
        }
        record.update(payload)
        try:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(self._jsonable(record), ensure_ascii=False) + "\n")
                fh.flush()
        except Exception:
            return

    @staticmethod
    def _statement_change_keys(statements: list["Statement"]) -> set[str]:
        keys: set[str] = set()
        for statement in statements:
            name = statement.predicate.NAME
            keys.add(f"pred:{name}")
            if name in {"coll", "midp"}:
                keys.add("line")
            elif name in {"perp", "para"}:
                keys.add("line_relation")
        return keys

    @staticmethod
    def _rule_premise_change_keys(rule: "Rule") -> set[str]:
        predicates = {premise[0] for premise in rule.premises if premise}
        keys = {f"pred:{name}" for name in predicates}
        if predicates & {"coll", "midp"}:
            keys.add("line")
        if predicates & {"perp", "para"}:
            keys.add("line_relation")
        return keys

    def _select_incremental_rules(
        self,
        rules: list["Rule"],
        changed_statements: list["Statement"],
    ) -> list["Rule"]:
        changed_keys = self._statement_change_keys(changed_statements)
        selected = [
            rule
            for rule in rules
            if self._rule_premise_change_keys(rule) & changed_keys
        ]
        selected.sort(
            key=lambda rule: (
                -len(rule.premises),
                len(
                    {
                        premise[0]
                        for premise in rule.premises
                        if premise and f"pred:{premise[0]}" in changed_keys
                    }
                ),
                rule.descrption,
            )
        )
        return selected

    def _start_round(
        self,
        proof: "ProofState",
        rules: list["Rule"],
        *,
        changed_statements: list["Statement"] | None = None,
    ) -> None:
        self.current_round_index += 1
        self.current_round_started_at = time.perf_counter()
        self.current_round_start_graph_size = len(proof.dep_graph.hyper_graph)
        self.current_round_rule_stats = {}
        self.current_round_apply_stats = {}
        self.current_phase = "matching"
        self.current_rule_name = None
        self.current_apply_reason = None
        if changed_statements is None:
            self.rule_buffer = self._scheduled_rule_buffer(rules)
        else:
            self.rule_buffer = self._select_incremental_rules(
                rules, changed_statements
            )
        self._trace(
            "round_start",
            graph_size=self.current_round_start_graph_size,
            rule_count=len(self.rule_buffer),
            incremental=changed_statements is not None,
            changed_predicates=sorted(
                {
                    statement.predicate.NAME
                    for statement in (changed_statements or [])
                }
            ),
            rule_schedule=[
                {
                    "rule": rule.descrption,
                    "cost_rank": self._rule_cost_rank(rule),
                }
                for rule in reversed(self.rule_buffer)
            ],
        )

    @staticmethod
    def _rule_cost_rank(rule: "Rule") -> int:
        description = rule.descrption.lower()
        if "properties of similar triangles" in description:
            return 10
        if "congruent triangles have corresponding" in description:
            return 10
        if "congruent reflected triangles have corresponding" in description:
            return 10
        heavy_markers = (
            "similarity of triangles",
            "similarity without scaling",
            "congruence of triangles",
            "right triangles",
        )
        if any(marker in description for marker in heavy_markers):
            return 100
        return 0

    @classmethod
    def _scheduled_rule_buffer(cls, rules: list["Rule"]) -> list["Rule"]:
        indexed_rules = list(enumerate(rules))
        ordered = [
            rule
            for _, rule in sorted(
                indexed_rules,
                key=lambda item: (cls._rule_cost_rank(item[1]), item[0]),
            )
        ]
        return list(reversed(ordered))

    def _round_summary(self, proof: "ProofState") -> dict[str, Any]:
        graph_size_after = len(proof.dep_graph.hyper_graph)
        rule_rows = []
        for rule_name, stats in self.current_round_rule_stats.items():
            row = dict(stats)
            row["rule"] = rule_name
            rule_rows.append(row)
        rule_rows.sort(
            key=lambda row: (
                float(row.get("match_time_s", 0.0)),
                int(row.get("matched_dep_count", 0)),
                int(row.get("match_invocation_count", 0)),
            ),
            reverse=True,
        )
        apply_rows = []
        for reason, stats in self.current_round_apply_stats.items():
            row = dict(stats)
            row["reason"] = reason
            apply_rows.append(row)
        apply_rows.sort(
            key=lambda row: (
                int(row.get("new_count", 0)),
                int(row.get("existing_count", 0)),
                int(row.get("attempt_count", 0)),
            ),
            reverse=True,
        )
        return {
            "round": self.current_round_index,
            "elapsed_time_s": time.perf_counter() - self.current_round_started_at,
            "graph_size_before": self.current_round_start_graph_size,
            "graph_size_after": graph_size_after,
            "graph_growth": graph_size_after - self.current_round_start_graph_size,
            "matched_rule_count": len(rule_rows),
            "apply_reason_count": len(apply_rows),
            "rule_top10": rule_rows[:10],
            "apply_top10": apply_rows[:10],
            "application_buffer_size": len(self.application_buffer),
            "rule_buffer_size": len(self.rule_buffer),
        }

    def _finish_round(self, proof: "ProofState", *, status: str) -> None:
        if self.current_round_index <= 0 or self.current_round_started_at <= 0.0:
            return
        summary = self._round_summary(proof)
        summary["status"] = status
        self._trace("round_end", **summary)

    def _heartbeat(self, proof: "ProofState", *, elapsed_run_s: float) -> None:
        now = time.perf_counter()
        if now - self._last_heartbeat_at < 5.0:
            return
        self._last_heartbeat_at = now
        payload = {
            "elapsed_run_s": elapsed_run_s,
            "graph_size": len(proof.dep_graph.hyper_graph),
            "rule_buffer_size": len(self.rule_buffer),
            "application_buffer_size": len(self.application_buffer),
        }
        if self.current_round_index > 0 and self.current_round_started_at > 0.0:
            payload["elapsed_round_s"] = now - self.current_round_started_at
            payload["round_rule_top5"] = self._round_summary(proof)["rule_top10"][:5]
            payload["round_apply_top5"] = self._round_summary(proof)["apply_top10"][:5]
        self._trace("heartbeat", **payload)

    @staticmethod
    def _prefer_dependency(left: "Dependency", right: "Dependency") -> "Dependency":
        if len(left.why) != len(right.why):
            return left if len(left.why) < len(right.why) else right
        return left if repr(left) <= repr(right) else right

    def _merge_into_application_buffer(self, deps: list["Dependency"]) -> None:
        if not deps:
            return
        by_statement = {dep.statement: dep for dep in self.application_buffer}
        for dep in deps:
            existing = by_statement.get(dep.statement)
            if existing is None:
                by_statement[dep.statement] = dep
            else:
                by_statement[dep.statement] = self._prefer_dependency(existing, dep)
        self.application_buffer = list(by_statement.values())

    def _apply_one_dependency(self, proof: "ProofState", dep: "Dependency") -> bool:
        rule_name = dep.reason
        self.current_phase = "applying"
        self.current_apply_reason = rule_name
        self.rule_apply_attempt_count[rule_name] += 1
        round_apply = self.current_round_apply_stats.setdefault(
            rule_name,
            {
                "attempt_count": 0,
                "new_count": 0,
                "existing_count": 0,
            },
        )
        round_apply["attempt_count"] += 1
        logging.debug(f"ddarn : apply {dep}")
        if proof.apply_dep(dep):
            self.rule_apply_new_count[rule_name] += 1
            round_apply["new_count"] += 1
            self.any_new_statement_has_been_added = True
            applied = True
        else:
            self.rule_apply_existing_count[rule_name] += 1
            round_apply["existing_count"] += 1
            applied = False
        self.current_apply_reason = None
        return applied

    def _drain_application_buffer_on_timeout(self, proof: "ProofState") -> dict[str, int]:
        before = len(self.application_buffer)
        new_count = 0
        existing_count = 0
        if before:
            self._trace(
                "timeout_application_drain_start",
                application_buffer_size=before,
                graph_size=len(proof.dep_graph.hyper_graph),
            )
        while self.application_buffer:
            dep = self.application_buffer.pop()
            if self._apply_one_dependency(proof, dep):
                new_count += 1
            else:
                existing_count += 1
        if before:
            self._trace(
                "timeout_application_drain_end",
                drained_count=before,
                new_count=new_count,
                existing_count=existing_count,
                graph_size=len(proof.dep_graph.hyper_graph),
            )
        return {
            "drained_count": before,
            "new_count": new_count,
            "existing_count": existing_count,
        }

    @staticmethod
    def _merge_rule_profiles(
        matcher_profiles: dict[str, dict[str, Any]],
        match_invocations: dict[str, int],
        matched_dep_count: dict[str, int],
        apply_attempt_count: dict[str, int],
        apply_new_count: dict[str, int],
        apply_existing_count: dict[str, int],
    ) -> list[dict[str, Any]]:
        rule_names = set(matcher_profiles)
        rule_names.update(match_invocations)
        rule_names.update(matched_dep_count)
        rule_names.update(apply_attempt_count)
        rule_names.update(apply_new_count)
        rule_names.update(apply_existing_count)
        profiles: list[dict[str, Any]] = []
        for rule_name in sorted(rule_names):
            merged = dict(matcher_profiles.get(rule_name, {}))
            merged["rule"] = rule_name
            merged["match_invocation_count"] = match_invocations.get(rule_name, 0)
            merged["matched_dep_count"] = matched_dep_count.get(rule_name, 0)
            merged["apply_attempt_count"] = apply_attempt_count.get(rule_name, 0)
            merged["apply_new_count"] = apply_new_count.get(rule_name, 0)
            merged["apply_existing_count"] = apply_existing_count.get(rule_name, 0)
            profiles.append(merged)
        profiles.sort(
            key=lambda item: (
                float(item.get("match_time_s", 0.0)),
                int(item.get("cache_dep_count", 0)),
                int(item.get("matched_dep_count", 0)),
            ),
            reverse=True,
        )
        return profiles

    def run(
        self,
        proof: "ProofState",
        rules: list[Rule],
        timeout: int = 3600,
        goal_check_mode: str = "full",
    ) -> dict[str, Any]:
        """Run DeductiveAgent until saturation or goal found."""
        infos: dict[str, Any] = {}
        for goal in proof.goals:
            if not goal.check_numerical():
                infos["error"] = f"{goal.pretty()} fails numerical check"
                return infos
        self._setup_trace(proof)
        t0 = time.time()
        premise_t0 = time.time()
        numeric_candidate_acceleration_enabled = bool(
            getattr(proof.dep_graph, "metric_candidate_acceleration_enabled", False)
            and not getattr(proof.dep_graph, "symbolic_fallback_mode", False)
        )
        if numeric_candidate_acceleration_enabled:
            proof.dep_graph.obtain_numerical_checked_premises()
        infos["numerical_premises_elapsed_time"] = time.time() - premise_t0
        infos["numerical_candidate_acceleration_enabled"] = (
            numeric_candidate_acceleration_enabled
        )
        self.rule_match_invocation_count = defaultdict(int)
        self.rule_matched_dep_count = defaultdict(int)
        self.rule_apply_attempt_count = defaultdict(int)
        self.rule_apply_new_count = defaultdict(int)
        self.rule_apply_existing_count = defaultdict(int)
        self.current_round_index = 0
        self.current_round_started_at = 0.0
        self.current_round_start_graph_size = len(proof.dep_graph.hyper_graph)
        self.current_round_rule_stats = {}
        self.current_round_apply_stats = {}
        self.matcher_elapsed_time = 0.0
        self.current_phase = "idle"
        self.current_rule_name = None
        self.current_apply_reason = None
        self._last_heartbeat_at = time.perf_counter()
        self._deadline = t0 + timeout
        if hasattr(proof.matcher, "match_deadline_hit_count"):
            proof.matcher.match_deadline_hit_count = 0
        if hasattr(proof.matcher, "match_deadline"):
            proof.matcher.match_deadline = None
        self._set_heavy_rule_budget(timeout)
        self._budget_stopped = False
        self._budget_stop_reason = None
        self._trace(
            "run_start",
            timeout=timeout,
            goal_check_mode=goal_check_mode,
            numerical_candidate_acceleration_enabled=(
                numeric_candidate_acceleration_enabled
            ),
            graph_size=self.current_round_start_graph_size,
            goals=[goal.pretty() for goal in proof.goals],
            heavy_rule_min_remaining_s=self._heavy_rule_min_remaining_s,
            heavy_rule_budget_source=self._heavy_rule_budget_source,
        )
        step = 0
        running = True
        step_elapsed = 0.0
        while running and time.time() - t0 < timeout:
            step_t0 = time.time()
            running = self.step(
                proof=proof,
                rules=rules,
                goal_check_mode=goal_check_mode,
                match_deadline=time.perf_counter()
                + max(0.0, timeout - (time.time() - t0)),
            )
            step_elapsed += time.time() - step_t0
            step += 1
            self._heartbeat(proof, elapsed_run_s=time.time() - t0)

        timed_out = (running and time.time() - t0 >= timeout) or self._budget_stopped
        timeout_drain = {
            "drained_count": 0,
            "new_count": 0,
            "existing_count": 0,
        }
        if timed_out:
            timeout_drain = self._drain_application_buffer_on_timeout(proof)
            self._finish_round(proof, status="timeout")

        infos["runtime"] = time.time() - t0
        infos["goal_check_mode"] = goal_check_mode
        infos["step_elapsed_time"] = step_elapsed
        infos["matcher_elapsed_time"] = self.matcher_elapsed_time
        infos["timed_out"] = timed_out
        infos["timeout_application_buffer_drained"] = timeout_drain["drained_count"]
        infos["timeout_application_buffer_new"] = timeout_drain["new_count"]
        infos["timeout_application_buffer_existing"] = timeout_drain["existing_count"]
        infos["budget_stopped"] = self._budget_stopped
        infos["budget_stop_reason"] = self._budget_stop_reason
        infos["heavy_rule_min_remaining_s"] = self._heavy_rule_min_remaining_s
        infos["heavy_rule_budget_source"] = self._heavy_rule_budget_source
        final_check_t0 = time.time()
        infos["success"] = proof.check_goals(mode=goal_check_mode)
        infos["final_goal_check_elapsed_time"] = time.time() - final_check_t0
        infos["steps"] = step
        matcher_profiles = proof.matcher.get_rule_profile_stats()
        merged_profiles = self._merge_rule_profiles(
            matcher_profiles=matcher_profiles,
            match_invocations=self.rule_match_invocation_count,
            matched_dep_count=self.rule_matched_dep_count,
            apply_attempt_count=self.rule_apply_attempt_count,
            apply_new_count=self.rule_apply_new_count,
            apply_existing_count=self.rule_apply_existing_count,
        )
        infos["rule_profile_top10_by_match_time"] = merged_profiles[:10]
        infos["matcher_deadline_hit_count"] = int(
            getattr(proof.matcher, "match_deadline_hit_count", 0)
        )
        infos["rule_profile_summary"] = {
            "profiled_rule_count": len(merged_profiles),
            "rules_with_cache_results": sum(
                1 for item in merged_profiles if int(item.get("cache_dep_count", 0)) > 0
            ),
            "rules_with_new_applications": sum(
                1 for item in merged_profiles if int(item.get("apply_new_count", 0)) > 0
            ),
        }
        for goal in proof.goals:
            if proof.check_goal(goal, mode=goal_check_mode):
                infos[goal.pretty() + " succeeded"] = True
            else:
                infos[goal.pretty() + " succeeded"] = False
        self._trace(
            "run_end",
            runtime=infos["runtime"],
            success=infos["success"],
            timed_out=timed_out,
            steps=step,
            graph_size=len(proof.dep_graph.hyper_graph),
            matcher_deadline_hit_count=infos["matcher_deadline_hit_count"],
            matcher_elapsed_time=infos["matcher_elapsed_time"],
            rule_profile_top10=infos["rule_profile_top10_by_match_time"],
        )
        return infos

    def step(
        self,
        proof: ProofState,
        rules: list[Rule],
        goal_check_mode: str = "full",
        match_deadline: float | None = None,
    ) -> bool:
        if self.rule_buffer:
            theorem = self.rule_buffer[-1]
            if (
                self._deadline is not None
                and self._rule_cost_rank(theorem) >= 100
                and self._deadline - time.time() < self._heavy_rule_min_remaining_s
            ):
                self._budget_stopped = True
                self._budget_stop_reason = (
                    "insufficient_budget_before_heavy_rule:"
                    f"{theorem.descrption}"
                )
                self._trace(
                    "heavy_rule_budget_stop",
                    rule=theorem.descrption,
                    cost_rank=self._rule_cost_rank(theorem),
                    remaining_budget_s=self._deadline - time.time(),
                    min_remaining_s=self._heavy_rule_min_remaining_s,
                    rule_buffer_remaining=len(self.rule_buffer),
                    application_buffer_size=len(self.application_buffer),
                    graph_size=len(proof.dep_graph.hyper_graph),
                )
                return False
            theorem = self.rule_buffer.pop()
            self.current_phase = "matching"
            self.current_rule_name = theorem.descrption
            self.rule_match_invocation_count[theorem.descrption] += 1
            logging.debug("ddarn matching" + str(theorem))
            match_t0 = time.perf_counter()
            self._trace(
                "rule_match_start",
                rule=theorem.descrption,
                rule_buffer_remaining=len(self.rule_buffer),
                application_buffer_size=len(self.application_buffer),
                graph_size=len(proof.dep_graph.hyper_graph),
            )
            matcher = getattr(proof, "matcher", None)
            previous_deadline = getattr(matcher, "match_deadline", None)
            if matcher is not None:
                matcher.match_deadline = match_deadline
            try:
                deps = proof.match_theorem(theorem)
            finally:
                if matcher is not None:
                    matcher.match_deadline = previous_deadline
            match_elapsed = time.perf_counter() - match_t0
            self.matcher_elapsed_time += match_elapsed
            self.rule_matched_dep_count[theorem.descrption] += len(deps)
            round_stats = self.current_round_rule_stats.setdefault(
                theorem.descrption,
                {
                    "match_invocation_count": 0,
                    "matched_dep_count": 0,
                    "match_time_s": 0.0,
                },
            )
            round_stats["match_invocation_count"] += 1
            round_stats["matched_dep_count"] += len(deps)
            round_stats["match_time_s"] += match_elapsed
            logging.debug("ddarn matched " + str(len(deps)))
            self._merge_into_application_buffer(deps)
            self._trace(
                "rule_match_end",
                rule=theorem.descrption,
                elapsed_time_s=match_elapsed,
                matched_dep_count=len(deps),
                application_buffer_size=len(self.application_buffer),
                graph_size=len(proof.dep_graph.hyper_graph),
            )
            self.current_rule_name = None
        elif self.application_buffer:
            dep = self.application_buffer.pop()
            self._apply_one_dependency(proof, dep)
        else:
            if not self.any_new_statement_has_been_added:
                self.current_phase = "idle"
                self._finish_round(proof, status="fixpoint")
                return False
            self._finish_round(proof, status="completed")
            changed_statements = list(
                getattr(proof.dep_graph, "recent_added_statements", ())
            )
            recent_added = getattr(proof.dep_graph, "recent_added_statements", None)
            if recent_added is not None:
                recent_added.clear()
            self.any_new_statement_has_been_added = False
            self._start_round(
                proof,
                rules,
                changed_statements=(
                    None
                    if self.current_round_index == 0
                    else changed_statements
                ),
            )
            logging.debug("ddarn : reload")
        return True
