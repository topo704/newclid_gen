from __future__ import annotations

import json
import logging
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from newclid.agent.ddarn import DDARN
from newclid.data_generation.candidate_probe import (
    CandidateProbeResult,
    CandidateStatus,
    _eqratio_is_nontrivial,
    enumerate_generation_candidates,
    probe_angle_candidate,
    probe_candidate,
)
from newclid.data_generation.cong_pipeline import (
    DEFAULT_OUTPUT_ROOT,
    _actual_point_coords,
    _audit_visual_point_coords,
    _build_solver,
    _jsonable,
    _write_json,
)
from newclid.data_generation.state_fingerprint import proof_state_fingerprint
from newclid.data_generation.visual_hints import (
    canonicalize_visual_hints,
    load_visual_hints,
    validate_visual_hints,
)
from newclid.dependencies.dependency import Dependency
from newclid.statement import Statement


GEN_B_REASON = "Gen-Newclid Algebraic Closure"


@dataclass(frozen=True)
class CongGenerationResult:
    output_dir: Path
    initial_candidate_count: int
    rounds_completed: int
    b_count: int
    a_count: int
    stop_reason: str
    elapsed_seconds: float
    initial_candidate_counts: dict[str, int]
    accepted_b_counts: dict[str, int]
    topology_upgrade_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["output_dir"] = str(self.output_dir)
        return payload


def _ensure_output_dir_is_safe(output_dir: Path) -> Path:
    fixed_root = DEFAULT_OUTPUT_ROOT.resolve()
    resolved = output_dir.resolve()
    if resolved != fixed_root and fixed_root not in resolved.parents:
        raise ValueError(f"output directory must stay under {fixed_root}; got {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(payload), ensure_ascii=False, sort_keys=True))
        handle.write("\n")


def _statement_index(proof: Any) -> dict[str, Statement]:
    return {statement.to_str(): statement for statement in proof.dep_graph.hyper_graph}


def _find_coll_support(proof: Any, names: set[str]) -> Statement | None:
    for statement in sorted(proof.dep_graph.hyper_graph, key=lambda item: item.to_str()):
        if statement.predicate.NAME != "coll":
            continue
        statement_names = {
            getattr(point, "name", "") for point in statement.args
        }
        if names <= statement_names:
            return statement
    return None


def _midpoint_upgrade(proof: Any, source: Statement) -> tuple[Statement, tuple[Statement, ...]] | None:
    if source.predicate.NAME != "cong":
        return None
    a, b, c, d = source.args[:4]
    left = {a.name, b.name}
    right = {c.name, d.name}
    common = left & right
    if len(common) != 1:
        return None
    (mid,) = tuple(common)
    ends = sorted((left | right) - {mid})
    if len(ends) != 2:
        return None
    coll = _find_coll_support(proof, {mid, *ends})
    if coll is None:
        return None
    upgraded = Statement.from_tokens(("midp", mid, ends[0], ends[1]), proof.dep_graph)
    if upgraded is None or not upgraded.check_numerical():
        return None
    return upgraded, (source, coll)


def _angle_bisector_upgrade(
    proof: Any, source: Statement
) -> tuple[Statement, tuple[Statement, ...]] | None:
    if source.predicate.NAME != "angle3_eq":
        return None
    a, b, c, d, e, f = source.args[:6]
    if b.name != e.name:
        return None
    left_rays = {a.name, c.name}
    right_rays = {d.name, f.name}
    shared = left_rays & right_rays
    if len(shared) != 1:
        return None
    (x,) = tuple(shared)
    outer = sorted((left_rays | right_rays) - {x})
    if len(outer) != 2 or len({x, b.name, *outer}) != 4:
        return None
    if not all(
        proof.dep_graph.has_visible_segment(b.name, endpoint)
        for endpoint in (outer[0], x, outer[1])
    ):
        return None
    upgraded = Statement.from_tokens(
        ("angle_bisector", x, outer[0], b.name, outer[1]),
        proof.dep_graph,
    )
    if upgraded is None or not upgraded.check_numerical():
        return None
    return upgraded, (source,)


def _topology_upgrades(
    proof: Any, source: Statement
) -> tuple[tuple[Statement, tuple[Statement, ...]], ...]:
    candidates = (
        _midpoint_upgrade(proof, source),
        _angle_bisector_upgrade(proof, source),
    )
    return tuple(candidate for candidate in candidates if candidate is not None)


def _commit_proved_candidates(
    proof: Any,
    results: Iterable[CandidateProbeResult],
) -> tuple[list[dict[str, Any]], dict[Statement, set[Statement]]]:
    """Commit serialized B results and retain explicit provenance for side effects."""

    committed: list[dict[str, Any]] = []
    direct_origins: dict[Statement, set[Statement]] = {}
    for result in results:
        index = _statement_index(proof)
        goal = Statement.from_tokens(result.candidate_tokens, proof.dep_graph)
        if goal is None:
            raise RuntimeError(f"cannot reconstruct proved B: {result.candidate_tokens}")
        missing_support = [
            text for text in result.support_dependencies if text not in index
        ]
        if missing_support:
            raise RuntimeError(
                f"cannot commit {goal.to_str()}; missing support statements: "
                f"{missing_support}"
            )
        support = tuple(index[text] for text in result.support_dependencies)
        facts_before = set(proof.dep_graph.hyper_graph)
        commit_mode = "inserted"
        if goal not in proof.dep_graph.hyper_graph:
            Dependency.mk(goal, GEN_B_REASON, support).add()
        else:
            commit_mode = "materialized_by_same_batch_side_effect"
        metric_verified_perp = False
        if goal.predicate.NAME == "perp":
            metric_verified_perp = bool(proof.dep_graph.mark_metric_verified_perp(goal))
        direct_origins.setdefault(goal, set()).add(goal)

        upgrades: list[dict[str, Any]] = []
        for upgraded, upgrade_support in _topology_upgrades(proof, goal):
            existed = upgraded in proof.dep_graph.hyper_graph
            if not existed:
                Dependency.mk(
                    upgraded,
                    f"{GEN_B_REASON} Topology Upgrade",
                    upgrade_support,
                ).add()
            direct_origins.setdefault(upgraded, set()).add(goal)
            upgrades.append(
                {
                    "statement": upgraded.to_str(),
                    "predicate": upgraded.predicate.NAME,
                    "support_dependencies": [
                        statement.to_str() for statement in upgrade_support
                    ],
                    "already_materialized": existed,
                }
            )
        facts_after = set(proof.dep_graph.hyper_graph)
        for side_effect in facts_after - facts_before:
            direct_origins.setdefault(side_effect, set()).add(goal)

        committed.append(
            {
                "statement": goal.to_str(),
                "tokens": result.candidate_tokens,
                "reason": GEN_B_REASON,
                "predicate": goal.predicate.NAME,
                "commit_mode": commit_mode,
                "support_dependencies": result.support_dependencies,
                "support_equations": result.support_equations,
                "support_equation_metadata": result.debug.get(
                    "support_equation_metadata"
                )
                or (),
                "target_expr": result.target_expr,
                "metric_verified_perp": metric_verified_perp,
                "direct_commit_statements": sorted(
                    statement.to_str() for statement in facts_after - facts_before
                ),
                "topology_upgrades": upgrades,
            }
        )
    return committed, direct_origins


def _source_bs(
    statement: Statement,
    *,
    dep_graph: Any,
    direct_origins: dict[Statement, set[Statement]],
    memo: dict[Statement, frozenset[Statement]],
    visiting: set[Statement],
) -> frozenset[Statement]:
    if statement in memo:
        return memo[statement]
    if statement in visiting:
        return frozenset()
    visiting.add(statement)
    sources = set(direct_origins.get(statement, set()))
    dependency = dep_graph.hyper_graph.get(statement)
    if dependency is not None:
        for premise in dependency.why:
            sources.update(
                _source_bs(
                    premise,
                    dep_graph=dep_graph,
                    direct_origins=direct_origins,
                    memo=memo,
                    visiting=visiting,
                )
            )
    visiting.remove(statement)
    frozen = frozenset(sources)
    memo[statement] = frozen
    return frozen


def _collect_derived_a(
    proof: Any,
    *,
    facts_before_ddar: set[Statement],
    direct_origins: dict[Statement, set[Statement]],
    round_index: int,
    is_semantically_known_before: Callable[[Statement], bool] | None = None,
    allowed_predicates: set[str] | None = None,
    rejection_log_path: Path | None = None,
) -> list[dict[str, Any]]:
    def _solver_only_a_rejection(reason: str) -> str | None:
        normalized = reason.strip()
        if normalized == "Angle3 Affine":
            return "solver_only_angle3_affine"
        if normalized.startswith("Angle3Bridge["):
            return "solver_only_angle3_bridge"
        return None

    def _statement_summary_key(statement: Statement) -> tuple[Any, ...]:
        name = statement.predicate.NAME
        if name == "circle":
            return (name, tuple(sorted(p.name for p in statement.args)))
        return (name, statement.to_str())

    def _is_trivial_summary_statement(statement: Statement) -> bool:
        name = statement.predicate.NAME
        if name == "cong" and len(statement.args) >= 4:
            a, b, c, d = statement.args[:4]
            return {a.name, b.name} == {c.name, d.name}
        if name == "eqratio" and len(statement.args) >= 8:
            names = tuple(p.name for p in statement.args[:8])
            return not _eqratio_is_nontrivial(names)
        if name == "length_affine":
            return True
        return False

    memo: dict[Statement, frozenset[Statement]] = {}
    rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    seen_summary_keys: set[tuple[Any, ...]] = set()
    new_statements = set(proof.dep_graph.hyper_graph) - facts_before_ddar
    for statement in sorted(new_statements, key=lambda item: item.to_str()):
        sources = _source_bs(
            statement,
            dep_graph=proof.dep_graph,
            direct_origins=direct_origins,
            memo=memo,
            visiting=set(),
        )
        # Keep an action-round DDAR conclusion even when the legacy graph
        # cannot trace it to a committed B.  It is crucial diagnostics: an
        # empty ``source_b`` means the action merely re-triggered a rule whose
        # actual premises were already present, so it must *not* become a
        # causal teaching transition, but its equation certificate must remain
        # visible for fixing root closure.
        dependency = proof.dep_graph.hyper_graph[statement]
        dependency_reason = str(dependency.reason)
        rejection_reason = _solver_only_a_rejection(dependency_reason)
        if rejection_reason is not None:
            rejected_rows.append(
                {
                    "round": round_index,
                    "statement": statement.to_str(),
                    "predicate": statement.predicate.NAME,
                    "reason": dependency_reason,
                    "rejection": rejection_reason,
                    "immediate_dependencies": sorted(
                        item.to_str() for item in dependency.why
                    ),
                    "source_b": sorted(source.to_str() for source in sources),
                }
            )
            continue
        # A numerical/alias cache may already recognise this statement, but
        # when it was *newly materialized after a committed B action* it is
        # still the causal DDAR delta that downstream compute/prove samples
        # must expose.  Suppressing it here erased e.g. the newly derived
        # ``perp b c b o`` in geoqa_5617 and made the structural action appear
        # to have no effect.
        if (
            allowed_predicates is not None
            and statement.predicate.NAME not in allowed_predicates
        ):
            continue
        if _is_trivial_summary_statement(statement):
            continue
        summary_key = _statement_summary_key(statement)
        if summary_key in seen_summary_keys:
            continue
        seen_summary_keys.add(summary_key)
        row: dict[str, Any] = {
                "round": round_index,
                "statement": statement.to_str(),
                "predicate": statement.predicate.NAME,
                "reason": dependency_reason,
                "immediate_dependencies": sorted(item.to_str() for item in dependency.why),
                "source_b": sorted(source.to_str() for source in sources),
        }
        # DDAR's legacy angle table only retains the selected dependency
        # leaves.  Re-query the frozen angle system with the conclusion
        # removed, so the delta records the actual minimal angle equations
        # rather than the opaque label "Angle Chasing".
        if (
            dependency_reason in {"Angle Chasing", "Ratio Chasing"}
            and statement.predicate.NAME in {"angle3_eq", "perp"}
        ):
            try:
                audited = probe_angle_candidate(
                    proof,
                    (statement.predicate.NAME,)
                    + tuple(statement.predicate.to_tokens(statement.args)),
                    config={"llm_include_premises": True},
                    require_numerical_check=False,
                    allow_existing_goal=True,
                )
            except Exception as exc:
                row["equation_certificate_error"] = type(exc).__name__
            else:
                if audited.status == CandidateStatus.PROVED:
                    row["support_equations"] = list(audited.support_equations)
                    metadata = audited.debug.get("support_equation_metadata")
                    if metadata:
                        row["support_equation_metadata"] = metadata
                    if audited.support_dependencies:
                        row["support_dependencies"] = list(
                            audited.support_dependencies
                        )
                else:
                    row["equation_certificate_status"] = audited.status.value
        rows.append(row)
    if rejection_log_path is not None and rejected_rows:
        rejection_log_path.parent.mkdir(parents=True, exist_ok=True)
        with rejection_log_path.open("a", encoding="utf-8") as handle:
            for row in rejected_rows:
                handle.write(
                    json.dumps(_jsonable(row), ensure_ascii=False, sort_keys=True)
                    + "\n"
                )
    return rows


def run_cong_generation_rounds(
    *,
    dsl_path: Path,
    visual_hints_json: Path,
    rules_path: Path,
    output_dir: Path,
    seed: int = 998244353,
    initial_timeout: int = 30,
    round_timeout: int = 30,
    max_rounds: int = 8,
    metric_max_attempts: int = 5,
    metric_enabled: bool = True,
    render_figures: bool = False,
    probe_config: dict[str, Any] | None = None,
) -> CongGenerationResult:
    """Run cong/angle3_eq/perp/eqratio validation and topology upgrades."""

    started = time.time()
    output_dir = _ensure_output_dir_is_safe(output_dir)
    dsl_path = dsl_path.resolve()
    visual_hints_json = visual_hints_json.resolve()
    rules_path = rules_path.resolve()
    inputs_dir = output_dir / "inputs"
    initial_dir = output_dir / "initial_state"
    rounds_dir = output_dir / "rounds"
    logs_dir = output_dir / "logs"
    for directory in (inputs_dir, initial_dir, rounds_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.json"
    manifest: dict[str, Any] = {
        "status": "running",
        "stage": "metric_candidate_multiround_with_writeback",
        "candidate_predicates": ["cong", "angle3_eq", "perp", "eqratio"],
        "topology_upgrade_predicates": ["midp", "angle_bisector"],
        "started_at": started,
        "dsl_path": str(dsl_path),
        "visual_hints_json": str(visual_hints_json),
        "rules_path": str(rules_path),
        "seed": seed,
        "initial_timeout": initial_timeout,
        "round_timeout": round_timeout,
        "max_rounds": max_rounds,
        "metric_max_attempts": metric_max_attempts,
        "metric_enabled": metric_enabled,
        "render_figures": render_figures,
    }
    _write_json(manifest_path, manifest)

    try:
        dsl_text = dsl_path.read_text(encoding="utf-8-sig").strip()
        raw_visual_json = visual_hints_json.read_text(encoding="utf-8-sig")
        (inputs_dir / "construction.dsl").write_text(dsl_text, encoding="utf-8")
        (inputs_dir / "visual_hints.raw.json").write_text(raw_visual_json, encoding="utf-8")
        hints = load_visual_hints(visual_hints_json)

        from newclid.formulations.problem import ProblemJGEX

        parsed_problem = ProblemJGEX.from_text(f"input\n{dsl_text}")
        if parsed_problem.goals:
            raise ValueError("candidate generation requires construction-only DSL")
        dsl_points = tuple(name.split("@", 1)[0] for name in parsed_problem.points())
        hints = canonicalize_visual_hints(hints, dsl_points)
        validation = validate_visual_hints(hints, dsl_points)
        _write_json(
            inputs_dir / "visual_hints.normalized.json",
            {
                "point_coords": hints.point_coords,
                "line_instances": hints.segments,
                "validation": validation.to_dict(),
            },
        )
        # Constructed DSL points (for example ``d = on_line ...``) do not need
        # to be present in detector coordinates: Newclid builds them from the
        # construction.  Missing coordinates remain audited, while malformed
        # coordinates or unusable visible segments are fatal.
        fatal_visual_hints = bool(
            validation.invalid_coordinate_points
            or validation.degenerate_segments
            or validation.segments_with_unknown_points
        )
        if fatal_visual_hints:
            raise ValueError(f"invalid visual hints: {validation.to_dict()}")

        stdout_path = logs_dir / "solver_stdout.txt"
        stderr_path = logs_dir / "solver_stderr.txt"
        with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr_handle, redirect_stdout(stdout_handle), redirect_stderr(stderr_handle):
            _, builder, solver = _build_solver(
                dsl_text=dsl_text,
                hints=hints,
                rules_path=rules_path,
                run_dir=output_dir,
                seed=seed,
                metric_max_attempts=metric_max_attempts,
                metric_enabled=metric_enabled,
            )
            coordinate_application = _audit_visual_point_coords(solver.proof, hints)
            solver.run(timeout=initial_timeout)

        _write_json(initial_dir / "visual_coordinate_application.json", coordinate_application)
        if coordinate_application["missing_in_proof"]:
            raise ValueError(
                "visual-hint points missing from ProofState: "
                f"{coordinate_application['missing_in_proof']}"
            )
        if solver.run_infos.get("timed_out"):
            raise TimeoutError("initial goal-free DDAR did not reach fixpoint")

        proof = solver.proof
        _write_json(initial_dir / "actual_point_coords.json", _actual_point_coords(proof))
        _write_json(initial_dir / "ddar_run_infos.json", solver.run_infos)
        _write_json(initial_dir / "precompile_report.json", _jsonable(builder.last_precompile_report))
        _write_json(
            initial_dir / "state_fingerprint.json",
            proof_state_fingerprint(proof).to_dict(),
        )
        if render_figures:
            logging.getLogger("matplotlib").setLevel(logging.ERROR)
            rendered_dir = output_dir / "rendered"
            rendered_dir.mkdir(parents=True, exist_ok=True)
            solver.draw_problem_figure(out_file=rendered_dir / "problem_figure.svg")
            solver.draw_figure(out_file=rendered_dir / "proof_figure_initial.svg")

        remaining = list(enumerate_generation_candidates(proof.dep_graph))
        initial_candidate_count = len(remaining)
        initial_candidate_counts = {
            name: sum(candidate[0] == name for candidate in remaining)
            for name in ("cong", "angle3_eq", "perp", "eqratio")
        }
        all_b: list[dict[str, Any]] = []
        all_a: list[dict[str, Any]] = []
        stop_reason = "max_rounds"
        rounds_completed = 0

        for round_index in range(max_rounds):
            round_dir = rounds_dir / f"round_{round_index:03d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            rounds_completed += 1
            _write_json(round_dir / "candidate_cache.json", remaining)
            before = proof_state_fingerprint(proof)
            results: list[CandidateProbeResult] = []
            result_path = round_dir / "probe_results.jsonl"
            result_path.write_text("", encoding="utf-8")
            with stdout_path.open("a", encoding="utf-8") as stdout_handle, stderr_path.open(
                "a", encoding="utf-8"
            ) as stderr_handle, redirect_stdout(stdout_handle), redirect_stderr(stderr_handle):
                for candidate in remaining:
                    result = probe_candidate(
                        proof,
                        candidate,
                        config=probe_config,
                        require_numerical_check=True,
                    )
                    results.append(result)
                    _append_jsonl(result_path, result.to_dict())
            after_probe = proof_state_fingerprint(proof)
            if before.digest != after_probe.digest:
                raise RuntimeError(
                    "candidate round mutated frozen S_i: "
                    f"before={before.digest} after={after_probe.digest}"
                )

            accepted_results = [
                result for result in results if result.status == CandidateStatus.PROVED
            ]
            remaining = [
                result.candidate_tokens
                for result in results
                if result.status == CandidateStatus.UNPROVED
            ]
            status_counts = {
                status.value: sum(result.status == status for result in results)
                for status in CandidateStatus
            }

            if not accepted_results:
                _write_json(round_dir / "accepted_b.json", [])
                _write_json(round_dir / "derived_a.json", [])
                _write_json(
                    round_dir / "summary.json",
                    {
                        "round": round_index,
                        "status_counts": status_counts,
                        "remaining_candidate_count": len(remaining),
                        "state_before": before.digest,
                        "state_after_probe": after_probe.digest,
                    },
                )
                stop_reason = "no_new_b"
                break

            with stdout_path.open("a", encoding="utf-8") as stdout_handle, stderr_path.open(
                "a", encoding="utf-8"
            ) as stderr_handle, redirect_stdout(stdout_handle), redirect_stderr(stderr_handle):
                committed_b, direct_origins = _commit_proved_candidates(
                    proof, accepted_results
                )
                facts_before_ddar = set(proof.dep_graph.hyper_graph)
                proof.matcher.update()
                ddar_infos = DDARN().run(
                    proof,
                    solver.rules,
                    timeout=round_timeout,
                    goal_check_mode="none",
                )
            derived_a = _collect_derived_a(
                proof,
                facts_before_ddar=facts_before_ddar,
                direct_origins=direct_origins,
                round_index=round_index,
            )
            all_b.extend({"round": round_index, **row} for row in committed_b)
            all_a.extend(derived_a)
            _write_json(round_dir / "accepted_b.json", committed_b)
            _write_json(round_dir / "derived_a.json", derived_a)
            _write_json(round_dir / "ddar_run_infos.json", ddar_infos)
            final_fingerprint = proof_state_fingerprint(proof)
            _write_json(
                round_dir / "state_fingerprint.json",
                {
                    "before_probe": before.digest,
                    "after_probe": after_probe.digest,
                    "after_commit_and_ddar": final_fingerprint.digest,
                    "probe_state_unchanged": True,
                },
            )
            _write_json(
                round_dir / "summary.json",
                {
                    "round": round_index,
                    "status_counts": status_counts,
                    "accepted_b_count": len(committed_b),
                    "derived_a_count": len(derived_a),
                    "remaining_candidate_count": len(remaining),
                    "ddar_timed_out": bool(ddar_infos.get("timed_out")),
                },
            )
            if render_figures:
                solver.draw_figure(
                    out_file=output_dir
                    / "rendered"
                    / f"proof_figure_round_{round_index:03d}.svg"
                )
            if ddar_infos.get("timed_out"):
                stop_reason = "round_ddar_timeout"
                break
            if not remaining:
                stop_reason = "candidate_cache_empty"
                break

        _write_json(output_dir / "all_accepted_b.json", all_b)
        _write_json(output_dir / "all_derived_a.json", all_a)
        if render_figures:
            solver.draw_figure(out_file=output_dir / "rendered" / "proof_figure_final.svg")
        result = CongGenerationResult(
            output_dir=output_dir,
            initial_candidate_count=initial_candidate_count,
            rounds_completed=rounds_completed,
            b_count=len(all_b),
            a_count=len(all_a),
            stop_reason=stop_reason,
            elapsed_seconds=time.time() - started,
            initial_candidate_counts=initial_candidate_counts,
            accepted_b_counts={
                name: sum(row.get("predicate") == name for row in all_b)
                for name in ("cong", "angle3_eq", "perp", "eqratio")
            },
            topology_upgrade_counts={
                name: sum(
                    upgrade.get("predicate") == name
                    for row in all_b
                    for upgrade in row.get("topology_upgrades", [])
                )
                for name in ("midp", "angle_bisector")
            },
        )
        _write_json(
            output_dir / "ab_summary.json",
            {
                **result.to_dict(),
                "a_to_b": [
                    {"a": row["statement"], "b": row["source_b"], "round": row["round"]}
                    for row in all_a
                ],
            },
        )
        manifest.update(
            {
                "status": "complete",
                "finished_at": time.time(),
                "result": result.to_dict(),
            }
        )
        _write_json(manifest_path, manifest)
        return result
    except Exception as exc:
        manifest.update(
            {
                "status": "failed",
                "finished_at": time.time(),
                "elapsed_seconds": time.time() - started,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        _write_json(manifest_path, manifest)
        raise
