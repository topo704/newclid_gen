from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NEWCLID_ROOT = ROOT / "newclid"
DEFAULT_RULES = NEWCLID_ROOT / "default_configs" / "unabridged_rules.txt"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.data_generation.visual_hints import (  # noqa: E402
    VisualHints,
    load_visible_segments,
    load_visual_hints,
)


class PhaseLogger:
    def __init__(self, path: Path | None):
        self.path = path
        self.process_started = time.perf_counter()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def event(self, phase: str, **fields: Any) -> None:
        if self.path is None:
            return
        now = time.perf_counter()
        payload = {
            "event": phase,
            "perf_time": now,
            "elapsed_since_process_start": now - self.process_started,
            "wall_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        payload.update(fields)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(make_jsonable(payload), ensure_ascii=False) + "\n")

    def timed(self, phase: str, **fields: Any):
        return _PhaseTimer(self, phase, fields)


class _PhaseTimer:
    def __init__(self, logger: PhaseLogger, phase: str, fields: dict[str, Any]):
        self.logger = logger
        self.phase = phase
        self.fields = fields
        self.started = 0.0

    def __enter__(self):
        self.started = time.perf_counter()
        self.logger.event(f"{self.phase}_start", **self.fields)
        return self

    def __exit__(self, exc_type, exc, tb):
        elapsed = time.perf_counter() - self.started
        status = "error" if exc_type is not None else "ok"
        error = short_error(exc) if exc is not None else None
        self.logger.event(
            f"{self.phase}_end",
            **self.fields,
            elapsed_time=elapsed,
            status=status,
            error=error,
        )
        return False


def configure_import_path() -> None:
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def configure_numeric_env() -> None:
    os.environ.setdefault("GENESISGEO_ENABLE_NUMERIC_SOLVER", "1")
    os.environ.setdefault("GENESISGEO_NUMERIC_DEBUG", "1")
    os.environ.setdefault("GENESISGEO_NUMERIC_MAX_NEIGHBOR_HOPS", "2")
    os.environ.setdefault("GENESISGEO_NUMERIC_USE_SYMPY", "1")
    os.environ.setdefault("GENESISGEO_DDARN_TRACE", "1")
    os.environ.setdefault("GENESISGEO_SOLVE_GOAL_TRACE", "1")
    os.environ["GENESISGEO_NUMERIC_WRITEBACK"] = "1"
    os.environ["GENESISGEO_NUMERIC_SYMBOLIC_FEEDBACK"] = "0"


def configure_equation_fingerprint_env(enabled: bool) -> None:
    os.environ["GENESISGEO_EQUATION_FINGERPRINT_DEDUP"] = "1" if enabled else "0"


def make_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): make_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [make_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def precompile_report_to_dict(report: Any) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "assumption_promotions": list(report.assumption_promotions),
        "full_shape_lowerings": list(report.full_shape_lowerings),
        "skeleton_ncoll_lowerings": list(report.skeleton_ncoll_lowerings),
        "metric_predicate_lowerings": list(report.metric_predicate_lowerings),
        "metric_predicate_unresolved": list(report.metric_predicate_unresolved),
        "single_vertex_angle_expansions": list(report.single_vertex_angle_expansions),
        "single_vertex_angle_unresolved": list(report.single_vertex_angle_unresolved),
        "reordered": report.reordered,
    }


def read_text_with_fallback(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gbk", "cp936", sys.getdefaultencoding(), "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def split_goal(raw_line: str) -> tuple[str, str]:
    if "?" not in raw_line:
        raise ValueError("input line does not contain '?'")
    left, goal = raw_line.rsplit("?", 1)
    goal = goal.strip()
    if not goal:
        raise ValueError("goal after '?' is empty")
    return left.strip(), goal


def first_goal_text_from_problem(problem: Any | None) -> str | None:
    """Return the first compiled goal as a DSL goal string, if available."""

    goals = getattr(problem, "goals", None)
    if not goals:
        return None
    first_goal = goals[0]
    if not first_goal:
        return None
    return " ".join(str(token) for token in first_goal)


def short_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def normalize_status(result: dict[str, Any]) -> str:
    status = result.get("status")
    if status == "solved":
        return "solved"
    if status == "failed":
        if result.get("failure_code") == "goal_parse_failed":
            return "failed"
        return "blocked"
    return str(status or "failed")


def extract_numeric_debug(result: dict[str, Any]) -> dict[str, Any] | None:
    raw_debug = result.get("raw_debug")
    if isinstance(raw_debug, dict):
        compute_check = raw_debug.get("compute_check") or result.get("compute_check")
        if isinstance(compute_check, dict):
            compute_debug = compute_check.get("compute_debug")
            if isinstance(compute_debug, dict):
                return compute_debug
        nested_numeric_debug = raw_debug.get("numeric_debug")
        if isinstance(nested_numeric_debug, dict):
            return nested_numeric_debug
        compute_debug = raw_debug.get("compute_debug")
        if isinstance(compute_debug, dict):
            return compute_debug
        if raw_debug.get("goal_type") or raw_debug.get("goal"):
            return raw_debug
    compute_check = result.get("compute_check")
    if isinstance(compute_check, dict):
        compute_debug = compute_check.get("compute_debug")
        if isinstance(compute_debug, dict):
            return compute_debug
    numeric_debug = result.get("numeric_debug")
    if isinstance(numeric_debug, dict):
        return numeric_debug
    return None


def extract_prove_feedback(result: dict[str, Any]) -> dict[str, Any] | None:
    raw_debug = result.get("raw_debug")
    if isinstance(raw_debug, dict):
        payload = raw_debug.get("prove_feedback")
        if isinstance(payload, dict):
            return payload
    payload = result.get("prove_feedback")
    return payload if isinstance(payload, dict) else None


def format_prove_feedback_text(prove_feedback: dict[str, Any]) -> str | None:
    routes = [
        row for row in prove_feedback.get("routes") or []
        if isinstance(row, dict) and row.get("summary")
    ]
    compute_status = [
        row for row in prove_feedback.get("compute_status") or []
        if isinstance(row, dict) and row.get("quantity")
    ]
    if not routes and not compute_status:
        return None
    lines: list[str] = []
    target = prove_feedback.get("target")
    if target:
        lines.extend([f"目标：{target}", ""])
    if routes:
        lines.append("待触发路线：")
        for idx, row in enumerate(routes, start=1):
            lines.append(f"{idx}. {row.get('summary')}")
    if compute_status:
        if lines:
            lines.append("")
        lines.append("计算状态：")
        for row in compute_status:
            quantity = row.get("quantity")
            if row.get("status") == "solved":
                lines.append(f"{quantity}：可计算，值为 {row.get('value')}。")
            else:
                lines.append(f"{quantity}：暂不可计算。")
    return "\n".join(lines)


def llm_feedback_line(round_id: int, goal_text: str, result: dict[str, Any]) -> str:
    status = normalize_status(result)
    if status == "solved":
        explanation = result.get("explanation") or f"已完成目标：{goal_text}。"
        return f"[Round {round_id}][solved] {explanation}"
    if status == "failed":
        blocker = result.get("blocker") or "目标解析或执行失败"
        return f"[Round {round_id}][failed] 当前目标执行异常：{blocker}。"
    blocker = result.get("blocker") or "当前条件不足"
    suggestions = result.get("suggested_next_goals") or []
    if suggestions:
        suggestion_text = "；".join(str(x) for x in suggestions)
    else:
        suggestion_text = "暂无明确建议"
    return (
        f"[Round {round_id}][blocked] 当前无法完成 goal：{goal_text}。"
        f"主要阻碍：{blocker}。建议下一轮尝试：{suggestion_text}。"
    )

def llm_feedback_line(
    round_id: int,
    goal_text: str,
    result: dict[str, Any],
    *,
    lang: str = "zh",
) -> str:
    from newclid.interactive.feedback import (
        format_affine_feedback,
        format_angle3_compute_feedback,
        format_arc_length_compute_feedback,
        format_arc_measure_compute_feedback,
        format_circumference_compute_feedback,
        format_lcompute_local_relations_feedback,
        format_pcompute_feedback,
        format_radius_compute_feedback,
        format_rcompute_ratio_feedback,
        format_scompute_feedback,
        format_trig_compute_feedback,
    )

    status = normalize_status(result)
    if status == "solved":
        explanation = result.get("explanation") or (
            f"Completed goal: {goal_text}."
            if lang == "en"
            else f"已完成目标：{goal_text}。"
        )
        return f"[Round {round_id}][solved] {explanation}"
    if status == "failed":
        blocker = result.get("blocker") or (
            "Goal parsing or execution failed."
            if lang == "en"
            else "目标解析或执行失败。"
        )
        if lang == "en":
            return f"[Round {round_id}][failed] Goal execution failed: {blocker}"
        return f"[Round {round_id}][failed] 当前目标执行异常：{blocker}。"

    numeric_debug = extract_numeric_debug(result)
    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "angle3_compute"
        and numeric_debug.get("angle3_target_feedback")
    ):
        angle_feedback = format_angle3_compute_feedback(numeric_debug, lang=lang)
        return f"[Round {round_id}][blocked]\n{angle_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "pcompute"
        and numeric_debug.get("perimeter_feedback")
    ):
        compute_feedback = format_pcompute_feedback(numeric_debug, lang=lang)
        return f"[Round {round_id}][blocked]\n{compute_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "radius_compute"
        and numeric_debug.get("radius_feedback")
    ):
        compute_feedback = format_radius_compute_feedback(numeric_debug, lang=lang)
        return f"[Round {round_id}][blocked]\n{compute_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "circumference_compute"
        and numeric_debug.get("circumference_feedback")
    ):
        compute_feedback = format_circumference_compute_feedback(
            numeric_debug, lang=lang
        )
        return f"[Round {round_id}][blocked]\n{compute_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "rcompute"
        and numeric_debug.get("ratio_target_feedback")
    ):
        ratio_feedback = format_rcompute_ratio_feedback(
            numeric_debug, lang=lang
        )
        return f"[Round {round_id}][blocked]\n{ratio_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "lcompute"
        and (
            "target_local_relations" in numeric_debug
            or "pending_formula_hints" in numeric_debug
        )
    ):
        local_feedback = format_lcompute_local_relations_feedback(
            numeric_debug, lang=lang
        )
        return f"[Round {round_id}][blocked]\n{local_feedback}"

    blocker = result.get("blocker") or (
        "Current information is insufficient."
        if lang == "en"
        else "当前条件不足"
    )
    suggestions = result.get("suggested_next_goals") or []
    if lang == "en":
        suggestion_text = (
            "; ".join(str(x) for x in suggestions)
            if suggestions
            else "No clear suggestion yet."
        )
        return (
            f"[Round {round_id}][blocked] Cannot complete goal {goal_text}. "
            f"Blocker: {blocker} Next try: {suggestion_text}"
        )
    suggestion_text = "；".join(str(x) for x in suggestions) if suggestions else "暂无明确建议"
    return (
        f"[Round {round_id}][blocked] 当前无法完成 goal：{goal_text}。"
        f"主要阻碍：{blocker}。建议下一轮尝试：{suggestion_text}。"
    )


def build_round_record(
    *,
    round_id: int,
    input_line_no: int,
    raw_line: str,
    goal_text: str | None,
    mode: str,
    result: dict[str, Any],
    graph_size_before: int,
    graph_size_after: int,
    build_elapsed_time: float,
    solve_elapsed_time: float,
    elapsed_time: float,
    premises_ignored: bool = False,
) -> dict[str, Any]:
    new_facts = result.get("new_facts") or []
    numeric_debug = extract_numeric_debug(result)
    return {
        "round_id": round_id,
        "input_line_no": input_line_no,
        "raw_line": raw_line,
        "parsed_goal": goal_text,
        "mode": mode,
        "status": normalize_status(result),
        "graph_size_before": graph_size_before,
        "graph_size_after": graph_size_after,
        "inserted_facts": len(new_facts),
        "new_facts": new_facts,
        "conclusion": result.get("conclusion"),
        "explanation": result.get("explanation"),
        "suggested_next_goals": result.get("suggested_next_goals", []),
        "build_elapsed_time": build_elapsed_time,
        "solve_elapsed_time": solve_elapsed_time,
        "elapsed_time": elapsed_time,
        "premises_ignored": premises_ignored,
        "raw_debug": numeric_debug or result.get("raw_debug"),
        "numeric_debug": numeric_debug,
        "result": result,
    }


def build_solver_for_first_line(
    *,
    raw_line: str,
    line_no: int,
    seed: int,
    rules_path: Path,
    result_root: Path,
    metric_config: dict[str, Any],
    use_visual_segments: bool,
    visible_segments: list[tuple[str, str]],
    visual_point_coords: dict[str, tuple[float, float]],
    phase_logger: PhaseLogger | None = None,
):
    logger = phase_logger or PhaseLogger(None)
    with logger.timed("build_imports", input_line_no=line_no):
        from newclid.api import GeometricSolverBuilder
        from newclid.formulations.problem import ProblemJGEX

    with logger.timed("build_parse_problem", input_line_no=line_no):
        problem = ProblemJGEX.from_text(f"interactive_line_{line_no}\n{raw_line}")

    output_dir = result_root / f"interactive_line_{line_no}"
    output_dir.mkdir(parents=True, exist_ok=True)
    with logger.timed(
        "build_builder_setup",
        input_line_no=line_no,
        visible_segment_count=len(visible_segments),
        visual_point_coord_count=len(visual_point_coords),
        metric_max_attempts=metric_config["max_attempts"],
        joint_optimize_all_constraints=metric_config["joint_optimize_all_constraints"],
        continuation_build=metric_config["continuation_build"],
    ):
        builder = (
            GeometricSolverBuilder(seed=seed)
            .load_problem(problem)
            .load_rules_from_file(rules_path)
            .with_problem_precompiler(enabled=True)
            .with_problem_path(output_dir)
            .with_visual_segments(
                enabled=use_visual_segments,
                segments=visible_segments,
                point_coords=visual_point_coords,
            )
            .with_metric_coordinate_solver(
                enabled=True,
                debug=metric_config["debug"],
                max_attempts=metric_config["max_attempts"],
                prior_json=str(metric_config["prior_json"]) if metric_config["prior_json"] else None,
                delay_numeric_constants=metric_config["delay_numeric_constants"],
                soft_build=metric_config["soft_build"],
                joint_optimize_all_constraints=metric_config["joint_optimize_all_constraints"],
                use_prior_as_init_only=metric_config["use_prior_as_init_only"],
                crowd_weight=metric_config["crowd_weight"],
                crowd_min_separation=metric_config["crowd_min_separation"],
                structural_weight=metric_config["structural_weight"],
                metric_weight=metric_config["metric_weight"],
                angle_weight=metric_config["angle_weight"],
                success_total_loss_tol=metric_config["success_total_loss_tol"],
                trig_lowering=metric_config["trig_lowering"],
                continuation_build=metric_config["continuation_build"],
                continuation_metric_scale=metric_config["continuation_metric_scale"],
                continuation_angle_scale=metric_config["continuation_angle_scale"],
                carrier_parameterization=metric_config["carrier_parameterization"],
            )
        )

    with logger.timed("build_builder_build", input_line_no=line_no):
        solver = builder.build(max_attempts=metric_config["max_attempts"])
    precompile_report = builder.last_precompile_report
    logger.event(
        "build_precompile_report",
        input_line_no=line_no,
        skeleton_ncoll_lowering_count=(
            len(precompile_report.skeleton_ncoll_lowerings)
            if precompile_report is not None
            else None
        ),
        metric_predicate_lowering_count=(
            len(precompile_report.metric_predicate_lowerings)
            if precompile_report is not None
            else None
        ),
    )
    return solver, problem, builder.last_compiled_problem, builder.last_precompile_report


def render_solver_figures(solver, rendered_dir: Path, *, round_id: int | None = None) -> dict[str, str]:
    rendered_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    problem_svg = rendered_dir / "problem_figure.svg"
    solver.draw_problem_figure(out_file=problem_svg)
    outputs["problem_figure"] = str(problem_svg)

    proof_svg = rendered_dir / "proof_figure.svg"
    solver.draw_figure(out_file=proof_svg)
    outputs["proof_figure"] = str(proof_svg)

    if round_id is not None:
        round_svg = rendered_dir / f"proof_round_{round_id}.svg"
        solver.draw_figure(out_file=round_svg)
        outputs["proof_figure_round"] = str(round_svg)

    return outputs


def run_interactive_rounds(
    *,
    input_path: Path,
    summary_out: Path,
    llm_out: Path,
    seed: int,
    timeout: int,
    rules_path: Path,
    config_path: Path | None,
    result_root: Path,
    metric_config: dict[str, Any],
    llm_include_premises: bool,
    emit_angle3_semantic_affine: bool,
    angle_closure_numeric_local_split: bool,
    use_visual_segments: bool,
    visible_segments: list[tuple[str, str]],
    visual_point_coords: dict[str, tuple[float, float]],
    render_figures: bool,
    llm_feedback_language: str,
    phase_logger: PhaseLogger | None = None,
) -> list[dict[str, Any]]:
    logger = phase_logger or PhaseLogger(None)
    with logger.timed("runtime_imports"):
        from newclid.configs import load_solver_config
        from newclid.interactive.session import InteractiveSolverSession

    with logger.timed("load_solver_config"):
        config = load_solver_config(
            config_path,
            enable_numeric_solver=True,
            numeric_debug=True,
            numeric_writeback=True,
            numeric_symbolic_feedback=False,
            llm_include_premises=llm_include_premises,
            emit_angle3_semantic_affine=emit_angle3_semantic_affine,
            use_visual_segments=use_visual_segments,
            angle_closure_allow_numeric_local_split=angle_closure_numeric_local_split,
        )

    records: list[dict[str, Any]] = []
    llm_lines: list[str] = []
    session: InteractiveSolverSession | None = None
    solver = None
    round_id = 0
    first_problem_text = ""
    rendered_dir = summary_out.parent / "rendered"

    with logger.timed("read_input", input_path=input_path):
        lines = read_text_with_fallback(input_path).splitlines()
    for input_line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            records.append(
                {
                    "round_id": None,
                    "input_line_no": input_line_no,
                    "raw_line": raw_line,
                    "status": "skipped",
                    "skip_reason": "blank_or_comment",
                }
            )
            continue

        round_id += 1
        logger.event("round_start", round_id=round_id, input_line_no=input_line_no)
        started = time.perf_counter()
        build_elapsed = 0.0
        solve_elapsed = 0.0
        render_elapsed = 0.0
        feedback_elapsed = 0.0
        graph_size_before = len(solver.proof.dep_graph.hyper_graph) if solver is not None else 0
        goal_text: str | None = None
        compiled_problem_text: str | None = None
        precompile_report_data: dict[str, Any] | None = None
        try:
            left, goal_text = split_goal(stripped)
            premises_ignored = bool(round_id > 1 and left)

            if round_id == 1:
                with logger.timed("build_total", round_id=round_id, input_line_no=input_line_no):
                    build_started = time.perf_counter()
                    solver, problem, compiled_problem, precompile_report = build_solver_for_first_line(
                        raw_line=stripped,
                        line_no=input_line_no,
                        seed=seed,
                        rules_path=rules_path,
                        result_root=result_root,
                        metric_config=metric_config,
                        use_visual_segments=use_visual_segments,
                        visible_segments=visible_segments,
                        visual_point_coords=visual_point_coords,
                        phase_logger=logger,
                    )
                    build_elapsed = time.perf_counter() - build_started
                first_problem_text = str(problem)
                if compiled_problem is not None:
                    compiled_problem_text = str(compiled_problem)
                    compiled_goal_text = first_goal_text_from_problem(compiled_problem)
                    if compiled_goal_text and compiled_goal_text != goal_text:
                        logger.event(
                            "goal_precompile_rewrite",
                            round_id=round_id,
                            input_line_no=input_line_no,
                            original_goal=goal_text,
                            compiled_goal=compiled_goal_text,
                        )
                        goal_text = compiled_goal_text
                precompile_report_data = precompile_report_to_dict(precompile_report)
                session = InteractiveSolverSession(
                    proof=solver.proof,
                    rules=solver.rules,
                    config=config,
                    problem=first_problem_text,
                )
                if render_figures:
                    render_started = time.perf_counter()
                    with logger.timed("render_initial", round_id=round_id, input_line_no=input_line_no):
                        render_solver_figures(solver, rendered_dir, round_id=round_id)
                    render_elapsed += time.perf_counter() - render_started

            if session is None or solver is None:
                raise RuntimeError("interactive session is not initialized")

            graph_size_before = len(solver.proof.dep_graph.hyper_graph)
            with logger.timed(
                "solve_goal",
                round_id=round_id,
                input_line_no=input_line_no,
                goal=goal_text,
                graph_size_before=graph_size_before,
                timeout=timeout,
            ):
                solve_started = time.perf_counter()
                result = session.run_goal(goal_text, mode="auto", timeout=timeout)
                solve_elapsed = time.perf_counter() - solve_started
            graph_size_after = len(solver.proof.dep_graph.hyper_graph)
            elapsed = time.perf_counter() - started
            if render_figures:
                render_started = time.perf_counter()
                with logger.timed("render_after_solve", round_id=round_id, input_line_no=input_line_no):
                    render_solver_figures(solver, rendered_dir, round_id=round_id)
                render_elapsed += time.perf_counter() - render_started

            if premises_ignored:
                result = dict(result)
                result.setdefault("notes", []).append(
                    "Premises before '?' on this incremental line were ignored in this first version."
                )

            record = build_round_record(
                round_id=round_id,
                input_line_no=input_line_no,
                raw_line=raw_line,
                goal_text=goal_text,
                mode="auto",
                result=result,
                graph_size_before=graph_size_before,
                graph_size_after=graph_size_after,
                build_elapsed_time=build_elapsed,
                solve_elapsed_time=solve_elapsed,
                elapsed_time=elapsed,
                premises_ignored=premises_ignored,
            )
            record["render_elapsed_time"] = render_elapsed
            record["feedback_elapsed_time"] = feedback_elapsed
            if compiled_problem_text is not None:
                record["compiled_dsl"] = compiled_problem_text
            if precompile_report_data is not None:
                record["precompile_report"] = precompile_report_data
            records.append(record)
            with logger.timed("feedback_format", round_id=round_id, input_line_no=input_line_no):
                feedback_started = time.perf_counter()
                feedback_line = llm_feedback_line(
                    round_id, goal_text, result, lang=llm_feedback_language
                )
                feedback_elapsed = time.perf_counter() - feedback_started
            record["feedback_elapsed_time"] = feedback_elapsed
            llm_lines.append(feedback_line)
            logger.event(
                "round_end",
                round_id=round_id,
                input_line_no=input_line_no,
                status=record.get("status"),
                build_elapsed_time=build_elapsed,
                solve_elapsed_time=solve_elapsed,
                render_elapsed_time=render_elapsed,
                feedback_elapsed_time=feedback_elapsed,
                elapsed_time=time.perf_counter() - started,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - started
            graph_size_after = len(solver.proof.dep_graph.hyper_graph) if solver is not None else graph_size_before
            record = {
                "round_id": round_id,
                "input_line_no": input_line_no,
                "raw_line": raw_line,
                "parsed_goal": goal_text,
                "mode": "auto",
                "status": "failed",
                "graph_size_before": graph_size_before,
                "graph_size_after": graph_size_after,
                "inserted_facts": 0,
                "new_facts": [],
                "conclusion": None,
                "explanation": None,
                "suggested_next_goals": [],
                "build_elapsed_time": build_elapsed,
                "solve_elapsed_time": solve_elapsed,
                "render_elapsed_time": render_elapsed,
                "feedback_elapsed_time": feedback_elapsed,
                "elapsed_time": elapsed,
                "error": short_error(exc),
                "traceback": traceback.format_exc(),
            }
            records.append(record)
            logger.event(
                "round_error",
                round_id=round_id,
                input_line_no=input_line_no,
                build_elapsed_time=build_elapsed,
                solve_elapsed_time=solve_elapsed,
                render_elapsed_time=render_elapsed,
                feedback_elapsed_time=feedback_elapsed,
                elapsed_time=elapsed,
                error=short_error(exc),
            )
            llm_lines.append(
                f"[Round {round_id}][failed] 当前目标执行异常：{short_error(exc)}。"
            )

    with logger.timed("write_outputs", summary_out=summary_out, llm_out=llm_out):
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        llm_out.parent.mkdir(parents=True, exist_ok=True)
        with summary_out.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(make_jsonable(record), ensure_ascii=False) + "\n")
        llm_out.write_text("\n".join(llm_lines) + ("\n" if llm_lines else ""), encoding="utf-8")
    return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run multi-round interactive Newclid DSL goals on one persistent ProofState.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path, help="Input txt file; each non-comment line is one interactive round.")
    parser.add_argument("--summary_out", required=True, type=Path, help="JSONL summary output path.")
    parser.add_argument("--llm_out", required=True, type=Path, help="Line-oriented concise LLM feedback output path.")
    parser.add_argument(
        "--phase-log-out",
        type=Path,
        default=None,
        help="JSONL phase timing log path. Defaults to runner_phase_times.jsonl next to --llm_out.",
    )
    parser.add_argument(
        "--llm-feedback-language",
        choices=("zh", "en"),
        default="zh",
        help="Language used in the concise LLM feedback output.",
    )
    parser.add_argument("--seed", type=int, default=998244353)
    parser.add_argument("--max_level", type=int, default=500, help="Compatibility argument; DDAR timeout is controlled by --timeout.")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--config", type=Path, default=None, help="Optional solver config JSON path.")
    parser.add_argument("--llm-include-premises", action=argparse.BooleanOptionalAction, default=False, help="Whether LLM feedback should include premise/support details.")
    parser.add_argument(
        "--emit-angle3-semantic-affine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether angle3_const/eq/supp should also materialize equivalent angle3_affine facts.",
    )
    parser.add_argument(
        "--equation-fingerprint-dedup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to compute equation fingerprints and deduplicate by normalized equation form.",
    )
    parser.add_argument(
        "--angle-closure-numeric-local-split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow angle_closure to use numeric coordinates as guarded topology for local angle splits.",
    )
    parser.add_argument(
        "--render-figures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render and save the current geometry figures to a local rendered folder.",
    )
    parser.add_argument(
        "--use-visual-segments",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use visible segment guards for angle splits, topology aliases, and polygon checks.",
    )
    parser.add_argument(
        "--visual-hints-json",
        "--visual-segments-json",
        dest="visual_segments_json",
        type=Path,
        default=None,
        help=(
            "Optional YOLO/preprocess JSON containing point coordinates and "
            "line_instances; --visual-segments-json is a compatibility alias."
        ),
    )
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--result-root", type=Path, default=None)
    parser.add_argument("--metric-prior-json", type=Path, default=None)

    parser.add_argument("--metric-debug", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--metric-max-attempts", type=int, default=5)
    parser.add_argument("--delay-numeric-constants", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--soft-build", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--joint-optimize-all-constraints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-prior-as-init-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--crowd-weight", type=float, default=0.05)
    parser.add_argument("--crowd-min-separation", type=float, default=None)
    parser.add_argument("--structural-weight", type=float, default=1.0)
    parser.add_argument("--metric-weight", type=float, default=0.5)
    parser.add_argument("--angle-weight", type=float, default=0.25)
    parser.add_argument("--success-total-loss-tol", type=float, default=0.1)
    parser.add_argument("--trig-lowering", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continuation-build", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continuation-metric-scale", type=float, default=0.35)
    parser.add_argument("--continuation-angle-scale", type=float, default=0.1)
    parser.add_argument("--carrier-parameterization", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    phase_log_out = args.phase_log_out or (args.llm_out.parent / "runner_phase_times.jsonl")
    phase_logger = PhaseLogger(phase_log_out)
    os.environ["GENESISGEO_RUNNER_PHASE_LOG"] = str(phase_log_out)
    phase_logger.event(
        "process_start",
        input=args.input,
        summary_out=args.summary_out,
        llm_out=args.llm_out,
        phase_log_out=phase_log_out,
        render_figures=args.render_figures,
        use_visual_segments=args.use_visual_segments,
    )
    with phase_logger.timed("configure_import_path"):
        configure_import_path()
    with phase_logger.timed("configure_numeric_env"):
        configure_numeric_env()
        configure_equation_fingerprint_env(args.equation_fingerprint_dedup)
        os.environ["GENESISGEO_USE_VISUAL_SEGMENTS"] = "1" if args.use_visual_segments else "0"

    result_root = args.result_root or (args.summary_out.parent / f"{args.input.stem}_interactive_outputs")
    with phase_logger.timed("prepare_result_root", result_root=result_root):
        result_root.mkdir(parents=True, exist_ok=True)
    metric_config = {
        "debug": args.metric_debug,
        "max_attempts": args.metric_max_attempts,
        "prior_json": args.metric_prior_json,
        "delay_numeric_constants": args.delay_numeric_constants,
        "soft_build": args.soft_build,
        "joint_optimize_all_constraints": args.joint_optimize_all_constraints,
        "use_prior_as_init_only": args.use_prior_as_init_only,
        "crowd_weight": args.crowd_weight,
        "crowd_min_separation": args.crowd_min_separation,
        "structural_weight": args.structural_weight,
        "metric_weight": args.metric_weight,
        "angle_weight": args.angle_weight,
        "success_total_loss_tol": args.success_total_loss_tol,
        "trig_lowering": args.trig_lowering,
        "continuation_build": args.continuation_build,
        "continuation_metric_scale": args.continuation_metric_scale,
        "continuation_angle_scale": args.continuation_angle_scale,
        "carrier_parameterization": args.carrier_parameterization,
    }
    with phase_logger.timed("load_visual_hints", visual_segments_json=args.visual_segments_json):
        visual_hints = load_visual_hints(args.visual_segments_json)
    phase_logger.event(
        "visual_hints_loaded",
        visible_segment_count=len(visual_hints.segments),
        visual_point_coord_count=len(visual_hints.point_coords),
    )
    records = run_interactive_rounds(
        input_path=args.input,
        summary_out=args.summary_out,
        llm_out=args.llm_out,
        seed=args.seed,
        timeout=args.timeout,
        rules_path=args.rules,
        config_path=args.config,
        result_root=result_root,
        metric_config=metric_config,
        llm_include_premises=args.llm_include_premises,
        emit_angle3_semantic_affine=args.emit_angle3_semantic_affine,
        angle_closure_numeric_local_split=args.angle_closure_numeric_local_split,
        use_visual_segments=args.use_visual_segments,
        visible_segments=visual_hints.segments,
        visual_point_coords=visual_hints.point_coords,
        render_figures=args.render_figures,
        llm_feedback_language=args.llm_feedback_language,
        phase_logger=phase_logger,
    )
    executed = [record for record in records if record.get("round_id") is not None]
    solved = sum(1 for record in executed if record.get("status") == "solved")
    phase_logger.event("process_end", rounds=len(executed), solved=solved)
    print(f"wrote {args.summary_out}")
    print(f"wrote {args.llm_out}")
    print(f"wrote {phase_log_out}")
    print(f"rounds={len(executed)} solved={solved}/{len(executed)}")


def llm_feedback_line(
    round_id: int,
    goal_text: str,
    result: dict[str, Any],
    *,
    lang: str = "zh",
) -> str:
    from newclid.interactive.feedback import (
        format_affine_feedback,
        format_angle3_compute_feedback,
        format_arc_length_compute_feedback,
        format_arc_measure_compute_feedback,
        format_circumference_compute_feedback,
        format_lcompute_local_relations_feedback,
        format_pcompute_feedback,
        format_radius_compute_feedback,
        format_rcompute_ratio_feedback,
        format_scompute_feedback,
        format_trig_compute_feedback,
    )

    status = normalize_status(result)
    numeric_debug = extract_numeric_debug(result)
    prove_feedback = extract_prove_feedback(result)
    if status in {"failed", "blocked"} and isinstance(prove_feedback, dict):
        prove_text = format_prove_feedback_text(prove_feedback)
        if prove_text:
            return f"[Round {round_id}][blocked]\n{prove_text}"
    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("solved") is not True
        and numeric_debug.get("affine_feedback")
    ):
        affine_feedback = format_affine_feedback(numeric_debug, lang=lang)
        if affine_feedback:
            return f"[Round {round_id}][blocked]\n{affine_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "angle3_compute"
        and numeric_debug.get("angle3_target_feedback")
        and status in {"failed", "blocked"}
    ):
        angle_feedback = format_angle3_compute_feedback(numeric_debug, lang=lang)
        return f"[Round {round_id}][blocked]\n{angle_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "arc_measure_compute"
        and numeric_debug.get("arc_measure_feedback")
        and status in {"failed", "blocked"}
    ):
        arc_feedback = format_arc_measure_compute_feedback(numeric_debug, lang=lang)
        if arc_feedback:
            return f"[Round {round_id}][blocked]\n{arc_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "arc_length_compute"
        and numeric_debug.get("arc_length_feedback")
        and status in {"failed", "blocked"}
    ):
        arc_feedback = format_arc_length_compute_feedback(numeric_debug, lang=lang)
        if arc_feedback:
            return f"[Round {round_id}][blocked]\n{arc_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") in {"sin_compute", "cos_compute", "tan_compute"}
        and numeric_debug.get("solved") is not True
        and numeric_debug.get("trig_target_feedback")
    ):
        trig_feedback = format_trig_compute_feedback(numeric_debug, lang=lang)
        if trig_feedback:
            return f"[Round {round_id}][blocked]\n{trig_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "scompute"
        and numeric_debug.get("solved") is not True
        and numeric_debug.get("scompute_feedback")
    ):
        scompute_feedback = format_scompute_feedback(numeric_debug, lang=lang)
        if scompute_feedback:
            return f"[Round {round_id}][blocked]\n{scompute_feedback}"

    if status == "solved":
        explanation = result.get("explanation") or (
            f"Completed goal: {goal_text}."
            if lang == "en"
            else f"已完成目标：{goal_text}。"
        )
        return f"[Round {round_id}][solved] {explanation}"
    if status == "failed":
        blocker = result.get("blocker") or (
            "Goal parsing or execution failed."
            if lang == "en"
            else "目标解析或执行失败。"
        )
        if lang == "en":
            return f"[Round {round_id}][failed] Goal execution failed: {blocker}"
        return f"[Round {round_id}][failed] 当前目标执行异常：{blocker}。"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "pcompute"
        and numeric_debug.get("perimeter_feedback")
    ):
        compute_feedback = format_pcompute_feedback(numeric_debug, lang=lang)
        return f"[Round {round_id}][blocked]\n{compute_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "radius_compute"
        and numeric_debug.get("radius_feedback")
    ):
        compute_feedback = format_radius_compute_feedback(numeric_debug, lang=lang)
        return f"[Round {round_id}][blocked]\n{compute_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "circumference_compute"
        and numeric_debug.get("circumference_feedback")
    ):
        compute_feedback = format_circumference_compute_feedback(
            numeric_debug, lang=lang
        )
        return f"[Round {round_id}][blocked]\n{compute_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "rcompute"
        and numeric_debug.get("ratio_target_feedback")
    ):
        ratio_feedback = format_rcompute_ratio_feedback(
            numeric_debug, lang=lang
        )
        return f"[Round {round_id}][blocked]\n{ratio_feedback}"

    if (
        isinstance(numeric_debug, dict)
        and numeric_debug.get("goal_type") == "lcompute"
        and (
            "target_local_relations" in numeric_debug
            or "pending_formula_hints" in numeric_debug
        )
    ):
        local_feedback = format_lcompute_local_relations_feedback(
            numeric_debug, lang=lang
        )
        return f"[Round {round_id}][blocked]\n{local_feedback}"

    blocker = result.get("blocker") or (
        "Current information is insufficient."
        if lang == "en"
        else "当前条件不足"
    )
    suggestions = result.get("suggested_next_goals") or []
    if lang == "en":
        suggestion_text = (
            "; ".join(str(x) for x in suggestions)
            if suggestions
            else "No clear suggestion yet."
        )
        return (
            f"[Round {round_id}][blocked] Cannot complete goal {goal_text}. "
            f"Blocker: {blocker} Next try: {suggestion_text}"
        )
    suggestion_text = "；".join(str(x) for x in suggestions) if suggestions else "暂无明确建议"
    return (
        f"[Round {round_id}][blocked] 当前无法完成 goal：{goal_text}。"
        f"主要阻碍：{blocker}。建议下一轮尝试：{suggestion_text}。"
    )


if __name__ == "__main__":
    main()
