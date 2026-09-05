from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time
import traceback
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

NEWCLID_ROOT = Path(__file__).resolve().parents[1]
ROOT = NEWCLID_ROOT.parent
DEFAULT_RULES = NEWCLID_ROOT / "default_configs" / "unabridged_rules.txt"


def ensure_local_newclid_package() -> None:
    current = sys.modules.get("newclid")
    current_file = getattr(current, "__file__", None)
    if current_file:
        current_root = Path(current_file).resolve().parent
        if current_root != NEWCLID_ROOT:
            raise RuntimeError(
                "A different newclid checkout is already imported: "
                f"{current_file}"
            )
        return

    spec = importlib.util.spec_from_file_location(
        "newclid",
        NEWCLID_ROOT / "__init__.py",
        submodule_search_locations=[str(NEWCLID_ROOT)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local newclid package from {NEWCLID_ROOT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["newclid"] = module
    spec.loader.exec_module(module)


ensure_local_newclid_package()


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
    root_str = str(NEWCLID_ROOT.parent)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    ensure_local_newclid_package()


def configure_numeric_env() -> None:
    os.environ.setdefault("GENESISGEO_ENABLE_NUMERIC_SOLVER", "1")
    os.environ.setdefault("GENESISGEO_NUMERIC_DEBUG", "1")
    os.environ.setdefault("GENESISGEO_NUMERIC_MAX_NEIGHBOR_HOPS", "2")
    os.environ.setdefault("GENESISGEO_NUMERIC_USE_SYMPY", "1")
    os.environ.setdefault("GENESISGEO_DDARN_TRACE", "1")
    os.environ.setdefault("GENESISGEO_SOLVE_GOAL_TRACE", "1")
    os.environ["GENESISGEO_NUMERIC_WRITEBACK"] = "1"
    os.environ.setdefault("GENESISGEO_NUMERIC_FACT_WRITEBACK", "0")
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
        "skeleton_cycle_diagnostics": list(
            getattr(report, "skeleton_cycle_diagnostics", ())
        ),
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


class VisualHints(NamedTuple):
    segments: list[tuple[str, str]]
    point_coords: dict[str, tuple[float, float]]
    problem_name: str | None


def _clean_visual_point_name(value: Any) -> str:
    return str(value).strip().split("@", 1)[0]


def _canonical_visual_segment(
    first: Any,
    second: Any,
) -> tuple[str, str] | None:
    left = _clean_visual_point_name(first)
    right = _clean_visual_point_name(second)
    if not left or not right or left.casefold() == right.casefold():
        return None
    return tuple(
        sorted((left, right), key=lambda name: (name.casefold(), name))
    )


def _dsl_predicate_visible_segments(
    problem: Any,
    *,
    precompile_safe_only: bool = False,
) -> list[tuple[str, str]]:
    """Extract visible edges implied by explicit DSL predicates.

    The interactive builder requests ``precompile_safe_only=True`` because
    visual cycles can influence symbolic angle expansion and skeleton
    diagnostics during precompilation.  The complete bridge is applied to the
    dependency graph after metric coordinates have been solved.
    """

    from newclid.dependencies.visible_segment_bridge import (
        EXPLICIT_VISIBLE_SEGMENT_PREDICATES,
        PRECOMPILE_VISIBLE_SEGMENT_PREDICATES,
        visible_segments_for_predicate,
    )

    allowed_predicates = (
        PRECOMPILE_VISIBLE_SEGMENT_PREDICATES
        if precompile_safe_only
        else EXPLICIT_VISIBLE_SEGMENT_PREDICATES
    )

    segments: list[tuple[str, str]] = []
    statement_sources = list(getattr(problem, "assumptions", ()))
    for construction in getattr(problem, "constructions", ()):
        statement_sources.extend(getattr(construction, "sentences", ()) or ())
    for tokens in statement_sources:
        if not tokens:
            continue
        predicate = str(tokens[0]).casefold()
        if predicate not in allowed_predicates:
            continue
        points = tuple(_clean_visual_point_name(token) for token in tokens[1:])
        candidates: Iterable[tuple[Any, Any]] = visible_segments_for_predicate(
            predicate,
            points,
        )
        for first, second in candidates:
            segment = _canonical_visual_segment(first, second)
            if segment is not None:
                segments.append(segment)
    return segments


def _merge_visual_segments(
    base_segments: Iterable[tuple[str, str]],
    derived_segments: Iterable[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Merge raw visual hints with DSL-derived edges, preserving provenance."""

    merged: list[tuple[str, str]] = []
    derived_added: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_segment, is_derived in (
        *((segment, False) for segment in base_segments),
        *((segment, True) for segment in derived_segments),
    ):
        if len(raw_segment) < 2:
            continue
        segment = _canonical_visual_segment(raw_segment[0], raw_segment[1])
        if segment is None or segment in seen:
            continue
        seen.add(segment)
        merged.append(segment)
        if is_derived:
            derived_added.append(segment)
    return merged, derived_added


class InteractiveBuildOutcome(NamedTuple):
    solver: Any
    problem: Any
    compiled_problem: Any
    precompile_report: Any
    report: dict[str, Any]


def _segment_from_instance(instance: Any) -> tuple[str, str] | None:
    if isinstance(instance, str):
        text = instance.strip()
        if not text:
            return None
        for sep in ("-", "_", ",", " "):
            if sep in text:
                parts = [p.strip() for p in text.split(sep) if p.strip()]
                if len(parts) == 2:
                    return parts[0], parts[1]
        letters = [ch for ch in text if ch.isalpha()]
        if len(letters) == 2:
            return letters[0], letters[1]
        return None
    if isinstance(instance, (list, tuple)) and len(instance) == 2:
        return str(instance[0]), str(instance[1])
    return None


def _xy_from_instance(instance: Any) -> tuple[float, float] | None:
    try:
        if isinstance(instance, dict):
            if "x" in instance and "y" in instance:
                return float(instance["x"]), float(instance["y"])
            if "coord" in instance:
                return _xy_from_instance(instance["coord"])
            if "coords" in instance:
                return _xy_from_instance(instance["coords"])
            if "position" in instance:
                return _xy_from_instance(instance["position"])
        elif isinstance(instance, (list, tuple)) and len(instance) >= 2:
            return float(instance[0]), float(instance[1])
    except (TypeError, ValueError):
        return None
    return None


def _point_coord_from_instance(instance: Any) -> tuple[str, tuple[float, float]] | None:
    if isinstance(instance, dict):
        raw_name = (
            instance.get("name")
            or instance.get("label")
            or instance.get("point")
            or instance.get("id")
        )
        xy = _xy_from_instance(instance)
        if raw_name is not None and xy is not None:
            return str(raw_name), xy
    elif isinstance(instance, (list, tuple)) and len(instance) >= 3:
        try:
            return str(instance[0]), (float(instance[1]), float(instance[2]))
        except (TypeError, ValueError):
            return None
    return None


def load_visual_hints(path: Path | None) -> VisualHints:
    if path is None:
        return VisualHints([], {}, None)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    problem_name = None
    if isinstance(payload, dict):
        raw_problem_name = payload.get("problem") or payload.get("problem_name")
        if raw_problem_name is not None:
            problem_name = str(raw_problem_name).strip() or None
    # The rendering contract deliberately accepts only the two top-level
    # visual fields.  Nested audit/debug fields can contain auxiliary points
    # and raw segments which must never become visible geometry.
    raw_instances = payload.get("line_instances", []) if isinstance(payload, dict) else []
    raw_point_coords = payload.get("point_coords", {}) if isinstance(payload, dict) else {}
    point_coords: dict[str, tuple[float, float]] = {}

    def add_point_coord(name: str, xy: tuple[float, float]) -> None:
        clean_name = name.split("@", 1)[0]
        if clean_name:
            point_coords[clean_name] = xy

    if isinstance(raw_point_coords, dict):
        for name, xy_like in raw_point_coords.items():
            xy = _xy_from_instance(xy_like)
            if xy is not None:
                add_point_coord(str(name), xy)
    elif isinstance(raw_point_coords, list):
        for instance in raw_point_coords:
            parsed = _point_coord_from_instance(instance)
            if parsed is not None:
                add_point_coord(*parsed)
    segments: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for instance in raw_instances:
        segment = _segment_from_instance(instance)
        if segment is None:
            continue
        key = tuple(sorted(segment, key=lambda name: (name.lower(), name)))
        if key in seen:
            continue
        seen.add(key)
        segments.append(segment)
    return VisualHints(segments, point_coords, problem_name)


def load_visible_segments(path: Path | None) -> list[tuple[str, str]]:
    return load_visual_hints(path).segments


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


def attach_build_report(
    record: dict[str, Any],
    build_report: dict[str, Any] | None,
) -> None:
    if not build_report:
        return
    report = make_jsonable(build_report)
    record["build_report"] = report
    record["build_mode"] = report.get("selected_build_mode")
    for key in (
        "selected_build_mode",
        "strict_build_success",
        "strict_build_elapsed_time",
        "strict_error_type",
        "strict_error_phase",
        "strict_error_recoverable",
        "fallback_enabled",
        "fallback_attempted",
        "fallback_build_success",
        "fallback_build_elapsed_time",
        "fallback_error_type",
        "fallback_error_phase",
        "symbolic_fallback_report",
        "forced_symbolic_fallback",
    ):
        record[key] = report.get(key)

    solved = record.get("status") == "solved"
    selected_mode = report.get("selected_build_mode")
    record["strict_solve_success"] = bool(solved and selected_mode == "strict")
    record["fallback_solve_success"] = bool(
        solved and selected_mode == "symbolic_fallback"
    )
    if record["strict_solve_success"]:
        record["final_status"] = "strict_solved"
    elif record["fallback_solve_success"]:
        record["final_status"] = "fallback_solved"
    elif report.get("fallback_build_success"):
        record["final_status"] = "fallback_built_but_unsolved"
    elif report.get("fallback_attempted"):
        record["final_status"] = "fallback_build_failed"
    elif report.get("strict_build_success"):
        record["final_status"] = "strict_built_but_unsolved"
    else:
        record["final_status"] = "strict_build_failed"


def build_solver_for_first_line(
    *,
    raw_line: str,
    line_no: int,
    problem_name: str | None,
    seed: int,
    rules_path: Path,
    result_root: Path,
    metric_config: dict[str, Any],
    use_visual_segments: bool,
    visible_segments: list[tuple[str, str]],
    visual_point_coords: dict[str, tuple[float, float]],
    symbolic_fallback_on_build_failure: bool,
    force_symbolic_fallback_build: bool,
    symbolic_fallback_topology_tolerance: float,
    phase_logger: PhaseLogger | None = None,
) -> InteractiveBuildOutcome:
    logger = phase_logger or PhaseLogger(None)
    with logger.timed("build_imports", input_line_no=line_no):
        from newclid.api import GeometricSolverBuilder
        from newclid.formulations.problem import ProblemJGEX
        from newclid.proof import ProofBuildError
        from newclid.symbolic_fallback import fallback_debug_report

    with logger.timed("build_parse_problem", input_line_no=line_no):
        parsed_name = problem_name or f"interactive_line_{line_no}"
        problem = ProblemJGEX.from_text(f"{parsed_name}\n{raw_line}")

    dsl_derived_segments = _dsl_predicate_visible_segments(
        problem,
        precompile_safe_only=True,
    )
    effective_visible_segments, dsl_segments_added = _merge_visual_segments(
        visible_segments,
        dsl_derived_segments,
    )
    logger.event(
        "visual_segments_repaired",
        input_line_no=line_no,
        raw_segment_count=len(visible_segments),
        dsl_candidate_segment_count=len(dsl_derived_segments),
        dsl_added_segment_count=len(dsl_segments_added),
        dsl_added_segments=dsl_segments_added,
        effective_segment_count=len(effective_visible_segments),
    )

    def configured_builder(*, build_mode: str, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        with logger.timed(
            "build_builder_setup",
            input_line_no=line_no,
            build_mode=build_mode,
            visible_segment_count=len(effective_visible_segments),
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
                    segments=effective_visible_segments,
                    point_coords=visual_point_coords,
                )
                .with_metric_coordinate_solver(
                    enabled=True,
                    debug=metric_config["debug"],
                    max_attempts=metric_config["max_attempts"],
                    prior_json=(
                        str(metric_config["prior_json"])
                        if metric_config["prior_json"]
                        else None
                    ),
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
            if build_mode == "symbolic_fallback":
                builder.with_symbolic_fallback_build(
                    enabled=True,
                    prior_json=(
                        str(metric_config["prior_json"])
                        if metric_config["prior_json"]
                        else None
                    ),
                    point_coords=visual_point_coords,
                    topology_tolerance=symbolic_fallback_topology_tolerance,
                )
            return builder

    report: dict[str, Any] = {
        "problem_name": problem.name,
        "selected_build_mode": None,
        "strict_build_success": False,
        "strict_build_elapsed_time": None,
        "strict_error_type": None,
        "strict_error_phase": None,
        "strict_error_recoverable": False,
        "fallback_enabled": symbolic_fallback_on_build_failure,
        "fallback_attempted": False,
        "fallback_build_success": False,
        "fallback_build_elapsed_time": None,
        "fallback_error_type": None,
        "fallback_error_phase": None,
        "symbolic_fallback_report": None,
        "forced_symbolic_fallback": force_symbolic_fallback_build,
    }

    if force_symbolic_fallback_build:
        report["fallback_enabled"] = True
        report["fallback_attempted"] = True
        fallback_output_dir = (
            result_root / "_symbolic_fallback" / f"interactive_line_{line_no}"
        )
        fallback_builder = configured_builder(
            build_mode="symbolic_fallback",
            output_dir=fallback_output_dir,
        )
        fallback_started = time.perf_counter()
        try:
            with logger.timed(
                "build_builder_build",
                input_line_no=line_no,
                build_mode="symbolic_fallback",
                forced=True,
            ):
                solver = fallback_builder.build(
                    max_attempts=metric_config["max_attempts"]
                )
            report["fallback_build_success"] = True
            report["selected_build_mode"] = "symbolic_fallback"
            report["symbolic_fallback_report"] = fallback_debug_report(
                solver.proof.dep_graph
            )
        except ProofBuildError as fallback_error:
            report["fallback_error_type"] = fallback_error.last_error_type
            report["fallback_error_phase"] = fallback_error.phase
            setattr(fallback_error, "interactive_build_report", report)
            raise
        finally:
            report["fallback_build_elapsed_time"] = (
                time.perf_counter() - fallback_started
            )
        precompile_report = fallback_builder.last_precompile_report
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
        return InteractiveBuildOutcome(
            solver=solver,
            problem=problem,
            compiled_problem=fallback_builder.last_compiled_problem,
            precompile_report=fallback_builder.last_precompile_report,
            report=report,
        )

    output_dir = result_root / f"interactive_line_{line_no}"
    strict_builder = configured_builder(build_mode="strict", output_dir=output_dir)
    strict_started = time.perf_counter()
    try:
        with logger.timed(
            "build_builder_build",
            input_line_no=line_no,
            build_mode="strict",
        ):
            solver = strict_builder.build(max_attempts=metric_config["max_attempts"])
        report["strict_build_elapsed_time"] = time.perf_counter() - strict_started
        report["strict_build_success"] = True
        report["selected_build_mode"] = "strict"
        builder = strict_builder
    except ProofBuildError as strict_error:
        report["strict_build_elapsed_time"] = time.perf_counter() - strict_started
        report["strict_error_type"] = strict_error.last_error_type
        report["strict_error_phase"] = strict_error.phase
        report["strict_error_recoverable"] = bool(
            strict_error.recoverable_by_symbolic_fallback
        )
        logger.event(
            "build_strict_error",
            input_line_no=line_no,
            error_type=strict_error.last_error_type,
            error_phase=strict_error.phase,
            recoverable=report["strict_error_recoverable"],
        )
        if not (
            symbolic_fallback_on_build_failure
            and strict_error.recoverable_by_symbolic_fallback
        ):
            setattr(strict_error, "interactive_build_report", report)
            raise

        report["fallback_attempted"] = True
        fallback_output_dir = (
            result_root / "_symbolic_fallback" / f"interactive_line_{line_no}"
        )
        fallback_builder = configured_builder(
            build_mode="symbolic_fallback",
            output_dir=fallback_output_dir,
        )
        fallback_started = time.perf_counter()
        try:
            with logger.timed(
                "build_builder_build",
                input_line_no=line_no,
                build_mode="symbolic_fallback",
            ):
                solver = fallback_builder.build(
                    max_attempts=metric_config["max_attempts"]
                )
            report["fallback_build_success"] = True
            report["selected_build_mode"] = "symbolic_fallback"
            report["symbolic_fallback_report"] = fallback_debug_report(
                solver.proof.dep_graph
            )
            builder = fallback_builder
        except ProofBuildError as fallback_error:
            report["fallback_error_type"] = fallback_error.last_error_type
            report["fallback_error_phase"] = fallback_error.phase
            setattr(fallback_error, "interactive_build_report", report)
            raise
        finally:
            report["fallback_build_elapsed_time"] = (
                time.perf_counter() - fallback_started
            )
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
    return InteractiveBuildOutcome(
        solver=solver,
        problem=problem,
        compiled_problem=builder.last_compiled_problem,
        precompile_report=builder.last_precompile_report,
        report=report,
    )


def _visual_name(value: Any) -> str:
    return str(value).strip().split("@", 1)[0].lower()


def _solver_visual_point_coords(
    solver: Any,
    visual_hints: VisualHints,
    visible_segments: Iterable[tuple[str, str]] | None = None,
) -> dict[str, tuple[float, float]]:
    from newclid.dependencies.symbols import Point

    graph = getattr(solver.proof, "symbols_graph", None)
    coords: dict[str, tuple[float, float]] = {}
    if graph is not None:
        try:
            points = graph.nodes_of_type(Point)
        except Exception:
            points = ()
        for point in points:
            numeric = getattr(point, "num", None)
            name = _visual_name(getattr(point, "name", ""))
            if not name or numeric is None:
                continue
            try:
                x, y = float(numeric.x), float(numeric.y)
            except (TypeError, ValueError, AttributeError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                coords[name] = (x, y)

    visible_names = {
        _visual_name(name) for name in visual_hints.point_coords
    }
    segments = visible_segments if visible_segments is not None else visual_hints.segments
    for segment in segments:
        if isinstance(segment, (list, tuple)) and len(segment) >= 2:
            visible_names.update(_visual_name(name) for name in segment[:2])

    # Hints are a fallback for points that have no numeric write-back yet.
    for name, value in visual_hints.point_coords.items():
        clean_name = _visual_name(name)
        if clean_name not in coords:
            coords[clean_name] = value
    if visible_names:
        coords = {name: value for name, value in coords.items() if name in visible_names}
    return coords


def _visual_point_line_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length <= 1e-12:
        return math.inf
    return abs(dx * (start[1] - point[1]) - (start[0] - point[0]) * dy) / length


def _visual_intersection_point_name(
    point_coords: Mapping[str, Iterable[float]],
    first: tuple[str, str],
    second: tuple[str, str],
) -> str | None:
    if any(name not in point_coords for name in (*first, *second)):
        return None
    a = tuple(float(value) for value in point_coords[first[0]])
    b = tuple(float(value) for value in point_coords[first[1]])
    c = tuple(float(value) for value in point_coords[second[0]])
    d = tuple(float(value) for value in point_coords[second[1]])
    scale = max(math.dist(a, b), math.dist(c, d), 1.0)
    candidates: list[tuple[float, str]] = []
    for name, raw_point in point_coords.items():
        point = tuple(float(value) for value in raw_point)
        error = _visual_point_line_distance(point, a, b) + _visual_point_line_distance(point, c, d)
        if error <= scale * 1e-4:
            candidates.append((error, name))
    return min(candidates)[1] if candidates else None


def _visual_markers_from_dsl(
    construction_dsl: str,
    point_coords: Mapping[str, Iterable[float]],
) -> list[dict[str, Any]]:
    """Extract black circle, cyclic, perpendicular and congruence markers."""

    markers: list[dict[str, Any]] = []
    congruence_pairs: list[tuple[tuple[str, str], tuple[str, str]]] = []
    congruence_segments: list[tuple[str, str]] = []
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def canonical_segment(first: str, second: str) -> tuple[str, str]:
        return tuple(sorted((first, second)))  # type: ignore[return-value]

    def find(segment: tuple[str, str]) -> tuple[str, str]:
        parent.setdefault(segment, segment)
        root = segment
        while parent[root] != root:
            root = parent[root]
        while parent[segment] != segment:
            next_segment = parent[segment]
            parent[segment] = root
            segment = next_segment
        return root

    def union(first: tuple[str, str], second: tuple[str, str]) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for clause in re.split(r"[;\n]+", construction_dsl):
        tokens = clause.strip().split()
        if len(tokens) < 3 or tokens[0].lower() != "assume":
            continue
        relation = tokens[1].lower()
        raw_args = [_visual_name(token) for token in tokens[2:]]
        args = raw_args[: raw_args.index("?")] if "?" in raw_args else raw_args
        if relation == "cong" and len(args) >= 4:
            first = canonical_segment(args[0], args[1])
            second = canonical_segment(args[2], args[3])
            union(first, second)
            congruence_pairs.append((first, second))
            for segment in (first, second):
                if segment not in congruence_segments:
                    congruence_segments.append(segment)
        elif relation == "circle" and len(args) >= 2:
            markers.append({"kind": "circle", "center": args[0], "point": args[1], "through_points": args[1:]})
        elif relation == "cyclic" and len(args) >= 3:
            markers.append({"kind": "circle", "points": args})
        elif relation == "perp" and len(args) >= 4:
            first = (args[0], args[1])
            second = (args[2], args[3])
            center = _visual_intersection_point_name(point_coords, first, second)
            if center is not None:
                first_arm = first[1] if first[0] == center else first[0]
                second_arm = second[1] if second[0] == center else second[0]
                markers.append(
                    {
                        "kind": "right_angle",
                        "center": center,
                        "arms": [first_arm, second_arm],
                    }
                )

    equality_counts: dict[tuple[str, str], int] = {}
    next_count = 1
    for segment in congruence_segments:
        root = find(segment)
        if root not in equality_counts:
            equality_counts[root] = next_count
            next_count += 1
    marked_segments: set[tuple[str, str]] = set()
    for first, second in congruence_pairs:
        count = equality_counts[find(first)]
        for segment in (first, second):
            if segment in marked_segments:
                continue
            marked_segments.add(segment)
            markers.append({"kind": "congruence", "segment": list(segment), "count": count})
    return markers


def render_solver_figures(
    solver,
    rendered_dir: Path,
    *,
    visual_hints: VisualHints,
    construction_dsl: str,
) -> dict[str, str]:
    from newclid.numerical.visual_renderer import render_visual_hints_figure

    rendered_dir.mkdir(parents=True, exist_ok=True)
    dep_graph = getattr(getattr(solver, "proof", None), "dep_graph", None)
    graph_segments = sorted(
        tuple(segment)
        for segment in getattr(dep_graph, "visible_segments", ())
        if isinstance(segment, (list, tuple)) and len(segment) >= 2
    )
    effective_segments = graph_segments or list(visual_hints.segments)
    point_coords = _solver_visual_point_coords(
        solver,
        visual_hints,
        effective_segments,
    )
    markers = _visual_markers_from_dsl(construction_dsl, point_coords)
    output_path = rendered_dir / "problem_figure.png"
    render_metadata = render_visual_hints_figure(
        point_coords=point_coords,
        visible_segments=effective_segments,
        output_path=output_path,
        pixels=512,
        markers=markers,
        show_parallel_markers=False,
    )
    metadata_path = rendered_dir / "problem_figure_render_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                **render_metadata,
                "raw_visual_hint_segments": [
                    list(segment) for segment in visual_hints.segments
                ],
                "dependency_graph_visible_segments": [
                    list(segment) for segment in effective_segments
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "problem_figure": str(output_path),
        "problem_figure_render_metadata": str(metadata_path),
    }


def run_interactive_rounds(
    *,
    input_path: Path,
    problem_name: str | None,
    summary_out: Path,
    llm_out: Path,
    seed: int,
    timeout: int,
    compute_symbolic_retry_timeout: int | None = None,
    rules_path: Path,
    config_path: Path | None,
    result_root: Path,
    metric_config: dict[str, Any],
    llm_include_premises: bool,
    emit_angle3_semantic_affine: bool,
    angle_closure_numeric_local_split: bool,
    length_residual_legacy_fallback: bool,
    graph_threshold: int,
    use_visual_segments: bool,
    visible_segments: list[tuple[str, str]],
    visual_point_coords: dict[str, tuple[float, float]],
    symbolic_fallback_on_build_failure: bool,
    force_symbolic_fallback_build: bool,
    symbolic_fallback_topology_tolerance: float,
    render_figures: bool,
    llm_feedback_language: str,
    phase_logger: PhaseLogger | None = None,
) -> list[dict[str, Any]]:
    logger = phase_logger or PhaseLogger(None)
    with logger.timed("runtime_imports"):
        from newclid.configs import load_solver_config
        from newclid.interactive.session import InteractiveSolverSession

    config_overrides: dict[str, Any] = {
        "enable_numeric_solver": True,
        "numeric_debug": True,
        "numeric_writeback": True,
        "numeric_symbolic_feedback": False,
        "llm_include_premises": llm_include_premises,
        "emit_angle3_semantic_affine": emit_angle3_semantic_affine,
        "use_visual_segments": use_visual_segments,
        "angle_closure_allow_numeric_local_split": angle_closure_numeric_local_split,
        "length_closure_residual_legacy_fallback": length_residual_legacy_fallback,
        "graph_threshold": graph_threshold,
    }
    if compute_symbolic_retry_timeout is not None:
        config_overrides["compute_symbolic_retry_timeout"] = max(
            1, int(compute_symbolic_retry_timeout)
        )

    with logger.timed("load_solver_config"):
        config = load_solver_config(
            config_path,
            **config_overrides,
        )

    records: list[dict[str, Any]] = []
    llm_lines: list[str] = []
    session: InteractiveSolverSession | None = None
    solver = None
    round_id = 0
    first_problem_text = ""
    initial_build_report: dict[str, Any] | None = None
    rendered_dir = summary_out.parent / "rendered"
    visual_hints = VisualHints(visible_segments, visual_point_coords, problem_name)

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
                    build_outcome = build_solver_for_first_line(
                        raw_line=stripped,
                        line_no=input_line_no,
                        problem_name=problem_name,
                        seed=seed,
                        rules_path=rules_path,
                        result_root=result_root,
                        metric_config=metric_config,
                        use_visual_segments=use_visual_segments,
                        visible_segments=visible_segments,
                        visual_point_coords=visual_point_coords,
                        symbolic_fallback_on_build_failure=(
                            symbolic_fallback_on_build_failure
                        ),
                        force_symbolic_fallback_build=(
                            force_symbolic_fallback_build
                        ),
                        symbolic_fallback_topology_tolerance=(
                            symbolic_fallback_topology_tolerance
                        ),
                        phase_logger=logger,
                    )
                    solver = build_outcome.solver
                    problem = build_outcome.problem
                    compiled_problem = build_outcome.compiled_problem
                    precompile_report = build_outcome.precompile_report
                    initial_build_report = build_outcome.report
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
                        render_solver_figures(
                            solver,
                            rendered_dir,
                            visual_hints=visual_hints,
                            construction_dsl=first_problem_text.split("?", 1)[0],
                        )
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
            attach_build_report(record, initial_build_report)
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
            exception_build_report = getattr(
                exc,
                "interactive_build_report",
                initial_build_report,
            )
            if round_id == 1 and build_elapsed == 0.0 and exception_build_report:
                build_elapsed = float(
                    exception_build_report.get("strict_build_elapsed_time") or 0.0
                ) + float(
                    exception_build_report.get("fallback_build_elapsed_time") or 0.0
                )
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
            attach_build_report(record, exception_build_report)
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
    parser.add_argument(
        "--problem-name",
        default=None,
        help="Problem id used to select keyed coordinate priors. Defaults to the visual JSON problem field or a numeric input parent folder.",
    )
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
    parser.add_argument(
        "--compute-symbolic-retry-timeout",
        type=int,
        default=None,
        help=(
            "Override only compute_symbolic_retry_timeout for the DDAR retry; "
            "the default remains the solver-config value."
        ),
    )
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
        "--length-residual-legacy-fallback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run the legacy target-local residual fallback after residual linearization fails.",
    )
    parser.add_argument(
        "--graph-threshold",
        type=int,
        default=10,
        help="Use full-graph algebraic closure when the problem has at most this many points; 0 disables.",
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
        "--visual-segments-json",
        type=Path,
        default=None,
        help="Optional preprocess result JSON containing line_instances.",
    )
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--result-root", type=Path, default=None)
    parser.add_argument("--metric-prior-json", type=Path, default=None)
    parser.add_argument(
        "--symbolic-fallback-on-build-failure",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Retry a recoverable strict build failure with a fresh symbolic fallback ProofState.",
    )
    parser.add_argument(
        "--force-symbolic-fallback-build",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Skip strict metric build and start from a fresh symbolic fallback "
            "ProofState. Intended for a second subprocess after strict hard timeout."
        ),
    )
    parser.add_argument(
        "--symbolic-fallback-topology-tolerance",
        type=float,
        default=1e-2,
        help="Tolerance used only by lazy topology checks in symbolic fallback mode.",
    )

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
    inferred_problem_name = args.problem_name or visual_hints.problem_name
    if inferred_problem_name is None and args.input.parent.name.isdigit():
        inferred_problem_name = args.input.parent.name
    phase_logger.event(
        "visual_hints_loaded",
        problem_name=inferred_problem_name,
        visible_segment_count=len(visual_hints.segments),
        visual_point_coord_count=len(visual_hints.point_coords),
    )
    records = run_interactive_rounds(
        input_path=args.input,
        problem_name=inferred_problem_name,
        summary_out=args.summary_out,
        llm_out=args.llm_out,
        seed=args.seed,
        timeout=args.timeout,
        compute_symbolic_retry_timeout=args.compute_symbolic_retry_timeout,
        rules_path=args.rules,
        config_path=args.config,
        result_root=result_root,
        metric_config=metric_config,
        llm_include_premises=args.llm_include_premises,
        emit_angle3_semantic_affine=args.emit_angle3_semantic_affine,
        angle_closure_numeric_local_split=args.angle_closure_numeric_local_split,
        length_residual_legacy_fallback=args.length_residual_legacy_fallback,
        graph_threshold=args.graph_threshold,
        use_visual_segments=args.use_visual_segments,
        visible_segments=visual_hints.segments,
        visual_point_coords=visual_hints.point_coords,
        symbolic_fallback_on_build_failure=(
            args.symbolic_fallback_on_build_failure
        ),
        force_symbolic_fallback_build=args.force_symbolic_fallback_build,
        symbolic_fallback_topology_tolerance=(
            args.symbolic_fallback_topology_tolerance
        ),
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
