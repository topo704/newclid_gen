from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_SELECTION = Path(
    r"D:\python_project\DSL\Gen_Newclid\Geoaux\_batch_random50_seed20260721\selection_manifest.json"
)
DEFAULT_INPUT_ROOT = Path(r"D:\python_project\DSL\geoaux_dsl_3\addaux")
DEFAULT_PYTHON = Path(r"D:\Anaconda_envs\envs\llm\python.exe")
DEFAULT_RULES = Path(__file__).resolve().parents[1] / "default_configs" / "unabridged_rules.txt"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _append_jsonl(path: Path, value: Any, lock: threading.Lock) -> None:
    with lock, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _md(value: Any) -> str:
    if value is None or value == "":
        return "-"
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _finished_manifest(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "manifest.json"
    if not path.exists():
        return None
    try:
        payload = _load_json(path)
    except Exception:
        return None
    return payload if payload.get("status") == "complete" else None


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ("taskkill", "/PID", str(process.pid), "/T", "/F"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:  # pragma: no cover
        process.kill()


def _filtered_visual_path(problem_dir: Path, run_id: str) -> Path:
    return problem_dir / "_compute_inputs" / run_id / "visual_hints.filtered.json"


def _write_filtered_visual(source: Path, target: Path) -> dict[str, Any]:
    payload = _load_json(source)
    if not isinstance(payload, dict):
        raise ValueError(f"visual JSON must be an object: {source}")
    filtered = {
        "line_instances": payload.get("line_instances", []),
        "point_coords": payload.get("point_coords", {}),
    }
    _dump_json(target, filtered)
    return {
        "line_instance_count": len(filtered["line_instances"])
        if isinstance(filtered["line_instances"], list)
        else None,
        "point_coord_count": len(filtered["point_coords"])
        if isinstance(filtered["point_coords"], dict)
        else None,
        "filtered_visual": str(target),
    }


def _candidate_display(candidate: dict[str, Any]) -> tuple[str, list[str], str, list[str | None]]:
    a_goal = candidate.get("a_goal") or {}
    a_text = a_goal.get("display", str(a_goal))
    b_texts = [
        goal.get("display", str(goal)) if isinstance(goal, dict) else str(goal)
        for goal in candidate.get("b_goals") or []
    ]
    debug = candidate.get("discovery_debug") or {}
    target_value = (
        ((debug.get("target_event") or {}).get("constant") or {}).get("value")
    )
    values_by_goal: dict[str, Any] = {}
    for event in debug.get("action_events") or []:
        constant = event.get("constant") or {}
        goal = constant.get("compute_goal")
        if goal is not None and goal not in values_by_goal:
            values_by_goal[str(goal)] = constant.get("value")
    b_values = [
        values_by_goal.get(goal)
        for goal in b_texts
    ]
    a_with_value = f"{a_text} = {target_value}" if target_value is not None else a_text
    return (
        a_with_value,
        b_texts,
        str(candidate.get("route") or ""),
        [str(v) if v is not None else None for v in b_values],
    )


def _compact_dsl(path: Path, *, max_chars: int = 360) -> str:
    if not path.is_file():
        return ""
    text = " ".join(
        line.split("#", 1)[0].strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.split("#", 1)[0].strip()
    )
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _segment_key(a: Any, b: Any) -> tuple[str, str]:
    a_name = str(a).strip().split("@", 1)[0].casefold()
    b_name = str(b).strip().split("@", 1)[0].casefold()
    return tuple(sorted((a_name, b_name), key=lambda name: (name.lower(), name)))


def _segment_from_instance(instance: Any) -> tuple[str, str] | None:
    if isinstance(instance, str):
        text = instance.strip()
        if not text:
            return None
        for separator in ("-", "_", ",", " "):
            if separator not in text:
                continue
            parts = [part.strip() for part in text.split(separator) if part.strip()]
            if len(parts) == 2:
                return _segment_key(parts[0], parts[1])
        letters = [character for character in text if character.isalpha()]
        if len(letters) == 2:
            return _segment_key(letters[0], letters[1])
        return None
    if isinstance(instance, (list, tuple)) and len(instance) == 2:
        return _segment_key(instance[0], instance[1])
    return None


def _segments_from_visual(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        return []
    payload = _load_json(path)
    raw = payload.get("line_instances", []) if isinstance(payload, dict) else []
    segments: set[tuple[str, str]] = set()
    if isinstance(raw, list):
        for instance in raw:
            segment = _segment_from_instance(instance)
            if segment is not None:
                segments.add(segment)
    return sorted(segments)


def _constant_implied_segments(dsl_text: str) -> set[tuple[str, str]]:
    segments: set[tuple[str, str]] = set()
    for raw_part in dsl_text.replace("\n", " ").split(";"):
        part = raw_part.split("#", 1)[0].strip()
        if not part.startswith("assume "):
            continue
        tokens = part.split()
        if len(tokens) < 3:
            continue
        pred = tokens[1]
        args = tokens[2:]
        if pred in {"lconst", "l2const"} and len(args) >= 2:
            segments.add(_segment_key(args[0], args[1]))
        elif pred in {"rconst", "r2const", "aconst"} and len(args) >= 4:
            segments.add(_segment_key(args[0], args[1]))
            segments.add(_segment_key(args[2], args[3]))
        elif pred in {"angle3_const", "sinconst", "cosconst", "tanconst"} and len(args) >= 3:
            segments.add(_segment_key(args[0], args[1]))
            segments.add(_segment_key(args[1], args[2]))
        elif pred == "sconst" and len(args) >= 5 and args[0] != "circle":
            points = args[1:-1]
            for index, point in enumerate(points):
                segments.add(_segment_key(point, points[(index + 1) % len(points)]))
        elif pred in {"arc_measure_const", "arc_length_const"} and len(args) >= 4:
            center = args[0]
            for point in args[1:-1]:
                segments.add(_segment_key(center, point))
    return segments


def _visible_segments_for_report(row: dict[str, Any]) -> tuple[list[tuple[str, str]], str]:
    state_path = Path(row.get("output_dir", "")) / "initial_state" / "discovery_state.json"
    if state_path.is_file():
        state = _load_json(state_path)
        segments = state.get("visible_segments")
        if isinstance(segments, list):
            parsed = [
                _segment_key(segment[0], segment[1])
                for segment in segments
                if isinstance(segment, (list, tuple)) and len(segment) == 2
            ]
            if parsed:
                return sorted(set(parsed)), "solver_state"

    visual_segments = set(_segments_from_visual(Path(row.get("filtered_visual") or "")))
    dsl_path = Path(row.get("dsl", ""))
    dsl_text = dsl_path.read_text(encoding="utf-8-sig") if dsl_path.is_file() else ""
    visual_segments.update(_constant_implied_segments(dsl_text))
    return sorted(visual_segments), "fallback_visual_plus_explicit_constants"


def _segments_text(segments: list[tuple[str, str]], *, max_items: int = 24) -> str:
    labels = [f"{a}{b}" for a, b in segments]
    if len(labels) <= max_items:
        return ", ".join(labels)
    return ", ".join(labels[:max_items]) + f", ... (+{len(labels) - max_items})"


def _read_problem_candidates(problem_id: str, run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "discovery" / "candidates.jsonl"
    if not path.is_file():
        return []
    replay_by_id: dict[str, dict[str, Any]] = {}
    replay_root = run_dir / "replay"
    if replay_root.is_dir():
        for replay_path in replay_root.rglob("replay_result.json"):
            replay = _load_json(replay_path)
            replay_by_id[str(replay.get("candidate_id"))] = replay

    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        if not raw_line.strip():
            continue
        candidate = json.loads(raw_line)
        candidate_id = str(candidate.get("candidate_id"))
        replay = replay_by_id.get(candidate_id) or {}
        a_text, b_texts, route, b_values = _candidate_display(candidate)
        debug = candidate.get("discovery_debug") or {}
        plan = debug.get("state_tree_plan") or {}
        step_formulas: list[str] = []
        for step in plan.get("expanded_steps") or plan.get("steps") or []:
            core_formula = step.get("core_formula") or {}
            a_goal = step.get("a_goal") or ""
            formula_name = core_formula.get("formula_name") or ""
            formula_id = core_formula.get("formula_id") or ""
            if a_goal or formula_name or formula_id:
                if formula_id:
                    step_formulas.append(f"{a_goal}: {formula_name} [{formula_id}]")
                else:
                    step_formulas.append(f"{a_goal}: {formula_name}")
        rows.append(
            {
                "problem_id": problem_id,
                "candidate_id": candidate_id,
                "a_goal": a_text,
                "b_goals": b_texts,
                "b_values": b_values,
                "chain_display": plan.get("expanded_display") or plan.get("display") or "",
                "thought_depth": plan.get("thought_depth"),
                "action_depth": plan.get("action_depth"),
                "step_formulas": step_formulas,
                "route": route,
                "witness_formula_ids": candidate.get("witness_formula_ids") or [],
                "accepted": replay.get("accepted"),
                "rejection_reasons": replay.get("rejection_reasons") or [],
            }
        )
    return rows


def _state_stats(run_dir: Path) -> dict[str, Any]:
    state_path = run_dir / "initial_state" / "discovery_state.json"
    if not state_path.is_file():
        return {}
    state = _load_json(state_path)
    topology = state.get("topology_expansion") or {}
    return {
        "length_formula_count": (state.get("length_pool") or {}).get("formula_count"),
        "angle_record_count": state.get("angle_record_count"),
        "cross_formula_count": (state.get("cross_domain_pool") or {}).get("formula_count"),
        "global_line_split_count": topology.get("global_line_split_count"),
        "global_angle_added_record_count": topology.get("global_angle_added_record_count"),
    }


def _run_one(item: dict[str, Any], *, args: argparse.Namespace, batch_dir: Path) -> dict[str, Any]:
    problem_id = str(item["problem_id"])
    problem_dir = args.input_root / problem_id
    dsl_path = problem_dir / "problem_dsl_from_json.txt"
    visual_path = problem_dir / "projected_visual_segments_for_newclid.json"
    run_dir = problem_dir / args.run_id
    log_dir = problem_dir / "_compute_process_logs" / args.run_id
    stdout_path = log_dir / "stdout.txt"
    stderr_path = log_dir / "stderr.txt"
    started = time.time()

    if not dsl_path.is_file() or not visual_path.is_file():
        return {
            "problem_id": problem_id,
            "status": "missing_input",
            "elapsed_seconds": round(time.time() - started, 3),
            "source_dir": str(problem_dir),
            "dsl": str(dsl_path),
            "visual_json": str(visual_path),
            "output_dir": str(run_dir),
        }

    existing = _finished_manifest(run_dir)
    if existing is not None and not args.force:
        result = existing.get("result") or {}
        return {
            "problem_id": problem_id,
            "status": "complete",
            "reused_existing": True,
            "elapsed_seconds": 0.0,
            "source_dir": str(problem_dir),
            "dsl": str(dsl_path),
            "visual_json": str(visual_path),
            "output_dir": str(run_dir),
            "candidate_count": result.get("candidate_count"),
            "accepted_count": result.get("accepted_count"),
            "rejected_count": result.get("rejected_count"),
            "error_count": result.get("error_count"),
            **_state_stats(run_dir),
        }

    try:
        visual_meta = _write_filtered_visual(
            visual_path,
            _filtered_visual_path(problem_dir, args.run_id),
        )
    except Exception as exc:
        return {
            "problem_id": problem_id,
            "status": "failed_filter_visual",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_seconds": round(time.time() - started, 3),
            "source_dir": str(problem_dir),
            "dsl": str(dsl_path),
            "visual_json": str(visual_path),
            "output_dir": str(run_dir),
        }

    command = [
        str(args.python_executable),
        str(args.discovery_script),
        "--dsl",
        str(dsl_path),
        "--visual-hints-json",
        visual_meta["filtered_visual"],
        "--output-root",
        str(problem_dir),
        "--run-id",
        args.run_id,
        "--rules",
        str(args.rules),
        "--python-executable",
        str(args.python_executable),
        "--seed",
        str(args.solver_seed),
        "--ddar-timeout",
        str(args.ddar_timeout),
        "--replay-timeout",
        str(args.replay_timeout),
        "--metric-max-attempts",
        str(args.metric_max_attempts),
    ]
    command.append("--validate-with-base" if args.validate_with_base else "--no-validate-with-base")
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        process = subprocess.Popen(
            command,
            cwd=str(args.repo_root),
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
        )
        try:
            exit_code = process.wait(timeout=args.process_timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_tree(process)
            exit_code = process.wait()

    manifest = _finished_manifest(run_dir)
    result = manifest.get("result", {}) if manifest is not None else {}
    status = "timeout" if timed_out else "complete" if exit_code == 0 and manifest else "failed"
    error_payload: dict[str, Any] = {}
    if status == "failed":
        failed_manifest_path = run_dir / "manifest.json"
        if failed_manifest_path.is_file():
            failed_manifest = _load_json(failed_manifest_path)
            error_payload = {
                "error_type": failed_manifest.get("error_type"),
                "error": failed_manifest.get("error"),
            }

    return {
        "problem_id": problem_id,
        "status": status,
        "exit_code": exit_code,
        "reused_existing": False,
        "elapsed_seconds": round(time.time() - started, 3),
        "source_dir": str(problem_dir),
        "dsl": str(dsl_path),
        "visual_json": str(visual_path),
        "output_dir": str(run_dir),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "candidate_count": result.get("candidate_count"),
        "accepted_count": result.get("accepted_count"),
        "rejected_count": result.get("rejected_count"),
        "error_count": result.get("error_count"),
        **visual_meta,
        **_state_stats(run_dir),
        **error_payload,
    }


def _existing_row(item: dict[str, Any], *, args: argparse.Namespace) -> dict[str, Any]:
    problem_id = str(item["problem_id"])
    problem_dir = args.input_root / problem_id
    dsl_path = problem_dir / "problem_dsl_from_json.txt"
    visual_path = problem_dir / "projected_visual_segments_for_newclid.json"
    run_dir = problem_dir / args.run_id
    filtered_visual = _filtered_visual_path(problem_dir, args.run_id)
    manifest_path = run_dir / "manifest.json"
    manifest = _load_json(manifest_path) if manifest_path.is_file() else {}
    result = manifest.get("result") or {}
    status = str(manifest.get("status") or "missing")
    if status == "running":
        status = "incomplete"
    if status == "complete":
        public_status = "complete"
    elif manifest.get("error_type") or manifest.get("error"):
        public_status = "failed"
    else:
        public_status = status
    visual_meta = {"line_instance_count": None, "point_coord_count": None}
    if filtered_visual.is_file():
        payload = _load_json(filtered_visual)
        visual_meta = {
            "line_instance_count": len(payload.get("line_instances", []))
            if isinstance(payload, dict) and isinstance(payload.get("line_instances"), list)
            else None,
            "point_coord_count": len(payload.get("point_coords", {}))
            if isinstance(payload, dict) and isinstance(payload.get("point_coords"), dict)
            else None,
        }
    return {
        "problem_id": problem_id,
        "status": public_status,
        "reused_existing": True,
        "elapsed_seconds": (
            round(float(manifest["finished_at"]) - float(manifest["started_at"]), 3)
            if manifest.get("started_at") and manifest.get("finished_at")
            else None
        ),
        "source_dir": str(problem_dir),
        "dsl": str(dsl_path),
        "visual_json": str(visual_path),
        "output_dir": str(run_dir),
        "candidate_count": result.get("candidate_count"),
        "accepted_count": result.get("accepted_count"),
        "rejected_count": result.get("rejected_count"),
        "error_count": result.get("error_count"),
        "filtered_visual": str(filtered_visual),
        "error_type": manifest.get("error_type"),
        "error": manifest.get("error"),
        **visual_meta,
        **_state_stats(run_dir),
    }


def _failure_clusters(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    for row in results:
        if row["status"] == "complete":
            continue
        label = row["status"]
        if row.get("error_type") or row.get("error"):
            label = f"{row.get('error_type')}: {row.get('error')}"
        stderr_path = Path(row.get("stderr", ""))
        if stderr_path.is_file():
            text = stderr_path.read_text(encoding="utf-8", errors="replace")
            if "Point' object has no attribute 'num" in text:
                label = "AttributeError: Point.num"
        counter[label] += 1
    return [
        {"reason": reason, "count": count}
        for reason, count in counter.most_common()
    ]


def _write_report(
    *,
    args: argparse.Namespace,
    batch_dir: Path,
    selection: dict[str, Any],
    summary: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> None:
    report_path = args.report_path
    status_counts = summary["status_counts"]
    lines = [
        "# Geoaux DSL3 Addaux Random50 Compute A/B 生成报告",
        "",
        "## 运行范围",
        "",
        f"- 批次：`{args.run_id}`",
        f"- 题目集合：沿用 `{args.selection_manifest}` 中之前测试过的 50 道题号",
        f"- 输入根目录：`{args.input_root}`",
        "- 每题输入：`problem_dsl_from_json.txt` 与 `projected_visual_segments_for_newclid.json`",
        "- 视觉 JSON 策略：只保留 `line_instances` 和 `point_coords` 两个键后传入脚本",
        f"- 输出策略：每题中间结果写入对应子目录下的 `{args.run_id}`",
        f"- 运行环境：`{args.python_executable}`",
        f"- DDAR timeout：`{args.ddar_timeout}s`；base replay timeout：`{args.replay_timeout}s`；整题 timeout：`{args.process_timeout}s`",
        "",
        "## 汇总",
        "",
        f"- 选中题目数：`{selection.get('selected_count', len(selection.get('selected', [])))}`",
        f"- 状态分布：`{status_counts}`",
        f"- 产生候选的题目：`{summary['problems_with_candidates']}`",
        f"- A/B 候选总数：`{summary['candidate_count']}`",
        f"- 严格 replay 通过：`{summary['accepted_count']}`",
        f"- 严格 replay 拒绝：`{summary['rejected_count']}`",
        f"- replay 异常：`{summary['error_count']}`",
        "",
        "## 方程池统计",
        "",
        f"- Length 方程总数：`{summary['length_formula_count']}`",
        f"- 全局 line 拆分方程总数：`{summary['global_line_split_count']}`",
        f"- Angle3 方程记录总数：`{summary['angle_record_count']}`",
        f"- 全局 Angle3 去重补入记录总数：`{summary['global_angle_added_record_count']}`",
        f"- Cross-domain 方程总数：`{summary['cross_formula_count']}`",
        "",
        "## A/B 候选明细",
        "",
    ]
    if candidates:
        lines.extend(
            [
                "| 题目 | 目标 A | 前提 B | 路径 | 桥接公式 | replay |",
                "|---|---|---|---|---|---|",
            ]
        )
        for row in candidates:
            if row["accepted"] is True:
                replay_text = "通过"
            elif row["accepted"] is False:
                replay_text = "拒绝：" + ", ".join(row["rejection_reasons"])
            else:
                replay_text = "未完成"
            b_parts = []
            for index, goal in enumerate(row["b_goals"]):
                value = row["b_values"][index] if index < len(row["b_values"]) else None
                b_parts.append(f"{goal} = {value}" if value is not None else goal)
            lines.append(
                "| "
                + " | ".join(
                    _md(value)
                    for value in (
                        row["problem_id"],
                        row["a_goal"],
                        "; ".join(b_parts),
                        row["route"],
                        "; ".join(row["witness_formula_ids"]),
                        replay_text,
                    )
                )
                + " |"
            )
    else:
        lines.append("本批次没有发现 A/B 候选。")

    lines.extend(
        [
            "",
            "## 逐题基本信息",
            "",
            "| 题目 | 题干 DSL | 原始可见线段 | 最终使用可见线段 | 线段来源 | 点数 | 候选/通过 |",
            "|---|---|---|---|---|---:|---:|",
        ]
    )
    for row in summary["results"]:
        dsl_path = Path(row.get("dsl", ""))
        raw_segments = _segments_from_visual(Path(row.get("filtered_visual") or ""))
        final_segments, segment_source = _visible_segments_for_report(row)
        lines.append(
            "| "
            + " | ".join(
                _md(value)
                for value in (
                    row["problem_id"],
                    _compact_dsl(dsl_path),
                    _segments_text(raw_segments),
                    _segments_text(final_segments),
                    segment_source,
                    row.get("point_coord_count"),
                    f"{row.get('candidate_count') or 0}/{row.get('accepted_count') or 0}",
                )
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 逐题结果",
            "",
            "| 题目 | 状态 | 候选 | 通过 | 拒绝 | replay异常 | Length | line拆分 | Angle3 | Angle补入 | Cross | 耗时(s) | 输出目录 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["results"]:
        lines.append(
            "| "
            + " | ".join(
                _md(value)
                for value in (
                    row["problem_id"],
                    row["status"],
                    row.get("candidate_count"),
                    row.get("accepted_count"),
                    row.get("rejected_count"),
                    row.get("error_count"),
                    row.get("length_formula_count"),
                    row.get("global_line_split_count"),
                    row.get("angle_record_count"),
                    row.get("global_angle_added_record_count"),
                    row.get("cross_formula_count"),
                    row.get("elapsed_seconds"),
                    row.get("output_dir"),
                )
            )
            + " |"
        )

    lines.extend(["", "## 失败与超时", ""])
    if summary["failure_clusters"]:
        for cluster in summary["failure_clusters"]:
            lines.append(f"- {cluster['count']} 道：`{_md(cluster['reason'])}`")
    else:
        lines.append("无失败或超时。")

    lines.extend(
        [
            "",
            "## 产物索引",
            "",
            f"- 批次目录：`{batch_dir}`",
            f"- 机器可读汇总：`{batch_dir / 'batch_summary.json'}`",
            f"- 候选明细：`{batch_dir / 'candidate_details.jsonl'}`",
            f"- 报告文档：`{report_path}`",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run compute A/B discovery on the previous random50 IDs under geoaux_dsl_3/addaux."
    )
    parser.add_argument("--selection-manifest", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--run-id", default="dsl3_addaux_random50_compute_20260723")
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument(
        "--discovery-script",
        type=Path,
        default=Path(__file__).with_name("run_compute_discovery.py"),
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_INPUT_ROOT / "doc" / "Geoaux_DSL3_Addaux_Random50_Compute_Report_20260723.md",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--process-timeout", type=int, default=600)
    parser.add_argument("--solver-seed", type=int, default=998244353)
    parser.add_argument("--ddar-timeout", type=int, default=30)
    parser.add_argument("--replay-timeout", type=int, default=30)
    parser.add_argument("--metric-max-attempts", type=int, default=3)
    parser.add_argument(
        "--validate-with-base",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Regenerate batch summary/report from existing per-problem outputs.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.selection_manifest = args.selection_manifest.resolve()
    args.input_root = args.input_root.resolve()
    args.python_executable = args.python_executable.resolve()
    args.rules = args.rules.resolve()
    args.discovery_script = args.discovery_script.resolve()
    args.repo_root = args.repo_root.resolve()
    args.report_path = args.report_path.resolve()

    selection = _load_json(args.selection_manifest)
    items = list(selection.get("selected", ()))
    batch_dir = args.input_root / f"_batch_{args.run_id}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_manifest = {
        "batch_id": args.run_id,
        "source_selection_manifest": str(args.selection_manifest),
        "input_root": str(args.input_root),
        "output_policy": "per_problem_subdirectory",
        "visual_input_policy": "only_line_instances_and_point_coords",
        "selected_count": len(items),
        "started_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "workers": args.workers,
        "process_timeout": args.process_timeout,
        "solver_seed": args.solver_seed,
        "rules_path": str(args.rules),
        "selected": [
            {
                "problem_id": str(item["problem_id"]),
                "source_dir": str(args.input_root / str(item["problem_id"])),
                "dsl": str(args.input_root / str(item["problem_id"]) / "problem_dsl_from_json.txt"),
                "visual_json": str(
                    args.input_root
                    / str(item["problem_id"])
                    / "projected_visual_segments_for_newclid.json"
                ),
                "filtered_visual": str(
                    _filtered_visual_path(args.input_root / str(item["problem_id"]), args.run_id)
                ),
                "output_dir": str(args.input_root / str(item["problem_id"]) / args.run_id),
            }
            for item in items
        ],
    }
    _dump_json(batch_dir / "selection_manifest.json", batch_manifest)

    results: list[dict[str, Any]] = []
    status_path = batch_dir / "run_status.jsonl"
    if args.summarize_only:
        rows_by_problem = {
            str(row.get("problem_id")): row
            for row in _read_jsonl(status_path)
            if row.get("problem_id")
        }
        results = [
            rows_by_problem.get(str(item["problem_id"]))
            or _existing_row(item, args=args)
            for item in items
        ]
    else:
        status_path.write_text("", encoding="utf-8")
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {
                executor.submit(_run_one, item, args=args, batch_dir=batch_dir): item
                for item in items
            }
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                _append_jsonl(status_path, result, lock)
                print(json.dumps(result, ensure_ascii=False), flush=True)

    results = sorted(results, key=lambda row: row["problem_id"])
    candidates: list[dict[str, Any]] = []
    for row in results:
        if row["status"] == "complete":
            candidates.extend(_read_problem_candidates(row["problem_id"], Path(row["output_dir"])))
    (batch_dir / "candidate_details.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in candidates),
        encoding="utf-8",
    )

    complete = [row for row in results if row["status"] == "complete"]
    status_counts = Counter(row["status"] for row in results)
    summary = {
        **{key: value for key, value in batch_manifest.items() if key != "selected"},
        "finished_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "status_counts": dict(sorted(status_counts.items())),
        "problems_with_candidates": sum(int(row.get("candidate_count") or 0) > 0 for row in results),
        "candidate_count": sum(int(row.get("candidate_count") or 0) for row in results),
        "accepted_count": sum(int(row.get("accepted_count") or 0) for row in results),
        "rejected_count": sum(int(row.get("rejected_count") or 0) for row in results),
        "error_count": sum(int(row.get("error_count") or 0) for row in results),
        "length_formula_count": sum(int(row.get("length_formula_count") or 0) for row in complete),
        "global_line_split_count": sum(int(row.get("global_line_split_count") or 0) for row in complete),
        "angle_record_count": sum(int(row.get("angle_record_count") or 0) for row in complete),
        "global_angle_added_record_count": sum(
            int(row.get("global_angle_added_record_count") or 0) for row in complete
        ),
        "cross_formula_count": sum(int(row.get("cross_formula_count") or 0) for row in complete),
        "failure_clusters": _failure_clusters(results),
        "results": results,
    }
    _dump_json(batch_dir / "batch_summary.json", summary)
    _write_report(
        args=args,
        batch_dir=batch_dir,
        selection=selection,
        summary=summary,
        candidates=candidates,
    )
    print(
        json.dumps(
            {
                "status_counts": summary["status_counts"],
                "candidate_count": summary["candidate_count"],
                "accepted_count": summary["accepted_count"],
                "report_path": str(args.report_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
