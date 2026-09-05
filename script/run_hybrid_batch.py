from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_PYTHON = Path(r"D:\Anaconda_envs\envs\llm\python.exe")
DEFAULT_RULES = REPO_ROOT / "newclid" / "default_configs" / "unabridged_rules.txt"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_problem_selection(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".txt":
        entries: list[dict[str, str]] = []
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            # A final-DSL selection uses the requested ``dataset\\problem``
            # format, for example ``GeoQA+\\380``.  Preserve the old plain
            # problem-name format for the original GeoAux batch workflow.
            parts = [part for part in line.replace("/", "\\").split("\\") if part]
            if len(parts) >= 2:
                entries.append({"family": parts[0], "problem": parts[-1]})
            else:
                entries.append({"family": "normal", "problem": line})
        return entries
    payload = _read_json(path)
    entries = payload.get("problems", payload) if isinstance(payload, dict) else payload
    return entries if isinstance(entries, list) else []


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _display(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("display") or value.get("text") or value)
    return str(value)


def _numeric_problem_key(path: Path) -> tuple[int, str]:
    name = path.name
    if name.isdigit():
        return int(name), name
    try:
        return int(name.rsplit("_", 1)[1]), name
    except (ValueError, IndexError):
        return 10**9, name


def _family_for_problem(problem_dir: Path, input_root: Path) -> str:
    """Return the logical dataset/family for nested and flat input layouts."""
    try:
        relative_parts = problem_dir.relative_to(input_root).parts
    except ValueError:
        relative_parts = ()
    # final_dsl_0829 is laid out as <dataset>/<normal-or-addaux>/<problem>.
    # Its output/report identifier must be <dataset>\\<problem>, rather than
    # conflating the intermediate normal/addaux category with the dataset.
    if len(relative_parts) >= 3:
        return relative_parts[0]
    if problem_dir.parent == input_root:
        return "normal"
    return problem_dir.parent.name


def _has_visual_source(problem_dir: Path) -> bool:
    """Return whether the problem has a supported visual-input JSON file."""
    return any(
        (problem_dir / filename).is_file()
        for filename in ("projected_visual_segments_for_newclid.json", "result.json")
    )


def _problem_dirs(input_root: Path) -> list[Path]:
    # final_dsl_0829 layout: <dataset>/<normal-or-addaux>/<problem>/
    # final_problem.dsl + projected_visual_segments_for_newclid.json.
    # This must be checked first because it is nested one level deeper than
    # the historic GeoAux and GeoQA aggregate layouts below.
    final_dsl_dirs = [
        path.parent
        for path in input_root.rglob("final_problem.dsl")
        if (path.parent / "projected_visual_segments_for_newclid.json").is_file()
    ]
    if final_dsl_dirs:
        return sorted(
            final_dsl_dirs,
            key=lambda path: (_family_for_problem(path, input_root), _numeric_problem_key(path)),
        )

    dirs: list[Path] = []
    for family in ("addaux", "normal"):
        family_root = input_root / family
        if not family_root.is_dir():
            continue
        dirs.extend(
            path
            for path in family_root.iterdir()
            if path.is_dir()
            and path.name.startswith("geoaux_")
            and (path / "problem_dsl_from_json.txt").is_file()
            and _has_visual_source(path)
        )
    if dirs:
        return sorted(dirs, key=lambda path: (_numeric_problem_key(path), path.parent.name))

    # Also support datasets whose question folders are directly under input_root,
    # such as cmmath_normal_1065/s_00005.
    dirs.extend(
        path
        for path in input_root.iterdir()
        if path.is_dir()
        and path.name.startswith("s_")
        and (path / "problem_dsl_from_json.txt").is_file()
        and _has_visual_source(path)
    )
    if dirs:
        return sorted(dirs, key=lambda path: (_numeric_problem_key(path), path.parent.name))

    # Also support flat GeoQA aggregate layouts, where each folder is named
    # directly by its question id, such as total_dsl/1801 or geoqa_10002.
    dirs.extend(
        path
        for path in input_root.iterdir()
        if path.is_dir()
        and (path.name.isdigit() or path.name.startswith("geoqa_"))
        and (path / "problem_dsl_from_json.txt").is_file()
        and _has_visual_source(path)
    )
    return sorted(dirs, key=lambda path: (_numeric_problem_key(path), path.parent.name))


def _filtered_visual(problem_dir: Path, run_id: str) -> Path:
    projected_visual = problem_dir / "projected_visual_segments_for_newclid.json"
    target = problem_dir / "_hybrid_inputs" / run_id / "visual_hints.filtered.json"
    if projected_visual.is_file():
        payload = _read_json(projected_visual)
        filtered = {
            "line_instances": payload.get("line_instances", []),
            "point_coords": payload.get("point_coords", {}),
        }
        if "yolo_audit_correction" in payload:
            filtered["yolo_audit_correction"] = payload["yolo_audit_correction"]
        if "correction" in payload:
            filtered["correction"] = payload["correction"]
    else:
        result = _read_json(problem_dir / "result.json")
        filtered = {
            "line_instances": result.get("line_instances", []),
            "point_coords": result.get("point_positions", {}),
        }
    _write_json(target, filtered)
    return target


def _kill_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return

    # ``start_new_session=True`` below makes the child PID the process-group
    # ID.  Resolve the PGID anyway so cleanup remains correct if the child
    # implementation changes, and treat an already-exited child as a normal
    # timeout race rather than turning the batch item into a failure.
    try:
        pgid = os.getpgid(process.pid)
    except ProcessLookupError:
        return

    # Never send a group signal to the batch runner's own process group.  This
    # is a fail-safe for a malformed Popen configuration.
    if pgid == os.getpgrp():
        process.terminate()
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return

    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    if not path.is_file():
        return {}
    try:
        value = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _is_formal_complete_run(run_dir: Path, manifest: dict[str, Any]) -> tuple[bool, str | None]:
    """Whether a run is eligible for the formal A/B dataset.

    A normal manifest can be written even when a disposable B-set exploration
    failed.  Those runs are useful diagnostics, but they are deliberately not
    accepted into the strict batch dataset.  ``--no-allow-partial-ddar`` also
    guarantees that any materialized DDAR state which did not reach a fixed
    point terminates before a final dataset is written.
    """

    if manifest.get("status") != "complete":
        return False, f"manifest_status={manifest.get('status')!r}"
    if manifest.get("quality_status") != "complete":
        return False, f"quality_status={manifest.get('quality_status')!r}"
    if not (run_dir / "final_dataset.json").is_file():
        return False, "final_dataset.json_missing"
    return True, None


def _run_phase(run_dir: Path) -> str:
    path = run_dir / "run_phase.json"
    if not path.is_file():
        return "generation"
    try:
        payload = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return "generation"
    return str(payload.get("phase") or "generation")


def _run_one(problem_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    problem = problem_dir.name
    family = _family_for_problem(problem_dir, args.input_root)
    skip_key = (family, problem)
    if skip_key in getattr(args, "skip_problems", set()):
        previous_dir = (
            problem_dir / args.resume_from_run_id
            if args.resume_from_run_id
            else problem_dir / args.run_id
        )
        previous_manifest = _manifest(previous_dir)
        previous_result = previous_manifest.get("result") or {}
        return {
            "family": family,
            "problem": problem,
            "status": "skipped_timeout",
            "reused_existing": True,
            "elapsed_seconds": 0.0,
            "generation_elapsed_seconds": 0.0,
            "render_elapsed_seconds": 0.0,
            "output_dir": str(previous_dir),
            "candidate_count": previous_result.get("compute_candidate_count_new"),
            "prove_sample_count": previous_result.get("prove_sample_count"),
            "transition_count": previous_result.get("transition_count"),
            "stop_reason": "skipped_previous_timeout",
            "manifest_status": previous_manifest.get("status"),
            "error": None,
        }
    if args.resume_from_run_id:
        previous_dir = problem_dir / args.resume_from_run_id
        previous_manifest = _manifest(previous_dir)
        reusable, rejection_reason = _is_formal_complete_run(previous_dir, previous_manifest)
        if reusable:
            previous_result = previous_manifest.get("result") or {}
            return {
                "family": family,
                "problem": problem,
                "status": "complete",
                "reused_existing": True,
                "elapsed_seconds": 0.0,
                "generation_elapsed_seconds": 0.0,
                "render_elapsed_seconds": 0.0,
                "output_dir": str(previous_dir),
                "candidate_count": previous_result.get("compute_candidate_count_new"),
                "prove_sample_count": previous_result.get("prove_sample_count"),
                "transition_count": previous_result.get("transition_count"),
                "stop_reason": previous_result.get("stop_reason"),
                "manifest_status": "complete",
                "error": None,
            }
    run_dir = problem_dir / args.run_id
    log_dir = problem_dir / "_hybrid_batch_logs" / args.run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / "stdout.txt"
    stderr_path = log_dir / "stderr.txt"
    started = time.time()
    visual_path = _filtered_visual(problem_dir, args.run_id)
    command = [
        str(args.python_executable),
        str(args.hybrid_script),
        "--dsl", str(
            problem_dir / "final_problem.dsl"
            if (problem_dir / "final_problem.dsl").is_file()
            else problem_dir / "problem_dsl_from_json.txt"
        ),
        "--visual-hints-json", str(visual_path),
        "--rules", str(args.rules),
        "--output-root", str(problem_dir),
        "--run-id", args.run_id,
        "--seed", str(args.seed),
        "--initial-timeout", str(args.initial_timeout),
        "--round-timeout", str(args.round_timeout),
        "--metric-max-attempts", str(args.metric_max_attempts),
        "--max-depth", str(args.max_depth),
        "--max-nodes", str(args.max_nodes),
        "--max-children-per-node", str(args.max_children_per_node),
        "--closure-mode", args.closure_mode,
        "--closure-max-rounds", str(args.closure_max_rounds),
        "--ddar-recovery-max-rounds", str(args.ddar_recovery_max_rounds),
        "--no-allow-partial-ddar",
        "--python-executable", str(args.python_executable),
    ]
    command.append("--render" if args.render else "--no-render")
    if args.base_replay:
        command.extend(("--validate-compute-with-base", "--replay-timeout", str(args.replay_timeout)))
    else:
        command.append("--no-validate-compute-with-base")
    if args.skip_prove_probing:
        command.append("--no-prove-probing")
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        popen_kwargs = {
            "cwd": str(REPO_ROOT),
            "stdout": stdout,
            "stderr": stderr,
            "text": True,
            "creationflags": (
                subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            ),
        }
        if os.name != "nt":
            # Put each generation subprocess and all of its descendants in a
            # private session/process group so timeout cleanup cannot affect
            # the batch runner or sibling problems.
            popen_kwargs["start_new_session"] = True
        process = subprocess.Popen(command, **popen_kwargs)
        timed_out = False
        timeout_phase: str | None = None
        generation_elapsed = 0.0
        render_elapsed = 0.0
        last_tick = time.monotonic()
        while process.poll() is None:
            time.sleep(0.5)
            now = time.monotonic()
            delta = now - last_tick
            last_tick = now
            phase = _run_phase(run_dir)
            if phase == "rendering":
                render_elapsed += delta
            else:
                generation_elapsed += delta
            timeout_limit = (
                args.render_timeout if phase == "rendering" else args.process_timeout
            )
            elapsed_for_phase = render_elapsed if phase == "rendering" else generation_elapsed
            if elapsed_for_phase >= timeout_limit:
                timed_out = True
                timeout_phase = phase
                _kill_tree(process)
                process.wait()
                break
        else:
            now = time.monotonic()
            delta = now - last_tick
            if _run_phase(run_dir) == "rendering":
                render_elapsed += delta
            else:
                generation_elapsed += delta

    manifest = _manifest(run_dir)
    result = manifest.get("result") or {}
    formal_complete, rejection_reason = _is_formal_complete_run(run_dir, manifest)
    status = (
        "timeout"
        if timed_out
        else "complete"
        if formal_complete
        else "rejected_quality"
        if manifest.get("status") == "complete"
        else "failed"
    )
    return {
        "family": family,
        "problem": problem,
        "status": status,
        "reused_existing": False,
        "elapsed_seconds": round(time.time() - started, 3),
        "generation_elapsed_seconds": round(generation_elapsed, 3),
        "render_elapsed_seconds": round(render_elapsed, 3),
        "output_dir": str(run_dir),
        "candidate_count": result.get("compute_candidate_count_new", result.get("candidate_count")),
        "prove_sample_count": result.get("prove_sample_count"),
        "transition_count": result.get("transition_count"),
        "stop_reason": result.get("stop_reason"),
        "timeout_phase": timeout_phase,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "manifest_status": manifest.get("status"),
        "quality_status": manifest.get("quality_status"),
        "error": manifest.get("error") or rejection_reason,
    }


def _read_samples(run_dir: Path) -> tuple[list[dict[str, Any]], str]:
    path = run_dir / "final_dataset.json"
    if not path.is_file():
        return [], "none"
    try:
        payload = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return [], "none"
    samples = [item for item in payload.get("samples", []) if isinstance(item, dict)]
    return samples, "final"


def _chain(sample: dict[str, Any]) -> str:
    if sample.get("type") == "prove":
        teaching_chain = sample.get("teaching_proof_chain_display")
        if isinstance(teaching_chain, str) and teaching_chain.strip():
            return teaching_chain
    chain = sample.get("chain_display")
    if isinstance(chain, str) and chain.strip():
        return chain
    items = sample.get("chain")
    if isinstance(items, list):
        return " -> ".join(str(item) for item in items)
    return ""


def _natural_problem_key(problem: str) -> tuple[tuple[int, int | str], ...]:
    """Natural ascending key for IDs such as 380, s_01606, and 270_4_1."""

    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", problem)
        if part
    )


def _result_sort_key(item: dict[str, Any]) -> tuple[str, tuple[tuple[int, int | str], ...]]:
    return str(item["family"]), _natural_problem_key(str(item["problem"]))


def _render_report(results: list[dict[str, Any]], input_root: Path, run_id: str) -> str:
    rows: list[dict[str, Any]] = []
    category_counts: Counter[str] = Counter()
    depth_counts: Counter[int] = Counter()
    for result in sorted(results, key=_result_sort_key):
        if result.get("status") != "complete":
            continue
        samples, source = _read_samples(Path(result["output_dir"]))
        for index, sample in enumerate(samples, 1):
            a_goal = _display(sample.get("a_goal"))
            b_goals = sample.get("b_goals") or sample.get("b_goal") or []
            if not isinstance(b_goals, list):
                b_goals = [b_goals]
            b_text = "; ".join(_display(value) for value in b_goals) or "-"
            chain = _chain(sample) or "-"
            depth = sample.get("chain_depth", sample.get("thought_depth", "-"))
            sample_type = str(sample.get("type") or "")
            has_prove = "prove " in chain.lower() or sample_type == "prove"
            has_compute = any(token in chain.lower() for token in ("compute ", "lcompute ", "scompute ", "angle3_compute "))
            category = "prove+compute" if has_prove and has_compute else "prove-only" if has_prove else "compute-only" if has_compute else "other"
            category_counts[category] += 1
            try:
                depth_counts[int(depth)] += 1
            except (TypeError, ValueError):
                pass
            rows.append({
                "family": result["family"], "problem": result["problem"], "index": index,
                "status": result["status"], "source": source, "a": a_goal, "b": b_text,
                "depth": depth, "chain": chain,
            })
    lines = [
        f"# Hybrid A/B Dataset Summary ({run_id})", "",
        f"生成时间：`{datetime.now().isoformat(timespec='seconds')}`", "",
        f"输入根目录：`{input_root}`", "",
        "## 批次统计", "",
        "| 状态 | 题目数 |", "| --- | ---: |",
    ]
    for status, count in sorted(Counter(item["status"] for item in results).items()):
        lines.append(f"| {status} | {count} |")
    lines += [
        "", f"总 A/B 样本数：`{len(rows)}`", "",
        "| 数据集类型 | 数量 |", "| --- | ---: |",
    ]
    for category in ("compute-only", "prove-only", "prove+compute", "other"):
        lines.append(f"| {category} | {category_counts[category]} |")
    lines += ["", "| 思维链深度 | 数量 |", "| ---: | ---: |"]
    lines.extend(f"| {depth} | {count} |" for depth, count in sorted(depth_counts.items()))
    lines += ["", "## 按题号排列的 A/B 候选", "", "说明：仅汇总 `manifest.status=complete`、`quality_status=complete` 且存在 `final_dataset.json` 的正式数据。", ""]
    current: tuple[str, str] | None = None
    for row in rows:
        key = (row["family"], row["problem"])
        if key != current:
            lines += [f"### {row['family']}\\{row['problem']}", "", "| 序号 | 状态 | 来源 | A 候选 | B 候选 | 深度 | 思维链 |", "| ---: | --- | --- | --- | --- | ---: | --- |"]
            current = key
        values = [str(row[field]).replace("|", "\\|").replace("\n", " ") for field in ("index", "status", "source", "a", "b", "depth", "chain")]
        lines.append("| " + " | ".join(values) + " |")
    if not rows:
        lines += ["暂无已落盘的 A/B 候选。", ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid generation for all GeoAux problems and write an A/B report.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument(
        "--problems-file",
        type=Path,
        default=None,
        help="Optional JSON list or one-problem-per-line TXT; entries run in file order.",
    )
    parser.add_argument(
        "--problems-start-line",
        type=int,
        default=None,
        help="Optional one-based inclusive start line within --problems-file.",
    )
    parser.add_argument(
        "--problems-end-line",
        type=int,
        default=None,
        help="Optional one-based inclusive end line within --problems-file.",
    )
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--max-problems",
        type=int,
        default=None,
        help="Run only the first N selected problems; intended for smoke tests.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Write progress files but suppress per-problem console progress.",
    )
    parser.add_argument("--resume-from-run-id", default=None)
    parser.add_argument(
        "--skip-problems-file",
        type=Path,
        default=None,
        help="JSON list of {family, problem} entries to skip without rerunning",
    )
    parser.add_argument("--process-timeout", type=int, default=3600)
    parser.add_argument(
        "--render-timeout",
        type=int,
        default=900,
        help="Maximum total rendering time per problem; rendering is discarded on timeout.",
    )
    parser.add_argument("--initial-timeout", type=int, default=900)
    parser.add_argument("--round-timeout", type=int, default=600)
    parser.add_argument(
        "--ddar-recovery-max-rounds",
        type=int,
        default=1,
        help="Extra DDAR saturation attempts after a timed-out DDAR pass.",
    )
    parser.add_argument("--replay-timeout", type=int, default=1800)
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render materialized visual states; enabled by default for backward compatibility.",
    )
    parser.add_argument(
        "--base-replay",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Validate compute candidates with the base solver; disabled by default.",
    )
    parser.add_argument("--metric-max-attempts", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--max-nodes", type=int, default=256)
    parser.add_argument("--max-children-per-node", type=int, default=8)
    parser.add_argument("--closure-mode", default="multi_round")
    parser.add_argument("--closure-max-rounds", type=int, default=24)
    parser.add_argument(
        "--skip-prove-probing",
        action="store_true",
        help=(
            "Skip the broad structural-candidate probe phase. Compute A/B "
            "candidates are still generated; useful for bounded compute-only reruns."
        ),
    )
    parser.add_argument("--seed", type=int, default=998244353)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--hybrid-script", type=Path, default=SCRIPT_DIR / "run_hybrid_generation.py")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    args = parser.parse_args()
    args.skip_problems: set[tuple[str, str]] = set()
    if args.skip_problems_file is not None and args.skip_problems_file.is_file():
        payload = _read_json(args.skip_problems_file)
        entries = payload.get("problems", payload) if isinstance(payload, dict) else payload
        for entry in entries if isinstance(entries, list) else ():
            if not isinstance(entry, dict):
                continue
            family = str(entry.get("family") or "").strip()
            problem = str(entry.get("problem") or "").strip()
            if family and problem:
                args.skip_problems.add((family, problem))
    problems = _problem_dirs(args.input_root)
    if args.problems_file is not None:
        entries = _read_problem_selection(args.problems_file)
        if args.problems_start_line is not None or args.problems_end_line is not None:
            start_line = max(1, int(args.problems_start_line or 1))
            end_line = int(args.problems_end_line or len(entries))
            if end_line < start_line:
                parser.error("--problems-end-line must be >= --problems-start-line")
            entries = entries[start_line - 1 : end_line]
        by_key = {
            (_family_for_problem(path, args.input_root), path.name): path
            for path in problems
        }
        scheduled: list[Path] = []
        seen: set[tuple[str, str]] = set()
        for entry in entries if isinstance(entries, list) else ():
            if not isinstance(entry, dict):
                continue
            key = (str(entry.get("family") or "").strip(), str(entry.get("problem") or "").strip())
            path = by_key.get(key)
            if path is not None and key not in seen:
                scheduled.append(path)
                seen.add(key)
        problems = scheduled
    if args.max_problems is not None:
        problems = problems[: max(0, args.max_problems)]
    batch_dir = args.input_root / f"_batch_{args.run_id}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    _write_json(batch_dir / "selection.json", [{"family": _family_for_problem(p, args.input_root), "problem": p.name} for p in problems])
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(_run_one, path, args): path for path in problems}
        for completed, future in enumerate(as_completed(futures), 1):
            path = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"family": _family_for_problem(path, args.input_root), "problem": path.name, "status": "failed", "elapsed_seconds": 0, "output_dir": str(path / args.run_id), "error": f"{type(exc).__name__}: {exc}"}
            results.append(result)
            _write_json(batch_dir / "progress.json", {"completed": completed, "total": len(problems), "results": sorted(results, key=_result_sort_key)})
            if not args.quiet:
                print(json.dumps({"completed": completed, "total": len(problems), "family": result["family"], "problem": result["problem"], "status": result["status"], "elapsed_seconds": result.get("elapsed_seconds")}, ensure_ascii=False), flush=True)
    results.sort(key=_result_sort_key)
    _write_json(batch_dir / "batch_result.json", results)
    args.doc.parent.mkdir(parents=True, exist_ok=True)
    args.doc.write_text(_render_report(results, args.input_root, args.run_id), encoding="utf-8")
    print(json.dumps({"total": len(results), "status_counts": dict(Counter(item["status"] for item in results)), "report": str(args.doc), "batch_dir": str(batch_dir)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
