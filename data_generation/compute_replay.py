"""Replay compute candidates in an isolated base_newclid subprocess."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from newclid.data_generation.compute_types import (
    BaseReplayResult,
    ComputeCandidate,
    ComputeReplayResult,
    ReplayRound,
)


DEFAULT_BASE_ROOT = Path(r"D:\python_project\DSL\newclid_pr_clean2")
DEFAULT_BASE_SCRIPT = DEFAULT_BASE_ROOT / "script" / "run_interactive_dsl_txt.py"
DEFAULT_TEST_ROOT = Path(r"D:\python_project\DSL\Gen_Newclid\tests")
DEFAULT_GEOAUX_ROOT = DEFAULT_TEST_ROOT.parent / "Geoaux"
DEFAULT_GEOAUX_DSL3_ADDAUX_ROOT = Path(r"D:\python_project\DSL\geoaux_dsl_3\addaux")
DEFAULT_GEOAUX_DSL3_ROOT = Path(r"D:\python_project\DSL\geoaux_dsl_3")
DEFAULT_GEOAUX4_DEVELOP_ROOT = Path(r"D:\python_project\DSL\geoaux_4\develop_final_complete")
DEFAULT_GEOAUX5_DEVELOP_ROOT = Path(r"D:\python_project\DSL\geoaux_5\develop_final_complete")
GENESIS_NEWCLID_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPAT_LAUNCHER = GENESIS_NEWCLID_ROOT / "script" / "run_base_interactive_compat.py"


def _require_test_output(path: Path) -> Path:
    resolved = path.resolve()
    allowed_roots = (
        DEFAULT_TEST_ROOT.resolve(),
        DEFAULT_GEOAUX_ROOT.resolve(),
        DEFAULT_GEOAUX_DSL3_ADDAUX_ROOT.resolve(),
        DEFAULT_GEOAUX_DSL3_ROOT.resolve(),
        DEFAULT_GEOAUX4_DEVELOP_ROOT.resolve(),
        DEFAULT_GEOAUX5_DEVELOP_ROOT.resolve(),
    )
    if not any(resolved == root or root in resolved.parents for root in allowed_roots):
        roots = ", ".join(str(root) for root in allowed_roots)
        raise ValueError(f"replay output must stay under one of [{roots}]; got {resolved}")
    return resolved


def _clean_subprocess_env() -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GENESISGEO_") and key.upper() != "PYTHONPATH"
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
        if isinstance(payload, dict):
            records.append(payload)
    return records


def _read_feedback_by_round(path: Path) -> dict[int, str]:
    if not path.is_file():
        return {}
    chunks: dict[int, list[str]] = {}
    current_round: int | None = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r"^\[Round\s+(\d+)\]", line)
        if match:
            current_round = int(match.group(1))
            chunks[current_round] = [line]
        elif current_round is not None:
            chunks[current_round].append(line)
    return {
        round_id: "\n".join(lines).rstrip()
        for round_id, lines in chunks.items()
    }


def _round_from_record(record: dict[str, Any], feedback: str | None) -> ReplayRound:
    debug = record.get("numeric_debug")
    if not isinstance(debug, dict):
        debug = record.get("raw_debug")
    if not isinstance(debug, dict):
        debug = {}
    strict_validation = debug.get("strict_validation")
    strict_reason = debug.get("strict_validation_reason")
    method = debug.get("method")
    reference_only = debug.get("reference_only") is True
    strict_success = (
        record.get("status") == "solved"
        and strict_validation is not False
        and method != "coordinate_rationalized"
        and strict_reason != "coordinate_model_only"
        and not reference_only
    )
    answer = debug.get("answer", debug.get("compute_result"))
    inserted_predicate = debug.get("inserted_predicate")
    return ReplayRound(
        round_id=int(record.get("round_id") or 0),
        goal=str(record.get("parsed_goal") or ""),
        status=str(record.get("status") or "unknown"),
        strict_success=strict_success,
        strict_validation=(
            bool(strict_validation) if isinstance(strict_validation, bool) else None
        ),
        strict_validation_reason=(str(strict_reason) if strict_reason else None),
        method=(str(method) if method else None),
        answer=answer,
        inserted_predicate=inserted_predicate,
        feedback=feedback,
        record=record,
    )


def run_base_interactive_sequence(
    *,
    name: str,
    construction_dsl: str,
    goals: Sequence[str],
    output_dir: Path,
    visual_hints_json: Path | None = None,
    rules_path: Path | None = None,
    base_root: Path = DEFAULT_BASE_ROOT,
    base_script: Path = DEFAULT_BASE_SCRIPT,
    compat_launcher: Path = DEFAULT_COMPAT_LAUNCHER,
    python_executable: Path | str = Path(sys.executable),
    seed: int = 998244353,
    timeout: int = 30,
    process_timeout: int | None = None,
) -> BaseReplayResult:
    """Run one fresh persistent-session replay and parse its structured outputs."""

    normalized_goals = tuple(" ".join(goal.strip().lstrip("?").split()) for goal in goals)
    if not normalized_goals or any(not goal for goal in normalized_goals):
        raise ValueError("base replay requires at least one non-empty goal")
    if "?" in construction_dsl:
        raise ValueError("construction_dsl must not contain a goal")

    output_dir = _require_test_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_root = base_root.resolve()
    base_script = base_script.resolve()
    compat_launcher = compat_launcher.resolve()
    rules_path = (rules_path or base_root / "default_configs" / "unabridged_rules.txt").resolve()
    if not base_script.is_file():
        raise FileNotFoundError(f"base interactive runner not found: {base_script}")
    if not compat_launcher.is_file():
        raise FileNotFoundError(f"base compatibility launcher not found: {compat_launcher}")
    if not rules_path.is_file():
        raise FileNotFoundError(f"base rules not found: {rules_path}")
    if visual_hints_json is not None:
        visual_hints_json = visual_hints_json.resolve()
        if not visual_hints_json.is_file():
            raise FileNotFoundError(f"visual hints JSON not found: {visual_hints_json}")

    input_path = output_dir / "interactive_input.txt"
    summary_path = output_dir / "summary.jsonl"
    llm_path = output_dir / "llm_feedback.txt"
    phase_log_path = output_dir / "phase_times.jsonl"
    result_root = output_dir / "runner_outputs"
    input_lines = [f"{construction_dsl.strip()} ? {normalized_goals[0]}"]
    input_lines.extend(f"? {goal}" for goal in normalized_goals[1:])
    input_path.write_text("\n".join(input_lines) + "\n", encoding="utf-8")

    command = [
        str(python_executable),
        "-B",
        str(compat_launcher),
        "--base-root",
        str(base_root),
        "--compat-root",
        str(GENESIS_NEWCLID_ROOT),
        "--base-runner",
        str(base_script),
        "--audit-out",
        str(output_dir / "base_import_audit.json"),
        "--",
        "--input",
        str(input_path),
        "--summary_out",
        str(summary_path),
        "--llm_out",
        str(llm_path),
        "--phase-log-out",
        str(phase_log_path),
        "--result-root",
        str(result_root),
        "--rules",
        str(rules_path),
        "--seed",
        str(seed),
        "--timeout",
        str(timeout),
        "--no-render-figures",
    ]
    if visual_hints_json is None:
        command.append("--no-use-visual-segments")
    else:
        command.extend(("--use-visual-segments", "--visual-segments-json", str(visual_hints_json)))

    stdout = ""
    stderr = ""
    returncode: int | None = None
    timed_out = False
    error: str | None = None
    effective_process_timeout = process_timeout or max(120, len(normalized_goals) * (timeout + 30))
    try:
        completed = subprocess.run(
            command,
            cwd=base_root,
            env=_clean_subprocess_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=effective_process_timeout,
            check=False,
        )
        stdout = completed.stdout
        stderr = completed.stderr
        returncode = completed.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = _coerce_timeout_stream(exc.stdout)
        stderr = _coerce_timeout_stream(exc.stderr)
        error = f"base replay exceeded {effective_process_timeout}s"
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"

    (output_dir / "runner_stdout.txt").write_text(stdout, encoding="utf-8")
    (output_dir / "runner_stderr.txt").write_text(stderr, encoding="utf-8")
    (output_dir / "command.json").write_text(
        json.dumps(command, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    feedback_by_round = _read_feedback_by_round(llm_path)
    records = [record for record in _read_jsonl(summary_path) if record.get("round_id") is not None]
    rounds = tuple(
        _round_from_record(
            record,
            feedback_by_round.get(int(record.get("round_id") or 0)),
        )
        for record in records
    )
    if error is None and returncode == 0 and len(rounds) != len(normalized_goals):
        error = f"expected {len(normalized_goals)} rounds, parsed {len(rounds)}"
    if error is None:
        round_errors = [str(record["error"]) for record in records if record.get("error")]
        if round_errors:
            error = "; ".join(round_errors)
    return BaseReplayResult(
        name=name,
        goals=normalized_goals,
        output_dir=str(output_dir),
        command=tuple(command),
        returncode=returncode,
        timed_out=timed_out,
        rounds=rounds,
        stdout=stdout,
        stderr=stderr,
        error=error,
    )


def validate_compute_candidate(
    candidate: ComputeCandidate,
    *,
    output_dir: Path,
    base_root: Path = DEFAULT_BASE_ROOT,
    base_script: Path = DEFAULT_BASE_SCRIPT,
    compat_launcher: Path = DEFAULT_COMPAT_LAUNCHER,
    rules_path: Path | None = None,
    python_executable: Path | str = Path(sys.executable),
    seed: int = 998244353,
    timeout: int = 30,
    include_transcript: bool = True,
    run_ablations: bool = True,
    prefix_goals: Sequence[str] = (),
) -> ComputeReplayResult:
    """Apply the A-fails, B-succeeds, B-enables-A acceptance contract."""

    output_dir = _require_test_output(output_dir)
    visual_path = Path(candidate.visual_hints_json) if candidate.visual_hints_json else None
    common: dict[str, Any] = {
        "construction_dsl": candidate.construction_dsl,
        "visual_hints_json": visual_path,
        "rules_path": rules_path,
        "base_root": base_root,
        "base_script": base_script,
        "compat_launcher": compat_launcher,
        "python_executable": python_executable,
        "seed": seed,
        "timeout": timeout,
    }
    a_goal = candidate.a_goal.display
    b_goals = tuple(goal.display for goal in candidate.b_goals)
    normalized_prefix = tuple(
        " ".join(str(goal).strip().lstrip("?").split()) for goal in prefix_goals
    )
    a_initial_raw = run_base_interactive_sequence(
        name="a_initial",
        goals=(*normalized_prefix, a_goal),
        output_dir=output_dir / "a_initial",
        **common,
    )
    b_then_a_raw = run_base_interactive_sequence(
        name="b_then_a",
        goals=(*normalized_prefix, *b_goals, a_goal),
        output_dir=output_dir / "b_then_a",
        **common,
    )

    transcript = None
    if include_transcript:
        transcript_raw = run_base_interactive_sequence(
            name="transcript",
            goals=(*normalized_prefix, a_goal, *b_goals, a_goal),
            output_dir=output_dir / "transcript",
            **common,
        )
        transcript = _without_prefix(transcript_raw, len(normalized_prefix))

    ablations: list[BaseReplayResult] = []
    if run_ablations and len(b_goals) > 1:
        for index in range(len(b_goals)):
            retained = b_goals[:index] + b_goals[index + 1 :]
            ablation_raw = run_base_interactive_sequence(
                    name=f"without_b_{index + 1:02d}",
                    goals=(*normalized_prefix, *retained, a_goal),
                    output_dir=output_dir / "ablations" / f"without_b_{index + 1:02d}",
                    **common,
                )
            ablations.append(
                _without_prefix(ablation_raw, len(normalized_prefix))
            )

    prefix_reasons = _prefix_replay_reasons(
        (a_initial_raw, b_then_a_raw),
        len(normalized_prefix),
    )
    a_initial = _without_prefix(a_initial_raw, len(normalized_prefix))
    b_then_a = _without_prefix(b_then_a_raw, len(normalized_prefix))
    reasons = _acceptance_reasons(a_initial, b_then_a, tuple(ablations), len(b_goals))
    reasons.extend(prefix_reasons)
    if transcript is not None:
        reasons.extend(_transcript_reasons(transcript, len(b_goals)))
    return ComputeReplayResult(
        candidate_id=candidate.candidate_id,
        accepted=not reasons,
        rejection_reasons=tuple(reasons),
        a_initial=a_initial,
        b_then_a=b_then_a,
        transcript=transcript,
        ablations=tuple(ablations),
    )


def _without_prefix(result: BaseReplayResult, prefix_count: int) -> BaseReplayResult:
    if prefix_count <= 0:
        return result
    return replace(
        result,
        goals=result.goals[prefix_count:],
        rounds=result.rounds[prefix_count:],
    )


def _prefix_replay_reasons(
    results: Sequence[BaseReplayResult],
    prefix_count: int,
) -> list[str]:
    if prefix_count <= 0:
        return []
    reasons: list[str] = []
    for replay_index, result in enumerate(results, 1):
        if not result.process_succeeded or len(result.rounds) < prefix_count:
            reasons.append(f"structural_prefix_{replay_index:02d}_replay_error")
            continue
        for goal_index, round_result in enumerate(result.rounds[:prefix_count], 1):
            if not round_result.strict_success:
                reasons.append(
                    f"structural_prefix_{replay_index:02d}_{goal_index:02d}_not_strictly_solved"
                )
    return reasons


def _acceptance_reasons(
    a_initial: BaseReplayResult,
    b_then_a: BaseReplayResult,
    ablations: tuple[BaseReplayResult, ...],
    b_count: int,
) -> list[str]:
    reasons: list[str] = []
    if b_count == 0:
        reasons.append("missing_b_goals")
    if not a_initial.process_succeeded:
        reasons.append("a_initial_replay_error")
    elif not a_initial.rounds or not _is_valid_symbolic_failure(a_initial.rounds[-1]):
        if a_initial.rounds and a_initial.rounds[-1].strict_success:
            reasons.append("a_initial_already_solved")
        else:
            reasons.append("a_initial_not_a_valid_symbolic_failure")

    if not b_then_a.process_succeeded:
        reasons.append("b_then_a_replay_error")
    elif len(b_then_a.rounds) != b_count + 1:
        reasons.append("b_then_a_round_count_mismatch")
    else:
        for index, round_result in enumerate(b_then_a.rounds[:-1], 1):
            if not round_result.strict_success:
                reasons.append(f"b_{index:02d}_not_strictly_solved")
        if not b_then_a.rounds[-1].strict_success:
            reasons.append("a_after_b_not_strictly_solved")

    for index, ablation in enumerate(ablations, 1):
        if not ablation.process_succeeded or not ablation.rounds:
            reasons.append(f"ablation_without_b_{index:02d}_error")
            continue
        if any(not round_result.strict_success for round_result in ablation.rounds[:-1]):
            reasons.append(f"ablation_without_b_{index:02d}_inconclusive")
            continue
        if ablation.rounds[-1].strict_success:
            reasons.append(f"b_{index:02d}_not_necessary")
    return reasons


def _is_valid_symbolic_failure(round_result: ReplayRound) -> bool:
    if round_result.status not in {"blocked", "failed"}:
        return False
    record_result = round_result.record.get("result")
    failure_code = (
        record_result.get("failure_code") if isinstance(record_result, dict) else None
    )
    return failure_code != "goal_parse_failed" and not round_result.record.get("error")


def _transcript_reasons(transcript: BaseReplayResult, b_count: int) -> list[str]:
    if not transcript.process_succeeded:
        return ["transcript_replay_error"]
    if len(transcript.rounds) != b_count + 2:
        return ["transcript_round_count_mismatch"]
    reasons: list[str] = []
    if transcript.rounds[0].status not in {"blocked", "failed"}:
        reasons.append("transcript_initial_a_not_failed")
    for index, round_result in enumerate(transcript.rounds[1:-1], 1):
        if not round_result.strict_success:
            reasons.append(f"transcript_b_{index:02d}_not_strictly_solved")
    if not transcript.rounds[-1].strict_success:
        reasons.append("transcript_final_a_not_strictly_solved")
    return reasons


def _coerce_timeout_stream(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value
