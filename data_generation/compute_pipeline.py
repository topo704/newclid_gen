"""First-stage compute candidate replay pipeline.

Formula discovery plugs into this module later.  This first slice deliberately
accepts structured candidates so the base replay contract can be verified first.
"""

from __future__ import annotations

import json
import re
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from newclid.configs import default_configs_path
from newclid.data_generation.compute_closure import discover_compute_closure_candidates
from newclid.data_generation.compute_intervention import discover_compute_candidates
from newclid.data_generation.compute_replay import (
    DEFAULT_BASE_ROOT,
    DEFAULT_BASE_SCRIPT,
    DEFAULT_GEOAUX_DSL3_ADDAUX_ROOT,
    DEFAULT_GEOAUX_DSL3_ROOT,
    DEFAULT_GEOAUX4_DEVELOP_ROOT,
    DEFAULT_GEOAUX5_DEVELOP_ROOT,
    DEFAULT_GEOAUX_ROOT,
    DEFAULT_TEST_ROOT,
    validate_compute_candidate,
)
from newclid.data_generation.compute_state import (
    ComputeDiscoveryState,
    build_compute_discovery_state,
)
from newclid.data_generation.compute_types import (
    ComputeCandidate,
    ComputeGenerationResult,
    split_problem_dsl,
)
from newclid.data_generation.cong_pipeline import _build_solver
from newclid.data_generation.visual_hints import load_visual_hints


DEFAULT_COMPUTE_OUTPUT_ROOT = DEFAULT_TEST_ROOT / "compute"
DEFAULT_COMPUTE_DISCOVERY_ROOT = DEFAULT_TEST_ROOT / "compute_discovery"
DEFAULT_COMPUTE_RULES_PATH = default_configs_path() / "unabridged_rules.txt"


def _safe_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.")
    return safe or "compute_replay"


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _filtered_visual_payload(
    path: Path,
    *,
    apply_corrections: bool = False,
) -> dict[str, Any]:
    if apply_corrections:
        hints = load_visual_hints(path, apply_corrections=True)
        return {
            "line_instances": [list(segment) for segment in hints.segments],
            "point_coords": {
                name: list(coords) for name, coords in hints.point_coords.items()
            },
        }
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"visual hints JSON must be an object: {path}")
    filtered: dict[str, Any] = {
        "line_instances": payload.get("line_instances", []),
        "point_coords": payload.get("point_coords", {}),
    }
    # Preserve release-level correction metadata for the rendering boundary.
    # It is still ignored by ``load_visual_hints`` unless the caller explicitly
    # opts into ``apply_corrections=True``.
    for key in ("yolo_audit_correction", "correction"):
        if key in payload:
            filtered[key] = payload[key]
    return filtered


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def _md_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>")


def _candidate_chain_report(candidates: list[ComputeCandidate]) -> str:
    lines = [
        "# Compute Candidate Chains",
        "",
        "| # | role | thought_depth | action_depth | A | B | route | chain | witness |",
        "|---:|---|---:|---:|---|---|---|---|---|",
    ]
    for index, candidate in enumerate(candidates, 1):
        debug = candidate.discovery_debug or {}
        plan = debug.get("state_tree_plan") if isinstance(debug, dict) else {}
        if not isinstance(plan, dict):
            plan = {}
        role = debug.get("candidate_role") or plan.get("candidate_role") or ""
        b_goals = ", ".join(goal.display for goal in candidate.b_goals)
        chain = plan.get("expanded_display") or plan.get("display") or ""
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    _md_cell(role),
                    _md_cell(plan.get("thought_depth", "")),
                    _md_cell(plan.get("action_depth", "")),
                    _md_cell(candidate.a_goal.display),
                    _md_cell(b_goals),
                    _md_cell(candidate.route),
                    _md_cell(chain),
                    _md_cell(", ".join(candidate.witness_formula_ids)),
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def _prepare_run_dir(output_root: Path, run_id: str | None) -> Path:
    root = output_root.resolve()
    allowed_roots = (
        DEFAULT_TEST_ROOT.resolve(),
        DEFAULT_GEOAUX_ROOT.resolve(),
        DEFAULT_GEOAUX_DSL3_ADDAUX_ROOT.resolve(),
        DEFAULT_GEOAUX_DSL3_ROOT.resolve(),
        DEFAULT_GEOAUX4_DEVELOP_ROOT.resolve(),
        DEFAULT_GEOAUX5_DEVELOP_ROOT.resolve(),
    )
    if not any(root == allowed or allowed in root.parents for allowed in allowed_roots):
        roots = ", ".join(str(allowed) for allowed in allowed_roots)
        raise ValueError(f"compute outputs must stay under one of [{roots}]; got {root}")
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    run_dir = (root / _safe_name(run_id or f"compute_replay_{timestamp}")).resolve()
    if root != run_dir and root not in run_dir.parents:
        raise ValueError(f"unsafe compute run directory: {run_dir}")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"compute run directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def load_compute_candidates(path: Path) -> tuple[list[ComputeCandidate], list[dict[str, Any]]]:
    candidates: list[ComputeCandidate] = []
    errors: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                raise ValueError("candidate JSONL row must be an object")
            candidate = ComputeCandidate.from_dict(payload, base_dir=path.parent)
            if candidate.candidate_id in seen_ids:
                raise ValueError(f"duplicate candidate_id: {candidate.candidate_id}")
            seen_ids.add(candidate.candidate_id)
            candidates.append(candidate)
        except Exception as exc:
            errors.append(
                {
                    "line_no": line_no,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "raw_line": raw_line,
                }
            )
    return candidates, errors


def run_compute_candidate_pipeline(
    *,
    candidates_jsonl: Path,
    output_root: Path = DEFAULT_COMPUTE_OUTPUT_ROOT,
    run_id: str | None = None,
    base_root: Path = DEFAULT_BASE_ROOT,
    base_script: Path = DEFAULT_BASE_SCRIPT,
    rules_path: Path | None = None,
    python_executable: Path | str = Path(sys.executable),
    seed: int = 998244353,
    replay_timeout: int = 30,
    max_candidates: int | None = None,
    include_transcript: bool = True,
    run_ablations: bool = True,
) -> ComputeGenerationResult:
    """Validate externally supplied compute candidates against fresh base states."""

    candidates_jsonl = candidates_jsonl.resolve()
    if not candidates_jsonl.is_file():
        raise FileNotFoundError(f"candidate JSONL not found: {candidates_jsonl}")
    rules_path = (rules_path or DEFAULT_COMPUTE_RULES_PATH).resolve()
    run_dir = _prepare_run_dir(output_root, run_id)
    candidates, load_errors = load_compute_candidates(candidates_jsonl)
    if max_candidates is not None:
        candidates = candidates[: max(0, max_candidates)]

    manifest_path = run_dir / "manifest.json"
    manifest = {
        "status": "running",
        "stage": "base_compute_replay_contract",
        "started_at": time.time(),
        "candidates_jsonl": str(candidates_jsonl),
        "base_root": str(base_root.resolve()),
        "base_script": str(base_script.resolve()),
        "rules_path": str(rules_path),
        "python_executable": str(python_executable),
        "seed": seed,
        "replay_timeout": replay_timeout,
        "include_transcript": include_transcript,
        "run_ablations": run_ablations,
    }
    _json_dump(manifest_path, manifest)
    _json_dump(run_dir / "input_errors.json", load_errors)
    accepted_path = run_dir / "accepted_samples.jsonl"
    rejected_path = run_dir / "rejected_candidates.jsonl"
    errors_path = run_dir / "errors.jsonl"
    for path in (accepted_path, rejected_path, errors_path):
        path.write_text("", encoding="utf-8")

    accepted_count = 0
    rejected_count = 0
    runtime_errors = 0
    for index, candidate in enumerate(candidates, 1):
        candidate_dir = run_dir / "candidates" / f"{index:05d}_{_safe_name(candidate.candidate_id)}"
        _json_dump(candidate_dir / "candidate.json", candidate.to_dict())
        try:
            replay = validate_compute_candidate(
                candidate,
                output_dir=candidate_dir / "replays",
                base_root=base_root,
                base_script=base_script,
                rules_path=rules_path,
                python_executable=python_executable,
                seed=seed,
                timeout=replay_timeout,
                include_transcript=include_transcript,
                run_ablations=run_ablations,
            )
            replay_payload = replay.to_dict()
            _json_dump(candidate_dir / "replay_result.json", replay_payload)
            sample = {
                "schema_version": 1,
                "candidate": candidate.to_dict(),
                "replay": replay_payload,
            }
            if replay.accepted:
                accepted_count += 1
                _append_jsonl(accepted_path, sample)
            else:
                rejected_count += 1
                _append_jsonl(rejected_path, sample)
        except Exception as exc:
            runtime_errors += 1
            error_payload = {
                "candidate_id": candidate.candidate_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            _json_dump(candidate_dir / "error.json", error_payload)
            _append_jsonl(errors_path, error_payload)

    result = ComputeGenerationResult(
        run_dir=str(run_dir),
        candidate_count=len(candidates),
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        error_count=len(load_errors) + runtime_errors,
    )
    manifest.update(
        {
            "status": "complete",
            "finished_at": time.time(),
            "result": result.to_dict(),
        }
    )
    _json_dump(manifest_path, manifest)
    return result


def _strip_dsl_comments(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return " ".join(lines)


def discover_compute_from_proof_state(
    proof_state: Any,
    *,
    construction_dsl: str,
    visual_hints_json: str | None = None,
    source_problem: str | None = None,
    closure_mode: str = "multi_round",
    closure_max_rounds: int = 16,
) -> tuple[ComputeDiscoveryState, Any]:
    """Discover compute candidates from an already materialized structural state."""

    state = build_compute_discovery_state(proof_state)
    if closure_mode == "one_round":
        intervention = discover_compute_candidates(
            state,
            construction_dsl=construction_dsl,
            visual_hints_json=visual_hints_json,
            source_problem=source_problem,
        )
    elif closure_mode == "multi_round":
        intervention = discover_compute_closure_candidates(
            state,
            construction_dsl=construction_dsl,
            visual_hints_json=visual_hints_json,
            source_problem=source_problem,
            max_rounds=closure_max_rounds,
        )
    else:
        raise ValueError(f"unsupported closure_mode: {closure_mode}")
    return state, intervention


def run_compute_discovery_pipeline(
    *,
    dsl_path: Path,
    visual_hints_json: Path,
    output_root: Path = DEFAULT_COMPUTE_DISCOVERY_ROOT,
    run_id: str | None = None,
    rules_path: Path | None = None,
    base_root: Path = DEFAULT_BASE_ROOT,
    base_script: Path = DEFAULT_BASE_SCRIPT,
    python_executable: Path | str = Path(sys.executable),
    seed: int = 998244353,
    ddar_timeout: int = 30,
    replay_timeout: int = 30,
    metric_max_attempts: int = 3,
    validate_with_base: bool = True,
    max_candidates: int | None = None,
    closure_mode: str = "multi_round",
    closure_max_rounds: int = 16,
) -> ComputeGenerationResult:
    """Discover compute candidates forward from S0 and optionally replay them."""

    dsl_path = dsl_path.resolve()
    visual_hints_json = visual_hints_json.resolve()
    rules_path = (rules_path or DEFAULT_COMPUTE_RULES_PATH).resolve()
    run_dir = _prepare_run_dir(output_root, run_id)
    inputs_dir = run_dir / "inputs"
    initial_dir = run_dir / "initial_state"
    discovery_dir = run_dir / "discovery"
    logs_dir = run_dir / "logs"
    for directory in (inputs_dir, initial_dir, discovery_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    raw_dsl = dsl_path.read_text(encoding="utf-8-sig")
    construction_dsl, original_goal = split_problem_dsl(_strip_dsl_comments(raw_dsl))
    (inputs_dir / "construction.dsl").write_text(construction_dsl, encoding="utf-8")
    filtered_visual_hints_json = inputs_dir / "visual_hints.json"
    filtered_visual_payload = _filtered_visual_payload(visual_hints_json)
    _json_dump(filtered_visual_hints_json, filtered_visual_payload)
    hints = load_visual_hints(filtered_visual_hints_json)
    visual_line_instance_count = (
        len(filtered_visual_payload["line_instances"])
        if isinstance(filtered_visual_payload["line_instances"], list)
        else None
    )
    visual_point_coord_count = (
        len(filtered_visual_payload["point_coords"])
        if isinstance(filtered_visual_payload["point_coords"], dict)
        else None
    )
    manifest = {
        "status": "running",
        "stage": "compute_forward_discovery",
        "started_at": time.time(),
        "dsl_path": str(dsl_path),
        "visual_hints_json": str(filtered_visual_hints_json),
        "source_visual_hints_json": str(visual_hints_json),
        "visual_input_policy": "only_line_instances_and_point_coords",
        "visual_line_instance_count": visual_line_instance_count,
        "visual_point_coord_count": visual_point_coord_count,
        "rules_path": str(rules_path),
        "original_goal": original_goal,
        "validate_with_base": validate_with_base,
        "closure_mode": closure_mode,
        "closure_max_rounds": closure_max_rounds,
    }
    _json_dump(run_dir / "manifest.json", manifest)

    try:
        _problem, _builder, solver = _build_solver(
            dsl_text=construction_dsl,
            hints=hints,
            rules_path=rules_path,
            run_dir=run_dir,
            seed=seed,
            metric_max_attempts=metric_max_attempts,
            metric_enabled=True,
        )
        with (logs_dir / "solver_stdout.txt").open(
            "w", encoding="utf-8"
        ) as stdout_handle, (logs_dir / "solver_stderr.txt").open(
            "w", encoding="utf-8"
        ) as stderr_handle, redirect_stdout(stdout_handle), redirect_stderr(stderr_handle):
            solver.run(timeout=ddar_timeout)

        state, intervention = discover_compute_from_proof_state(
            solver.proof,
            construction_dsl=construction_dsl,
            visual_hints_json=str(filtered_visual_hints_json),
            source_problem=str(dsl_path),
            closure_mode=closure_mode,
            closure_max_rounds=closure_max_rounds,
        )
        _json_dump(initial_dir / "discovery_state.json", state.to_dict())
        _json_dump(discovery_dir / "intervention.json", intervention.to_dict())
        candidates = list(intervention.candidates)
        if max_candidates is not None:
            candidates = candidates[: max(0, max_candidates)]
        candidates_path = discovery_dir / "candidates.jsonl"
        candidates_path.write_text(
            "".join(
                json.dumps(candidate.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
                for candidate in candidates
            ),
            encoding="utf-8",
        )
        (discovery_dir / "candidate_chains.md").write_text(
            _candidate_chain_report(candidates),
            encoding="utf-8",
        )

        accepted = 0
        rejected = 0
        errors = 0
        if validate_with_base:
            for index, candidate in enumerate(candidates, 1):
                candidate_dir = run_dir / "replay" / f"{index:05d}_{_safe_name(candidate.candidate_id)}"
                try:
                    replay = validate_compute_candidate(
                        candidate,
                        output_dir=candidate_dir,
                        base_root=base_root,
                        base_script=base_script,
                        rules_path=rules_path,
                        python_executable=python_executable,
                        seed=seed,
                        timeout=replay_timeout,
                        include_transcript=True,
                        run_ablations=True,
                    )
                    _json_dump(candidate_dir / "replay_result.json", replay.to_dict())
                    if replay.accepted:
                        accepted += 1
                    else:
                        rejected += 1
                except Exception as exc:
                    errors += 1
                    _json_dump(
                        candidate_dir / "error.json",
                        {"error_type": type(exc).__name__, "error": str(exc)},
                    )

        result = ComputeGenerationResult(
            run_dir=str(run_dir),
            candidate_count=len(candidates),
            accepted_count=accepted,
            rejected_count=rejected,
            error_count=errors,
        )
        manifest.update(
            {
                "status": "complete",
                "finished_at": time.time(),
                "result": result.to_dict(),
            }
        )
        _json_dump(run_dir / "manifest.json", manifest)
        return result
    except Exception as exc:
        manifest.update(
            {
                "status": "failed",
                "finished_at": time.time(),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        _json_dump(run_dir / "manifest.json", manifest)
        raise
