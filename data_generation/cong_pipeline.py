from __future__ import annotations

import json
import re
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from newclid.data_generation.candidate_probe import (
    CandidateStatus,
    enumerate_cong_candidates,
    probe_cong_candidate,
)
from newclid.data_generation.state_fingerprint import proof_state_fingerprint
from newclid.data_generation.visual_hints import (
    VisualHints,
    augment_visual_hints_from_problem,
    canonicalize_visual_hints,
    load_visual_hints,
    validate_visual_hints,
)


DEFAULT_OUTPUT_ROOT = Path(r"D:\python_project\DSL\Gen_Newclid")


@dataclass(frozen=True)
class CongPipelineResult:
    run_dir: Path
    candidate_count: int
    duplicate_count: int
    proved_count: int
    unproved_count: int
    invalid_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "candidate_count": self.candidate_count,
            "duplicate_count": self.duplicate_count,
            "proved_count": self.proved_count,
            "unproved_count": self.unproved_count,
            "invalid_count": self.invalid_count,
        }


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _safe_run_name(text: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_.")
    return safe or "cong_probe"


def _prepare_run_dir(output_root: Path, dsl_path: Path, run_id: str | None) -> Path:
    fixed_root = DEFAULT_OUTPUT_ROOT.resolve()
    requested_root = output_root.resolve()
    if requested_root != fixed_root and fixed_root not in requested_root.parents:
        raise ValueError(
            f"output root must stay under {fixed_root}; got {requested_root}"
        )
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    name = _safe_run_name(run_id or f"{dsl_path.stem}_{timestamp}")
    run_dir = (requested_root / "runs" / name).resolve()
    if requested_root != run_dir and requested_root not in run_dir.parents:
        raise ValueError(f"unsafe run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _actual_point_coords(proof: Any) -> dict[str, tuple[float, float]]:
    from newclid.dependencies.symbols import Point

    coords: dict[str, tuple[float, float]] = {}
    for point in proof.dep_graph.symbols_graph.nodes_of_type(Point):
        num = getattr(point, "num", None)
        if num is None:
            continue
        coords[point.name] = (float(num.x), float(num.y))
    return coords


def _audit_visual_point_coords(proof: Any, hints: VisualHints) -> dict[str, Any]:
    """Audit visual inputs without changing the base-compatible metric build."""

    from newclid.dependencies.symbols import Point

    available_in_proof: list[str] = []
    missing_in_proof: list[str] = []
    for name in hints.point_coords:
        node = proof.dep_graph.symbols_graph.name2node.get(name)
        if not isinstance(node, Point):
            missing_in_proof.append(name)
            continue
        available_in_proof.append(name)
    return {
        "mode": "read_only_audit",
        "post_build_coordinate_override": False,
        "available_in_proof": sorted(available_in_proof),
        "missing_in_proof": sorted(missing_in_proof),
        "visible_segments_already_supplied_to_builder": True,
    }


def _build_solver(
    *,
    dsl_text: str,
    hints: VisualHints,
    rules_path: Path,
    run_dir: Path,
    seed: int,
    metric_max_attempts: int,
    metric_enabled: bool = True,
):
    from newclid.api import GeometricSolverBuilder
    from newclid.formulations.problem import ProblemJGEX

    problem = ProblemJGEX.from_text(f"{run_dir.name}\n{dsl_text}")
    if problem.goals:
        raise ValueError("gen cong pipeline requires construction-only DSL without goals")
    hints = canonicalize_visual_hints(
        hints,
        problem.points(),
        keep_unknown=False,
    )
    hints = augment_visual_hints_from_problem(hints, problem)
    builder = (
        GeometricSolverBuilder(seed=seed)
        .load_problem(problem)
        .load_rules_from_file(rules_path)
        .with_problem_precompiler(enabled=True)
        .with_problem_path(run_dir / "solver")
        .with_visual_segments(
            enabled=True,
            segments=hints.segments,
            point_coords=hints.point_coords,
        )
        .with_metric_coordinate_solver(
            enabled=metric_enabled,
            debug=True,
            max_attempts=metric_max_attempts,
            delay_numeric_constants=False,
            soft_build=True,
            joint_optimize_all_constraints=True,
            use_prior_as_init_only=True,
            crowd_weight=0.05,
            structural_weight=1.0,
            metric_weight=0.5,
            angle_weight=0.25,
            success_total_loss_tol=0.1,
            trig_lowering=True,
            continuation_build=True,
            continuation_metric_scale=0.35,
            continuation_angle_scale=0.1,
            carrier_parameterization=True,
        )
        .with_metric_candidate_validation(enabled=True)
        .with_trusted_coordinate_topology(enabled=True)
    )
    return problem, builder, builder.build(max_attempts=metric_max_attempts)


def run_cong_candidate_pipeline(
    *,
    dsl_path: Path,
    visual_hints_json: Path,
    rules_path: Path,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    run_id: str | None = None,
    seed: int = 998244353,
    timeout: int = 30,
    metric_max_attempts: int = 5,
    probe_config: dict[str, Any] | None = None,
) -> CongPipelineResult:
    """Run the first-stage cong-only discovery pipeline for one problem."""

    dsl_path = dsl_path.resolve()
    visual_hints_json = visual_hints_json.resolve()
    rules_path = rules_path.resolve()
    run_dir = _prepare_run_dir(output_root, dsl_path, run_id)
    inputs_dir = run_dir / "inputs"
    initial_dir = run_dir / "initial_state"
    round_dir = run_dir / "rounds" / "round_000"
    for path in (inputs_dir, initial_dir, round_dir, run_dir / "logs"):
        path.mkdir(parents=True, exist_ok=True)

    manifest_path = run_dir / "manifest.json"
    started = time.time()
    manifest: dict[str, Any] = {
        "status": "running",
        "stage": "cong_candidate_probe_without_writeback",
        "started_at": started,
        "dsl_path": str(dsl_path),
        "visual_hints_json": str(visual_hints_json),
        "rules_path": str(rules_path),
        "seed": seed,
        "timeout": timeout,
        "metric_max_attempts": metric_max_attempts,
    }
    _write_json(manifest_path, manifest)

    try:
        dsl_text = dsl_path.read_text(encoding="utf-8-sig").strip()
        raw_visual_json = visual_hints_json.read_text(encoding="utf-8-sig")
        (inputs_dir / "construction.dsl").write_text(dsl_text, encoding="utf-8")
        (inputs_dir / "visual_hints.raw.json").write_text(
            raw_visual_json, encoding="utf-8"
        )
        hints = load_visual_hints(visual_hints_json)

        from newclid.formulations.problem import ProblemJGEX

        parsed_problem = ProblemJGEX.from_text(f"input\n{dsl_text}")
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
        if not validation.valid:
            raise ValueError(f"invalid visual hints: {validation.to_dict()}")

        problem, builder, solver = _build_solver(
            dsl_text=dsl_text,
            hints=hints,
            rules_path=rules_path,
            run_dir=run_dir,
            seed=seed,
            metric_max_attempts=metric_max_attempts,
            metric_enabled=True,
        )
        coordinate_application = _audit_visual_point_coords(solver.proof, hints)
        _write_json(
            initial_dir / "visual_coordinate_application.json",
            coordinate_application,
        )
        if coordinate_application["missing_in_proof"]:
            raise ValueError(
                "YOLO points missing from ProofState: "
                f"{coordinate_application['missing_in_proof']}"
            )
        with (run_dir / "logs" / "solver_stdout.txt").open(
            "w", encoding="utf-8"
        ) as stdout_handle, (run_dir / "logs" / "solver_stderr.txt").open(
            "w", encoding="utf-8"
        ) as stderr_handle, redirect_stdout(stdout_handle), redirect_stderr(stderr_handle):
            solver.run(timeout=timeout)
        proof = solver.proof
        initial_fingerprint = proof_state_fingerprint(proof)
        _write_json(
            initial_dir / "state_fingerprint.json",
            initial_fingerprint.to_dict(),
        )
        _write_json(initial_dir / "actual_point_coords.json", _actual_point_coords(proof))
        _write_json(initial_dir / "ddar_run_infos.json", solver.run_infos)
        _write_json(
            initial_dir / "precompile_report.json",
            _jsonable(builder.last_precompile_report),
        )

        candidates = enumerate_cong_candidates(proof.dep_graph)
        _write_json(round_dir / "candidate_cache.json", candidates)
        result_path = round_dir / "probe_results.jsonl"
        result_path.write_text("", encoding="utf-8")
        results = []
        for candidate in candidates:
            result = probe_cong_candidate(
                proof,
                candidate,
                config=probe_config,
                require_numerical_check=True,
            )
            results.append(result)
            with result_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True)
                    + "\n"
                )

        counts = {
            status: sum(result.status == status for result in results)
            for status in CandidateStatus
        }
        final_fingerprint = proof_state_fingerprint(proof)
        if final_fingerprint.digest != initial_fingerprint.digest:
            raise RuntimeError(
                "cong candidate round mutated frozen S_i: "
                f"before={initial_fingerprint.digest} "
                f"after={final_fingerprint.digest}"
            )
        _write_json(
            round_dir / "state_fingerprint.json",
            {
                "before": initial_fingerprint.digest,
                "after": final_fingerprint.digest,
                "unchanged": True,
            },
        )
        summary = CongPipelineResult(
            run_dir=run_dir,
            candidate_count=len(results),
            duplicate_count=counts[CandidateStatus.DUPLICATE],
            proved_count=counts[CandidateStatus.PROVED],
            unproved_count=counts[CandidateStatus.UNPROVED],
            invalid_count=counts[CandidateStatus.INVALID],
        )
        _write_json(round_dir / "summary.json", summary.to_dict())
        manifest.update(
            {
                "status": "complete",
                "finished_at": time.time(),
                "elapsed_seconds": time.time() - started,
                "result": summary.to_dict(),
            }
        )
        _write_json(manifest_path, manifest)
        return summary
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
