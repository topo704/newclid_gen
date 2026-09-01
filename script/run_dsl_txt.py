from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NEWCLID_ROOT = ROOT / "newclid"
DEFAULT_RULES = NEWCLID_ROOT / "default_configs" / "unabridged_rules.txt"


def configure_import_path() -> None:
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def configure_numeric_env() -> None:
    os.environ.setdefault("GENESISGEO_ENABLE_NUMERIC_SOLVER", "1")
    os.environ.setdefault("GENESISGEO_NUMERIC_DEBUG", "1")
    os.environ.setdefault("GENESISGEO_NUMERIC_MAX_NEIGHBOR_HOPS", "2")
    os.environ.setdefault("GENESISGEO_NUMERIC_USE_SYMPY", "1")
    os.environ.setdefault("GENESISGEO_NUMERIC_WRITEBACK", "0")
    os.environ.setdefault("GENESISGEO_NUMERIC_SYMBOLIC_FEEDBACK", "1")


def make_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): make_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def safe_goal_checks(proof: Any) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for goal in proof.goals:
        row = {"goal": goal.to_str(), "ok": False, "error": None}
        try:
            row["ok"] = bool(goal.check())
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        checks.append(row)
    return checks


def run_numeric_goals(proof: Any, problem_text: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    from newclid.numeric_solver import NumericGoalSolver

    numeric_solver = NumericGoalSolver(
        proof_state=proof,
        problem=problem_text,
        goals=proof.goals,
        config=config,
    )
    rows: list[dict[str, Any]] = []
    for goal in proof.goals:
        if goal.predicate.NAME not in {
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
        }:
            continue
        try:
            result = numeric_solver.solve_goal(goal)
            rows.append(result.debug)
        except Exception as exc:
            rows.append(
                {
                    "goal": goal.to_str(),
                    "goal_type": goal.predicate.NAME,
                    "solved": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return rows


def _extract_numeric_debug(interactive_result: dict[str, Any]) -> dict[str, Any] | None:
    raw_debug = interactive_result.get("raw_debug")
    if isinstance(raw_debug, dict):
        compute_check = raw_debug.get("compute_check") or interactive_result.get("compute_check")
        if isinstance(compute_check, dict):
            compute_debug = compute_check.get("compute_debug")
            if isinstance(compute_debug, dict):
                return compute_debug
        compute_debug = raw_debug.get("compute_debug")
        if isinstance(compute_debug, dict):
            return compute_debug
        if raw_debug.get("goal_type") or raw_debug.get("goal"):
            return raw_debug
    compute_check = interactive_result.get("compute_check")
    if isinstance(compute_check, dict):
        compute_debug = compute_check.get("compute_debug")
        if isinstance(compute_debug, dict):
            return compute_debug
    return None


def run_interactive_goals(
    *,
    solver: Any,
    problem_text: str,
    timeout: int,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from newclid.interactive.session import InteractiveSolverSession

    session = InteractiveSolverSession(
        proof=solver.proof,
        rules=solver.rules,
        config=config,
        problem=problem_text,
    )
    goals = list(solver.proof.goals)
    interactive_results: list[dict[str, Any]] = []
    numeric_results: list[dict[str, Any]] = []
    for goal in goals:
        result = session.run_goal(goal.to_str(), mode="auto", timeout=timeout)
        interactive_results.append(result)
        numeric_debug = _extract_numeric_debug(result)
        if numeric_debug is not None:
            numeric_results.append(numeric_debug)
    solver.proof.goals = goals
    return interactive_results, numeric_results


def run_symbolic_feedback_closure(
    *,
    solver: Any,
    problem_text: str,
    timeout: int,
    config: dict[str, Any],
    max_rounds: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from newclid.agent.ddarn import DDARN

    rounds: list[dict[str, Any]] = []
    numeric_results: list[dict[str, Any]] = []
    for round_idx in range(1, max_rounds + 1):
        before = len(solver.proof.dep_graph.hyper_graph)
        numeric_results = run_numeric_goals(solver.proof, problem_text, config)
        after_numeric = len(solver.proof.dep_graph.hyper_graph)
        inserted = after_numeric - before

        ddar_infos = None
        after_ddar = after_numeric
        if inserted > 0:
            ddar_infos = DDARN().run(
                proof=solver.proof,
                rules=solver.rules,
                timeout=timeout,
            )
            after_ddar = len(solver.proof.dep_graph.hyper_graph)

        rounds.append(
            {
                "round": round_idx,
                "inserted_facts": inserted,
                "graph_size_before": before,
                "graph_size_after_numeric": after_numeric,
                "graph_size_after_ddar": after_ddar,
                "ddar_run_infos": ddar_infos,
            }
        )
        if inserted <= 0:
            break
    return rounds, numeric_results


def read_text_with_fallback(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gbk", "cp936", sys.getdefaultencoding(), "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_problems_from_txt(path: Path) -> dict[str, Any]:
    from newclid.formulations.problem import ProblemJGEX

    text = read_text_with_fallback(path)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"No DSL content found in {path}")

    if len(lines) == 1:
        name = path.stem
        problem = ProblemJGEX.from_text(f"{name}\n{lines[0]}")
        return {problem.name: problem}

    if len(lines) % 2 == 0:
        looks_like_pairs = all("?" in lines[i + 1] or "=" in lines[i + 1] for i in range(0, len(lines), 2))
        if looks_like_pairs:
            problems = {}
            for i in range(0, len(lines), 2):
                problem = ProblemJGEX.from_text(f"{lines[i]}\n{lines[i + 1]}")
                problems[problem.name] = problem
            return problems

    name = path.stem
    normalized = " ".join(lines)
    problem = ProblemJGEX.from_text(f"{name}\n{normalized}")
    return {problem.name: problem}


def solve_one(
    *,
    problem: Any,
    timeout: int,
    seed: int,
    result_root: Path,
    rules_path: Path,
    prior_json: Path | None,
    precompile_problem: bool,
    metric_config: dict[str, Any],
) -> dict[str, Any]:
    from newclid.api import GeometricSolverBuilder
    from newclid.configs import load_solver_config

    started = time.time()
    output_dir = result_root / problem.name
    output_dir.mkdir(parents=True, exist_ok=True)
    row: dict[str, Any] = {
        "name": problem.name,
        "dsl": str(problem),
        "compiled_dsl": None,
        "precompile_report": None,
        "output_dir": str(output_dir),
        "built": False,
        "symbolic_success": False,
        "final_success": False,
        "goals": [],
        "goal_checks": [],
        "symbolic_goal_checks": [],
        "numeric_results": [],
        "algebraic_feedback_rounds": [],
        "run_infos": {},
        "metric_debug_report": None,
        "error": None,
        "runtime": None,
    }
    solver = None
    builder = None
    try:
        builder = (
            GeometricSolverBuilder(seed=seed)
            .load_problem(problem)
            .load_rules_from_file(rules_path)
            .with_problem_path(output_dir)
            .with_problem_precompiler(enabled=precompile_problem)
            .with_metric_coordinate_solver(
                enabled=True,
                debug=metric_config["debug"],
                max_attempts=metric_config["max_attempts"],
                prior_json=str(prior_json) if prior_json else None,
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
        solver = builder.build(max_attempts=metric_config["max_attempts"])
        if builder.last_compiled_problem is not None:
            row["compiled_dsl"] = str(builder.last_compiled_problem)
        if builder.last_precompile_report is not None:
            row["precompile_report"] = {
                "assumption_promotions": list(
                    builder.last_precompile_report.assumption_promotions
                ),
                "full_shape_lowerings": list(
                    builder.last_precompile_report.full_shape_lowerings
                ),
                "skeleton_ncoll_lowerings": list(
                    builder.last_precompile_report.skeleton_ncoll_lowerings
                ),
                "skeleton_cycle_diagnostics": list(
                    getattr(
                        builder.last_precompile_report,
                        "skeleton_cycle_diagnostics",
                        (),
                    )
                ),
                "metric_predicate_lowerings": list(
                    builder.last_precompile_report.metric_predicate_lowerings
                ),
                "metric_predicate_unresolved": list(
                    builder.last_precompile_report.metric_predicate_unresolved
                ),
                "single_vertex_angle_expansions": list(
                    builder.last_precompile_report.single_vertex_angle_expansions
                ),
                "single_vertex_angle_unresolved": list(
                    builder.last_precompile_report.single_vertex_angle_unresolved
                ),
                "reordered": builder.last_precompile_report.reordered,
            }
        row["built"] = True
        row["goals"] = [goal.to_str() for goal in solver.proof.goals]
        row["metric_debug_report"] = getattr(solver.proof, "metric_debug_report", None)

        config = load_solver_config()
        try:
            interactive_results, numeric_results = run_interactive_goals(
                solver=solver,
                problem_text=str(problem),
                timeout=timeout,
                config=config,
            )
            row["interactive_results"] = make_jsonable(interactive_results)
            row["numeric_results"] = make_jsonable(numeric_results)
            row["symbolic_success"] = bool(interactive_results) and all(
                result.get("status") == "solved" for result in interactive_results
            )
        except Exception as exc:
            row["symbolic_error"] = f"{type(exc).__name__}: {exc}"
        row["run_infos"] = make_jsonable(solver.run_infos)
        row["symbolic_goal_checks"] = safe_goal_checks(solver.proof)

        row["goal_checks"] = safe_goal_checks(solver.proof)
        row["final_success"] = bool(row["goal_checks"]) and all(
            check.get("ok") for check in row["goal_checks"]
        )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        row["runtime"] = time.time() - started
        (output_dir / "problem_dsl.txt").write_text(
            f"{row['name']}\n{row['dsl']}\n",
            encoding="utf-8",
        )
        if solver is not None:
            try:
                solver.write_all_outputs(output_dir)
            except Exception as exc:
                row["artifact_error"] = f"{type(exc).__name__}: {exc}"
        (output_dir / "result.json").write_text(
            json.dumps(make_jsonable(row), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return row


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Newclid on DSL txt input and reproduce the current metric + symbolic feedback setup.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path, help="Input txt file. Supports either a raw DSL line or standard name/DSL pairs.")
    parser.add_argument("--output", type=Path, default=None, help="Summary json output path.")
    parser.add_argument("--result-root", type=Path, default=None, help="Per-problem artifact root directory.")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES, help="Rules file.")
    parser.add_argument("--metric-prior-json", type=Path, default=None, help="Normalized point prior json.")
    parser.add_argument("--timeout", type=int, default=30, help="Per-problem timeout in seconds.")
    parser.add_argument("--seed", type=int, default=998244353, help="Random seed.")
    parser.add_argument("--precompile-problem", action=argparse.BooleanOptionalAction, default=False, help="Enable problem precompiler.")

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
    configure_import_path()
    configure_numeric_env()

    problems = load_problems_from_txt(args.input)
    result_root = args.result_root or (args.input.parent / f"{args.input.stem}_outputs")
    output = args.output or (result_root.parent / f"{args.input.stem}_results.json")
    result_root.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    metric_config = {
        "enabled": True,
        "debug": args.metric_debug,
        "max_attempts": args.metric_max_attempts,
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

    results = [
        solve_one(
            problem=problem,
            timeout=args.timeout,
            seed=args.seed,
            result_root=result_root,
            rules_path=args.rules,
            prior_json=args.metric_prior_json,
            precompile_problem=args.precompile_problem,
            metric_config=metric_config,
        )
        for problem in problems.values()
    ]

    built = sum(1 for row in results if row.get("built"))
    solved = sum(1 for row in results if row.get("final_success"))

    payload = {
        "input": str(args.input),
        "rules": str(args.rules),
        "environment": {
            "GENESISGEO_ENABLE_NUMERIC_SOLVER": os.environ.get("GENESISGEO_ENABLE_NUMERIC_SOLVER"),
            "GENESISGEO_NUMERIC_DEBUG": os.environ.get("GENESISGEO_NUMERIC_DEBUG"),
            "GENESISGEO_NUMERIC_MAX_NEIGHBOR_HOPS": os.environ.get("GENESISGEO_NUMERIC_MAX_NEIGHBOR_HOPS"),
            "GENESISGEO_NUMERIC_USE_SYMPY": os.environ.get("GENESISGEO_NUMERIC_USE_SYMPY"),
            "GENESISGEO_NUMERIC_WRITEBACK": os.environ.get("GENESISGEO_NUMERIC_WRITEBACK"),
            "GENESISGEO_NUMERIC_SYMBOLIC_FEEDBACK": os.environ.get("GENESISGEO_NUMERIC_SYMBOLIC_FEEDBACK"),
        },
        "metric_coordinate_solver": metric_config,
        "problem_precompiler": {"enabled": args.precompile_problem},
        "results": make_jsonable(results),
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {output}")
    print(f"built={built}/{len(results)} solved={solved}/{len(results)}")


if __name__ == "__main__":
    main()
