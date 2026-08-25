from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from newclid.formulations.clause import Clause
from newclid.formulations.problem import ProblemJGEX

SAFE_ROOT_CONSTRUCTIONS = {
    "free",
    "segment",
    "triangle",
    "parallelogram",
    "rectangle",
    "square",
    "isquare",
    "trapezoid",
    "r_trapezoid",
    "iso_trapezoid",
}

SAFE_LINE_CONSTRUCTIONS = {
    "on_line",
    "on_tline",
    "on_pline",
}


def display_path(path: Path | str | None) -> str:
    if path is None:
        return ""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


@dataclass
class InjectionReport:
    problem: str
    image_key: str | None
    detected_points: list[str]
    injected_points: list[str]
    missing_in_detection: list[str]
    extra_detected_points: list[str]
    line_instances: list[str]
    clause_decisions: list[dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inject normalized detected point coordinates into a derived DSL file."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "minidata_En_problem_text_En_newclid_21_40.txt",
        help="Original DSL problem file.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT / "GeoLaux" / "data" / "GeoLaux_minidata.json",
        help="Metadata JSON used to map problem ids to original image names.",
    )
    parser.add_argument(
        "--preprocess-root",
        type=Path,
        default=ROOT / "image_preprocess" / "result_21_40",
        help="Directory containing one preprocess result folder per image.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "minidata_En_problem_text_En_newclid_21_40_detected_coords.txt",
        help="Derived DSL file with injected coordinates.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "image_preprocess" / "result_21_40" / "dsl_injection_report.json",
        help="JSON report describing point conflicts and injected coordinates.",
    )
    parser.add_argument(
        "--normalized-coords",
        type=Path,
        default=ROOT / "image_preprocess" / "result_21_40" / "normalized_point_positions.json",
        help="Per-problem normalized coordinates.",
    )
    parser.add_argument(
        "--target-span",
        type=float,
        default=8.0,
        help="Normalize the larger coordinate span to this size.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=6,
        help="Decimal precision used in injected @x_y tokens.",
    )
    parser.add_argument(
        "--inject-dependent-points",
        action="store_true",
        help=(
            "Also inject detected coordinates into every dependent construction clause. "
            "By default, dependent injection is limited to safe line constructions."
        ),
    )
    parser.add_argument(
        "--solver-results-root",
        type=Path,
        default=None,
        help=(
            "Optional per-problem solver output root. When set, write visible segment "
            "files into each problem folder and copy preprocess artifacts to Image_pre."
        ),
    )
    parser.add_argument(
        "--copy-preprocess-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy preprocess outputs for each image into <problem>/Image_pre.",
    )
    parser.add_argument(
        "--run-missing-preprocess",
        action="store_true",
        help="Run preprocess_images.py for images whose preprocess result.json is missing.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=ROOT / "GeoLaux" / "data" / "mini_original_images",
        help="Original image directory used by --run-missing-preprocess.",
    )
    parser.add_argument(
        "--preprocess-script",
        type=Path,
        default=ROOT / "image_preprocess" / "preprocess_images.py",
        help="Preprocess script to invoke for --run-missing-preprocess.",
    )
    parser.add_argument(
        "--preprocess-python",
        type=Path,
        default=None,
        help="Python executable for --run-missing-preprocess. Defaults to the current Python.",
    )
    parser.add_argument(
        "--visible-segments-filename",
        default="visible_segments_for_newclid.json",
        help="Filename written under each problem folder for run_interactive_dsl_txt.py.",
    )
    parser.add_argument(
        "--visible-segments-text-filename",
        default="visible_segments.txt",
        help="Human-readable visible segment filename written under each problem folder.",
    )
    parser.add_argument(
        "--interactive-script",
        type=Path,
        default=ROOT / "newclid" / "script" / "run_interactive_dsl_txt.py",
        help="Interactive Newclid script used when writing command helper files.",
    )
    parser.add_argument(
        "--run-interactive",
        action="store_true",
        help="After writing visible segment files, rerun interactive Newclid with --visual-segments-json.",
    )
    parser.add_argument(
        "--interactive-python",
        type=Path,
        default=None,
        help="Python executable for --run-interactive. Defaults to the current Python.",
    )
    parser.add_argument(
        "--interactive-timeout",
        type=int,
        default=10,
        help="Timeout argument forwarded to run_interactive_dsl_txt.py when --run-interactive is used.",
    )
    parser.add_argument(
        "--only-existing-result-folders",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only materialize files for problems whose solver result folder already exists.",
    )
    return parser.parse_args()


def load_metadata(metadata_path: Path) -> dict[str, Any]:
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def load_preprocess_payload(preprocess_root: Path, image_key: str | None) -> dict[str, Any] | None:
    if not image_key:
        return None
    result_path = preprocess_root / image_key / "result.json"
    if not result_path.exists():
        return None
    return json.loads(result_path.read_text(encoding="utf-8"))


def preprocess_result_dir(preprocess_root: Path, image_key: str | None) -> Path | None:
    if not image_key:
        return None
    return preprocess_root / image_key


def normalize_line_instance(line: Any) -> str | None:
    if isinstance(line, str):
        text = "".join(normalize_identifier(ch) for ch in line if ch.isalpha())
        return text if len(text) >= 2 else None
    if isinstance(line, (list, tuple)) and len(line) == 2:
        first = normalize_identifier(str(line[0]))
        second = normalize_identifier(str(line[1]))
        if first and second:
            return f"{first}{second}"
    return None


def normalize_line_instances(line_instances: list[Any]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for line in line_instances:
        text = normalize_line_instance(line)
        if not text:
            continue
        key = "".join(sorted(text))
        if key in seen:
            continue
        seen.add(key)
        normalized.append(text)
    return normalized


def copy_preprocess_artifacts(source_dir: Path | None, target_dir: Path) -> bool:
    if source_dir is None or not source_dir.exists():
        return False
    if target_dir.exists():
        shutil.rmtree(target_dir)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(source_dir, target_dir, ignore=ignore)
    return True


def run_preprocess_for_image(
    *,
    image_key: str,
    image_root: Path,
    preprocess_root: Path,
    preprocess_script: Path,
    python_executable: Path | None,
) -> dict[str, Any]:
    image_path = None
    for suffix in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        candidate = image_root / f"{image_key}{suffix}"
        if candidate.exists():
            image_path = candidate
            break
    if image_path is None:
        return {
            "status": "missing_image",
            "image_key": image_key,
            "message": f"no image found for {image_key} under {image_root}",
        }

    executable = str(python_executable) if python_executable else sys.executable
    cmd = [
        executable,
        str(preprocess_script),
        "--input",
        str(image_path),
        "--result-dir",
        str(preprocess_root),
        "--save-intermediate",
    ]
    completed = subprocess.run(
        cmd,
        cwd=str(preprocess_script.parent),
        text=True,
        capture_output=True,
    )
    return {
        "status": "ok" if completed.returncode == 0 else "failed",
        "image_key": image_key,
        "command": cmd,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def materialize_visible_segments(
    *,
    problem: ProblemJGEX,
    image_key: str | None,
    preprocess_payload: dict[str, Any] | None,
    normalized_point_positions: dict[str, tuple[float, float]],
    preprocess_root: Path,
    solver_results_root: Path,
    visible_segments_filename: str,
    visible_segments_text_filename: str,
    copy_artifacts: bool,
    only_existing_result_folders: bool,
    interactive_script: Path,
) -> dict[str, Any]:
    problem_dir = solver_results_root / problem.name
    if only_existing_result_folders and not problem_dir.exists():
        return {
            "problem": problem.name,
            "image_key": image_key,
            "status": "skipped_missing_solver_folder",
            "problem_dir": str(problem_dir),
        }

    problem_dir.mkdir(parents=True, exist_ok=True)
    source_dir = preprocess_result_dir(preprocess_root, image_key)
    raw_line_instances = preprocess_payload.get("line_instances", []) if preprocess_payload else []
    visible_segments = normalize_line_instances(raw_line_instances)
    point_positions = preprocess_payload.get("point_positions", {}) if preprocess_payload else {}

    visible_payload = {
        "problem": problem.name,
        "image_key": image_key,
        "source_preprocess_result": display_path(source_dir / "result.json") if source_dir else None,
        "line_instances": visible_segments,
        "raw_line_instances": raw_line_instances,
        # run_interactive_dsl_txt.py reads point_coords as visual coordinate priors.
        # These include all detected points after normalization, not only points
        # that were safe to inject into the textual DSL clauses.
        "point_coords": {
            name: [coords[0], coords[1]]
            for name, coords in sorted(normalized_point_positions.items())
        },
        "point_positions": point_positions,
        "usage": {
            "script": "newclid/script/run_interactive_dsl_txt.py",
            "argument": "--visual-segments-json",
        },
    }
    visible_json = problem_dir / visible_segments_filename
    visible_json.write_text(json.dumps(visible_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    text_lines = [
        f"problem: {problem.name}",
        f"image_key: {image_key or ''}",
        f"visible_segment_count: {len(visible_segments)}",
        f"point_coord_count: {len(normalized_point_positions)}",
        "line_instances:",
    ]
    text_lines.extend(f"  {line}" for line in visible_segments)
    if normalized_point_positions:
        text_lines.append("point_coords:")
        text_lines.extend(
            f"  {name}: {coords[0]:.6g}, {coords[1]:.6g}"
            for name, coords in sorted(normalized_point_positions.items())
        )
    visible_text = problem_dir / visible_segments_text_filename
    visible_text.write_text("\n".join(text_lines) + "\n", encoding="utf-8")

    copied = False
    if copy_artifacts:
        copied = copy_preprocess_artifacts(source_dir, problem_dir / "Image_pre")

    command_path = problem_dir / "interactive_command_with_visible_segments.txt"
    problem_dsl = problem_dir / "problem_dsl.txt"
    summary_out = problem_dir / "interactive_visible_segments_summary.jsonl"
    llm_out = problem_dir / "interactive_visible_segments_llm.txt"
    result_root = problem_dir / "_interactive_visible_segments"
    command = [
        "python",
        display_path(interactive_script),
        "--input",
        display_path(problem_dsl),
        "--summary_out",
        display_path(summary_out),
        "--llm_out",
        display_path(llm_out),
        "--result-root",
        display_path(result_root),
        "--visual-segments-json",
        display_path(visible_json),
    ]
    command_path.write_text(" ".join(command) + "\n", encoding="utf-8")

    return {
        "problem": problem.name,
        "image_key": image_key,
        "status": "ok" if preprocess_payload else "missing_preprocess_payload",
        "problem_dir": str(problem_dir),
        "visible_segments_json": str(visible_json),
        "visible_segments_text": str(visible_text),
        "visible_segment_count": len(visible_segments),
        "point_coord_count": len(normalized_point_positions),
        "image_pre_copied": copied,
    }


def run_interactive_with_visible_segments(
    *,
    problem_dir: Path,
    visible_segments_json: Path,
    interactive_script: Path,
    python_executable: Path | None,
    timeout: int,
) -> dict[str, Any]:
    problem_dsl = problem_dir / "problem_dsl.txt"
    if not problem_dsl.exists():
        return {
            "status": "missing_problem_dsl",
            "problem_dir": str(problem_dir),
        }

    executable = str(python_executable) if python_executable else sys.executable
    summary_out = problem_dir / "interactive_visible_segments_summary.jsonl"
    llm_out = problem_dir / "interactive_visible_segments_llm.txt"
    result_root = problem_dir / "_interactive_visible_segments"
    cmd = [
        executable,
        str(interactive_script),
        "--input",
        str(problem_dsl),
        "--summary_out",
        str(summary_out),
        "--llm_out",
        str(llm_out),
        "--result-root",
        str(result_root),
        "--visual-segments-json",
        str(visible_segments_json),
        "--timeout",
        str(timeout),
    ]
    completed = subprocess.run(
        cmd,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    (problem_dir / "interactive_visible_segments_stdout.txt").write_text(
        completed.stdout,
        encoding="utf-8",
    )
    (problem_dir / "interactive_visible_segments_stderr.txt").write_text(
        completed.stderr,
        encoding="utf-8",
    )
    return {
        "status": "ok" if completed.returncode == 0 else "failed",
        "problem_dir": str(problem_dir),
        "command": cmd,
        "returncode": completed.returncode,
        "stdout_path": str(problem_dir / "interactive_visible_segments_stdout.txt"),
        "stderr_path": str(problem_dir / "interactive_visible_segments_stderr.txt"),
        "summary_out": str(summary_out),
        "llm_out": str(llm_out),
    }


def normalize_identifier(name: str) -> str:
    return name.strip().lower()


def normalize_point_positions(
    point_positions: dict[str, list[float] | tuple[float, float]],
    *,
    target_span: float,
) -> dict[str, tuple[float, float]]:
    if not point_positions:
        return {}

    xs = [float(pos[0]) for pos in point_positions.values()]
    ys = [float(pos[1]) for pos in point_positions.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    scale = max(max_x - min_x, max_y - min_y, 1.0)

    normalized: dict[str, tuple[float, float]] = {}
    for name, (x, y) in point_positions.items():
        key = normalize_identifier(name)
        nx = (float(x) - center_x) / scale * target_span
        ny = (center_y - float(y)) / scale * target_span
        normalized[key] = (nx, ny)
    return normalized


def fmt_number(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    if text in {"", "-0"}:
        return "0"
    return text


def inject_clause_points(
    clause: Clause,
    normalized: dict[str, tuple[float, float]],
    *,
    allow_injection: bool,
    decimals: int,
) -> Clause:
    if not clause.sentences:
        return clause
    if not allow_injection:
        return Clause(
            points=tuple(token.split("@")[0] for token in clause.points),
            sentences=clause.sentences,
        )
    updated_points: list[str] = []
    for token in clause.points:
        base = token.split("@")[0]
        if base in normalized:
            x, y = normalized[base]
            updated_points.append(f"{base}@{fmt_number(x, decimals)}_{fmt_number(y, decimals)}")
        else:
            updated_points.append(token)
    return Clause(points=tuple(updated_points), sentences=clause.sentences)


def dsl_points(problem: ProblemJGEX) -> set[str]:
    return {normalize_identifier(p.split("@")[0]) for p in problem.points()}


def injectable_dsl_points(
    problem: ProblemJGEX,
    *,
    inject_dependent_points: bool = False,
) -> set[str]:
    points: set[str] = set()
    for decision in analyze_clause_dependencies(
        problem,
        inject_dependent_points=inject_dependent_points,
    ):
        if decision["allow_injection"]:
            points.update(decision["outputs"])
    return points


def analyze_clause_dependencies(
    problem: ProblemJGEX,
    *,
    inject_dependent_points: bool = False,
) -> list[dict[str, Any]]:
    owner: dict[str, int] = {}
    known_points: set[str] = set()
    decisions: list[dict[str, Any]] = []

    for idx, clause in enumerate(problem.constructions):
        outputs = [normalize_identifier(p.split("@")[0]) for p in clause.points]
        output_set = set(outputs)
        referenced: set[str] = set()
        for sentence in clause.sentences:
            for token in sentence[1:]:
                name = normalize_identifier(token.split("@")[0])
                if name in output_set or name in known_points:
                    referenced.add(name)
        external_inputs = sorted(referenced - output_set)
        parent_clause_indices = sorted(
            {
                owner[name]
                for name in external_inputs
                if name in owner
            }
        )
        sentence_names = [sentence[0] for sentence in clause.sentences]
        is_root = not parent_clause_indices
        root_safe = bool(sentence_names) and all(
            name in SAFE_ROOT_CONSTRUCTIONS for name in sentence_names
        )
        line_safe = bool(sentence_names) and all(
            name in SAFE_LINE_CONSTRUCTIONS for name in sentence_names
        )
        if inject_dependent_points:
            allow_injection = True
            reason = "inject_all_clauses_flag"
        elif line_safe:
            allow_injection = True
            reason = "inject_line_construction_clause"
        else:
            allow_injection = is_root and root_safe
            reason = (
                "inject_root_clause"
                if allow_injection
                else "dependent_clause_rebuild"
                if not is_root
                else "root_clause_but_risky_constructor"
            )
        decisions.append(
            {
                "clause_index": idx,
                "clause": str(clause),
                "outputs": outputs,
                "sentence_names": sentence_names,
                "external_inputs": external_inputs,
                "parent_clause_indices": parent_clause_indices,
                "is_root": is_root,
                "allow_injection": allow_injection,
                "reason": reason,
            }
        )
        for name in outputs:
            owner.setdefault(name, idx)
            known_points.add(name)
    return decisions


def build_derived_problem(
    problem: ProblemJGEX,
    normalized: dict[str, tuple[float, float]],
    *,
    decimals: int,
    inject_dependent_points: bool = False,
) -> ProblemJGEX:
    clause_decisions = analyze_clause_dependencies(
        problem,
        inject_dependent_points=inject_dependent_points,
    )
    return ProblemJGEX(
        name=problem.name,
        constructions=tuple(
            inject_clause_points(
                clause,
                normalized,
                allow_injection=clause_decisions[idx]["allow_injection"],
                decimals=decimals,
            )
            for idx, clause in enumerate(problem.constructions)
        ),
        assumptions=problem.assumptions,
        goals=problem.goals,
    )


def main() -> None:
    args = parse_args()
    metadata = load_metadata(args.metadata)
    problems = ProblemJGEX.parse_txt_file(args.input)

    derived_lines: list[str] = []
    reports: list[dict[str, Any]] = []
    normalized_payload: dict[str, Any] = {}
    materialized: list[dict[str, Any]] = []
    preprocess_runs: list[dict[str, Any]] = []
    interactive_runs: list[dict[str, Any]] = []

    for problem in problems.values():
        image_key = metadata.get(problem.name, {}).get("original_image_name")
        preprocess_payload = load_preprocess_payload(args.preprocess_root, image_key)
        if preprocess_payload is None and args.run_missing_preprocess and image_key:
            preprocess_run = run_preprocess_for_image(
                image_key=image_key,
                image_root=args.image_root,
                preprocess_root=args.preprocess_root,
                preprocess_script=args.preprocess_script,
                python_executable=args.preprocess_python,
            )
            preprocess_runs.append(preprocess_run)
            if preprocess_run.get("status") == "ok":
                preprocess_payload = load_preprocess_payload(args.preprocess_root, image_key)
        point_positions = (
            preprocess_payload.get("point_positions", {}) if preprocess_payload else {}
        )
        line_instances = (
            preprocess_payload.get("line_instances", []) if preprocess_payload else []
        )
        normalized_line_instances = normalize_line_instances(line_instances)
        normalized = normalize_point_positions(
            point_positions, target_span=args.target_span
        )
        normalized_payload[problem.name] = {
            "image_key": image_key,
            "normalized_point_positions": {
                name: [coords[0], coords[1]] for name, coords in normalized.items()
            },
            "line_instances": normalized_line_instances,
        }

        problem_dsl_points = dsl_points(problem)
        clause_decisions = analyze_clause_dependencies(
            problem,
            inject_dependent_points=args.inject_dependent_points,
        )
        injectable_points = injectable_dsl_points(
            problem,
            inject_dependent_points=args.inject_dependent_points,
        )
        detected_points = set(normalized.keys())
        injected_points = sorted(injectable_points & detected_points)
        missing_in_detection = sorted(problem_dsl_points - detected_points)
        extra_detected_points = sorted(detected_points - problem_dsl_points)

        derived_problem = build_derived_problem(
            problem,
            normalized,
            decimals=args.decimals,
            inject_dependent_points=args.inject_dependent_points,
        )
        derived_lines.append(problem.name)
        derived_lines.append(str(derived_problem))

        reports.append(
            InjectionReport(
                problem=problem.name,
                image_key=image_key,
                detected_points=sorted(detected_points),
                injected_points=injected_points,
                missing_in_detection=missing_in_detection,
                extra_detected_points=extra_detected_points,
                line_instances=normalized_line_instances,
                clause_decisions=clause_decisions,
            ).__dict__
        )

        if args.solver_results_root is not None:
            materialized_record = materialize_visible_segments(
                problem=problem,
                image_key=image_key,
                preprocess_payload=preprocess_payload,
                normalized_point_positions=normalized,
                preprocess_root=args.preprocess_root,
                solver_results_root=args.solver_results_root,
                visible_segments_filename=args.visible_segments_filename,
                visible_segments_text_filename=args.visible_segments_text_filename,
                copy_artifacts=args.copy_preprocess_artifacts,
                only_existing_result_folders=args.only_existing_result_folders,
                interactive_script=args.interactive_script,
            )
            materialized.append(materialized_record)
            if args.run_interactive and materialized_record.get("status") in {
                "ok",
                "missing_preprocess_payload",
            }:
                visible_json = Path(str(materialized_record["visible_segments_json"]))
                problem_dir = Path(str(materialized_record["problem_dir"]))
                interactive_runs.append(
                    run_interactive_with_visible_segments(
                        problem_dir=problem_dir,
                        visible_segments_json=visible_json,
                        interactive_script=args.interactive_script,
                        python_executable=args.interactive_python,
                        timeout=args.interactive_timeout,
                    )
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.normalized_coords.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(derived_lines) + "\n", encoding="utf-8")
    args.report.write_text(
        json.dumps(
            {
                "input": str(args.input),
                "preprocess_root": str(args.preprocess_root),
                "target_span": args.target_span,
                "decimals": args.decimals,
                "problems": reports,
                "preprocess_runs": preprocess_runs,
                "materialized_visible_segments": materialized,
                "interactive_runs": interactive_runs,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    args.normalized_coords.write_text(
        json.dumps(normalized_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {args.output}")
    print(f"wrote {args.report}")
    print(f"wrote {args.normalized_coords}")
    if args.solver_results_root is not None:
        ok = sum(1 for item in materialized if item.get("status") == "ok")
        skipped = sum(1 for item in materialized if str(item.get("status", "")).startswith("skipped"))
        print(
            f"materialized visible segments for {ok} problems under {args.solver_results_root}"
            + (f"; skipped={skipped}" if skipped else "")
        )


if __name__ == "__main__":
    main()
