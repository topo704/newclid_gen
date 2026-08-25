from __future__ import annotations

import argparse
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from run_compute_addaux_batch import (
    DEFAULT_PYTHON,
    DEFAULT_RULES,
    _append_jsonl,
    _dump_json,
    _existing_row,
    _failure_clusters,
    _md,
    _read_jsonl,
    _read_problem_candidates,
    _run_one,
    _segments_from_visual,
    _segments_text,
    _visible_segments_for_report,
)


DEFAULT_INPUT_ROOT = Path(r"D:\python_project\DSL\geoaux_dsl_3")
DATASETS = ("addaux", "normal")


def _problem_number(problem_id: str) -> int:
    try:
        return int(problem_id.rsplit("_", 1)[1])
    except Exception:
        return 10**12


def _discover_items(input_root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if input_root.name.casefold() in DATASETS:
        dataset = input_root.name.casefold()
        dataset_root = input_root
        for problem_dir in dataset_root.iterdir():
            if not problem_dir.is_dir():
                continue
            if not (problem_dir / "problem_dsl_from_json.txt").is_file():
                continue
            if not (problem_dir / "projected_visual_segments_for_newclid.json").is_file():
                continue
            items.append(
                {
                    "dataset": dataset,
                    "problem_id": problem_dir.name,
                    "source_dir": str(problem_dir),
                }
            )
        return sorted(
            items,
            key=lambda row: (row["dataset"], _problem_number(row["problem_id"]), row["problem_id"]),
        )
    for dataset in DATASETS:
        dataset_root = input_root / dataset
        if not dataset_root.is_dir():
            continue
        for problem_dir in dataset_root.iterdir():
            if not problem_dir.is_dir():
                continue
            if not (problem_dir / "problem_dsl_from_json.txt").is_file():
                continue
            if not (problem_dir / "projected_visual_segments_for_newclid.json").is_file():
                continue
            items.append(
                {
                    "dataset": dataset,
                    "problem_id": problem_dir.name,
                    "source_dir": str(problem_dir),
                }
            )
    return sorted(items, key=lambda row: (row["dataset"], _problem_number(row["problem_id"]), row["problem_id"]))


def _args_for_dataset(args: argparse.Namespace, dataset: str) -> argparse.Namespace:
    values = vars(args).copy()
    values["input_root"] = (
        args.input_root
        if args.input_root.name.casefold() == dataset
        else args.input_root / dataset
    )
    return SimpleNamespace(**values)  # type: ignore[return-value]


def _run_item(item: dict[str, Any], *, args: argparse.Namespace, batch_dir: Path) -> dict[str, Any]:
    dataset_args = _args_for_dataset(args, str(item["dataset"]))
    result = _run_one(item, args=dataset_args, batch_dir=batch_dir)
    result["dataset"] = item["dataset"]
    result["sort_number"] = _problem_number(str(item["problem_id"]))
    return result


def _existing_item(item: dict[str, Any], *, args: argparse.Namespace) -> dict[str, Any]:
    dataset_args = _args_for_dataset(args, str(item["dataset"]))
    result = _existing_row(item, args=dataset_args)
    result["dataset"] = item["dataset"]
    result["sort_number"] = _problem_number(str(item["problem_id"]))
    return result


def _full_dsl(path: Path) -> str:
    if not path.is_file():
        return ""
    rows: list[str] = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(";")]
        for index, part in enumerate(parts):
            if not part:
                continue
            rows.append(part + (";" if index < len(parts) - 1 else ""))
    return "<br>".join(rows)


def _candidate_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        if result["status"] != "complete":
            continue
        for candidate in _read_problem_candidates(result["problem_id"], Path(result["output_dir"])):
            candidate["dataset"] = result["dataset"]
            candidate["sort_number"] = result["sort_number"]
            rows.append(candidate)
    return sorted(rows, key=lambda row: (row["dataset"], row["sort_number"], row["problem_id"], row["candidate_id"]))


def _status_counts_by_dataset(results: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    grouped: dict[str, Counter[str]] = {dataset: Counter() for dataset in DATASETS}
    for row in results:
        grouped.setdefault(str(row["dataset"]), Counter())[str(row["status"])] += 1
    return {dataset: dict(sorted(counter.items())) for dataset, counter in grouped.items()}


def _sum_int(rows: list[dict[str, Any]], key: str) -> int:
    return sum(int(row.get(key) or 0) for row in rows)


def _write_basic_info_table(lines: list[str], *, title: str, rows: list[dict[str, Any]]) -> None:
    lines.extend(
        [
            "",
            f"### {title}",
            "",
            "| \u9898\u76ee | \u9898\u5e72 DSL | \u539f\u59cb\u53ef\u89c1\u7ebf\u6bb5 | \u6700\u7ec8\u4f7f\u7528\u53ef\u89c1\u7ebf\u6bb5 | \u7ebf\u6bb5\u6765\u6e90 | \u70b9\u6570 | \u5019\u9009/\u901a\u8fc7 |",
            "|---|---|---|---|---|---:|---:|",
        ]
    )
    for row in rows:
        dsl_path = Path(row.get("dsl", ""))
        raw_segments = _segments_from_visual(Path(row.get("filtered_visual") or ""))
        final_segments, segment_source = _visible_segments_for_report(row)
        lines.append(
            "| "
            + " | ".join(
                _md(value)
                for value in (
                    row["problem_id"],
                    _full_dsl(dsl_path),
                    _segments_text(raw_segments),
                    _segments_text(final_segments),
                    segment_source,
                    row.get("point_coord_count"),
                    f"{row.get('candidate_count') or 0}/{row.get('accepted_count') or 0}",
                )
            )
            + " |"
        )


def _write_result_table(lines: list[str], *, title: str, rows: list[dict[str, Any]]) -> None:
    lines.extend(
        [
            "",
            f"### {title}",
            "",
            "| \u9898\u76ee | \u72b6\u6001 | \u5019\u9009 | \u901a\u8fc7 | \u62d2\u7edd | replay\u5f02\u5e38 | Length | line\u62c6\u5206 | Angle3 | Angle\u8865\u5165 | Cross | \u8017\u65f6(s) | \u8f93\u51fa\u76ee\u5f55 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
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


def _write_report(
    *,
    args: argparse.Namespace,
    batch_dir: Path,
    summary: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> None:
    report_path = args.report_path
    results = summary["results"]
    addaux_rows = [row for row in results if row["dataset"] == "addaux"]
    normal_rows = [row for row in results if row["dataset"] == "normal"]
    lines = [
        "# Geoaux \u5168\u91cf Compute A/B \u751f\u6210\u62a5\u544a",
        "",
        "## \u8fd0\u884c\u8303\u56f4",
        "",
        f"- \u6279\u6b21\uff1a`{args.run_id}`",
        f"- \u8f93\u5165\u6839\u76ee\u5f55\uff1a`{args.input_root}`",
        "- \u6570\u636e\u96c6\uff1a`addaux` \u548c `normal`",
        "- \u6bcf\u9898\u8f93\u5165\uff1a`problem_dsl_from_json.txt` \u548c `projected_visual_segments_for_newclid.json`",
        "- \u89c6\u89c9 JSON \u7b56\u7565\uff1a\u53ea\u4fdd\u7559 `line_instances` \u548c `point_coords` \u4e24\u4e2a\u952e\u540e\u4f20\u5165\u811a\u672c",
        f"- \u8f93\u51fa\u7b56\u7565\uff1a\u6bcf\u9898\u4e2d\u95f4\u7ed3\u679c\u5199\u5165\u5bf9\u5e94\u5b50\u76ee\u5f55\u4e0b\u7684 `{args.run_id}`",
        f"- \u8fd0\u884c\u73af\u5883\uff1a`{args.python_executable}`",
        f"- DDAR timeout\uff1a`{args.ddar_timeout}s`\uff1bbase replay timeout\uff1a`{args.replay_timeout}s`\uff1b\u6574\u9898 timeout\uff1a`{args.process_timeout}s`",
        "",
        "## \u6c47\u603b",
        "",
        f"- \u9898\u76ee\u603b\u6570\uff1a`{summary['selected_count']}`",
        f"- addaux \u9898\u76ee\u6570\uff1a`{len(addaux_rows)}`",
        f"- normal \u9898\u76ee\u6570\uff1a`{len(normal_rows)}`",
        f"- \u72b6\u6001\u5206\u5e03\uff1a`{summary['status_counts']}`",
        f"- \u5206\u7ec4\u72b6\u6001\u5206\u5e03\uff1a`{summary['status_counts_by_dataset']}`",
        f"- \u4ea7\u751f\u5019\u9009\u7684\u9898\u76ee\uff1a`{summary['problems_with_candidates']}`",
        f"- A/B \u5019\u9009\u603b\u6570\uff1a`{summary['candidate_count']}`",
        f"- \u4e25\u683c replay \u901a\u8fc7\uff1a`{summary['accepted_count']}`",
        f"- \u4e25\u683c replay \u62d2\u7edd\uff1a`{summary['rejected_count']}`",
        f"- replay \u5f02\u5e38\uff1a`{summary['error_count']}`",
        "",
        "## \u65b9\u7a0b\u6c60\u7edf\u8ba1",
        "",
        f"- Length \u65b9\u7a0b\u603b\u6570\uff1a`{summary['length_formula_count']}`",
        f"- \u5168\u5c40 line \u62c6\u5206\u65b9\u7a0b\u603b\u6570\uff1a`{summary['global_line_split_count']}`",
        f"- Angle3 \u65b9\u7a0b\u8bb0\u5f55\u603b\u6570\uff1a`{summary['angle_record_count']}`",
        f"- \u5168\u5c40 Angle3 \u53bb\u91cd\u8865\u5165\u8bb0\u5f55\u603b\u6570\uff1a`{summary['global_angle_added_record_count']}`",
        f"- Cross-domain \u65b9\u7a0b\u603b\u6570\uff1a`{summary['cross_formula_count']}`",
        "",
        "## A/B \u5019\u9009\u660e\u7ec6",
        "",
    ]
    if candidates:
        lines.extend(
            [
                "| \u6570\u636e\u96c6 | \u9898\u76ee | A/B \u94fe | \u76ee\u6807 A | \u524d\u63d0 B | \u8def\u5f84 | \u6bcf\u6b65\u8de8\u57df\u516c\u5f0f | replay |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for row in candidates:
            if row["accepted"] is True:
                replay_text = "\u901a\u8fc7"
            elif row["accepted"] is False:
                replay_text = "\u62d2\u7edd\uff1a" + ", ".join(row["rejection_reasons"])
            else:
                replay_text = "\u672a\u5b8c\u6210"
            b_parts = []
            for index, goal in enumerate(row["b_goals"]):
                value = row["b_values"][index] if index < len(row["b_values"]) else None
                b_parts.append(f"{goal} = {value}" if value is not None else goal)
            lines.append(
                "| "
                + " | ".join(
                    _md(value)
                    for value in (
                        row["dataset"],
                        row["problem_id"],
                        row.get("chain_display") or "",
                        row["a_goal"],
                        "; ".join(b_parts),
                        row["route"],
                        "; ".join(row.get("step_formulas") or row["witness_formula_ids"]),
                        replay_text,
                    )
                )
                + " |"
            )
    else:
        lines.append("\u672c\u6279\u6b21\u6ca1\u6709\u53d1\u73b0 A/B \u5019\u9009\u3002")

    lines.extend(["", "## \u9010\u9898\u57fa\u672c\u4fe1\u606f"])
    _write_basic_info_table(lines, title="addaux", rows=addaux_rows)
    _write_basic_info_table(lines, title="normal", rows=normal_rows)

    lines.extend(["", "## \u9010\u9898\u7ed3\u679c"])
    _write_result_table(lines, title="addaux", rows=addaux_rows)
    _write_result_table(lines, title="normal", rows=normal_rows)

    lines.extend(["", "## \u5931\u8d25\u4e0e\u8d85\u65f6", ""])
    if summary["failure_clusters"]:
        for cluster in summary["failure_clusters"]:
            lines.append(f"- {cluster['count']} \u9053\uff1a`{_md(cluster['reason'])}`")
    else:
        lines.append("\u65e0\u5931\u8d25\u6216\u8d85\u65f6\u3002")

    lines.extend(
        [
            "",
            "## \u4ea7\u7269\u7d22\u5f15",
            "",
            f"- \u6279\u6b21\u76ee\u5f55\uff1a`{batch_dir}`",
            f"- \u673a\u5668\u53ef\u8bfb\u6c47\u603b\uff1a`{batch_dir / 'batch_summary.json'}`",
            f"- \u5019\u9009\u660e\u7ec6\uff1a`{batch_dir / 'candidate_details.jsonl'}`",
            f"- \u62a5\u544a\u6587\u6863\uff1a`{report_path}`",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run compute A/B discovery on all addaux and normal problems under geoaux_dsl_3."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--run-id", default="dsl3_all_compute")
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
        default=DEFAULT_INPUT_ROOT / "doc" / "Geoaux_DSL3_All_Compute_Report.md",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--process-timeout", type=int, default=300)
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
    args.input_root = args.input_root.resolve()
    args.python_executable = args.python_executable.resolve()
    args.rules = args.rules.resolve()
    args.discovery_script = args.discovery_script.resolve()
    args.repo_root = args.repo_root.resolve()
    args.report_path = args.report_path.resolve()

    items = _discover_items(args.input_root)
    batch_dir = args.input_root / f"_batch_{args.run_id}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_manifest = {
        "batch_id": args.run_id,
        "input_root": str(args.input_root),
        "output_policy": "per_problem_subdirectory",
        "visual_input_policy": "only_line_instances_and_point_coords",
        "datasets": list(DATASETS),
        "selected_count": len(items),
        "started_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "workers": args.workers,
        "process_timeout": args.process_timeout,
        "solver_seed": args.solver_seed,
        "rules_path": str(args.rules),
        "selected": items,
    }
    _dump_json(batch_dir / "selection_manifest.json", batch_manifest)

    status_path = batch_dir / "run_status.jsonl"
    if args.summarize_only:
        rows_by_problem = {
            (str(row.get("dataset")), str(row.get("problem_id"))): row
            for row in _read_jsonl(status_path)
            if row.get("dataset") and row.get("problem_id")
        }
        results = [
            rows_by_problem.get((str(item["dataset"]), str(item["problem_id"])))
            or _existing_item(item, args=args)
            for item in items
        ]
    else:
        status_path.write_text("", encoding="utf-8")
        lock = threading.Lock()
        results = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {
                executor.submit(_run_item, item, args=args, batch_dir=batch_dir): item
                for item in items
            }
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                _append_jsonl(status_path, result, lock)
                print(json.dumps(result, ensure_ascii=False), flush=True)

    results = sorted(results, key=lambda row: (row["dataset"], row["sort_number"], row["problem_id"]))
    candidates = _candidate_rows(results)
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
        "status_counts_by_dataset": _status_counts_by_dataset(results),
        "problems_with_candidates": sum(int(row.get("candidate_count") or 0) > 0 for row in results),
        "candidate_count": _sum_int(results, "candidate_count"),
        "accepted_count": _sum_int(results, "accepted_count"),
        "rejected_count": _sum_int(results, "rejected_count"),
        "error_count": _sum_int(results, "error_count"),
        "length_formula_count": _sum_int(complete, "length_formula_count"),
        "global_line_split_count": _sum_int(complete, "global_line_split_count"),
        "angle_record_count": _sum_int(complete, "angle_record_count"),
        "global_angle_added_record_count": _sum_int(complete, "global_angle_added_record_count"),
        "cross_formula_count": _sum_int(complete, "cross_formula_count"),
        "failure_clusters": _failure_clusters(results),
        "results": results,
    }
    _dump_json(batch_dir / "batch_summary.json", summary)
    _write_report(args=args, batch_dir=batch_dir, summary=summary, candidates=candidates)
    print(
        json.dumps(
            {
                "status_counts": summary["status_counts"],
                "status_counts_by_dataset": summary["status_counts_by_dataset"],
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
