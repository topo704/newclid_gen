from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.data_generation.hybrid_pipeline import (  # noqa: E402
    refresh_final_dataset_file,
    reselect_final_dataset_file,
)


COMPUTE_PREFIXES = (
    "lcompute ",
    "scompute ",
    "angle3_compute ",
    "cos_compute ",
    "sin_compute ",
    "tan_compute ",
    "rcompute ",
    "compute ",
)


def _iter_paths(root: Path, filename: str) -> Iterable[Path]:
    def onerror(_: OSError) -> None:
        return None

    for current, dirs, files in os.walk(root, onerror=onerror):
        dirs[:] = [name for name in dirs if name not in {"__pycache__"}]
        if filename in files:
            yield (Path(current) / filename).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    if not path.is_file():
        return {}
    try:
        payload = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _problem_info(path: Path, roots: list[Path]) -> tuple[str, str, str]:
    resolved = path.resolve()
    family = "unknown"
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        family = root.name
        break
    run_dir = resolved.parent
    problem_dir = run_dir.parent.parent
    return family, problem_dir.name, run_dir.name


def _finished_at(manifest: dict[str, Any], path: Path) -> float:
    value = manifest.get("finished_at")
    try:
        return float(value)
    except (TypeError, ValueError):
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0


def _chain_items(sample: dict[str, Any]) -> list[str]:
    chain = sample.get("chain")
    if isinstance(chain, list):
        return [str(item) for item in chain if str(item).strip()]
    display = sample.get("chain_display")
    if isinstance(display, str) and display.strip():
        return [item.strip() for item in display.split(" -> ") if item.strip()]
    return []


def _sample_category(sample: dict[str, Any]) -> str:
    sample_type = str(sample.get("type") or "").strip().lower()
    chain = _chain_items(sample)
    a_goal = str(sample.get("a_goal") or "").strip().lower()
    has_prove = sample_type == "prove" or a_goal.startswith("prove ")
    has_prove = has_prove or any(item.lower().startswith("prove ") for item in chain)
    has_compute = sample_type == "compute"
    has_compute = has_compute or any(
        item.lower().startswith(COMPUTE_PREFIXES) for item in chain
    )
    if has_prove and has_compute:
        return "prove+compute"
    if has_prove:
        return "prove-only"
    if has_compute:
        return "compute-only"
    return "other"


def _sample_depth(sample: dict[str, Any]) -> int:
    value = sample.get("chain_depth")
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return max(0, len(_chain_items(sample)) - 1)


def _record_from_file(
    path: Path,
    *,
    roots: list[Path],
    kind: str,
    refresh_status: str,
) -> dict[str, Any]:
    family, problem, run = _problem_info(path, roots)
    payload = _read_json(path)
    samples = [item for item in (payload.get("samples") or ()) if isinstance(item, dict)]
    manifest = _manifest(path.parent)
    return {
        "path": str(path),
        "family": family,
        "problem": problem,
        "run": run,
        "kind": kind,
        "refresh_status": refresh_status,
        "manifest_status": manifest.get("status"),
        "finished_at": _finished_at(manifest, path),
        "modified_at": path.stat().st_mtime,
        "samples": samples,
    }


def _aggregate(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    records = list(records)
    categories: Counter[str] = Counter()
    depths: Counter[int] = Counter()
    samples = 0
    for record in records:
        for sample in record["samples"]:
            samples += 1
            categories[_sample_category(sample)] += 1
            depths[_sample_depth(sample)] += 1
    depth_values = [depth for depth, count in depths.items() for _ in range(count)]
    return {
        "run_files": len(records),
        "sample_count": samples,
        "categories": dict(categories),
        "depths": {str(depth): count for depth, count in sorted(depths.items())},
        "depth_min": min(depth_values) if depth_values else None,
        "depth_max": max(depth_values) if depth_values else None,
        "depth_mean": statistics.mean(depth_values) if depth_values else None,
        "depth_median": statistics.median(depth_values) if depth_values else None,
    }


def _latest_by_problem(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        if record.get("manifest_status") != "complete":
            continue
        key = (record["family"], record["problem"])
        old = latest.get(key)
        new_key = (record["finished_at"], record["modified_at"])
        old_key = (
            (old or {}).get("finished_at", -1),
            (old or {}).get("modified_at", -1),
        )
        if old is None or new_key > old_key:
            latest[key] = record
    return sorted(latest.values(), key=lambda item: (item["family"], item["problem"]))


def _fmt_number(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _table(headers: list[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    rows = [[str(value) for value in row] for row in rows]
    output = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    output.extend("| " + " | ".join(row) + " |" for row in rows)
    return output


def _metrics_table(scope: str, metrics: dict[str, Any]) -> list[str]:
    categories = metrics["categories"]
    return [
        scope,
        *(_table(
            ["数据口径", "样本数", "compute-only", "prove-only", "prove+compute", "other"],
            [[
                " / ".join(scope.split(" / ")[-1:]),
                metrics["sample_count"],
                categories.get("compute-only", 0),
                categories.get("prove-only", 0),
                categories.get("prove+compute", 0),
                categories.get("other", 0),
            ]],
        )),
        "",
    ]


def _render_report(
    *,
    generated_at: str,
    final_records: list[dict[str, Any]],
    partial_records: list[dict[str, Any]],
    latest_final: list[dict[str, Any]],
    refresh_rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> str:
    latest_metrics = _aggregate(latest_final)
    all_final_metrics = _aggregate(final_records)
    partial_metrics = _aggregate(partial_records)
    combined_records = [*latest_final, *partial_records]
    combined_metrics = _aggregate(combined_records)
    families = sorted({record["family"] for record in latest_final} | {"addaux", "normal"})
    scope_rows = []
    for family in families:
        selected = [record for record in latest_final if record["family"] == family]
        all_family = [record for record in final_records if record["family"] == family]
        partial_family = [record for record in partial_records if record["family"] == family]
        scope_rows.append([
            family,
            len(selected),
            len(all_family),
            sum(len(record["samples"]) for record in all_family),
            sum(len(record["samples"]) for record in selected),
            len(partial_family),
            sum(len(record["samples"]) for record in partial_family),
        ])

    lines = [
        "# Hybrid Dataset Feedback Refresh Summary",
        "",
        f"Generated at: `{generated_at}`",
        "",
        "## Scope",
        "",
        "Every complete `final_dataset.json` was reselected from cached delta candidates with the corrected candidate-role ranking. Existing `partial_final_dataset.json` files were refreshed in place for timeout salvage records, preserving their already salvaged candidate rows. The main per-problem statistics use the latest complete final run for each `(family, problem)` pair; historical runs are shown separately and are not mixed into the main deduplicated totals.",
        "",
        *_table(
            ["目录", "题目数（最新完整运行）", "final 文件数", "final 样本数（全部运行）", "final 样本数（去重题目）", "partial 文件数", "partial 样本数"],
            scope_rows,
        ),
        "",
        "## Refresh Status",
        "",
        *_table(
            ["文件类型", "扫描数", "刷新成功", "跳过", "错误"],
            [
                [
                    "final_dataset.json",
                    sum(1 for row in refresh_rows if row["kind"] == "final"),
                    sum(1 for row in refresh_rows if row["kind"] == "final" and row["status"] in {"refreshed", "reselected"}),
                    sum(1 for row in refresh_rows if row["kind"] == "final" and row["status"] == "skipped"),
                    sum(1 for row in refresh_rows if row["kind"] == "final" and row["status"] == "error"),
                ],
                [
                    "partial_final_dataset.json",
                    sum(1 for row in refresh_rows if row["kind"] == "partial"),
                    sum(1 for row in refresh_rows if row["kind"] == "partial" and row["status"] in {"refreshed", "reselected"}),
                    sum(1 for row in refresh_rows if row["kind"] == "partial" and row["status"] == "skipped"),
                    sum(1 for row in refresh_rows if row["kind"] == "partial" and row["status"] == "error"),
                ],
            ],
        ),
        "",
        "## Dataset Type Counts",
        "",
        *_table(
            ["统计口径", "样本数", "compute-only", "prove-only", "prove+compute", "other"],
            [
                ["最新完整 final + 全部 timeout partial", combined_metrics["sample_count"], combined_metrics["categories"].get("compute-only", 0), combined_metrics["categories"].get("prove-only", 0), combined_metrics["categories"].get("prove+compute", 0), combined_metrics["categories"].get("other", 0)],
                ["最新完整运行 / 所有题目", latest_metrics["sample_count"], latest_metrics["categories"].get("compute-only", 0), latest_metrics["categories"].get("prove-only", 0), latest_metrics["categories"].get("prove+compute", 0), latest_metrics["categories"].get("other", 0)],
                ["所有 final 文件（含历史重复运行）", all_final_metrics["sample_count"], all_final_metrics["categories"].get("compute-only", 0), all_final_metrics["categories"].get("prove-only", 0), all_final_metrics["categories"].get("prove+compute", 0), all_final_metrics["categories"].get("other", 0)],
                ["所有 partial 文件（timeout salvage）", partial_metrics["sample_count"], partial_metrics["categories"].get("compute-only", 0), partial_metrics["categories"].get("prove-only", 0), partial_metrics["categories"].get("prove+compute", 0), partial_metrics["categories"].get("other", 0)],
            ],
        ),
        "",
        "### By Directory / Latest Complete Final",
        "",
        *_table(
            ["目录", "样本数", "compute-only", "prove-only", "prove+compute", "other"],
            [
                [family, _aggregate([record for record in latest_final if record["family"] == family])["sample_count"], _aggregate([record for record in latest_final if record["family"] == family])["categories"].get("compute-only", 0), _aggregate([record for record in latest_final if record["family"] == family])["categories"].get("prove-only", 0), _aggregate([record for record in latest_final if record["family"] == family])["categories"].get("prove+compute", 0), _aggregate([record for record in latest_final if record["family"] == family])["categories"].get("other", 0)]
                for family in families
            ],
        ),
        "",
        "### By Directory / Latest Final + Timeout Partial",
        "",
        *_table(
            ["目录", "样本数", "compute-only", "prove-only", "prove+compute", "other"],
            [
                [family, _aggregate([record for record in combined_records if record["family"] == family])["sample_count"], _aggregate([record for record in combined_records if record["family"] == family])["categories"].get("compute-only", 0), _aggregate([record for record in combined_records if record["family"] == family])["categories"].get("prove-only", 0), _aggregate([record for record in combined_records if record["family"] == family])["categories"].get("prove+compute", 0), _aggregate([record for record in combined_records if record["family"] == family])["categories"].get("other", 0)]
                for family in families
            ],
        ),
        "",
        "## Chain Depth Distribution",
        "",
        f"Combined latest complete final + timeout partial: min `{_fmt_number(combined_metrics['depth_min'])}`, max `{_fmt_number(combined_metrics['depth_max'])}`, mean `{_fmt_number(combined_metrics['depth_mean'])}`, median `{_fmt_number(combined_metrics['depth_median'])}`.",
        "",
        *_table(
            ["思维链深度（chain_depth）", "数据集数量", "占比"],
            [
                [depth, count, f"{count / combined_metrics['sample_count'] * 100:.2f}%" if combined_metrics["sample_count"] else "0.00%"]
                for depth, count in combined_metrics["depths"].items()
            ],
        ),
        "",
        "### Chain Depth By Dataset File Scope",
        "",
        *_table(
            ["统计口径", "文件数", "样本数", "最小深度", "最大深度", "平均深度", "中位数"],
            [
                ["最新完整 final + 全部 timeout partial", combined_metrics["run_files"], combined_metrics["sample_count"], _fmt_number(combined_metrics["depth_min"]), _fmt_number(combined_metrics["depth_max"]), _fmt_number(combined_metrics["depth_mean"]), _fmt_number(combined_metrics["depth_median"])],
                ["最新完整 final / 去重题目", latest_metrics["run_files"], latest_metrics["sample_count"], _fmt_number(latest_metrics["depth_min"]), _fmt_number(latest_metrics["depth_max"]), _fmt_number(latest_metrics["depth_mean"]), _fmt_number(latest_metrics["depth_median"])],
                ["全部 final / 含历史重复", all_final_metrics["run_files"], all_final_metrics["sample_count"], _fmt_number(all_final_metrics["depth_min"]), _fmt_number(all_final_metrics["depth_max"]), _fmt_number(all_final_metrics["depth_mean"]), _fmt_number(all_final_metrics["depth_median"])],
                ["全部 partial / timeout salvage", partial_metrics["run_files"], partial_metrics["sample_count"], _fmt_number(partial_metrics["depth_min"]), _fmt_number(partial_metrics["depth_max"]), _fmt_number(partial_metrics["depth_mean"]), _fmt_number(partial_metrics["depth_median"])],
            ],
        ),
        "",
        "## Notes",
        "",
        "- `compute-only` means the chain contains compute actions but no `prove ...` action.",
        "- `prove-only` means the chain contains prove actions but no compute action.",
        "- `prove+compute` means both action families occur in the same feedback chain.",
        "- The combined rows include all timeout partial files; partial files can coexist with later complete runs and may represent repeated attempts for the same problem.",
    ]
    if errors:
        lines.extend(["", "## Errors", "", "The following files could not be refreshed:", ""])
        lines.extend(f"- `{row.get('path')}`: {row.get('error')}" for row in errors[:50])
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refresh and summarize hybrid feedback datasets.")
    parser.add_argument("--root", action="append", required=True, type=Path)
    parser.add_argument("--doc", required=True, type=Path)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    roots = [root.resolve() for root in args.root]
    paths: list[tuple[str, Path]] = []
    for root in roots:
        paths.extend(("final", path) for path in _iter_paths(root, "final_dataset.json"))
        paths.extend(("partial", path) for path in _iter_paths(root, "partial_final_dataset.json"))
    paths = sorted(set(paths), key=lambda item: (item[0], str(item[1])))

    refresh_rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for kind, path in paths:
        try:
            result = (
                reselect_final_dataset_file(
                    path,
                    require_complete_manifest=True,
                )
                if kind == "final"
                else refresh_final_dataset_file(
                    path,
                    require_complete_manifest=False,
                )
            )
        except Exception as exc:  # Keep one malformed run from stopping the batch.
            result = {
                "path": str(path),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        result = dict(result)
        result["kind"] = kind
        refresh_rows.append(result)
        if result.get("status") == "error":
            errors.append(result)
            continue
        try:
            records.append(
                _record_from_file(
                    path,
                    roots=roots,
                    kind=kind,
                    refresh_status=str(result.get("status")),
                )
            )
        except Exception as exc:
            error = {
                "path": str(path),
                "status": "error",
                "kind": kind,
                "error": f"read-after-refresh {type(exc).__name__}: {exc}",
            }
            refresh_rows.append(error)
            errors.append(error)

    final_records = [record for record in records if record["kind"] == "final"]
    partial_records = [record for record in records if record["kind"] == "partial"]
    latest_final = _latest_by_problem(final_records)
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    report = _render_report(
        generated_at=generated_at,
        final_records=final_records,
        partial_records=partial_records,
        latest_final=latest_final,
        refresh_rows=refresh_rows,
        errors=errors,
    )
    args.doc.parent.mkdir(parents=True, exist_ok=True)
    args.doc.write_text(report, encoding="utf-8")
    summary = {
        "generated_at": generated_at,
        "scanned": len(paths),
        "refresh_rows": len(refresh_rows),
        "errors": len(errors),
        "final_files": len(final_records),
        "partial_files": len(partial_records),
        "latest_complete_problem_count": len(latest_final),
        "latest_complete_metrics": _aggregate(latest_final),
        "all_final_metrics": _aggregate(final_records),
        "all_partial_metrics": _aggregate(partial_records),
        "combined_latest_final_and_partial_metrics": _aggregate([*latest_final, *partial_records]),
        "report": str(args.doc),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
