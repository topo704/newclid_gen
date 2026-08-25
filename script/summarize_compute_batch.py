from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _md(value: Any) -> str:
    if value is None or value == "":
        return "-"
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _last_round_status(replay: dict[str, Any] | None) -> str | None:
    if not replay:
        return None
    rounds = replay.get("rounds") or []
    if not rounds:
        return None
    return rounds[-1].get("status")


def _candidate_record(
    problem_id: str,
    candidate: dict[str, Any],
    replay: dict[str, Any] | None,
) -> dict[str, Any]:
    debug = candidate.get("discovery_debug") or {}
    target_constant = (debug.get("target_event") or {}).get("constant") or {}
    action_events = debug.get("action_events") or []
    b_values = [
        ((event.get("constant") or {}).get("value")) for event in action_events
    ]
    return {
        "problem_id": problem_id,
        "candidate_id": candidate.get("candidate_id"),
        "a_goal": (candidate.get("a_goal") or {}).get("display"),
        "a_value": target_constant.get("value"),
        "b_goals": [goal.get("display") for goal in candidate.get("b_goals") or []],
        "b_values": b_values,
        "route": candidate.get("route"),
        "witness_formula_ids": candidate.get("witness_formula_ids") or [],
        "support_constants": candidate.get("support_constants") or [],
        "accepted": replay.get("accepted") if replay else None,
        "rejection_reasons": replay.get("rejection_reasons") or [] if replay else [],
        "a_initial_status": _last_round_status(replay.get("a_initial") if replay else None),
        "a_after_b_status": _last_round_status(replay.get("b_then_a") if replay else None),
    }


def summarize(selection_path: Path, report_path: Path) -> dict[str, Any]:
    selection = _read_json(selection_path)
    batch_dir = selection_path.parent
    timeout_rows = _read_jsonl(batch_dir / "whole_pipeline_timeouts.jsonl")
    timeout_by_problem = {row["problem_id"]: row for row in timeout_rows}

    problems: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    failure_counter: Counter[str] = Counter()

    for item in selection["selected"]:
        problem_id = item["problem_id"]
        run_dir = Path(item["output_dir"])
        manifest_path = run_dir / "manifest.json"
        manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
        result = manifest.get("result") or {}
        timeout = timeout_by_problem.get(problem_id)

        if timeout:
            status = "timeout"
            note = timeout["reason"]
        elif manifest.get("status") == "complete":
            status = "complete"
            note = ""
        elif manifest.get("status") == "failed":
            status = "failed"
            note = f"{manifest.get('error_type')}: {manifest.get('error')}"
        elif manifest:
            status = str(manifest.get("status") or "unknown")
            note = "incomplete manifest"
        else:
            status = "missing"
            note = "manifest.json missing"

        if status == "failed":
            failure_counter[note] += 1
        elif status == "timeout":
            failure_counter[note] += 1

        candidate_rows = _read_jsonl(run_dir / "discovery" / "candidates.jsonl")
        replay_by_id: dict[str, dict[str, Any]] = {}
        replay_root = run_dir / "replay"
        if replay_root.is_dir():
            for replay_path in replay_root.rglob("replay_result.json"):
                replay = _read_json(replay_path)
                replay_by_id[str(replay.get("candidate_id"))] = replay
        for candidate in candidate_rows:
            candidate_id = str(candidate.get("candidate_id"))
            candidates.append(
                _candidate_record(problem_id, candidate, replay_by_id.get(candidate_id))
            )

        elapsed = None
        if manifest.get("started_at") and manifest.get("finished_at"):
            elapsed = round(float(manifest["finished_at"]) - float(manifest["started_at"]), 3)
        elif timeout:
            elapsed = timeout.get("elapsed_seconds")

        problems.append(
            {
                "problem_id": problem_id,
                "source_dir": item["source_dir"],
                "output_dir": str(run_dir),
                "original_goal": manifest.get("original_goal"),
                "status": status,
                "candidate_count": result.get("candidate_count", len(candidate_rows)),
                "accepted_count": result.get(
                    "accepted_count",
                    sum(row.get("accepted") is True for row in candidates if row["problem_id"] == problem_id),
                ),
                "rejected_count": result.get(
                    "rejected_count",
                    sum(row.get("accepted") is False for row in candidates if row["problem_id"] == problem_id),
                ),
                "replay_error_count": result.get("error_count", 0),
                "elapsed_seconds": elapsed,
                "note": note,
            }
        )

    status_counts = Counter(row["status"] for row in problems)
    summary = {
        "batch_id": selection["batch_id"],
        "generated_at": datetime.now().astimezone().isoformat(),
        "random_seed": selection["random_seed"],
        "population_count": selection["population_count"],
        "selected_count": selection["selected_count"],
        "status_counts": dict(status_counts),
        "problems_with_candidates": sum(row["candidate_count"] > 0 for row in problems),
        "candidate_count": sum(row["candidate_count"] for row in problems),
        "accepted_count": sum(row["accepted_count"] for row in problems),
        "rejected_count": sum(row["rejected_count"] for row in problems),
        "replay_error_count": sum(row["replay_error_count"] for row in problems),
        "problems": problems,
        "candidates": candidates,
        "failure_clusters": [
            {"reason": reason, "count": count}
            for reason, count in failure_counter.most_common()
        ],
    }
    _write_json(batch_dir / "batch_summary.json", summary)
    (batch_dir / "candidate_details.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in candidates),
        encoding="utf-8",
    )

    lines = [
        "# Geoaux 随机 50 题 Compute A/B 生成报告",
        "",
        "## 运行范围",
        "",
        f"- 批次：`{selection['batch_id']}`",
        f"- 随机种子：`{selection['random_seed']}`",
        f"- 有效题目总体：{selection['population_count']} 道",
        f"- 随机抽样：{selection['selected_count']} 道",
        f"- 源目录：`{selection['source_root']}`",
        f"- 输出目录：`{selection['output_root']}`",
        "- 运行环境：`D:\\Anaconda_envs\\envs\\llm\\python.exe`",
        "- 单次 DDAR 超时：30 秒；单次 base replay 超时：30 秒；整题上限：600 秒",
        "- 每个候选均启用 base_newclid 严格回放、连续会话检查和逐 B 消融检查。",
        "",
        "## 汇总结论",
        "",
        f"- 完整运行成功：{status_counts.get('complete', 0)} 道",
        f"- 前置构建失败：{status_counts.get('failed', 0)} 道",
        f"- 整题超时：{status_counts.get('timeout', 0)} 道",
        f"- 产生候选的题目：{summary['problems_with_candidates']} 道",
        f"- A/B 候选总数：{summary['candidate_count']} 组",
        f"- 严格验收通过：{summary['accepted_count']} 组",
        f"- 严格验收拒绝：{summary['rejected_count']} 组",
        f"- replay 异常：{summary['replay_error_count']} 组",
        "",
        "验收通过表示 A 在初始状态不可解，而执行所列 B 后 A 可解，并且消融检查确认 B 对该链条是必要的。",
        "",
        "## A/B 候选明细",
        "",
    ]
    if candidates:
        lines.extend(
            [
                "| 题目 | 目标 A | 前提 B | 路径 | 桥接公式 | 验收 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for row in candidates:
            a_text = row["a_goal"]
            if row.get("a_value") is not None:
                a_text += f" = {row['a_value']}"
            b_parts = []
            for index, goal in enumerate(row["b_goals"]):
                value = row["b_values"][index] if index < len(row["b_values"]) else None
                b_parts.append(f"{goal} = {value}" if value is not None else goal)
            if row["accepted"] is True:
                accepted = "通过"
            elif row["accepted"] is False:
                reasons = ", ".join(row["rejection_reasons"])
                accepted = f"拒绝：{reasons}" if reasons else "拒绝"
            else:
                accepted = "未完成"
            lines.append(
                "| "
                + " | ".join(
                    _md(value)
                    for value in (
                        row["problem_id"],
                        a_text,
                        "; ".join(b_parts),
                        row["route"],
                        "; ".join(row["witness_formula_ids"]),
                        accepted,
                    )
                )
                + " |"
            )
    else:
        lines.append("本批次没有发现 A/B 候选。")

    lines.extend(
        [
            "",
            "## 逐题结果",
            "",
            "| 题目 | 原始 goal | 状态 | 候选 | 通过 | 拒绝 | Replay异常 | 耗时(s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in problems:
        lines.append(
            "| "
            + " | ".join(
                _md(value)
                for value in (
                    row["problem_id"],
                    row["original_goal"],
                    row["status"],
                    row["candidate_count"],
                    row["accepted_count"],
                    row["rejected_count"],
                    row["replay_error_count"],
                    row["elapsed_seconds"],
                )
            )
            + " |"
        )

    lines.extend(["", "## 失败与超时", ""])
    if failure_counter:
        for reason, count in failure_counter.most_common():
            lines.append(f"- {count} 道：`{_md(reason)}`")
    else:
        lines.append("无失败或超时。")
    lines.extend(
        [
            "",
            "## 产物索引",
            "",
            f"- 抽样清单：`{selection_path}`",
            f"- 机器可读汇总：`{batch_dir / 'batch_summary.json'}`",
            f"- 候选明细：`{batch_dir / 'candidate_details.jsonl'}`",
            f"- 逐进程日志：`{batch_dir / 'process_logs'}`",
            "- 每题完整中间状态：`D:\\python_project\\DSL\\Gen_Newclid\\Geoaux\\<题号>\\random50_seed20260721`",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a compute discovery batch.")
    parser.add_argument("--selection-manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    summary = summarize(args.selection_manifest.resolve(), args.report.resolve())
    print(json.dumps({key: value for key, value in summary.items() if key not in {"problems", "candidates"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
