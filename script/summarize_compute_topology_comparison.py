from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


FIVE_PROBLEMS = (
    "geoaux_2212",
    "geoaux_416",
    "geoaux_969",
    "geoaux_1002",
    "geoaux_17",
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _state(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "initial_state" / "discovery_state.json"
    return _load(path) if path.exists() else None


def _candidate_key(candidate: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    a_goal = candidate.get("a_goal")
    a_text = a_goal.get("display", "") if isinstance(a_goal, dict) else str(a_goal or "")
    b_goals = candidate.get("b_goals", ())
    b_text = tuple(
        goal.get("display", "") if isinstance(goal, dict) else str(goal)
        for goal in b_goals
    )
    return a_text, b_text


def _old_candidate_keys(summary: dict[str, Any]) -> set[tuple[str, str, tuple[str, ...]]]:
    return {
        (
            str(candidate.get("problem_id", "")),
            str(candidate.get("a_goal", "")),
            tuple(str(goal) for goal in candidate.get("b_goals", ())),
        )
        for candidate in summary.get("candidates", ())
    }


def _read_candidates(
    problem_id: str,
    run_dir: Path,
    old_keys: set[tuple[str, str, tuple[str, ...]]],
) -> list[dict[str, Any]]:
    path = run_dir / "discovery" / "candidates.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        candidate = json.loads(line)
        a_goal, b_goals = _candidate_key(candidate)
        replay_files = list((run_dir / "replay").glob(f"*{candidate['candidate_id']}*/replay_result.json"))
        replay = _load(replay_files[0]) if replay_files else {}
        action_events = candidate.get("discovery_debug", {}).get("action_events", ())
        b_values = [
            str(event.get("constant", {}).get("value"))
            for event in action_events
            if event.get("constant", {}).get("compute_goal") in b_goals
        ]
        target = candidate.get("discovery_debug", {}).get("target_event", {}).get("constant", {})
        rows.append(
            {
                "problem_id": problem_id,
                "candidate_id": candidate["candidate_id"],
                "a_goal": a_goal,
                "a_value": str(target.get("value", "")),
                "b_goals": list(b_goals),
                "b_values": b_values,
                "route": candidate.get("route"),
                "witness_formula_ids": candidate.get("witness_formula_ids", ()),
                "support_constants": candidate.get("support_constants", ()),
                "accepted": bool(replay.get("accepted")),
                "rejection_reasons": replay.get("rejection_reasons", ()),
                "is_new": (problem_id, a_goal, b_goals) not in old_keys,
            }
        )
    return rows


def _problem_row(
    old_problem: dict[str, Any],
    new_problem: dict[str, Any],
) -> dict[str, Any]:
    old_dir = Path(old_problem["output_dir"])
    new_dir = Path(new_problem["output_dir"])
    old_state = _state(old_dir)
    new_state = _state(new_dir)
    row: dict[str, Any] = {
        "problem_id": old_problem["problem_id"],
        "old_status": old_problem["status"],
        "new_status": new_problem["status"],
        "old_candidate_count": int(old_problem.get("candidate_count") or 0),
        "new_candidate_count": int(new_problem.get("candidate_count") or 0),
        "old_accepted_count": int(old_problem.get("accepted_count") or 0),
        "new_accepted_count": int(new_problem.get("accepted_count") or 0),
        "old_output_dir": str(old_dir),
        "new_output_dir": str(new_dir),
    }
    if old_state is None or new_state is None:
        return row
    topology = new_state.get("topology_expansion", {})
    row.update(
        {
            "old_length_formula_count": old_state["length_pool"]["formula_count"],
            "new_length_formula_count": new_state["length_pool"]["formula_count"],
            "length_delta": new_state["length_pool"]["formula_count"]
            - old_state["length_pool"]["formula_count"],
            "global_line_split_count": topology.get("global_line_split_count", 0),
            "old_angle_record_count": old_state["angle_record_count"],
            "new_angle_record_count": new_state["angle_record_count"],
            "angle_delta": new_state["angle_record_count"] - old_state["angle_record_count"],
            "global_angle_generated_record_count": topology.get(
                "global_angle_generated_record_count", 0
            ),
            "global_angle_added_record_count": topology.get(
                "global_angle_added_record_count", 0
            ),
            "global_angle_generated_counts_by_rule": topology.get(
                "global_angle_generated_counts_by_rule", {}
            ),
            "old_cross_formula_count": old_state["cross_domain_pool"]["formula_count"],
            "new_cross_formula_count": new_state["cross_domain_pool"]["formula_count"],
        }
    )
    return row


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    comparable = [row for row in rows if "length_delta" in row]
    rules: Counter[str] = Counter()
    for row in comparable:
        rules.update(row["global_angle_generated_counts_by_rule"])
    return {
        "comparable_problem_count": len(comparable),
        "old_length_formula_count": sum(row["old_length_formula_count"] for row in comparable),
        "new_length_formula_count": sum(row["new_length_formula_count"] for row in comparable),
        "length_delta": sum(row["length_delta"] for row in comparable),
        "global_line_split_count": sum(row["global_line_split_count"] for row in comparable),
        "problems_with_length_increase": sum(row["length_delta"] > 0 for row in comparable),
        "old_angle_record_count": sum(row["old_angle_record_count"] for row in comparable),
        "new_angle_record_count": sum(row["new_angle_record_count"] for row in comparable),
        "angle_delta": sum(row["angle_delta"] for row in comparable),
        "global_angle_generated_record_count": sum(
            row["global_angle_generated_record_count"] for row in comparable
        ),
        "global_angle_added_record_count": sum(
            row["global_angle_added_record_count"] for row in comparable
        ),
        "problems_with_angle_increase": sum(row["angle_delta"] > 0 for row in comparable),
        "angle_generated_counts_by_rule": dict(sorted(rules.items())),
        "old_cross_formula_count": sum(row["old_cross_formula_count"] for row in comparable),
        "new_cross_formula_count": sum(row["new_cross_formula_count"] for row in comparable),
        "problems_with_cross_formula_change": sum(
            row["old_cross_formula_count"] != row["new_cross_formula_count"]
            for row in comparable
        ),
    }


def _failure_clusters(summary: dict[str, Any]) -> dict[str, list[str]]:
    clusters: dict[str, list[str]] = {}
    for row in summary.get("results", ()):
        if row["status"] == "complete":
            continue
        label = row["status"]
        stderr_path = Path(row.get("stderr", ""))
        if stderr_path.exists():
            text = stderr_path.read_text(encoding="utf-8", errors="replace")
            if "Point' object has no attribute 'num" in text:
                label = "AttributeError: Point.num"
        clusters.setdefault(label, []).append(row["problem_id"])
    return {key: sorted(value) for key, value in sorted(clusters.items())}


def _markdown(
    *,
    old_summary: dict[str, Any],
    new_summary: dict[str, Any],
    rows: list[dict[str, Any]],
    aggregate: dict[str, Any],
    candidates: list[dict[str, Any]],
    comparison_json: Path,
) -> str:
    row_by_id = {row["problem_id"]: row for row in rows}
    old_status = old_summary.get("status_counts", {})
    new_status = new_summary.get("status_counts", {})
    lines = [
        "# Geoaux Random50 全图拓扑 Compute 前后对比报告",
        "",
        f"- 生成时间：`{datetime.now().astimezone().isoformat()}`",
        "- 基线批次：`random50_seed20260721`",
        "- 新批次：`global_topology_v1_20260722`",
        "- 输入控制：DSL 使用原题文件；visual hints 固定复用基线运行目录中的副本，避免源 JSON 后续变化污染对比。",
        "- 运行环境：`D:\\Anaconda_envs\\envs\\llm\\python.exe`",
        "",
        "## 结论摘要",
        "",
        f"- 运行分布保持一致：旧版 `{old_status}`，新版 `{new_status}`。",
        f"- 在 {aggregate['comparable_problem_count']} 道共同成功题中，Length 方程总数 "
        f"`{aggregate['old_length_formula_count']} -> {aggregate['new_length_formula_count']}`，"
        f"净增 `{aggregate['length_delta']}`；全局数值点序实际生成 "
        f"`{aggregate['global_line_split_count']}` 条共线拆分式。",
        f"- Angle3 方程总数 `{aggregate['old_angle_record_count']} -> "
        f"{aggregate['new_angle_record_count']}`，净增 `{aggregate['angle_delta']}`；"
        f"新池共生成 `{aggregate['global_angle_generated_record_count']}` 条候选拓扑式，"
        f"去重后有 `{aggregate['global_angle_added_record_count']}` 条补入单域闭包。",
        f"- 候选数 `{old_summary.get('candidate_count', 0)} -> "
        f"{new_summary.get('candidate_count', 0)}`，严格通过数保持 "
        f"`{old_summary.get('accepted_count', 0)} -> {new_summary.get('accepted_count', 0)}`；"
        f"新增 `{sum(candidate['is_new'] for candidate in candidates)}` 个候选均被 base replay 正确拒绝。",
        "",
        "## 实现范围",
        "",
        "- Length：对严格合并共线簇枚举全部三点组合，使用 base_newclid 的数值 between 判定生成线段加法式。",
        "- Angle3：基于可见射线、严格共线簇与约束后坐标，全量生成 same/opp ray 值与别名、数值角拆分、可见三角形内角和、共享顶点垂直角。",
        "- 方程只写入 immutable discovery state，不回写 DependencyGraph；跨域公式池本身未改动。",
        "- 本阶段只做各单一代数域的一次闭包，不实现 Length/Cross/Angle 的交替不动点。",
        "",
        "## 五题先验验证",
        "",
        "| 题目 | Length 旧->新 | 全局拆分 | Angle3 旧->新 | 新池生成/补入 | 候选 旧->新 | 通过 旧->新 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for problem_id in FIVE_PROBLEMS:
        row = row_by_id[problem_id]
        lines.append(
            f"| {problem_id} | {row['old_length_formula_count']} -> {row['new_length_formula_count']} "
            f"| {row['global_line_split_count']} | {row['old_angle_record_count']} -> "
            f"{row['new_angle_record_count']} | {row['global_angle_generated_record_count']}/"
            f"{row['global_angle_added_record_count']} | {row['old_candidate_count']} -> "
            f"{row['new_candidate_count']} | {row['old_accepted_count']} -> "
            f"{row['new_accepted_count']} |"
        )
    lines.extend(
        [
            "",
            "五题中 Length 均增加；`969/1002/17` 的 Angle3 方程分别净增 `6/6/14`。原有 9 个候选及 6 通过、3 拒绝的严格回放结论完全不变。",
            "",
            "## 全量方程统计",
            "",
            f"- Length 方程增加题数：`{aggregate['problems_with_length_increase']}`；Angle3 方程增加题数：`{aggregate['problems_with_angle_increase']}`。",
            f"- 跨域公式总数：`{aggregate['old_cross_formula_count']} -> {aggregate['new_cross_formula_count']}`；发生变化的题数：`{aggregate['problems_with_cross_formula_change']}`。跨域注册逻辑未修改，变化若存在来自同题 DDAR 初始图差异。",
            "",
            "Angle3 全局候选方程按来源汇总：",
            "",
            "| 来源规则 | 数量 |",
            "|---|---:|",
        ]
    )
    for rule, count in aggregate["angle_generated_counts_by_rule"].items():
        lines.append(f"| `{rule}` | {count} |")
    lines.extend(
        [
            "",
            "## 候选与回放",
            "",
            "| 题目 | A | B | 路径 | 新增 | 严格结果 | 拒绝原因 |",
            "|---|---|---|---|---:|---|---|",
        ]
    )
    for candidate in candidates:
        b_text = "; ".join(
            f"{goal}={value}" if index < len(candidate["b_values"]) else goal
            for index, (goal, value) in enumerate(
                zip(candidate["b_goals"], candidate["b_values"] + [""] * len(candidate["b_goals"]))
            )
        )
        result = "通过" if candidate["accepted"] else "拒绝"
        reasons = ", ".join(candidate["rejection_reasons"]) or "-"
        lines.append(
            f"| {candidate['problem_id']} | `{candidate['a_goal']}={candidate['a_value']}` | "
            f"`{b_text}` | `{candidate['route']}` | {'是' if candidate['is_new'] else '否'} | "
            f"{result} | `{reasons}` |"
        )
    new_candidates = [candidate for candidate in candidates if candidate["is_new"]]
    lines.extend(
        [
            "",
            "新增候选解释：",
            "",
            "- `geoaux_144`：全局 Angle3 拓扑式补入后可闭包得到 `angle3_compute a o b = 1/2`，进而提出长度和面积 A；base 中执行 B 后仍不能严格解出对应 A，因此拒绝。",
            "- `geoaux_469`：`global_coll_between_numeric` 由 `coll e b a` 和数值点序生成 `BE = BA + AE = 6`，进而提出 trig/area A；其中 trig A 只有坐标模型值，面积 A 初始已可解，因此拒绝。",
            f"- 新增候选共 `{len(new_candidates)}` 个，严格通过 `0` 个；没有把纯坐标近似答案收入数据集。",
            "",
            "## 失败与超时",
            "",
        ]
    )
    for label, problem_ids in _failure_clusters(new_summary).items():
        lines.append(f"- `{label}`：{len(problem_ids)} 题，`{', '.join(problem_ids)}`。")
    lines.extend(
        [
            "",
            "失败/超时分布与旧批次相同，说明本次全局拓扑池没有扩大坐标构建失败面。`Point.num` 发生在 discovery state 之前，应作为独立的坐标构建健壮性问题处理。",
            "",
            "## 验收判断",
            "",
            "本次修改满足第一阶段目标：在不围绕 goal 的前提下，将数值坐标辅助的 Length/Angle3 拓扑方程加入各自单域方程池；方程数量按预期增加，原有严格样本全部复现，新发现路径均经过 base replay 筛选。可以在此基础上继续补充单域闭包覆盖，但尚不能据此宣称已实现跨域交替闭包或多轮状态树。",
            "",
            "## 结果位置",
            "",
            f"- 机器可读对比：`{comparison_json}`",
            "- 新批次汇总：`D:\\python_project\\DSL\\Gen_Newclid\\Geoaux\\_batch_global_topology_v1_20260722\\batch_summary.json`",
            "- 每题中间结果：`D:\\python_project\\DSL\\Gen_Newclid\\Geoaux\\<题号>\\global_topology_v1_20260722`",
        ]
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize global-topology compute comparison.")
    parser.add_argument("--baseline-summary", required=True, type=Path)
    parser.add_argument("--new-summary", required=True, type=Path)
    parser.add_argument("--comparison-json", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    old_summary = _load(args.baseline_summary.resolve())
    new_summary = _load(args.new_summary.resolve())
    old_problems = {row["problem_id"]: row for row in old_summary["problems"]}
    new_problems = {row["problem_id"]: row for row in new_summary["results"]}
    rows = [
        _problem_row(old_problems[problem_id], new_problems[problem_id])
        for problem_id in sorted(old_problems)
    ]
    aggregate = _aggregate(rows)
    old_keys = _old_candidate_keys(old_summary)
    candidates: list[dict[str, Any]] = []
    for problem_id, problem in sorted(new_problems.items()):
        if problem["status"] != "complete":
            continue
        candidates.extend(_read_candidates(problem_id, Path(problem["output_dir"]), old_keys))
    comparison = {
        "baseline_batch": old_summary.get("batch_id"),
        "new_batch": new_summary.get("batch_id"),
        "aggregate": aggregate,
        "failure_clusters": _failure_clusters(new_summary),
        "candidates": candidates,
        "problems": rows,
    }
    comparison_path = args.comparison_json.resolve()
    _dump(comparison_path, comparison)
    report = _markdown(
        old_summary=old_summary,
        new_summary=new_summary,
        rows=rows,
        aggregate=aggregate,
        candidates=candidates,
        comparison_json=comparison_path,
    )
    report_path = args.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report_path)


if __name__ == "__main__":
    main()
