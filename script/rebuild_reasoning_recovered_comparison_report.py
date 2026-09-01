"""Build the detailed reasoning-recovered report with old/new comparisons.

The solver run is intentionally kept separate from report construction.  This
script only reads the persisted final datasets, manifests, and candidate logs,
so refreshing the Markdown report does not rerun geometry solving.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping


DEFAULT_PROBLEMS = (
    "geoqa_5938",
    "geoqa_10212",
    "geoqa_11460",
    "geoqa_12144",
    "geoqa_12363",
    "geoqa_12684",
    "geoqa_12748",
    "geoqa_12930",
    "geoqa_12951",
    "geoqa_13016",
)

OLD_RUN_IDS = {
    "geoqa_12684": "reasoning_recovered_angle_path_fix_20260828",
}
DEFAULT_OLD_RUN_ID = "reasoning_recovered_trig_bridge_rerun2_20260828"


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def load_problem_ids(path: Path | None) -> tuple[str, ...]:
    if path is None:
        return DEFAULT_PROBLEMS
    payload = read_json(path, [])
    result: list[str] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, Mapping):
                problem = str(item.get("problem") or "").strip()
            else:
                problem = str(item).strip()
            if problem and problem not in result:
                result.append(problem)
    return tuple(result) or DEFAULT_PROBLEMS


def load_samples(run_dir: Path) -> list[dict[str, Any]]:
    payload = read_json(run_dir / "final_dataset.json", {})
    if not isinstance(payload, Mapping):
        return []
    return [item for item in payload.get("samples") or () if isinstance(item, dict)]


def load_manifest(run_dir: Path) -> dict[str, Any]:
    payload = read_json(run_dir / "manifest.json", {})
    return dict(payload) if isinstance(payload, Mapping) else {}


def elapsed_seconds(manifest: Mapping[str, Any]) -> float | None:
    result = manifest.get("result")
    if isinstance(result, Mapping):
        value = result.get("elapsed_seconds")
    else:
        value = manifest.get("elapsed_seconds")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def chain(sample: Mapping[str, Any]) -> tuple[str, ...]:
    values = sample.get("chain")
    if isinstance(values, list):
        return tuple(str(item) for item in values if str(item))
    value = sample.get("chain_display")
    if value:
        return tuple(item.strip() for item in str(value).split(" -> ") if item.strip())
    return ()


def provenance_chain(sample: Mapping[str, Any]) -> tuple[str, ...]:
    values = sample.get("provenance_chain")
    if isinstance(values, list):
        return tuple(str(item) for item in values if str(item))
    value = sample.get("provenance_chain_display")
    if value:
        return tuple(item.strip() for item in str(value).split(" -> ") if item.strip())
    return ()


def goal(sample: Mapping[str, Any]) -> str:
    return str(sample.get("a_goal") or "")


def b_goals(sample: Mapping[str, Any]) -> tuple[str, ...]:
    values = sample.get("b_goals") or ()
    if not isinstance(values, list):
        values = [values]
    result: list[str] = []
    for value in values:
        if isinstance(value, Mapping):
            text = str(value.get("display") or value.get("a_goal") or "")
        else:
            text = str(value)
        if text:
            result.append(text)
    return tuple(result)


def sample_id(sample: Mapping[str, Any]) -> str:
    return str(sample.get("id") or "")


def complete(sample: Mapping[str, Any]) -> bool:
    quality = sample.get("reasoning_quality")
    if isinstance(quality, Mapping) and "complete" in quality:
        return bool(quality.get("complete"))
    return bool(sample.get("reasoning_text") or sample.get("teaching_reasoning_text"))


def md_path(path: Path) -> str:
    return "/" + str(path.resolve()).replace("\\", "/")


def md_text(value: Any) -> str:
    return str(value if value is not None else "").replace("|", r"\|").replace("\n", " ")


def pct_delta(old: float | None, new: float | None) -> str:
    if old is None or new is None:
        return "-"
    if old == 0:
        return "n/a"
    return f"{(new - old) / old * 100:+.1f}%"


def seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}s"


def old_match_map(
    old_samples: Iterable[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    by_id: dict[str, list[Mapping[str, Any]]] = {}
    by_goal: dict[str, list[Mapping[str, Any]]] = {}
    for sample in old_samples:
        sid = sample_id(sample)
        if sid:
            by_id.setdefault("id:" + sid, []).append(sample)
        by_goal.setdefault("goal:" + goal(sample), []).append(sample)
    result = dict(by_id)
    for key, values in by_goal.items():
        result.setdefault(key, []).extend(values)
    return result


def match_old_sample(
    sample: Mapping[str, Any],
    by_key: Mapping[str, list[Mapping[str, Any]]],
    used: set[int],
) -> Mapping[str, Any] | None:
    candidates = []
    sid = sample_id(sample)
    if sid:
        candidates.extend(by_key.get("id:" + sid, ()))
    candidates.extend(by_key.get("goal:" + goal(sample), ()))
    for candidate in candidates:
        marker = id(candidate)
        if marker not in used:
            used.add(marker)
            return candidate
    return None


def candidate_change_line(
    new_sample: Mapping[str, Any],
    old_sample: Mapping[str, Any] | None,
) -> str:
    new_chain = chain(new_sample)
    if old_sample is None:
        return "新增候选（旧批次没有同 A 记录）"
    old_chain = chain(old_sample)
    if new_chain == old_chain:
        return f"链路未变（{len(old_chain)}→{len(new_chain)} 个节点）"
    if len(new_chain) < len(old_chain):
        label = "链路缩短"
    elif len(new_chain) > len(old_chain):
        label = "链路变长"
    else:
        label = "链路长度相同但路线改变"
    return f"{label}（{len(old_chain)}→{len(new_chain)} 个节点）"


def question_summary(
    old_samples: list[dict[str, Any]],
    new_samples: list[dict[str, Any]],
    old_time: float | None,
    new_time: float | None,
) -> dict[str, Any]:
    by_key = old_match_map(old_samples)
    used: set[int] = set()
    matched: list[tuple[Mapping[str, Any], Mapping[str, Any] | None]] = []
    for sample in new_samples:
        matched.append((sample, match_old_sample(sample, by_key, used)))
    shortened = 0
    lengthened = 0
    changed = 0
    unchanged = 0
    for new_sample, old_sample in matched:
        if old_sample is None:
            changed += 1
            continue
        old_len = len(chain(old_sample))
        new_len = len(chain(new_sample))
        if new_len < old_len:
            shortened += 1
        elif new_len > old_len:
            lengthened += 1
        else:
            unchanged += 1
        if chain(new_sample) != chain(old_sample):
            changed += 1
    return {
        "old_count": len(old_samples),
        "new_count": len(new_samples),
        "old_complete": sum(1 for sample in old_samples if complete(sample)),
        "new_complete": sum(1 for sample in new_samples if complete(sample)),
        "shortened": shortened,
        "lengthened": lengthened,
        "changed": changed,
        "unchanged": unchanged,
        "old_time": old_time,
        "new_time": new_time,
        "time_delta": (new_time - old_time) if old_time is not None and new_time is not None else None,
        "time_delta_pct": pct_delta(old_time, new_time),
        "matched": matched,
    }


def build_report(
    *,
    input_root: Path,
    problem_ids: tuple[str, ...],
    new_run_id: str,
    output_path: Path,
    old_run_id: str | None = None,
) -> None:
    question_rows: list[dict[str, Any]] = []
    for problem in problem_ids:
        problem_dir = input_root / problem
        new_dir = problem_dir / new_run_id
        baseline_run_id = (
            old_run_id
            if old_run_id is not None
            else OLD_RUN_IDS.get(problem, DEFAULT_OLD_RUN_ID)
        )
        old_dir = problem_dir / baseline_run_id
        old_manifest = load_manifest(old_dir)
        new_manifest = load_manifest(new_dir)
        old_samples = load_samples(old_dir)
        new_samples = load_samples(new_dir)
        summary = question_summary(
            old_samples,
            new_samples,
            elapsed_seconds(old_manifest),
            elapsed_seconds(new_manifest),
        )
        old_result = old_manifest.get("result")
        new_result = new_manifest.get("result")
        old_result = old_result if isinstance(old_result, Mapping) else {}
        new_result = new_result if isinstance(new_result, Mapping) else {}
        summary.update(
            {
                "problem": problem,
                "problem_dir": problem_dir,
                "old_dir": old_dir,
                "new_dir": new_dir,
                "old_manifest": old_manifest,
                "new_manifest": new_manifest,
                "old_raw_candidate_count": old_result.get(
                    "compute_candidate_count_new",
                    old_result.get("candidate_count", "-"),
                ),
                "new_raw_candidate_count": new_result.get(
                    "compute_candidate_count_new",
                    new_result.get("candidate_count", "-"),
                ),
                "new_render_count": len(list(new_dir.rglob("*.png")))
                if new_dir.is_dir()
                else 0,
                "old_samples": old_samples,
                "new_samples": new_samples,
                "dsl": (
                    (problem_dir / "problem_dsl_from_json.txt").read_text(encoding="utf-8-sig")
                    if (problem_dir / "problem_dsl_from_json.txt").is_file()
                    else ""
                ),
            }
        )
        question_rows.append(summary)

    total_old = sum(row["old_count"] for row in question_rows)
    total_new = sum(row["new_count"] for row in question_rows)
    total_old_complete = sum(row["old_complete"] for row in question_rows)
    total_new_complete = sum(row["new_complete"] for row in question_rows)
    total_shortened = sum(row["shortened"] for row in question_rows)
    total_lengthened = sum(row["lengthened"] for row in question_rows)
    total_changed = sum(row["changed"] for row in question_rows)

    lines = [
        "# reasoning 恢复题目全局选路重跑与对比报告",
        "",
        f"生成日期：`{datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## 本次修改与统计口径",
        "",
        "本报告对应的新批次先保留每个目标的有限个有效证据，再以完整递归教学计划进行全局代价比较；没有枚举无限路径。闭包数值仍然每个符号只保留一个数值，教学规划最多保留固定数量的证明替代路线。",
        "",
        "本次教学链选择以完整展开后的唯一教学节点数为第一排序依据，以关键路径层数为第二排序依据，再比较公式复杂度、代数域切换和确定性候选标识。因此，报告中的链路长度比较直接按最终 `教学 chain` 的唯一节点数统计。",
        "",
        f"前后比较基线：`{old_run_id or '按题目配置的旧批次'}`；新批次：`{new_run_id}`。",
        "",
        "同时修正了射线拓扑查询的参数顺序；教学 chain 按固定 DAG 的依赖分支依次展开；难度深度按教学 chain 节点数减去明确的同角别名和同角 angle3/trig 表示转换计算，这些节点仍保留在教学 chain 和自然语言 reasoning 中。",
        "",
        "本次批处理为保证运行时间有界，关闭了广泛的结构性 prove 候选探针（`enable_prove_probing=false`）；这不影响本报告所比较的 compute A/B 候选，且新旧最终样本均为 compute 类型。",
        "",
        f"新批次：`{new_run_id}`；题目数：`{len(question_rows)}`；旧最终候选：`{total_old}`；新最终候选：`{total_new}`；新 reasoning 完整：`{total_new_complete}/{total_new}`。",
        "",
        "其中“链路缩短/变长”按新旧最终候选中相同 candidate id 优先、相同 A 目标次之进行匹配；未匹配候选标记为新增候选。耗时读取各题 `manifest.json` 中的完整生成耗时。",
        "",
        "## 总体逐题对比",
        "",
        "| 题目 | 旧原始候选 | 新原始候选 | 旧最终 | 新最终 | 旧完整 | 新完整 | 缩短 | 变长 | 路线改变/新增 | 旧耗时 | 新耗时 | 耗时变化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in question_rows:
        lines.append(
            "| "
            + " | ".join(
                (
                    row["problem"],
                    str(row["old_raw_candidate_count"]),
                    str(row["new_raw_candidate_count"]),
                    str(row["old_count"]),
                    str(row["new_count"]),
                    str(row["old_complete"]),
                    str(row["new_complete"]),
                    str(row["shortened"]),
                    str(row["lengthened"]),
                    str(row["changed"]),
                    seconds(row["old_time"]),
                    seconds(row["new_time"]),
                    row["time_delta_pct"],
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f"汇总：新旧候选数 `{total_old} → {total_new}`；新旧完整数 `{total_old_complete} → {total_new_complete}`；匹配候选中缩短 `{total_shortened}` 条、变长 `{total_lengthened}` 条、路线改变或新增 `{total_changed}` 条。",
            "",
            "## 逐题详细结果",
            "",
        ]
    )

    for index, row in enumerate(question_rows, 1):
        problem = row["problem"]
        new_manifest_result = row["new_manifest"].get("result")
        if not isinstance(new_manifest_result, Mapping):
            new_manifest_result = {}
        old_manifest_result = row["old_manifest"].get("result")
        if not isinstance(old_manifest_result, Mapping):
            old_manifest_result = {}
        lines.extend(
            [
                f"## {index}. {problem}",
                "",
                f"旧数据文件：[final_dataset.json]({md_path(row['old_dir'] / 'final_dataset.json')})",
                f"新数据文件：[final_dataset.json]({md_path(row['new_dir'] / 'final_dataset.json')})",
                f"旧中间候选日志：[candidates_new.jsonl]({md_path(row['old_dir'] / 's' / 'r' / 'compute' / 'candidates_new.jsonl')})",
                f"新中间候选日志：[candidates_new.jsonl]({md_path(row['new_dir'] / 's' / 'r' / 'compute' / 'candidates_new.jsonl')})",
                "",
                f"旧批次耗时：`{seconds(row['old_time'])}`；新批次耗时：`{seconds(row['new_time'])}`；变化：`{row['time_delta_pct']}`。",
                f"最终候选数：`{row['old_count']} → {row['new_count']}`；reasoning 完整数：`{row['old_complete']} → {row['new_complete']}`；链路缩短：`{row['shortened']}`；链路变长：`{row['lengthened']}`；路线改变或新增：`{row['changed']}`。",
                f"原始候选缓存：`{row['old_raw_candidate_count']} → {row['new_raw_candidate_count']}`；新批次 render 图像：`{row['new_render_count']}` 张。",
                f"新批次状态：`{row['new_manifest'].get('status', '-')}`；新候选发现耗时：`{new_manifest_result.get('elapsed_seconds', '-')}`。",
                "",
                "### DSL 表达式",
                "",
                "```text",
                row["dsl"].strip(),
                "```",
                "",
                "### 逐候选前后对比与新 reasoning",
                "",
            ]
        )
        by_key = old_match_map(row["old_samples"])
        used: set[int] = set()
        for candidate_index, new_sample in enumerate(row["new_samples"], 1):
            old_sample = match_old_sample(new_sample, by_key, used)
            new_chain = chain(new_sample)
            old_chain = chain(old_sample) if old_sample is not None else ()
            b_text = ", ".join(b_goals(new_sample)) or "-"
            quality = new_sample.get("reasoning_quality")
            if isinstance(quality, Mapping):
                quality_text = (
                    f"complete={quality.get('complete')}, "
                    f"expected_goals={len(quality.get('expected_goals') or ())}, "
                    f"rendered_goals={len(quality.get('rendered_goals') or ())}, "
                    f"missing_goals={len(quality.get('missing_goals') or ())}"
                )
            else:
                quality_text = "-"
            lines.extend(
                [
                    f"#### 候选 {candidate_index}：`{sample_id(new_sample) or '-'}`",
                    "",
                    f"- 类型：`{new_sample.get('type', 'compute')}`",
                    f"- A：`{goal(new_sample)}`",
                    f"- B：`{b_text}`",
                    f"- 教学 chain：`{' -> '.join(new_chain)}`",
                    f"- 教学 chain 节点数：`{len(new_chain)}`；修改前：`{len(old_chain) if old_sample is not None else '-'}`",
                    f"- 实际 provenance_chain：`{' -> '.join(provenance_chain(new_sample))}`",
                    f"- 教学链深度：`{new_sample.get('chain_depth', len(new_chain) - 1)}`",
                    f"- 难度深度（教学 chain 节点数−折算转换数）：`{new_sample.get('difficulty_depth', '-')}`（{new_sample.get('difficulty_chain_node_count', len(new_chain))}−{new_sample.get('discounted_transition_count', 0)}）",
                    f"- reasoning 质量：`{quality_text}`",
                    f"- SFT 资格：`{new_sample.get('sft_eligible', '-')}`",
                    f"- 前后比较：{candidate_change_line(new_sample, old_sample)}",
                ]
            )
            if old_sample is not None:
                lines.extend(
                    [
                        f"- 修改前 chain：`{' -> '.join(old_chain)}`",
                        f"- 修改前 provenance_chain：`{' -> '.join(provenance_chain(old_sample))}`",
                    ]
                )
            lines.extend(
                [
                    "",
                    "自然语言 reasoning：",
                    "",
                    "```text",
                    str(
                        new_sample.get("reasoning_text")
                        or new_sample.get("teaching_reasoning_text")
                        or "（没有落盘 reasoning 文本）"
                    ).strip(),
                    "```",
                    "",
                ]
            )
        if not row["new_samples"]:
            lines.extend(["本题新批次没有最终 A/B 候选。", ""])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--problems-file", type=Path, default=None)
    parser.add_argument("--new-run-id", required=True)
    parser.add_argument(
        "--old-run-id",
        default=None,
        help="Optional single baseline run id used for every problem in the comparison.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_report(
        input_root=args.input_root.resolve(),
        problem_ids=load_problem_ids(args.problems_file),
        new_run_id=args.new_run_id,
        output_path=args.output.resolve(),
        old_run_id=args.old_run_id,
    )
    print(json.dumps({"status": "written", "output": str(args.output.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
