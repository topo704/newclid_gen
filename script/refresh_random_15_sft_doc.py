from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path("/home/kairos/Code/DSL_Final")
RUN_ID = "hybrid_doc15_structural_pareto_gate_v2_20260904"
RUN_OVERRIDES = {
    ("GeoLaux", "326_1_1"): "hybrid_premise_midpoint_reasoning_v2_20260904",
    ("GeoQA", "geoqa_6695"): "hybrid_geoqa6695_angle_anchor_tan_v15_20260904",
    ("GeoQA", "geoqa_8610"): "hybrid_geoqa8610_angle_render_v3_20260905",
}
SELECTION = ROOT / "doc/random_15_regression_selection_20260904.json"
OUTPUT = ROOT / "doc/random_10_sft_accepted_problems_20260904.md"


def problem_dir(family: str, problem: str) -> Path:
    for split in ("normal", "addaux"):
        path = ROOT / family / split / problem
        if path.exists():
            return path
    raise FileNotFoundError(f"problem directory not found: {family}/{problem}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def classify(sample: dict[str, Any]) -> str:
    chain = [str(item) for item in sample.get("chain") or ()]
    has_prove = any(item.startswith("prove ") for item in chain) or sample.get("type") == "prove"
    has_compute = any("compute" in item for item in chain) or sample.get("type") == "compute"
    if has_prove and has_compute:
        return "prove+compute"
    if has_prove:
        return "prove-only"
    return "compute-only"


def rejection_reasons(sample: dict[str, Any]) -> list[str]:
    quality = sample.get("reasoning_quality") or {}
    reasons: list[str] = []
    checks = (
        ("cycle_detected", "教学依赖存在循环"),
        ("missing_goals", "缺少教学节点"),
        ("evidence_missing_goals", "教学证据缺失"),
        ("evidence_unresolved_goals", "教学证据未解析"),
        ("generic_reasoning_goals", "自然语言模板过于泛化"),
        ("missing_formula_inputs", "公式输入未物化"),
        ("unbound_teaching_goals", "教学节点未绑定"),
        ("invalid_nonlocal_angle_relations", "角关系不满足局部几何约束"),
        ("unsafe_structural_proofs", "结构证明未经严格验证"),
        ("unclosed_structural_actions", "结构证明链未闭合"),
        ("formula_output_direction_mismatches", "公式不包含所声明的输出目标"),
        ("representation_lift_without_bridge", "表示提升缺少显式转换桥"),
        ("angle_value_anchor_missing", "角度计算缺少数值锚点"),
        ("internal_reasoning_labels", "自然语言泄漏求解器内部标签"),
    )
    for key, text in checks:
        if quality.get(key):
            reasons.append(text)
    status = str(quality.get("difficulty_metric_status") or "")
    if status and status != "ok":
        reasons.append(f"难度指标状态为 {status}")
    return list(dict.fromkeys(reasons)) or ["未通过严格 SFT reasoning 门控"]


def render_metric(sample: dict[str, Any]) -> list[str]:
    metrics = sample.get("teaching_depth_metrics") or {}
    chain = sample.get("chain") or ()
    fields = (
        ("实际展示的教学 chain 节点数", len(chain)),
        ("teaching_chain_node_count", metrics.get("teaching_chain_node_count")),
        ("difficulty_depth", sample.get("difficulty_depth", metrics.get("difficulty_depth"))),
        ("raw_depth", sample.get("raw_teaching_depth", metrics.get("raw_depth"))),
        ("discounted_transition_count", sample.get("discounted_transition_count", metrics.get("discounted_transition_count"))),
        ("metric_name", sample.get("difficulty_metric", metrics.get("metric_name"))),
        ("指标状态", metrics.get("status", "missing")),
    )
    rows = ["| 指标 | 值 |", "| --- | ---: |"]
    rows.extend(f"| `{name}` | `{value}` |" if name not in {"实际展示的教学 chain 节点数", "指标状态"} else f"| {name} | `{value}` |" for name, value in fields)
    return rows


def main(*, only_family: str = "", only_problem: str = "") -> None:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    problems: list[dict[str, Any]] = []
    for index, item in enumerate(selection, 1):
        family, problem = item["family"], item["problem"]
        base = problem_dir(family, problem)
        run_dir = base / RUN_OVERRIDES.get((family, problem), RUN_ID)
        accepted_payload = json.loads((run_dir / "final_dataset.json").read_text(encoding="utf-8"))
        accepted = list(accepted_payload.get("samples") or ())
        rejected_compute = load_jsonl(run_dir / "final_dataset_sft_rejections.jsonl")
        rejected_prove = load_jsonl(run_dir / "final_dataset_sft_prove_rejections.jsonl")
        rows: list[tuple[dict[str, Any], bool, Path, str]] = []
        rows.extend((sample, True, run_dir / "final_dataset.json", "") for sample in accepted)
        rows.extend((sample, False, run_dir / "final_dataset_sft_rejections.jsonl", "compute") for sample in rejected_compute)
        rows.extend((sample, False, run_dir / "final_dataset_sft_prove_rejections.jsonl", "prove") for sample in rejected_prove)
        problems.append({
            "index": index,
            "group": "原随机 10 题" if index <= 10 else "追加 prove+compute 5 题",
            "family": family,
            "problem": problem,
            "base": base,
            "rows": rows,
            "accepted": accepted,
            "rejected_count": len(rejected_compute) + len(rejected_prove),
        })

    lines = [
        "# 15 道源题及其全部生成数据集",
        "",
        f"- 来源批次：`{RUN_ID}`（15 并发完整回归）",
        "- 前 10 道题为原随机抽样；末尾 5 道为 prove+compute 补充题。",
        "- “全部生成数据集”口径：最终 SFT 接收数据，加上 compute/prove 两类严格门控拒绝 sidecar。",
        "- 本文档已按最新代码重新生成；每道题列出完整 DSL、每个最终数据集的教学 chain、难度指标与自然语言 reasoning。",
        "",
        "## 总索引",
        "",
        "| 序号 | 分组 | 数据族 | 题目 | 全部数据集 | SFT 接收 | SFT 拒绝 | 接收的 prove+compute |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in problems:
        accepted = item["accepted"]
        pc = sum(classify(sample) == "prove+compute" for sample in accepted)
        lines.append(
            f"| {item['index']} | {item['group']} | {item['family']} | {item['problem']} | "
            f"{len(item['rows'])} | {len(accepted)} | {item['rejected_count']} | {pc} |"
        )

    for item in problems:
        dsl_path = item["base"] / "final_problem.dsl"
        dsl = dsl_path.read_text(encoding="utf-8").strip()
        accepted = item["accepted"]
        pc = sum(classify(sample) == "prove+compute" for sample in accepted)
        lines.extend([
            "",
            f"## {item['index']}. {item['family']} / {item['problem']}",
            "",
            f"- 分组：`{item['group']}`",
            f"- 全部最终数据集：`{len(item['rows'])}`；SFT 接收：`{len(accepted)}`；SFT 拒绝：`{item['rejected_count']}`。",
            f"- 其中 SFT 接收的 prove+compute：`{pc}`。",
            f"- DSL 路径：`{dsl_path}`",
            "",
            "### DSL",
            "",
            "```text",
            dsl,
            "```",
            "",
            "### 该题全部生成数据集",
        ])
        for number, (sample, is_accepted, source, rejection_kind) in enumerate(item["rows"], 1):
            chain = [str(goal) for goal in sample.get("chain") or ()]
            b_goals = sample.get("b_goals") or ()
            b_text = ", ".join(f"`{goal}`" for goal in b_goals) if b_goals else "无"
            sample_type = str(sample.get("type") or "unknown")
            status = "**SFT 接收**" if is_accepted else f"**SFT 拒绝（{rejection_kind}）**"
            lines.extend([
                "",
                f"#### 数据集 {number}: `{sample.get('id')}`",
                "",
                f"- A 目标：`{sample.get('a_goal')}`",
                f"- B 目标：{b_text}",
                f"- 原始样本类型：`{sample_type}`；按教学 chain 分类：`{classify(sample)}`",
                f"- SFT 状态：{status}；`sft_eligible={bool(sample.get('sft_eligible'))}`",
                f"- 数据来源：`{source}`",
            ])
            if not is_accepted:
                lines.append(f"- 拒绝原因：{'；'.join(rejection_reasons(sample))}")
            lines.extend(["", "**教学 chain**", ""])
            if chain:
                lines.extend(f"{idx}. `{goal}`" for idx, goal in enumerate(chain, 1))
            else:
                lines.append("（空；该候选未形成合法教学链。）")
            lines.extend(["", "**难度指标**", "", *render_metric(sample)])
            lines.extend([
                "",
                "**自然语言 reasoning（字段：`reasoning_text`）**",
                "",
                "```text",
                str(sample.get("reasoning_text") or ""),
                "```",
            ])

    generated = "\n".join(lines) + "\n"
    if only_family or only_problem:
        selected = [
            item for item in problems
            if item["family"] == only_family and item["problem"] == only_problem
        ]
        if len(selected) != 1:
            raise ValueError(
                f"expected one selected problem, got {len(selected)}: "
                f"{only_family}/{only_problem}"
            )
        item = selected[0]
        index = int(item["index"])
        section_start = f"## {index}. {only_family} / {only_problem}\n"
        next_section = f"\n## {index + 1}. "
        generated_start = generated.index(section_start)
        generated_end = generated.find(next_section, generated_start)
        if generated_end < 0:
            generated_end = len(generated)
        replacement = generated[generated_start:generated_end].rstrip() + "\n"

        existing = OUTPUT.read_text(encoding="utf-8")
        existing_start = existing.index(section_start)
        existing_end = existing.find(next_section, existing_start)
        if existing_end < 0:
            existing_end = len(existing)
        existing = existing[:existing_start] + replacement + existing[existing_end:]

        generated_index_row = next(
            line for line in generated.splitlines()
            if line.startswith(f"| {index} |")
        )
        existing = re.sub(
            rf"^\| {index} \|.*$",
            generated_index_row,
            existing,
            count=1,
            flags=re.MULTILINE,
        )
        OUTPUT.write_text(existing, encoding="utf-8")
    else:
        OUTPUT.write_text(generated, encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "problem_count": len(problems),
        "dataset_count": sum(len(item["rows"]) for item in problems),
        "accepted_count": sum(len(item["accepted"]) for item in problems),
        "rejected_count": sum(item["rejected_count"] for item in problems),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-family", default="")
    parser.add_argument("--only-problem", default="")
    arguments = parser.parse_args()
    main(
        only_family=arguments.only_family,
        only_problem=arguments.only_problem,
    )
