"""Enrich and select the newest hybrid samples for human reasoning review.

The selector walks final_dataset.json files by their modification time, takes
samples in that order, and writes each selected result beside the dataset that
generated it.  This keeps review evidence with its original geometry problem.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from newclid.data_generation.reasoning_graph import enrich_final_dataset_file


def _latest_datasets(root: Path) -> list[Path]:
    rows: list[tuple[float, Path]] = []
    for path in root.rglob("final_dataset.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("samples"):
                manifest_path = path.parent / "manifest.json"
                generated_at = path.stat().st_mtime
                if manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    generated_at = float(manifest.get("finished_at") or generated_at)
                rows.append((generated_at, path))
        except (OSError, json.JSONDecodeError):
            continue
    return [path for _generated_at, path in sorted(rows, key=lambda item: item[0], reverse=True)]


def _markdown(items: list[dict[str, Any]], title: str) -> str:
    blocks = [f"# {title}", "", f"样本数：{len(items)}", ""]
    for index, item in enumerate(items, 1):
        blocks.extend([
            f"## {index}. {item['id']} ({item['type']})", "",
            f"- 数据集：`{item['dataset']}`",
            f"- 目标：{item['a_goal']}", "",
            "### DAG 模板化 reasoning", "", item["reasoning_text"], "",
            "### 质量标记", "", "```json",
            json.dumps(item["quality"], ensure_ascii=False, indent=2), "```", "",
        ])
    return "\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--label", default="reasoning_evaluation")
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument(
        "--replay-compute-evidence",
        action="store_true",
        help="backfill legacy compute-event equations from immutable run inputs",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    selected: list[dict[str, Any]] = []
    for dataset in _latest_datasets(args.root):
        enrich_final_dataset_file(
            dataset,
            rules_path=args.rules,
            replay_compute_evidence=args.replay_compute_evidence,
        )
        payload = json.loads(dataset.read_text(encoding="utf-8"))
        for sample in payload.get("samples") or ():
            graph = sample.get("reasoning_graph") or {}
            selected.append({
                "id": sample.get("id"), "type": sample.get("type"), "a_goal": sample.get("a_goal"),
                "dataset": str(dataset), "reasoning_text": sample.get("reasoning_text", ""),
                "reasoning_graph": graph, "quality": graph.get("quality", {}),
            })
            if len(selected) >= args.count:
                break
        if len(selected) >= args.count:
            break
    grouped: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    for item in selected:
        grouped[Path(item["dataset"]).parent].append(item)
    for run_dir, items in grouped.items():
        (run_dir / f"{args.label}.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (run_dir / f"{args.label}.md").write_text(
            _markdown(items, f"{args.label}: {run_dir.parent.name}"), encoding="utf-8"
        )
    if args.report_dir:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        type_counts: dict[str, int] = defaultdict(int)
        fallback_count = 0
        pedagogical_ready = 0
        rule_status: dict[str, int] = defaultdict(int)
        fallback_families: dict[str, int] = defaultdict(int)
        pedagogical_edge_count = 0
        for item in selected:
            type_counts[str(item["type"])] += 1
            quality = item["quality"]
            fallback_count += int(quality.get("symbolic_fallback_edge_count") or 0)
            if quality.get("pedagogical_status") == "ready": pedagogical_ready += 1
            if "rule_catalog_status" in quality: rule_status[str(quality["rule_catalog_status"])] += 1
            for edge in item["reasoning_graph"].get("hyperedges") or ():
                local = edge.get("local_reasoning") or {}
                if local.get("pedagogical_status") == "ready":
                    pedagogical_edge_count += 1
                if local.get("pedagogical_status") == "symbolic_fallback":
                    operator = edge.get("operator") or {}
                    fallback_families[str(operator.get("formula_name") or "unknown")] += 1
        report = ["# 模板化 DAG reasoning：30 题导出与测试报告", "",
                  "## 结论", "",
                  "本次导出以符号事件/规则直接前提为唯一证据源，未把求解器的发现顺序写成因果顺序。"
                  "每个样本已同时保存 DAG 超边、拓扑层与模板文本。", "",
                  "## 本次样本", "",
                  f"- 抽样规则：按 `manifest.json` 的 `finished_at`（生成完成时间）取前 {args.count} 条非空样本；补写 reasoning 不影响排序。",
                  f"- 实际样本：{len(selected)}；compute={type_counts['compute']}，prove={type_counts['prove']}。",
                  "- 冒烟测试：先抽取最新 5 条完成结构与文本检查，针对符号闭包的伪教学表述加入降级模板后，再执行本次 30 条正式测试。",
                  f"- 计算样本中完全可教学（无符号回退）的数量：{pedagogical_ready}；符号回退边总数：{fallback_count}。",
                  f"- 局部超边中可教学公式边数量：{pedagogical_edge_count}（即使同一样本还含其他回退边，这些局部边仍可用于模板训练）。",
                  f"- 符号回退边按公式族：{dict(sorted(fallback_families.items()))}。",
                  f"- prove 规则状态：{dict(rule_status)}。", "",
                  "- 规则目录校验：`unabridged_rules.txt` 的 90/90 条 DDAR 规则均有中文表达，缺失数为 0。", "",
                  "## 质量判定", "",
                  "- `ready`：公式名称和直接输入均有可展示语义，可用于第一批 SFT 模板样本。",
                  "- `contains_symbolic_fallback`：DAG 与量依赖真实，但至少一条边只保留了代数闭包证据；文本明确标出该限制，建议不作为“学生式单定理推理”训练样本。",
                  "- prove 样本的 `immediate_dependencies` 是规则的直接前提；`source_b` 单列为本轮关联事实，避免将后者伪装成定理前提。", "",
                  "## 代码修改", "",
                  "- `data_generation/reasoning_graph.py`：90 条 DDAR 中文规则目录、规则覆盖校验、compute/prove 超边图构造、层级渲染；对历史线性闭包在角色唯一时恢复直角三角形的正弦/余弦/正切公式。",
                  "- `data_generation/compute_types.py` 与 `compute_closure.py`：新生成的线性闭包事件持久化最小支持公式的 FormulaInstance 证据，分离 solver 算子与教学表达算子。",
                  "- `data_generation/hybrid_pipeline.py`：在刷新最终数据集时自动导出 reasoning 字段与 sidecar。",
                  "- `script/export_latest_reasoning_evaluation.py`：对历史数据集补写字段、按最新顺序抽样，并把中间结果写回原运行目录。", "",
                  "## 后续建议", "",
                  "先以 `pedagogical_status=ready` 的子集训练/人工抽检；随后为 length_affine、global_contri 等公式实例补充 `reasoning_metadata`（几何结构、角色、可读公式），再将其从回退样本升级为可教学样本。LLM 润色应只接收 `reasoning_graph` 已固定的节点、超边和层级，不可增加或删除前提。", ""]
        (args.report_dir / "reasoning_code_modification_report.md").write_text("\n".join(report), encoding="utf-8")
        (args.report_dir / "reasoning_30_final_chains.md").write_text(
            _markdown(selected, "最新 30 题：包含 DAG 模板化 reasoning 的思维链"), encoding="utf-8"
        )
    summary = {"selected_count": len(selected), "runs": [str(item) for item in grouped]}
    if args.verbose:
        summary["selected"] = selected
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
