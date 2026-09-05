from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a detailed Markdown review for selected hybrid datasets."
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--run-override",
        action="append",
        default=[],
        metavar="FAMILY/PROBLEM=RUN_ID",
        help="Use a different completed run for one selected problem.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples-per-problem", type=int, default=10)
    return parser.parse_args()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_overrides(values: list[str]) -> dict[tuple[str, str], str]:
    overrides: dict[tuple[str, str], str] = {}
    for raw in values:
        key, separator, run_id = str(raw).partition("=")
        family, slash, problem = key.partition("/")
        if not separator or not slash or not family or not problem or not run_id:
            raise ValueError(
                "--run-override must use FAMILY/PROBLEM=RUN_ID"
            )
        overrides[(family, problem)] = run_id
    return overrides


def _display(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("display") or value.get("text") or value)
    return str(value)


def _find_problem_dir(input_root: Path, family: str, problem: str) -> Path | None:
    family_root = input_root / family
    if not family_root.is_dir():
        return None
    for category in sorted(family_root.iterdir()):
        candidate = category / problem
        if candidate.is_dir() and (candidate / "final_problem.dsl").is_file():
            return candidate
    return None


def _sample_reasoning(sample: dict[str, Any]) -> str:
    return str(
        sample.get("reasoning_text")
        or sample.get("teaching_reasoning_text")
        or sample.get("provenance_reasoning_text")
        or ""
    ).strip()


def _sample_chain(sample: dict[str, Any]) -> str:
    return str(
        (
            sample.get("teaching_proof_chain_display")
            if sample.get("type") == "prove"
            else None
        )
        or sample.get("dataset_dependency_chain_display")
        or sample.get("chain_display")
        or " -> ".join(str(item) for item in sample.get("chain") or ())
        or ""
    ).strip()


def _difficulty_depth(sample: dict[str, Any]) -> Any:
    if sample.get("difficulty_depth") is not None:
        return sample["difficulty_depth"]
    metrics = sample.get("teaching_depth_metrics")
    if isinstance(metrics, dict) and metrics.get("difficulty_depth") is not None:
        return metrics["difficulty_depth"]
    return sample.get("chain_depth", "-")


def _sft_rejection_reason(sample: dict[str, Any]) -> str:
    quality = sample.get("reasoning_quality")
    if not isinstance(quality, dict):
        return "未记录结构化门控原因"
    labels = {
        "missing_goals": "缺少教学节点",
        "evidence_missing_goals": "节点缺少证据",
        "evidence_unresolved_goals": "证据未解析",
        "generic_reasoning_goals": "推理文本过于泛化",
        "missing_formula_inputs": "公式输入未覆盖",
        "unbound_teaching_goals": "教学节点未绑定",
        "invalid_nonlocal_angle_relations": "角关系非局部或未证明",
        "unsafe_structural_proofs": "结构证明含数值检查或未验证前提",
    }
    reasons = [label for key, label in labels.items() if quality.get(key)]
    return "；".join(reasons) if reasons else "未记录结构化门控原因"


def _sft_filter_summary(payload: dict[str, Any], run_dir: Path) -> tuple[int, int]:
    """Return accepted and rejected SFT sample counts for one final dataset.

    ``final_dataset.json`` contains only accepted samples after the SFT filter;
    rejected rows, when present, are recorded separately.  Reading both keeps
    the review document honest about samples that were generated but excluded.
    """
    samples = [item for item in payload.get("samples") or () if isinstance(item, dict)]
    accepted = sum(bool(sample.get("sft_eligible")) for sample in samples)
    filter_info = payload.get("sft_filter")
    rejected = 0
    if isinstance(filter_info, dict):
        try:
            rejected = int(filter_info.get("rejected_compute_count") or 0)
        except (TypeError, ValueError):
            rejected = 0
    for filename, additive in (
        ("final_dataset_sft_rejections.jsonl", False),
        ("final_dataset_sft_prove_rejections.jsonl", True),
    ):
        rejection_path = run_dir / filename
        if rejection_path.is_file():
            try:
                count = sum(
                    1
                    for line in rejection_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
                rejected = rejected + count if additive else max(rejected, count)
            except OSError:
                pass
    return accepted, rejected


def _write_report(args: argparse.Namespace) -> tuple[int, int]:
    selection = _read_json(args.selection)
    if not isinstance(selection, list):
        raise ValueError("selection must be a JSON list")
    max_samples = max(1, int(args.max_samples_per_problem))
    run_overrides = _run_overrides(args.run_override)
    sections: list[str] = []
    completed = 0
    total_samples = 0

    for index, entry in enumerate(selection, 1):
        if not isinstance(entry, dict):
            continue
        family = str(entry.get("family") or "").strip()
        problem = str(entry.get("problem") or "").strip()
        problem_dir = _find_problem_dir(args.input_root, family, problem)
        selected_run_id = run_overrides.get((family, problem), args.run_id)
        run_dir = problem_dir / selected_run_id if problem_dir is not None else None
        dataset_path = run_dir / "final_dataset.json" if run_dir is not None else None
        if dataset_path is None or not dataset_path.is_file():
            sections.append(
                f"## {index}. {family}\\{problem}\n\n"
                "**状态：尚未完成，待后续补加。**\n"
            )
            continue

        payload = _read_json(dataset_path)
        samples = [item for item in payload.get("samples") or () if isinstance(item, dict)]
        raw_count = len(samples)
        sft_accepted, sft_rejected = _sft_filter_summary(payload, run_dir)
        diagnostic_rejections = False
        if not samples and sft_rejected:
            rejection_path = run_dir / "final_dataset_sft_rejections.jsonl"
            if rejection_path.is_file():
                try:
                    samples = [
                        json.loads(line)
                        for line in rejection_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    samples = [item for item in samples if isinstance(item, dict)]
                    diagnostic_rejections = bool(samples)
                except (OSError, json.JSONDecodeError):
                    samples = []
        samples = samples[:max_samples]
        completed += 1
        total_samples += len(samples)
        dsl = (problem_dir / "final_problem.dsl").read_text(encoding="utf-8").strip()
        section: list[str] = [
            f"## {index}. {family}\\{problem}",
            "",
            f"- 运行状态：`complete`",
            f"- 原始最终样本数：`{raw_count}`",
            f"- SFT 接收：`{sft_accepted}`；SFT 拒绝：`{sft_rejected}`",
            f"- 本文纳入样本数：`{len(samples)}`（每题上限 `{max_samples}`）",
            *(
                ["- 本节样本为 SFT 拒绝诊断样本，用于保留最新教学链和拒绝原因。"]
                if diagnostic_rejections
                else []
            ),
            "",
            "### DSL",
            "",
            "```text",
            dsl,
            "```",
            "",
        ]
        for sample_index, sample in enumerate(samples, 1):
            b_goals = sample.get("b_goals") or sample.get("b_goal") or []
            if not isinstance(b_goals, list):
                b_goals = [b_goals]
            section.extend(
                [
                    f"### 样本 {sample_index}: `{sample.get('id', '-')}`",
                    "",
                    f"- 类型：`{sample.get('type', '-')}`",
                    f"- 候选 A：`{_display(sample.get('a_goal', '-'))}`",
                    f"- 候选 B：`{'; '.join(_display(item) for item in b_goals) or '-'}`",
                    f"- 教学 Chain：`{_sample_chain(sample) or '-'}`",
                    f"- difficulty_depth：`{_difficulty_depth(sample)}`",
                    f"- SFT 接收：`{'是' if sample.get('sft_eligible') else '否'}`",
                    *(
                        [f"- SFT 拒绝原因：{_sft_rejection_reason(sample)}"]
                        if not sample.get("sft_eligible")
                        else []
                    ),
                    "",
                    "#### 自然语言 reasoning",
                    "",
                    "```text",
                    _sample_reasoning(sample) or "（无）",
                    "```",
                    "",
                ]
            )
        sections.append("\n".join(section))

    pending = len(selection) - completed
    header = [
        f"# Hybrid Review Dataset Summary ({args.run_id})",
        "",
        f"生成时间：`{datetime.now().isoformat(timespec='seconds')}`",
        "",
        f"完成进度：`{completed}/{len(selection)}` 道题；当前汇总样本数：`{total_samples}`",
        "",
        f"说明：每道题最多纳入 `{max_samples}` 个样本；剩余 `{pending}` 道题完成后补加到本文档。",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(header + sections) + "\n", encoding="utf-8")
    return completed, total_samples


def main() -> None:
    args = _parse_args()
    completed, total_samples = _write_report(args)
    print(
        json.dumps(
            {
                "completed_problems": completed,
                "total_samples_in_report": total_samples,
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
