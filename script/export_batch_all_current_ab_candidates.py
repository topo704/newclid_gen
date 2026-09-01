"""Export all formal A/B samples currently available for one hybrid batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def family_for(problem_dir: Path, input_root: Path) -> str:
    relative = problem_dir.relative_to(input_root).parts
    return relative[0] if len(relative) >= 3 else problem_dir.parent.name


def fenced(value: str, language: str = "text") -> list[str]:
    return [f"```{language}", value.rstrip(), "```"]


def formal_samples(input_root: Path, run_id: str) -> tuple[int, list[dict[str, Any]]]:
    """Scan run directories in the original batch selection order.

    The batch's live progress file is intentionally not used: after a resume
    it may temporarily list only the already-reused prefix, while earlier
    completed run directories remain valid formal data.
    """

    selection_path = input_root / f"_batch_{run_id}" / "selection.json"
    selection = read_json(selection_path)
    if not isinstance(selection, list):
        raise ValueError(f"invalid selection: {selection_path}")
    by_key = {
        (family_for(dsl.parent, input_root), dsl.parent.name): dsl.parent
        for dsl in input_root.rglob("final_problem.dsl")
    }
    rows: list[dict[str, Any]] = []
    for entry in selection:
        if not isinstance(entry, dict):
            continue
        family = str(entry.get("family") or "")
        problem = str(entry.get("problem") or "")
        problem_dir = by_key.get((family, problem))
        if problem_dir is None:
            continue
        run_dir = problem_dir / run_id
        manifest_path = run_dir / "manifest.json"
        dataset_path = run_dir / "final_dataset.json"
        if not manifest_path.is_file() or not dataset_path.is_file():
            continue
        manifest = read_json(manifest_path)
        if (
            manifest.get("status") != "complete"
            or manifest.get("quality_status") != "complete"
        ):
            continue
        samples = read_json(dataset_path).get("samples") or []
        if samples:
            rows.append(
                {
                    "family": family,
                    "problem": problem,
                    "dsl": (problem_dir / "final_problem.dsl").read_text(encoding="utf-8-sig"),
                    "samples": samples,
                }
            )
    return len(selection), rows


def render(run_id: str, total: int, rows: list[dict[str, Any]]) -> str:
    candidate_count = sum(len(row["samples"]) for row in rows)
    lines = [
        f"# {run_id}：当前已产生的全部 A/B 候选",
        "",
        "这是运行中快照：仅收录当前已正式完成（`manifest.status=complete`、"
        "`quality_status=complete`）且已有候选的题目；仍在运行或超时的题目未纳入。",
        "",
        f"- 批次题目总数：{total}",
        f"- 已收录题目数：{len(rows)}",
        f"- 已收录 A/B 候选数：{candidate_count}",
        "",
    ]
    for number, row in enumerate(rows, 1):
        lines.extend([
            f"## {number}. {row['family']}\\{row['problem']}",
            "",
            "### 题干 DSL",
            "",
            *fenced(row["dsl"]),
            "",
            f"### A/B 候选（{len(row['samples'])} 个）",
            "",
        ])
        for index, sample in enumerate(row["samples"], 1):
            b_goals = sample.get("b_goals") or []
            chain = sample.get("dataset_dependency_chain") or sample.get("chain") or []
            reasoning = str(
                sample.get("teaching_reasoning_text")
                or sample.get("reasoning_text")
                or "（未导出 reasoning 文本）"
            )
            lines.extend([
                f"#### 候选 {index}: `{sample.get('id', '-')}`（{sample.get('type', '-') }）",
                "",
                f"- A：`{sample.get('a_goal', '-')}`",
                f"- B：{', '.join(f'`{goal}`' for goal in b_goals) if b_goals else '-'}",
                "",
                "**教学 chain**",
                "",
                *fenced("\n".join(str(step) for step in chain)),
                "",
                "**自然语言 reasoning**",
                "",
                reasoning,
                "",
            ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    total, rows = formal_samples(args.input_root, args.run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(args.run_id, total, rows), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "problems": len(rows),
        "candidates": sum(len(row["samples"]) for row in rows),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
