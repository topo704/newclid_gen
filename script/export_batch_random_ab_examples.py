"""Export a reproducible random review set from a running hybrid batch.

Each selected problem contributes its source DSL and every formal A/B sample,
including the persisted teaching chain and teaching-aligned reasoning text.
By default only completed problems with at least one formal sample are
eligible.  Review refreshes may opt in to include completed zero-sample
problems, so a fixed test selection is never silently shortened.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _fenced(value: str, language: str = "text") -> list[str]:
    return [f"```{language}", value.rstrip(), "```"]


def _markdown(*, run_id: str, seed: int, progress: dict[str, Any], selected: list[dict[str, Any]]) -> str:
    counts = Counter(str(item.get("status") or "unknown") for item in progress.get("results") or ())
    candidate_count = sum(len(item["samples"]) for item in selected)
    lines = [
        f"# {run_id}：随机 10 题 A/B 候选审阅",
        "",
        "## 当前批次快照",
        "",
        f"- 批次进度：{progress.get('completed', 0)}/{progress.get('total', 0)}",
        f"- 状态：完成 {counts['complete']}，超时 {counts['timeout']}，失败 {counts['failed']}",
        f"- 抽样范围：已完成且含正式 A/B 候选的题目；固定随机种子 `{seed}`",
        f"- 本次抽取：{len(selected)} 题，合计 {candidate_count} 个候选",
        "",
    ]
    for index, item in enumerate(selected, 1):
        lines.extend([
            f"## {index}. {item['family']}\\{item['problem']}",
            "",
            "### 题干 DSL",
            "",
            *_fenced(item["dsl"], "text"),
            "",
            f"### A/B 候选（{len(item['samples'])} 个）",
            "",
        ])
        for sample_index, sample in enumerate(item["samples"], 1):
            b_goals = sample.get("b_goals") or ()
            chain = sample.get("chain") or ()
            reasoning = str(sample.get("teaching_reasoning_text") or sample.get("reasoning_text") or "（未导出 reasoning 文本）")
            lines.extend([
                f"#### 候选 {sample_index}: `{sample.get('id', '-')}`（{sample.get('type', '-') }）",
                "",
                f"- A：`{sample.get('a_goal', '-')}`",
                f"- B：{', '.join(f'`{goal}`' for goal in b_goals) if b_goals else '-'}",
                "",
                "**教学 chain**",
                "",
                *_fenced("\n".join(str(step) for step in chain)),
                "",
                "**自然语言 reasoning**",
                "",
                reasoning,
                "",
            ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument(
        "--include-empty",
        action="store_true",
        help="Include completed problems with zero formal A/B samples.",
    )
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=None,
        help=(
            "Optional fixed FAMILY\\\\PROBLEM list, one entry per line. "
            "When supplied, preserve this review selection instead of "
            "drawing a new seeded random sample."
        ),
    )
    parser.add_argument(
        "--dataset-override",
        action="append",
        default=[],
        metavar="FAMILY\\PROBLEM=FINAL_DATASET_JSON",
        help=(
            "Replace one selected problem's final dataset for a review refresh "
            "without mutating the original batch output. May be repeated."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset_overrides: dict[str, Path] = {}
    for raw in args.dataset_override:
        key, separator, value = str(raw).partition("=")
        if not separator or not key.strip() or not value.strip():
            raise SystemExit(
                "--dataset-override must be FAMILY\\PROBLEM=FINAL_DATASET_JSON"
            )
        path = Path(value.strip())
        if not path.is_file():
            raise SystemExit(f"override dataset does not exist: {path}")
        dataset_overrides[key.strip().casefold()] = path

    progress_path = args.input_root / f"_batch_{args.run_id}" / "progress.json"
    progress = _read_json(progress_path)
    eligible: list[dict[str, Any]] = []
    for result in progress.get("results") or ():
        if result.get("status") != "complete":
            continue
        run_dir = Path(str(result.get("output_dir") or ""))
        dataset_path = run_dir / "final_dataset.json"
        source_dsl = run_dir.parent / "final_problem.dsl"
        if not dataset_path.is_file() or not source_dsl.is_file():
            continue
        override_key = f"{result.get('family') or ''}\\{result.get('problem') or ''}".casefold()
        dataset = _read_json(dataset_overrides.get(override_key, dataset_path))
        samples = dataset.get("samples") or ()
        if not samples and not args.include_empty:
            continue
        eligible.append({
            "family": str(result.get("family") or ""),
            "problem": str(result.get("problem") or ""),
            "dsl": source_dsl.read_text(encoding="utf-8-sig"),
            "samples": samples,
        })
    if args.selection_file is not None:
        if not args.selection_file.is_file():
            raise SystemExit(f"selection file does not exist: {args.selection_file}")
        requested = [
            line.strip()
            for line in args.selection_file.read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        by_key = {
            f"{item['family']}\\{item['problem']}".casefold(): item
            for item in eligible
        }
        missing = [key for key in requested if key.casefold() not in by_key]
        if missing:
            raise SystemExit(
                "fixed selection is unavailable in this batch: " + ", ".join(missing)
            )
        selected = [by_key[key.casefold()] for key in requested]
    else:
        if len(eligible) < args.count:
            raise SystemExit(f"only {len(eligible)} eligible problems; requested {args.count}")
        random.Random(args.seed).shuffle(eligible)
        selected = eligible[:args.count]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        _markdown(run_id=args.run_id, seed=args.seed, progress=progress, selected=selected) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "selected_problems": len(selected),
        "selected_candidates": sum(len(item["samples"]) for item in selected),
        "eligible_problems": len(eligible),
        "selection": [{"family": item["family"], "problem": item["problem"]} for item in selected],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
