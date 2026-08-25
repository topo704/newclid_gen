from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def _iter_probe_result_paths(roots: Iterable[Path]) -> Iterable[Path]:
    for root in roots:
        if root.is_file() and root.name == "probe_results.jsonl":
            yield root
        elif root.is_dir():
            yield from root.rglob("probe_results.jsonl")


def _load_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                yield {
                    "_parse_error": True,
                    "_path": str(path),
                    "_line_no": line_no,
                    "_raw": line[:500],
                }
                continue
            row["_path"] = str(path)
            row["_line_no"] = line_no
            yield row


def _problem_from_probe_path(path: Path) -> str:
    parts = path.parts
    if "states" in parts:
        idx = parts.index("states")
        if idx >= 1:
            return str(Path(*parts[:idx]))
    return str(path.parent)


def _candidate_text(row: dict[str, Any]) -> str:
    tokens = row.get("candidate_tokens") or ()
    if isinstance(tokens, list):
        return " ".join(str(item) for item in tokens)
    return str(tokens)


def summarize_probe_fallback(paths: Iterable[Path], *, max_examples: int) -> dict[str, Any]:
    probe_paths = sorted(set(_iter_probe_result_paths(paths)))
    status_counts: Counter[str] = Counter()
    predicate_counts: Counter[str] = Counter()
    predicate_status_counts: Counter[str] = Counter()
    fast_reason_counts: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    fallback_proved_examples: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []

    for probe_path in probe_paths:
        problem_dir = _problem_from_probe_path(probe_path)
        state_id = probe_path.parent.parent.name if probe_path.parent.name == "prove" else ""
        for row in _load_jsonl(probe_path):
            if row.get("_parse_error"):
                totals["parse_errors"] += 1
                if len(parse_errors) < max_examples:
                    parse_errors.append(row)
                continue

            tokens = row.get("candidate_tokens") or []
            predicate = str(tokens[0]) if tokens else "unknown"
            status = str(row.get("status") or "unknown")
            debug = row.get("debug") if isinstance(row.get("debug"), dict) else {}

            totals["rows"] += 1
            status_counts[status] += 1
            predicate_counts[predicate] += 1
            predicate_status_counts[f"{predicate}:{status}"] += 1
            if debug.get("fast_probe_attempted"):
                totals["fast_probe_attempted"] += 1
            if debug.get("fast_probe_solved"):
                totals["fast_probe_solved"] += 1
            if debug.get("fallback_after_fast_probe"):
                totals["fallback_after_fast_probe"] += 1
            if debug.get("fast_probe_failed_but_fallback_proved"):
                totals["fast_probe_failed_but_fallback_proved"] += 1
                if len(fallback_proved_examples) < max_examples:
                    fallback_proved_examples.append(
                        {
                            "problem_dir": problem_dir,
                            "state_id": state_id,
                            "candidate": _candidate_text(row),
                            "status": status,
                            "fast_probe_reason": debug.get("fast_probe_reason"),
                            "target_expr": row.get("target_expr"),
                            "probe_results_path": str(probe_path),
                        }
                    )
            reason = debug.get("fast_probe_reason")
            if reason:
                fast_reason_counts[str(reason)] += 1

    return {
        "probe_results_file_count": len(probe_paths),
        "totals": dict(totals),
        "status_counts": dict(status_counts),
        "predicate_counts": dict(predicate_counts),
        "predicate_status_counts": dict(predicate_status_counts),
        "fast_probe_reason_counts": dict(fast_reason_counts),
        "fallback_proved_examples": fallback_proved_examples,
        "parse_errors": parse_errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize global fast-probe coverage and cases where the fallback "
            "length closure proved a candidate."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Run directories, problem directories, or probe_results.jsonl files.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=30,
        help="Maximum examples to include for fallback-proved and parse-error rows.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            summarize_probe_fallback(args.paths, max_examples=args.max_examples),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
