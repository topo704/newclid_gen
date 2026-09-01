from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.data_generation.hybrid_pipeline import refresh_final_dataset_file  # noqa: E402
from newclid.data_generation.reasoning_graph import enrich_final_dataset_file  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Refresh final/partial hybrid dataset json/md chain displays using "
            "mounted-state reasoning dependencies."
        )
    )
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help=(
            "Directory to scan recursively for final_dataset.json and "
            "partial_final_dataset.json files."
        ),
    )
    parser.add_argument(
        "--final-only",
        action="store_true",
        help="Only rewrite final_dataset.json files; skip partial_final_dataset.json.",
    )
    parser.add_argument(
        "--include-running",
        action="store_true",
        help=(
            "Also rewrite non-partial runs whose manifest status is not complete. "
            "Partial datasets are refreshed regardless of manifest status."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Include one result row per dataset json in stdout.",
    )
    parser.add_argument(
        "--reasoning-only",
        action="store_true",
        help=(
            "Only rebuild auditable reasoning graphs and natural-language "
            "reasoning from persisted logs; do not reselect candidates."
        ),
    )
    parser.add_argument(
        "--reselect-candidates",
        action="store_true",
        help=(
            "Rebuild the final compute A/B set from persisted candidate JSONL "
            "files before refreshing reasoning; does not rerun the solver."
        ),
    )
    parser.add_argument(
        "--check-reasoning",
        action="store_true",
        help=(
            "After a reasoning-only refresh, report and fail if any compute "
            "sample has a missing subgoal, missing evidence, or unresolved "
            "evidence source."
        ),
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    names = ["final_dataset.json"]
    if not args.final_only:
        names.append("partial_final_dataset.json")
    paths = sorted(
        {
            path.resolve()
            for name in names
            for path in args.root.resolve().rglob(name)
        }
    )
    if args.limit is not None:
        paths = paths[: args.limit]

    rows = []
    rules_path = ROOT / "default_configs" / "unabridged_rules.txt"
    for path in paths:
        try:
            if args.reasoning_only and args.reselect_candidates:
                raise ValueError("--reasoning-only cannot be combined with --reselect-candidates")
            if args.reasoning_only:
                result = enrich_final_dataset_file(path, rules_path=rules_path)
                rows.append(
                    {
                        "path": str(path),
                        "status": "reasoning_refreshed",
                        "sample_count": result.get("sample_count", 0),
                        "compute_sample_count": result.get("compute_sample_count", 0),
                        "reasoning_complete_count": result.get("reasoning_complete_count", 0),
                        "reasoning_incomplete_count": result.get("reasoning_incomplete_count", 0),
                        "reasoning_missing_goal_count": result.get("reasoning_missing_goal_count", 0),
                        "reasoning_evidence_missing_goal_count": result.get("reasoning_evidence_missing_goal_count", 0),
                        "reasoning_evidence_unresolved_goal_count": result.get("reasoning_evidence_unresolved_goal_count", 0),
                        "reasoning_generic_goal_count": result.get("reasoning_generic_goal_count", 0),
                    }
                )
            else:
                rows.append(
                    refresh_final_dataset_file(
                        path,
                        require_complete_manifest=(
                            not args.include_running
                            and path.name != "partial_final_dataset.json"
                        ),
                        reselect_candidates=args.reselect_candidates,
                    )
                )
        except Exception as exc:
            rows.append(
                {
                    "path": str(path),
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    summary = {
        "scanned": len(paths),
        "refreshed": sum(
            1
            for row in rows
            if row.get("status") in {"refreshed", "reasoning_refreshed"}
        ),
        "skipped": sum(1 for row in rows if row.get("status") == "skipped"),
        "errors": sum(1 for row in rows if row.get("status") == "error"),
    }
    if args.reasoning_only:
        summary["compute_samples"] = sum(
            int(row.get("compute_sample_count", 0)) for row in rows
        )
        summary["reasoning_complete_samples"] = sum(
            int(row.get("reasoning_complete_count", 0)) for row in rows
        )
        summary["reasoning_incomplete_samples"] = sum(
            int(row.get("reasoning_incomplete_count", 0)) for row in rows
        )
        summary["reasoning_missing_goals"] = sum(
            int(row.get("reasoning_missing_goal_count", 0)) for row in rows
        )
        summary["reasoning_evidence_missing_goals"] = sum(
            int(row.get("reasoning_evidence_missing_goal_count", 0)) for row in rows
        )
        summary["reasoning_evidence_unresolved_goals"] = sum(
            int(row.get("reasoning_evidence_unresolved_goal_count", 0)) for row in rows
        )
        summary["reasoning_generic_goals"] = sum(
            int(row.get("reasoning_generic_goal_count", 0)) for row in rows
        )
    if args.verbose:
        summary["rows"] = rows
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.check_reasoning and (
        not args.reasoning_only
        or summary.get("errors", 0)
        or summary.get("reasoning_incomplete_samples", 0)
        or summary.get("reasoning_missing_goals", 0)
        or summary.get("reasoning_evidence_missing_goals", 0)
        or summary.get("reasoning_evidence_unresolved_goals", 0)
        or summary.get("reasoning_generic_goals", 0)
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
