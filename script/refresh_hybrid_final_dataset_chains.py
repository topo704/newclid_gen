from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.data_generation.hybrid_pipeline import refresh_final_dataset_file  # noqa: E402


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
    for path in paths:
        try:
            rows.append(
                refresh_final_dataset_file(
                    path,
                    require_complete_manifest=(
                        not args.include_running
                        and path.name != "partial_final_dataset.json"
                    ),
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
        "refreshed": sum(1 for row in rows if row.get("status") == "refreshed"),
        "skipped": sum(1 for row in rows if row.get("status") == "skipped"),
        "errors": sum(1 for row in rows if row.get("status") == "error"),
    }
    if args.verbose:
        summary["rows"] = rows
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
