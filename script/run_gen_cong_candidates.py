from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.data_generation.cong_pipeline import (  # noqa: E402
    DEFAULT_OUTPUT_ROOT,
    run_cong_candidate_pipeline,
)


DEFAULT_RULES = ROOT / "newclid" / "default_configs" / "unabridged_rules.txt"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the cong-only Gen-Newclid candidate validation loop."
    )
    parser.add_argument("--dsl", required=True, type=Path)
    parser.add_argument(
        "--visual-hints-json",
        "--visual-segments-json",
        dest="visual_hints_json",
        required=True,
        type=Path,
    )
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seed", type=int, default=998244353)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--metric-max-attempts", type=int, default=5)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_cong_candidate_pipeline(
        dsl_path=args.dsl,
        visual_hints_json=args.visual_hints_json,
        rules_path=args.rules,
        output_root=args.output_root,
        run_id=args.run_id,
        seed=args.seed,
        timeout=args.timeout,
        metric_max_attempts=args.metric_max_attempts,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
