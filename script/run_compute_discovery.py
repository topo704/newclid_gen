from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.data_generation.compute_pipeline import (  # noqa: E402
    DEFAULT_COMPUTE_DISCOVERY_ROOT,
    run_compute_discovery_pipeline,
)
from newclid.data_generation.compute_replay import (  # noqa: E402
    DEFAULT_BASE_ROOT,
    DEFAULT_BASE_SCRIPT,
)

DEFAULT_RULES = ROOT / "newclid" / "default_configs" / "unabridged_rules.txt"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Discover cross-domain compute candidates from construction-only DSL."
    )
    parser.add_argument("--dsl", required=True, type=Path)
    parser.add_argument("--visual-hints-json", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_COMPUTE_DISCOVERY_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument("--base-script", type=Path, default=DEFAULT_BASE_SCRIPT)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    parser.add_argument("--seed", type=int, default=998244353)
    parser.add_argument("--ddar-timeout", type=int, default=30)
    parser.add_argument("--replay-timeout", type=int, default=30)
    parser.add_argument("--metric-max-attempts", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument(
        "--closure-mode",
        choices=("one_round", "multi_round"),
        default="multi_round",
    )
    parser.add_argument("--closure-max-rounds", type=int, default=16)
    parser.add_argument(
        "--validate-with-base",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_compute_discovery_pipeline(
        dsl_path=args.dsl,
        visual_hints_json=args.visual_hints_json,
        output_root=args.output_root,
        run_id=args.run_id,
        rules_path=args.rules,
        base_root=args.base_root,
        base_script=args.base_script,
        python_executable=args.python_executable,
        seed=args.seed,
        ddar_timeout=args.ddar_timeout,
        replay_timeout=args.replay_timeout,
        metric_max_attempts=args.metric_max_attempts,
        validate_with_base=args.validate_with_base,
        max_candidates=args.max_candidates,
        closure_mode=args.closure_mode,
        closure_max_rounds=args.closure_max_rounds,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
