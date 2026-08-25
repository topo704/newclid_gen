from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.data_generation.compute_pipeline import (  # noqa: E402
    DEFAULT_COMPUTE_OUTPUT_ROOT,
    run_compute_candidate_pipeline,
)
from newclid.data_generation.compute_replay import (  # noqa: E402
    DEFAULT_BASE_ROOT,
    DEFAULT_BASE_SCRIPT,
)

DEFAULT_RULES = ROOT / "newclid" / "default_configs" / "unabridged_rules.txt"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate one-round compute A/B candidates with base_newclid replays."
    )
    parser.add_argument("--candidates-jsonl", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_COMPUTE_OUTPUT_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument("--base-script", type=Path, default=DEFAULT_BASE_SCRIPT)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    parser.add_argument("--seed", type=int, default=998244353)
    parser.add_argument("--replay-timeout", type=int, default=30)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument(
        "--transcript",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also save the A-fail, B-set, A transcript replay.",
    )
    parser.add_argument(
        "--ablations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For multi-B candidates, verify every B is necessary.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_compute_candidate_pipeline(
        candidates_jsonl=args.candidates_jsonl,
        output_root=args.output_root,
        run_id=args.run_id,
        base_root=args.base_root,
        base_script=args.base_script,
        rules_path=args.rules,
        python_executable=args.python_executable,
        seed=args.seed,
        replay_timeout=args.replay_timeout,
        max_candidates=args.max_candidates,
        include_transcript=args.transcript,
        run_ablations=args.ablations,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
