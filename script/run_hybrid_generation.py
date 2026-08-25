from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.configs import default_configs_path  # noqa: E402
from newclid.data_generation.hybrid_pipeline import (  # noqa: E402
    DEFAULT_HYBRID_OUTPUT_ROOT,
    run_hybrid_generation,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a branch-isolated prove tree with node-local delta compute samples."
    )
    parser.add_argument("--dsl", required=True, type=Path)
    parser.add_argument("--visual-hints-json", required=True, type=Path)
    parser.add_argument(
        "--rules",
        type=Path,
        default=default_configs_path() / "unabridged_rules.txt",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_HYBRID_OUTPUT_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seed", type=int, default=998244353)
    parser.add_argument("--initial-timeout", type=int, default=30)
    parser.add_argument("--round-timeout", type=int, default=30)
    parser.add_argument(
        "--ddar-recovery-max-rounds",
        type=int,
        default=1,
        help="Maximum extra DDAR passes after a timeout; unused when the initial DDAR pass completes.",
    )
    parser.add_argument("--metric-max-attempts", type=int, default=5)
    parser.add_argument(
        "--metric-build",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the metric coordinate builder before DDAR materialization.",
    )
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--max-nodes", type=int, default=32)
    parser.add_argument("--max-children-per-node", type=int, default=8)
    parser.add_argument(
        "--closure-mode",
        choices=("one_round", "multi_round"),
        default="multi_round",
    )
    parser.add_argument("--closure-max-rounds", type=int, default=16)
    parser.add_argument(
        "--prove-predicate",
        dest="prove_predicates",
        action="append",
        default=[],
        choices=("cong", "angle3_eq", "perp", "eqratio"),
    )
    parser.add_argument(
        "--validate-compute-with-base",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--special-perp-actions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Treat proved/duplicate perp facts as formula-introducing actions.",
    )
    parser.add_argument(
        "--base-root",
        type=Path,
        default=Path(r"D:\python_project\DSL\newclid_pr_clean2"),
    )
    parser.add_argument("--base-script", type=Path, default=None)
    parser.add_argument(
        "--python-executable",
        type=Path,
        default=Path(sys.executable),
    )
    parser.add_argument("--replay-timeout", type=int, default=30)
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Render white-background black geometry images from the visual-hint "
            "visible skeleton for each materialized state."
        ),
    )
    parser.add_argument(
        "--allow-partial-ddar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Retain an incomplete DDAR state as diagnostics when fixed-point "
            "certification fails. It never produces prove or compute samples."
        ),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_hybrid_generation(
        dsl_path=args.dsl,
        visual_hints_json=args.visual_hints_json,
        rules_path=args.rules,
        output_root=args.output_root,
        run_id=args.run_id,
        seed=args.seed,
        initial_timeout=args.initial_timeout,
        round_timeout=args.round_timeout,
        ddar_recovery_max_rounds=args.ddar_recovery_max_rounds,
        metric_max_attempts=args.metric_max_attempts,
        metric_enabled=args.metric_build,
        max_depth=args.max_depth,
        max_nodes=args.max_nodes,
        max_children_per_node=args.max_children_per_node,
        closure_mode=args.closure_mode,
        closure_max_rounds=args.closure_max_rounds,
        prove_predicates=tuple(args.prove_predicates),
        validate_compute_with_base=args.validate_compute_with_base,
        enable_special_perp_actions=args.special_perp_actions,
        base_root=args.base_root,
        base_script=args.base_script
        or args.base_root / "script" / "run_interactive_dsl_txt.py",
        python_executable=args.python_executable,
        replay_timeout=args.replay_timeout,
        allow_partial_ddar=args.allow_partial_ddar,
        render=args.render,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
