from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.configs import default_configs_path  # noqa: E402
from newclid.data_generation.compute_closure import (  # noqa: E402
    discover_compute_closure_candidates,
)
from newclid.data_generation.compute_state import build_compute_discovery_state  # noqa: E402
from newclid.data_generation.hybrid_pipeline import (  # noqa: E402
    _build_solver,
    _filtered_visual_payload,
)
from newclid.data_generation.visual_hints import load_visual_hints  # noqa: E402
from newclid.dependencies.dependency import Dependency  # noqa: E402
from newclid.statement import Statement  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dump length linearized affine records for one proof state."
    )
    parser.add_argument("--dsl", required=True, type=Path)
    parser.add_argument("--visual-hints-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--rules",
        type=Path,
        default=default_configs_path() / "unabridged_rules.txt",
    )
    parser.add_argument("--seed", type=int, default=998244353)
    parser.add_argument("--initial-timeout", type=int, default=60)
    parser.add_argument("--metric-max-attempts", type=int, default=5)
    parser.add_argument(
        "--metric-build",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--closure-max-rounds", type=int, default=4)
    parser.add_argument(
        "--commit",
        action="append",
        default=[],
        help="Statement tokens to commit before compute closure, e.g. 'perp e f e o'.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["GENESISGEO_LENGTH_LINEARIZED_DEBUG_DIR"] = str(args.output_dir)

    dsl_text = args.dsl.read_text(encoding="utf-8").split("?")[0].strip()
    filtered_visual_path = args.output_dir / "visual_hints.filtered.json"
    filtered_visual_path.write_text(
        json.dumps(_filtered_visual_payload(args.visual_hints_json), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    hints = load_visual_hints(filtered_visual_path)
    _, _, solver = _build_solver(
        dsl_text=dsl_text,
        hints=hints,
        rules_path=args.rules,
        run_dir=args.output_dir / "solver_build",
        seed=args.seed,
        metric_max_attempts=args.metric_max_attempts,
        metric_enabled=args.metric_build,
    )
    solver.run(timeout=args.initial_timeout)

    committed: list[dict[str, object]] = []
    for raw in args.commit:
        tokens = tuple(raw.split())
        statement = Statement.from_tokens(tokens, solver.proof.dep_graph)
        if statement is None:
            committed.append({"tokens": tokens, "status": "parse_failed"})
            continue
        existed = statement in solver.proof.dep_graph.hyper_graph
        if not existed:
            Dependency.mk(statement, "Manual linearized debug", ()).add(
                skip_numerical_check=True
            )
        metric_marked = False
        if tokens and tokens[0] == "perp":
            metric_marked = solver.proof.dep_graph.mark_metric_verified_perp(statement)
        committed.append(
            {
                "tokens": tokens,
                "statement": statement.to_str(),
                "existed": existed,
                "metric_marked": metric_marked,
            }
        )

    state = build_compute_discovery_state(solver.proof)
    intervention = discover_compute_closure_candidates(
        state,
        construction_dsl=dsl_text,
        visual_hints_json=str(args.visual_hints_json),
        source_problem=str(args.dsl),
        max_rounds=args.closure_max_rounds,
    )
    (args.output_dir / "intervention.json").write_text(
        json.dumps(intervention.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "run_infos": solver.run_infos,
        "committed": committed,
        "formula_counts": {
            "length": len(state.length_pool.instances),
            "cross": len(state.cross_domain_pool.instances),
            "relative": len(state.relative_facts),
        },
        "candidate_count": len(intervention.candidates),
        "baseline_event_count": len(intervention.baseline.events),
        "branch_event_counts": {
            name: len(result.events)
            for name, result in intervention.branch_results.items()
        },
        "output_dir": str(args.output_dir),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
