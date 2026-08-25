from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_RULES = Path(__file__).resolve().parents[1] / "default_configs" / "unabridged_rules.txt"


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _finished_manifest(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "manifest.json"
    if not path.exists():
        return None
    try:
        value = _load_json(path)
    except Exception:
        return None
    return value if value.get("status") == "complete" else None


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ("taskkill", "/PID", str(process.pid), "/T", "/F"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:  # pragma: no cover - batch validation currently runs on Windows
        process.kill()


def _run_one(
    item: dict[str, Any],
    *,
    args: argparse.Namespace,
    batch_dir: Path,
) -> dict[str, Any]:
    problem_id = str(item["problem_id"])
    baseline_dir = Path(item["output_dir"]).resolve()
    frozen_visual = baseline_dir / "inputs" / "visual_hints.json"
    dsl_path = Path(item["dsl"]).resolve()
    run_dir = args.output_root / problem_id / args.run_id
    stdout_path = batch_dir / "process_logs" / f"{problem_id}.stdout.txt"
    stderr_path = batch_dir / "process_logs" / f"{problem_id}.stderr.txt"
    started = time.time()

    existing = _finished_manifest(run_dir)
    if existing is not None and not args.force:
        result = existing.get("result", {})
        return {
            "problem_id": problem_id,
            "status": "complete",
            "reused_existing": True,
            "elapsed_seconds": 0.0,
            "output_dir": str(run_dir),
            "candidate_count": result.get("candidate_count"),
            "accepted_count": result.get("accepted_count"),
            "rejected_count": result.get("rejected_count"),
            "error_count": result.get("error_count"),
        }

    if not frozen_visual.exists():
        return {
            "problem_id": problem_id,
            "status": "missing_frozen_visual",
            "reused_existing": False,
            "elapsed_seconds": round(time.time() - started, 3),
            "output_dir": str(run_dir),
            "frozen_visual": str(frozen_visual),
        }

    command = [
        str(args.python_executable),
        str(args.discovery_script),
        "--dsl",
        str(dsl_path),
        "--visual-hints-json",
        str(frozen_visual),
        "--output-root",
        str(args.output_root / problem_id),
        "--run-id",
        args.run_id,
        "--rules",
        str(args.rules),
        "--python-executable",
        str(args.python_executable),
        "--seed",
        str(args.solver_seed),
        "--ddar-timeout",
        str(args.ddar_timeout),
        "--replay-timeout",
        str(args.replay_timeout),
        "--validate-with-base",
    ]
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        process = subprocess.Popen(
            command,
            cwd=str(args.repo_root),
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
        )
        try:
            exit_code = process.wait(timeout=args.process_timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_tree(process)
            exit_code = process.wait()

    manifest = _finished_manifest(run_dir)
    result = manifest.get("result", {}) if manifest is not None else {}
    status = "timeout" if timed_out else "complete" if exit_code == 0 and manifest else "failed"
    return {
        "problem_id": problem_id,
        "status": status,
        "exit_code": exit_code,
        "reused_existing": False,
        "elapsed_seconds": round(time.time() - started, 3),
        "output_dir": str(run_dir),
        "frozen_visual": str(frozen_visual),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "candidate_count": result.get("candidate_count"),
        "accepted_count": result.get("accepted_count"),
        "rejected_count": result.get("rejected_count"),
        "error_count": result.get("error_count"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rerun a frozen compute-discovery selection with bounded concurrency."
    )
    parser.add_argument("--selection-manifest", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--discovery-script", type=Path, default=Path(__file__).with_name("run_compute_discovery.py"))
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--process-timeout", type=int, default=600)
    parser.add_argument("--solver-seed", type=int, default=998244353)
    parser.add_argument("--ddar-timeout", type=int, default=30)
    parser.add_argument("--replay-timeout", type=int, default=30)
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_root = args.output_root.resolve()
    args.python_executable = args.python_executable.resolve()
    args.rules = args.rules.resolve()
    args.discovery_script = args.discovery_script.resolve()
    args.repo_root = args.repo_root.resolve()
    selection_path = args.selection_manifest.resolve()
    selection = _load_json(selection_path)
    items = list(selection.get("selected", ()))
    batch_dir = args.output_root / f"_batch_{args.run_id}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_manifest = {
        "batch_id": args.run_id,
        "baseline_batch_id": selection.get("batch_id"),
        "selection_manifest": str(selection_path),
        "selected_count": len(items),
        "solver_seed": args.solver_seed,
        "rules_path": str(args.rules),
        "workers": args.workers,
        "process_timeout": args.process_timeout,
        "input_policy": "baseline_run_frozen_visual_hints",
        "started_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "selected": [
            {
                **item,
                "baseline_output_dir": item.get("output_dir"),
                "frozen_visual": str(Path(item["output_dir"]) / "inputs" / "visual_hints.json"),
                "output_dir": str(args.output_root / item["problem_id"] / args.run_id),
            }
            for item in items
        ],
    }
    _json_dump(batch_dir / "selection_manifest.json", batch_manifest)

    results: list[dict[str, Any]] = []
    write_lock = threading.Lock()
    status_path = batch_dir / "run_status.jsonl"
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(_run_one, item, args=args, batch_dir=batch_dir): item
            for item in items
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            with write_lock, status_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(result, ensure_ascii=False), flush=True)

    summary = {
        **{key: value for key, value in batch_manifest.items() if key != "selected"},
        "finished_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "status_counts": {
            status: sum(result["status"] == status for result in results)
            for status in sorted({result["status"] for result in results})
        },
        "candidate_count": sum(int(result.get("candidate_count") or 0) for result in results),
        "accepted_count": sum(int(result.get("accepted_count") or 0) for result in results),
        "rejected_count": sum(int(result.get("rejected_count") or 0) for result in results),
        "error_count": sum(int(result.get("error_count") or 0) for result in results),
        "results": sorted(results, key=lambda result: result["problem_id"]),
    }
    _json_dump(batch_dir / "batch_summary.json", summary)
    print(json.dumps(summary["status_counts"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
