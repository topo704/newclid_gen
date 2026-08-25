from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.data_generation.hybrid_pipeline import salvage_partial_final_dataset


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    return value if isinstance(value, dict) else {}


def _target_dirs(args: argparse.Namespace) -> tuple[Path, ...]:
    targets = [path.resolve() for path in args.run_dir]
    if args.progress is not None and args.progress.is_file():
        for row in _read_json(args.progress).get("results") or ():
            if not isinstance(row, dict) or row.get("status") != args.status:
                continue
            output_dir = row.get("output_dir")
            if output_dir:
                targets.append(Path(str(output_dir)).resolve())
    return tuple(sorted(set(targets)))


def _run_once(args: argparse.Namespace, seen: set[Path]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for run_dir in _target_dirs(args):
        partial_path = run_dir / "partial_final_dataset.json"
        if run_dir in seen or (partial_path.is_file() and not args.overwrite):
            continue
        try:
            result = salvage_partial_final_dataset(run_dir, reason=args.reason)
        except Exception as exc:
            result = {
                "path": str(partial_path),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        result["run_dir"] = str(run_dir)
        results.append(result)
        seen.add(run_dir)
    return results


def _update_progress(progress_path: Path, results: list[dict[str, Any]]) -> None:
    if not results or not progress_path.is_file():
        return
    payload = _read_json(progress_path)
    rows = payload.get("results")
    if not isinstance(rows, list):
        return
    by_run_dir = {
        str(Path(str(result["run_dir"])).resolve()): result
        for result in results
        if result.get("run_dir")
    }
    for row in rows:
        if not isinstance(row, dict) or not row.get("output_dir"):
            continue
        result = by_run_dir.get(str(Path(str(row["output_dir"])).resolve()))
        if result is None:
            continue
        row["partial_salvage"] = {
            key: value for key, value in result.items() if key != "run_dir"
        }
        row["partial_dataset_count"] = int(result.get("sample_count") or 0)
    progress_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _process_is_running(pid: int) -> bool:
    if os.name == "nt":
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in completed.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recover partial hybrid datasets from incrementally persisted candidates."
    )
    parser.add_argument("--progress", type=Path)
    parser.add_argument("--run-dir", type=Path, action="append", default=[])
    parser.add_argument("--status", default="timeout")
    parser.add_argument("--reason", default="batch_watchdog_process_timeout")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--update-progress",
        action="store_true",
        help="Write partial salvage metadata back into the supplied progress file.",
    )
    parser.add_argument("--watch-pid", type=int)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    args = parser.parse_args()

    seen: set[Path] = set()
    while True:
        results = _run_once(args, seen)
        for result in results:
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if args.update_progress and args.progress is not None:
            _update_progress(args.progress, results)
        if args.watch_pid is None:
            return
        if not _process_is_running(args.watch_pid):
            return
        time.sleep(max(1.0, args.poll_seconds))


if __name__ == "__main__":
    main()
