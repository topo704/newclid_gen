"""Render a visual-hints skeleton using already materialized point coordinates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newclid.data_generation.visual_hints import load_visual_hints
from newclid.numerical.draw_figure import render_visual_hints_figure


def _load_coordinate_payload(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict) and isinstance(payload.get("point_coords"), dict):
        return dict(payload["point_coords"])
    if isinstance(payload, dict):
        return dict(payload)
    raise ValueError(f"Coordinate JSON must contain an object: {path}")


def _load_markers(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict):
        payload = payload.get("markers", [])
    if not isinstance(payload, list):
        raise ValueError(f"Marker JSON must contain a list: {path}")
    return [item for item in payload if isinstance(item, dict)]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual-hints-json", required=True, type=Path)
    parser.add_argument(
        "--coordinates-json",
        type=Path,
        default=None,
        help="Optional solver-coordinate JSON. Defaults to point_coords in the hints JSON.",
    )
    parser.add_argument("--markers-json", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pixels", type=int, default=512)
    parser.add_argument(
        "--show-parallel-markers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show parallel arrows only when explicitly enabled.",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    hints = load_visual_hints(args.visual_hints_json)
    point_coords = _load_coordinate_payload(args.coordinates_json) or {
        name: list(coords) for name, coords in hints.point_coords.items()
    }
    result = render_visual_hints_figure(
        point_coords=point_coords,
        visible_segments=hints.segments,
        output_path=args.output,
        pixels=args.pixels,
        markers=_load_markers(args.markers_json),
        show_parallel_markers=args.show_parallel_markers,
    )
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
