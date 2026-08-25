from io import BytesIO
import math
from itertools import combinations
from pathlib import Path
from dataclasses import dataclass, field
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Collection, Literal, Optional, Union
try:
    from adjustText import adjust_text
except Exception:  # pragma: no cover
    def adjust_text(*args: Any, **kwargs: Any) -> list[Any]:
        return []
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.random import Generator

import numpy as np
import matplotlib.patches as patches

from newclid.numerical import close_enough
from newclid.numerical.geometries import (
    PointNum,
    intersect,
)
from newclid.dependencies.symbols import Point, Circle, Line
from newclid.numerical.geometries import CircleNum

if TYPE_CHECKING:
    from newclid.proof import ProofState
    from newclid.statement import Statement

PALETTE = [
    "#e6194b",
    "#3cb44b",
    "#ffe119",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#46f0f0",
    "#f032e6",
    "#bcf60c",
    "#fabebe",
    "#008080",
    "#e6beff",
    "#9a6324",
    "#fffac8",
    "#800000",
    "#aaffc3",
    "#808000",
    "#ffd8b1",
    "#0000cd",
    "#808080",
    "#ffffff",
]


def init_figure() -> "Figure":
    imsize = 512 / 100
    fig = Figure(figsize=(imsize, imsize))
    ax = fig.add_subplot(111)  # type: ignore
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    ax.set_facecolor((0.0, 0.0, 0.0))
    ax.set_aspect("equal", adjustable="datalim")
    return fig


def draw_figure(
    proof: "ProofState",
    *,
    save_to: Optional[Union[Path, BytesIO]] = None,
    rng: Generator,
    format: str = "svg",
    draw_annotations: bool = True,
    figure_kind: Literal["problem", "proof", "auto"] = "auto",
) -> None:
    """Draw a figure using the current internal coordinates stored on symbols.

    `figure_kind="problem"` draws the construction/premise view.
    `figure_kind="proof"` draws the proof-dependency view.
    `figure_kind="auto"` preserves the legacy behavior: proof view when goals are
    solved, otherwise problem/premise view.
    """
    symbols_graph = proof.symbols_graph
    points: list[Point] = list(symbols_graph.nodes_of_type(Point))
    fig = init_figure()
    (ax,) = fig.axes
    _fit_axes_to_points(ax, points)
    statements = _statements_for_figure(proof, figure_kind)
    _draw(ax, points, statements, rng, draw_annotations)

    if save_to is not None:
        fig.savefig(save_to, format=format)  # type: ignore


def _fit_axes_to_points(ax: "Axes", points: list[Point]) -> None:
    valid_points = [
        p for p in points if getattr(p, "num", None) is not None
    ]
    if not valid_points:
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        return
    xs = [p.num.x for p in valid_points]
    ys = [p.num.y for p in valid_points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max_x - min_x
    span_y = max_y - min_y
    span = max(span_x, span_y, 1.0)
    pad = span * 0.2
    if close_enough(span_x, 0.0):
        min_x -= span * 0.5
        max_x += span * 0.5
    if close_enough(span_y, 0.0):
        min_y -= span * 0.5
        max_y += span * 0.5
    ax.set_xlim(min_x - pad, max_x + pad)
    ax.set_ylim(min_y - pad, max_y + pad)


def _statements_for_figure(
    proof: "ProofState",
    figure_kind: Literal["problem", "proof", "auto"],
) -> list["Statement"]:
    if figure_kind == "auto":
        figure_kind = "proof" if proof.check_goals() else "problem"
    if figure_kind == "proof":
        checked_goals = [goal for goal in proof.goals if goal.check()]
        return [dep.statement for dep in proof.dep_graph.proof_deps(checked_goals)]
    if figure_kind == "problem":
        return [dep.statement for dep in proof.dep_graph.premises()]
    raise ValueError(f"Unknown figure_kind: {figure_kind}")


def _draw(
    ax: "Axes",
    points: list[Point],
    statements: Collection["Statement"],
    rng: Generator,
    draw_annotations: bool = True,
):
    """Draw everything."""
    for statement in statements:
        statement.draw(ax, rng, draw_annotations)
    point_names = []
    for p in points:
        point_names.append(draw_point(ax, p))
    adjust_text(point_names, ax=ax)


def draw_with_mapping(
    ax: "Axes",
    points: list[Point],
    statements: Collection["Statement"],
    goal: "Statement",
    rng: Generator,
    mapping: dict[str, str],
    draw_annotations: bool = True,
):
    """Draw everything with point mapping."""
    point_names = []
    for p in points:
        mapped_p = Point(name=mapping[p.name], symbols_graph=None, dep=None)
        mapped_p.num = p.num
        point_names.append(draw_point(ax, mapped_p))

    segment_parent: dict[tuple[str, str], tuple[str, str]] = {}
    segment_colors: dict[tuple[str, str], int] = {}
    figure_sizes: list = []
    for statement in statements:
        if statement.predicate.NAME == "cong":
            statement.predicate.draw(
                ax,
                statement.args,
                statement.dep_graph,
                rng,
                segment_parent,
                segment_colors,
                figure_sizes,
                draw_annotations,
            )
        else:
            statement.draw(ax, rng, draw_annotations)

    if goal.predicate.NAME == "cong":
        draw_segment(ax, goal.args[0], goal.args[1])
        draw_segment(ax, goal.args[2], goal.args[3])
    else:
        goal.draw(ax, rng, draw_annotations)

    adjust_text(point_names, ax=ax)


def fill_missing(d0: dict[Any, Any], d1: dict[Any, Any]):
    for k in d1.keys():
        if k not in d0:
            d0[k] = d1[k]


def draw_circle(ax: "Axes", c: Circle, **args: Any) -> None:
    fill_missing(
        args,
        {
            "color": "cyan",
            "fill": False,
            "lw": 0.8,
        },
    )
    ax.add_patch(
        patches.Circle(  # type: ignore
            (c.num.center.x, c.num.center.y), c.num.radius, **args
        )
    )


def draw_circle_num(ax: "Axes", c: CircleNum, **args: Any) -> None:
    fill_missing(
        args,
        {
            "color": "cyan",
            "fill": False,
            "lw": 0.8,
        },
    )
    ax.add_patch(
        patches.Circle(  # type: ignore
            (c.center.x, c.center.y), c.radius, **args
        )
    )


def draw_line(ax: "Axes", line: Line, **args: Any):
    """Draw a line. Return the two extremities"""
    fill_missing(args, {"color": "white", "lw": 0.4, "alpha": 0.9})

    points: list[PointNum] = [p.num for p in line.points]
    p0, p1 = points[:2]
    ax.axline((p0.x, p0.y), (p1.x, p1.y), **args)  # type: ignore


def draw_segment(ax: "Axes", p0: Point, p1: Point, **args: Any):
    fill_missing(args, {"color": "white", "lw": 0.4, "alpha": 0.9})
    ax.plot((p0.num.x, p1.num.x), (p0.num.y, p1.num.y), **args)  # type: ignore


def draw_segment_num(ax: "Axes", p0: PointNum, p1: PointNum, **args: Any):
    fill_missing(args, {"color": "white", "lw": 0.4, "alpha": 0.9})
    ax.plot((p0.x, p1.x), (p0.y, p1.y), **args)  # type: ignore


def draw_angle(
    ax: "Axes",
    point0: Point,
    point1: Point,
    point2: Point,
    rng: Generator,
    color: str = "black",
    alpha: float = 0.5,
):
    # 1. Dynamic sizing based on figure bounds
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    figure_size = max(xlim[1] - xlim[0], ylim[1] - ylim[0])

    # Random base radius
    base_r = figure_size * rng.random() * 0.1 + 0.1

    # Fixed styling ratios
    wedge_radius = base_r * 0.8
    wedge_width = wedge_radius * 0.15

    # 2. Vector calculation
    dir1 = point1.num - point0.num
    dir2 = point2.num - point0.num

    # 3. Direction check (Cross Product)
    cross_product = dir1.x * dir2.y - dir1.y * dir2.x

    if cross_product >= 0:
        # Case A: CCW - Standard angle
        ang1 = np.arctan2(dir1.y, dir1.x)
        ang2 = np.arctan2(dir2.y, dir2.x)
    else:
        # Case B: CW - Supplementary angle logic
        # Calculate extension length (slightly longer than wedge)
        len2 = np.sqrt(dir2.x**2 + dir2.y**2)
        ext_len = wedge_radius * 1.3

        # Draw dashed extension line for dir2
        if len2 > 0:
            vec_ext = (dir2 / len2) * ext_len
            o_pos = point0.num - vec_ext
            draw_segment_num(ax, point0.num, o_pos, ls="dashed", alpha=0.5)

        # Adjust angles (dir1 to -dir2)
        ang1 = np.arctan2(dir1.y, dir1.x)
        ang2 = np.arctan2(-dir2.y, -dir2.x)

    # 4. Draw Wedge with explicit parameters
    wedge = patches.Wedge(
        (point0.num.x, point0.num.y),
        r=wedge_radius,
        theta1=np.degrees(ang1),
        theta2=np.degrees(ang2),
        width=wedge_width,
        color=color,
        alpha=alpha,
    )
    ax.add_patch(wedge)


def draw_rectangle(ax: "Axes", line0: Line, line1: Line, **args: Any):
    (o,) = intersect(line0.num, line1.num)
    ang0 = min(line0.num.angle(), line1.num.angle())
    rectangle = patches.Rectangle((o.x, o.y), angle=ang0 / np.pi * 180, **args)
    ax.add_patch(rectangle)


def draw_point(
    ax: "Axes",
    p: Point,
    args_point: Optional[dict[Any, Any]] = None,
    args_name: Optional[dict[Any, Any]] = None,
):
    """draw a point."""
    args_point = args_point or {}
    args_name = args_name or {}
    fill_missing(args_point, {"color": "white", "s": 5.0})
    ax.scatter(p.num.x, p.num.y, **args_point)  # type: ignore
    fill_missing(args_name, {"color": "lime", "fontsize": 10})
    return ax.annotate(  # type: ignore
        p.pretty_name, (p.num.x, p.num.y), **args_name
    )


# ---------------------------------------------------------------------------
# Deterministic black-and-white renderer for visual-hint skeletons.
#
# The legacy Matplotlib primitives above are kept compatible with the solver's
# existing figure APIs.  The renderer below is deliberately self-contained:
# it consumes the final solver coordinates plus the explicit visible skeleton
# from visual hints, so labels can be placed only after every geometric
# obstacle has been drawn and registered.
# ---------------------------------------------------------------------------


VISUAL_RENDER_STYLE: dict[str, Any] = {
    "background": "#ffffff",
    "line_color": "#000000",
    "point_color": "#000000",
    "label_color": "#000000",
    "marker_color": "#000000",
}


@dataclass
class _VisualObstacles:
    segments: list[tuple[tuple[float, float], tuple[float, float], float]] = field(
        default_factory=list
    )
    circles: list[tuple[float, float, float, float]] = field(default_factory=list)
    points: list[tuple[float, float, float]] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)

    def add_segment(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        width: float,
    ) -> None:
        self.segments.append((start, end, float(width)))

    def add_circle(self, center: tuple[float, float], radius: float, width: float) -> None:
        self.circles.append((center[0], center[1], float(radius), float(width)))

    def add_point(self, center: tuple[float, float], radius: float) -> None:
        self.points.append((center[0], center[1], float(radius)))

    def add_box(self, box: tuple[float, float, float, float]) -> None:
        self.boxes.append(box)


def _visual_segment_key(left: Any, right: Any) -> tuple[str, str]:
    names = (str(left).strip().split("@", 1)[0].lower(), str(right).strip().split("@", 1)[0].lower())
    return tuple(sorted(names))  # type: ignore[return-value]


def _visual_clean_point_coords(
    point_coords: dict[str, Any],
) -> dict[str, tuple[float, float]]:
    clean: dict[str, tuple[float, float]] = {}
    for raw_name, raw_value in point_coords.items():
        if not isinstance(raw_value, (list, tuple)) or len(raw_value) < 2:
            continue
        try:
            x, y = float(raw_value[0]), float(raw_value[1])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        name = str(raw_name).strip().split("@", 1)[0].lower()
        if name:
            clean[name] = (x, y)
    return clean


def _visual_normalize_coords(
    point_coords: dict[str, Any],
    *,
    pixels: int,
    supersample: int,
    padding: int | None = None,
    geometry_bounds: tuple[float, float, float, float] | None = None,
) -> dict[str, tuple[int, int]]:
    clean = _visual_clean_point_coords(point_coords)
    if not clean:
        raise ValueError("point_coords must contain at least one finite point")

    canvas = pixels * supersample
    pad = int(padding if padding is not None else max(36, pixels // 10)) * supersample
    usable = max(1, canvas - 2 * pad)
    xs = [value[0] for value in clean.values()]
    ys = [value[1] for value in clean.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if geometry_bounds is not None:
        min_x = min(min_x, geometry_bounds[0])
        min_y = min(min_y, geometry_bounds[1])
        max_x = max(max_x, geometry_bounds[2])
        max_y = max(max_y, geometry_bounds[3])
    width = max(max_x - min_x, 1e-9)
    height = max(max_y - min_y, 1e-9)
    scale = usable / max(width, height)
    extra_x = (usable - width * scale) / 2.0
    extra_y = (usable - height * scale) / 2.0

    output: dict[str, tuple[int, int]] = {}
    for name, (x, y) in clean.items():
        px = pad + extra_x + (x - min_x) * scale
        py = pad + extra_y + (max_y - y) * scale
        output[name] = (int(round(px)), int(round(py)))
    return output


def _visual_font(size: int):
    from PIL import ImageFont

    candidates = (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/times.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _visual_point_to_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    px, py = point
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _visual_orientation(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _visual_on_segment(
    a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]
) -> bool:
    return (
        min(a[0], b[0]) - 1e-6 <= p[0] <= max(a[0], b[0]) + 1e-6
        and min(a[1], b[1]) - 1e-6 <= p[1] <= max(a[1], b[1]) + 1e-6
    )


def _visual_segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    ab_c = _visual_orientation(a, b, c)
    ab_d = _visual_orientation(a, b, d)
    cd_a = _visual_orientation(c, d, a)
    cd_b = _visual_orientation(c, d, b)
    if (ab_c > 0) != (ab_d > 0) and (cd_a > 0) != (cd_b > 0):
        return True
    return (
        abs(ab_c) <= 1e-6 and _visual_on_segment(a, b, c)
    ) or (
        abs(ab_d) <= 1e-6 and _visual_on_segment(a, b, d)
    ) or (
        abs(cd_a) <= 1e-6 and _visual_on_segment(c, d, a)
    ) or (
        abs(cd_b) <= 1e-6 and _visual_on_segment(c, d, b)
    )


def _visual_segment_distance(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> float:
    if _visual_segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _visual_point_to_segment_distance(a, c, d),
        _visual_point_to_segment_distance(b, c, d),
        _visual_point_to_segment_distance(c, a, b),
        _visual_point_to_segment_distance(d, a, b),
    )


def _visual_box_segment_distance(
    box: tuple[float, float, float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    left, top, right, bottom = box
    corners = ((left, top), (right, top), (right, bottom), (left, bottom))
    edges = tuple(zip(corners, corners[1:] + corners[:1]))
    if any(
        left <= point[0] <= right and top <= point[1] <= bottom
        for point in (start, end)
    ):
        return 0.0
    if any(_visual_segments_intersect(start, end, a, b) for a, b in edges):
        return 0.0
    return min(_visual_segment_distance(start, end, a, b) for a, b in edges)


def _visual_box_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    return first[0] < second[2] and first[2] > second[0] and first[1] < second[3] and first[3] > second[1]


def _visual_label_box(draw: Any, text: str, position: tuple[int, int], font: Any) -> tuple[float, float, float, float]:
    left, top, right, bottom = draw.textbbox(position, text, font=font)
    return float(left), float(top), float(right), float(bottom)


def _visual_place_label(
    draw: Any,
    *,
    text: str,
    point: tuple[int, int],
    font: Any,
    obstacles: _VisualObstacles,
    canvas: int,
    line_width: float,
    label_margin: float,
) -> tuple[tuple[int, int], tuple[float, float, float, float], bool]:
    text_box = draw.textbbox((0, 0), text, font=font)
    text_width = max(1, text_box[2] - text_box[0])
    text_height = max(1, text_box[3] - text_box[1])
    base = max(12.0, float(getattr(font, "size", 16)) * 0.95)
    directions = (
        (-1, -1), (0, -1), (1, -1),
        (-1, 0), (1, 0),
        (-1, 1), (0, 1), (1, 1),
    )
    candidates: list[tuple[float, int, tuple[int, int], tuple[float, float, float, float], bool]] = []
    for radius_multiplier in (1.0, 1.45, 2.0, 2.7, 3.5):
        radius = base * radius_multiplier
        for dx, dy in directions:
            x = int(round(point[0] + dx * radius - text_width / 2))
            y = int(round(point[1] + dy * radius - text_height / 2))
            box = (x, y, x + text_width, y + text_height)
            outside = box[0] < label_margin or box[1] < label_margin or box[2] > canvas - label_margin or box[3] > canvas - label_margin
            hard_collisions = 0
            for start, end, width in obstacles.segments:
                if _visual_box_segment_distance(box, start, end) <= width / 2 + label_margin:
                    hard_collisions += 1
            for cx, cy, radius_px, width in obstacles.circles:
                nearest = min(
                    _visual_point_to_segment_distance((cx, cy), (box[0], box[1]), (box[2], box[1])),
                    _visual_point_to_segment_distance((cx, cy), (box[2], box[1]), (box[2], box[3])),
                    _visual_point_to_segment_distance((cx, cy), (box[2], box[3]), (box[0], box[3])),
                    _visual_point_to_segment_distance((cx, cy), (box[0], box[3]), (box[0], box[1])),
                )
                if abs(nearest - radius_px) <= width / 2 + label_margin or nearest <= radius_px + label_margin:
                    hard_collisions += 1
            for px, py, radius_px in obstacles.points:
                point_box_distance = min(
                    _visual_point_to_segment_distance((px, py), (box[0], box[1]), (box[2], box[1])),
                    _visual_point_to_segment_distance((px, py), (box[2], box[1]), (box[2], box[3])),
                    _visual_point_to_segment_distance((px, py), (box[2], box[3]), (box[0], box[3])),
                    _visual_point_to_segment_distance((px, py), (box[0], box[3]), (box[0], box[1])),
                )
                if point_box_distance <= radius_px + label_margin:
                    hard_collisions += 1
            for occupied in obstacles.boxes:
                if _visual_box_overlap(box, occupied):
                    hard_collisions += 1
            if outside:
                hard_collisions += 100
            score = hard_collisions * 100000 + math.hypot(x + text_width / 2 - point[0], y + text_height / 2 - point[1])
            candidates.append((score, hard_collisions, (x, y), box, outside))
    _, collisions, position, box, _ = min(candidates, key=lambda item: item[0])
    return position, box, collisions == 0


def _visual_circumcircle(
    points: Iterable[tuple[float, float]],
) -> tuple[tuple[float, float], float] | None:
    """Return a circumcenter/radius for the most stable point triple."""

    unique_points: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for point in points:
        if point in seen:
            continue
        seen.add(point)
        unique_points.append(point)
    if len(unique_points) < 3:
        return None

    best: tuple[
        float,
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] | None = None
    for first, second, third in combinations(unique_points, 3):
        determinant = 2.0 * (
            first[0] * (second[1] - third[1])
            + second[0] * (third[1] - first[1])
            + third[0] * (first[1] - second[1])
        )
        candidate = (abs(determinant), first, second, third)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None or best[0] <= 1e-6:
        return None

    _area, first, second, third = best
    determinant = 2.0 * (
        first[0] * (second[1] - third[1])
        + second[0] * (third[1] - first[1])
        + third[0] * (first[1] - second[1])
    )
    first_norm = first[0] ** 2 + first[1] ** 2
    second_norm = second[0] ** 2 + second[1] ** 2
    third_norm = third[0] ** 2 + third[1] ** 2
    center_x = (
        first_norm * (second[1] - third[1])
        + second_norm * (third[1] - first[1])
        + third_norm * (first[1] - second[1])
    ) / determinant
    center_y = (
        first_norm * (third[0] - second[0])
        + second_norm * (first[0] - third[0])
        + third_norm * (second[0] - first[0])
    ) / determinant
    radius = math.hypot(center_x - first[0], center_y - first[1])
    if not math.isfinite(radius) or radius <= 1e-9:
        return None
    return (center_x, center_y), radius


def _visual_marker_bounds(
    point_coords: dict[str, tuple[float, float]],
    markers: Iterable[dict[str, Any]],
) -> tuple[float, float, float, float] | None:
    """Return raw-coordinate bounds for circle geometry used by markers."""

    bounds: list[float] | None = None

    def get_raw_point(value: Any) -> tuple[float, float] | None:
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            try:
                point = float(value[0]), float(value[1])
            except (TypeError, ValueError):
                return None
            return point if all(math.isfinite(item) for item in point) else None
        return point_coords.get(str(value).strip().lower())

    for marker in markers:
        if str(marker.get("kind", "")).lower() != "circle":
            continue
        center = get_raw_point(marker.get("center"))
        through = get_raw_point(marker.get("point"))
        if center is not None and through is not None:
            radius = math.dist(center, through)
        else:
            values = marker.get("points") or marker.get("through_points") or []
            resolved = [
                point
                for point in (get_raw_point(value) for value in values)
                if point is not None
            ]
            circumcircle = _visual_circumcircle(resolved)
            if circumcircle is None:
                continue
            center, radius = circumcircle
        if radius <= 0 or not math.isfinite(radius):
            continue
        circle_bounds = (
            center[0] - radius,
            center[1] - radius,
            center[0] + radius,
            center[1] + radius,
        )
        if bounds is None:
            bounds = list(circle_bounds)
        else:
            bounds[0] = min(bounds[0], circle_bounds[0])
            bounds[1] = min(bounds[1], circle_bounds[1])
            bounds[2] = max(bounds[2], circle_bounds[2])
            bounds[3] = max(bounds[3], circle_bounds[3])
    return tuple(bounds) if bounds is not None else None  # type: ignore[return-value]


def _visual_draw_markers(
    draw: Any,
    points: dict[str, tuple[int, int]],
    markers: Iterable[dict[str, Any]],
    obstacles: _VisualObstacles,
    *,
    marker_width: int,
) -> None:
    """Draw optional black special markers and register their geometry."""

    def get_point(value: Any) -> tuple[int, int] | None:
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            try:
                return int(round(float(value[0]))), int(round(float(value[1])))
            except (TypeError, ValueError):
                return None
        return points.get(str(value).strip().lower())

    drawn_circles: list[tuple[tuple[float, float], float]] = []
    for marker in markers:
        if not isinstance(marker, dict):
            continue
        kind = str(marker.get("kind", "")).lower()
        if kind == "circle":
            center = get_point(marker.get("center"))
            through = get_point(marker.get("point"))
            if center is None:
                through_points = marker.get("points") or marker.get("through_points") or []
                resolved_points = [
                    point
                    for point in (get_point(value) for value in through_points)
                    if point is not None
                ]
                circumcircle = _visual_circumcircle(resolved_points)
                if circumcircle is None:
                    continue
                center, radius = circumcircle
            else:
                if through is None:
                    continue
                radius = math.hypot(through[0] - center[0], through[1] - center[1])
            if radius <= 1:
                continue
            duplicate_tolerance = max(2.0, marker_width * 2.0)
            if any(
                math.hypot(center[0] - previous_center[0], center[1] - previous_center[1])
                <= duplicate_tolerance
                and abs(radius - previous_radius) <= duplicate_tolerance
                for previous_center, previous_radius in drawn_circles
            ):
                continue
            draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), outline="#000000", width=marker_width)
            obstacles.add_circle(center, radius, marker_width)
            drawn_circles.append((center, radius))
        elif kind == "right_angle":
            center = get_point(marker.get("center"))
            arms = marker.get("arms") or []
            first = get_point(arms[0]) if len(arms) >= 1 else None
            second = get_point(arms[1]) if len(arms) >= 2 else None
            if center is None or first is None or second is None:
                continue
            ux, uy = first[0] - center[0], first[1] - center[1]
            vx, vy = second[0] - center[0], second[1] - center[1]
            u_norm, v_norm = math.hypot(ux, uy), math.hypot(vx, vy)
            if u_norm <= 1 or v_norm <= 1:
                continue
            radius = min(u_norm, v_norm) * 0.14
            u = (ux / u_norm * radius, uy / u_norm * radius)
            v = (vx / v_norm * radius, vy / v_norm * radius)
            p0 = center
            p1 = (center[0] + u[0], center[1] + u[1])
            p2 = (center[0] + u[0] + v[0], center[1] + u[1] + v[1])
            p3 = (center[0] + v[0], center[1] + v[1])
            for start, end in ((p0, p1), (p1, p2), (p2, p3)):
                draw.line((start, end), fill="#000000", width=marker_width)
                obstacles.add_segment(start, end, marker_width)
        elif kind == "congruence":
            segment = marker.get("segment") or []
            start = get_point(segment[0]) if len(segment) >= 1 else None
            end = get_point(segment[1]) if len(segment) >= 2 else None
            if start is None or end is None:
                continue
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = math.hypot(dx, dy)
            if length <= 1:
                continue
            nx, ny = -dy / length, dx / length
            count = max(1, int(marker.get("count", 1)))
            # Keep a group of equal-length ticks visually compact around the
            # segment midpoint.  Spreading them over the whole segment makes
            # a two-tick mark look like two unrelated marks.
            tick_spacing = min(
                marker_width * 4.0,
                length * 0.18 / max(count - 1, 1),
            )
            ux, uy = dx / length, dy / length
            for index in range(count):
                offset = (index - (count - 1) / 2.0) * tick_spacing
                cx = start[0] + dx * 0.5 + ux * offset
                cy = start[1] + dy * 0.5 + uy * offset
                half = max(5.0, marker_width * 2.2)
                tick_start = (cx - nx * half, cy - ny * half)
                tick_end = (cx + nx * half, cy + ny * half)
                draw.line((tick_start, tick_end), fill="#000000", width=marker_width)
                obstacles.add_segment(tick_start, tick_end, marker_width)
        elif kind == "parallel":
            segment = marker.get("segment") or []
            start = get_point(segment[0]) if len(segment) >= 1 else None
            end = get_point(segment[1]) if len(segment) >= 2 else None
            if start is None or end is None:
                continue
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = math.hypot(dx, dy)
            if length <= 1:
                continue
            ux, uy = dx / length, dy / length
            nx, ny = -uy, ux
            count = max(1, int(marker.get("count", 1)))
            for index in range(count):
                t = (index + 1) / (count + 1)
                cx, cy = start[0] + dx * t, start[1] + dy * t
                half = max(5.0, marker_width * 2.4)
                back = max(4.0, marker_width * 1.8)
                tip = (cx + ux * back, cy + uy * back)
                wing_a = (cx - ux * half + nx * half, cy - uy * half + ny * half)
                wing_b = (cx - ux * half - nx * half, cy - uy * half - ny * half)
                for wing in (wing_a, wing_b):
                    draw.line((wing, tip), fill="#000000", width=marker_width)
                    obstacles.add_segment(wing, tip, marker_width)


def render_visual_hints_figure(
    *,
    point_coords: dict[str, Any],
    visible_segments: Iterable[Iterable[Any]],
    output_path: Path,
    pixels: int = 512,
    markers: Iterable[dict[str, Any]] = (),
    supersample: int = 3,
    show_parallel_markers: bool = False,
) -> dict[str, Any]:
    """Render a centered white-background visual skeleton with black labels.

    This entry point is independent of proof drawing.  It is intended for
    hybrid-generation images where the solver already produced stable point
    coordinates and the visual-hints JSON supplies the visible skeleton.
    """

    from PIL import Image, ImageDraw

    if pixels <= 0 or supersample <= 0:
        raise ValueError("pixels and supersample must be positive")
    marker_list = [marker for marker in markers if isinstance(marker, dict)]
    normalized_points = _visual_normalize_coords(
        point_coords,
        pixels=pixels,
        supersample=supersample,
        geometry_bounds=_visual_marker_bounds(
            _visual_clean_point_coords(point_coords),
            marker_list,
        ),
    )
    point_names = set(normalized_points)
    segments: set[tuple[str, str]] = set()
    for raw_segment in visible_segments:
        values = list(raw_segment) if isinstance(raw_segment, (list, tuple)) else []
        if len(values) < 2:
            continue
        key = _visual_segment_key(values[0], values[1])
        if key[0] != key[1] and key[0] in point_names and key[1] in point_names:
            segments.add(key)

    scale = int(supersample)
    canvas = pixels * scale
    image = Image.new("RGB", (canvas, canvas), VISUAL_RENDER_STYLE["background"])
    draw = ImageDraw.Draw(image)
    line_width = max(2, round(pixels / 220)) * scale
    marker_width = max(1, round(pixels / 300)) * scale
    point_radius = max(3, round(pixels / 125)) * scale
    font = _visual_font(max(16, round(pixels / 24)) * scale)
    obstacles = _VisualObstacles()

    for left, right in sorted(segments):
        start, end = normalized_points[left], normalized_points[right]
        draw.line((start, end), fill="#000000", width=line_width)
        obstacles.add_segment(start, end, line_width + 2 * scale)

    filtered_markers = (
        marker
        for marker in marker_list
        if show_parallel_markers or str(marker.get("kind", "")).lower() != "parallel"
    )
    _visual_draw_markers(
        draw,
        normalized_points,
        filtered_markers,
        obstacles,
        marker_width=marker_width,
    )

    for name, point in sorted(normalized_points.items()):
        x, y = point
        draw.ellipse(
            (x - point_radius, y - point_radius, x + point_radius, y + point_radius),
            fill="#000000",
        )
        obstacles.add_point(point, point_radius + scale)

    label_boxes: dict[str, list[int]] = {}
    collision_labels: list[str] = []
    for name, point in sorted(normalized_points.items()):
        label = name.upper()
        position, box, collision_free = _visual_place_label(
            draw,
            text=label,
            point=point,
            font=font,
            obstacles=obstacles,
            canvas=canvas,
            line_width=line_width,
            label_margin=3 * scale,
        )
        draw.text(position, label, fill="#000000", font=font)
        obstacles.add_box(box)
        if not collision_free:
            collision_labels.append(name)
        label_boxes[name] = [
            max(0, round(box[0] / scale)),
            max(0, round(box[1] / scale)),
            min(pixels - 1, round(box[2] / scale)),
            min(pixels - 1, round(box[3] / scale)),
        ]

    if scale > 1:
        image = image.resize((pixels, pixels), Image.Resampling.LANCZOS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")
    return {
        "image_path": str(output_path),
        "point_coords_grid": {
            name: [round(point[0] / scale), round(point[1] / scale)]
            for name, point in normalized_points.items()
        },
        "text_point_boxes_grid": label_boxes,
        "visible_segments": [list(segment) for segment in sorted(segments)],
        "collision_labels": collision_labels,
        "visual_style": {
            "background": "#ffffff",
            "line_color": "#000000",
            "point_color": "#000000",
            "label_color": "#000000",
            "marker_color": "#000000",
            "show_parallel_markers": bool(show_parallel_markers),
            "pixels": pixels,
            "line_width": line_width / scale,
            "point_radius": point_radius / scale,
            "font_size": (
                getattr(font, "size", None) / scale
                if getattr(font, "size", None) is not None
                else None
            ),
        },
    }
