from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:
    from newclid.statement import Statement


@dataclass
class MetricConstraint:
    name: str
    statement: "Statement | None"
    residual_fn: Callable[[np.ndarray], list[float]]
    loss_weight: float = 1.0
    validate_tol: float = 5e-5

    def raw_residual(self, x: np.ndarray) -> list[float]:
        return self.residual_fn(x)

    def residual(self, x: np.ndarray) -> list[float]:
        scale = float(np.sqrt(max(self.loss_weight, 0.0)))
        return [value * scale for value in self.residual_fn(x)]


def wrap_periodic_delta(value: float, target: float, period: float) -> float:
    half = period / 2.0
    return ((value - target + half) % period) - half


def concyclic_residual(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> float:
    mat = np.array(
        [
            [ax, ay, ax * ax + ay * ay, 1.0],
            [bx, by, bx * bx + by * by, 1.0],
            [cx, cy, cx * cx + cy * cy, 1.0],
            [dx, dy, dx * dx + dy * dy, 1.0],
        ],
        dtype=float,
    )
    return float(np.linalg.det(mat))


def fit_circle_residuals(
    points: list[tuple[float, float]],
) -> tuple[list[float], dict[str, float] | None]:
    if len(points) < 3:
        return [1.0], None
    xy = np.asarray(points, dtype=float)
    centered = xy - np.mean(xy, axis=0, keepdims=True)
    span = float(max(np.ptp(centered[:, 0]), np.ptp(centered[:, 1]), 1.0))
    x = centered[:, 0] / span
    y = centered[:, 1] / span
    a = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(points), dtype=float)])
    b = x * x + y * y
    try:
        sol, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return [1.0], None
    if rank < 3:
        return [1.0], None
    cx_n, cy_n, c0 = (float(v) for v in sol)
    radius2_n = cx_n * cx_n + cy_n * cy_n + c0
    if radius2_n <= 1e-12:
        return [1.0], None
    radius_n = float(np.sqrt(radius2_n))
    dists_n = np.sqrt((x - cx_n) ** 2 + (y - cy_n) ** 2)
    residuals = [float((dist - radius_n) / max(radius_n, 1e-6)) for dist in dists_n]
    return residuals, {
        "center_x": float(cx_n * span + np.mean(xy[:, 0])),
        "center_y": float(cy_n * span + np.mean(xy[:, 1])),
        "radius": float(radius_n * span),
    }
