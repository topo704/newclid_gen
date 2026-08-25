from __future__ import annotations

from typing import Optional

import numpy as np

from newclid.numerical import close_enough, nearly_zero
from newclid.numerical.geometries import PointNum


def ordinary_angle(a: PointNum, b: PointNum, c: PointNum) -> Optional[float]:
    ba = a - b
    bc = c - b
    norm_ba = np.sqrt(ba.dot(ba))
    norm_bc = np.sqrt(bc.dot(bc))
    if nearly_zero(norm_ba) or nearly_zero(norm_bc):
        return None
    cosine = ba.dot(bc) / (norm_ba * norm_bc)
    cosine = min(1.0, max(-1.0, float(cosine)))
    ang = float(np.arccos(cosine))
    if close_enough(ang, np.pi):
        return float(np.pi)
    if close_enough(ang, 0.0):
        return 0.0
    return ang


def ordinary_angle_relation(
    first: float, second: float, *, tol: float = 1e-9
) -> str:
    if abs(first - second) < tol:
        return "equal"
    if abs(first + second - np.pi) < tol:
        return "supplementary"
    return "unknown"
