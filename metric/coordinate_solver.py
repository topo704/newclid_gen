from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import least_squares

from newclid.metric.constraints import (
    MetricConstraint,
    fit_circle_residuals,
)

if TYPE_CHECKING:
    from newclid.dependencies.symbols import Point
    from newclid.formulations.clause import Clause
    from newclid.statement import Statement


def _to_float(v: Any) -> float:
    if isinstance(v, Fraction):
        return float(v)
    return float(v)


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(min(max(v, lo), hi))


@dataclass
class MetricSolveReport:
    success: bool
    message: str
    iterations: int
    max_residual: float
    total_loss: float
    constraints_satisfied: bool
    optimization_stable: bool
    failed_constraints: list[dict[str, Any]]
    constraint_rows: list[dict[str, Any]]
    coords: np.ndarray

    def to_debug_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "message": self.message,
            "iterations": self.iterations,
            "max_residual": self.max_residual,
            "total_loss": self.total_loss,
            "constraints_satisfied": self.constraints_satisfied,
            "optimization_stable": self.optimization_stable,
            "failed_constraints": self.failed_constraints,
            "constraint_rows": self.constraint_rows,
        }


class MetricCoordinateSolver:
    HUGE_LOSS_GUARD = 1e3

    SUPPORTED = {
        "coll",
        "ncoll",
        "perp",
        "para",
        "cong",
        "midp",
        "angle_bisector",
        "cyclic",
        "circle",
        "eqangle",
        "eqratio",
        "lconst",
        "l2const",
        "rconst",
        "r2const",
        "aconst",
        "cosconst",
        "sinconst",
        "tanconst",
        "angle3_const",
        "angle3_eq",
        "angle3_supp",
        "length_affine",
        "angle3_affine",
        "area3_affine",
        "pconst",
        "radius_const",
        "circumference_const",
        "arc_measure_const",
        "arc_length_const",
        "shape",
        "secant",
        "tangent",
        "incenter",
        "incenter2",
    }

    DEFAULT_VALIDATE_TOLS = {
        "coll": 2.5e-3,
        "ncoll": 1.0e-4,
        "perp": 3e-3,
        "para": 3e-3,
        "cong": 1.0e-2,
        "midp": 6e-3,
        "angle_bisector": 8e-3,
        "cyclic": 8e-3,
        "circle": 8e-3,
        "eqangle": 6e-3,
        "eqratio": 8e-3,
        "lconst": 6e-3,
        "l2const": 8e-3,
        "rconst": 8e-3,
        "r2const": 8e-3,
        "aconst": 6e-3,
        "cosconst": 6e-3,
        "sinconst": 6e-3,
        "tanconst": 8e-3,
        "angle3_const": 6e-3,
        "angle3_eq": 6e-3,
        "angle3_supp": 6e-3,
        "length_affine": 8e-3,
        "angle3_affine": 8e-3,
        "area3_affine": 8e-3,
        "pconst": 8e-3,
        "radius_const": 8e-3,
        "circumference_const": 8e-3,
        "arc_measure_const": 8e-3,
        "arc_length_const": 8e-3,
        "shape": 1.0e-2,
        "secant": 2.5e-3,
        "tangent": 3e-3,
    }

    def __init__(
        self,
        points: list["Point"],
        constraints: list["Statement"],
        *,
        prior_weight: float = 1e-6,
        coordinate_priors: dict[str, tuple[float, float]] | None = None,
        coordinate_prior_weight: float = 1e-3,
        anchor_coordinate_priors: dict[str, tuple[float, float]] | None = None,
        anchor_coordinate_prior_weight: float = 1e-2,
        anchor_coordinate_prior_delta: float = 2.5e-1,
        line_priors: dict[str, dict[str, Any]] | None = None,
        line_prior_weight: float = 1e-3,
        min_separation: float | None = None,
        separation_weight: float = 1e-2,
        structural_weight: float = 1.0,
        metric_weight: float = 1.0,
        angle_weight: float = 1.0,
        residual_tol: float = 5e-5,
        total_loss_tol: float = 5e-2,
        max_nfev: int = 4000,
        debug: bool = False,
        parameterize_carriers: bool = False,
        validate_tolerances: dict[str, float] | None = None,
        segment_min_length: float | None = None,
        segment_regularizer_weight: float = 2e-2,
        gauge_weight: float = 5.0,
        construction_clauses: list["Clause"] | None = None,
        construction_nondegeneracy_eps: float = 5e-2,
        construction_nondegeneracy_weight: float = 2.0,
    ):
        self.points = points
        self.constraints = constraints
        self.prior_weight = prior_weight
        self.coordinate_prior_weight = coordinate_prior_weight
        self.anchor_coordinate_prior_weight = anchor_coordinate_prior_weight
        self.anchor_coordinate_prior_delta = anchor_coordinate_prior_delta
        self.line_prior_weight = line_prior_weight
        self.separation_weight = separation_weight
        self.structural_weight = structural_weight
        self.metric_weight = metric_weight
        self.angle_weight = angle_weight
        self.residual_tol = residual_tol
        self.total_loss_tol = total_loss_tol
        self.max_nfev = max_nfev
        self.debug = debug
        self.parameterize_carriers = parameterize_carriers
        self.segment_regularizer_weight = segment_regularizer_weight
        self.gauge_weight = gauge_weight
        self.construction_clauses = construction_clauses or []
        self.construction_nondegeneracy_eps = construction_nondegeneracy_eps
        self.construction_nondegeneracy_weight = construction_nondegeneracy_weight
        self.validate_tolerances = dict(self.DEFAULT_VALIDATE_TOLS)
        if validate_tolerances:
            self.validate_tolerances.update(validate_tolerances)

        self.pidx = {p.name: i for i, p in enumerate(points)}
        self.used_segments: set[tuple[str, str]] = set()
        self.cyclic_fits: dict[str, dict[str, float]] = {}
        self.carrier_defs: dict[str, dict[str, Any]] = {}
        self.xy_var_idx: dict[str, int] = {}
        self.t_var_idx: dict[str, int] = {}
        self.coordinate_priors_by_name: dict[str, tuple[float, float]] = {}
        self.anchor_coordinate_priors_by_name: dict[str, tuple[float, float]] = {}
        self.line_priors: list[dict[str, Any]] = []

        self._init_normalization()
        self._init_line_priors(line_priors)
        self._build_x0_and_priors(coordinate_priors, anchor_coordinate_priors)

        span_x = (
            float(np.max(self.initial_point_xy[:, 0]) - np.min(self.initial_point_xy[:, 0]))
            if len(points)
            else 0.0
        )
        span_y = (
            float(np.max(self.initial_point_xy[:, 1]) - np.min(self.initial_point_xy[:, 1]))
            if len(points)
            else 0.0
        )
        span = max(span_x, span_y, 1.0)
        self.min_separation = (
            min_separation if min_separation is not None else max(span * 1e-3, 1e-4)
        )
        self.segment_min_length = (
            segment_min_length if segment_min_length is not None else max(span * 5e-3, 5e-4)
        )

        self.metric_constraints: list[MetricConstraint] = []
        self.unsupported_constraints: list["Statement"] = []
        self._build_metric_constraints()
        self._build_construction_constraints()
        self.used_segments = {
            seg for seg in self.used_segments if seg[0] in self.pidx and seg[1] in self.pidx
        }

    def _has_absolute_scale_constraint(self) -> bool:
        absolute = {"lconst", "l2const"}
        return any(st.predicate.NAME in absolute for st in self.constraints)

    def _init_normalization(self) -> None:
        missing_numeric = [
            getattr(point, "name", repr(point))
            for point in self.points
            if getattr(point, "num", None) is None
        ]
        if missing_numeric:
            raise ValueError(
                "MetricCoordinateSolver received points without numeric "
                f"coordinates: {sorted(missing_numeric)}. "
                "Check visual-label canonicalization and metric initialization."
            )
        raw = np.array([[p.num.x, p.num.y] for p in self.points], dtype=float)
        self.raw_anchor_origin = raw[0].copy() if len(raw) else np.zeros(2, dtype=float)
        self.has_absolute_scale = self._has_absolute_scale_constraint()
        if len(raw) >= 2:
            anchor_idx = 1
            while anchor_idx < len(raw) and np.linalg.norm(raw[anchor_idx] - raw[0]) < 1e-8:
                anchor_idx += 1
            if anchor_idx >= len(raw):
                anchor_idx = 1 if len(raw) > 1 else 0
        else:
            anchor_idx = 0
        self.anchor_a_idx = 0 if len(raw) else None
        self.anchor_b_idx = anchor_idx if len(raw) > 1 else None

        if len(raw) >= 2 and self.anchor_b_idx is not None:
            basis = raw[self.anchor_b_idx] - raw[self.anchor_a_idx]
            basis_len = float(np.linalg.norm(basis))
            if basis_len < 1e-8:
                basis = np.array([1.0, 0.0], dtype=float)
                basis_len = 1.0
        else:
            basis = np.array([1.0, 0.0], dtype=float)
            basis_len = 1.0

        span = float(max(np.ptp(raw[:, 0]) if len(raw) else 0.0, np.ptp(raw[:, 1]) if len(raw) else 0.0, 1.0))
        self.scale = basis_len if not self.has_absolute_scale else max(span, 1.0)
        angle = float(np.arctan2(basis[1], basis[0]))
        c = float(np.cos(-angle))
        s = float(np.sin(-angle))
        self.rot = np.array([[c, -s], [s, c]], dtype=float)
        self.rot_inv = self.rot.T

        norm_xy = []
        for xy in raw:
            centered = xy - self.raw_anchor_origin
            rotated = self.rot @ centered
            norm_xy.append(rotated / self.scale)
        self.initial_point_xy = np.asarray(norm_xy, dtype=float) if len(norm_xy) else np.zeros((0, 2), dtype=float)

        if self.anchor_a_idx is not None:
            self.gauge_target_a = self.initial_point_xy[self.anchor_a_idx].copy()
        else:
            self.gauge_target_a = np.zeros(2, dtype=float)
        if self.anchor_b_idx is not None:
            self.gauge_target_b = self.initial_point_xy[self.anchor_b_idx].copy()
            self.gauge_target_b[1] = 0.0
            if not self.has_absolute_scale:
                self.gauge_target_b[0] = 1.0
        else:
            self.gauge_target_b = np.array([1.0, 0.0], dtype=float)

    def _normalize_xy(self, xy: tuple[float, float]) -> tuple[float, float]:
        vec = np.array([xy[0], xy[1]], dtype=float) - self.raw_anchor_origin
        out = (self.rot @ vec) / self.scale
        return float(out[0]), float(out[1])

    def _denormalize_xy(self, xy: tuple[float, float]) -> tuple[float, float]:
        vec = self.rot_inv @ (np.array([xy[0], xy[1]], dtype=float) * self.scale)
        out = vec + self.raw_anchor_origin
        return float(out[0]), float(out[1])

    def _init_line_priors(self, line_priors: dict[str, dict[str, Any]] | None) -> None:
        if not line_priors:
            return
        for name, prior in line_priors.items():
            kind = prior.get("kind")
            if kind == "on_line":
                a_name = prior.get("a")
                b_name = prior.get("b")
                if name in self.pidx and a_name in self.pidx and b_name in self.pidx:
                    self.line_priors.append(
                        {
                            "kind": kind,
                            "point_name": name,
                            "point_idx": self.pidx[name],
                            "a_idx": self.pidx[a_name],
                            "b_idx": self.pidx[b_name],
                            "t": float(prior.get("t", 0.0)),
                        }
                    )
                continue
            if kind in {"on_pline", "on_tline"}:
                origin_name = prior.get("origin")
                u_name = prior.get("u")
                v_name = prior.get("v")
                if (
                    name in self.pidx
                    and origin_name in self.pidx
                    and u_name in self.pidx
                    and v_name in self.pidx
                ):
                    self.line_priors.append(
                        {
                            "kind": kind,
                            "point_name": name,
                            "point_idx": self.pidx[name],
                            "origin_idx": self.pidx[origin_name],
                            "u_idx": self.pidx[u_name],
                            "v_idx": self.pidx[v_name],
                            "t": float(prior.get("t", 0.0)),
                        }
                    )
        if self.parameterize_carriers:
            for prior in self.line_priors:
                self.carrier_defs[prior["point_name"]] = prior

    def _build_x0_and_priors(
        self,
        coordinate_priors: dict[str, tuple[float, float]] | None,
        anchor_coordinate_priors: dict[str, tuple[float, float]] | None,
    ) -> None:
        x0_parts: list[float] = []
        for i, p in enumerate(self.points):
            px, py = self.initial_point_xy[i] if len(self.initial_point_xy) else (0.0, 0.0)
            if p.name in self.carrier_defs:
                self.t_var_idx[p.name] = len(x0_parts)
                prior = self.carrier_defs[p.name]
                x0_parts.append(float(prior.get("t", 0.0)))
            else:
                self.xy_var_idx[p.name] = len(x0_parts)
                x0_parts.extend([float(px), float(py)])
        self.x0 = np.array(x0_parts, dtype=float)
        self.coordinate_priors: dict[int, tuple[float, float]] = {}
        if coordinate_priors:
            for name, prior in coordinate_priors.items():
                if name not in self.pidx:
                    continue
                nxy = self._normalize_xy(prior)
                self.coordinate_priors[self.pidx[name]] = nxy
                self.coordinate_priors_by_name[name] = nxy
        self.anchor_coordinate_priors: dict[int, tuple[float, float]] = {}
        if anchor_coordinate_priors:
            for name, prior in anchor_coordinate_priors.items():
                if name not in self.pidx:
                    continue
                nxy = self._normalize_xy(prior)
                self.anchor_coordinate_priors[self.pidx[name]] = nxy
                self.anchor_coordinate_priors_by_name[name] = nxy

    @staticmethod
    def _seg_key(p: "Point", q: "Point") -> tuple[str, str]:
        return tuple(sorted((p.name, q.name)))

    def _register_segment(self, p: "Point", q: "Point") -> None:
        self.used_segments.add(self._seg_key(p, q))

    def _xy(
        self,
        x: np.ndarray,
        p: "Point",
        cache: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[float, float]:
        if cache is not None and p.name in cache:
            return cache[p.name]
        if p.name in self.carrier_defs:
            prior = self.carrier_defs[p.name]
            t_val = x[self.t_var_idx[p.name]]
            if prior["kind"] == "on_line":
                a = self.points[prior["a_idx"]]
                b = self.points[prior["b_idx"]]
                ax, ay = self._xy(x, a, cache)
                bx, by = self._xy(x, b, cache)
                value = (ax + t_val * (bx - ax), ay + t_val * (by - ay))
            else:
                origin = self.points[prior["origin_idx"]]
                u = self.points[prior["u_idx"]]
                v = self.points[prior["v_idx"]]
                ox, oy = self._xy(x, origin, cache)
                ux, uy = self._xy(x, u, cache)
                vx2, vy2 = self._xy(x, v, cache)
                dx = vx2 - ux
                dy = vy2 - uy
                if prior["kind"] == "on_tline":
                    dx, dy = -dy, dx
                value = (ox + t_val * dx, oy + t_val * dy)
        else:
            i = self.xy_var_idx[p.name]
            value = (float(x[i]), float(x[i + 1]))
        if cache is not None:
            cache[p.name] = value
        return value

    def _flatten_point_coords(self, x: np.ndarray) -> np.ndarray:
        vals = np.zeros(len(self.points) * 2, dtype=float)
        cache: dict[str, tuple[float, float]] = {}
        for i, p in enumerate(self.points):
            nxy = self._xy(x, p, cache)
            px, py = self._denormalize_xy(nxy)
            vals[2 * i] = px
            vals[2 * i + 1] = py
        return vals

    def _vec(self, x: np.ndarray, p: "Point", q: "Point") -> tuple[float, float]:
        px, py = self._xy(x, p)
        qx, qy = self._xy(x, q)
        return qx - px, qy - py

    def _len2(self, x: np.ndarray, p: "Point", q: "Point") -> float:
        vx, vy = self._vec(x, p, q)
        return vx * vx + vy * vy

    def _length(self, x: np.ndarray, p: "Point", q: "Point") -> float:
        return float(np.sqrt(max(self._len2(x, p, q), 1e-18)))

    def _dot(self, x: np.ndarray, p: "Point", q: "Point", r: "Point", s: "Point") -> float:
        vx1, vy1 = self._vec(x, p, q)
        vx2, vy2 = self._vec(x, r, s)
        return vx1 * vx2 + vy1 * vy2

    def _cross(self, x: np.ndarray, p: "Point", q: "Point", r: "Point", s: "Point") -> float:
        vx1, vy1 = self._vec(x, p, q)
        vx2, vy2 = self._vec(x, r, s)
        return vx1 * vy2 - vy1 * vx2

    def _unit_vec(self, x: np.ndarray, p: "Point", q: "Point") -> tuple[float, float]:
        vx, vy = self._vec(x, p, q)
        n = max(float(np.hypot(vx, vy)), 1e-8)
        return vx / n, vy / n

    def _line_angle_components(
        self, x: np.ndarray, a: "Point", b: "Point", c: "Point", d: "Point"
    ) -> tuple[float, float]:
        u1x, u1y = self._unit_vec(x, a, b)
        u2x, u2y = self._unit_vec(x, c, d)
        cosv = _clamp(u1x * u2x + u1y * u2y, -1.0, 1.0)
        sinv = _clamp(u1x * u2y - u1y * u2x, -1.0, 1.0)
        return cosv, sinv

    def _line_angle_pi_components(
        self, x: np.ndarray, a: "Point", b: "Point", c: "Point", d: "Point"
    ) -> tuple[float, float]:
        cosv, sinv = self._line_angle_components(x, a, b, c, d)
        return _clamp(cosv * cosv - sinv * sinv, -1.0, 1.0), _clamp(
            2.0 * sinv * cosv,
            -1.0,
            1.0,
        )

    def _ordinary_angle_components(
        self, x: np.ndarray, a: "Point", b: "Point", c: "Point"
    ) -> tuple[float, float]:
        bax, bay = self._unit_vec(x, b, a)
        bcx, bcy = self._unit_vec(x, b, c)
        cosv = _clamp(bax * bcx + bay * bcy, -1.0, 1.0)
        sinv = _clamp(abs(bax * bcy - bay * bcx), 0.0, 1.0)
        return cosv, sinv

    def _ordinary_angle_value(self, x: np.ndarray, a: "Point", b: "Point", c: "Point") -> float:
        cosv, sinv = self._ordinary_angle_components(x, a, b, c)
        return float(np.arctan2(max(sinv, 0.0), cosv))

    def _arc_angle_value(self, x: np.ndarray, o: "Point", a: "Point", b: "Point", middle: "Point | None" = None) -> float:
        theta = self._ordinary_angle_value(x, a, o, b)
        if middle is None:
            return theta
        ox, oy = self._xy(x, o)
        ax, ay = self._xy(x, a)
        mx, my = self._xy(x, middle)
        bx, by = self._xy(x, b)
        tau = 2 * np.pi
        ta = float(np.arctan2(ay - oy, ax - ox)) % tau
        tm = float(np.arctan2(my - oy, mx - ox)) % tau
        tb = float(np.arctan2(by - oy, bx - ox)) % tau

        def ccw_delta(start: float, end: float) -> float:
            return (end - start) % tau

        ab = ccw_delta(ta, tb)
        if ab <= np.pi:
            contains = ccw_delta(ta, tm) <= ab + 1e-7
        else:
            contains = ccw_delta(tb, tm) <= (tau - ab) + 1e-7
        return theta if contains else tau - theta

    def _triangle_area_value(self, x: np.ndarray, a: "Point", b: "Point", c: "Point") -> float:
        ax, ay = self._xy(x, a)
        bx, by = self._xy(x, b)
        cx, cy = self._xy(x, c)
        cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        return 0.5 * float(np.sqrt(cross * cross + 1e-12))

    def _constraint_weight(self, name: str) -> float:
        if name in {
            "coll",
            "perp",
            "para",
            "secant",
            "tangent",
            "midp",
            "angle_bisector",
            "cyclic",
            "circle",
            "eqangle",
            "angle3_eq",
            "angle3_supp",
        }:
            return self.structural_weight
        if name == "ncoll":
            return self.construction_nondegeneracy_weight
        if name in {"cong", "lconst", "l2const", "rconst", "r2const", "eqratio"}:
            return self.metric_weight
        if name in {"aconst", "angle3_const", "cosconst", "sinconst", "tanconst", "angle3_affine"}:
            return self.angle_weight
        if name in {"length_affine", "area3_affine"}:
            return self.metric_weight
        if name in {"pconst", "radius_const", "circumference_const", "arc_length_const"}:
            return self.metric_weight
        if name == "arc_measure_const":
            return self.angle_weight
        return 1.0

    def _constraint_tol(self, name: str) -> float:
        return float(self.validate_tolerances.get(name, self.residual_tol))

    def _normalized_cross_mag(self, x: np.ndarray, p: "Point", q: "Point", r: "Point") -> float:
        v1x, v1y = self._vec(x, p, q)
        v2x, v2y = self._vec(x, p, r)
        denom = max(float(np.hypot(v1x, v1y) * np.hypot(v2x, v2y)), 1e-8)
        return abs(v1x * v2y - v1y * v2x) / denom

    def _nondegeneracy_penalty(self, x: np.ndarray, p: "Point", q: "Point", r: "Point") -> float:
        return max(0.0, self.construction_nondegeneracy_eps - self._normalized_cross_mag(x, p, q, r))

    def _append_constraint(self, name: str, stmt: "Statement", residual_fn) -> None:
        self.metric_constraints.append(
            MetricConstraint(
                name=name,
                statement=stmt,
                residual_fn=residual_fn,
                loss_weight=self._constraint_weight(name),
                validate_tol=self._constraint_tol(name),
            )
        )

    def _append_construction_constraint(self, name: str, residual_fn) -> None:
        self.metric_constraints.append(
            MetricConstraint(
                name=name,
                statement=None,
                residual_fn=residual_fn,
                loss_weight=self.construction_nondegeneracy_weight,
                validate_tol=self.residual_tol,
            )
        )

    def _build_construction_constraints(self) -> None:
        if not self.construction_clauses:
            return
        point_map = {p.name: p for p in self.points}
        for clause in self.construction_clauses:
            for sentence in clause.sentences:
                if not sentence:
                    continue
                name = sentence[0]
                if name == "triangle" and len(sentence) >= 4:
                    a = point_map.get(sentence[1]); b = point_map.get(sentence[2]); c = point_map.get(sentence[3])
                    if None in (a, b, c):
                        continue
                    self._register_segment(a, b)
                    self._register_segment(a, c)
                    self._append_construction_constraint(
                        "construction_triangle_nondegenerate",
                        lambda x, a=a, b=b, c=c: [self._nondegeneracy_penalty(x, a, b, c)],
                    )
                elif name == "parallelogram" and len(sentence) >= 5:
                    a = point_map.get(sentence[1]); b = point_map.get(sentence[2]); c = point_map.get(sentence[3]); d = point_map.get(sentence[4])
                    if None in (a, b, c, d):
                        continue
                    for p, q in ((a, b), (b, c), (c, d), (a, d)):
                        self._register_segment(p, q)
                    self._append_construction_constraint(
                        "construction_parallelogram",
                        lambda x, a=a, b=b, c=c, d=d: [
                            self._xy(x, d)[0] - self._xy(x, a)[0] - self._xy(x, c)[0] + self._xy(x, b)[0],
                            self._xy(x, d)[1] - self._xy(x, a)[1] - self._xy(x, c)[1] + self._xy(x, b)[1],
                            self._nondegeneracy_penalty(x, a, b, d),
                        ],
                    )
                elif name == "rectangle" and len(sentence) >= 5:
                    a = point_map.get(sentence[1]); b = point_map.get(sentence[2]); c = point_map.get(sentence[3]); d = point_map.get(sentence[4])
                    if None in (a, b, c, d):
                        continue
                    for p, q in ((a, b), (b, c), (c, d), (a, d)):
                        self._register_segment(p, q)
                    self._append_construction_constraint(
                        "construction_rectangle",
                        lambda x, a=a, b=b, c=c, d=d: [
                            self._xy(x, d)[0] - self._xy(x, a)[0] - self._xy(x, c)[0] + self._xy(x, b)[0],
                            self._xy(x, d)[1] - self._xy(x, a)[1] - self._xy(x, c)[1] + self._xy(x, b)[1],
                            self._dot(x, a, b, a, d) / max(self._length(x, a, b) * self._length(x, a, d), 1e-8),
                            self._nondegeneracy_penalty(x, a, b, d),
                        ],
                    )
                elif name in {"square", "isquare"} and len(sentence) >= 5:
                    a = point_map.get(sentence[1]); b = point_map.get(sentence[2]); c = point_map.get(sentence[3]); d = point_map.get(sentence[4])
                    if None in (a, b, c, d):
                        continue
                    for p, q in ((a, b), (b, c), (c, d), (a, d)):
                        self._register_segment(p, q)
                    self._append_construction_constraint(
                        "construction_square",
                        lambda x, a=a, b=b, c=c, d=d: [
                            self._xy(x, d)[0] - self._xy(x, a)[0] - self._xy(x, c)[0] + self._xy(x, b)[0],
                            self._xy(x, d)[1] - self._xy(x, a)[1] - self._xy(x, c)[1] + self._xy(x, b)[1],
                            self._dot(x, a, b, a, d) / max(self._length(x, a, b) * self._length(x, a, d), 1e-8),
                            (self._length(x, a, b) - self._length(x, a, d)) / max(self._length(x, a, b), self._length(x, a, d), 1e-8),
                            self._nondegeneracy_penalty(x, a, b, d),
                        ],
                    )
                elif name in {"trapezoid", "r_trapezoid", "iso_trapezoid"} and len(sentence) >= 5:
                    a = point_map.get(sentence[1]); b = point_map.get(sentence[2]); c = point_map.get(sentence[3]); d = point_map.get(sentence[4])
                    if None in (a, b, c, d):
                        continue
                    for p, q in ((a, b), (c, d), (a, d)):
                        self._register_segment(p, q)
                    self._append_construction_constraint(
                        "construction_trapezoid",
                        lambda x, a=a, b=b, c=c, d=d: [
                            self._cross(x, a, b, c, d) / max(self._length(x, a, b) * self._length(x, c, d), 1e-8),
                            self._nondegeneracy_penalty(x, a, b, d),
                        ],
                    )

    def _build_metric_constraints(self) -> None:
        for stmt in self.constraints:
            name = stmt.predicate.NAME
            args = stmt.args
            if name not in self.SUPPORTED:
                self.unsupported_constraints.append(stmt)
                continue

            if name == "shape":
                if len(args) < 4:
                    self.unsupported_constraints.append(stmt)
                    continue
                shape = args[0]
                pts = args[1:]
                if not all(hasattr(p, "name") for p in pts):
                    self.unsupported_constraints.append(stmt)
                    continue
                for i in range(len(pts)):
                    self._register_segment(pts[i], pts[(i + 1) % len(pts)])

                def _para_res(x: np.ndarray, p, q, r, s) -> float:
                    scale = max(self._length(x, p, q) * self._length(x, r, s), 1e-8)
                    return self._cross(x, p, q, r, s) / scale

                def _perp_res(x: np.ndarray, p, q, r, s) -> float:
                    scale = max(self._length(x, p, q) * self._length(x, r, s), 1e-8)
                    return self._dot(x, p, q, r, s) / scale

                def _cong_res(x: np.ndarray, p, q, r, s) -> float:
                    lpq = self._length(x, p, q)
                    lrs = self._length(x, r, s)
                    scale = max((lpq + lrs) * 0.5, 1e-6)
                    return (lpq - lrs) / scale

                def _line_dist2(x: np.ndarray, p, a, b) -> float:
                    denom = max(self._length(x, a, b) ** 2, 1e-8)
                    cross = self._cross(x, a, b, a, p)
                    return (cross * cross) / denom

                if shape in {
                    "rectangle",
                    "square",
                    "parallelogram",
                    "rhombus",
                    "trapezoid",
                    "kite",
                    "quadrilateral",
                }:
                    if len(pts) != 4:
                        self.unsupported_constraints.append(stmt)
                        continue
                    a, b, c, d = pts

                    def _res(x: np.ndarray, shape=shape, a=a, b=b, c=c, d=d) -> list[float]:
                        residuals: list[float] = []
                        if shape in {"rectangle", "square", "parallelogram", "rhombus"}:
                            residuals.extend(
                                [
                                    _para_res(x, a, b, c, d),
                                    _para_res(x, a, d, b, c),
                                ]
                            )
                        if shape == "parallelogram":
                            residuals.extend(
                                [
                                    _cong_res(x, a, b, c, d),
                                    _cong_res(x, a, d, b, c),
                                ]
                            )
                        if shape in {"rectangle", "square"}:
                            residuals.extend(
                                [
                                    _perp_res(x, a, b, b, c),
                                    _cong_res(x, a, c, b, d),
                                ]
                            )
                        if shape == "square":
                            residuals.extend(
                                [
                                    _cong_res(x, a, b, b, c),
                                    _cong_res(x, b, c, c, d),
                                    _cong_res(x, c, d, d, a),
                                    _perp_res(x, a, c, b, d),
                                ]
                            )
                        elif shape == "rhombus":
                            residuals.extend(
                                [
                                    _cong_res(x, a, b, b, c),
                                    _perp_res(x, a, c, b, d),
                                ]
                            )
                        elif shape == "trapezoid":
                            residuals.append(_para_res(x, a, b, c, d))
                        elif shape == "kite":
                            residuals.extend(
                                [
                                    _cong_res(x, a, b, a, d),
                                    _cong_res(x, c, b, c, d),
                                    _perp_res(x, a, c, b, d),
                                ]
                            )
                        if shape != "quadrilateral":
                            residuals.append(self._nondegeneracy_penalty(x, a, b, d))
                        return residuals

                    self._append_constraint(name, stmt, _res)
                elif shape == "regular_polygon":
                    if len(pts) < 3:
                        self.unsupported_constraints.append(stmt)
                        continue

                    def _res(x: np.ndarray, pts=pts) -> list[float]:
                        residuals = [
                            _cong_res(x, pts[0], pts[1], pts[i], pts[(i + 1) % len(pts)])
                            for i in range(1, len(pts))
                        ]
                        residuals.extend(
                            self._nondegeneracy_penalty(
                                x, pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
                            )
                            for i in range(len(pts))
                        )
                        return residuals

                    self._append_constraint(name, stmt, _res)
                elif shape == "polygon":
                    continue
                else:
                    self.unsupported_constraints.append(stmt)
                    continue
            elif name == "coll":
                if len(args) != 3:
                    self.unsupported_constraints.append(stmt)
                    continue
                a, b, c = args
                self._register_segment(a, b)
                self._register_segment(a, c)

                def _res(x: np.ndarray, a=a, b=b, c=c) -> list[float]:
                    cross = self._cross(x, a, b, a, c)
                    scale = max(self._length(x, a, b) * self._length(x, a, c), 1e-8)
                    return [cross / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "incenter":
                if len(args) != 4:
                    self.unsupported_constraints.append(stmt)
                    continue
                i, a, b, c = args
                for p, q in ((a, b), (b, c), (c, a), (i, a), (i, b), (i, c)):
                    self._register_segment(p, q)

                def _res(x: np.ndarray, i=i, a=a, b=b, c=c) -> list[float]:
                    d_ab = _line_dist2(x, i, a, b)
                    d_bc = _line_dist2(x, i, b, c)
                    d_ca = _line_dist2(x, i, c, a)
                    return [
                        d_ab - d_bc,
                        d_bc - d_ca,
                        self._nondegeneracy_penalty(x, a, b, c),
                    ]

                self._append_constraint(name, stmt, _res)
            elif name == "incenter2":
                if len(args) != 7:
                    self.unsupported_constraints.append(stmt)
                    continue
                x0, y0, z0, i, a, b, c = args
                for p, q in (
                    (x0, b), (x0, c),
                    (y0, c), (y0, a),
                    (z0, a), (z0, b),
                    (i, x0), (i, y0), (i, z0),
                    (a, b), (b, c), (c, a),
                ):
                    self._register_segment(p, q)

                def _res(x: np.ndarray, x0=x0, y0=y0, z0=z0, i=i, a=a, b=b, c=c) -> list[float]:
                    def _coll_res(p, q, r) -> float:
                        scale = max(self._length(x, p, q) * self._length(x, p, r), 1e-8)
                        return self._cross(x, p, q, p, r) / scale

                    def _perp_res(p, q, r, s) -> float:
                        scale = max(self._length(x, p, q) * self._length(x, r, s), 1e-8)
                        return self._dot(x, p, q, r, s) / scale

                    return [
                        _coll_res(x0, b, c),
                        _coll_res(y0, c, a),
                        _coll_res(z0, a, b),
                        _perp_res(i, x0, b, c),
                        _perp_res(i, y0, c, a),
                        _perp_res(i, z0, a, b),
                        _cong_res(x, i, x0, i, y0),
                        _cong_res(x, i, x0, i, z0),
                        self._nondegeneracy_penalty(x, a, b, c),
                    ]

                self._append_constraint(name, stmt, _res)
            elif name == "ncoll":
                if len(args) != 3:
                    self.unsupported_constraints.append(stmt)
                    continue
                a, b, c = args
                self._register_segment(a, b)
                self._register_segment(a, c)

                def _res(x: np.ndarray, a=a, b=b, c=c) -> list[float]:
                    return [self._nondegeneracy_penalty(x, a, b, c)]

                self._append_constraint(name, stmt, _res)
            elif name == "perp":
                a, b, c, d = args
                self._register_segment(a, b)
                self._register_segment(c, d)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d) -> list[float]:
                    dot = self._dot(x, a, b, c, d)
                    scale = max(self._length(x, a, b) * self._length(x, c, d), 1e-8)
                    return [dot / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "para":
                a, b, c, d = args
                self._register_segment(a, b)
                self._register_segment(c, d)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d) -> list[float]:
                    cross = self._cross(x, a, b, c, d)
                    scale = max(self._length(x, a, b) * self._length(x, c, d), 1e-8)
                    return [cross / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "secant":
                o, a, b, p = args
                self._register_segment(o, a)
                self._register_segment(o, b)
                self._register_segment(p, a)
                self._register_segment(p, b)

                def _res(x: np.ndarray, o=o, a=a, b=b, p=p) -> list[float]:
                    cross = self._cross(x, p, a, p, b)
                    scale = max(self._length(x, p, a) * self._length(x, p, b), 1e-8)
                    radius_a = self._length(x, o, a)
                    radius_b = self._length(x, o, b)
                    radius_scale = max((radius_a + radius_b) * 0.5, 1e-6)
                    return [cross / scale, (radius_a - radius_b) / radius_scale]

                self._append_constraint(name, stmt, _res)
            elif name == "tangent":
                o, t, p = args
                self._register_segment(o, t)
                self._register_segment(t, p)

                def _res(x: np.ndarray, o=o, t=t, p=p) -> list[float]:
                    dot = self._dot(x, o, t, t, p)
                    scale = max(self._length(x, o, t) * self._length(x, t, p), 1e-8)
                    return [dot / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "cong":
                a, b, c, d = args[:4]
                self._register_segment(a, b)
                self._register_segment(c, d)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d) -> list[float]:
                    lab = self._length(x, a, b)
                    lcd = self._length(x, c, d)
                    scale = max((lab + lcd) * 0.5, 1e-6)
                    return [(lab - lcd) / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "midp":
                m, a, b = args
                self._register_segment(a, b)

                def _res(x: np.ndarray, m=m, a=a, b=b) -> list[float]:
                    mx, my = self._xy(x, m)
                    ax, ay = self._xy(x, a)
                    bx, by = self._xy(x, b)
                    return [mx - (ax + bx) / 2.0, my - (ay + by) / 2.0]

                self._append_constraint(name, stmt, _res)
            elif name == "angle_bisector":
                xpt, a, b, c = args
                self._register_segment(b, a)
                self._register_segment(b, xpt)
                self._register_segment(b, c)

                def _res(x: np.ndarray, xpt=xpt, a=a, b=b, c=c) -> list[float]:
                    uax, uay = self._unit_vec(x, b, a)
                    ucx, ucy = self._unit_vec(x, b, c)
                    uxx, uxy = self._unit_vec(x, b, xpt)
                    dot_ax = _clamp(uax * uxx + uay * uxy, -1.0, 1.0)
                    dot_xc = _clamp(uxx * ucx + uxy * ucy, -1.0, 1.0)
                    cross_ax = uax * uxy - uay * uxx
                    cross_xc = uxx * ucy - uxy * ucx
                    cross_ac = uax * ucy - uay * ucx

                    # Prefer a true equal-angle characterization over only aligning to
                    # the normalized angle-sum direction. This is more stable when the
                    # surrounding shape is being optimized at the same time.
                    equal_cos = dot_ax - dot_xc
                    equal_sin_mag = abs(cross_ax) - abs(cross_xc)

                    # Keep BX inside the intended interior wedge rather than permitting
                    # a flipped/exterior bisector.
                    inside_penalty_a = max(0.0, -dot_ax)
                    inside_penalty_c = max(0.0, -dot_xc)

                    # Near-collinear angles are a bad target for a meaningful bisector;
                    # penalize these directly instead of letting a degenerate fallback
                    # act as a weak attractor.
                    degenerate_penalty = max(
                        0.0,
                        self.construction_nondegeneracy_eps - abs(cross_ac),
                    )

                    # Keep a light preference for the classical angle-sum direction so
                    # the solver can pick a consistent interior branch without letting
                    # this term dominate the equal-angle objective.
                    weak_align_cross = 0.0
                    weak_align_dot = 0.0
                    sumx = uax + ucx
                    sumy = uay + ucy
                    sn = float(np.hypot(sumx, sumy))
                    if sn >= 1e-8:
                        sumx /= sn
                        sumy /= sn
                        weak_align_cross = 0.2 * (sumx * uxy - sumy * uxx)
                        weak_align_dot = 0.1 * max(
                            0.0,
                            1.0 - _clamp(sumx * uxx + sumy * uxy, -1.0, 1.0),
                        )

                    return [
                        equal_cos,
                        equal_sin_mag,
                        inside_penalty_a,
                        inside_penalty_c,
                        degenerate_penalty,
                        weak_align_cross,
                        weak_align_dot,
                    ]

                self._append_constraint(name, stmt, _res)
            elif name == "cyclic":
                a, b, c, d = args
                self._register_segment(a, b)
                self._register_segment(b, c)
                self._register_segment(c, d)
                self._register_segment(d, a)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d, stmt_key=stmt.to_str()) -> list[float]:
                    pts = [self._xy(x, p) for p in (a, b, c, d)]
                    residuals, fit = fit_circle_residuals(pts)
                    if fit is not None:
                        self.cyclic_fits[stmt_key] = fit
                    return residuals

                self._append_constraint(name, stmt, _res)
            elif name == "circle":
                o = args[0]
                p0 = args[1]
                others = args[2:]
                self._register_segment(o, p0)
                for p in others:
                    self._register_segment(o, p)

                def _res(x: np.ndarray, o=o, p0=p0, others=others) -> list[float]:
                    r0 = self._length(x, o, p0)
                    scale = max(r0, 1e-6)
                    return [(self._length(x, o, p) - r0) / scale for p in others]

                self._append_constraint(name, stmt, _res)
            elif name == "eqangle":
                a, b, c, d, e, f, g, h = args
                for p, q in ((a, b), (c, d), (e, f), (g, h)):
                    self._register_segment(p, q)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d, e=e, f=f, g=g, h=h) -> list[float]:
                    lcos, lsin = self._line_angle_pi_components(x, a, b, c, d)
                    rcos, rsin = self._line_angle_pi_components(x, e, f, g, h)
                    return [lcos - rcos, lsin - rsin]

                self._append_constraint(name, stmt, _res)
            elif name == "eqratio":
                a, b, c, d, e, f, g, h = args
                for p, q in ((a, b), (c, d), (e, f), (g, h)):
                    self._register_segment(p, q)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d, e=e, f=f, g=g, h=h) -> list[float]:
                    lab = self._length(x, a, b)
                    lcd = self._length(x, c, d)
                    lef = self._length(x, e, f)
                    lgh = self._length(x, g, h)
                    left = lab * lgh
                    right = lcd * lef
                    scale = max(abs(left), abs(right), 1e-8)
                    return [(left - right) / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "lconst":
                a, b, l = args
                lv = abs(_to_float(l)) / max(self.scale, 1e-8)
                self._register_segment(a, b)

                def _res(x: np.ndarray, a=a, b=b, lv=lv) -> list[float]:
                    lab = self._length(x, a, b)
                    scale = max(lv, 1e-6)
                    return [(lab - lv) / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "l2const":
                a, b, l2 = args
                lv2 = _to_float(l2) / max(self.scale * self.scale, 1e-12)
                self._register_segment(a, b)

                def _res(x: np.ndarray, a=a, b=b, lv2=lv2) -> list[float]:
                    lab2 = self._len2(x, a, b)
                    scale = max(abs(lv2), 1.0)
                    return [(lab2 - lv2) / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "rconst":
                a, b, c, d, r = args
                rv = abs(_to_float(r))
                self._register_segment(a, b)
                self._register_segment(c, d)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d, rv=rv) -> list[float]:
                    lab = self._length(x, a, b)
                    lcd = self._length(x, c, d)
                    target = rv * lcd
                    scale = max(target, lab, 1e-6)
                    return [(lab - target) / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "r2const":
                a, b, c, d, r2 = args
                rv2 = _to_float(r2)
                self._register_segment(a, b)
                self._register_segment(c, d)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d, rv2=rv2) -> list[float]:
                    if rv2 < 0:
                        return [1.0]
                    lab = self._length(x, a, b)
                    lcd = self._length(x, c, d)
                    target = float(np.sqrt(max(rv2, 0.0))) * lcd
                    scale = max(target, lab, 1e-6)
                    return [(lab - target) / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "aconst":
                a, b, c, d, y = args
                theta = (_to_float(y) * np.pi) % np.pi
                target_cos2 = float(np.cos(2.0 * theta))
                target_sin2 = float(np.sin(2.0 * theta))
                self._register_segment(a, b)
                self._register_segment(c, d)

                def _res(
                    x: np.ndarray,
                    a=a,
                    b=b,
                    c=c,
                    d=d,
                    target_cos2=target_cos2,
                    target_sin2=target_sin2,
                ) -> list[float]:
                    cosv, sinv = self._line_angle_pi_components(x, a, b, c, d)
                    return [cosv - target_cos2, sinv - target_sin2]

                self._append_constraint(name, stmt, _res)
            elif name == "angle3_const":
                a, b, c, y = args
                theta = _to_float(y) * np.pi
                target_cos = float(np.cos(theta))
                target_sin = float(abs(np.sin(theta)))
                self._register_segment(b, a)
                self._register_segment(b, c)

                def _res(x: np.ndarray, a=a, b=b, c=c, target_cos=target_cos, target_sin=target_sin) -> list[float]:
                    cosv, sinv = self._ordinary_angle_components(x, a, b, c)
                    return [cosv - target_cos, sinv - target_sin]

                self._append_constraint(name, stmt, _res)
            elif name == "angle3_eq":
                a, b, c, d, e, f = args
                for p, q in ((b, a), (b, c), (e, d), (e, f)):
                    self._register_segment(p, q)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d, e=e, f=f) -> list[float]:
                    lcos, lsin = self._ordinary_angle_components(x, a, b, c)
                    rcos, rsin = self._ordinary_angle_components(x, d, e, f)
                    return [lcos - rcos, lsin - rsin]

                self._append_constraint(name, stmt, _res)
            elif name == "angle3_supp":
                a, b, c, d, e, f = args
                for p, q in ((b, a), (b, c), (e, d), (e, f)):
                    self._register_segment(p, q)

                def _res(x: np.ndarray, a=a, b=b, c=c, d=d, e=e, f=f) -> list[float]:
                    lcos, lsin = self._ordinary_angle_components(x, a, b, c)
                    rcos, rsin = self._ordinary_angle_components(x, d, e, f)
                    return [lcos + rcos, lsin - rsin]

                self._append_constraint(name, stmt, _res)
            elif name in {"cosconst", "sinconst", "tanconst"}:
                a, b, c, v = args
                rv = _to_float(v)
                self._register_segment(b, a)
                self._register_segment(b, c)

                def _res(x: np.ndarray, a=a, b=b, c=c, rv=rv, name=name) -> list[float]:
                    bax, bay = self._unit_vec(x, b, a)
                    bcx, bcy = self._unit_vec(x, b, c)
                    cosv = _clamp(bax * bcx + bay * bcy, -1.0, 1.0)
                    sinv = _clamp(bax * bcy - bay * bcx, -1.0, 1.0)
                    if name == "cosconst":
                        return [cosv - rv]
                    if name == "sinconst":
                        return [sinv - rv]
                    denom = float(np.sqrt(1.0 + rv * rv))
                    return [(sinv - rv * cosv) / max(denom, 1e-8)]

                self._append_constraint(name, stmt, _res)
            elif name == "length_affine":
                terms, const = args
                for term in terms:
                    self._register_segment(term.p, term.q)

                def _res(x: np.ndarray, terms=terms, const=const) -> list[float]:
                    raw = float(_to_float(const))
                    scale_terms = abs(float(_to_float(const)))
                    for term in terms:
                        seg_len = self._length(x, term.p, term.q)
                        coeff = float(_to_float(term.coeff))
                        raw += coeff * seg_len
                        scale_terms += abs(coeff) * max(seg_len, 1e-8)
                    scale = max(scale_terms, 1.0)
                    return [raw / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "angle3_affine":
                terms, const = args
                for term in terms:
                    self._register_segment(term.b, term.a)
                    self._register_segment(term.b, term.c)

                def _res(x: np.ndarray, terms=terms, const=const) -> list[float]:
                    raw = float(_to_float(const))
                    scale = 0.0
                    for term in terms:
                        theta_norm = self._ordinary_angle_value(x, term.a, term.b, term.c) / float(np.pi)
                        coeff = float(_to_float(term.coeff))
                        raw += coeff * theta_norm
                        scale += abs(coeff)
                    return [raw / max(scale, 1.0)]

                self._append_constraint(name, stmt, _res)
            elif name == "area3_affine":
                terms, const = args

                def _res(x: np.ndarray, terms=terms, const=const) -> list[float]:
                    raw = float(_to_float(const))
                    scale_terms = abs(float(_to_float(const)))
                    for term in terms:
                        area = self._triangle_area_value(x, term.a, term.b, term.c)
                        coeff = float(_to_float(term.coeff))
                        raw += coeff * area
                        scale_terms += abs(coeff) * max(area, 1e-8)
                    scale = max(scale_terms, 1.0)
                    return [raw / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "arc_measure_const":
                o, a, *middle_or_b, value = args
                middle = middle_or_b[0] if len(middle_or_b) == 2 else None
                b = middle_or_b[-1]
                target = _to_float(value) * np.pi
                self._register_segment(o, a)
                self._register_segment(o, b)

                def _res(x: np.ndarray, o=o, a=a, b=b, middle=middle, target=target) -> list[float]:
                    theta = self._arc_angle_value(x, o, a, b, middle)
                    scale = max(abs(target), theta, 1.0)
                    return [(theta - target) / scale]

                self._append_constraint(name, stmt, _res)
            elif name == "arc_length_const":
                o, a, *middle_or_b, value = args
                middle = middle_or_b[0] if len(middle_or_b) == 2 else None
                b = middle_or_b[-1]
                target = _to_float(value) / max(self.scale, 1e-8)
                self._register_segment(o, a)
                self._register_segment(o, b)

                def _res(x: np.ndarray, o=o, a=a, b=b, middle=middle, target=target) -> list[float]:
                    radius = self._length(x, o, a)
                    theta = self._arc_angle_value(x, o, a, b, middle)
                    raw = radius * theta - target
                    scale = max(abs(target), radius * max(theta, 1e-8), 1.0)
                    return [raw / scale]

                self._append_constraint(name, stmt, _res)

    def _vector_residual(self, x: np.ndarray) -> np.ndarray:
        vals: list[float] = []
        for cons in self.metric_constraints:
            vals.extend(cons.residual(x))
        if self.coordinate_priors and self.coordinate_prior_weight > 0:
            for idx, (px, py) in self.coordinate_priors.items():
                point = self.points[idx]
                qx, qy = self._xy(x, point)
                vals.append((qx - px) * self.coordinate_prior_weight)
                vals.append((qy - py) * self.coordinate_prior_weight)
        if self.anchor_coordinate_priors and self.anchor_coordinate_prior_weight > 0:
            delta = max(float(self.anchor_coordinate_prior_delta), 1e-8)
            for idx, (px, py) in self.anchor_coordinate_priors.items():
                point = self.points[idx]
                qx, qy = self._xy(x, point)
                dx = (qx - px) / delta
                dy = (qy - py) / delta
                # Soft anchor: quadratic near the prior, logarithmic growth farther away.
                vals.append(
                    float(np.arcsinh(dx)) * self.anchor_coordinate_prior_weight * delta
                )
                vals.append(
                    float(np.arcsinh(dy)) * self.anchor_coordinate_prior_weight * delta
                )
        if self.line_priors and self.line_prior_weight > 0:
            for prior in self.line_priors:
                kind = prior["kind"]
                point = self.points[prior["point_idx"]]
                px, py = self._xy(x, point)
                if prior["point_name"] in self.carrier_defs:
                    vals.append((x[self.t_var_idx[prior["point_name"]]] - prior["t"]) * self.line_prior_weight)
                    continue
                if kind == "on_line":
                    ax, ay = self._xy(x, self.points[prior["a_idx"]])
                    bx, by = self._xy(x, self.points[prior["b_idx"]])
                    vx, vy = bx - ax, by - ay
                    target_t = prior["t"]
                    ox, oy = ax, ay
                else:
                    ox, oy = self._xy(x, self.points[prior["origin_idx"]])
                    ux, uy = self._xy(x, self.points[prior["u_idx"]])
                    vx2, vy2 = self._xy(x, self.points[prior["v_idx"]])
                    vx, vy = vx2 - ux, vy2 - uy
                    if kind == "on_tline":
                        vx, vy = -vy, vx
                    target_t = prior["t"]
                den = vx * vx + vy * vy
                if den < 1e-12:
                    continue
                t_val = ((px - ox) * vx + (py - oy) * vy) / den
                vals.append((t_val - target_t) * self.line_prior_weight)
        if self.segment_regularizer_weight > 0 and self.segment_min_length > 0:
            for p_name, q_name in self.used_segments:
                p = self.points[self.pidx[p_name]]
                q = self.points[self.pidx[q_name]]
                seg_len = self._length(x, p, q)
                vals.append(
                    max(0.0, (self.segment_min_length - seg_len) / self.segment_min_length)
                    * self.segment_regularizer_weight
                )
        if self.separation_weight > 0 and self.min_separation > 0:
            for i in range(len(self.points)):
                xi, yi = self._xy(x, self.points[i])
                for j in range(i + 1, len(self.points)):
                    xj, yj = self._xy(x, self.points[j])
                    dist = float(np.hypot(xi - xj, yi - yj))
                    vals.append(
                        max(0.0, (self.min_separation - dist) / self.min_separation)
                        * self.separation_weight
                    )
        if self.gauge_weight > 0 and self.anchor_a_idx is not None:
            a = self.points[self.anchor_a_idx]
            ax, ay = self._xy(x, a)
            vals.append((ax - self.gauge_target_a[0]) * self.gauge_weight)
            vals.append((ay - self.gauge_target_a[1]) * self.gauge_weight)
        if self.gauge_weight > 0 and self.anchor_b_idx is not None:
            b = self.points[self.anchor_b_idx]
            bx, by = self._xy(x, b)
            vals.append((by - self.gauge_target_b[1]) * self.gauge_weight)
            if not self.has_absolute_scale:
                vals.append((bx - self.gauge_target_b[0]) * self.gauge_weight)
        if self.prior_weight > 0:
            vals.extend((x - self.x0) * self.prior_weight)
        return np.array(vals, dtype=float)

    def evaluate_constraints(
        self, x: np.ndarray
    ) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]], float]:
        failures: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        max_raw_residual = 0.0
        for cons in self.metric_constraints:
            raw_rv = cons.raw_residual(x)
            weighted_rv = cons.residual(x)
            raw_max = max(abs(v) for v in raw_rv) if raw_rv else 0.0
            weighted_max = max(abs(v) for v in weighted_rv) if weighted_rv else 0.0
            passed = raw_max <= cons.validate_tol
            max_raw_residual = max(max_raw_residual, raw_max)
            row = {
                "predicate": cons.name,
                "statement": cons.statement.to_str() if cons.statement is not None else cons.name,
                "loss_weight": cons.loss_weight,
                "validate_tol": cons.validate_tol,
                "raw_residual": raw_max,
                "weighted_residual": weighted_max,
                "pass": passed,
            }
            if cons.name == "cyclic" and cons.statement is not None:
                fit = self.cyclic_fits.get(cons.statement.to_str())
                if fit is not None:
                    row["circle_fit"] = fit
            rows.append(row)
            if not passed:
                failures.append(dict(row))

        if self.unsupported_constraints:
            unsupported_rows = [
                {
                    "predicate": s.predicate.NAME,
                    "statement": s.to_str(),
                    "loss_weight": None,
                    "validate_tol": None,
                    "raw_residual": None,
                    "weighted_residual": None,
                    "pass": False,
                    "reason": "unsupported_constraint_type",
                }
                for s in self.unsupported_constraints
            ]
            failures.extend(unsupported_rows)
            rows.extend(unsupported_rows)

        vec = self._vector_residual(x)
        total_loss = float(np.dot(vec, vec))
        return max_raw_residual, failures, rows, total_loss

    def solve(self) -> MetricSolveReport:
        if not self.metric_constraints:
            return MetricSolveReport(
                success=True,
                message="No supported metric constraints.",
                iterations=0,
                max_residual=0.0,
                total_loss=0.0,
                constraints_satisfied=True,
                optimization_stable=True,
                failed_constraints=[],
                constraint_rows=[],
                coords=self._flatten_point_coords(self.x0),
            )

        res = least_squares(
            self._vector_residual,
            self.x0,
            method="trf",
            max_nfev=self.max_nfev,
        )
        max_raw_residual, failures, rows, total_loss = self.evaluate_constraints(res.x)
        geometric_failures = [f for f in failures if f.get("raw_residual") is not None]
        constraints_satisfied = not geometric_failures
        optimization_stable = (
            bool(res.success)
            and np.isfinite(total_loss)
            and bool(np.all(np.isfinite(res.x)))
            and total_loss <= max(self.total_loss_tol, self.HUGE_LOSS_GUARD)
        )
        success = (
            optimization_stable
            and constraints_satisfied
        )
        return MetricSolveReport(
            success=success,
            message=str(res.message),
            iterations=int(res.nfev),
            max_residual=float(max_raw_residual),
            total_loss=total_loss,
            constraints_satisfied=constraints_satisfied,
            optimization_stable=optimization_stable,
            failed_constraints=failures,
            constraint_rows=rows,
            coords=self._flatten_point_coords(res.x),
        )
