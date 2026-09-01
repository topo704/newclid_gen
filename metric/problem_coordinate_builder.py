from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from newclid.dependencies.dependency import Dependency, IN_PREMISES
from newclid.dependencies.symbols import Point
from newclid.metric.coordinate_solver import MetricCoordinateSolver
from newclid.numerical.geometries import (
    CircleNum,
    InvalidIntersectError,
    LineNum,
    PointNum,
    circle_circle_intersection,
    line_circle_intersection,
    line_line_intersection,
)
from newclid.predicates.derived_area_relations import (
    _affine_for_midpoint_equal_area,
    _affine_for_midpoint_split_area,
    _affine_for_triangle_split_area,
)
from newclid.statement import Statement
from newclid.tools import notNone

if TYPE_CHECKING:
    from newclid.formulations.clause import Clause
    from newclid.formulations.problem import ProblemJGEX
    from newclid.proof import ProofState


class MetricCoordinateBuildError(Exception):
    pass


def _runner_phase_event(event: str, **fields: Any) -> None:
    path = os.getenv("GENESISGEO_RUNNER_PHASE_LOG")
    if not path:
        return
    try:
        payload = {
            "event": event,
            "perf_time": time.perf_counter(),
            "wall_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        payload.update({k: str(v) if isinstance(v, Path) else v for k, v in fields.items()})
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        return


DEFERRED_NUMERIC_PREDICATES = {
    "lconst",
    "l2const",
    "rconst",
    "r2const",
    "aconst",
    "angle3_const",
    "cosconst",
    "sinconst",
    "tanconst",
}

DERIVED_AREA_METRIC_LOWERINGS = {
    "midpoint_equal_area": _affine_for_midpoint_equal_area,
    "midpoint_split_area": _affine_for_midpoint_split_area,
    "triangle_split_area": _affine_for_triangle_split_area,
}

ANCHOR_ROOT_CONSTRUCTIONS = {
    "free",
    "segment",
    "triangle",
    "parallelogram",
    "rectangle",
    "square",
    "isquare",
    "trapezoid",
    "r_trapezoid",
    "iso_trapezoid",
}


@dataclass
class MetricBuilderConfig:
    enabled: bool = False
    debug: bool = False
    max_attempts: int = 3
    prior_json: str | None = None
    delay_numeric_constants: bool = False
    soft_build: bool = False
    joint_optimize_all_constraints: bool = False
    use_prior_as_init_only: bool = False
    crowd_weight: float = 1e-2
    crowd_min_separation: float | None = None
    structural_weight: float = 1.0
    metric_weight: float = 1.0
    angle_weight: float = 1.0
    success_total_loss_tol: float = 5e-2
    trig_lowering: bool = False
    continuation_build: bool = False
    continuation_metric_scale: float = 0.35
    continuation_angle_scale: float = 0.1
    carrier_parameterization: bool = False
    segment_min_length: float | None = None
    segment_regularizer_weight: float = 2e-2
    gauge_weight: float = 5.0
    anchor_coordinate_prior_weight: float = 5e-2
    anchor_coordinate_prior_delta: float = 2.5e-1


class MetricProblemCoordinateBuilder:
    def __init__(self, config: MetricBuilderConfig):
        self.config = config

    @staticmethod
    def _snapshot_points(points: list[Point]) -> dict[str, tuple[float, float]]:
        return {p.name: (p.num.x, p.num.y) for p in points}

    @staticmethod
    def _restore_points(points: list[Point], snapshot: dict[str, tuple[float, float]]) -> None:
        for p in points:
            if p.name in snapshot:
                x, y = snapshot[p.name]
                p.num = PointNum(x, y)

    @staticmethod
    def _jsonable(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): MetricProblemCoordinateBuilder._jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [MetricProblemCoordinateBuilder._jsonable(v) for v in obj]
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        return str(obj)

    def _append_debug_jsonl(
        self,
        proof: "ProofState",
        payload: dict[str, Any],
    ) -> None:
        if not self.config.debug:
            return
        problem_path = getattr(proof, "problem_path", None)
        if problem_path is None:
            return
        path = Path(problem_path) / "metric_debug.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(self._jsonable(payload), ensure_ascii=False) + "\n")

    @staticmethod
    def _has_explicit_coordinate(point: Point) -> bool:
        clause = getattr(point, "clause", None)
        if clause is None:
            return False
        token = next(
            (tok for tok in clause.points if tok.split("@")[0] == point.name),
            None,
        )
        return bool(token and "@" in token)

    @staticmethod
    def _project_to_parametric_line(
        prior: PointNum, origin: PointNum, direction: PointNum
    ) -> tuple[PointNum, float] | None:
        den = direction.dot(direction)
        if den < 1e-12:
            return None
        t_value = (prior - origin).dot(direction) / den
        return origin + direction * t_value, float(t_value)

    def _load_point_priors(self, problemJGEX: "ProblemJGEX") -> dict[str, tuple[float, float]]:
        if not self.config.prior_json:
            return {}
        path = Path(self.config.prior_json)
        if not path.exists():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        if problemJGEX.name in payload:
            payload = payload[problemJGEX.name]
        if isinstance(payload, dict) and "normalized_point_positions" in payload:
            payload = payload["normalized_point_positions"]
        if not isinstance(payload, dict):
            return {}
        priors: dict[str, tuple[float, float]] = {}
        for name, pos in payload.items():
            if not isinstance(pos, (list, tuple)) or len(pos) != 2:
                continue
            priors[name.strip().lower()] = (float(pos[0]), float(pos[1]))
        return priors

    def _select_soft_priors(
        self,
        points: list[Point],
        point_priors: dict[str, tuple[float, float]],
    ) -> dict[str, tuple[float, float]]:
        selected: dict[str, tuple[float, float]] = {}
        for point in points:
            prior = point_priors.get(point.name)
            if prior is None:
                continue
            if self._has_explicit_coordinate(point):
                continue
            clause = getattr(point, "clause", None)
            if clause is None:
                continue
            sentence_names = {sentence[0] for sentence in clause.sentences}
            if sentence_names and sentence_names <= {"midpoint"}:
                continue
            if sentence_names and sentence_names <= {
                "on_line",
                "on_tline",
                "on_pline",
                "intersection_ll",
                "intersection_lc",
                "intersection_cc",
            }:
                continue
            selected[point.name] = prior
        return selected

    def _select_explicit_anchor_priors(
        self,
        problemJGEX: "ProblemJGEX",
        points: list[Point],
    ) -> dict[str, tuple[float, float]]:
        point_map = {p.name: p for p in points}
        owner: dict[str, int] = {}
        known_points: set[str] = set()
        selected: dict[str, tuple[float, float]] = {}

        for idx, clause in enumerate(problemJGEX.constructions):
            outputs = [token.split("@")[0].strip().lower() for token in clause.points]
            output_set = set(outputs)
            referenced: set[str] = set()
            for sentence in clause.sentences:
                for token in sentence[1:]:
                    name = token.split("@")[0].strip().lower()
                    if name in output_set or name in known_points:
                        referenced.add(name)
            parent_clause_indices = {
                owner[name]
                for name in (referenced - output_set)
                if name in owner
            }
            sentence_names = {sentence[0] for sentence in clause.sentences if sentence}
            is_root = not parent_clause_indices
            root_safe = bool(sentence_names) and sentence_names <= ANCHOR_ROOT_CONSTRUCTIONS
            if is_root and root_safe:
                for token in clause.points:
                    if "@" not in token:
                        continue
                    name = token.split("@")[0].strip().lower()
                    point = point_map.get(name)
                    if point is None:
                        continue
                    selected[name] = (point.num.x, point.num.y)
            for name in outputs:
                owner.setdefault(name, idx)
                known_points.add(name)
        return selected

    def _select_line_priors(
        self,
        points: list[Point],
        point_priors: dict[str, tuple[float, float]],
    ) -> dict[str, dict[str, str]]:
        selected: dict[str, dict[str, str]] = {}
        point_names = {p.name for p in points}
        for point in points:
            if self._has_explicit_coordinate(point):
                continue
            clause = getattr(point, "clause", None)
            if clause is None:
                continue
            if len(clause.sentences) != 1:
                continue
            sentence = clause.sentences[0]
            if not sentence:
                continue
            if sentence[0] == "on_line" and len(sentence) >= 4:
                _, out_name, a_name, b_name = sentence[:4]
                if out_name != point.name:
                    continue
                if a_name not in point_names or b_name not in point_names:
                    continue
                selected[point.name] = {"kind": "on_line", "a": a_name, "b": b_name}
                continue
            if sentence[0] == "on_pline" and len(sentence) >= 5:
                _, out_name, origin_name, u_name, v_name = sentence[:5]
                if out_name != point.name:
                    continue
                if (
                    origin_name not in point_names
                    or u_name not in point_names
                    or v_name not in point_names
                ):
                    continue
                selected[point.name] = {
                    "kind": "on_pline",
                    "origin": origin_name,
                    "u": u_name,
                    "v": v_name,
                }
                continue
            if sentence[0] == "on_tline" and len(sentence) >= 5:
                _, out_name, origin_name, u_name, v_name = sentence[:5]
                if out_name != point.name:
                    continue
                if (
                    origin_name not in point_names
                    or u_name not in point_names
                    or v_name not in point_names
                ):
                    continue
                selected[point.name] = {
                    "kind": "on_tline",
                    "origin": origin_name,
                    "u": u_name,
                    "v": v_name,
                }
        return selected

    def _parse_assumptions(
        self, proof: "ProofState", problemJGEX: "ProblemJGEX"
    ) -> list[Statement]:
        assumptions: list[Statement] = []
        for tokens in problemJGEX.assumptions:
            st = Statement.from_tokens(tokens, proof.dep_graph)
            if st is None:
                raise MetricCoordinateBuildError(
                    f"Failed to parse assumption: {' '.join(tokens)}"
                )
            assumptions.append(st)
        return assumptions

    def _lower_metric_constraint_for_solver(
        self, st: Statement
    ) -> tuple[Statement, bool]:
        lowering = DERIVED_AREA_METRIC_LOWERINGS.get(st.predicate.NAME)
        if lowering is None:
            return st, False
        return lowering(st), True

    def _lower_metric_constraints_for_solver(
        self, constraints: list[Statement]
    ) -> tuple[list[Statement], int]:
        lowered: list[Statement] = []
        lowered_count = 0
        seen: set[Statement] = set()
        for st in constraints:
            metric_st, did_lower = self._lower_metric_constraint_for_solver(st)
            lowered_count += int(did_lower)
            if metric_st in seen:
                continue
            seen.add(metric_st)
            lowered.append(metric_st)
        return lowered, lowered_count

    @staticmethod
    def _segment_matches(
        p1: Point,
        p2: Point,
        q1: Point,
        q2: Point,
    ) -> bool:
        return {p1.name, p2.name} == {q1.name, q2.name}

    def _has_perp_between(
        self,
        constraints: list[Statement],
        p1: Point,
        p2: Point,
        q1: Point,
        q2: Point,
    ) -> bool:
        for st in constraints:
            if st.predicate.NAME != "perp" or len(st.args) != 4:
                continue
            a, b, c, d = st.args
            if not all(isinstance(x, Point) for x in (a, b, c, d)):
                continue
            if self._segment_matches(a, b, p1, p2) and self._segment_matches(c, d, q1, q2):
                return True
            if self._segment_matches(a, b, q1, q2) and self._segment_matches(c, d, p1, p2):
                return True
        return False

    @staticmethod
    def _find_length_value(
        constraints: list[Statement], p1: Point, p2: Point
    ) -> Fraction | None:
        for st in constraints:
            if st.predicate.NAME != "lconst" or len(st.args) != 3:
                continue
            a, b, value = st.args
            if not isinstance(a, Point) or not isinstance(b, Point):
                continue
            if {a.name, b.name} == {p1.name, p2.name}:
                if isinstance(value, Fraction):
                    return value
                try:
                    return Fraction(value)
                except Exception:
                    return None
        return None

    @staticmethod
    def _fraction_sqrt(value: Fraction) -> Fraction | None:
        if value < 0:
            return None
        num_root = math.isqrt(value.numerator)
        den_root = math.isqrt(value.denominator)
        if num_root * num_root != value.numerator:
            return None
        if den_root * den_root != value.denominator:
            return None
        return Fraction(num_root, den_root)

    @staticmethod
    def _statement_signature(st: Statement) -> tuple[Any, ...]:
        sig: list[Any] = [st.predicate.NAME]
        for arg in st.args:
            if isinstance(arg, Point):
                sig.append(("P", arg.name))
            else:
                sig.append(("V", str(arg)))
        return tuple(sig)

    def _make_statement(
        self, proof: "ProofState", tokens: tuple[str, ...]
    ) -> Statement | None:
        return Statement.from_tokens(tokens, proof.dep_graph)

    def _lower_trig_constraints(
        self,
        proof: "ProofState",
        constraints: list[Statement],
    ) -> tuple[list[Statement], list[Statement], list[dict[str, Any]]]:
        if not self.config.trig_lowering:
            return constraints, [], []

        lowered: list[Statement] = []
        replacements: list[dict[str, Any]] = []
        output: list[Statement] = []
        existing = {self._statement_signature(st) for st in constraints}

        for st in constraints:
            if st.predicate.NAME not in {"cosconst", "sinconst", "tanconst"}:
                output.append(st)
                continue
            if len(st.args) != 4:
                output.append(st)
                continue
            a, b, c, value = st.args
            if not all(isinstance(x, Point) for x in (a, b, c)):
                output.append(st)
                continue
            if not isinstance(value, Fraction):
                output.append(st)
                continue

            right_at_a = self._has_perp_between(constraints, a, b, a, c)
            right_at_c = self._has_perp_between(constraints, c, a, c, b)
            derived_here: list[Statement] = []

            # Angle is at B in triangle ABC.
            if right_at_c:
                hyp_len = self._find_length_value(constraints, a, b)
                if hyp_len is not None:
                    if st.predicate.NAME == "cosconst":
                        adj = hyp_len * value
                        derived_specs = [("lconst", b.name, c.name, adj)]
                        opp_ratio_sq = Fraction(1, 1) - value * value
                        opp_ratio = self._fraction_sqrt(opp_ratio_sq)
                        if opp_ratio is not None:
                            derived_specs.append(("lconst", a.name, c.name, hyp_len * opp_ratio))
                    elif st.predicate.NAME == "sinconst":
                        opp = hyp_len * value
                        derived_specs = [("lconst", a.name, c.name, opp)]
                        adj_ratio_sq = Fraction(1, 1) - value * value
                        adj_ratio = self._fraction_sqrt(adj_ratio_sq)
                        if adj_ratio is not None:
                            derived_specs.append(("lconst", b.name, c.name, hyp_len * adj_ratio))
                    else:
                        derived_specs = [("rconst", a.name, c.name, b.name, c.name, value)]
                    for spec in derived_specs:
                        if spec[0] == "lconst":
                            tokens = (spec[0], spec[1], spec[2], str(spec[3]))
                        else:
                            tokens = (spec[0], spec[1], spec[2], spec[3], spec[4], str(spec[5]))
                        new_st = self._make_statement(proof, tokens)
                        if new_st is None:
                            continue
                        sig = self._statement_signature(new_st)
                        if sig not in existing:
                            existing.add(sig)
                            derived_here.append(new_st)
            elif right_at_a:
                hyp_len = self._find_length_value(constraints, b, c)
                if hyp_len is not None:
                    if st.predicate.NAME == "cosconst":
                        adj = hyp_len * value
                        derived_specs = [("lconst", a.name, b.name, adj)]
                        opp_ratio_sq = Fraction(1, 1) - value * value
                        opp_ratio = self._fraction_sqrt(opp_ratio_sq)
                        if opp_ratio is not None:
                            derived_specs.append(("lconst", a.name, c.name, hyp_len * opp_ratio))
                    elif st.predicate.NAME == "sinconst":
                        opp = hyp_len * value
                        derived_specs = [("lconst", a.name, c.name, opp)]
                        adj_ratio_sq = Fraction(1, 1) - value * value
                        adj_ratio = self._fraction_sqrt(adj_ratio_sq)
                        if adj_ratio is not None:
                            derived_specs.append(("lconst", a.name, b.name, hyp_len * adj_ratio))
                    else:
                        derived_specs = [("rconst", a.name, c.name, a.name, b.name, value)]
                    for spec in derived_specs:
                        if spec[0] == "lconst":
                            tokens = (spec[0], spec[1], spec[2], str(spec[3]))
                        else:
                            tokens = (spec[0], spec[1], spec[2], spec[3], spec[4], str(spec[5]))
                        new_st = self._make_statement(proof, tokens)
                        if new_st is None:
                            continue
                        sig = self._statement_signature(new_st)
                        if sig not in existing:
                            existing.add(sig)
                            derived_here.append(new_st)

            if derived_here:
                lowered.extend(derived_here)
                output.extend(derived_here)
                replacements.append(
                    {
                        "source": st.to_str(),
                        "derived": [new_st.to_str() for new_st in derived_here],
                    }
                )
                continue

            output.append(st)

        return output, lowered, replacements

    def _split_assumptions_for_build(
        self, assumptions: list[Statement]
    ) -> tuple[list[Statement], list[Statement]]:
        if self.config.joint_optimize_all_constraints:
            return assumptions, []
        if not self.config.delay_numeric_constants:
            return assumptions, []

        build_assumptions: list[Statement] = []
        deferred_assumptions: list[Statement] = []
        for st in assumptions:
            if st.predicate.NAME in DEFERRED_NUMERIC_PREDICATES:
                deferred_assumptions.append(st)
            else:
                build_assumptions.append(st)
        return build_assumptions, deferred_assumptions

    def _collect_construction_constraints(self, proof: "ProofState") -> list[Statement]:
        return [dep.statement for dep in proof.dep_graph.premises()]

    def _apply_branch_aware_initializations(
        self,
        points: list[Point],
        point_priors: dict[str, tuple[float, float]],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
        point_map = {p.name: p for p in points}
        line_specs = self._select_line_priors(points, point_priors)
        applied: dict[str, str] = {}
        line_priors: dict[str, dict[str, Any]] = {}

        for point_name, spec in line_specs.items():
            prior_xy = point_priors.get(point_name)
            point = point_map.get(point_name)
            if point is None:
                continue
            kind = spec["kind"]
            if kind == "on_line":
                a = point_map.get(spec["a"])
                b = point_map.get(spec["b"])
                if a is None or b is None:
                    continue
                reference = PointNum(*prior_xy) if prior_xy is not None else point.num
                projection = self._project_to_parametric_line(reference, a.num, b.num - a.num)
                if projection is None:
                    continue
                projected, t_value = projection
                if prior_xy is not None:
                    point.num = projected
                line_priors[point_name] = {"kind": kind, "a": a.name, "b": b.name, "t": t_value}
                applied[point_name] = kind
                continue
            if kind in {"on_pline", "on_tline"}:
                origin = point_map.get(spec["origin"])
                u = point_map.get(spec["u"])
                v = point_map.get(spec["v"])
                if origin is None or u is None or v is None:
                    continue
                direction = v.num - u.num
                if kind == "on_tline":
                    direction = direction.rot90()
                reference = PointNum(*prior_xy) if prior_xy is not None else point.num
                projection = self._project_to_parametric_line(reference, origin.num, direction)
                if projection is None:
                    continue
                projected, t_value = projection
                if prior_xy is not None:
                    point.num = projected
                line_priors[point_name] = {
                    "kind": kind,
                    "origin": origin.name,
                    "u": u.name,
                    "v": v.name,
                    "t": t_value,
                }
                applied[point_name] = kind

        for point in points:
            clause = getattr(point, "clause", None)
            if clause is None or len(clause.sentences) != 1:
                continue
            if self._has_explicit_coordinate(point):
                continue
            sentence = clause.sentences[0]
            if not sentence:
                continue
            tag = sentence[0]
            if tag == "intersection_ll" and len(sentence) >= 6:
                _, out_name, a_name, b_name, c_name, d_name = sentence[:6]
                if out_name != point.name:
                    continue
                a = point_map.get(a_name)
                b = point_map.get(b_name)
                c = point_map.get(c_name)
                d = point_map.get(d_name)
                if None in (a, b, c, d):
                    continue
                pts = line_line_intersection(LineNum(a.num, b.num), LineNum(c.num, d.num))
                if pts:
                    point.num = pts[0]
                    applied[point.name] = tag
                continue
            if tag == "intersection_lc" and len(sentence) >= 5 and point.name in point_priors:
                _, out_name, a_name, o_name, b_name = sentence[:5]
                if out_name != point.name:
                    continue
                a = point_map.get(a_name)
                o = point_map.get(o_name)
                b = point_map.get(b_name)
                if None in (a, o, b):
                    continue
                try:
                    candidates = line_circle_intersection(
                        LineNum(a.num, b.num),
                        CircleNum(center=o.num, radius=o.num.distance(b.num)),
                    )
                except (InvalidIntersectError, ValueError):
                    continue
                if not candidates:
                    continue
                prior = PointNum(*point_priors[point.name])
                point.num = min(candidates, key=lambda cand: cand.distance(prior))
                applied[point.name] = tag
                continue
            if tag == "intersection_cc" and len(sentence) >= 5 and point.name in point_priors:
                _, out_name, o_name, w_name, a_name = sentence[:5]
                if out_name != point.name:
                    continue
                o = point_map.get(o_name)
                w = point_map.get(w_name)
                a = point_map.get(a_name)
                if None in (o, w, a):
                    continue
                try:
                    candidates = circle_circle_intersection(
                        CircleNum(center=o.num, radius=o.num.distance(a.num)),
                        CircleNum(center=w.num, radius=w.num.distance(a.num)),
                    )
                except (InvalidIntersectError, ValueError):
                    continue
                if not candidates:
                    continue
                prior = PointNum(*point_priors[point.name])
                point.num = min(candidates, key=lambda cand: cand.distance(prior))
                applied[point.name] = tag

        return line_priors, applied

    def _apply_on_line_length_branch_initializations(
        self,
        points: list[Point],
        constraints: list[Statement],
        point_priors: dict[str, tuple[float, float]],
        construction_clauses: list["Clause"] | None = None,
    ) -> dict[str, str]:
        point_map = {p.name: p for p in points}
        point_constraints: dict[str, list[Statement]] = {p.name: [] for p in points}
        for st in constraints:
            for arg in st.args:
                if isinstance(arg, Point) and arg.name in point_constraints:
                    point_constraints[arg.name].append(st)

        applied: dict[str, str] = {}
        scorer = MetricCoordinateSolver(
            points=points,
            constraints=constraints,
            debug=False,
            parameterize_carriers=self.config.carrier_parameterization,
            construction_clauses=construction_clauses,
        )

        for point in points:
            clause = getattr(point, "clause", None)
            if clause is None or len(clause.sentences) != 1 or self._has_explicit_coordinate(point):
                continue
            sentence = clause.sentences[0]
            if not sentence or sentence[0] != "on_line" or len(sentence) < 4:
                continue
            _, out_name, a_name, b_name = sentence[:4]
            if out_name != point.name:
                continue
            a = point_map.get(a_name)
            b = point_map.get(b_name)
            if a is None or b is None:
                continue
            direction = b.num - a.num
            den = np.hypot(direction.x, direction.y)
            if den < 1e-8:
                continue
            unit = PointNum(direction.x / den, direction.y / den)

            best_choice: PointNum | None = None
            best_score: float | None = None
            original_num = point.num

            for st in point_constraints.get(point.name, []):
                if st.predicate.NAME != "lconst" or len(st.args) != 3:
                    continue
                p0, p1, length = st.args
                if not isinstance(p0, Point) or not isinstance(p1, Point):
                    continue
                if p0.name == point.name:
                    ref = p1
                elif p1.name == point.name:
                    ref = p0
                else:
                    continue
                ref_point = point_map.get(ref.name)
                if ref_point is None:
                    continue
                ref_projection = self._project_to_parametric_line(ref_point.num, a.num, direction)
                if ref_projection is None:
                    continue
                ref_projected, _ = ref_projection
                if ref_projected.distance(ref_point.num) > 1e-4:
                    continue

                distance = float(length)
                candidates = [
                    ref_point.num + unit * distance,
                    ref_point.num - unit * distance,
                ]
                for candidate in candidates:
                    point.num = candidate
                    residual = scorer._vector_residual(scorer.x0)
                    score = float(np.linalg.norm(residual))
                    if best_score is None or score < best_score:
                        best_choice = candidate
                        best_score = score

            point.num = original_num
            if best_choice is not None:
                point.num = best_choice
                applied[point.name] = "on_line_lconst_branch"

        return applied

    def _generate_candidate_snapshots(
        self,
        points: list[Point],
        point_priors: dict[str, tuple[float, float]],
    ) -> list[dict[str, Any]]:
        base = self._snapshot_points(points)
        if not points:
            return [{"candidate_id": "candidate_0", "label": "original", "snapshot": base}]

        xy = np.array(list(base.values()), dtype=float)
        center = np.mean(xy, axis=0)

        def transform(label: str, fn) -> dict[str, Any]:
            snap: dict[str, tuple[float, float]] = {}
            for name, (x, y) in base.items():
                nx, ny = fn(np.array([x, y], dtype=float))
                snap[name] = (float(nx), float(ny))
            return {"candidate_id": label, "label": label, "snapshot": snap}

        candidates: list[dict[str, Any]] = [
            {"candidate_id": "candidate_0", "label": "original", "snapshot": base},
            transform("candidate_mirror_x", lambda p: np.array([p[0], 2 * center[1] - p[1]])),
            transform("candidate_mirror_y", lambda p: np.array([2 * center[0] - p[0], p[1]])),
            transform(
                "candidate_rot90",
                lambda p: center + np.array([-(p[1] - center[1]), p[0] - center[0]]),
            ),
            transform(
                "candidate_rot180",
                lambda p: center + np.array([-(p[0] - center[0]), -(p[1] - center[1])]),
            ),
            transform(
                "candidate_scale_085",
                lambda p: center + 0.85 * (p - center),
            ),
            transform(
                "candidate_scale_115",
                lambda p: center + 1.15 * (p - center),
            ),
        ]

        point_map = {p.name: p for p in points}
        for point in points:
            clause = getattr(point, "clause", None)
            if clause is None or len(clause.sentences) != 1:
                continue
            sentence = clause.sentences[0]
            if not sentence:
                continue
            tag = sentence[0]
            if tag == "intersection_lc" and len(sentence) >= 5:
                _, out_name, a_name, o_name, b_name = sentence[:5]
                a = point_map.get(a_name)
                o = point_map.get(o_name)
                b = point_map.get(b_name)
                if None in (a, o, b):
                    continue
                try:
                    pts = line_circle_intersection(
                        LineNum(a.num, b.num),
                        CircleNum(center=o.num, radius=o.num.distance(b.num)),
                    )
                except (InvalidIntersectError, ValueError):
                    pts = ()
                if len(pts) >= 2:
                    for idx, cand in enumerate(pts[:2], start=1):
                        snap = dict(base)
                        snap[out_name] = (cand.x, cand.y)
                        candidates.append(
                            {
                                "candidate_id": f"{out_name}_lc_branch_{idx}",
                                "label": f"{out_name}_lc_branch_{idx}",
                                "snapshot": snap,
                            }
                        )
            elif tag == "intersection_cc" and len(sentence) >= 5:
                _, out_name, o_name, w_name, a_name = sentence[:5]
                o = point_map.get(o_name)
                w = point_map.get(w_name)
                a = point_map.get(a_name)
                if None in (o, w, a):
                    continue
                try:
                    pts = circle_circle_intersection(
                        CircleNum(center=o.num, radius=o.num.distance(a.num)),
                        CircleNum(center=w.num, radius=w.num.distance(a.num)),
                    )
                except (InvalidIntersectError, ValueError):
                    pts = ()
                if len(pts) >= 2:
                    prior = point_priors.get(out_name)
                    ordered = list(pts)
                    if prior is not None:
                        prior_num = PointNum(*prior)
                        ordered = sorted(pts, key=lambda pnum: pnum.distance(prior_num))
                    for idx, cand in enumerate(ordered[:2], start=1):
                        snap = dict(base)
                        snap[out_name] = (cand.x, cand.y)
                        candidates.append(
                            {
                                "candidate_id": f"{out_name}_cc_branch_{idx}",
                                "label": f"{out_name}_cc_branch_{idx}",
                                "snapshot": snap,
                            }
                        )

        max_candidates = max(1, int(self.config.max_attempts))
        dedup: list[dict[str, Any]] = []
        seen: set[tuple[tuple[str, tuple[float, float]], ...]] = set()
        for cand in candidates:
            key = tuple(
                sorted(
                    (
                        name,
                        (round(x, 8), round(y, 8)),
                    )
                    for name, (x, y) in cand["snapshot"].items()
                )
            )
            if key in seen:
                continue
            seen.add(key)
            dedup.append(cand)
            if len(dedup) >= max_candidates:
                break
        return dedup

    def solve_and_update(self, proof: "ProofState", problemJGEX: "ProblemJGEX") -> dict[str, Any]:
        overall_started = time.perf_counter()
        _runner_phase_event(
            "metric_solve_and_update_start",
            problem=problemJGEX.name,
            construction_count=len(problemJGEX.constructions),
            assumption_count=len(problemJGEX.assumptions),
            joint_optimize_all_constraints=self.config.joint_optimize_all_constraints,
            continuation_build=self.config.continuation_build,
        )
        parse_started = time.perf_counter()
        assumptions = self._parse_assumptions(proof, problemJGEX)
        _runner_phase_event(
            "metric_parse_assumptions_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - parse_started,
            assumptions_count=len(assumptions),
            ncoll_assumption_count=sum(1 for st in assumptions if st.predicate.NAME == "ncoll"),
        )
        split_started = time.perf_counter()
        build_assumptions, deferred_assumptions = self._split_assumptions_for_build(
            assumptions
        )
        _runner_phase_event(
            "metric_split_assumptions_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - split_started,
            build_assumptions_count=len(build_assumptions),
            deferred_assumptions_count=len(deferred_assumptions),
        )
        lower_started = time.perf_counter()
        build_assumptions, lowered_build_constraints, trig_lowering_report = self._lower_trig_constraints(
            proof, build_assumptions
        )
        _runner_phase_event(
            "metric_lower_trig_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - lower_started,
            build_assumptions_count=len(build_assumptions),
            lowered_build_constraints_count=len(lowered_build_constraints),
        )
        collect_started = time.perf_counter()
        construction_constraints = self._collect_construction_constraints(proof)
        raw_build_constraints = construction_constraints + build_assumptions
        build_constraints, derived_area_metric_lowering_count = (
            self._lower_metric_constraints_for_solver(raw_build_constraints)
        )
        _runner_phase_event(
            "metric_collect_constraints_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - collect_started,
            construction_constraints_count=len(construction_constraints),
            raw_build_constraints_count=len(raw_build_constraints),
            build_constraints_count=len(build_constraints),
            derived_area_metric_lowering_count=derived_area_metric_lowering_count,
            ncoll_constraints_count=sum(1 for st in build_constraints if st.predicate.NAME == "ncoll"),
            coll_constraints_count=sum(1 for st in build_constraints if st.predicate.NAME == "coll"),
        )
        construction_clauses = list(problemJGEX.constructions)
        points = list(proof.symbols_graph.nodes_of_type(Point))
        if not points:
            raise MetricCoordinateBuildError("No points available for metric solve.")
        priors_started = time.perf_counter()
        point_priors = self._load_point_priors(problemJGEX)
        soft_priors = self._select_soft_priors(points, point_priors)
        explicit_anchor_priors = self._select_explicit_anchor_priors(problemJGEX, points)
        for point in points:
            if point.name in soft_priors:
                x, y = soft_priors[point.name]
                point.num = PointNum(x, y)
        line_priors, structured_inits = self._apply_branch_aware_initializations(
            points, point_priors
        )
        structured_inits.update(
            self._apply_on_line_length_branch_initializations(
                points,
                build_constraints,
                point_priors,
                construction_clauses=construction_clauses,
            )
        )
        _runner_phase_event(
            "metric_prepare_priors_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - priors_started,
            point_count=len(points),
            point_priors_count=len(point_priors),
            soft_priors_count=len(soft_priors),
            line_priors_count=len(line_priors),
            structured_init_count=len(structured_inits),
        )

        last_report: dict[str, Any] | None = None

        structural_names = {
            "coll",
            "perp",
            "para",
            "midp",
            "angle_bisector",
            "cyclic",
            "circle",
            "eqangle",
            "angle3_eq",
            "angle3_supp",
        }
        metric_names = {"cong", "lconst", "l2const", "rconst", "r2const"}

        def stage_plan() -> list[dict[str, Any]]:
            if not self.config.continuation_build:
                return [
                    {
                        "name": "single",
                        "constraints": build_constraints,
                        "metric_weight": self.config.metric_weight,
                        "angle_weight": self.config.angle_weight,
                    }
                ]
            structural_constraints = [
                st for st in build_constraints if st.predicate.NAME in structural_names
            ]
            metric_constraints = [
                st
                for st in build_constraints
                if st.predicate.NAME in structural_names | metric_names
            ]
            return [
                {
                    "name": "structure",
                    "constraints": structural_constraints,
                    "metric_weight": 0.0,
                    "angle_weight": 0.0,
                },
                {
                    "name": "continuation",
                    "constraints": build_constraints,
                    "metric_weight": self.config.metric_weight
                    * self.config.continuation_metric_scale,
                    "angle_weight": self.config.angle_weight
                    * self.config.continuation_angle_scale,
                },
                {
                    "name": "full",
                    "constraints": build_constraints,
                    "metric_weight": self.config.metric_weight,
                    "angle_weight": self.config.angle_weight,
                },
            ]

        candidates_started = time.perf_counter()
        candidate_snapshots = self._generate_candidate_snapshots(points, point_priors)
        planned_stages = stage_plan()
        _runner_phase_event(
            "metric_generate_candidates_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - candidates_started,
            candidate_count=len(candidate_snapshots),
            stage_count=len(planned_stages),
            stage_names=[stage["name"] for stage in planned_stages],
        )
        candidate_reports: list[dict[str, Any]] = []
        best_success: dict[str, Any] | None = None
        best_failure: dict[str, Any] | None = None

        for candidate in candidate_snapshots:
            candidate_started = time.perf_counter()
            _runner_phase_event(
                "metric_candidate_start",
                problem=problemJGEX.name,
                candidate_id=candidate["candidate_id"],
                candidate_label=candidate["label"],
            )
            self._restore_points(points, candidate["snapshot"])
            stage_reports: list[dict[str, Any]] = []
            final_report: Any = None
            for stage in planned_stages:
                stage_started = time.perf_counter()
                _runner_phase_event(
                    "metric_stage_solve_start",
                    problem=problemJGEX.name,
                    candidate_id=candidate["candidate_id"],
                    stage_name=stage["name"],
                    constraints_count=len(stage["constraints"]),
                    metric_weight=stage["metric_weight"],
                    angle_weight=stage["angle_weight"],
                )
                solver = MetricCoordinateSolver(
                    points=points,
                    constraints=stage["constraints"],
                    coordinate_priors=soft_priors,
                    anchor_coordinate_priors=explicit_anchor_priors,
                    line_priors=line_priors,
                    coordinate_prior_weight=(
                        0.0 if self.config.use_prior_as_init_only else 1e-3
                    ),
                    anchor_coordinate_prior_weight=(
                        0.0
                        if self.config.use_prior_as_init_only
                        else self.config.anchor_coordinate_prior_weight
                    ),
                    anchor_coordinate_prior_delta=self.config.anchor_coordinate_prior_delta,
                    line_prior_weight=(
                        0.0 if self.config.use_prior_as_init_only else 1e-3
                    ),
                    min_separation=self.config.crowd_min_separation,
                    separation_weight=self.config.crowd_weight,
                    structural_weight=self.config.structural_weight,
                    metric_weight=stage["metric_weight"],
                    angle_weight=stage["angle_weight"],
                    total_loss_tol=self.config.success_total_loss_tol,
                    debug=self.config.debug,
                    parameterize_carriers=self.config.carrier_parameterization,
                    segment_min_length=self.config.segment_min_length,
                    segment_regularizer_weight=self.config.segment_regularizer_weight,
                    gauge_weight=self.config.gauge_weight,
                    construction_clauses=construction_clauses,
                )
                report = solver.solve()
                _runner_phase_event(
                    "metric_stage_solve_end",
                    problem=problemJGEX.name,
                    candidate_id=candidate["candidate_id"],
                    stage_name=stage["name"],
                    elapsed_time=time.perf_counter() - stage_started,
                    success=bool(report.success),
                    total_loss=float(report.total_loss),
                    max_raw_residual=float(report.max_residual),
                    failed_constraints_count=len(report.failed_constraints),
                )
                for i, p in enumerate(points):
                    p.num = PointNum(report.coords[2 * i], report.coords[2 * i + 1])
                stage_debug = report.to_debug_dict()
                stage_debug["candidate_id"] = candidate["candidate_id"]
                stage_debug["stage"] = stage["name"]
                stage_debug["constraints_count"] = len(stage["constraints"])
                stage_debug["metric_weight"] = stage["metric_weight"]
                stage_debug["angle_weight"] = stage["angle_weight"]
                stage_reports.append(stage_debug)
                self._append_debug_jsonl(
                    proof,
                    {
                        "event": "metric_stage",
                        "problem": problemJGEX.name,
                        "candidate_id": candidate["candidate_id"],
                        "stage_name": stage["name"],
                        "constraints_count": len(stage["constraints"]),
                        "metric_weight": stage["metric_weight"],
                        "angle_weight": stage["angle_weight"],
                        "total_weighted_loss": report.total_loss,
                        "max_raw_residual": report.max_residual,
                        "passed": report.success,
                        "constraint_rows": report.constraint_rows,
                    },
                )
                final_report = report
            assert final_report is not None
            candidate_result = {
                "candidate_id": candidate["candidate_id"],
                "label": candidate["label"],
                "success": bool(final_report.success),
                "total_loss": float(final_report.total_loss),
                "max_raw_residual": float(final_report.max_residual),
                "failed_count": len(
                    [f for f in final_report.failed_constraints if f.get("raw_residual") is not None]
                ),
                "coords": [(p.num.x, p.num.y) for p in points],
                "snapshot": self._snapshot_points(points),
                "metric_report": final_report.to_debug_dict(),
            }
            last_report = final_report.to_debug_dict()
            last_report["candidate_id"] = candidate["candidate_id"]
            last_report["stages"] = stage_reports
            candidate_reports.append(candidate_result)
            _runner_phase_event(
                "metric_candidate_end",
                problem=problemJGEX.name,
                candidate_id=candidate["candidate_id"],
                elapsed_time=time.perf_counter() - candidate_started,
                success=candidate_result["success"],
                total_loss=candidate_result["total_loss"],
                max_raw_residual=candidate_result["max_raw_residual"],
                failed_count=candidate_result["failed_count"],
            )
            if final_report.success:
                if (
                    best_success is None
                    or candidate_result["total_loss"] < best_success["total_loss"]
                ):
                    best_success = candidate_result
            else:
                rank = (
                    candidate_result["failed_count"],
                    candidate_result["max_raw_residual"],
                    candidate_result["total_loss"],
                )
                if best_failure is None:
                    best_failure = candidate_result
                else:
                    best_rank = (
                        best_failure["failed_count"],
                        best_failure["max_raw_residual"],
                        best_failure["total_loss"],
                    )
                    if rank < best_rank:
                        best_failure = candidate_result

        chosen = best_success or best_failure
        if chosen is None:
            raise MetricCoordinateBuildError(
                f"Metric coordinate solve failed: {last_report}"
            )
        select_started = time.perf_counter()
        _runner_phase_event(
            "metric_candidate_select_start",
            problem=problemJGEX.name,
            selected_candidate=chosen["candidate_id"],
            best_success=best_success is not None,
        )
        self._restore_points(points, chosen["snapshot"])
        replayed_atomic_premises = (
            proof.dep_graph.rebuild_from_atomic_premises_after_coordinate_update()
        )
        proof.matcher.update()
        _runner_phase_event(
            "metric_candidate_select_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - select_started,
            selected_candidate=chosen["candidate_id"],
            replayed_atomic_premises=replayed_atomic_premises,
            dep_graph_size=len(proof.dep_graph.hyper_graph),
        )
        last_report = chosen["metric_report"]
        last_report["candidate_id"] = chosen["candidate_id"]
        last_report["selected_candidate"] = chosen["candidate_id"]
        last_report["replayed_atomic_premises"] = replayed_atomic_premises
        last_report["all_candidates"] = [
            {
                "candidate_id": cand["candidate_id"],
                "success": cand["success"],
                "total_loss": cand["total_loss"],
                "max_raw_residual": cand["max_raw_residual"],
                "failed_count": cand["failed_count"],
            }
            for cand in candidate_reports
        ]
        self._append_debug_jsonl(
            proof,
            {
                "event": "metric_candidate_selection",
                "problem": problemJGEX.name,
                "selected_candidate": chosen["candidate_id"],
                "replayed_atomic_premises": replayed_atomic_premises,
                "all_candidates": last_report["all_candidates"],
            },
        )

        if best_success is None:
            raise MetricCoordinateBuildError(
                "Metric coordinate solve failed across all candidates. "
                f"best_failure={best_failure}"
            )

        # Validate construction basics and assumptions under corrected coordinates.
        validation_started = time.perf_counter()
        _runner_phase_event(
            "metric_validation_start",
            problem=problemJGEX.name,
            constraints_count=len(build_constraints),
        )
        failed: list[str] = []
        constraints_to_validate = build_constraints
        validator = MetricCoordinateSolver(
            points=points,
            constraints=constraints_to_validate,
            coordinate_prior_weight=0.0,
            anchor_coordinate_prior_weight=0.0,
            line_prior_weight=0.0,
            min_separation=self.config.crowd_min_separation,
            separation_weight=self.config.crowd_weight,
            structural_weight=self.config.structural_weight,
            metric_weight=self.config.metric_weight,
            angle_weight=self.config.angle_weight,
            total_loss_tol=self.config.success_total_loss_tol,
            debug=self.config.debug,
            parameterize_carriers=self.config.carrier_parameterization,
            segment_min_length=self.config.segment_min_length,
            segment_regularizer_weight=self.config.segment_regularizer_weight,
            gauge_weight=self.config.gauge_weight,
            construction_clauses=construction_clauses,
        )
        _, residual_failures, constraint_rows, total_loss = validator.evaluate_constraints(
            validator.x0
        )
        _runner_phase_event(
            "metric_validation_evaluate_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - validation_started,
            residual_failure_count=len(residual_failures),
            total_loss=float(total_loss),
        )
        residual_fail_set = {
            row["statement"]
            for row in residual_failures
            if row.get("raw_residual") is not None
        }
        for st in constraints_to_validate:
            if st.to_str() in residual_fail_set:
                failed.append(st.to_str())
                continue
            if st.predicate.NAME not in validator.SUPPORTED and not st.check_numerical():
                failed.append(st.to_str())
        if failed:
            raise MetricCoordinateBuildError(
                "Metric coordinate validation failed after solve. "
                f"failed={failed}, report={last_report}"
            )

        # Add assumptions as formal premises only after coordinate correction.
        add_started = time.perf_counter()
        _runner_phase_event(
            "metric_add_premises_start",
            problem=problemJGEX.name,
            assumptions_count=len(assumptions),
            lowered_build_constraints_count=len(lowered_build_constraints),
        )
        added = 0
        for st in assumptions:
            proof.dep_graph.explicit_premise_statements.add(st)
            # Coordinate optimization is already complete at this point.
            # Populate visual hints from explicit premises only after the
            # metric solve, so these edges affect rendering/matcher guards
            # without becoming metric constraints or precompile inputs.
            proof.dep_graph.ensure_visible_segments_for_explicit_constant(st)
            proof.dep_graph.ensure_visible_segments_for_explicit_predicate(st)
            if st in proof.dep_graph.hyper_graph:
                continue
            if st.predicate.NAME in validator.SUPPORTED:
                proof.dep_graph.check_numerical[st] = True
            if st in deferred_assumptions:
                proof.dep_graph.check_numerical[st] = True
            dep = Dependency.mk(st, IN_PREMISES, ())
            dep.add()
            added += 1
        lowered_added = 0
        for st in lowered_build_constraints:
            if st in proof.dep_graph.hyper_graph:
                continue
            proof.dep_graph.check_numerical[st] = True
            dep = Dependency.mk(st, IN_PREMISES, ())
            dep.add()
            lowered_added += 1
        _runner_phase_event(
            "metric_add_premises_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - add_started,
            assumptions_added=added,
            lowered_assumptions_added=lowered_added,
            dep_graph_size=len(proof.dep_graph.hyper_graph),
        )

        debug_report = {
            "metric_report": last_report,
            "selected_candidate": last_report.get("selected_candidate"),
            "replayed_atomic_premises": replayed_atomic_premises,
            "candidate_reports": last_report.get("all_candidates", []),
            "assumptions_added": added,
            "lowered_assumptions_added": lowered_added,
            "assumptions_count": len(assumptions),
            "build_assumptions_count": len(build_assumptions),
            "deferred_assumptions_count": len(deferred_assumptions),
            "deferred_predicate_names": sorted(
                {st.predicate.NAME for st in deferred_assumptions}
            ),
            "constraints_count": len(build_constraints),
            "raw_constraints_count": len(raw_build_constraints),
            "derived_area_metric_lowering_count": derived_area_metric_lowering_count,
            "prior_json": self.config.prior_json,
            "prior_used": bool(soft_priors),
            "prior_points": sorted(soft_priors),
            "anchor_prior_used": bool(explicit_anchor_priors),
            "anchor_prior_points": sorted(explicit_anchor_priors),
            "anchor_coordinate_prior_weight": self.config.anchor_coordinate_prior_weight,
            "anchor_coordinate_prior_delta": self.config.anchor_coordinate_prior_delta,
            "line_prior_used": bool(line_priors),
            "line_prior_points": sorted(line_priors),
            "structured_init_used": bool(structured_inits),
            "structured_init_points": dict(sorted(structured_inits.items())),
            "trig_lowering": self.config.trig_lowering,
            "trig_lowering_report": trig_lowering_report,
            "continuation_build": self.config.continuation_build,
            "continuation_metric_scale": self.config.continuation_metric_scale,
            "continuation_angle_scale": self.config.continuation_angle_scale,
            "carrier_parameterization": self.config.carrier_parameterization,
            "delay_numeric_constants": self.config.delay_numeric_constants,
            "soft_build": self.config.soft_build,
            "joint_optimize_all_constraints": self.config.joint_optimize_all_constraints,
            "use_prior_as_init_only": self.config.use_prior_as_init_only,
            "crowd_weight": self.config.crowd_weight,
            "crowd_min_separation": self.config.crowd_min_separation,
            "structural_weight": self.config.structural_weight,
            "metric_weight": self.config.metric_weight,
            "angle_weight": self.config.angle_weight,
            "success_total_loss_tol": self.config.success_total_loss_tol,
            "segment_min_length": self.config.segment_min_length,
            "segment_regularizer_weight": self.config.segment_regularizer_weight,
            "gauge_weight": self.config.gauge_weight,
            "validation_total_loss": total_loss,
            "validation_constraint_rows": constraint_rows,
        }
        proof.metric_debug_report = debug_report  # type: ignore[attr-defined]
        _runner_phase_event(
            "metric_solve_and_update_end",
            problem=problemJGEX.name,
            elapsed_time=time.perf_counter() - overall_started,
            selected_candidate=last_report.get("selected_candidate"),
            constraints_count=len(build_constraints),
            assumptions_count=len(assumptions),
        )
        return debug_report
