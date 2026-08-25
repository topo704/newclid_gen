from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

from newclid.algebraic_reasoning.equation_record import EquationRecord, equation_fingerprint
from newclid.algebraic_reasoning.affine_system import (
    AffineEquationSystem,
    AffineQueryResult,
)
from newclid.algebraic_reasoning.feedback_simplifier import (
    build_feedback_substitutions,
    collect_target_local_relations as collect_feedback_target_local_relations,
    feedback_label_for_symbol as shared_feedback_label_for_symbol,
    format_feedback_expr as shared_format_feedback_expr,
)
from newclid.algebraic_reasoning.formula_registry import (
    FormulaGoal,
    default_formula_registry,
)
from newclid.algebraic_reasoning.formula_symbols import (
    area_symbol,
    length_symbol,
    trig_symbol,
)
from newclid.dependencies.dependency import NUMERIC_COMPUTE, NUMERICAL_CHECK, Dependency
from newclid.dependencies.symbols import Point
from newclid.numerical import close_enough
from newclid.predicates.affine_metric import build_length_affine_expr
from newclid.predicates.constant_perimeter import _perimeter_edges
from newclid.predicates.line_relation_alias import (
    find_strict_line_relation_equivalent,
    iter_strict_line_relation_candidates,
    materialize_shared_vertex_perp_aliases,
)
from newclid.predicates.predicate import Predicate
from newclid.statement import Statement
from newclid.tools import fraction_to_len
from newclid.numeric_solver import _length_record_to_ratio_log_record

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore

if TYPE_CHECKING:
    from newclid.dependencies.dependency_graph import DependencyGraph
    from newclid.proof import ProofState
    from newclid.numeric_solver import NumericGoalSolver


def _seg_key(a: Any, b: Any) -> tuple[str, str]:
    return tuple(sorted((a.name, b.name)))


def _collinear_between(a: Point, m: Point, b: Point) -> bool:
    am = m.num - a.num
    bm = m.num - b.num
    return am.dot(bm) < 0 or close_enough(am.dot(bm), 0.0)


def _length_symbol(seg: tuple[str, str]):
    if sp is None:
        raise RuntimeError("sympy is required for length closure")
    return length_symbol(seg[0], seg[1])


def _ratio_symbol(seg: tuple[str, str]):
    if sp is None:
        raise RuntimeError("sympy is required for ratio affine support")
    return sp.Symbol(f"Q_{seg[0]}_{seg[1]}", real=True)


def _length_expr(value: Any):
    if sp is None:
        return value
    if isinstance(value, Fraction):
        return sp.Rational(value.numerator, value.denominator)
    return sp.simplify(value)


def _frac_token(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _canonical_angle_names(
    left_name: str, vertex_name: str, right_name: str
) -> tuple[str, str, str]:
    if Predicate.compare(left_name, right_name) <= 0:
        return (left_name, vertex_name, right_name)
    return (right_name, vertex_name, left_name)


def _name_key(name: str):
    return Predicate.custom_key(name)


def _seg_name_key(seg: tuple[str, str]) -> tuple[Any, Any]:
    return (_name_key(seg[0]), _name_key(seg[1]))


def _affine_coeff_is(value: Any, target: int) -> bool:
    if sp is None:
        try:
            return float(value) == float(target)
        except Exception:
            return False
    try:
        return sp.simplify(value - target) == 0
    except Exception:
        return False


@dataclass
class LengthTarget:
    kind: Literal[
        "value",
        "zero_relation",
        "nonlinear_zero_relation",
        "ratio_zero_relation",
    ]
    expr: Any
    target_seg: tuple[str, str] | None
    output_tokens: tuple[str, ...] | None


@dataclass
class ExtractedLengthBundle:
    equations: list[Any] = field(default_factory=list)
    nonlinear_equations: list[Any] = field(default_factory=list)
    equation_dependency_lists: list[list["Statement"]] = field(default_factory=list)
    equation_metadata: list[dict[str, Any]] = field(default_factory=list)
    vars_by_seg: dict[tuple[str, str], Any] = field(default_factory=dict)
    blockers: list[dict[str, Any]] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)
    equation_index_by_text: dict[str, int] = field(default_factory=dict)
    equation_index_by_fingerprint: dict[str, int] = field(default_factory=dict)
    skipped_true_equation_count: int = 0
    merged_duplicate_equation_count: int = 0
    skipped_true_examples: list[str] = field(default_factory=list)
    merged_duplicate_examples: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _CandidatePredicate:
    NAME: str


@dataclass(frozen=True)
class _TrigCandidateStatement:
    pred_name: str
    a: Any
    b: Any
    c: Any
    value: Any

    @property
    def predicate(self) -> _CandidatePredicate:
        return _CandidatePredicate(self.pred_name)

    @property
    def args(self) -> tuple[Any, Any, Any, Any]:
        return (self.a, self.b, self.c, self.value)

    def to_str(self) -> str:
        return (
            f"{self.pred_name} {self.a.name} {self.b.name} {self.c.name} "
            f"{fraction_to_len(self.value)}"
        )


def _trig_value_expr(value: Any) -> Any:
    if sp is None:
        return value
    if isinstance(value, Fraction):
        return sp.Rational(value.numerator, value.denominator)
    return sp.simplify(value)


def _trig_value_key(value: Any) -> tuple[Any, ...]:
    if isinstance(value, Fraction):
        return ("fraction", value.numerator, value.denominator)
    if sp is not None:
        return ("expr", sp.sstr(sp.simplify(value)))
    return ("raw", str(value))


def _is_topological_angle_fraction(angle: Fraction) -> bool:
    normalized = Fraction(angle.numerator, angle.denominator)
    return normalized in {Fraction(0, 1), Fraction(1, 2), Fraction(1, 1)}


def _is_degenerate_trig_value(pred_name: str, value: Any) -> bool:
    if pred_name == "tanconst":
        return value == 0
    if pred_name in {"cosconst", "sinconst"}:
        return value in {0, 1, -1}
    return False


def _special_angle_trig_values(angle: Fraction) -> list[tuple[str, Any]]:
    if sp is None:
        return []
    angle = Fraction(angle.numerator, angle.denominator)
    if angle == Fraction(1, 6):
        return [
            ("sinconst", sp.Rational(1, 2)),
            ("cosconst", sp.sqrt(3) / 2),
            ("tanconst", sp.sqrt(3) / 3),
        ]
    if angle == Fraction(1, 4):
        return [
            ("sinconst", sp.sqrt(2) / 2),
            ("cosconst", sp.sqrt(2) / 2),
            ("tanconst", sp.Rational(1, 1)),
        ]
    if angle == Fraction(1, 3):
        return [
            ("sinconst", sp.sqrt(3) / 2),
            ("cosconst", sp.Rational(1, 2)),
            ("tanconst", sp.sqrt(3)),
        ]
    return []


def _angle_trig_values(angle: Fraction) -> list[tuple[str, Any]]:
    if _is_topological_angle_fraction(angle):
        return []
    values = list(_special_angle_trig_values(angle))
    if sp is None:
        return values
    angle_expr = sp.pi * sp.Rational(angle.numerator, angle.denominator)
    general = (
        ("sinconst", sp.sin(angle_expr)),
        ("cosconst", sp.cos(angle_expr)),
        ("tanconst", sp.tan(angle_expr)),
    )
    seen = {
        (
            pred_name,
            *_trig_value_key(value),
        )
        for pred_name, value in values
    }
    for pred_name, value in general:
        simplified = sp.simplify(value)
        if simplified in (sp.zoo, sp.oo, -sp.oo):
            continue
        key = (pred_name, *_trig_value_key(simplified))
        if key in seen:
            continue
        seen.add(key)
        values.append((pred_name, simplified))
    return values


def _extract_equal_length_affine_segments(
    terms: tuple[Any, ...], const: Any
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    if len(terms) != 2:
        return None
    if sp is not None:
        try:
            if sp.simplify(const) != 0:
                return None
        except Exception:
            return None
    else:
        try:
            if float(const) != 0.0:
                return None
        except Exception:
            return None
    t0, t1 = terms
    if (
        (_affine_coeff_is(t0.coeff, 1) and _affine_coeff_is(t1.coeff, -1))
        or (_affine_coeff_is(t0.coeff, -1) and _affine_coeff_is(t1.coeff, 1))
    ):
        return (_seg_key(t0.p, t0.q), _seg_key(t1.p, t1.q))
    return None


@dataclass
class LengthClosureContext:
    goal: "Statement"
    solver: "NumericGoalSolver"
    proof_state: "ProofState"
    dep_graph: "DependencyGraph"
    relevant_names: set[str]
    config: dict[str, Any]
    debug_enabled: bool = False
    extra_equation_records: tuple[EquationRecord, ...] = field(default_factory=tuple)
    algebraic_manipulator: Any | None = None
    query_dep_graph: Any | None = None
    allow_graph_writes: bool = True
    reject_direct_relation: bool = False

    @property
    def ar(self):
        """Return the explicit equation sink used by this closure run.

        Normal solver calls keep using ``dep_graph.ar``.  Candidate probes pass a
        private AlgebraicManipulator so goal-local promotion and solve caches do
        not mutate the frozen proof state.
        """

        if self.algebraic_manipulator is not None:
            return self.algebraic_manipulator
        return self.dep_graph.ar


@dataclass
class LengthClosureResult:
    goal: "Statement"
    solved: bool
    target_value: Any | None
    relation_proved: bool
    inserted_statement: "Statement | None"
    dependency: Any | None
    blockers: list[dict[str, Any]]
    debug: dict[str, Any]


def build_length_target(goal: "Statement", dep_graph) -> LengthTarget | None:
    if sp is None:
        return None
    name = goal.predicate.NAME
    args = goal.args
    if name == "lcompute":
        a, b = args
        seg = _seg_key(a, b)
        return LengthTarget("value", _length_symbol(seg), seg, None)
    if name == "pcompute":
        shape = args[0]
        points = tuple(args[1:])
        edges = _perimeter_edges(shape, points)
        if not edges:
            return None
        expr = sp.Integer(0)
        for a, b in edges:
            expr += _length_symbol(_seg_key(a, b))
        return LengthTarget("value", sp.simplify(expr), None, None)
    if name == "lconst":
        a, b, value = args
        seg = _seg_key(a, b)
        return LengthTarget(
            "zero_relation",
            sp.simplify(_length_symbol(seg) - _length_expr(value)),
            seg,
            goal.predicate.to_tokens(args),
        )
    if name == "l2const":
        a, b, value = args
        seg = _seg_key(a, b)
        return LengthTarget(
            "nonlinear_zero_relation",
            sp.simplify(_length_symbol(seg) ** 2 - _length_expr(value)),
            seg,
            goal.predicate.to_tokens(args),
        )
    if name == "cong" and len(args) >= 4:
        a, b, c, d = args[:4]
        seg1 = _seg_key(a, b)
        seg2 = _seg_key(c, d)
        return LengthTarget(
            "zero_relation",
            sp.simplify(_length_symbol(seg1) - _length_symbol(seg2)),
            None,
            goal.predicate.to_tokens(args),
        )
    if name == "eqratio" and len(args) >= 8:
        a, b, c, d, e, f, g, h = args[:8]
        seg1 = _seg_key(a, b)
        seg2 = _seg_key(c, d)
        seg3 = _seg_key(e, f)
        seg4 = _seg_key(g, h)
        return LengthTarget(
            "ratio_zero_relation",
            sp.simplify(
                _ratio_symbol(seg1)
                - _ratio_symbol(seg2)
                - _ratio_symbol(seg3)
                + _ratio_symbol(seg4)
            ),
            None,
            goal.predicate.to_tokens(args),
        )
    if name == "rconst":
        a, b, c, d, ratio = args
        seg1 = _seg_key(a, b)
        seg2 = _seg_key(c, d)
        k = sp.Rational(ratio.numerator, ratio.denominator)
        return LengthTarget(
            "zero_relation",
            sp.simplify(_length_symbol(seg1) - k * _length_symbol(seg2)),
            None,
            goal.predicate.to_tokens(args),
        )
    if name == "length_affine":
        return LengthTarget(
            "zero_relation",
            build_length_affine_expr(args[0], args[1]),
            None,
            goal.predicate.to_tokens(args),
        )
    return None


class LengthEquationExtractor:
    def __init__(self, ctx: LengthClosureContext):
        self.ctx = ctx
        self.dep_graph = ctx.dep_graph
        self.bundle = ExtractedLengthBundle()
        self.stage_times: dict[str, float] = defaultdict(float)
        self.visited_statement_count = 0
        self.candidate_generated_count = 0
        self.candidate_accepted_count = 0
        self.candidate_duplicate_count = 0
        self.candidate_rejected_by_relevance_count = 0
        self.visited_statement_count_by_rule: dict[str, int] = defaultdict(int)
        self.candidate_generated_count_by_rule: dict[str, int] = defaultdict(int)
        self.candidate_accepted_count_by_rule: dict[str, int] = defaultdict(int)
        self.candidate_duplicate_count_by_rule: dict[str, int] = defaultdict(int)
        self.candidate_rejected_by_relevance_count_by_rule: dict[str, int] = defaultdict(int)
        self.segment_parent: dict[tuple[str, str], tuple[str, str]] = {}

    def _register_seg(self, seg: tuple[str, str]) -> tuple[str, str]:
        canonical = tuple(sorted(seg, key=Predicate.custom_key))
        self.segment_parent.setdefault(canonical, canonical)
        return canonical

    def canonical_seg(self, seg: tuple[str, str]) -> tuple[str, str]:
        seg = self._register_seg(seg)
        parent = self.segment_parent[seg]
        if parent != seg:
            parent = self.canonical_seg(parent)
            self.segment_parent[seg] = parent
        return parent

    def _union_seg(self, left: tuple[str, str], right: tuple[str, str]) -> None:
        left_root = self.canonical_seg(left)
        right_root = self.canonical_seg(right)
        if left_root == right_root:
            return
        if _seg_name_key(left_root) <= _seg_name_key(right_root):
            self.segment_parent[right_root] = left_root
        else:
            self.segment_parent[left_root] = right_root

    def _build_segment_union_find(self) -> None:
        for stmt in self.dep_graph.hyper_graph:
            if not self.is_relevant_stmt(stmt):
                continue
            name = stmt.predicate.NAME
            args = stmt.args
            if name == "cong" and len(args) >= 4:
                p0, p1, p2, p3 = args[:4]
                self._union_seg(_seg_key(p0, p1), _seg_key(p2, p3))
            elif name == "circle" and len(args) >= 3:
                center = args[0]
                members = [point for point in args[1:] if point.name in self.ctx.relevant_names]
                if center.name not in self.ctx.relevant_names or len(members) < 2:
                    continue
                base_seg = _seg_key(center, members[0])
                for point in members[1:]:
                    self._union_seg(base_seg, _seg_key(center, point))
            elif name == "length_affine":
                maybe_pair = _extract_equal_length_affine_segments(args[0], args[1])
                if maybe_pair is None:
                    continue
                left_seg, right_seg = maybe_pair
                if not set(left_seg + right_seg).issubset(self.ctx.relevant_names):
                    continue
                self._union_seg(left_seg, right_seg)

    def canonicalize_length_expr(self, expr: Any) -> Any:
        if sp is None:
            return expr
        subs: dict[Any, Any] = {}
        for sym in getattr(expr, "free_symbols", set()):
            name = getattr(sym, "name", "")
            if not name.startswith("LEN__"):
                continue
            parts = name.split("__")
            if len(parts) != 3:
                continue
            canonical = self.get_var((parts[1], parts[2]))
            if canonical != sym:
                subs[sym] = canonical
        return sp.simplify(expr.subs(subs)) if subs else expr

    def _trace_stage(self, event: str, **payload: Any) -> None:
        writer = getattr(self.ctx.solver, "_write_numeric_trace", None)
        if not callable(writer):
            return
        try:
            writer(
                event,
                self.ctx.goal,
                equation_count=len(self.bundle.equations),
                nonlinear_equation_count=len(self.bundle.nonlinear_equations),
                blocker_count=len(self.bundle.blockers),
                candidate_generated_count=self.candidate_generated_count,
                candidate_accepted_count=self.candidate_accepted_count,
                candidate_duplicate_count=self.candidate_duplicate_count,
                **payload,
            )
        except Exception:
            return

    def _inc_counter(self, bucket: dict[str, int], rule_name: str, inc: int = 1) -> None:
        bucket[str(rule_name)] += inc

    def _mark_visited(self, rule_name: str) -> None:
        self.visited_statement_count += 1
        self._inc_counter(self.visited_statement_count_by_rule, rule_name)

    def _mark_relevance_rejected(self, rule_name: str) -> None:
        self.candidate_rejected_by_relevance_count += 1
        self._inc_counter(self.candidate_rejected_by_relevance_count_by_rule, rule_name)

    def get_var(self, seg: tuple[str, str]):
        seg = self.canonical_seg(seg)
        if seg not in self.bundle.vars_by_seg:
            self.bundle.vars_by_seg[seg] = _length_symbol(seg)
        return self.bundle.vars_by_seg[seg]

    def is_relevant_stmt(self, stmt: "Statement") -> bool:
        return self.ctx.solver._stmt_usable_as_length_input(
            stmt,
            self.ctx.relevant_names,
        )

    def is_relevant_points(self, *points: Any) -> bool:
        return all(p.name in self.ctx.relevant_names for p in points)

    def add_blocker(self, rule_name: str, reason: str, context: dict[str, Any] | None = None) -> None:
        row = {"rule_name": rule_name, "reason": reason}
        if context:
            row["context"] = context
        self.bundle.blockers.append(row)

    def add_eq(
        self,
        eq: Any,
        *,
        rule_name: str,
        source_predicates: list[str],
        dependency_stmts: list["Statement"],
    ) -> None:
        rule_key = str(rule_name)
        self.candidate_generated_count += 1
        self._inc_counter(self.candidate_generated_count_by_rule, rule_key)
        dedup_started = perf_counter()
        if hasattr(eq, "lhs") and hasattr(eq, "rhs"):
            eq = sp.Eq(
                self.canonicalize_length_expr(eq.lhs),
                self.canonicalize_length_expr(eq.rhs),
            )
        if sp is not None:
            try:
                simplified = sp.simplify(eq)
                is_trivial = simplified in (True, sp.true)
                if not is_trivial and hasattr(eq, "lhs") and hasattr(eq, "rhs"):
                    is_trivial = sp.simplify(eq.lhs - eq.rhs) == 0
                if is_trivial:
                    self.bundle.skipped_true_equation_count += 1
                    if len(self.bundle.skipped_true_examples) < 10:
                        self.bundle.skipped_true_examples.append(str(eq))
                    self.stage_times["extract_dedup_time"] += perf_counter() - dedup_started
                    return
            except Exception:
                pass
        eq_text = str(eq)
        fingerprint = ""
        if sp is not None:
            try:
                fingerprint = equation_fingerprint(eq)
            except Exception:
                fingerprint = ""
        existing_idx = None
        if fingerprint:
            existing_idx = self.bundle.equation_index_by_fingerprint.get(fingerprint)
        if existing_idx is None:
            existing_idx = self.bundle.equation_index_by_text.get(eq_text)
        unique_deps = list(dict.fromkeys(dependency_stmts))
        if existing_idx is not None:
            self.bundle.merged_duplicate_equation_count += 1
            self.candidate_duplicate_count += 1
            self._inc_counter(self.candidate_duplicate_count_by_rule, rule_key)
            if len(self.bundle.merged_duplicate_examples) < 10:
                self.bundle.merged_duplicate_examples.append(eq_text)
            prior_deps = self.bundle.equation_dependency_lists[existing_idx]
            merged_deps = list(dict.fromkeys(prior_deps + unique_deps))
            self.bundle.equation_dependency_lists[existing_idx] = merged_deps
            meta = self.bundle.equation_metadata[existing_idx]
            meta["dependencies"] = [stmt.to_str() for stmt in merged_deps]
            meta["source_predicates"] = list(
                dict.fromkeys(list(meta.get("source_predicates", [])) + source_predicates)
            )
            alt_rules = list(meta.get("alternate_rule_names", []))
            if rule_name != meta.get("rule_name") and rule_name not in alt_rules:
                alt_rules.append(rule_name)
                meta["alternate_rule_names"] = alt_rules
            self.stage_times["extract_dedup_time"] += perf_counter() - dedup_started
            return
        self.bundle.equations.append(eq)
        self.bundle.equation_dependency_lists.append(unique_deps)
        self.bundle.equation_metadata.append(
            {
                "rule_name": rule_name,
                "source_predicates": source_predicates,
                "equation": eq_text,
                "dependencies": [stmt.to_str() for stmt in unique_deps],
            }
        )
        self.bundle.equation_index_by_text[eq_text] = len(self.bundle.equations) - 1
        if fingerprint:
            self.bundle.equation_index_by_fingerprint[fingerprint] = (
                len(self.bundle.equations) - 1
            )
        self.candidate_accepted_count += 1
        self._inc_counter(self.candidate_accepted_count_by_rule, rule_key)
        self.stage_times["extract_dedup_time"] += perf_counter() - dedup_started
        if sp is not None:
            try:
                poly = sp.Poly(eq.lhs - eq.rhs, *sorted(eq.free_symbols, key=lambda s: s.name))
                if poly.total_degree() > 1:
                    self.bundle.nonlinear_equations.append(eq)
            except Exception:
                self.bundle.nonlinear_equations.append(eq)

    def _cosconst_degenerate_eqs(
        self, p: Point, q: Point, r: Point, value: Any, stmt: "Statement"
    ) -> list[tuple[Any, str, list[str], list["Statement"]]]:
        if sp is None:
            return []
        try:
            rv = sp.simplify(sp.Rational(value.numerator, value.denominator))
        except Exception:
            try:
                rv = sp.simplify(value)
            except Exception:
                return []
        seg_pr = self.get_var(_seg_key(p, r))
        seg_pq = self.get_var(_seg_key(p, q))
        seg_qr = self.get_var(_seg_key(q, r))

        if rv == 0:
            if not self.dep_graph.has_visible_polygon_edges((p, q, r)):
                return []
            perp_stmt = self.ensure_numeric_stmt(("perp", p.name, q.name, q.name, r.name))
            if perp_stmt is None:
                perp_stmt = self.ensure_numeric_stmt(
                    ("perp", q.name, p.name, q.name, r.name)
                )
            if perp_stmt is None:
                return []
            return [
                (
                    sp.Eq(seg_pr**2, seg_pq**2 + seg_qr**2),
                    "pythagorean",
                    ["cosconst", "perp"],
                    [stmt, perp_stmt],
                )
            ]

        if rv == -1:
            opp_stmt = self.ensure_numeric_stmt(("opp_ray", p.name, q.name, r.name))
            if opp_stmt is None:
                return []
            return [
                (
                    sp.Eq(seg_pr, seg_pq + seg_qr),
                    "degenerate_cosconst_collinear",
                    ["cosconst", "opp_ray"],
                    [stmt, opp_stmt],
                )
            ]

        if rv == 1:
            same_stmt = self.ensure_numeric_stmt(("same_ray", p.name, q.name, r.name))
            if same_stmt is None or q.num is None or p.num is None or r.num is None:
                return []
            dist_qp = q.num.distance(p.num)
            dist_qr = q.num.distance(r.num)
            if close_enough(dist_qp, dist_qr):
                return []
            if dist_qp > dist_qr:
                eq = sp.Eq(seg_pq, seg_pr + seg_qr)
            else:
                eq = sp.Eq(seg_qr, seg_pr + seg_pq)
            return [
                (
                    eq,
                    "degenerate_cosconst_collinear",
                    ["cosconst", "same_ray"],
                    [stmt, same_stmt],
                )
            ]
        return []

    def ensure_numeric_stmt(self, tokens: tuple[str, ...]) -> Statement | None:
        stmt = Statement.from_tokens(tokens, self.dep_graph)
        if stmt is None or not stmt.check_numerical():
            return None
        if stmt not in self.dep_graph.hyper_graph:
            if not self.ctx.allow_graph_writes:
                return stmt
            try:
                Dependency.mk(stmt, NUMERICAL_CHECK, tuple()).add()
            except Exception:
                return None
        return stmt

    def _dependency_statements(self, dep: Dependency | None) -> list[Statement]:
        if dep is None:
            return []
        if dep.why:
            return list(dep.why)
        return [dep.statement]

    def _check_angle_relation_without_materialize(
        self, stmt: Statement
    ) -> tuple[bool, list[Statement]]:
        query_graph = self.ctx.query_dep_graph or self.dep_graph
        query_stmt = (
            stmt
            if query_graph is self.dep_graph
            else Statement(stmt.predicate, stmt.args, query_graph)
        )
        if not query_stmt.check_numerical():
            return False, []
        if not query_stmt.predicate.check(query_stmt):
            return False, []
        dep = query_stmt.predicate.why(query_stmt)
        deps = self._dependency_statements(dep)
        return True, deps or [stmt]

    def _add_length_system_equations(self) -> None:
        if sp is None:
            return
        for record in self.ctx.ar.length_system.equations_by_key.values():
            eq = record.eq
            if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
                continue
            names: set[str] = set()
            supported = True
            for sym in getattr(eq, "free_symbols", set()):
                parts = getattr(sym, "name", "").split("__")
                if len(parts) != 3 or parts[0] != "LEN":
                    supported = False
                    break
                names.update((parts[1], parts[2]))
            if supported and names and not names.issubset(self.ctx.relevant_names):
                continue
            self.add_eq(
                eq,
                rule_name=record.source_rule or "length_affine_system",
                source_predicates=list(record.source_predicates),
                dependency_stmts=list(record.dependencies),
            )

    def _build_formula_goal(self) -> FormulaGoal | None:
        if sp is None:
            return None
        goal = self.ctx.goal
        name = goal.predicate.NAME
        if name in {"angle3_compute", "cos_compute"} and len(goal.args) == 3:
            a, b, c = goal.args
            return FormulaGoal(
                predicate_name=name,
                args=goal.args,
                dep_graph=self.dep_graph,
                target_symbols=(trig_symbol("cos", a, b, c),),
                relevant_points=(a, b, c),
                relevant_names=tuple(
                    sorted(self.ctx.relevant_names, key=Predicate.custom_key)
                ),
            )
        if name == "lcompute" and len(goal.args) == 2:
            a, b = goal.args
            return FormulaGoal(
                predicate_name=name,
                args=goal.args,
                dep_graph=self.dep_graph,
                target_symbols=(length_symbol(a, b),),
                relevant_points=(a, b),
                relevant_names=tuple(
                    sorted(self.ctx.relevant_names, key=Predicate.custom_key)
                ),
            )
        return None

    def add_formula_emissions(self, emissions) -> None:
        rows = self.bundle.debug.setdefault("goal_formula_emissions", [])
        for emission in emissions:
            if emission.kind != "residual":
                continue
            self.add_eq(
                emission.equation,
                rule_name=emission.rule_name,
                source_predicates=list(emission.source_predicates),
                dependency_stmts=list(emission.dependencies),
            )
            rows.append(
                {
                    "rule_name": emission.rule_name,
                    "equation": str(emission.equation),
                    "target_symbols": [str(sym) for sym in emission.target_symbols],
                    "dependencies": [stmt.to_str() for stmt in emission.dependencies],
                }
            )

    def _add_goal_formula_emissions(self) -> None:
        goal = self._build_formula_goal()
        if goal is None:
            return
        emissions = default_formula_registry().emit_for_goal(self.ctx, goal)
        if emissions:
            self.add_formula_emissions(emissions)

    def _add_pending_formula_hints(self) -> None:
        from newclid.algebraic_reasoning.pending_formula_advisor import PendingFormulaAdvisor

        hints = PendingFormulaAdvisor(self.ctx, self).collect()
        if not hints:
            return
        rows = self.bundle.debug.setdefault("pending_formula_hints", [])
        for hint in hints:
            self.add_blocker(
                hint.formula_name,
                "pending_formula_numeric_evidence",
                {
                    "message": hint.message,
                    "numeric_evidence": list(hint.numeric_evidence),
                    "missing_core_predicates": list(hint.missing_core_predicates),
                    "side_conditions": list(hint.side_conditions),
                    "would_trigger": list(hint.would_trigger),
                    "priority": hint.priority,
                },
            )
            rows.append(asdict(hint))

    def _right_triangle_perps(
        self,
    ) -> list[tuple[Any, Any, Any, "Statement"]]:
        out: list[tuple[Any, Any, Any, "Statement"]] = []
        seen: set[tuple[str, str, str]] = set()
        candidates: list[tuple[Statement, Statement]] = []
        for stmt in self.dep_graph.hyper_graph:
            if stmt.predicate.NAME != "perp":
                continue
            candidates.append((stmt, stmt))
        for args in iter_strict_line_relation_candidates(self.dep_graph, "perp"):
            stmt = Statement.from_tokens(("perp",) + args, self.dep_graph)
            if stmt is None:
                continue
            a, b, c, d = stmt.args[:4]
            equivalent = (
                stmt
                if stmt in self.dep_graph.hyper_graph
                else find_strict_line_relation_equivalent(self.dep_graph, "perp", a, b, c, d)
            )
            if equivalent is None:
                continue
            candidates.append((stmt, equivalent))
        for stmt, dep_stmt in candidates:
            if not self.is_relevant_stmt(dep_stmt) and not self.is_relevant_stmt(stmt):
                continue
            a, b, c, d = stmt.args
            vertex = None
            p = None
            q = None
            if a.name == c.name:
                vertex, p, q = a, b, d
            elif a.name == d.name:
                vertex, p, q = a, b, c
            elif b.name == c.name:
                vertex, p, q = b, a, d
            elif b.name == d.name:
                vertex, p, q = b, a, c
            if vertex is None or p is None or q is None:
                continue
            if not self.is_relevant_points(vertex, p, q) or p.name == q.name:
                continue
            # The hypotenuse can be an implicit length (for example a circle
            # radius); keep the visual guard focused on the two right-angle legs.
            if not (
                self.dep_graph.has_visible_segment(vertex, p)
                and self.dep_graph.has_visible_segment(vertex, q)
            ):
                continue
            key = (
                vertex.name,
                min(p.name, q.name, key=_name_key),
                max(p.name, q.name, key=_name_key),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append((vertex, p, q, dep_stmt))
        return out

    def _add_right_triangle_altitude_equations(
        self,
        coll_triples: list[tuple[Any, Any, Any, "Statement"]],
    ) -> None:
        seen: set[tuple[str, str, str, str]] = set()
        points = tuple(self.dep_graph.symbols_graph.nodes_of_type(Point))
        for p, m, q, coll_stmt in coll_triples:
            if _collinear_between(p, m, q):
                left, foot, right = p, m, q
            elif _collinear_between(m, p, q):
                left, foot, right = m, p, q
            elif _collinear_between(p, q, m):
                left, foot, right = p, q, m
            else:
                continue
            if not (
                self.dep_graph.has_visible_segment(left, foot)
                and self.dep_graph.has_visible_segment(foot, right)
            ):
                continue
            for vertex in points:
                if vertex.name in {left.name, foot.name, right.name}:
                    continue
                if not self.is_relevant_points(vertex, left, foot, right):
                    continue
                if not (
                    self.dep_graph.has_visible_segment(vertex, foot)
                    and self.dep_graph.has_visible_segment(vertex, left)
                    and self.dep_graph.has_visible_segment(vertex, right)
                ):
                    continue
                right_perp = find_strict_line_relation_equivalent(
                    self.dep_graph, "perp", vertex, left, vertex, right
                )
                if right_perp is None:
                    right_perp = self.ensure_numeric_stmt(
                        ("perp", vertex.name, left.name, vertex.name, right.name)
                    )
                altitude_perp = find_strict_line_relation_equivalent(
                    self.dep_graph, "perp", vertex, foot, left, right
                )
                if altitude_perp is None:
                    altitude_perp = self.ensure_numeric_stmt(
                        ("perp", vertex.name, foot.name, left.name, right.name)
                    )
                if right_perp is None or altitude_perp is None:
                    continue
                key = (
                    vertex.name,
                    foot.name,
                    min(left.name, right.name, key=_name_key),
                    max(left.name, right.name, key=_name_key),
                )
                if key in seen:
                    continue
                seen.add(key)
                self.add_eq(
                    sp.Eq(
                        self.get_var(_seg_key(vertex, foot)) ** 2,
                        self.get_var(_seg_key(left, foot))
                        * self.get_var(_seg_key(foot, right)),
                    ),
                    rule_name="right_triangle_altitude_geometric_mean",
                    source_predicates=["coll", "perp"],
                    dependency_stmts=[coll_stmt, right_perp, altitude_perp],
                )

    def _add_trig_blockers(
        self, right_triangles: list[tuple[Any, Any, Any, "Statement"]]
    ) -> None:
        right_map = {}
        for v, p, q, perp_stmt in right_triangles:
            right_map[(v.name, p.name, q.name)] = perp_stmt
            right_map[(v.name, q.name, p.name)] = perp_stmt
        for stmt in self.dep_graph.hyper_graph:
            if stmt.predicate.NAME not in {"sinconst", "cosconst", "tanconst"}:
                continue
            if not self.is_relevant_stmt(stmt):
                continue
            x, y, z, _ = stmt.args
            right_at_z = right_map.get((z.name, x.name, y.name))
            right_at_x = right_map.get((x.name, y.name, z.name))
            right_at_y = right_map.get((y.name, x.name, z.name))
            if right_at_y is not None:
                self.add_blocker(
                    "right_triangle_trig",
                    "angle_vertex_is_right_angle",
                    {"trig": stmt.to_str()},
                )
            elif right_at_z is None and right_at_x is None:
                self.add_blocker(
                    "right_triangle_trig",
                    "missing_right_angle_for_trig_triangle",
                    {"trig": stmt.to_str()},
                )

    def _build_trig_candidates(
        self,
        *,
        active_right_triangle_angle_keys: set[tuple[str, str, str]] | None = None,
    ) -> list[tuple[Any, list[Statement]]]:
        relevant_trig: list[Statement] = []
        relevant_angle3_const: list[Statement] = []
        relevant_angle3_eq: list[Statement] = []
        relevant_angle3_supp: list[Statement] = []
        relevant_angle3_affine: list[Statement] = []
        synthetic_angle3_eq: list[
            tuple[tuple[str, str, str], tuple[str, str, str], list[Statement]]
        ] = []
        synthetic_angle3_supp: list[
            tuple[tuple[str, str, str], tuple[str, str, str], list[Statement]]
        ] = []
        angle_relation_candidates: set[tuple[str, str, str]] = set()
        trig_candidates: list[tuple[Any, list[Statement]]] = []
        trig_candidate_keys: set[tuple[Any, ...]] = set()

        def add_trig_candidate(
            pred_name: str,
            x_name: str,
            y_name: str,
            z_name: str,
            value: Any,
            deps: list[Statement],
        ) -> None:
            if _is_degenerate_trig_value(pred_name, value):
                return
            points = self.dep_graph.symbols_graph.names2points((x_name, y_name, z_name))
            if len(points) != 3:
                return
            stmt = _TrigCandidateStatement(pred_name, points[0], points[1], points[2], value)
            key = (
                pred_name,
                stmt.args[0].name,
                stmt.args[1].name,
                stmt.args[2].name,
                *_trig_value_key(value),
            )
            if key in trig_candidate_keys:
                return
            trig_candidate_keys.add(key)
            trig_candidates.append((stmt, list(dict.fromkeys(deps))))

        for st in self.dep_graph.hyper_graph.keys():
            if not self.is_relevant_stmt(st):
                continue
            name = st.predicate.NAME
            if name in {"cosconst", "sinconst", "tanconst"}:
                relevant_trig.append(st)
            elif name == "angle3_const":
                relevant_angle3_const.append(st)
            elif name == "angle3_eq":
                relevant_angle3_eq.append(st)
                a0, b0, c0, d0, e0, f0 = st.args
                angle_relation_candidates.add(
                    tuple(sorted((a0.name, c0.name), key=_name_key)) + (b0.name,)
                )
                angle_relation_candidates.add(
                    tuple(sorted((d0.name, f0.name), key=_name_key)) + (e0.name,)
                )
            elif name == "angle3_supp":
                relevant_angle3_supp.append(st)
                a0, b0, c0, d0, e0, f0 = st.args
                angle_relation_candidates.add(
                    tuple(sorted((a0.name, c0.name), key=_name_key)) + (b0.name,)
                )
                angle_relation_candidates.add(
                    tuple(sorted((d0.name, f0.name), key=_name_key)) + (e0.name,)
                )
            elif name == "angle3_affine":
                relevant_angle3_affine.append(st)
                terms, _const = st.args
                for term in terms:
                    angle_relation_candidates.add(
                        tuple(sorted((term.a.name, term.c.name), key=_name_key))
                        + (term.b.name,)
                    )

        for affine_stmt in relevant_angle3_affine:
            terms, const = affine_stmt.args
            if len(terms) != 2:
                continue
            if sp is not None:
                const_ok_zero = sp.simplify(const) == 0
                const_ok_minus_one = sp.simplify(const + 1) == 0
                const_ok_plus_one = sp.simplify(const - 1) == 0
            else:
                try:
                    const_ok_zero = float(const) == 0.0
                    const_ok_minus_one = float(const) == -1.0
                    const_ok_plus_one = float(const) == 1.0
                except Exception:
                    continue
            t0, t1 = terms
            k0 = _canonical_angle_names(t0.a.name, t0.b.name, t0.c.name)
            k1 = _canonical_angle_names(t1.a.name, t1.b.name, t1.c.name)
            c0 = t0.coeff
            c1 = t1.coeff
            if const_ok_zero and (
                (_affine_coeff_is(c0, 1) and _affine_coeff_is(c1, -1))
                or (_affine_coeff_is(c0, -1) and _affine_coeff_is(c1, 1))
            ):
                synthetic_angle3_eq.append((k0, k1, [affine_stmt]))
            elif (
                (_affine_coeff_is(c0, 1) and _affine_coeff_is(c1, 1) and const_ok_minus_one)
                or (_affine_coeff_is(c0, -1) and _affine_coeff_is(c1, -1) and const_ok_plus_one)
            ):
                synthetic_angle3_supp.append((k0, k1, [affine_stmt]))

        for angle_stmt in relevant_angle3_const:
            x, y, z, angle = angle_stmt.args
            base_key = _canonical_angle_names(x.name, y.name, z.name)
            angle_relation_candidates.add(base_key)
            if (
                active_right_triangle_angle_keys is not None
                and base_key not in active_right_triangle_angle_keys
            ):
                continue
            for pred_name, trig_value in _angle_trig_values(angle):
                add_trig_candidate(pred_name, x.name, y.name, z.name, trig_value, [angle_stmt])

        all_points = list(self.dep_graph.symbols_graph.nodes_of_type(Point))
        for trig_stmt in relevant_trig:
            x, y, z, rv = trig_stmt.args
            if _is_degenerate_trig_value(trig_stmt.predicate.NAME, rv):
                continue
            base_key = _canonical_angle_names(x.name, y.name, z.name)
            angle_relation_candidates.add(base_key)
            add_trig_candidate(trig_stmt.predicate.NAME, x.name, y.name, z.name, rv, [trig_stmt])
            if (
                active_right_triangle_angle_keys is not None
                and base_key not in active_right_triangle_angle_keys
            ):
                continue
            for p in all_points:
                if p.name not in self.ctx.relevant_names or p.name in {x.name, y.name, z.name}:
                    continue
                for side in ("left", "right"):
                    source = x if side == "left" else z
                    same = self.ensure_numeric_stmt(("same_ray", source.name, y.name, p.name))
                    opp = self.ensure_numeric_stmt(("opp_ray", source.name, y.name, p.name))
                    alias_names = (
                        (p.name, y.name, z.name) if side == "left" else (x.name, y.name, p.name)
                    )
                    if same is not None:
                        add_trig_candidate(
                            trig_stmt.predicate.NAME,
                            alias_names[0],
                            alias_names[1],
                            alias_names[2],
                            rv,
                            [trig_stmt, same],
                        )
                    if opp is not None:
                        alias_value = rv if trig_stmt.predicate.NAME not in {"cosconst", "tanconst"} else -rv
                        add_trig_candidate(
                            trig_stmt.predicate.NAME,
                            alias_names[0],
                            alias_names[1],
                            alias_names[2],
                            alias_value,
                            [trig_stmt, opp],
                        )
            for eq_stmt in relevant_angle3_eq:
                a0, b0, c0, d0, e0, f0 = eq_stmt.args
                left_key = _canonical_angle_names(a0.name, b0.name, c0.name)
                right_key = _canonical_angle_names(d0.name, e0.name, f0.name)
                if base_key == left_key:
                    add_trig_candidate(trig_stmt.predicate.NAME, d0.name, e0.name, f0.name, rv, [trig_stmt, eq_stmt])
                elif base_key == right_key:
                    add_trig_candidate(trig_stmt.predicate.NAME, a0.name, b0.name, c0.name, rv, [trig_stmt, eq_stmt])
            for left_key, right_key, rel_deps in synthetic_angle3_eq:
                if base_key == left_key:
                    add_trig_candidate(trig_stmt.predicate.NAME, right_key[0], right_key[1], right_key[2], rv, [trig_stmt] + rel_deps)
                elif base_key == right_key:
                    add_trig_candidate(trig_stmt.predicate.NAME, left_key[0], left_key[1], left_key[2], rv, [trig_stmt] + rel_deps)
            for supp_stmt in relevant_angle3_supp:
                a0, b0, c0, d0, e0, f0 = supp_stmt.args
                left_key = _canonical_angle_names(a0.name, b0.name, c0.name)
                right_key = _canonical_angle_names(d0.name, e0.name, f0.name)
                if base_key == left_key:
                    alias_value = rv if trig_stmt.predicate.NAME not in {"cosconst", "tanconst"} else -rv
                    add_trig_candidate(trig_stmt.predicate.NAME, d0.name, e0.name, f0.name, alias_value, [trig_stmt, supp_stmt])
                elif base_key == right_key:
                    alias_value = rv if trig_stmt.predicate.NAME not in {"cosconst", "tanconst"} else -rv
                    add_trig_candidate(trig_stmt.predicate.NAME, a0.name, b0.name, c0.name, alias_value, [trig_stmt, supp_stmt])
            for left_key, right_key, rel_deps in synthetic_angle3_supp:
                if base_key == left_key:
                    alias_value = rv if trig_stmt.predicate.NAME not in {"cosconst", "tanconst"} else -rv
                    add_trig_candidate(trig_stmt.predicate.NAME, right_key[0], right_key[1], right_key[2], alias_value, [trig_stmt] + rel_deps)
                elif base_key == right_key:
                    alias_value = rv if trig_stmt.predicate.NAME not in {"cosconst", "tanconst"} else -rv
                    add_trig_candidate(trig_stmt.predicate.NAME, left_key[0], left_key[1], left_key[2], alias_value, [trig_stmt] + rel_deps)
            for affine_stmt in relevant_angle3_affine:
                terms, const = affine_stmt.args
                if len(terms) != 2:
                    continue
                try:
                    if sp is not None and sp.simplify(const) != 0:
                        continue
                    if sp is None and float(const) != 0.0:
                        continue
                except Exception:
                    continue
                t0, t1 = terms
                k0 = _canonical_angle_names(t0.a.name, t0.b.name, t0.c.name)
                k1 = _canonical_angle_names(t1.a.name, t1.b.name, t1.c.name)
                if not (
                    (_affine_coeff_is(t0.coeff, 1) and _affine_coeff_is(t1.coeff, -1))
                    or (_affine_coeff_is(t0.coeff, -1) and _affine_coeff_is(t1.coeff, 1))
                ):
                    continue
                if base_key == k0:
                    add_trig_candidate(trig_stmt.predicate.NAME, t1.a.name, t1.b.name, t1.c.name, rv, [trig_stmt, affine_stmt])
                elif base_key == k1:
                    add_trig_candidate(trig_stmt.predicate.NAME, t0.a.name, t0.b.name, t0.c.name, rv, [trig_stmt, affine_stmt])
            for cand in sorted(angle_relation_candidates):
                if cand == base_key:
                    continue
                eq_stmt = Statement.from_tokens(
                    (
                        "angle3_eq",
                        base_key[0],
                        base_key[1],
                        base_key[2],
                        cand[0],
                        cand[1],
                        cand[2],
                    ),
                    self.dep_graph,
                )
                if eq_stmt is not None:
                    ok, rel_deps = self._check_angle_relation_without_materialize(eq_stmt)
                    if ok:
                        add_trig_candidate(
                            trig_stmt.predicate.NAME,
                            cand[0],
                            cand[1],
                            cand[2],
                            rv,
                            [trig_stmt] + rel_deps,
                        )
                        continue
                supp_stmt = Statement.from_tokens(
                    (
                        "angle3_supp",
                        base_key[0],
                        base_key[1],
                        base_key[2],
                        cand[0],
                        cand[1],
                        cand[2],
                    ),
                    self.dep_graph,
                )
                if supp_stmt is None:
                    continue
                ok, rel_deps = self._check_angle_relation_without_materialize(supp_stmt)
                if ok:
                    alias_value = rv if trig_stmt.predicate.NAME not in {"cosconst", "tanconst"} else -rv
                    add_trig_candidate(
                        trig_stmt.predicate.NAME,
                        cand[0],
                        cand[1],
                        cand[2],
                        alias_value,
                        [trig_stmt] + rel_deps,
                    )

        return trig_candidates

    def extract(self) -> ExtractedLengthBundle:
        if sp is None:
            self.bundle.debug["unsupported_reason"] = "sympy_not_available"
            return self.bundle
        self._build_segment_union_find()
        self._trace_stage("length_extract_start")
        alias_started = perf_counter()
        shared_vertex_perp_alias_inserted = (
            materialize_shared_vertex_perp_aliases(
                self.dep_graph,
                require_visible_legs=True,
            )
            if self.ctx.allow_graph_writes
            else 0
        )
        self.stage_times["extract_shared_vertex_perp_alias_time"] += (
            perf_counter() - alias_started
        )
        self._trace_stage(
            "length_extract_after_shared_vertex_perp_alias",
            elapsed_time_s=self.stage_times["extract_shared_vertex_perp_alias_time"],
            inserted_count=shared_vertex_perp_alias_inserted,
        )
        started = perf_counter()
        self._add_length_system_equations()
        self.stage_times["extract_construction_trace_time"] += perf_counter() - started
        self._trace_stage(
            "length_extract_after_length_system",
            elapsed_time_s=perf_counter() - started,
        )

        coll_triples: list[tuple[Any, Any, Any, "Statement"]] = []
        para_stmts: list["Statement"] = []
        angle_bisector_stmts: list["Statement"] = []
        midp_stmts: list["Statement"] = []
        shape_stmts: list["Statement"] = []
        circle_stmts: list["Statement"] = []
        cong_stmts: list["Statement"] = []
        scan_started = perf_counter()
        for stmt in self.dep_graph.hyper_graph:
            rule_name = stmt.predicate.NAME
            self._mark_visited(rule_name)
            if not self.is_relevant_stmt(stmt):
                self._mark_relevance_rejected(rule_name)
                continue
            name = rule_name
            args = stmt.args
            if name == "lconst":
                t0 = perf_counter()
                p, q, v = args
                self.add_eq(
                    sp.Eq(self.get_var(_seg_key(p, q)), _length_expr(v)),
                    rule_name="lconst",
                    source_predicates=["lconst"],
                    dependency_stmts=[stmt],
                )
                self.stage_times["extract_lconst_time"] += perf_counter() - t0
            elif name == "sconst":
                t0 = perf_counter()
                shape = args[0]
                pts = tuple(args[1:-1])
                value = args[-1]
                self.add_eq(
                    sp.Eq(area_symbol(shape, *pts), _length_expr(value)),
                    rule_name="sconst",
                    source_predicates=["sconst"],
                    dependency_stmts=[stmt],
                )
                self.stage_times["extract_lconst_time"] += perf_counter() - t0
            elif name == "l2const":
                t0 = perf_counter()
                p, q, v = args
                self.add_eq(
                    sp.Eq(self.get_var(_seg_key(p, q)) ** 2, _length_expr(v)),
                    rule_name="l2const",
                    source_predicates=["l2const"],
                    dependency_stmts=[stmt],
                )
                self.stage_times["extract_lconst_time"] += perf_counter() - t0
            elif name == "cong" and len(args) >= 4:
                t0 = perf_counter()
                cong_stmts.append(stmt)
                p0, p1, p2, p3 = args[:4]
                self.add_eq(
                    sp.Eq(self.get_var(_seg_key(p0, p1)), self.get_var(_seg_key(p2, p3))),
                    rule_name="cong",
                    source_predicates=["cong"],
                    dependency_stmts=[stmt],
                )
                self.stage_times["extract_cong_time"] += perf_counter() - t0
            elif name == "length_affine":
                terms, const = args
                expr = build_length_affine_expr(terms, const)
                self.add_eq(
                    sp.Eq(expr, 0),
                    rule_name="length_affine",
                    source_predicates=["length_affine"],
                    dependency_stmts=[stmt],
                )
            elif name == "rconst":
                t0 = perf_counter()
                p0, p1, p2, p3, ratio = args
                k = sp.Rational(ratio.numerator, ratio.denominator)
                self.add_eq(
                    sp.Eq(self.get_var(_seg_key(p0, p1)), k * self.get_var(_seg_key(p2, p3))),
                    rule_name="rconst",
                    source_predicates=["rconst"],
                    dependency_stmts=[stmt],
                )
                self.stage_times["extract_rconst_time"] += perf_counter() - t0
            elif name == "r2const":
                t0 = perf_counter()
                p0, p1, p2, p3, ratio = args
                k = sp.Rational(ratio.numerator, ratio.denominator)
                self.add_eq(
                    sp.Eq(
                        self.get_var(_seg_key(p0, p1)) ** 2,
                        k * self.get_var(_seg_key(p2, p3)) ** 2,
                    ),
                    rule_name="r2const",
                    source_predicates=["r2const"],
                    dependency_stmts=[stmt],
                )
                self.stage_times["extract_rconst_time"] += perf_counter() - t0
            elif name == "eqratio" and len(args) >= 8:
                t0 = perf_counter()
                a0, a1, b0, b1, c0, c1, d0, d1 = args[:8]
                self.add_eq(
                    sp.Eq(
                        self.get_var(_seg_key(a0, a1)) * self.get_var(_seg_key(d0, d1)),
                        self.get_var(_seg_key(b0, b1)) * self.get_var(_seg_key(c0, c1)),
                    ),
                    rule_name="eqratio",
                    source_predicates=["eqratio"],
                    dependency_stmts=[stmt],
                )
                self.stage_times["extract_eqratio_time"] += perf_counter() - t0
            elif name == "midp":
                t0 = perf_counter()
                m, p, q = args
                midp_stmts.append(stmt)
                self.add_eq(
                    sp.Eq(self.get_var(_seg_key(p, m)), self.get_var(_seg_key(m, q))),
                    rule_name="midp",
                    source_predicates=["midp"],
                    dependency_stmts=[stmt],
                )
                self.add_eq(
                    sp.Eq(
                        self.get_var(_seg_key(p, q)),
                        self.get_var(_seg_key(p, m)) + self.get_var(_seg_key(m, q)),
                    ),
                    rule_name="midp",
                    source_predicates=["midp"],
                    dependency_stmts=[stmt],
                )
                self.stage_times["extract_midp_time"] += perf_counter() - t0
            elif name == "coll" and len(args) == 3:
                t0 = perf_counter()
                coll_triples.append((args[0], args[1], args[2], stmt))
                self.stage_times["extract_coll_time"] += perf_counter() - t0
            elif name == "para" and len(args) >= 4:
                para_stmts.append(stmt)
            elif name == "angle_bisector" and len(args) >= 4:
                angle_bisector_stmts.append(stmt)
            elif name == "shape":
                shape_stmts.append(stmt)
            elif name == "cosconst":
                p, q, r, value = args
                specialized = self._cosconst_degenerate_eqs(p, q, r, value, stmt)
                if specialized:
                    for eq, special_rule, special_preds, deps in specialized:
                        self.add_eq(
                            eq,
                            rule_name=special_rule,
                            source_predicates=special_preds,
                            dependency_stmts=deps,
                        )
                else:
                    k = _trig_value_expr(value)
                    self.add_eq(
                        sp.Eq(
                            self.get_var(_seg_key(p, r)) ** 2,
                            self.get_var(_seg_key(p, q)) ** 2
                            + self.get_var(_seg_key(q, r)) ** 2
                            - 2
                            * self.get_var(_seg_key(p, q))
                            * self.get_var(_seg_key(q, r))
                            * k,
                        ),
                        rule_name="cosine_law",
                        source_predicates=["cosconst"],
                        dependency_stmts=[stmt],
                    )
            elif name == "circle" and len(args) >= 3:
                t0 = perf_counter()
                circle_stmts.append(stmt)
                o = args[0]
                p0 = args[1]
                for p1 in args[2:]:
                    if self.is_relevant_points(o, p0, p1):
                        self.add_eq(
                            sp.Eq(self.get_var(_seg_key(o, p0)), self.get_var(_seg_key(o, p1))),
                            rule_name="circle_radius",
                            source_predicates=["circle"],
                            dependency_stmts=[stmt],
                        )
                self.stage_times["extract_circle_time"] += perf_counter() - t0
            elif name in {"simtri", "simtrir"} and len(args) >= 6:
                t0 = perf_counter()
                a0, b0, c0, d0, e0, f0 = args[:6]
                self.add_eq(
                    sp.Eq(
                        self.get_var(_seg_key(a0, b0)) * self.get_var(_seg_key(e0, f0)),
                        self.get_var(_seg_key(b0, c0)) * self.get_var(_seg_key(d0, e0)),
                    ),
                    rule_name=name,
                    source_predicates=[name],
                    dependency_stmts=[stmt],
                )
                self.add_eq(
                    sp.Eq(
                        self.get_var(_seg_key(b0, c0)) * self.get_var(_seg_key(f0, d0)),
                        self.get_var(_seg_key(c0, a0)) * self.get_var(_seg_key(e0, f0)),
                    ),
                    rule_name=name,
                    source_predicates=[name],
                    dependency_stmts=[stmt],
                )
                self.stage_times["extract_simtri_time"] += perf_counter() - t0
            elif name in {"contri", "contrir"} and len(args) >= 6:
                t0 = perf_counter()
                a0, b0, c0, d0, e0, f0 = args[:6]
                for left, right in (
                    ((a0, b0), (d0, e0)),
                    ((b0, c0), (e0, f0)),
                    ((c0, a0), (f0, d0)),
                ):
                    self.add_eq(
                        sp.Eq(self.get_var(_seg_key(*left)), self.get_var(_seg_key(*right))),
                        rule_name=name,
                        source_predicates=[name],
                        dependency_stmts=[stmt],
                    )
                self.stage_times[
                    "extract_contrir_time" if name == "contrir" else "extract_contri_time"
                ] += perf_counter() - t0
        self.stage_times["extract_scan_hyper_graph_time"] += perf_counter() - scan_started
        self._trace_stage(
            "length_extract_after_scan_hyper_graph",
            elapsed_time_s=self.stage_times["extract_scan_hyper_graph_time"],
            visited_statement_count=self.visited_statement_count,
        )

        collinear_groups: list[tuple[set[str], "Statement"]] = [
            ({p.name, m.name, q.name}, coll_stmt) for p, m, q, coll_stmt in coll_triples
        ]

        def line_group(a: Any, b: Any) -> tuple[set[str], "Statement"] | None:
            names = {a.name, b.name}
            for group, dep in collinear_groups:
                if names <= group:
                    return group, dep
            return None

        def known_collinear(a: Any, b: Any, c: Any) -> "Statement | None":
            names = {a.name, b.name, c.name}
            for group, dep in collinear_groups:
                if names <= group:
                    return dep
            return None

        midpoint_candidates_by_side: dict[
            frozenset[str], list[tuple[Any, tuple["Statement", ...]]]
        ] = defaultdict(list)
        midpoint_candidate_seen: set[tuple[frozenset[str], str]] = set()

        def add_midpoint_candidate(
            m: Any, p: Any, q: Any, deps: tuple["Statement", ...]
        ) -> None:
            side_key = frozenset((p.name, q.name))
            dedup_key = (side_key, m.name)
            if dedup_key in midpoint_candidate_seen:
                return
            midpoint_candidate_seen.add(dedup_key)
            midpoint_candidates_by_side[side_key].append((m, deps))

        for midp_stmt in midp_stmts:
            m, p, q = midp_stmt.args
            add_midpoint_candidate(m, p, q, (midp_stmt,))

        for p, m, q, coll_stmt in coll_triples:
            if _collinear_between(p, m, q):
                left_end, mid, right_end = p, m, q
            elif _collinear_between(m, p, q):
                left_end, mid, right_end = m, p, q
            elif _collinear_between(p, q, m):
                left_end, mid, right_end = p, q, m
            else:
                continue
            left_seg = frozenset((left_end.name, mid.name))
            right_seg = frozenset((mid.name, right_end.name))
            for cong_stmt in cong_stmts:
                a0, a1, b0, b1 = cong_stmt.args[:4]
                cong_left = frozenset((a0.name, a1.name))
                cong_right = frozenset((b0.name, b1.name))
                if {left_seg, right_seg} == {cong_left, cong_right}:
                    add_midpoint_candidate(mid, left_end, right_end, (coll_stmt, cong_stmt))
                    break

        coll_started = perf_counter()
        for p, m, q, coll_stmt in coll_triples:
            try:
                if _collinear_between(p, m, q):
                    self.add_eq(
                        sp.Eq(
                            self.get_var(_seg_key(p, q)),
                            self.get_var(_seg_key(p, m)) + self.get_var(_seg_key(m, q)),
                        ),
                        rule_name="coll_between_numeric",
                        source_predicates=["coll"],
                        dependency_stmts=[coll_stmt],
                    )
                elif _collinear_between(m, p, q):
                    self.add_eq(
                        sp.Eq(
                            self.get_var(_seg_key(m, q)),
                            self.get_var(_seg_key(m, p)) + self.get_var(_seg_key(p, q)),
                        ),
                        rule_name="coll_between_numeric",
                        source_predicates=["coll"],
                        dependency_stmts=[coll_stmt],
                    )
                elif _collinear_between(p, q, m):
                    self.add_eq(
                        sp.Eq(
                            self.get_var(_seg_key(p, m)),
                            self.get_var(_seg_key(p, q)) + self.get_var(_seg_key(q, m)),
                        ),
                        rule_name="coll_between_numeric",
                        source_predicates=["coll"],
                        dependency_stmts=[coll_stmt],
                    )
            except Exception:
                continue
        self.stage_times["extract_coll_time"] += perf_counter() - coll_started
        self._trace_stage(
            "length_extract_after_coll_expansion",
            elapsed_time_s=self.stage_times["extract_coll_time"],
            coll_triple_count=len(coll_triples),
        )

        self._add_right_triangle_altitude_equations(coll_triples)

        for circle_stmt in circle_stmts:
            o = circle_stmt.args[0]
            members = list(circle_stmt.args[1:])
            for i, a in enumerate(members):
                for c in members[i + 1 :]:
                    for p, m, q, coll_stmt in coll_triples:
                        if {p.name, q.name} != {a.name, c.name}:
                            continue
                        if m.name in {o.name, a.name, c.name}:
                            continue
                        perp_stmt = self.ensure_numeric_stmt(
                            ("perp", o.name, m.name, a.name, c.name)
                        )
                        if perp_stmt is None:
                            perp_stmt = self.ensure_numeric_stmt(
                                ("perp", o.name, m.name, c.name, a.name)
                            )
                        if perp_stmt is None:
                            perp_stmt = find_strict_line_relation_equivalent(
                                self.dep_graph, "perp", o, m, a, c
                            )
                        if perp_stmt is None:
                            self.add_blocker(
                                "perpendicular_radius_bisects_chord",
                                "missing_perpendicular_radius_to_chord",
                                {"circle": circle_stmt.to_str(), "coll": coll_stmt.to_str()},
                            )
                            continue
                        deps = [circle_stmt, coll_stmt, perp_stmt]
                        self.add_eq(
                            sp.Eq(
                                self.get_var(_seg_key(a, m)),
                                self.get_var(_seg_key(m, c)),
                            ),
                            rule_name="perpendicular_radius_bisects_chord",
                            source_predicates=["circle", "coll", "perp"],
                            dependency_stmts=deps,
                        )
                        self.add_eq(
                            sp.Eq(
                                self.get_var(_seg_key(a, c)),
                                self.get_var(_seg_key(a, m))
                                + self.get_var(_seg_key(m, c)),
                            ),
                            rule_name="perpendicular_radius_bisects_chord",
                            source_predicates=["circle", "coll", "perp"],
                            dependency_stmts=deps,
                        )
        self._trace_stage(
            "length_extract_after_circle_para_shape",
            circle_stmt_count=len(circle_stmts),
            para_stmt_count=len(para_stmts),
            angle_bisector_stmt_count=len(angle_bisector_stmts),
            midp_stmt_count=len(midp_stmts),
            shape_stmt_count=len(shape_stmts),
        )

        for stmt in angle_bisector_stmts:
            x, a, b, c = stmt.args
            side_dep = known_collinear(a, x, c)
            if side_dep is None:
                self.add_blocker(
                    "angle_bisector_length",
                    "bisector_point_not_on_opposite_side",
                    {"angle_bisector": stmt.to_str()},
                )
                continue
            self.add_eq(
                sp.Eq(
                    self.get_var(_seg_key(a, x)) * self.get_var(_seg_key(b, c)),
                    self.get_var(_seg_key(x, c)) * self.get_var(_seg_key(a, b)),
                ),
                rule_name="angle_bisector_theorem",
                source_predicates=["angle_bisector", "coll"],
                dependency_stmts=[stmt, side_dep],
            )

        for para_stmt in para_stmts:
            p, q, r, s = para_stmt.args[:4]
            left_group = line_group(p, q) or ({p.name, q.name}, para_stmt)
            right_group = line_group(r, s) or ({r.name, s.name}, para_stmt)
            if left_group[0] & right_group[0]:
                self.add_blocker(
                    "parallel_transversal_similarity",
                    "parallel_lines_not_distinct",
                    {"para": para_stmt.to_str()},
                )
                continue
            left_points = [
                self.dep_graph.symbols_graph.name2node[name]
                for name in sorted(left_group[0], key=_name_key)
                if name in self.dep_graph.symbols_graph.name2node
            ]
            right_points = [
                self.dep_graph.symbols_graph.name2node[name]
                for name in sorted(right_group[0], key=_name_key)
                if name in self.dep_graph.symbols_graph.name2node
            ]
            bridges: list[tuple[Any, Any, Any, "Statement"]] = []
            for u in left_points:
                for v in right_points:
                    if u.name == v.name:
                        continue
                    for group, dep in collinear_groups:
                        if {u.name, v.name} <= group:
                            for center_name in group - {u.name, v.name}:
                                if center_name in left_group[0] or center_name in right_group[0]:
                                    continue
                                center = self.dep_graph.symbols_graph.name2node.get(center_name)
                                if center is not None:
                                    bridges.append((center, u, v, dep))
            for i, (center, u, v, dep_uv) in enumerate(bridges):
                for center2, w, z, dep_wz in bridges[i + 1 :]:
                    if center2.name != center.name or u.name == w.name or v.name == z.name:
                        continue
                    self.add_eq(
                        sp.Eq(
                            self.get_var(_seg_key(u, w)) * self.get_var(_seg_key(center, v)),
                            self.get_var(_seg_key(v, z)) * self.get_var(_seg_key(center, u)),
                        ),
                        rule_name="parallel_transversal_similarity",
                        source_predicates=["para", "coll"],
                        dependency_stmts=[para_stmt, dep_uv, dep_wz],
                    )
                    self.add_eq(
                        sp.Eq(
                            self.get_var(_seg_key(u, w)) * self.get_var(_seg_key(center, z)),
                            self.get_var(_seg_key(v, z)) * self.get_var(_seg_key(center, w)),
                        ),
                        rule_name="parallel_transversal_similarity",
                        source_predicates=["para", "coll"],
                        dependency_stmts=[para_stmt, dep_uv, dep_wz],
                    )

        for shape_stmt in shape_stmts:
            if (
                not shape_stmt.args
                or shape_stmt.args[0] != "trapezoid"
                or len(shape_stmt.args) != 5
            ):
                continue
            _, a, b, c, d = shape_stmt.args
            for base1, base2, leg1, leg2 in (
                ((a, b), (c, d), (a, d), (b, c)),
                ((b, c), (d, a), (a, b), (c, d)),
            ):
                mids1 = midpoint_candidates_by_side.get(
                    frozenset((leg1[0].name, leg1[1].name)), []
                )
                mids2 = midpoint_candidates_by_side.get(
                    frozenset((leg2[0].name, leg2[1].name)), []
                )
                for m, deps_m in mids1:
                    for n, deps_n in mids2:
                        self.add_eq(
                            sp.Eq(
                                2 * self.get_var(_seg_key(m, n)),
                                self.get_var(_seg_key(*base1))
                                + self.get_var(_seg_key(*base2)),
                            ),
                            rule_name="trapezoid_midline",
                            source_predicates=["shape", "midp"],
                            dependency_stmts=list(dict.fromkeys((shape_stmt, *deps_m, *deps_n))),
                        )

        midpoint_by_side = midpoint_candidates_by_side
        goal_pair: frozenset[str] | None = None
        if self.ctx.goal.predicate.NAME in {"lcompute", "lconst", "l2const"}:
            goal_pair = frozenset((self.ctx.goal.args[0].name, self.ctx.goal.args[1].name))
        candidate_names = sorted(
            {
                name
                for group, _dep in collinear_groups
                for name in group
                if name in self.dep_graph.symbols_graph.name2node
            },
            key=_name_key,
        )
        for ai, a_name in enumerate(candidate_names):
            for bi in range(ai + 1, len(candidate_names)):
                b_name = candidate_names[bi]
                for c_name in candidate_names[bi + 1 :]:
                    a = self.dep_graph.symbols_graph.name2node[a_name]
                    b = self.dep_graph.symbols_graph.name2node[b_name]
                    c = self.dep_graph.symbols_graph.name2node[c_name]
                    x_items = midpoint_by_side.get(frozenset((b_name, c_name)), [])
                    y_items = midpoint_by_side.get(frozenset((c_name, a_name)), [])
                    z_items = midpoint_by_side.get(frozenset((a_name, b_name)), [])
                    if not (x_items and y_items and z_items):
                        continue
                    for x, x_deps in x_items:
                        for y, y_deps in y_items:
                            for z, z_deps in z_items:
                                centers = [
                                    self.dep_graph.symbols_graph.name2node[name]
                                    for name in candidate_names
                                    if name not in {a_name, b_name, c_name, x.name, y.name, z.name}
                                    and known_collinear(a, x, self.dep_graph.symbols_graph.name2node[name])
                                    and known_collinear(b, y, self.dep_graph.symbols_graph.name2node[name])
                                    and known_collinear(c, z, self.dep_graph.symbols_graph.name2node[name])
                                ]
                                for center in centers:
                                    deps = [
                                        dep
                                        for dep in (
                                            *x_deps,
                                            *y_deps,
                                            *z_deps,
                                            known_collinear(a, x, center),
                                            known_collinear(b, y, center),
                                            known_collinear(c, z, center),
                                        )
                                        if dep is not None
                                    ]
                                    for vertex, foot in ((a, x), (b, y), (c, z)):
                                        median_pairs = {
                                            frozenset((vertex.name, center.name)),
                                            frozenset((center.name, foot.name)),
                                            frozenset((vertex.name, foot.name)),
                                        }
                                        if goal_pair is not None and goal_pair not in median_pairs:
                                            continue
                                        self.add_eq(
                                            sp.Eq(
                                                self.get_var(_seg_key(vertex, center)),
                                                2 * self.get_var(_seg_key(center, foot)),
                                            ),
                                            rule_name="centroid_median_ratio",
                                            source_predicates=["midp", "coll"],
                                            dependency_stmts=deps,
                                        )
                                        self.add_eq(
                                            sp.Eq(
                                                3 * self.get_var(_seg_key(vertex, center)),
                                                2 * self.get_var(_seg_key(vertex, foot)),
                                            ),
                                            rule_name="centroid_median_ratio",
                                            source_predicates=["midp", "coll"],
                                            dependency_stmts=deps,
                                        )

        perp_started = perf_counter()
        right_triangles = self._right_triangle_perps()
        for v, p, q, perp_stmt in right_triangles:
            self.add_eq(
                sp.Eq(
                    self.get_var(_seg_key(p, q)) ** 2,
                    self.get_var(_seg_key(v, p)) ** 2 + self.get_var(_seg_key(v, q)) ** 2,
                ),
                rule_name="pythagorean",
                source_predicates=["perp"],
                dependency_stmts=[perp_stmt],
            )
        self.stage_times["extract_perp_pythagorean_time"] += perf_counter() - perp_started
        self._trace_stage(
            "length_extract_after_pythagorean",
            elapsed_time_s=self.stage_times["extract_perp_pythagorean_time"],
            right_triangle_count=len(right_triangles),
        )

        trig_started = perf_counter()
        self._add_trig_blockers(right_triangles)
        right_vertex_map: dict[tuple[str, str, str], "Statement"] = {}
        active_right_triangle_angle_keys: set[tuple[str, str, str]] = set()
        for v, p, q, perp_stmt in right_triangles:
            right_vertex_map[(v.name, p.name, q.name)] = perp_stmt
            right_vertex_map[(v.name, q.name, p.name)] = perp_stmt
            active_right_triangle_angle_keys.add(_canonical_angle_names(v.name, p.name, q.name))
            active_right_triangle_angle_keys.add(_canonical_angle_names(v.name, q.name, p.name))
        trig_candidates = self._build_trig_candidates(
            active_right_triangle_angle_keys=active_right_triangle_angle_keys
        )
        for trig_stmt, trig_deps in trig_candidates:
            x, y, z, rv = trig_stmt.args
            rv_sp = _trig_value_expr(rv)
            right_at_z = right_vertex_map.get((z.name, x.name, y.name))
            right_at_x = right_vertex_map.get((x.name, y.name, z.name))
            right_at_y = right_vertex_map.get((y.name, x.name, z.name))
            if right_at_y is not None:
                self.add_blocker(
                    "right_triangle_trig",
                    "angle_vertex_is_right_angle",
                    {"trig": trig_stmt.to_str()},
                )
                continue
            if right_at_z is None and right_at_x is None:
                self.add_blocker(
                    "right_triangle_trig",
                    "missing_right_angle_for_trig_triangle",
                    {"trig": trig_stmt.to_str()},
                )
                continue
            deps = trig_deps + [right_at_z or right_at_x]
            tname = trig_stmt.predicate.NAME
            if right_at_z is not None:
                if tname == "cosconst":
                    self.add_eq(
                        sp.Eq(self.get_var(_seg_key(y, z)), rv_sp * self.get_var(_seg_key(y, x))),
                        rule_name="right_triangle_trig",
                        source_predicates=["cosconst", "perp"],
                        dependency_stmts=deps,
                    )
                elif tname == "sinconst":
                    self.add_eq(
                        sp.Eq(self.get_var(_seg_key(x, z)), rv_sp * self.get_var(_seg_key(y, x))),
                        rule_name="right_triangle_trig",
                        source_predicates=["sinconst", "perp"],
                        dependency_stmts=deps,
                    )
                elif tname == "tanconst":
                    self.add_eq(
                        sp.Eq(self.get_var(_seg_key(x, z)), rv_sp * self.get_var(_seg_key(y, z))),
                        rule_name="right_triangle_trig",
                        source_predicates=["tanconst", "perp"],
                        dependency_stmts=deps,
                    )
            elif right_at_x is not None:
                if tname == "cosconst":
                    self.add_eq(
                        sp.Eq(self.get_var(_seg_key(y, x)), rv_sp * self.get_var(_seg_key(y, z))),
                        rule_name="right_triangle_trig",
                        source_predicates=["cosconst", "perp"],
                        dependency_stmts=deps,
                    )
                elif tname == "sinconst":
                    self.add_eq(
                        sp.Eq(self.get_var(_seg_key(x, z)), rv_sp * self.get_var(_seg_key(y, z))),
                        rule_name="right_triangle_trig",
                        source_predicates=["sinconst", "perp"],
                        dependency_stmts=deps,
                    )
                elif tname == "tanconst":
                    self.add_eq(
                        sp.Eq(self.get_var(_seg_key(x, z)), rv_sp * self.get_var(_seg_key(y, x))),
                        rule_name="right_triangle_trig",
                        source_predicates=["tanconst", "perp"],
                        dependency_stmts=deps,
                    )
        self.stage_times["extract_right_triangle_trig_time"] += perf_counter() - trig_started
        self._trace_stage(
            "length_extract_after_right_triangle_trig",
            elapsed_time_s=self.stage_times["extract_right_triangle_trig_time"],
        )

        formula_started = perf_counter()
        self._trace_stage("length_extract_goal_formula_emissions_start")
        self._add_goal_formula_emissions()
        self.stage_times["extract_goal_formula_time"] += perf_counter() - formula_started
        self._trace_stage(
            "length_extract_goal_formula_emissions_end",
            elapsed_time_s=self.stage_times["extract_goal_formula_time"],
        )
        self._add_pending_formula_hints()

        goal_formula_debug = self.bundle.debug.get("goal_formula_emissions", [])
        pending_formula_debug = self.bundle.debug.get("pending_formula_hints", [])
        self.bundle.debug = {
            "extracted_equations": [str(eq) for eq in self.bundle.equations],
            "extracted_equation_details": self.bundle.equation_metadata,
            "nonlinear_equations": [str(eq) for eq in self.bundle.nonlinear_equations],
            "blockers": self.bundle.blockers,
            "goal_formula_emissions": goal_formula_debug,
            "pending_formula_hints": pending_formula_debug,
            "extract_scan_hyper_graph_time": self.stage_times["extract_scan_hyper_graph_time"],
            "extract_lconst_time": self.stage_times["extract_lconst_time"],
            "extract_cong_time": self.stage_times["extract_cong_time"],
            "extract_rconst_time": self.stage_times["extract_rconst_time"],
            "extract_eqratio_time": self.stage_times["extract_eqratio_time"],
            "extract_midp_time": self.stage_times["extract_midp_time"],
            "extract_coll_time": self.stage_times["extract_coll_time"],
            "extract_circle_time": self.stage_times["extract_circle_time"],
            "extract_simtri_time": self.stage_times["extract_simtri_time"],
            "extract_contri_time": self.stage_times["extract_contri_time"],
            "extract_contrir_time": self.stage_times["extract_contrir_time"],
            "extract_perp_pythagorean_time": self.stage_times["extract_perp_pythagorean_time"],
            "extract_right_triangle_trig_time": self.stage_times["extract_right_triangle_trig_time"],
            "extract_goal_formula_time": self.stage_times["extract_goal_formula_time"],
            "extract_shared_vertex_perp_alias_time": self.stage_times[
                "extract_shared_vertex_perp_alias_time"
            ],
            "shared_vertex_perp_alias_inserted_count": shared_vertex_perp_alias_inserted,
            "extract_construction_trace_time": self.stage_times["extract_construction_trace_time"],
            "extract_dedup_time": self.stage_times["extract_dedup_time"],
            "visited_statement_count": self.visited_statement_count,
            "candidate_generated_count": self.candidate_generated_count,
            "candidate_accepted_count": self.candidate_accepted_count,
            "candidate_duplicate_count": self.candidate_duplicate_count,
            "candidate_rejected_by_relevance_count": self.candidate_rejected_by_relevance_count,
            "visited_statement_count_by_rule": dict(self.visited_statement_count_by_rule),
            "candidate_generated_count_by_rule": dict(self.candidate_generated_count_by_rule),
            "candidate_accepted_count_by_rule": dict(self.candidate_accepted_count_by_rule),
            "candidate_duplicate_count_by_rule": dict(self.candidate_duplicate_count_by_rule),
            "candidate_rejected_by_relevance_count_by_rule": dict(
                self.candidate_rejected_by_relevance_count_by_rule
            ),
            "skipped_true_equation_count": self.bundle.skipped_true_equation_count,
            "merged_duplicate_equation_count": self.bundle.merged_duplicate_equation_count,
            "skipped_true_examples": list(self.bundle.skipped_true_examples),
            "merged_duplicate_examples": list(self.bundle.merged_duplicate_examples),
            "trig_candidates": [
                {"statement": stmt.to_str(), "dependencies": [dep.to_str() for dep in deps]}
                for stmt, deps in trig_candidates
            ],
        }
        self._trace_stage(
            "length_extract_end",
            extract_scan_hyper_graph_time=self.stage_times["extract_scan_hyper_graph_time"],
            extract_coll_time=self.stage_times["extract_coll_time"],
            extract_circle_time=self.stage_times["extract_circle_time"],
            extract_simtri_time=self.stage_times["extract_simtri_time"],
            extract_contri_time=self.stage_times["extract_contri_time"],
            extract_contrir_time=self.stage_times["extract_contrir_time"],
            extract_perp_pythagorean_time=self.stage_times["extract_perp_pythagorean_time"],
            extract_right_triangle_trig_time=self.stage_times["extract_right_triangle_trig_time"],
            extract_goal_formula_time=self.stage_times["extract_goal_formula_time"],
            extract_dedup_time=self.stage_times["extract_dedup_time"],
        )
        return self.bundle


def _all_dependencies(bundle: ExtractedLengthBundle) -> list["Statement"]:
    out: list["Statement"] = []
    seen = set()
    for deps in bundle.equation_dependency_lists:
        for stmt in deps:
            if stmt in seen:
                continue
            seen.add(stmt)
            out.append(stmt)
    return out


def _support_metadata_from_keys(
    length_system: Any,
    support_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key in support_keys:
        record = length_system.equations_by_key.get(key)
        if record is None:
            continue
        out.append(
            {
                "equation_key": key,
                "equation": str(record.eq),
                "rule_name": record.source_rule,
                "source_predicates": list(record.source_predicates),
                "dependencies": [stmt.to_str() for stmt in record.dependencies],
            }
        )
    return out


def _primary_support_metadata(support_metadata: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not support_metadata:
        return None
    priority = {
        "right_triangle_trig": 0,
        "pythagorean": 1,
        "hypotenuse_midpoint": 2,
        "circle_radius": 3,
        "midp": 4,
        "coll_between": 5,
        "coll_between_numeric": 5,
        "length_affine": 6,
        "lconst": 7,
        "cong": 8,
        "rconst": 9,
    }
    return min(
        support_metadata,
        key=lambda row: (
            priority.get(str(row.get("rule_name")), 100),
            len(row.get("dependencies", [])),
            str(row.get("equation", "")),
        ),
    )


def _relation_holds_from_solutions(expr: Any, equations: list[Any], symbols: list[Any]) -> bool:
    if sp is None:
        return False
    try:
        reduced = sp.simplify(expr)
        if reduced == 0:
            return True
        sols = sp.solve(equations, symbols, dict=True)
    except Exception:
        return False
    if not sols:
        return False
    for sol in sols:
        value = sp.simplify(expr.subs(sol))
        if value != 0:
            return False
    return True


def _is_positive_real_value(value: Any) -> bool:
    if sp is None:
        return False
    try:
        simplified = sp.simplify(sp.nsimplify(value))
    except Exception:
        try:
            simplified = sp.simplify(value)
        except Exception:
            return False
    if simplified.is_real is False:
        return False
    if simplified.is_positive is True:
        return True
    try:
        return float(simplified.evalf()) > 0
    except Exception:
        return False


def _pick_unique_positive_real_value(candidates: list[Any]) -> Any | None:
    if sp is None:
        return None
    unique: list[Any] = []
    for value in candidates:
        try:
            simplified = sp.simplify(sp.nsimplify(value))
        except Exception:
            simplified = sp.simplify(value)
        if getattr(simplified, "free_symbols", set()):
            continue
        if not _is_positive_real_value(simplified):
            continue
        if any(sp.simplify(simplified - seen) == 0 for seen in unique):
            continue
        unique.append(simplified)
    if len(unique) != 1:
        return None
    return unique[0]


def _collect_target_symbol_residual_candidates(
    target_symbol: Any,
    equations: list[Any],
    known_values: dict[Any, Any],
    *,
    allow_global_solve: bool = False,
) -> list[Any]:
    if sp is None:
        return []
    substituted: list[Any] = []
    univariate_rows: list[Any] = []
    for eq in equations:
        if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
            continue
        try:
            lhs = sp.simplify(eq.lhs.subs(known_values))
            rhs = sp.simplify(eq.rhs.subs(known_values))
            delta = sp.simplify(lhs - rhs)
        except Exception:
            continue
        if delta == 0:
            continue
        free_symbols = set(getattr(delta, "free_symbols", set()))
        if target_symbol not in free_symbols:
            continue
        row = sp.Eq(lhs, rhs, evaluate=False)
        substituted.append(row)
        if free_symbols == {target_symbol}:
            univariate_rows.append(row)

    candidates: list[Any] = []
    for row in univariate_rows:
        try:
            roots = sp.solve(row, target_symbol)
        except Exception:
            continue
        if not isinstance(roots, list):
            roots = [roots]
        candidates.extend(roots)
    selected = _pick_unique_positive_real_value(candidates)
    if selected is not None:
        return [selected]

    if not substituted:
        return []
    if not allow_global_solve:
        return []

    symbols = sorted(
        {sym for eq in substituted for sym in getattr(eq, "free_symbols", set())},
        key=lambda sym: sym.name,
    )
    if target_symbol not in symbols:
        return []
    try:
        solutions = sp.solve(substituted, symbols, dict=True)
    except Exception:
        try:
            solutions = sp.solve(substituted, target_symbol, dict=True)
        except Exception:
            return []
    if not isinstance(solutions, list) or not solutions:
        return []
    saw_parametric_target_branch = False
    for sol in solutions:
        if isinstance(sol, dict):
            if target_symbol not in sol:
                saw_parametric_target_branch = True
                continue
            value = sol[target_symbol]
        else:
            value = sol
        try:
            simplified_value = sp.simplify(sp.nsimplify(value))
        except Exception:
            simplified_value = sp.simplify(value)
        if getattr(simplified_value, "free_symbols", set()):
            saw_parametric_target_branch = True
            continue
        candidates.append(simplified_value)

    if saw_parametric_target_branch:
        return []

    unique: list[Any] = []
    for value in candidates:
        try:
            simplified = sp.simplify(sp.nsimplify(value))
        except Exception:
            simplified = sp.simplify(value)
        if getattr(simplified, "free_symbols", set()):
            continue
        if not _is_positive_real_value(simplified):
            continue
        if any(sp.simplify(simplified - seen) == 0 for seen in unique):
            continue
        unique.append(simplified)
    return unique


def _solve_target_symbol_from_residuals(
    target_symbol: Any,
    equations: list[Any],
    known_values: dict[Any, Any],
    *,
    allow_global_solve: bool = False,
) -> Any | None:
    return _pick_unique_positive_real_value(
        _collect_target_symbol_residual_candidates(
            target_symbol,
            equations,
            known_values,
            allow_global_solve=allow_global_solve,
        )
    )


def _is_length_symbol_name(name: str) -> bool:
    return name.startswith("LEN__")


def _is_length_symbol(symbol: Any) -> bool:
    return _is_length_symbol_name(getattr(symbol, "name", ""))


def _feedback_label_for_symbol(symbol: Any) -> str:
    return shared_feedback_label_for_symbol(symbol)


def _format_feedback_expr(expr: Any) -> str:
    return shared_format_feedback_expr(expr)


def _format_feedback_equation(eq: Any) -> str:
    if sp is None or not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
        return str(eq)
    return f"{_format_feedback_expr(eq.lhs)} = {_format_feedback_expr(eq.rhs)}"


def _relation_rule_names(meta: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for name in meta.get("rule_names") or [meta.get("rule_name")]:
        if name and name not in names:
            names.append(str(name))
    return names


def _target_residual_relation_score(row: dict[str, Any]) -> tuple[int, int, int, str]:
    equation = str(row.get("simplified_equation") or row.get("equation") or "")
    rule_names = {str(name) for name in row.get("rule_names") or []}
    free_symbol_names = set(row.get("_free_symbol_names") or [])
    non_length_symbols = [name for name in free_symbol_names if not _is_length_symbol_name(name)]
    known_substituted = 0 if row.get("simplification_support") else 1
    pure_length = 0 if not non_length_symbols else 1
    priority = 0
    if any("cosine" in name for name in rule_names):
        priority = -2
    elif any("sine" in name for name in rule_names):
        priority = -1
    return (pure_length, known_substituted + priority, len(free_symbol_names), equation)


def _filter_target_residual_relations(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    anchored = [
        row for row in rows if row.get("simplification_support") or row.get("_known_anchor")
    ]
    if anchored:
        return anchored
    return rows


def _build_target_residual_feedback(
    *,
    target_symbol: Any,
    equations: list[Any],
    equation_metadata: list[dict[str, Any]],
    known_values: dict[Any, Any],
    max_relations: int = 5,
) -> tuple[list[dict[str, Any]], list[str]]:
    if sp is None:
        return [], []
    target_related = False
    for eq, meta in zip(equations, equation_metadata):
        del meta
        if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
            continue
        free_symbols = set(getattr(eq, "free_symbols", set()))
        if target_symbol not in free_symbols:
            continue
        target_related = True
        break
    relations = collect_feedback_target_local_relations(
        equations=equations,
        equation_metadata=equation_metadata,
        target_var=target_symbol,
        support_substitutions=build_feedback_substitutions(known_values),
        resolved_symbols=set(known_values),
        max_relations=max_relations,
        require_known_anchor_if_available=True,
    )
    return relations[:max_relations], ["target_symbol_seen"] if target_related else []


def _collect_relevant_trig_known_values(ctx: LengthClosureContext) -> dict[Any, Any]:
    if sp is None:
        return {}
    known: dict[Any, Any] = {}

    def add(symbol: Any, value: Any) -> None:
        try:
            simplified = sp.simplify(_trig_value_expr(value))
        except Exception:
            return
        if getattr(simplified, "free_symbols", set()):
            return
        existing = known.get(symbol)
        if existing is not None:
            try:
                if sp.simplify(existing - simplified) != 0:
                    known.pop(symbol, None)
                return
            except Exception:
                known.pop(symbol, None)
                return
        known[symbol] = simplified

    pred_to_kind = {
        "sinconst": "sin",
        "cosconst": "cos",
        "tanconst": "tan",
    }
    for stmt in ctx.dep_graph.hyper_graph:
        name = stmt.predicate.NAME
        if name in pred_to_kind:
            a, b, c, value = stmt.args
            if not {a.name, b.name, c.name} <= ctx.relevant_names:
                continue
            add(trig_symbol(pred_to_kind[name], a, b, c), value)
        elif name == "angle3_const":
            a, b, c, angle = stmt.args
            if not {a.name, b.name, c.name} <= ctx.relevant_names:
                continue
            for pred_name, value in _angle_trig_values(angle):
                kind = pred_to_kind.get(pred_name)
                if kind is None:
                    continue
                add(trig_symbol(kind, a, b, c), value)
    return known


def _collect_relevant_length_known_values(
    ctx: LengthClosureContext,
    equations: list[Any],
) -> dict[Any, Any]:
    if sp is None:
        return {}
    candidate_symbols = sorted(
        {
            sym
            for eq in equations
            for sym in getattr(eq, "free_symbols", set())
            if _is_length_symbol(sym)
        },
        key=lambda sym: sym.name,
    )
    if not candidate_symbols:
        return {}

    known: dict[Any, Any] = {}
    feedback_known = ctx.dep_graph.ar.length_system.export_feedback_known_values()
    for symbol in candidate_symbols:
        if symbol in feedback_known:
            known[symbol] = feedback_known[symbol]
            continue
        try:
            query = _quick_single_symbol_affine_query(ctx, symbol)
        except Exception:
            continue
        value = getattr(query, "value", None)
        if value is None:
            continue
        try:
            simplified = sp.simplify(value)
        except Exception:
            continue
        if getattr(simplified, "free_symbols", set()):
            continue
        known[symbol] = simplified
    return known


def _parse_area_symbol(symbol: Any) -> tuple[str, tuple[str, ...]] | None:
    name = getattr(symbol, "name", "")
    if not name.startswith("AREA__"):
        return None
    parts = name.split("__")
    if len(parts) < 3:
        return None
    shape = parts[1]
    point_names = tuple(parts[2:])
    if not point_names:
        return None
    return shape, point_names


def _collect_relevant_area_known_values(
    ctx: LengthClosureContext,
    equations: list[Any],
) -> dict[Any, Any]:
    if sp is None:
        return {}
    candidate_symbols = sorted(
        {
            sym
            for eq in equations
            for sym in getattr(eq, "free_symbols", set())
            if getattr(sym, "name", "").startswith("AREA__")
        },
        key=lambda sym: sym.name,
    )
    if not candidate_symbols:
        return {}

    known: dict[Any, Any] = {}
    pending_triangle_symbols: dict[tuple[str, str, str], Any] = {}
    wanted_area_specs: dict[tuple[str, tuple[str, ...]], Any] = {}
    for symbol in candidate_symbols:
        parsed = _parse_area_symbol(symbol)
        if parsed is None:
            continue
        shape, point_names = parsed
        wanted_area_specs[(shape, point_names)] = symbol
        if shape == "triangle" and len(point_names) == 3:
            pending_triangle_symbols[tuple(point_names)] = symbol

    for stmt in ctx.dep_graph.hyper_graph:
        if stmt.predicate.NAME != "sconst":
            continue
        shape, *shape_points, value = stmt.args
        point_names = tuple(p.name for p in shape_points)
        symbol = wanted_area_specs.get((shape, point_names))
        if symbol is None:
            continue
        try:
            simplified = sp.simplify(_length_expr(value))
        except Exception:
            continue
        if getattr(simplified, "free_symbols", set()):
            continue
        known[symbol] = simplified
        if shape == "triangle" and len(point_names) == 3:
            pending_triangle_symbols.pop(tuple(point_names), None)

    if pending_triangle_symbols:
        area3_system = getattr(ctx.ar, "area3_system", None)
        if area3_system is not None:
            for point_names, symbol in pending_triangle_symbols.items():
                try:
                    query = area3_system.system.solve_expr(
                        area3_system.symbol_for_names(*point_names)
                    )
                except Exception:
                    continue
                value = getattr(query, "value", None)
                if value is None:
                    continue
                try:
                    simplified = sp.simplify(value)
                except Exception:
                    continue
                if getattr(simplified, "free_symbols", set()):
                    continue
                known[symbol] = simplified
    return known


def _promote_affine_equations(ctx: LengthClosureContext, bundle: ExtractedLengthBundle, target: LengthTarget) -> int:
    if sp is None or not bundle.equations:
        return 0
    target_var = _length_symbol(target.target_seg) if target.target_seg is not None else None
    promotable_rows, _ = ctx.solver._partition_lcompute_equations(
        goal=ctx.goal,
        equations=bundle.equations,
        equation_metadata=bundle.equation_metadata,
        equation_dependency_lists=bundle.equation_dependency_lists,
        relevant_names=ctx.relevant_names,
        target_var=target_var,
    )
    debug: dict[str, Any] = {}
    return ctx.solver._promote_relevant_affine_equations(
        goal=ctx.goal,
        promotable_rows=promotable_rows,
        debug=debug,
        target_ar=ctx.ar,
    )


def _quick_single_symbol_affine_query(ctx: LengthClosureContext, target_expr: Any) -> AffineQueryResult:
    if sp is None:
        return AffineQueryResult(None, tuple())
    symbols = tuple(sorted(getattr(target_expr, "free_symbols", set()), key=lambda s: s.name))
    if len(symbols) != 1:
        return AffineQueryResult(None, tuple())
    target_var = symbols[0]
    for record in ctx.ar.length_system.equations_by_key.values():
        eq = record.eq
        if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
            continue
        free_symbols = set(getattr(eq, "free_symbols", set()))
        if not free_symbols or not free_symbols.issubset({target_var}):
            continue
        try:
            delta = sp.expand(eq.lhs - eq.rhs)
            coeff = delta.coeff(target_var)
            rest = delta - coeff * target_var
        except Exception:
            continue
        if coeff == 0 or target_var in getattr(rest, "free_symbols", set()):
            continue
        try:
            value = -rest / coeff
        except Exception:
            continue
        if getattr(value, "free_symbols", set()):
            continue
        return AffineQueryResult(
            value,
            tuple(record.dependencies),
            support_equation_keys=(record.canonical_key,),
            support_dependencies=tuple(record.dependencies),
        )
    return AffineQueryResult(None, tuple())


def _closure_dependency(
    goal: "Statement",
    bundle: ExtractedLengthBundle,
    support_dependencies: tuple["Statement", ...] | None = None,
) -> Dependency:
    if support_dependencies:
        return Dependency.mk(goal, NUMERIC_COMPUTE, support_dependencies)
    return Dependency.mk(goal, NUMERIC_COMPUTE, tuple(_all_dependencies(bundle)))


def _register_length_symbols_from_equation(
    bundle: ExtractedLengthBundle,
    eq: Any,
) -> None:
    if sp is None:
        return
    for sym in sorted(getattr(eq, "free_symbols", set()), key=lambda s: s.name):
        parts = getattr(sym, "name", "").split("__")
        if len(parts) != 3 or parts[0] != "LEN":
            continue
        seg = tuple(sorted((parts[1], parts[2]), key=Predicate.custom_key))
        bundle.vars_by_seg.setdefault(seg, sym)


def _append_extra_equation_records(
    ctx: LengthClosureContext,
    bundle: ExtractedLengthBundle,
    extractor: LengthEquationExtractor,
) -> int:
    if sp is None or not ctx.extra_equation_records:
        return 0
    inserted = 0
    for record in ctx.extra_equation_records:
        eq = record.eq
        if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
            continue
        try:
            eq = sp.Eq(
                extractor.canonicalize_length_expr(eq.lhs),
                extractor.canonicalize_length_expr(eq.rhs),
                evaluate=False,
            )
            if sp.simplify(eq.lhs - eq.rhs) == 0:
                continue
        except Exception:
            continue
        eq_text = str(eq)
        try:
            fingerprint = equation_fingerprint(eq)
        except Exception:
            fingerprint = ""
        if eq_text in bundle.equation_index_by_text:
            continue
        if fingerprint and fingerprint in bundle.equation_index_by_fingerprint:
            continue
        bundle.equations.append(eq)
        bundle.equation_dependency_lists.append(list(record.dependencies))
        bundle.equation_metadata.append(
            {
                "rule_name": record.source_rule or "extra_length_equation",
                "source_predicates": list(record.source_predicates),
                "equation": eq_text,
                "dependencies": [stmt.to_str() for stmt in record.dependencies],
                "local_only": True,
            }
        )
        idx = len(bundle.equations) - 1
        bundle.equation_index_by_text[eq_text] = idx
        if fingerprint:
            bundle.equation_index_by_fingerprint[fingerprint] = idx
        _register_length_symbols_from_equation(bundle, eq)
        try:
            poly = sp.Poly(eq.lhs - eq.rhs, *sorted(eq.free_symbols, key=lambda s: s.name))
            if poly.total_degree() > 1:
                bundle.nonlinear_equations.append(eq)
        except Exception:
            bundle.nonlinear_equations.append(eq)
        inserted += 1
    if inserted:
        bundle.debug["extracted_equations"] = [str(eq) for eq in bundle.equations]
        bundle.debug["extracted_equation_details"] = bundle.equation_metadata
        bundle.debug["nonlinear_equations"] = [str(eq) for eq in bundle.nonlinear_equations]
        bundle.debug["extra_length_equation_count"] = inserted
        bundle.debug["extra_length_equations"] = [
            str(record.eq) for record in ctx.extra_equation_records
        ]
    return inserted


def _original_equation_records(
    bundle: ExtractedLengthBundle,
) -> tuple[EquationRecord, ...]:
    """Freeze extractor output before promotion, substitution, or elimination."""

    if sp is None:
        return tuple()
    records: list[EquationRecord] = []
    for index, (eq, metadata, dependencies) in enumerate(
        zip(
            bundle.equations,
            bundle.equation_metadata,
            bundle.equation_dependency_lists,
        )
    ):
        if not hasattr(eq, "lhs") or not hasattr(eq, "rhs"):
            continue
        try:
            symbols = tuple(sorted(eq.free_symbols, key=lambda symbol: symbol.name))
            degree = sp.Poly(sp.expand(eq.lhs - eq.rhs), *symbols).total_degree() if symbols else 0
        except Exception:
            symbols = tuple(sorted(getattr(eq, "free_symbols", set()), key=lambda symbol: symbol.name))
            degree = 2
        source_rule = str(metadata.get("rule_name") or "goal_local_equation")
        records.append(
            EquationRecord(
                eq=eq,
                kind="length_affine" if degree <= 1 else "residual",
                source_rule=source_rule,
                source_predicates=tuple(metadata.get("source_predicates") or ()),
                dependencies=tuple(sorted(set(dependencies), key=repr)),
                free_symbols=symbols,
                canonical_key=f"candidate_original::{index}::{source_rule}::{str(eq)}",
                promoted_from_residual=False,
            )
        )
    return tuple(records)


def _matching_original_records(
    ctx: LengthClosureContext,
    relation_expr: Any,
    records: tuple[EquationRecord, ...],
) -> tuple[EquationRecord, ...]:
    matcher = ctx.ar.length_system
    return tuple(
        record
        for record in records
        if matcher._relation_expr_matches_record(relation_expr, record)
    )


def _length_var_to_seg(
    records: list[EquationRecord] | tuple[EquationRecord, ...],
) -> dict[Any, tuple[str, str]]:
    mapping: dict[Any, tuple[str, str]] = {}
    for record in records:
        for symbol in record.free_symbols:
            parts = getattr(symbol, "name", "").split("__")
            if len(parts) != 3 or parts[0] != "LEN":
                continue
            mapping[symbol] = tuple(
                sorted((parts[1], parts[2]), key=Predicate.custom_key)
            )
    return mapping


def _matching_original_ratio_records(
    ctx: LengthClosureContext,
    relation_expr: Any,
    records: tuple[EquationRecord, ...],
) -> tuple[EquationRecord, ...]:
    var_to_seg = _length_var_to_seg(records)
    direct_records = tuple(
        ratio_record
        for record in records
        if (
            ratio_record := _length_record_to_ratio_log_record(
                record,
                var_to_seg=var_to_seg,
            )
        ) is not None
    )
    matcher = ctx.ar.ratio_system
    return tuple(
        record
        for record in direct_records
        if matcher._relation_expr_matches_record(relation_expr, record)
    )


def run_length_closure(ctx: LengthClosureContext) -> LengthClosureResult:
    target = build_length_target(ctx.goal, ctx.dep_graph)
    if target is None or sp is None:
        return LengthClosureResult(
            goal=ctx.goal,
            solved=False,
            target_value=None,
            relation_proved=False,
            inserted_statement=None,
            dependency=None,
            blockers=[],
            debug={"unsupported_reason": "unsupported_length_goal_or_sympy_missing"},
        )

    extractor = LengthEquationExtractor(ctx)
    extract_started = perf_counter()
    bundle = extractor.extract()
    extract_elapsed_time = perf_counter() - extract_started
    extractor._trace_stage("length_closure_post_extract_start")
    target.expr = extractor.canonicalize_length_expr(target.expr)
    if target.target_seg is not None:
        target.target_seg = extractor.canonical_seg(target.target_seg)
    extractor._trace_stage("length_closure_post_extract_end")

    original_records = _original_equation_records(bundle)
    bundle.debug["original_equations"] = [str(record.eq) for record in original_records]
    bundle.debug["original_equation_fingerprints"] = [
        record.equation_fingerprint for record in original_records
    ]
    if ctx.reject_direct_relation and target.kind in {
        "zero_relation",
        "nonlinear_zero_relation",
        "ratio_zero_relation",
    }:
        try:
            target_is_canonical_identity = sp.simplify(target.expr) == 0
        except Exception:
            target_is_canonical_identity = False
        if target_is_canonical_identity:
            return LengthClosureResult(
                goal=ctx.goal,
                solved=False,
                target_value=None,
                relation_proved=False,
                inserted_statement=None,
                dependency=None,
                blockers=bundle.blockers,
                debug={
                    "goal": ctx.goal.to_str(),
                    "goal_type": ctx.goal.predicate.NAME,
                    "target_kind": target.kind,
                    "target_expr": str(target.expr),
                    "candidate_status": "duplicate",
                    "duplicate_reason": "target_is_existing_canonical_identity",
                    "matching_original_equations": ["canonical segment equivalence"],
                    "matching_original_equation_fingerprints": [],
                    "extract_elapsed_time": extract_elapsed_time,
                    **bundle.debug,
                },
            )
        direct_matches = (
            _matching_original_ratio_records(ctx, target.expr, original_records)
            if target.kind == "ratio_zero_relation"
            else _matching_original_records(ctx, target.expr, original_records)
        )
        if direct_matches:
            return LengthClosureResult(
                goal=ctx.goal,
                solved=False,
                target_value=None,
                relation_proved=False,
                inserted_statement=None,
                dependency=None,
                blockers=bundle.blockers,
                debug={
                    "goal": ctx.goal.to_str(),
                    "goal_type": ctx.goal.predicate.NAME,
                    "target_kind": target.kind,
                    "target_expr": str(target.expr),
                    "candidate_status": "duplicate",
                    "duplicate_reason": "target_matches_original_equation",
                    "matching_original_equations": [
                        str(record.eq) for record in direct_matches
                    ],
                    "matching_original_equation_fingerprints": [
                        record.equation_fingerprint for record in direct_matches
                    ],
                    "extract_elapsed_time": extract_elapsed_time,
                    **bundle.debug,
                },
            )

    extractor._trace_stage("length_closure_promote_start")
    promote_started = perf_counter()
    promoted = _promote_affine_equations(ctx, bundle, target)
    promote_elapsed_time = perf_counter() - promote_started
    extractor._trace_stage(
        "length_closure_promote_end",
        elapsed_time_s=promote_elapsed_time,
        promoted_affine_equation_inserted_count=promoted,
    )
    extra_equation_count = _append_extra_equation_records(ctx, bundle, extractor)

    if target.kind == "ratio_zero_relation":
        include_support = bool(ctx.config.get("llm_include_premises", False))
        length_records = list(ctx.ar.length_system.equations_by_key.values())
        length_records.extend(original_records)
        var_to_seg = _length_var_to_seg(length_records)
        ratio_affine = AffineEquationSystem("candidate_ratio_log_affine")
        ratio_affine.bulk_add(list(ctx.ar.ratio_system.equations_by_key.values()))
        local_ratio_affine = ctx.solver._build_local_ratio_affine_from_length_records(
            records=length_records,
            var_to_seg=var_to_seg,
            max_affine_ratio_queries=int(
                ctx.config.get("length_closure_affine_ratio_bridge_max_queries", 200)
            ),
            debug=bundle.debug,
        )
        if local_ratio_affine is not None:
            ratio_affine.bulk_add(
                list(local_ratio_affine.equations_by_key.values())
            )
        query = ratio_affine.solve_expr(
            target.expr,
            include_support=include_support,
        )
        support_dependencies = tuple(
            getattr(query, "support_dependencies", tuple())
        )
        support_metadata = _support_metadata_from_keys(
            ratio_affine,
            getattr(query, "support_equation_keys", tuple()),
        )
        debug = {
            "goal": ctx.goal.to_str(),
            "goal_type": ctx.goal.predicate.NAME,
            "target_kind": target.kind,
            "target_expr": str(target.expr),
            "target_variable": str(target.expr),
            "promoted_affine_equation_inserted_count": promoted,
            "ratio_equation_count": len(ratio_affine.equations_by_key),
            "support_equation_keys": list(
                getattr(query, "support_equation_keys", tuple())
            ),
            "support_dependencies": [
                statement.to_str() for statement in support_dependencies
            ],
            "support_equation_metadata": support_metadata,
            "primary_equation_metadata": _primary_support_metadata(
                support_metadata
            ),
            "extract_elapsed_time": extract_elapsed_time,
            "promote_elapsed_time": promote_elapsed_time,
            "extra_length_equation_count": extra_equation_count,
            **bundle.debug,
        }
        if query.value is not None and sp.simplify(query.value) == 0:
            debug.update(
                {
                    "method": "ratio_log_affine_query",
                    "answer": "0",
                    "solved": True,
                }
            )
            return LengthClosureResult(
                ctx.goal,
                True,
                None,
                True,
                None,
                _closure_dependency(ctx.goal, bundle, support_dependencies),
                bundle.blockers,
                debug,
            )
        debug.update(
            {
                "solved": False,
                "unsupported_reason": (
                    "missing_ratio_relation"
                    if not ratio_affine.equations_by_key
                    else "ratio_relation_not_proven"
                ),
            }
        )
        return LengthClosureResult(
            ctx.goal,
            False,
            None,
            False,
            None,
            None,
            bundle.blockers,
            debug,
        )

    include_support = bool(ctx.config.get("llm_include_premises", False))
    extractor._trace_stage("length_closure_affine_query_start")
    affine_query_started = perf_counter()
    query = _quick_single_symbol_affine_query(ctx, target.expr)
    used_quick_affine_query = query.value is not None
    force_full_affine_query = target.kind == "value" and target.target_seg is None
    if query.value is None and (
        force_full_affine_query
        or ctx.config.get("length_closure_full_affine_query", False)
    ):
        query = ctx.ar.length_system.solve_expr(target.expr, include_support=include_support)
    affine_query_elapsed_time = perf_counter() - affine_query_started
    extractor._trace_stage(
        "length_closure_affine_query_end",
        elapsed_time_s=affine_query_elapsed_time,
        has_value=query.value is not None,
        quick_query=used_quick_affine_query,
        forced_full_query=force_full_affine_query,
        full_query_enabled=ctx.config.get("length_closure_full_affine_query", False),
    )
    support_metadata = _support_metadata_from_keys(
        ctx.ar.length_system, getattr(query, "support_equation_keys", tuple())
    )
    primary_support = _primary_support_metadata(support_metadata)
    support_dependencies = tuple(getattr(query, "support_dependencies", tuple()))
    debug = {
        "goal": ctx.goal.to_str(),
        "goal_type": ctx.goal.predicate.NAME,
        "target_kind": target.kind,
        "target_expr": str(target.expr),
        "target_segment": list(target.target_seg) if target.target_seg is not None else None,
        "target_variable": (
            _feedback_label_for_symbol(_length_symbol(target.target_seg))
            if target.target_seg is not None
            else str(target.expr)
        ),
        "promoted_affine_equation_inserted_count": promoted,
        "support_equation_keys": list(getattr(query, "support_equation_keys", tuple())),
        "support_dependencies": [stmt.to_str() for stmt in support_dependencies],
        "support_equation_metadata": support_metadata,
        "primary_equation_metadata": primary_support,
        "extract_elapsed_time": extract_elapsed_time,
        "promote_elapsed_time": promote_elapsed_time,
        "affine_query_elapsed_time": affine_query_elapsed_time,
        "forced_full_affine_query": force_full_affine_query,
        "extra_length_equation_count": extra_equation_count,
        "message_passing_elapsed_time": 0.0,
        **bundle.debug,
    }

    if target.kind == "value" and query.value is not None:
        debug["method"] = "length_system_affine_query"
        debug["answer"] = fraction_to_len(query.value)
        debug["solved"] = True
        return LengthClosureResult(
            ctx.goal,
            True,
            query.value,
            False,
            None,
            _closure_dependency(ctx.goal, bundle, support_dependencies),
            bundle.blockers,
            debug,
        )

    if target.kind == "value" and target.target_seg is not None:
        target_var = _length_symbol(target.target_seg)
        seed_affine_records = list(ctx.ar.length_system.equations_by_key.values())
        mp_attempt = None
        mp_records: list[EquationRecord] | None = None
        if ctx.config.get("length_closure_message_passing", False):
            message_passing_started = perf_counter()
            mp_records = ctx.solver._build_length_message_passing_records(
                equations=bundle.equations,
                equation_metadata=bundle.equation_metadata,
                equation_dependency_lists=bundle.equation_dependency_lists,
                debug=debug,
                seed_affine_records=seed_affine_records,
            )
            debug["message_passing_attempted"] = True
            debug["message_passing_seed_affine_count"] = len(seed_affine_records)
            debug["message_passing_local_record_count"] = len(bundle.equation_metadata)
            debug["message_passing_record_count"] = len(mp_records)
            mp_attempt = ctx.solver._run_length_message_passing_records(
                goal=ctx.goal,
                target_var=target_var,
                vars_by_seg=bundle.vars_by_seg,
                records=mp_records,
                debug=debug,
            )
            debug["message_passing_elapsed_time"] = perf_counter() - message_passing_started
        else:
            debug["message_passing_attempted"] = False
            debug["message_passing_skipped_reason"] = "disabled_by_length_closure_message_passing"
        if (
            mp_attempt is not None
            and mp_attempt.target_value is not None
            and ctx.solver._is_positive_real_expr(mp_attempt.target_value)
        ):
            value = sp.simplify(sp.nsimplify(mp_attempt.target_value))
            debug["method"] = "length_closure_message_passing"
            debug["answer"] = fraction_to_len(value)
            debug["message_passing_target_value"] = str(value)
            debug["solved"] = True
            return LengthClosureResult(
                ctx.goal,
                True,
                value,
                False,
                None,
                _closure_dependency(
                    ctx.goal,
                    bundle,
                    tuple(mp_attempt.dependencies or ()),
                ),
                bundle.blockers,
                debug,
            )
        residual_known_values: dict[Any, Any] = {}
        if mp_attempt is not None and mp_attempt.solved_values:
            residual_known_values.update(mp_attempt.solved_values)
        length_known_values = _collect_relevant_length_known_values(ctx, bundle.equations)
        if length_known_values:
            for symbol, value in length_known_values.items():
                residual_known_values.setdefault(symbol, value)
            debug["residual_length_known_values"] = {
                _feedback_label_for_symbol(symbol): _format_feedback_expr(value)
                for symbol, value in sorted(
                    length_known_values.items(), key=lambda item: item[0].name
                )
            }
        trig_known_values = _collect_relevant_trig_known_values(ctx)
        if trig_known_values:
            for symbol, value in trig_known_values.items():
                residual_known_values.setdefault(symbol, value)
            debug["residual_trig_known_values"] = {
                _feedback_label_for_symbol(symbol): _format_feedback_expr(value)
                for symbol, value in sorted(
                    trig_known_values.items(), key=lambda item: item[0].name
                )
            }
        area_known_values = _collect_relevant_area_known_values(ctx, bundle.equations)
        if area_known_values:
            for symbol, value in area_known_values.items():
                residual_known_values.setdefault(symbol, value)
            debug["residual_area_known_values"] = {
                _feedback_label_for_symbol(symbol): _format_feedback_expr(value)
                for symbol, value in sorted(
                    area_known_values.items(), key=lambda item: item[0].name
                )
            }
        allow_residual_solve = bool(
            ctx.config.get("length_closure_residual_solve", True)
        )
        allow_residual_global_solve = bool(
            ctx.config.get("length_closure_residual_global_solve", False)
        )
        debug["residual_solve_enabled"] = allow_residual_solve
        debug["residual_global_solve_enabled"] = allow_residual_global_solve
        residual_value = None
        if allow_residual_solve:
            residual_equations = bundle.equations
            relative_substitution_enabled = bool(
                ctx.config.get("length_closure_residual_relative_substitution", True)
            )
            debug["residual_relative_substitution_enabled"] = relative_substitution_enabled
            if relative_substitution_enabled:
                if mp_records is None:
                    mp_records = ctx.solver._build_length_message_passing_records(
                        equations=bundle.equations,
                        equation_metadata=bundle.equation_metadata,
                        equation_dependency_lists=bundle.equation_dependency_lists,
                        debug=debug,
                        seed_affine_records=seed_affine_records,
                    )
                relative_equations = ctx.solver.build_residual_relative_substitutions(
                    records=mp_records,
                    vars_by_seg=bundle.vars_by_seg,
                    residual_known_values=residual_known_values,
                    equations=bundle.equations,
                    target_var=target_var,
                    max_vars=int(
                        ctx.config.get("length_closure_residual_relative_max_vars", 3)
                    ),
                    max_queries=int(
                        ctx.config.get("length_closure_residual_relative_max_queries", 24)
                    ),
                    debug=debug,
                )
                if relative_equations:
                    residual_equations = bundle.equations + relative_equations
            affine_elimination_enabled = bool(
                ctx.config.get("length_closure_residual_affine_elimination", True)
            )
            debug["residual_affine_elimination_enabled"] = affine_elimination_enabled
            if affine_elimination_enabled:
                if mp_records is None:
                    mp_records = ctx.solver._build_length_message_passing_records(
                        equations=bundle.equations,
                        equation_metadata=bundle.equation_metadata,
                        equation_dependency_lists=bundle.equation_dependency_lists,
                        debug=debug,
                        seed_affine_records=seed_affine_records,
                    )
                residual_value = ctx.solver.solve_residual_affine_eliminations(
                    records=mp_records,
                    equations=residual_equations,
                    target_var=target_var,
                    residual_known_values=residual_known_values,
                    max_symbols=int(
                        ctx.config.get(
                            "length_closure_residual_affine_elimination_max_symbols",
                            8,
                        )
                    ),
                    max_queries=int(
                        ctx.config.get(
                            "length_closure_residual_affine_elimination_max_queries",
                            24,
                        )
                    ),
                    debug=debug,
                )
            else:
                debug["residual_affine_elimination_skipped_reason"] = "disabled"
            if residual_value is None:
                residual_value = _solve_target_symbol_from_residuals(
                    target_var,
                    residual_equations,
                    residual_known_values,
                    allow_global_solve=allow_residual_global_solve,
                )
        if residual_value is not None:
            debug["method"] = "length_closure_residual_solve"
            debug["answer"] = fraction_to_len(residual_value)
            debug["residual_target_value"] = str(residual_value)
            debug["residual_known_value_count"] = len(residual_known_values)
            debug["solved"] = True
            return LengthClosureResult(
                ctx.goal,
                True,
                residual_value,
                False,
                None,
                _closure_dependency(ctx.goal, bundle),
                bundle.blockers,
                debug,
            )
        residual_candidates = (
            _collect_target_symbol_residual_candidates(
                target_var,
                bundle.equations,
                residual_known_values,
                allow_global_solve=allow_residual_global_solve,
            )
            if allow_residual_solve
            else []
        )
        if len(residual_candidates) > 1:
            target_label = ""
            if target.output_tokens is not None:
                target_label = "".join(token.upper() for token in target.output_tokens)
            elif target.target_seg is not None:
                target_label = "".join(name.upper() for name in target.target_seg)
            else:
                target_label = str(target_var)
            debug["residual_candidate_values"] = [str(value) for value in residual_candidates]
            debug["target_local_relations"] = [
                {
                    "equation": f"{target_label} = " + " or ".join(
                        str(value) for value in residual_candidates
                    ),
                    "simplified_equation": None,
                    "rule_names": ["heron_area_formula"],
                    "source_predicates": ["goal_triggered", "heron_area"],
                    "related_quantities": [],
                }
            ]
            debug["unsupported_reason"] = "length_relation_ambiguous"
        if (
            "target_local_relations" not in debug
            and ctx.config.get("length_closure_residual_feedback", False)
        ):
            relations, markers = _build_target_residual_feedback(
                target_symbol=target_var,
                equations=bundle.equations,
                equation_metadata=bundle.equation_metadata,
                known_values=residual_known_values,
            )
            if relations:
                debug["target_local_relations"] = relations
            debug["target_in_length_system"] = bool(relations or markers)
            debug["residual_known_value_count"] = len(residual_known_values)
        elif "target_local_relations" not in debug:
            debug["target_in_length_system"] = False
            debug["residual_known_value_count"] = len(residual_known_values)
            debug["residual_feedback_skipped_reason"] = "disabled_by_length_closure_residual_feedback"

    if target.kind in {"zero_relation", "nonlinear_zero_relation"}:
        if query.value is not None and sp.simplify(query.value) == 0:
            debug["method"] = "length_system_affine_query"
            debug["answer"] = "0"
            debug["solved"] = True
            return LengthClosureResult(
                ctx.goal,
                True,
                None,
                True,
                None,
                _closure_dependency(ctx.goal, bundle, support_dependencies),
                bundle.blockers,
                debug,
            )
        symbols = sorted(
            {sym for eq in bundle.equations for sym in getattr(eq, "free_symbols", set())}
            | set(getattr(target.expr, "free_symbols", set())),
            key=lambda s: s.name,
        )
        if bundle.equations and _relation_holds_from_solutions(target.expr, bundle.equations, symbols):
            debug["method"] = "local_symbolic_solve"
            debug["answer"] = "0"
            debug["solved"] = True
            return LengthClosureResult(
                ctx.goal,
                True,
                None,
                True,
                None,
                _closure_dependency(ctx.goal, bundle, support_dependencies),
                bundle.blockers,
                debug,
            )

    debug["solved"] = False
    debug["unsupported_reason"] = (
        "missing_length_relation" if not bundle.equations else "length_relation_not_proven"
    )
    return LengthClosureResult(
        ctx.goal,
        False,
        None,
        False,
        None,
        None,
        bundle.blockers,
        debug,
    )
