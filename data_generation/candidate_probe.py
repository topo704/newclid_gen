from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable

from newclid.algebraic_reasoning.algebraic_manipulator import AlgebraicManipulator
from newclid.algebraic_reasoning.affine_system import AffineEquationSystem
from newclid.algebraic_reasoning.closures.length_closure import (
    LengthClosureContext,
    build_length_target,
    run_length_closure,
)
from newclid.algebraic_reasoning.closures.angle_closure import (
    AngleClosureContext,
    build_angle_target,
    run_angle_closure,
)
from newclid.algebraic_reasoning.equation_record import EquationRecord, equation_fingerprint
from newclid.data_generation.state_fingerprint import proof_state_fingerprint
from newclid.dependencies.symbols import Point
from newclid.numeric_solver import NumericGoalSolver
from newclid.statement import Statement

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


class CandidateStatus(str, Enum):
    DUPLICATE = "duplicate"
    PROVED = "proved"
    UNPROVED = "unproved"
    INVALID = "invalid"


@dataclass
class CandidateWorkspace:
    """One-shot algebraic scratch space for a candidate goal."""

    ar: AlgebraicManipulator
    dep_graph: Any
    candidate_tokens: tuple[str, ...]

    @classmethod
    def from_proof_state(
        cls,
        proof_state: Any,
        candidate_tokens: Iterable[str],
    ) -> "CandidateWorkspace":
        source = proof_state.dep_graph.ar
        target = AlgebraicManipulator()
        _copy_chase_table(source.atable, target.atable)
        _copy_chase_table(source.rtable, target.rtable)
        _copy_affine_system(source.length_system, target.length_system)
        _copy_affine_system(source.ratio_system, target.ratio_system)
        _copy_affine_system(source.angle3_system.system, target.angle3_system.system)
        target.angle3_system.triangle_equations = dict(
            source.angle3_system.triangle_equations
        )
        target.angle3_system.known_values.update(source.angle3_system.known_values)
        _copy_affine_system(source.area3_system.system, target.area3_system.system)
        target.residual_pool.bulk_add(list(source.residual_pool.active.values()))
        workspace_dep_graph = copy(proof_state.dep_graph)
        workspace_dep_graph.ar = target
        workspace_dep_graph.check_numerical = dict(
            proof_state.dep_graph.check_numerical
        )
        workspace_dep_graph.token_statement = {}
        return cls(
            ar=target,
            dep_graph=workspace_dep_graph,
            candidate_tokens=tuple(str(token) for token in candidate_tokens),
        )

    def proof_view(self, proof_state: Any) -> Any:
        """Bind a shallow ProofState view to this candidate-local graph."""

        view = copy(proof_state)
        view.dep_graph = self.dep_graph
        view.symbols_graph = self.dep_graph.symbols_graph
        return view


@dataclass(frozen=True)
class CandidateProbeResult:
    candidate_tokens: tuple[str, ...]
    status: CandidateStatus
    target_expr: str | None
    original_equations: tuple[str, ...] = tuple()
    original_equation_fingerprints: tuple[str, ...] = tuple()
    matching_original_equations: tuple[str, ...] = tuple()
    support_equations: tuple[str, ...] = tuple()
    support_dependencies: tuple[str, ...] = tuple()
    state_fingerprint_before: str = ""
    state_fingerprint_after: str = ""
    debug: dict[str, Any] = field(default_factory=dict)

    @property
    def state_unchanged(self) -> bool:
        return self.state_fingerprint_before == self.state_fingerprint_after

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        payload["state_unchanged"] = self.state_unchanged
        return _jsonable(payload)


@dataclass(frozen=True)
class ProbeEquationContext:
    """State-level equation cache shared by all candidate probes in one node."""

    proof_fingerprint: str
    length_affine: AffineEquationSystem
    ratio_affine: AffineEquationSystem
    angle3_affine: AffineEquationSystem
    debug: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_compute_state(
        cls,
        proof_state: Any,
        compute_state: Any,
    ) -> "ProbeEquationContext | None":
        if sp is None:
            return None
        fingerprint = proof_state_fingerprint(proof_state).digest
        length_affine = AffineEquationSystem("global_probe_length_affine")
        ratio_affine = AffineEquationSystem("global_probe_ratio_affine")
        angle3_affine = AffineEquationSystem("global_probe_angle3_affine")

        length_total = 0
        length_linear = 0
        length_nonlinear = 0
        for instance in getattr(getattr(compute_state, "length_pool", None), "instances", {}).values():
            length_total += 1
            record = _formula_instance_equation_record(instance, kind="length_affine")
            if record is None:
                continue
            if not _equation_is_affine(record.eq):
                length_nonlinear += 1
                continue
            if length_affine.add_equation(record):
                length_linear += 1

        ratio_inserted = ratio_affine.bulk_add(
            list(proof_state.dep_graph.ar.ratio_system.equations_by_key.values())
        )
        angle_inserted = angle3_affine.bulk_add(list(getattr(compute_state, "angle_records", ())))
        return cls(
            proof_fingerprint=fingerprint,
            length_affine=length_affine,
            ratio_affine=ratio_affine,
            angle3_affine=angle3_affine,
            debug={
                "length_formula_total_count": length_total,
                "length_affine_record_count": length_linear,
                "length_nonlinear_skipped_count": length_nonlinear,
                "ratio_affine_record_count": ratio_inserted,
                "angle3_affine_record_count": angle_inserted,
            },
        )


def _copy_affine_system(source: Any, target: Any) -> None:
    target.bulk_add(list(source.equations_by_key.values()))
    for symbol, value in source.export_known_values().items():
        target.remember_known_value(symbol, value)


def _copy_chase_table(source: Any, target: Any) -> None:
    """Copy mutable angle/ratio chase state into a candidate-local table."""

    target.v2e = {name: dict(expr) for name, expr in source.v2e.items()}
    target._c = source._c.copy()
    target._v2i = dict(source._v2i)
    target.deps = list(source.deps)
    target._mA = source._mA.copy()


def _formula_instance_equation_record(instance: Any, *, kind: str) -> EquationRecord | None:
    if sp is None:
        return None
    equation = getattr(instance, "equation", None)
    if equation is None or not hasattr(equation, "lhs") or not hasattr(equation, "rhs"):
        return None
    try:
        free_symbols = tuple(sorted(equation.free_symbols, key=lambda symbol: symbol.name))
    except Exception:
        return None
    formula_id = str(getattr(instance, "formula_id", "") or equation_fingerprint(equation))
    formula_name = str(getattr(instance, "formula_name", "") or "global_probe_formula")
    return EquationRecord(
        eq=equation,
        kind=kind,
        source_rule=formula_name,
        source_predicates=tuple(str(item) for item in getattr(instance, "structural_dependencies", ()) or ()),
        dependencies=tuple(),
        free_symbols=free_symbols,
        canonical_key=f"global_probe::{formula_id}",
        equation_fingerprint=equation_fingerprint(equation),
    )


def _equation_is_affine(equation: Any) -> bool:
    if sp is None or not hasattr(equation, "lhs") or not hasattr(equation, "rhs"):
        return False
    try:
        expr = sp.expand(equation.lhs - equation.rhs)
        symbols = tuple(sorted(expr.free_symbols, key=lambda symbol: symbol.name))
        if not symbols:
            return True
        return sp.Poly(expr, *symbols).total_degree() <= 1
    except Exception:
        return False


def _support_equations_for_keys(system: AffineEquationSystem, keys: Iterable[str]) -> tuple[str, ...]:
    equations: list[str] = []
    for key in keys:
        record = system.equations_by_key.get(str(key))
        if record is not None:
            equations.append(str(record.eq))
    return tuple(equations)


def _fast_global_length_probe(
    *,
    tokens: tuple[str, ...],
    target: Any,
    context: ProbeEquationContext | None,
    before: str,
) -> tuple[CandidateProbeResult | None, dict[str, Any]]:
    if sp is None or context is None or target is None:
        return None, {}
    if target.kind not in {"zero_relation", "ratio_zero_relation"}:
        return None, {}
    system = context.ratio_affine if target.kind == "ratio_zero_relation" else context.length_affine
    debug = {
        "fast_probe_attempted": True,
        "fast_probe_method": "global_formula_affine_query",
        "fast_probe_target_kind": target.kind,
        "fast_probe_context": context.debug,
    }
    try:
        query = system.solve_expr(target.expr, include_support=True)
    except Exception as exc:
        debug.update(
            {
                "fast_probe_solved": False,
                "fast_probe_error_type": type(exc).__name__,
                "fast_probe_error": str(exc),
            }
        )
        return None, debug
    value = query.value
    if value is None:
        debug["fast_probe_solved"] = False
        debug["fast_probe_reason"] = "target_value_not_solved"
        return None, debug
    try:
        proved = sp.simplify(value) == 0
    except Exception:
        proved = False
    debug["fast_probe_target_value"] = str(value)
    debug["fast_probe_solved"] = bool(proved)
    if not proved:
        debug["fast_probe_reason"] = "target_value_not_zero"
        return None, debug
    support_equations = _support_equations_for_keys(system, query.support_equation_keys)
    return CandidateProbeResult(
        candidate_tokens=tokens,
        status=CandidateStatus.PROVED,
        target_expr=str(target.expr),
        support_equations=support_equations,
        support_dependencies=tuple(
            sorted(statement.to_str() for statement in query.support_dependencies)
        ),
        state_fingerprint_before=before,
        state_fingerprint_after=before,
        debug={
            **debug,
            "method": "global_formula_affine_query",
            "candidate_status": CandidateStatus.PROVED.value,
            "support_equation_keys": list(query.support_equation_keys),
        },
    ), debug


def _eqratio_is_nontrivial(names: tuple[str, ...]) -> bool:
    """Mirror DependencyGraph.goal_filter for normalized eqratio goals."""

    if len(names) != 8:
        return False
    seg_1 = {names[0], names[1]}
    seg_2 = {names[2], names[3]}
    seg_3 = {names[4], names[5]}
    seg_4 = {names[6], names[7]}
    if seg_1 == seg_3 and seg_2 == seg_4:
        return False
    if seg_1 == seg_4 and seg_2 == seg_3:
        return False
    if seg_1 == seg_3:
        return False
    if seg_2 == seg_4:
        return False
    if seg_1 == seg_2 or seg_3 == seg_4:
        return False
    return True


def _cong_is_nontrivial(names: tuple[str, ...]) -> bool:
    """Reject self-equality congruence goals such as cong AB AB."""

    if len(names) != 4:
        return False
    seg_1 = {names[0], names[1]}
    seg_2 = {names[2], names[3]}
    if len(seg_1) < 2 or len(seg_2) < 2:
        return False
    if seg_1 == seg_2:
        return False
    return True


def _angle3_eq_is_nontrivial(dep_graph: Any, names: tuple[str, ...]) -> bool:
    """Reject same three-point angle aliases before expensive probing."""

    if len(names) != 6:
        return False
    a, b, c, d, e, f = names
    if len({a, b, c}) < 3 or len({d, e, f}) < 3:
        return False
    angle_system = dep_graph.ar.angle3_system
    return angle_system.canonical_names(a, b, c) != angle_system.canonical_names(d, e, f)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return str(value)


def enumerate_cong_candidates(dep_graph: Any) -> tuple[tuple[str, ...], ...]:
    """Return the existing numerical cong cache in deterministic order."""

    candidates: set[tuple[str, ...]] = set()
    for candidate in dep_graph.numerical_checked_cong:
        tokens = tuple(str(token) for token in candidate)
        if len(tokens) == 4:
            tokens = ("cong",) + tokens
        elif len(tokens) == 5 and tokens[0] == "cong":
            tokens = tokens
        else:
            continue
        goal = Statement.from_tokens(tokens, dep_graph)
        if goal is None:
            continue
        normalized = tuple(p.name for p in goal.args[:4])
        if _cong_is_nontrivial(normalized):
            candidates.add(("cong",) + normalized)
    return tuple(sorted(candidates))


def enumerate_angle3_eq_candidates(dep_graph: Any) -> tuple[tuple[str, ...], ...]:
    """Return normalized numerical three-point-angle equalities."""

    candidates: set[tuple[str, ...]] = set()
    for candidate in dep_graph.numerical_checked_angle3_eq:
        tokens = tuple(str(token) for token in candidate)
        if len(tokens) == 6:
            if _angle3_eq_is_nontrivial(dep_graph, tokens):
                candidates.add(("angle3_eq",) + tokens)
        elif len(tokens) == 7 and tokens[0] == "angle3_eq":
            names = tokens[1:]
            if _angle3_eq_is_nontrivial(dep_graph, names):
                candidates.add(tokens)
    return tuple(sorted(candidates))


def enumerate_eqratio_candidates(dep_graph: Any) -> tuple[tuple[str, ...], ...]:
    """Return normalized numerical equal-ratio candidates."""

    candidates: set[tuple[str, ...]] = set()
    points = dep_graph.symbols_graph.nodes_of_type(Point)
    point_names = {point.name for point in points}
    for candidate in dep_graph.numerical_checked_eqratio:
        raw = tuple(candidate)
        if len(raw) == 9 and str(raw[0]) == "eqratio":
            raw = raw[1:]
        if len(raw) != 8:
            continue

        # geometry.findeq() returns point-list indices for eqratio.  Keep that
        # native cache representation intact for the base C++ theorem matcher,
        # but translate it to existing point names before constructing a goal.
        # Treating the indices as strings would make Statement.from_tokens()
        # create bogus Point nodes named "0", "1", ... with no ``num``.
        if all(isinstance(token, int) and not isinstance(token, bool) for token in raw):
            indices = tuple(int(token) for token in raw)
            if any(index < 0 or index >= len(points) for index in indices):
                continue
            names = tuple(points[index].name for index in indices)
        else:
            names = tuple(str(token) for token in raw)
            # Candidate enumeration must be read-only.  Reject malformed cache
            # rows instead of allowing predicate parsing to create new points.
            if any(name not in point_names for name in names):
                continue

        tokens = ("eqratio",) + names
        goal = Statement.from_tokens(tokens, dep_graph)
        if goal is not None:
            normalized = tuple(p.name for p in goal.args[:8])
            if _eqratio_is_nontrivial(normalized):
                candidates.add(("eqratio",) + normalized)
    return tuple(sorted(candidates))


def _perp_has_shared_vertex(dep_graph: Any, tokens: tuple[str, ...]) -> bool:
    goal = Statement.from_tokens(tokens, dep_graph)
    if goal is None or len(goal.args) < 4:
        return False
    a, b, c, d = goal.args[:4]
    common = {a.name, b.name} & {c.name, d.name}
    if len(common) != 1:
        return False
    (vertex,) = tuple(common)
    first = a.name if b.name == vertex else b.name
    second = c.name if d.name == vertex else d.name
    return len({first, vertex, second}) == 3


def enumerate_perp_candidates(dep_graph: Any) -> tuple[tuple[str, ...], ...]:
    """Return perpendicular candidates that have a strict three-point angle."""

    candidates: set[tuple[str, ...]] = set()
    for candidate in dep_graph.numerical_checked_perp:
        raw = tuple(str(token) for token in candidate)
        if len(raw) == 4:
            tokens = ("perp",) + raw
        elif len(raw) == 5 and raw[0] == "perp":
            tokens = raw
        else:
            continue
        if _perp_has_shared_vertex(dep_graph, tokens):
            goal = Statement.from_tokens(tokens, dep_graph)
            if goal is not None:
                candidates.add(("perp",) + tuple(p.name for p in goal.args[:4]))
    return tuple(sorted(candidates))


def enumerate_generation_candidates(dep_graph: Any) -> tuple[tuple[str, ...], ...]:
    """Return all directly queried candidate predicates in deterministic order."""

    return tuple(
        sorted(
            set(enumerate_cong_candidates(dep_graph))
            | set(enumerate_angle3_eq_candidates(dep_graph))
            | set(enumerate_eqratio_candidates(dep_graph))
            | set(enumerate_perp_candidates(dep_graph))
        )
    )


def _default_probe_config(proof_state: Any) -> dict[str, Any]:
    return {
        "numeric_debug": True,
        "numeric_use_sympy": True,
        "numeric_writeback": False,
        "numeric_symbolic_feedback": False,
        "llm_include_premises": True,
        "use_visual_segments": bool(proof_state.dep_graph.use_visual_segments),
        "length_closure_message_passing": True,
        "length_closure_residual_solve": True,
        "length_closure_residual_global_solve": False,
        "length_closure_residual_relative_substitution": True,
        "length_closure_residual_relative_max_vars": 3,
        "length_closure_residual_relative_max_queries": 24,
        "angle_local_split_rounds": 1,
        "angle_closure_allow_numeric_topology": True,
        "angle_closure_allow_numeric_local_split": True,
        "angle_closure_allow_numeric_angle_bridge": False,
    }


def _result_from_invalid(
    tokens: tuple[str, ...],
    reason: str,
    before: str,
    after: str,
) -> CandidateProbeResult:
    return CandidateProbeResult(
        candidate_tokens=tokens,
        status=CandidateStatus.INVALID,
        target_expr=None,
        state_fingerprint_before=before,
        state_fingerprint_after=after,
        debug={"reason": reason},
    )


def _changed_fingerprint_sections(before: Any, after: Any) -> tuple[str, ...]:
    keys = set(before.payload) | set(after.payload)
    return tuple(
        sorted(key for key in keys if before.payload.get(key) != after.payload.get(key))
    )


def probe_length_candidate(
    proof_state: Any,
    candidate_tokens: Iterable[str],
    *,
    config: dict[str, Any] | None = None,
    require_numerical_check: bool = True,
    equation_context: ProbeEquationContext | None = None,
) -> CandidateProbeResult:
    """Classify one cong or eqratio candidate in a private length workspace."""

    tokens = tuple(str(token) for token in candidate_tokens)
    initial = proof_state_fingerprint(proof_state)
    expected_size = {"cong": 5, "eqratio": 9}.get(tokens[0] if tokens else "")
    if expected_size is None or len(tokens) != expected_size:
        final = proof_state_fingerprint(proof_state)
        return _result_from_invalid(
            tokens, "unsupported_candidate_tokens", initial.digest, final.digest
        )

    goal = Statement.from_tokens(tokens, proof_state.dep_graph)
    if goal is None:
        final = proof_state_fingerprint(proof_state)
        return _result_from_invalid(
            tokens, "candidate_parse_failed", initial.digest, final.digest
        )
    if require_numerical_check:
        try:
            numerical_ok = goal.check_numerical()
        except Exception as exc:
            final = proof_state_fingerprint(proof_state)
            return _result_from_invalid(
                tokens,
                f"numerical_check_error:{type(exc).__name__}",
                initial.digest,
                final.digest,
            )
        if not numerical_ok:
            final = proof_state_fingerprint(proof_state)
            return _result_from_invalid(
                tokens, "numerical_check_failed", initial.digest, final.digest
            )

    # Statement parsing and numerical memoization are input preparation, not a
    # closure effect.  Freeze S_i immediately before the isolated query.
    before = proof_state_fingerprint(proof_state)
    target = build_length_target(goal, proof_state.dep_graph)
    target_expr = str(target.expr) if target is not None else None

    if goal in proof_state.dep_graph.hyper_graph:
        after = proof_state_fingerprint(proof_state)
        return CandidateProbeResult(
            candidate_tokens=tokens,
            status=CandidateStatus.DUPLICATE,
            target_expr=target_expr,
            matching_original_equations=(goal.to_str(),),
            state_fingerprint_before=before.digest,
            state_fingerprint_after=after.digest,
            debug={"duplicate_reason": "candidate_already_in_dependency_graph"},
        )

    fast_result, fast_debug = _fast_global_length_probe(
        tokens=tokens,
        target=target,
        context=equation_context,
        before=before.digest,
    )
    if fast_result is not None:
        after = proof_state_fingerprint(proof_state)
        if before.digest != after.digest:
            raise RuntimeError(
                "global candidate probe mutated the frozen ProofState: "
                f"before={before.digest} after={after.digest}"
            )
        return fast_result
    if fast_debug:
        fast_debug["fallback_after_fast_probe"] = True
    elif equation_context is not None:
        fast_debug = {
            "fast_probe_attempted": False,
            "fast_probe_method": "global_formula_affine_query",
            "fast_probe_solved": False,
            "fast_probe_reason": "unsupported_target_or_missing_context",
            "fast_probe_context": equation_context.debug,
            "fallback_after_fast_probe": True,
        }

    workspace = CandidateWorkspace.from_proof_state(proof_state, tokens)
    workspace_proof = workspace.proof_view(proof_state)
    workspace_goal = Statement.from_tokens(tokens, workspace.dep_graph)
    if workspace_goal is None:
        after = proof_state_fingerprint(proof_state)
        return _result_from_invalid(
            tokens, "workspace_candidate_parse_failed", before.digest, after.digest
        )
    effective_config = _default_probe_config(proof_state)
    effective_config.update(config or {})
    effective_config["numeric_writeback"] = False
    effective_config["numeric_symbolic_feedback"] = False
    effective_config["use_visual_segments"] = bool(
        proof_state.dep_graph.use_visual_segments
    )
    solver = NumericGoalSolver(
        proof_state=workspace_proof,
        problem="gen_newclid_candidate_probe",
        goals=[workspace_goal],
        config=effective_config,
    )
    relevant_names = solver._collect_relevant_point_names(workspace_goal)
    closure = run_length_closure(
        LengthClosureContext(
            goal=workspace_goal,
            solver=solver,
            proof_state=workspace_proof,
            dep_graph=workspace.dep_graph,
            relevant_names=relevant_names,
            config=effective_config,
            debug_enabled=True,
            algebraic_manipulator=workspace.ar,
            query_dep_graph=workspace.dep_graph,
            allow_graph_writes=False,
            reject_direct_relation=True,
        )
    )
    after = proof_state_fingerprint(proof_state)
    if before.digest != after.digest:
        changed_sections = _changed_fingerprint_sections(before, after)
        raise RuntimeError(
            "candidate probe mutated the frozen ProofState: "
            f"before={before.digest} after={after.digest} "
            f"changed_sections={changed_sections}"
        )

    debug = dict(closure.debug)
    debug.update(fast_debug)
    if debug.get("candidate_status") == "duplicate":
        status = CandidateStatus.DUPLICATE
    elif closure.solved and closure.relation_proved:
        status = CandidateStatus.PROVED
    else:
        status = CandidateStatus.UNPROVED
    if (
        debug.get("fallback_after_fast_probe")
        and not debug.get("fast_probe_solved")
        and status == CandidateStatus.PROVED
    ):
        debug["fast_probe_failed_but_fallback_proved"] = True

    support_metadata = debug.get("support_equation_metadata") or []
    support_equations = tuple(
        str(row.get("equation"))
        for row in support_metadata
        if isinstance(row, dict) and row.get("equation")
    )
    if status == CandidateStatus.PROVED and not support_equations:
        support_equations = tuple(str(eq) for eq in debug.get("original_equations") or ())
    dependency = closure.dependency
    support_dependencies = tuple(
        sorted(
            statement.to_str()
            for statement in getattr(dependency, "why", tuple())
        )
    )
    return CandidateProbeResult(
        candidate_tokens=tokens,
        status=status,
        target_expr=str(debug.get("target_expr") or target_expr),
        original_equations=tuple(str(eq) for eq in debug.get("original_equations") or ()),
        original_equation_fingerprints=tuple(
            str(item) for item in debug.get("original_equation_fingerprints") or ()
        ),
        matching_original_equations=tuple(
            str(eq) for eq in debug.get("matching_original_equations") or ()
        ),
        support_equations=support_equations,
        support_dependencies=support_dependencies,
        state_fingerprint_before=before.digest,
        state_fingerprint_after=after.digest,
        debug=debug,
    )


def probe_cong_candidate(
    proof_state: Any,
    candidate_tokens: Iterable[str],
    *,
    config: dict[str, Any] | None = None,
    require_numerical_check: bool = True,
    equation_context: ProbeEquationContext | None = None,
) -> CandidateProbeResult:
    return probe_length_candidate(
        proof_state,
        candidate_tokens,
        config=config,
        require_numerical_check=require_numerical_check,
        equation_context=equation_context,
    )


def probe_eqratio_candidate(
    proof_state: Any,
    candidate_tokens: Iterable[str],
    *,
    config: dict[str, Any] | None = None,
    require_numerical_check: bool = True,
    equation_context: ProbeEquationContext | None = None,
) -> CandidateProbeResult:
    return probe_length_candidate(
        proof_state,
        candidate_tokens,
        config=config,
        require_numerical_check=require_numerical_check,
        equation_context=equation_context,
    )


def probe_angle_candidate(
    proof_state: Any,
    candidate_tokens: Iterable[str],
    *,
    config: dict[str, Any] | None = None,
    require_numerical_check: bool = True,
    allow_existing_goal: bool = False,
) -> CandidateProbeResult:
    """Probe an angle3_eq or shared-vertex perp in a private angle system."""

    tokens = tuple(str(token) for token in candidate_tokens)
    initial = proof_state_fingerprint(proof_state)
    expected_size = 7 if tokens and tokens[0] == "angle3_eq" else 5
    if (
        not tokens
        or tokens[0] not in {"angle3_eq", "perp"}
        or len(tokens) != expected_size
    ):
        final = proof_state_fingerprint(proof_state)
        return _result_from_invalid(
            tokens, "unsupported_candidate_tokens", initial.digest, final.digest
        )

    goal = Statement.from_tokens(tokens, proof_state.dep_graph)
    if goal is None:
        final = proof_state_fingerprint(proof_state)
        return _result_from_invalid(
            tokens, "candidate_parse_failed", initial.digest, final.digest
        )
    if require_numerical_check:
        try:
            numerical_ok = goal.check_numerical()
        except Exception as exc:
            final = proof_state_fingerprint(proof_state)
            return _result_from_invalid(
                tokens,
                f"numerical_check_error:{type(exc).__name__}",
                initial.digest,
                final.digest,
            )
        if not numerical_ok:
            final = proof_state_fingerprint(proof_state)
            return _result_from_invalid(
                tokens, "numerical_check_failed", initial.digest, final.digest
            )

    before = proof_state_fingerprint(proof_state)
    workspace = CandidateWorkspace.from_proof_state(proof_state, tokens)
    # Auditing a fact that DDAR has already materialized must not use that
    # fact itself as an input equation.  The shallow workspace copy normally
    # shares the graph mapping, so detach it before removing the queried goal.
    # This is intentionally local to the probe and never mutates the proof.
    if allow_existing_goal:
        workspace.dep_graph.hyper_graph = dict(workspace.dep_graph.hyper_graph)
    workspace_proof = workspace.proof_view(proof_state)
    workspace_goal = Statement.from_tokens(tokens, workspace.dep_graph)
    if workspace_goal is None:
        after = proof_state_fingerprint(proof_state)
        return _result_from_invalid(
            tokens, "workspace_candidate_parse_failed", before.digest, after.digest
        )
    effective_config = _default_probe_config(proof_state)
    effective_config.update(config or {})
    effective_config["numeric_writeback"] = False
    effective_config["numeric_symbolic_feedback"] = False
    effective_config["use_visual_segments"] = bool(
        proof_state.dep_graph.use_visual_segments
    )
    solver = NumericGoalSolver(
        proof_state=workspace_proof,
        problem="gen_newclid_candidate_probe",
        goals=[workspace_goal],
        config=effective_config,
    )
    relevant_names = solver._collect_relevant_point_names(workspace_goal)
    ctx = AngleClosureContext(
        goal=workspace_goal,
        solver=solver,
        proof_state=workspace_proof,
        dep_graph=workspace.dep_graph,
        relevant_names=relevant_names,
        config=effective_config,
        debug_enabled=True,
        allow_graph_writes=False,
    )
    target = build_angle_target(ctx)
    target_expr = str(target.expr) if target is not None else None
    if target is None:
        after = proof_state_fingerprint(proof_state)
        return _result_from_invalid(
            tokens,
            "perp_cannot_resolve_to_three_point_angle",
            before.digest,
            after.digest,
        )

    if goal in proof_state.dep_graph.hyper_graph and not allow_existing_goal:
        after = proof_state_fingerprint(proof_state)
        return CandidateProbeResult(
            candidate_tokens=tokens,
            status=CandidateStatus.DUPLICATE,
            target_expr=target_expr,
            matching_original_equations=(goal.to_str(),),
            state_fingerprint_before=before.digest,
            state_fingerprint_after=after.digest,
            debug={"duplicate_reason": "candidate_already_in_dependency_graph"},
        )

    if allow_existing_goal:
        workspace.dep_graph.hyper_graph.pop(workspace_goal, None)

    closure = run_angle_closure(ctx)
    after = proof_state_fingerprint(proof_state)
    if before.digest != after.digest:
        raise RuntimeError(
            "angle candidate probe mutated the frozen ProofState: "
            f"before={before.digest} after={after.digest}"
        )

    debug = dict(closure.debug)
    if debug.get("candidate_status") == "duplicate":
        status = CandidateStatus.DUPLICATE
    elif closure.solved and closure.relation_proved:
        status = CandidateStatus.PROVED
    else:
        status = CandidateStatus.UNPROVED

    support_metadata = debug.get("support_equation_metadata") or []
    support_equations = tuple(
        str(row.get("equation"))
        for row in support_metadata
        if isinstance(row, dict) and row.get("equation")
    )
    if status == CandidateStatus.PROVED and not support_equations:
        support_equations = tuple(
            str(eq) for eq in debug.get("original_equations") or ()
        )
    support_dependencies = tuple(
        sorted(statement.to_str() for statement in closure.dependencies)
    )
    return CandidateProbeResult(
        candidate_tokens=tokens,
        status=status,
        target_expr=str(debug.get("target_expr") or target_expr),
        original_equations=tuple(
            str(eq) for eq in debug.get("original_equations") or ()
        ),
        original_equation_fingerprints=tuple(
            str(item)
            for item in debug.get("original_equation_fingerprints") or ()
        ),
        matching_original_equations=tuple(
            str(eq) for eq in debug.get("matching_original_equations") or ()
        ),
        support_equations=support_equations,
        support_dependencies=support_dependencies,
        state_fingerprint_before=before.digest,
        state_fingerprint_after=after.digest,
        debug=debug,
    )


def probe_candidate(
    proof_state: Any,
    candidate_tokens: Iterable[str],
    *,
    config: dict[str, Any] | None = None,
    require_numerical_check: bool = True,
    equation_context: ProbeEquationContext | None = None,
) -> CandidateProbeResult:
    """Dispatch one supported generation candidate to its base-parity closure."""

    tokens = tuple(str(token) for token in candidate_tokens)
    if tokens and tokens[0] in {"cong", "eqratio"}:
        return probe_length_candidate(
            proof_state,
            tokens,
            config=config,
            require_numerical_check=require_numerical_check,
            equation_context=equation_context,
        )
    return probe_angle_candidate(
        proof_state,
        tokens,
        config=config,
        require_numerical_check=require_numerical_check,
    )
