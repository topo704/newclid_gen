"""Multi-round compute closure on a fixed proof state.

This module does not mutate DDAR.  It repeatedly propagates the already-built
single-domain and cross-domain formula pools over one shared constant table, and
keeps an event DAG so generated A/B samples can use multiple prerequisite goals.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from newclid.algebraic_reasoning.affine_system import AffineEquationSystem
from newclid.algebraic_reasoning.equation_record import EquationRecord
from newclid.algebraic_reasoning.equation_record import equation_fingerprint
from newclid.algebraic_reasoning.formula_symbols import trig_symbol
from newclid.data_generation.compute_intervention import (
    ComputeInterventionResult,
    _canonicalize_candidate,
    _constant_names,
    _event_ancestors,
    _expand_angle_trig_constants,
    _select_minimal_candidates,
    _special_angle_from_values,
    _trig_lift_map,
)
from newclid.data_generation.compute_propagation import (
    PropagationResult,
    _equation_substitutions,
    _solve_single_symbol,
)
from newclid.data_generation.compute_state import ComputeDiscoveryState
from newclid.data_generation.compute_symbol_map import (
    domain_for_symbol,
    goal_for_symbol,
    symbol_name,
)
from newclid.data_generation.compute_types import (
    ComputeCandidate,
    ComputeGoalSpec,
    ConstantSource,
    ConstantEvent,
    FormulaInstance,
    FormulaPool,
    KnownConstant,
    relative_fact_id,
)
from newclid.predicates.trig_constants import (
    angle_from_cos_expr,
    angle_from_sin_expr,
    angle_from_tan_expr,
    maybe_rational,
)

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


# Proof planning must remain bounded.  The numerical closure still keeps one
# value per symbol, while candidate planning may inspect a small set of
# alternative witnesses for the same value.  A fixed cap prevents the
# formula-pool cross product from turning into full path enumeration.
_MAX_PROOF_VARIANTS = 8

# Keep a small Pareto frontier for each teaching goal.  The numerical closure
# still commits one value per symbol; only the proof planner retains
# alternatives.  This is deliberately fixed-size so the planner cannot turn
# into a path enumerator when a formula pool contains many equivalent
# witnesses.
_MAX_PLAN_ALTERNATIVES = 4


@dataclass(frozen=True)
class _FormulaSolve:
    formula_id: str
    target: Any
    value: Any
    support_event_ids: tuple[str, ...]
    support_formula_ids: tuple[str, ...]
    known_names_before: tuple[str, ...]
    effective_input_symbols: tuple[str, ...]
    presentation_evidence: tuple[dict[str, Any], ...] = ()
    semantic_steps: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class _AngleRelation:
    left: Any
    right: Any
    relation: str
    formula_id: str


@dataclass(frozen=True)
class _BestPlanEntry:
    candidate: ComputeCandidate
    goal_key: tuple[Any, ...]
    target_symbol: str
    parent_candidate_ids: tuple[str, ...]
    depth: int
    edge_cost: tuple[Any, ...]
    total_cost: tuple[Any, ...]


def _debug_string(value: Any) -> str:
    try:
        return str(value)
    except Exception:
        return repr(value)


def _values_equal(left: Any, right: Any) -> bool:
    """Robust exact/numeric equality for bounded certificate validation."""

    if sp is None:
        return left == right
    try:
        return bool(sp.simplify(left - right) == 0)
    except Exception:
        pass
    try:
        return bool(abs(sp.N(left - right, 50)) < sp.Float("1e-40"))
    except Exception:
        return left == right


def _dump_length_linearized_debug(payload: Mapping[str, Any]) -> None:
    debug_dir = os.environ.get("GENESISGEO_LENGTH_LINEARIZED_DEBUG_DIR")
    if not debug_dir:
        return
    try:
        path = Path(debug_dir)
        path.mkdir(parents=True, exist_ok=True)
        row = {
            "time": time.time(),
            **dict(payload),
        }
        with (path / "length_linearized_debug.jsonl").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    except Exception:
        return


def _known_by_name(constants: Mapping[Any, KnownConstant]) -> dict[str, KnownConstant]:
    return {symbol_name(symbol): constant for symbol, constant in constants.items()}


def _is_angle_symbol(symbol: Any) -> bool:
    name = symbol_name(symbol)
    return name.startswith("ANG3__") or name.startswith("ANGLE3__")


def _angle_symbol_from_names(a: str, b: str, c: str) -> Any:
    if sp is None:
        raise RuntimeError("sympy is required for compute closure")
    return sp.Symbol(f"ANG3__{a}__{b}__{c}", real=True)


def _angle_parts(symbol: Any) -> tuple[str, str, str] | None:
    parts = symbol_name(symbol).split("__")
    if len(parts) == 4 and parts[0] in {"ANG3", "ANGLE3"}:
        return parts[1], parts[2], parts[3]
    return None


def _is_local_angle3_supp_record(record: Any, free_symbols: Iterable[Any]) -> bool:
    """Whether an ``angle3_supp`` record is a local linear-pair relation.

    ``Angle3Supp`` is algebraically permissive: it can represent any two
    angle measures that add up to pi.  Compute teaching, however, may use it
    as a one-step formula only when the relation has the shape of a linear
    pair: one vertex, one common ray, and two remaining rays.  The remaining
    opposite-ray witness is supplied by the originating topology bridge.
    This structural gate prevents legacy algebraic feedback such as
    ``angle3_supp BOC CAO`` from becoming a candidate formula.
    """

    if str(getattr(record, "source_rule", "")) != "angle3_supp":
        return True
    parts = [
        parsed
        for parsed in (_angle_parts(symbol) for symbol in free_symbols)
        if parsed is not None
    ]
    if len(parts) != 2:
        return False
    (left_a, left_vertex, left_c), (right_a, right_vertex, right_c) = parts
    if left_vertex != right_vertex:
        return False
    common = {left_a, left_c} & {right_a, right_c}
    if len(common) != 1:
        return False
    left_outer = next(iter({left_a, left_c} - common))
    right_outer = next(iter({right_a, right_c} - common))
    dependencies = tuple(getattr(record, "dependencies", ()) or ())
    dep_graph = getattr(dependencies[0], "dep_graph", None) if dependencies else None
    if dep_graph is None:
        return False
    try:
        from newclid.statement import Statement

        opposite = Statement.from_tokens(
            ("opp_ray", left_outer, left_vertex, right_outer), dep_graph
        )
        return opposite is not None and opposite.check()
    except Exception:
        return False


def _is_replay_safe_angle_record(record: Any, free_symbols: Iterable[Any]) -> bool:
    """Whether an angle record may participate in replay-backed teaching.

    ``global_angle_split_numeric`` is inferred from the metric sketch and
    visible rays.  It is useful as an internal discovery hint, but the
    interactive symbolic solver does not own a corresponding certified
    symbolic angle-partition rule.  Never use it to derive a teaching action
    or to classify a value as initially replayable.
    """

    source_rule = str(getattr(record, "source_rule", "") or "")
    canonical_key = str(getattr(record, "canonical_key", "") or "")
    if (
        source_rule == "global_angle_split_numeric"
        or "global_angle_split_numeric" in canonical_key
    ):
        return False
    return _is_local_angle3_supp_record(record, free_symbols)


def _trig_parts(symbol: Any) -> tuple[str, str, str, str] | None:
    parts = symbol_name(symbol).split("__")
    if len(parts) == 4 and parts[0] in {"SIN", "COS", "TAN"}:
        return parts[0].lower(), parts[1], parts[2], parts[3]
    return None


def _formula_name(formula_id: str | None) -> str:
    return (formula_id or "").split(":", 1)[0]


def _angle_formula_id(record: Any) -> str:
    key = getattr(record, "canonical_key", None)
    if key:
        return f"angle3_topology:{key}"
    equation = getattr(record, "eq", record)
    normalized = equation_fingerprint(equation) if sp is not None else str(equation)
    digest = hashlib.sha256(f"angle3_topology|{normalized}".encode("utf-8")).hexdigest()[:16]
    return f"angle3_topology:{digest}"


def _angle_relation_proof_bundle(record: Any) -> dict[str, Any]:
    """Serialize a compact, auditable proof certificate for an angle relation.

    The angle algebra system stores every relation as an affine equation.  That
    representation is ideal for solving, but it erases whether an equality
    came from an isosceles theorem, a ray alias, or generic elimination.  Keep
    the DDAR dependency tree as *structural* evidence: it is rendered as one
    concise sentence and never inflated into compute-chain nodes.
    """

    source_rule = str(getattr(record, "source_rule", "") or "")
    if source_rule not in {"angle3_eq", "angle3_supp"}:
        return {}
    dependencies = tuple(getattr(record, "dependencies", ()) or ())
    statement = dependencies[0] if dependencies else None
    if statement is None:
        return {}

    def visit(item: Any, *, depth: int, seen: set[str]) -> dict[str, Any]:
        text = str(getattr(item, "to_str", lambda: str(item))())
        if not text:
            text = str(item)
        if depth <= 0 or text in seen:
            return {"statement": text}
        seen.add(text)
        graph = getattr(item, "dep_graph", None)
        try:
            dependency = (
                getattr(graph, "hyper_graph", {}).get(item)
                if graph is not None
                else None
            )
        except TypeError:
            # Lightweight unit-test records can carry an unhashable stand-in
            # statement.  They have no DDAR provenance to serialize.
            dependency = None
        if dependency is None:
            return {"statement": text}
        reason = str(getattr(dependency, "reason", "") or "")
        return {
            "statement": text,
            "reason": reason,
            "premises": [visit(child, depth=depth - 1, seen=seen) for child in getattr(dependency, "why", ())],
        }

    root = visit(statement, depth=3, seen=set())
    reason = str(root.get("reason") or "")
    if "topology_alias" in reason or "same_ray_to_angle_alias" in reason:
        relation_kind = "topology_angle_alias"
    elif "opp_ray_to_angle_alias" in reason:
        relation_kind = "opposite_ray_angle_alias"
    elif "eqangle_to_angle3_relation" in reason:
        relation_kind = "theorem_angle_equality"
    elif reason == "Premise":
        relation_kind = "premise_angle_equality"
    else:
        relation_kind = "derived_affine_relation"
    return {
        "relation_kind": relation_kind,
        "conclusion": root.get("statement"),
        "proof": root,
    }


def _angle_formula_pool(records: Iterable[Any]) -> FormulaPool:
    pool = FormulaPool()
    for record in records:
        equation = getattr(record, "eq", record)
        if sp is None or equation in (True, False, sp.true, sp.false):
            continue
        free_symbols = tuple(
            sorted(getattr(record, "free_symbols", None) or equation.free_symbols, key=symbol_name)
        )
        # A non-local supplementary relation is a compound algebraic result,
        # not a direct teaching formula.  Keep it available in the underlying
        # affine solver, but exclude it from the formula pool used to create
        # A/B candidates and natural-language reasoning.
        if not _is_replay_safe_angle_record(record, free_symbols):
            continue
        proof_bundle = _angle_relation_proof_bundle(record)
        pool.add(
            FormulaInstance(
                formula_id=_angle_formula_id(record),
                formula_name=str(getattr(record, "source_rule", "angle3_topology")),
                equation=equation,
                formula_domain="angle3",
                symbols=free_symbols,
                structural_dependencies=tuple(
                    str(item) for item in getattr(record, "source_predicates", ()) or ()
                ),
                source_statements=tuple(
                    str(item) for item in getattr(record, "dependencies", ()) or ()
                ),
                allowed_output_domains=("angle3",),
                metadata={
                    "kind": str(getattr(record, "kind", "angle3_affine")),
                    "angle_relation_kind": (
                        "local_linear_pair"
                        if str(getattr(record, "source_rule", "")) == "angle3_supp"
                        else str(proof_bundle.get("relation_kind") or "derived_affine_relation")
                    ),
                    "structural_proof_bundle": proof_bundle,
                },
            )
        )
    return pool


def build_angle_formula_pool(records: Iterable[Any]) -> FormulaPool:
    """Expose the canonical Angle3 pool used by closure and state snapshots."""

    return _angle_formula_pool(records)


def _angle_relations(angle_pool: FormulaPool) -> tuple[_AngleRelation, ...]:
    if sp is None:
        return ()
    relations: list[_AngleRelation] = []
    for formula_id, instance in angle_pool.instances.items():
        symbols = tuple(sorted(instance.equation.free_symbols, key=symbol_name))
        if len(symbols) != 2 or not all(_is_angle_symbol(symbol) for symbol in symbols):
            continue
        left, right = symbols
        try:
            delta = sp.expand(instance.equation.lhs - instance.equation.rhs)
            poly = sp.Poly(delta, left, right)
        except Exception:
            continue
        if poly.total_degree() > 1:
            continue
        coeff_left = sp.simplify(poly.coeff_monomial(left))
        coeff_right = sp.simplify(poly.coeff_monomial(right))
        const = sp.simplify(poly.coeff_monomial(1))
        if const == 0 and (
            (coeff_left == 1 and coeff_right == -1)
            or (coeff_left == -1 and coeff_right == 1)
        ):
            relations.append(
                _AngleRelation(
                    left=left,
                    right=right,
                    relation="eq",
                    formula_id=formula_id,
                )
            )
        elif (
            coeff_left == 1
            and coeff_right == 1
            and const == -1
        ) or (
            coeff_left == -1
            and coeff_right == -1
            and const == 1
        ):
            relations.append(
                _AngleRelation(
                    left=left,
                    right=right,
                    relation="supp",
                    formula_id=formula_id,
                )
            )
    return tuple(relations)


def _add_constant_event(
    *,
    constants: dict[Any, KnownConstant],
    events: list[ConstantEvent],
    event_by_symbol: dict[str, ConstantEvent],
    symbol: Any,
    value: Any,
    domain: str,
    round_index: int,
    witness_formula_id: str,
    support_event_ids: tuple[str, ...] = (),
    support_formula_ids: tuple[str, ...] = (),
    known_names_before: tuple[str, ...] = (),
    effective_input_symbols: tuple[str, ...] = (),
    materialization_input_symbols: tuple[str, ...] | None = None,
    teaching_input_symbols: tuple[str, ...] | None = None,
    structural_proof_bundle: Mapping[str, Any] | None = None,
    presentation_evidence: tuple[dict[str, Any], ...] = (),
    linearization_trace: tuple[dict[str, Any], ...] = (),
    semantic_steps: tuple[dict[str, Any], ...] = (),
    source: ConstantSource = "discovery",
) -> bool:
    if sp is None:
        return False
    target_name = symbol_name(symbol)
    if target_name in _known_by_name(constants):
        return False
    goal = goal_for_symbol(symbol)
    constant = KnownConstant(
        symbol=symbol,
        value=sp.simplify(value),
        domain=domain,  # type: ignore[arg-type]
        source=source,
        compute_goal=goal.display if goal is not None else None,
        provenance_ids=(witness_formula_id,),
    )
    constants[symbol] = constant
    if materialization_input_symbols is None:
        materialization_input_symbols = effective_input_symbols
    if teaching_input_symbols is None:
        teaching_input_symbols = effective_input_symbols
    if structural_proof_bundle is None:
        structural_proof_bundle = {}
        for evidence in presentation_evidence:
            metadata = evidence.get("metadata") if isinstance(evidence, Mapping) else None
            if not isinstance(metadata, Mapping):
                continue
            for key in ("structural_proof_bundle", "ddar_proof_bundle"):
                bundle = metadata.get(key)
                if isinstance(bundle, Mapping) and bundle:
                    structural_proof_bundle = dict(bundle)
                    break
            if structural_proof_bundle:
                break
        if not structural_proof_bundle:
            for trace in linearization_trace:
                if not isinstance(trace, Mapping):
                    continue
                bundle = trace.get("ddar_proof_bundle")
                if isinstance(bundle, Mapping) and bundle:
                    structural_proof_bundle = dict(bundle)
                    break
    event = ConstantEvent(
        event_id=f"closure:{round_index:02d}:{len(events) + 1:04d}:{target_name}",
        constant=constant,
        branch="closure",
        round_index=round_index,
        witness_formula_id=witness_formula_id,
        support_event_ids=tuple(sorted(set(support_event_ids))),
        support_formula_ids=tuple(sorted(set(support_formula_ids))),
        known_names_before=known_names_before,
        effective_input_symbols=effective_input_symbols,
        materialization_input_symbols=tuple(sorted(set(materialization_input_symbols))),
        teaching_input_symbols=tuple(sorted(set(teaching_input_symbols))),
        structural_proof_bundle=dict(structural_proof_bundle),
        presentation_evidence=presentation_evidence,
        linearization_trace=linearization_trace,
        semantic_steps=semantic_steps,
    )
    events.append(event)
    event_by_symbol[target_name] = event
    return True


def _projected_relative_semantic_steps(
    *,
    instance: FormulaInstance,
    target: Any,
    constants: Mapping[Any, KnownConstant],
    relative_facts: tuple[Any, ...],
) -> tuple[dict[str, Any], ...]:
    """Recover semantic direction hidden by a relative-fact substitution.

    The numerical closure is intentionally allowed to substitute a relation
    such as ``BE = DE`` into a formula before solving it.  That is valid for
    arithmetic, but the resulting execution event ``DE`` is not an
    independent Pythagorean conclusion: semantically the formula establishes
    ``BE`` first, followed by the relative transfer to ``DE``.  Record this
    only for that narrow, unambiguous one-symbol projection case; ordinary
    formula events remain compact and unchanged.
    """

    if sp is None:
        return ()
    target_name = symbol_name(target)
    known_names = _known_by_name(constants)
    try:
        constant_substitutions = _equation_substitutions(
            instance.equation,
            constants,
            (),
        )
        native_delta = sp.simplify(
            instance.equation.lhs.subs(constant_substitutions)
            - instance.equation.rhs.subs(constant_substitutions)
        )
    except Exception:
        return ()
    native_unknowns = tuple(
        symbol
        for symbol in sorted(
            getattr(native_delta, "free_symbols", ()),
            key=symbol_name,
        )
        if symbol_name(symbol) not in known_names
    )
    if len(native_unknowns) != 1:
        return ()
    native_output = native_unknowns[0]
    native_name = symbol_name(native_output)
    if native_name == target_name:
        return ()

    transfers: list[Any] = []
    for fact in relative_facts:
        if symbol_name(fact.lhs) != native_name:
            continue
        rhs_names = {
            symbol_name(symbol)
            for symbol in getattr(fact.rhs, "free_symbols", set())
        }
        if rhs_names == {target_name}:
            transfers.append(fact)
    if not transfers:
        return ()
    transfer = min(transfers, key=relative_fact_id)
    formula_inputs = tuple(
        symbol_name(symbol)
        for symbol in sorted(instance.symbols, key=symbol_name)
        if symbol_name(symbol) != native_name
    )
    return (
        {
            "kind": "formula",
            "output_symbol": native_name,
            "input_symbols": list(formula_inputs),
            "formula_id": instance.formula_id,
            "formula_name": instance.formula_name,
            "equation": str(instance.equation),
            "source_statements": list(instance.source_statements),
        },
        {
            "kind": "relative_transfer",
            "output_symbol": target_name,
            "input_symbols": [native_name],
            "formula_id": relative_fact_id(transfer),
            "formula_name": "length_affine",
            "equation": transfer.source_equation,
            "source_statements": list(transfer.support_statements),
        },
    )


def _solve_formula(
    *,
    formula_pool: FormulaPool,
    formula_id: str,
    constants: Mapping[Any, KnownConstant],
    event_by_symbol: Mapping[str, ConstantEvent],
    relative_facts: Iterable[Any],
) -> _FormulaSolve | None:
    if sp is None:
        return None
    instance = formula_pool.instances[formula_id]
    known_names = _known_by_name(constants)
    relative_facts = tuple(relative_facts)
    substitutions = _equation_substitutions(
        instance.equation,
        constants,
        relative_facts,
    )
    equation_names = {symbol_name(symbol) for symbol in instance.equation.free_symbols}
    support_formula_ids = tuple(
        sorted(
            relative_fact_id(fact)
            for fact in relative_facts
            if symbol_name(fact.lhs) in equation_names
            and symbol_name(fact.lhs) not in known_names
        )
    )
    try:
        lhs = sp.simplify(instance.equation.lhs.subs(substitutions))
        rhs = sp.simplify(instance.equation.rhs.subs(substitutions))
        delta = sp.simplify(lhs - rhs)
    except Exception:
        return None
    known_names_before = tuple(sorted(known_names))
    if delta == 0:
        return _FormulaSolve(
            formula_id=formula_id,
            target=None,
            value=None,
            support_event_ids=(),
            support_formula_ids=support_formula_ids,
            known_names_before=known_names_before,
            effective_input_symbols=(),
        )
    if not getattr(delta, "free_symbols", None):
        return None
    unknown = tuple(
        symbol
        for symbol in sorted(delta.free_symbols, key=symbol_name)
        if symbol_name(symbol) not in known_names
    )
    if len(unknown) != 1:
        return None
    target = unknown[0]
    target_domain = domain_for_symbol(target)
    if target_domain is None or target_domain not in instance.allowed_output_domains:
        return None
    value = _solve_single_symbol(sp.Eq(lhs, rhs, evaluate=False), target)
    if value is None:
        return None
    support_event_ids = tuple(
        sorted(
            {
                event_by_symbol[symbol_name(symbol)].event_id
                for symbol in instance.symbols
                if symbol_name(symbol) in event_by_symbol
            }
        )
    )
    effective_input_symbols = tuple(
        symbol_name(symbol)
        for symbol in sorted(instance.symbols, key=symbol_name)
        if symbol != target and symbol_name(symbol) in known_names
    )
    relative_by_id = {
        relative_fact_id(fact): fact
        for fact in relative_facts
    }
    presentation_evidence = (
        instance.to_dict(),
        {
            "evidence_type": "formula_application",
            "known_inputs": [
                constant.to_dict()
                for known_symbol, constant in constants.items()
                if symbol_name(known_symbol) in effective_input_symbols
            ],
            "relative_facts": [
                relative_by_id[identifier].to_dict()
                for identifier in support_formula_ids
                if identifier in relative_by_id
            ],
        },
    )
    semantic_steps = _projected_relative_semantic_steps(
        instance=instance,
        target=target,
        constants=constants,
        relative_facts=relative_facts,
    )
    return _FormulaSolve(
        formula_id=formula_id,
        target=target,
        value=value,
        support_event_ids=support_event_ids,
        support_formula_ids=support_formula_ids,
        known_names_before=known_names_before,
        effective_input_symbols=effective_input_symbols,
        presentation_evidence=presentation_evidence,
        semantic_steps=semantic_steps,
    )


def _is_length_symbol(symbol: Any) -> bool:
    return symbol_name(symbol).startswith("LEN__")


def _is_positive_length_value(value: Any) -> bool:
    if sp is None:
        return False
    try:
        value = sp.simplify(value)
    except Exception:
        return False
    return (
        value not in (sp.nan, sp.zoo, sp.oo, -sp.oo)
        and not getattr(value, "free_symbols", set())
        and value.is_real is not False
        and value.is_positive is True
    )


def _length_affine_delta(equation: Any, substitutions: Mapping[Any, Any]) -> Any | None:
    if sp is None or not hasattr(equation, "lhs") or not hasattr(equation, "rhs"):
        return None
    try:
        lhs = sp.simplify(equation.lhs.subs(substitutions))
        rhs = sp.simplify(equation.rhs.subs(substitutions))
        delta = sp.expand(sp.simplify(lhs - rhs))
    except Exception:
        return None
    if delta == 0:
        return None
    free_symbols = tuple(sorted(getattr(delta, "free_symbols", set()), key=symbol_name))
    if not free_symbols or not all(_is_length_symbol(symbol) for symbol in free_symbols):
        return None
    try:
        poly = sp.Poly(delta, *free_symbols)
    except Exception:
        return None
    if poly.total_degree() <= 1:
        return delta
    if len(free_symbols) != 1:
        return None
    symbol = free_symbols[0]
    try:
        roots = sp.solve(sp.Eq(delta, 0, evaluate=False), symbol)
    except Exception:
        return None
    unique: list[Any] = []
    for root in roots if isinstance(roots, list) else [roots]:
        try:
            value = sp.simplify(sp.nsimplify(root))
        except Exception:
            continue
        if _is_positive_length_value(value) and all(
            sp.simplify(value - seen) != 0 for seen in unique
        ):
            unique.append(value)
    if len(unique) != 1:
        return None
    return sp.expand(symbol - unique[0])


def _make_length_affine_record(
    *,
    delta: Any,
    source_rule: str,
    formula_id: str,
) -> EquationRecord | None:
    if sp is None:
        return None
    free_symbols = tuple(sorted(getattr(delta, "free_symbols", set()), key=symbol_name))
    if not free_symbols or not all(_is_length_symbol(symbol) for symbol in free_symbols):
        return None
    eq = sp.Eq(sp.expand(delta), sp.Integer(0), evaluate=False)
    return EquationRecord(
        eq=eq,
        kind="length_affine",
        source_rule=source_rule,
        source_predicates=("compute_residual_linearization",),
        dependencies=tuple(),
        free_symbols=free_symbols,
        canonical_key=f"compute_residual_linearized::{formula_id}::{sp.srepr(sp.expand(delta))}",
        promoted_from_residual=True,
    )


def _query_affine_expr(
    *,
    affine_deltas: Iterable[Any],
    anchor: Any,
    other: Any,
    known_values: Mapping[Any, Any],
    max_symbols: int,
) -> Any | None:
    if sp is None or anchor == other:
        return None
    rows: list[tuple[Any, tuple[Any, ...]]] = []
    for delta in affine_deltas:
        try:
            reduced = sp.expand(sp.simplify(delta.subs(known_values)))
        except Exception:
            continue
        if reduced == 0:
            continue
        symbols = tuple(sorted(getattr(reduced, "free_symbols", set()), key=symbol_name))
        if not symbols or not all(_is_length_symbol(symbol) for symbol in symbols):
            continue
        try:
            if sp.Poly(reduced, *symbols).total_degree() > 1:
                continue
        except Exception:
            continue
        rows.append((reduced, symbols))
    if not rows:
        return None

    component: set[Any] = {anchor, other}
    changed = True
    while changed:
        changed = False
        if len(component) > max_symbols:
            return None
        for _delta, symbols in rows:
            symbol_set = set(symbols)
            if not (symbol_set & component):
                continue
            before = len(component)
            component.update(symbol_set)
            if len(component) != before:
                changed = True
            if len(component) > max_symbols:
                return None
    if anchor not in component or other not in component:
        return None
    equations = [
        delta
        for delta, symbols in rows
        if set(symbols) <= component and set(symbols) & component
    ]
    solve_symbols = sorted(component - {anchor}, key=symbol_name)
    if other not in solve_symbols:
        return None
    try:
        matrix, rhs = sp.linear_eq_to_matrix(equations, solve_symbols)
        solution_tuple = next(iter(sp.linsolve((matrix, rhs), solve_symbols)))
    except Exception:
        return None
    try:
        expr = sp.simplify(solution_tuple[solve_symbols.index(other)])
    except Exception:
        return None
    if getattr(expr, "free_symbols", set()) - {anchor}:
        return None
    return expr


def _run_length_linearized_affine_step(
    state: ComputeDiscoveryState,
    *,
    constants: dict[Any, KnownConstant],
    events: list[ConstantEvent],
    event_by_symbol: dict[str, ConstantEvent],
    round_index: int,
    source: ConstantSource = "discovery",
    max_symbols: int = 8,
) -> bool:
    if sp is None:
        return False

    known_names = _known_by_name(constants)
    known_values = {
        symbol: constant.value
        for symbol, constant in constants.items()
        if not getattr(constant.value, "free_symbols", set())
    }
    records: dict[str, EquationRecord] = {}
    record_formula_ids: dict[str, set[str]] = {}
    record_event_ids: dict[str, set[str]] = {}
    affine_deltas: list[Any] = []
    formula_index = _build_formula_index(
        state.length_pool,
        state.cross_domain_pool,
        _angle_formula_pool(state.angle_records),
    )
    # Relative facts are executable substitutions, but also carry the source
    # equation and structural statements needed to explain a linear closure to
    # a reader.  Keep an index here so the event can retain that information.
    relative_fact_index = {
        relative_fact_id(fact): fact
        for fact in state.relative_facts
    }

    def add_record(
        record: EquationRecord,
        *,
        formula_ids: Iterable[str] = (),
        event_ids: Iterable[str] = (),
    ) -> None:
        if record.canonical_key not in records:
            records[record.canonical_key] = record
            affine_deltas.append(sp.expand(record.eq.lhs - record.eq.rhs))
        record_formula_ids.setdefault(record.canonical_key, set()).update(formula_ids)
        record_event_ids.setdefault(record.canonical_key, set()).update(event_ids)

    def support_component_keys(target: Any) -> tuple[str, ...]:
        component: set[Any] = {target}
        changed_component = True
        while changed_component:
            changed_component = False
            for record in records.values():
                symbols = {
                    symbol
                    for symbol in getattr(record.eq, "free_symbols", set())
                    if _is_length_symbol(symbol)
                }
                if not symbols or not (symbols & component):
                    continue
                before = len(component)
                component.update(symbols)
                if len(component) != before:
                    changed_component = True
        return tuple(
            sorted(
                key
                for key, record in records.items()
                if {
                    symbol
                    for symbol in getattr(record.eq, "free_symbols", set())
                    if _is_length_symbol(symbol)
                }
                & component
            )
        )

    def record_debug_row(key: str) -> dict[str, Any]:
        record = records[key]
        return {
            "key": key,
            "equation": _debug_string(record.eq),
            "delta": _debug_string(sp.expand(record.eq.lhs - record.eq.rhs)),
            "source_rule": record.source_rule,
            "free_symbols": [
                symbol_name(symbol)
                for symbol in sorted(
                    getattr(record.eq, "free_symbols", set()),
                    key=symbol_name,
                )
            ],
            "formula_ids": sorted(record_formula_ids.get(key, set())),
            "event_ids": sorted(record_event_ids.get(key, set())),
        }

    event_by_id = {event.event_id: event for event in events}

    def is_noisy_right_angle_trig_event(event_id: str) -> bool:
        event = event_by_id.get(event_id)
        if event is None or event.witness_formula_id != "angle_to_trig":
            return False
        goal = event.constant.compute_goal or ""
        if not (
            goal.startswith("sin_compute ")
            or goal.startswith("cos_compute ")
            or goal.startswith("tan_compute ")
        ):
            return False
        try:
            value = sp.simplify(event.constant.value)
        except Exception:
            return False
        return value in {sp.Integer(0), sp.Integer(1), sp.Integer(-1)}

    def support_removal_priority(key: str) -> tuple[int, int, int, int, str]:
        event_ids = record_event_ids.get(key, set())
        formula_ids = record_formula_ids.get(key, set())
        source_rule = records[key].source_rule
        noisy_angle_events = sum(
            1 for event_id in event_ids if is_noisy_right_angle_trig_event(event_id)
        )
        law_of_sines = int(
            "law_of_sines" in source_rule
            or any("law_of_sines" in formula_id for formula_id in formula_ids)
        )
        right_triangle_formula = int(
            "right_triangle" in source_rule
            or any("right_triangle" in formula_id for formula_id in formula_ids)
        )
        return (
            noisy_angle_events,
            law_of_sines,
            len(event_ids),
            -right_triangle_formula,
            key,
        )

    def solved_value_from_keys(target: Any, keys: Iterable[str]) -> Any | None:
        tmp = AffineEquationSystem("compute_discovery_length_linearized_minimal")
        selected = [records[key] for key in keys if key in records]
        if not selected:
            return None
        tmp.bulk_add(selected)
        query = tmp.solve_expr(target, include_support=False)
        value = getattr(query, "value", None)
        if value is None:
            return None
        try:
            return sp.simplify(value)
        except Exception:
            return value

    def values_match(left: Any, right: Any) -> bool:
        try:
            return bool(sp.simplify(left - right) == 0)
        except Exception:
            pass
        try:
            return bool(abs(sp.N(left - right, 50)) < sp.Float("1e-40"))
        except Exception:
            return left == right

    def solved_value_from_single_record_with_current_known(
        target: Any,
        key: str,
        current_known_values: Mapping[Any, Any],
    ) -> Any | None:
        record = records.get(key)
        if record is None:
            return None
        target_name = symbol_name(target)
        known_value_by_name = {
            symbol_name(symbol): value
            for symbol, value in current_known_values.items()
            if symbol_name(symbol) != target_name
        }
        original_delta = record.eq.lhs - record.eq.rhs
        substitutions = {
            symbol: known_value_by_name[symbol_name(symbol)]
            for symbol in getattr(original_delta, "free_symbols", set())
            if symbol_name(symbol) in known_value_by_name
        }
        try:
            delta = sp.expand(
                sp.simplify(original_delta.subs(substitutions))
            )
        except Exception:
            return None
        free_symbols = [
            symbol
            for symbol in getattr(delta, "free_symbols", set())
            if _is_length_symbol(symbol)
        ]
        target_symbols = [
            symbol for symbol in free_symbols if symbol_name(symbol) == target_name
        ]
        other_symbols = [
            symbol for symbol in free_symbols if symbol_name(symbol) != target_name
        ]
        if len(target_symbols) != 1 or other_symbols:
            return None
        target_symbol = target_symbols[0]
        try:
            roots = sp.solve(sp.Eq(delta, 0, evaluate=False), target_symbol)
        except Exception:
            return None
        unique: list[Any] = []
        for root in roots if isinstance(roots, list) else [roots]:
            try:
                solved = sp.simplify(root)
            except Exception:
                continue
            if getattr(solved, "free_symbols", set()):
                continue
            if all(not values_match(solved, seen) for seen in unique):
                unique.append(solved)
        if len(unique) != 1:
            return None
        return unique[0]

    def current_known_direct_support_keys(
        target: Any,
        value: Any,
        *,
        current_known_values: Mapping[Any, Any],
        current_known_names: Mapping[str, KnownConstant],
    ) -> tuple[tuple[str, ...], dict[str, Any]]:
        candidates: list[tuple[tuple[Any, ...], str, Any]] = []

        def known_name_explanation_cost(
            name: str,
            stack: tuple[str, ...] = (),
        ) -> int:
            if name in stack:
                return 1000
            event = event_by_symbol.get(name)
            if event is None:
                return 0
            dependency_names: list[str] = []
            for event_id in event.support_event_ids:
                support = event_by_id.get(event_id)
                if support is not None:
                    dependency_names.append(symbol_name(support.constant.symbol))
            dependency_names.extend(str(symbol) for symbol in event.effective_input_symbols)
            seen_dependencies: set[str] = set()
            dependencies: list[str] = []
            for dependency_name in dependency_names:
                if dependency_name == name or dependency_name in seen_dependencies:
                    continue
                seen_dependencies.add(dependency_name)
                dependencies.append(dependency_name)
            if not dependencies:
                return 0
            return 1 + sum(
                known_name_explanation_cost(dep, (*stack, name))
                for dep in dependencies
            )

        def event_explanation_cost(
            event_id: str,
            stack: tuple[str, ...] = (),
        ) -> int:
            event = event_by_id.get(event_id)
            if event is None:
                return 1
            name = symbol_name(event.constant.symbol)
            if name in stack:
                return 1000
            dependency_names: list[str] = []
            for support_id in event.support_event_ids:
                support = event_by_id.get(support_id)
                if support is not None:
                    dependency_names.append(symbol_name(support.constant.symbol))
            dependency_names.extend(str(symbol) for symbol in event.effective_input_symbols)
            seen_dependencies: set[str] = set()
            dependencies: list[str] = []
            for dependency_name in dependency_names:
                if dependency_name == name or dependency_name in seen_dependencies:
                    continue
                seen_dependencies.add(dependency_name)
                dependencies.append(dependency_name)
            if not dependencies:
                return 0
            return 1 + sum(
                known_name_explanation_cost(dep, (*stack, name))
                for dep in dependencies
            )

        def formula_penalty(formula_id: str) -> int:
            if formula_id.startswith(("global_coll_between_numeric:", "length_affine:")):
                return 0
            if formula_id.startswith((
                "pythagorean:",
                "right_triangle_sin:",
                "right_triangle_tan:",
                "right_triangle_cos:",
            )):
                return 1
            if formula_id.startswith(("right_triangle_", "law_of_")):
                return 2
            if formula_id.startswith(("triangle_area_", "heron_area:")):
                return 3
            return 1

        for key, record in records.items():
            solved = solved_value_from_single_record_with_current_known(
                target,
                key,
                current_known_values,
            )
            if solved is None or not values_match(solved, value):
                continue
            input_names = tuple(
                sorted(
                    {
                        symbol_name(symbol)
                        for symbol in getattr(record.eq, "free_symbols", set())
                        if symbol != target
                        and _is_length_symbol(symbol)
                        and symbol_name(symbol) in current_known_names
                    }
                )
            )
            input_explanation_cost = sum(
                known_name_explanation_cost(name) for name in input_names
            )
            formula_ids = record_formula_ids.get(key, set())
            event_ids = record_event_ids.get(key, set())
            event_dependency_cost = sum(
                event_explanation_cost(event_id) for event_id in event_ids
            )
            total_formula_penalty = sum(formula_penalty(str(formula_id)) for formula_id in formula_ids)
            score = (
                input_explanation_cost + event_dependency_cost,
                total_formula_penalty,
                len(input_names),
                len(event_ids),
                len(getattr(record.eq, "free_symbols", set())),
                key,
            )
            candidates.append((score, key, input_names))
        if not candidates:
            return (), {
                "status": "not_found",
                "known_length_symbols": sorted(
                    name
                    for name in current_known_names
                    if name.startswith("LEN__")
                ),
            }
        score, key, input_names = min(candidates, key=lambda item: item[0])
        return (key,), {
            "status": "current_known_single_record",
            "candidate_count": len(candidates),
            "selected_score": list(score),
            "selected_input_symbols": list(input_names),
        }

    def minimize_support_keys(
        target: Any,
        value: Any,
        *,
        initial_keys: Iterable[str],
        component_keys: Iterable[str],
    ) -> tuple[tuple[str, ...], dict[str, Any]]:
        raw_keys = tuple(dict.fromkeys(key for key in initial_keys if key in records))
        component = tuple(dict.fromkeys(key for key in component_keys if key in records))
        try:
            max_keys = int(
                os.environ.get("GENESISGEO_LENGTH_LINEARIZED_MINIMIZE_MAX_KEYS", "80")
            )
        except ValueError:
            max_keys = 80
        if component and len(component) <= max_keys:
            working = list(component)
            universe = "component"
        else:
            working = list(raw_keys)
            universe = "solver_support"
        if not working:
            working = list(component)
            universe = "component_fallback"
        solved = solved_value_from_keys(target, working)
        if solved is None or not values_match(solved, value):
            working = list(raw_keys)
            universe = "solver_support_fallback"
            solved = solved_value_from_keys(target, working)
        if solved is None or not values_match(solved, value):
            minimal = tuple(sorted(raw_keys or component))
            return minimal, {
                "universe": universe,
                "raw_count": len(raw_keys),
                "component_count": len(component),
                "minimal_count": len(minimal),
                "status": "fallback_unverified",
            }

        changed_minimal = True
        while changed_minimal:
            changed_minimal = False
            for key in sorted(working, key=support_removal_priority, reverse=True):
                trial = [candidate for candidate in working if candidate != key]
                trial_value = solved_value_from_keys(target, trial)
                if trial_value is None or not values_match(trial_value, value):
                    continue
                working = trial
                changed_minimal = True
                break
        minimal = tuple(sorted(working))
        return minimal, {
            "universe": universe,
            "raw_count": len(raw_keys),
            "component_count": len(component),
            "minimal_count": len(minimal),
            "status": "minimized",
        }

    def dump_debug(status: str, query_rows: Iterable[Mapping[str, Any]] = ()) -> None:
        known_length_rows = []
        for symbol, constant in sorted(constants.items(), key=lambda item: symbol_name(item[0])):
            if constant.domain != "length" or not _is_length_symbol(symbol):
                continue
            known_length_rows.append(
                {
                    "symbol": symbol_name(symbol),
                    "value": _debug_string(constant.value),
                    "source": constant.source,
                    "compute_goal": constant.compute_goal,
                    "provenance_ids": list(constant.provenance_ids),
                }
            )
        record_rows = []
        for key, record in sorted(records.items()):
            record_rows.append(record_debug_row(key))
        watched_names = {
            "LEN__b__o",
            "LEN__e__o",
            "LEN__f__o",
            "LEN__b__f",
            "LEN__o__b",
            "LEN__o__e",
            "LEN__o__f",
        }
        watched_records = [
            row
            for row in record_rows
            if watched_names & set(row["free_symbols"])
        ]
        _dump_length_linearized_debug(
            {
                "status": status,
                "round_index": round_index,
                "source": source,
                "known_length_constants": known_length_rows,
                "record_count": len(record_rows),
                "records": record_rows,
                "watched_records": watched_records,
                "query_results": list(query_rows),
            }
        )

    def linearization_trace_for_target(
        target: Any,
        value: Any,
        *,
        known_constants_snapshot: Mapping[Any, KnownConstant] | None = None,
        known_values_snapshot: Mapping[Any, Any] | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Preserve one verified pre-linearisation formula for a new value.

        The affine closure may solve a nonlinear formula and expose only its
        one-variable residual.  Search the immutable formula pool for a
        formula that uses the currently known inputs and produces the same
        validated value, then serialize both the original equation and the
        residual.  This is evidence only; it does not change candidate
        selection or the closure result.
        """
        target_name = symbol_name(target)
        trace_constants = dict(known_constants_snapshot or constants)
        trace_values = dict(known_values_snapshot or known_values)
        trace_known_names = _known_by_name(trace_constants)
        candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for formula_id, instance in sorted(formula_index.items()):
            symbols = tuple(instance.symbols)
            target_symbols = [
                symbol for symbol in symbols if symbol_name(symbol) == target_name
            ]
            if len(target_symbols) != 1:
                continue
            input_symbols = tuple(
                symbol for symbol in symbols if symbol_name(symbol) != target_name
            )
            if any(symbol_name(symbol) not in trace_known_names for symbol in input_symbols):
                continue
            try:
                substitutions = _equation_substitutions(
                    instance.equation,
                    trace_constants,
                    (),
                )
                lhs = sp.simplify(instance.equation.lhs.subs(substitutions))
                rhs = sp.simplify(instance.equation.rhs.subs(substitutions))
                solved = _solve_single_symbol(
                    sp.Eq(lhs, rhs, evaluate=False),
                    target_symbols[0],
                )
            except Exception:
                continue
            if solved is None or not _values_equal(solved, value):
                continue
            residual = _length_affine_delta(instance.equation, trace_values)
            if residual is None:
                try:
                    residual = sp.expand(sp.simplify(lhs - rhs))
                except Exception:
                    residual = None
            if residual is None:
                continue
            original_formula = str(instance.formula_name or "")
            priority = (
                0 if original_formula not in {"length_affine", "global_coll_between_numeric"} else 1,
                0 if original_formula == "pythagorean" else 1,
                len(input_symbols),
                str(formula_id),
            )
            trace = {
                "original_formula": original_formula,
                "original_formula_id": str(formula_id),
                "original_equation": _debug_string(instance.equation),
                "source_statements": [
                    str(item) for item in instance.source_statements or ()
                ],
                "known_inputs": [
                    trace_constants[symbol].to_dict()
                    for symbol in input_symbols
                    if symbol in trace_constants
                ],
                "derived_equation": _debug_string(
                    sp.Eq(sp.expand(residual), sp.Integer(0), evaluate=False)
                ),
            }
            # Preserve the semantic formula and its DDAR certificate when
            # affine closure linearises the equation.  The residual is an
            # execution witness only; downstream teaching text must be able
            # to recover the original theorem and distinguish a derived fact
            # from an explicit DSL premise.
            metadata = instance.metadata if isinstance(instance.metadata, Mapping) else {}
            proof_bundle = metadata.get("ddar_proof_bundle")
            if proof_bundle:
                trace["ddar_proof_bundle"] = proof_bundle
            trace["provenance_kind"] = str(
                metadata.get("provenance_kind")
                or metadata.get("origin")
                or ("ddar_derived" if proof_bundle else "unknown")
            )
            trace["semantic_origin"] = str(
                metadata.get("semantic_origin")
                or metadata.get("origin")
                or original_formula
            )
            if metadata:
                # Keep theorem-specific labels (triangle vertices, variant,
                # etc.) available to a compact renderer without copying the
                # large internal FormulaInstance object.
                trace["semantic_metadata"] = dict(metadata)
            candidates.append((priority, trace))
        if not candidates:
            return ()
        return (min(candidates, key=lambda item: item[0])[1],)

    for symbol, constant in sorted(constants.items(), key=lambda item: symbol_name(item[0])):
        if constant.domain != "length" or not _is_length_symbol(symbol):
            continue
        value = sp.simplify(constant.value)
        if getattr(value, "free_symbols", set()):
            continue
        eq = sp.Eq(symbol, value, evaluate=False)
        event = event_by_symbol.get(symbol_name(symbol))
        record = EquationRecord(
            eq=eq,
            kind="length_affine",
            source_rule="known_length_constant",
            source_predicates=("known_constant",),
            dependencies=tuple(),
            free_symbols=tuple(sorted(eq.free_symbols, key=symbol_name)),
            canonical_key=f"known_length_constant::{symbol_name(symbol)}::{sp.srepr(value)}",
        )
        add_record(
            record,
            formula_ids=constant.provenance_ids,
            event_ids=(event.event_id,) if event is not None else (),
        )

    for formula_id, instance in sorted(state.length_pool.instances.items()):
        delta = _length_affine_delta(instance.equation, known_values)
        if delta is None:
            continue
        record = _make_length_affine_record(
            delta=delta,
            source_rule=f"length_affine_pool::{instance.formula_name}",
            formula_id=formula_id,
        )
        if record is not None:
            add_record(record, formula_ids=(formula_id,))

    for pool_name, pool in (("length", state.length_pool), ("cross", state.cross_domain_pool)):
        for formula_id, instance in sorted(pool.instances.items()):
            substitutions = _equation_substitutions(instance.equation, constants, ())
            support_event_ids = tuple(
                event_by_symbol[symbol_name(symbol)].event_id
                for symbol in instance.symbols
                if symbol_name(symbol) in event_by_symbol
            )
            delta = _length_affine_delta(instance.equation, substitutions)
            if delta is not None:
                record = _make_length_affine_record(
                    delta=delta,
                    source_rule=f"{pool_name}_residual_linearization::{instance.formula_name}",
                    formula_id=formula_id,
                )
                if record is not None:
                    add_record(record, formula_ids=(formula_id,), event_ids=support_event_ids)
                continue

            try:
                lhs = sp.simplify(instance.equation.lhs.subs(substitutions))
                rhs = sp.simplify(instance.equation.rhs.subs(substitutions))
                raw_delta = sp.simplify(lhs - rhs)
            except Exception:
                continue
            free_symbols = tuple(sorted(getattr(raw_delta, "free_symbols", set()), key=symbol_name))
            if len(free_symbols) < 2 or len(free_symbols) > max_symbols:
                continue
            if not all(_is_length_symbol(symbol) for symbol in free_symbols):
                continue
            for anchor in free_symbols:
                replacements: dict[Any, Any] = {}
                for symbol in free_symbols:
                    if symbol == anchor:
                        continue
                    expr = _query_affine_expr(
                        affine_deltas=affine_deltas,
                        anchor=anchor,
                        other=symbol,
                        known_values=known_values,
                        max_symbols=max_symbols,
                    )
                    if expr is not None:
                        replacements[symbol] = expr
                if not replacements:
                    continue
                try:
                    reduced_delta = sp.simplify(raw_delta.subs(replacements))
                except Exception:
                    continue
                reduced_symbols = getattr(reduced_delta, "free_symbols", set())
                if not reduced_symbols or len(reduced_symbols) >= len(free_symbols):
                    continue
                linear_delta = _length_affine_delta(
                    sp.Eq(reduced_delta, 0, evaluate=False),
                    {},
                )
                if linear_delta is None:
                    continue
                record = _make_length_affine_record(
                    delta=linear_delta,
                    source_rule=f"{pool_name}_residual_affine_substitution::{instance.formula_name}",
                    formula_id=formula_id,
                )
                if record is not None:
                    add_record(record, formula_ids=(formula_id,), event_ids=support_event_ids)
                break

    if not records:
        dump_debug("no_records")
        return False
    system = AffineEquationSystem("compute_discovery_length_linearized")
    system.bulk_add(list(records.values()))
    changed = False
    query_rows: list[dict[str, Any]] = []
    length_symbols = sorted(
        {
            symbol
            for record in records.values()
            for symbol in getattr(record.eq, "free_symbols", set())
            if _is_length_symbol(symbol)
        },
        key=symbol_name,
    )
    pending_plans: list[dict[str, Any]] = []
    # Plan every value from the same affine snapshot before committing any of
    # the new constants.  Otherwise a value added earlier in this loop can be
    # incorrectly recorded as a required input for a sibling value.
    round_known_names = dict(known_names)
    round_known_values = dict(known_values)
    round_known_constants = dict(constants)
    for symbol in length_symbols:
        if symbol_name(symbol) in round_known_names:
            query_rows.append(
                {
                    "symbol": symbol_name(symbol),
                    "status": "already_known",
                    "known_value": _debug_string(constants[symbol].value)
                    if symbol in constants
                    else None,
                }
            )
            continue
        query = system.solve_expr(symbol, include_support=True)
        value = getattr(query, "value", None)
        if value is None:
            query_rows.append(
                {
                    "symbol": symbol_name(symbol),
                    "status": "unsolved",
                }
            )
            continue
        value = sp.simplify(value)
        if not _is_positive_length_value(value):
            query_rows.append(
                {
                    "symbol": symbol_name(symbol),
                    "status": "rejected_non_positive_or_non_numeric",
                    "value": _debug_string(value),
                }
            )
            continue
        raw_support_keys = tuple(getattr(query, "support_equation_keys", ()) or ())
        component_support_keys = support_component_keys(symbol)
        support_keys, support_minimization = minimize_support_keys(
            symbol,
            value,
            initial_keys=raw_support_keys,
            component_keys=component_support_keys,
        )
        if not support_keys:
            support_keys = raw_support_keys or component_support_keys
        pending_plans.append(
            {
                "symbol": symbol,
                "value": value,
                "raw_support_keys": raw_support_keys,
                "component_support_keys": component_support_keys,
                "support_keys": support_keys,
                "support_minimization": support_minimization,
            }
        )

    def plan_order(plan: Mapping[str, Any]) -> tuple[int, int, str]:
        support_keys = tuple(plan.get("support_keys", ()))
        symbol = plan["symbol"]
        support_symbols = {
            sym
            for key in support_keys
            for record in (records.get(key),)
            if record is not None
            for sym in getattr(record.eq, "free_symbols", set())
            if sym != symbol and _is_length_symbol(sym)
        }
        return (len(support_keys), len(support_symbols), symbol_name(symbol))

    for plan in sorted(pending_plans, key=plan_order):
        symbol = plan["symbol"]
        value = plan["value"]
        raw_support_keys = tuple(plan["raw_support_keys"])
        component_support_keys = tuple(plan["component_support_keys"])
        support_keys = tuple(plan["support_keys"])
        support_minimization = dict(plan["support_minimization"])
        current_direct_keys, current_direct_minimization = (
            current_known_direct_support_keys(
                symbol,
                value,
                current_known_values=round_known_values,
                current_known_names=round_known_names,
            )
        )
        if current_direct_keys:
            support_keys = current_direct_keys
            support_minimization = {
                **support_minimization,
                "current_known_refinement": current_direct_minimization,
                "status": "refined_current_known_single_record",
            }
        else:
            support_minimization = {
                **support_minimization,
                "current_known_refinement": current_direct_minimization,
            }
        effective_input_names = tuple(
            sorted(
                {
                    symbol_name(sym)
                    for key in support_keys
                    for record in (records.get(key),)
                    if record is not None
                    for sym in getattr(record.eq, "free_symbols", set())
                    if symbol_name(sym) in round_known_names and sym != symbol
                }
            )
        )
        support_formula_ids = tuple(
            sorted(
                {
                    formula_id
                    for key in support_keys
                    for formula_id in record_formula_ids.get(key, set())
                }
            )
        ) or ("length_affine_linearization",)
        # A minimal affine residual can hide a value that is a genuine
        # replay prerequisite.  Preserve it only when the *current-known
        # single-record* check actually verified such a boundary.  The
        # ``not_found`` diagnostic lists every cached length it tried, not a
        # semantic prerequisite.  Treating that diagnostic as a dependency
        # made geoqa_2340 teach ``BE, CD -> AB`` even though both quantities
        # are irrelevant to AB's collinearity + similarity system.
        current_known_refinement = support_minimization.get(
            "current_known_refinement", {}
        )
        refinement_names: tuple[str, ...] = ()
        if (
            isinstance(current_known_refinement, Mapping)
            and str(current_known_refinement.get("status") or "")
            == "current_known_single_record"
        ):
            refinement_names = tuple(
                str(name)
                for name in (
                    current_known_refinement.get("selected_input_symbols")
                    or current_known_refinement.get("known_length_symbols")
                    or ()
                )
            )
        premise_names = {
            symbol_name(known_symbol)
            for known_symbol, known_constant in constants.items()
            if known_constant.source == "premise"
        }
        teaching_input_names = tuple(
            sorted(
                {
                    str(name)
                    for name in refinement_names
                    if str(name).startswith("LEN__")
                    and str(name) != symbol_name(symbol)
                    and str(name) not in premise_names
                }
            )
            if (
                len(support_keys) > 1
                or len(support_formula_ids) > 1
                or int(support_minimization.get("minimal_count", 0) or 0) > 1
            )
            else ()
        )
        # Keep the formula instance(s) that explain a minimum affine support.
        # ``length_affine_linearization`` remains the executable witness, but
        # these entries drive pedagogical rendering and later audits.
        formula_evidence = tuple(
            formula_index[formula_id].to_dict()
            for formula_id in support_formula_ids
            if formula_id in formula_index
        )
        # A two-term length_affine premise is a directed equality transfer
        # when one side is the target, e.g. CM = CO.  The affine solver may
        # have used CN as a numerical route to the same value, but CN is not
        # the semantic input of this teaching step.  Prefer the other segment
        # named by the explicit equality when the support contains no
        # nonlinear/geometric system that would make that shortcut unsafe.
        direct_equality_inputs: tuple[str, ...] = ()
        evidence_names = {
            str(evidence.get("formula_name") or "")
            for evidence in formula_evidence
            if isinstance(evidence, Mapping)
            and evidence.get("formula_name")
            not in {"minimal_equation_system", "length_affine_linearization"}
        }
        if evidence_names <= {"length_affine", "midp", "midpoint"}:
            for evidence in formula_evidence:
                if not isinstance(evidence, Mapping):
                    continue
                if str(evidence.get("formula_name") or "") != "length_affine":
                    continue
                equality_symbols = tuple(
                    str(item)
                    for item in evidence.get("symbols") or ()
                    if str(item).startswith("LEN__")
                )
                if symbol_name(symbol) in equality_symbols and len(equality_symbols) == 2:
                    direct_equality_inputs = tuple(
                        item for item in equality_symbols if item != symbol_name(symbol)
                    )
                    break
        if direct_equality_inputs:
            teaching_input_names = direct_equality_inputs
        # The affine solver is permitted to use a different internal
        # elimination path from the pedagogical formula selected above.  The
        # selected records are the *verified minimal system* for this event;
        # persist them instead of leaving them only in the optional debug dump.
        # Do not include ``value`` for the target: planning language must say
        # what can be determined, rather than reveal a future subgoal result.
        minimal_system_evidence = {
            "evidence_type": "minimal_linear_system",
            "target_symbol": symbol_name(symbol),
            "equations": [
                record_debug_row(key) for key in support_keys if key in records
            ],
            "relative_facts": [
                relative_fact_index[formula_id].to_dict()
                for formula_id in support_formula_ids
                if formula_id in relative_fact_index
            ],
            "known_inputs": [
                constants[event_by_symbol[name].constant.symbol].to_dict()
                if name in event_by_symbol
                and event_by_symbol[name].constant.symbol in constants
                else next(
                    (
                        constant.to_dict()
                        for known_symbol, constant in constants.items()
                        if symbol_name(known_symbol) == name
                    ),
                    {"symbol": name},
                )
                for name in effective_input_names
            ],
            "support_minimization": support_minimization,
        }
        presentation_evidence = (*formula_evidence, minimal_system_evidence)
        support_event_ids = tuple(
            sorted(
                {
                    event_id
                    for key in support_keys
                    for event_id in record_event_ids.get(key, set())
                }
                | {
                    event_by_symbol[name].event_id
                    for name in effective_input_names
                    if name in event_by_symbol
                }
            )
        )
        added = _add_constant_event(
            constants=constants,
            events=events,
            event_by_symbol=event_by_symbol,
            symbol=symbol,
            value=value,
            domain="length",
            round_index=round_index,
            witness_formula_id="length_affine_linearization",
            support_event_ids=support_event_ids,
            support_formula_ids=support_formula_ids,
            known_names_before=tuple(sorted(round_known_names)),
            effective_input_symbols=effective_input_names,
            teaching_input_symbols=teaching_input_names,
            presentation_evidence=presentation_evidence,
            linearization_trace=linearization_trace_for_target(
                symbol,
                value,
                known_constants_snapshot=round_known_constants,
                known_values_snapshot=round_known_values,
            ),
            source=source,
        )
        if added:
            known_names[symbol_name(symbol)] = constants[symbol]
            known_values[symbol] = value
            changed = True
        query_rows.append(
            {
                "symbol": symbol_name(symbol),
                "status": "added" if added else "not_added",
                "value": _debug_string(value),
                "raw_support_keys": list(raw_support_keys),
                "component_support_keys": list(component_support_keys),
                "support_keys": list(support_keys),
                "minimal_support_keys": list(support_keys),
                "minimal_linear_system": [
                    record_debug_row(key) for key in support_keys if key in records
                ],
                "support_minimization": support_minimization,
                "support_formula_ids": list(support_formula_ids),
                "support_event_ids": list(support_event_ids),
            }
        )
    dump_debug("completed", query_rows)
    return changed


def _run_angle_affine_step(
    state: ComputeDiscoveryState,
    *,
    constants: dict[Any, KnownConstant],
    events: list[ConstantEvent],
    event_by_symbol: dict[str, ConstantEvent],
    round_index: int,
    source: ConstantSource = "discovery",
    all_angle_targets: bool = False,
) -> bool:
    """Materialize every angle fixed by the current affine angle component.

    Formula-pool propagation can only use an equation when it has one unknown
    after substitution.  Equal base angles plus a triangle sum are instead a
    small *system* of equations.  Keep this step parallel to the length affine
    pass so the fixed-state generator sees the same direct angle facts as the
    symbolic ``ThreePointAngleSystem``.
    """

    if sp is None:
        return False
    records = [
        record
        for record in state.angle_records
        if (
            all(_is_angle_symbol(symbol) for symbol in getattr(record.eq, "free_symbols", set()))
            and _is_replay_safe_angle_record(
                record,
                getattr(record.eq, "free_symbols", set()),
            )
        )
    ]
    if not records:
        return False

    known_names = _known_by_name(constants)
    known_angle_values = {
        symbol: constant.value
        for symbol, constant in constants.items()
        if _is_angle_symbol(symbol) and not getattr(constant.value, "free_symbols", set())
    }
    # The normal discovery closure only queries angles consumed by a
    # cross-domain formula.  The immutable initial-angle replay pass instead
    # queries every locally connected angle: those are precisely the values a
    # single strict angle-goal request may obtain without a prior teaching
    # action.
    if all_angle_targets:
        angle_symbols = sorted(
            {
                symbol
                for record in records
                for symbol in getattr(record.eq, "free_symbols", set())
                if _is_angle_symbol(symbol)
            },
            key=symbol_name,
        )
    else:
        angle_symbols = sorted(
            {
                symbol
                for instance in state.cross_domain_pool.instances.values()
                for symbol in instance.symbols
                if _is_angle_symbol(symbol)
            },
            key=symbol_name,
        )
    # Build the affine closure per requested angle's local equation component.
    # A diagram-wide solve can contain thousands of topology aliases, whereas
    # a cross-domain formula normally needs only one triangle-sized component.
    # This remains Gaussian elimination over a *set* of equations, not the
    # former one-formula-at-a-time propagation.
    record_symbols = [
        (
            record,
            frozenset(
                symbol
                for symbol in getattr(record.eq, "free_symbols", set())
                if _is_angle_symbol(symbol)
            ),
        )
        for record in records
    ]

    def solve_local_angle(symbol: Any) -> Any | None:
        reached = {symbol}
        selected: list[Any] = []
        selected_keys: set[str] = set()
        # Three hops covers the common equality / supplementary-angle /
        # triangle-sum pattern while avoiding an unrelated global component.
        for _ in range(3):
            frontier = [
                (record, symbols)
                for record, symbols in record_symbols
                if symbols & reached
                and getattr(record, "canonical_key", str(record)) not in selected_keys
            ]
            if not frontier:
                break
            for record, symbols in frontier:
                key = getattr(record, "canonical_key", str(record))
                selected_keys.add(key)
                selected.append(record)
                reached.update(symbols)
            local_system = AffineEquationSystem("compute_discovery_angle_affine")
            local_system.bulk_add(selected)
            local_system.substitute_knowns(known_angle_values)
            value = local_system.solve_exact().get(symbol)
            if value is not None and not getattr(value, "free_symbols", set()):
                return value
        return None

    changed = False
    for symbol in angle_symbols:
        if symbol_name(symbol) in known_names:
            continue
        value = solve_local_angle(symbol)
        if value is None:
            continue
        try:
            value = sp.simplify(value)
        except Exception:
            continue
        if getattr(value, "free_symbols", set()):
            continue
        # Angle3 variables are normalized by pi.  Do not materialize a
        # numerically spurious value outside the closed angle interval.
        try:
            if not (bool(value >= 0) and bool(value <= 1)):
                continue
        except TypeError:
            continue

        added = _add_constant_event(
            constants=constants,
            events=events,
            event_by_symbol=event_by_symbol,
            symbol=symbol,
            value=value,
            domain="angle3",
            round_index=round_index,
            witness_formula_id="angle_affine_closure",
            known_names_before=tuple(sorted(known_names)),
            # This root/base closure is a fact mount, not a rendered A step.
            # A later target-specific exporter can request its minimal support
            # from the immutable angle system when it needs to explain it.
            presentation_evidence=(),
            source=source,
        )
        if added:
            known_names[symbol_name(symbol)] = constants[symbol]
            changed = True
    return changed


def _seed_trig_events(
    *,
    constants: Mapping[Any, KnownConstant],
    events: list[ConstantEvent],
    event_by_symbol: dict[str, ConstantEvent],
    round_index: int,
) -> dict[Any, KnownConstant]:
    constants, trig_events = _expand_angle_trig_constants(
        constants,
        branch="closure",
        start_round=round_index,
        source_events=event_by_symbol,
    )
    for event in trig_events:
        if symbol_name(event.constant.symbol) in event_by_symbol:
            continue
        events.append(event)
        event_by_symbol[symbol_name(event.constant.symbol)] = event
    return constants


def _materialize_trig_angle_events(
    *,
    constants: dict[Any, KnownConstant],
    events: list[ConstantEvent],
    event_by_symbol: dict[str, ConstantEvent],
    round_index: int,
    source: ConstantSource = "discovery",
) -> bool:
    if sp is None:
        return False
    changed = False
    for constant in tuple(constants.values()):
        trig = _trig_parts(constant.symbol)
        if trig is None:
            continue
        kind, a, b, c = trig
        theta = None
        if kind == "cos":
            theta = angle_from_cos_expr(constant.value)
        elif kind == "tan":
            theta = angle_from_tan_expr(constant.value)
        elif kind == "sin":
            theta = angle_from_sin_expr(constant.value)
        rational = maybe_rational(theta) if theta is not None else None
        if rational is None:
            continue
        theta_value = sp.Rational(rational.numerator, rational.denominator)
        if theta_value <= 0 or theta_value >= 1:
            continue
        target = _angle_symbol_from_names(a, b, c)
        support = ()
        source_event = event_by_symbol.get(symbol_name(constant.symbol))
        if source_event is not None:
            support = (source_event.event_id,)
        changed = (
            _add_constant_event(
                constants=constants,
                events=events,
                event_by_symbol=event_by_symbol,
                symbol=target,
                value=theta_value,
                domain="angle3",
                round_index=round_index,
                witness_formula_id=f"trig_to_angle3:{kind}",
                support_event_ids=support,
                effective_input_symbols=(symbol_name(constant.symbol),),
                presentation_evidence=(
                    {
                        "evidence_type": "deterministic_domain_bridge",
                        "formula_id": f"trig_to_angle3:{kind}",
                        "formula_name": "trig_to_angle3",
                        "equation": (
                            f"Eq({symbol_name(target)}, "
                            f"{kind}_inverse({symbol_name(constant.symbol)})/pi)"
                        ),
                        "symbols": [symbol_name(constant.symbol), symbol_name(target)],
                        "source_statements": [],
                        "metadata": {
                            "bridge": "trig_to_angle3",
                            "trig_kind": kind,
                            "input_trig_goal": constant.compute_goal,
                            "output_angle_goal": goal_for_symbol(target).display
                            if goal_for_symbol(target) is not None
                            else None,
                        },
                    },
                ),
                source=source,
            )
            or changed
        )
    return changed


def _propagate_trig_alias_events(
    *,
    constants: dict[Any, KnownConstant],
    events: list[ConstantEvent],
    event_by_symbol: dict[str, ConstantEvent],
    angle_relations: Iterable[_AngleRelation],
    round_index: int,
    source: ConstantSource = "discovery",
) -> bool:
    if sp is None:
        return False
    changed = False
    constants_by_name = _known_by_name(constants)
    for relation in angle_relations:
        left_parts = _angle_parts(relation.left)
        right_parts = _angle_parts(relation.right)
        if left_parts is None or right_parts is None:
            continue
        for source_parts, target_parts in (
            (left_parts, right_parts),
            (right_parts, left_parts),
        ):
            for kind in ("sin", "cos", "tan"):
                source_symbol = trig_symbol(kind, *source_parts)
                source_constant = constants_by_name.get(symbol_name(source_symbol))
                if source_constant is None:
                    continue
                target_symbol = trig_symbol(kind, *target_parts)
                if symbol_name(target_symbol) in constants_by_name:
                    continue
                value = source_constant.value
                if relation.relation == "supp" and kind in {"cos", "tan"}:
                    value = sp.simplify(-value)
                source_event = event_by_symbol.get(symbol_name(source_constant.symbol))
                support = (source_event.event_id,) if source_event is not None else ()
                changed = (
                    _add_constant_event(
                        constants=constants,
                        events=events,
                        event_by_symbol=event_by_symbol,
                        symbol=target_symbol,
                        value=value,
                        domain="trig",
                        round_index=round_index,
                        witness_formula_id=(
                            f"{relation.formula_id}:trig_alias:{relation.relation}:{kind}"
                        ),
                        support_event_ids=support,
                        effective_input_symbols=(symbol_name(source_constant.symbol),),
                        presentation_evidence=(
                            {
                                "evidence_type": "deterministic_domain_bridge",
                                "formula_id": (
                                    f"{relation.formula_id}:trig_alias:"
                                    f"{relation.relation}:{kind}"
                                ),
                                "formula_name": "trig_alias",
                                "equation": (
                                    f"Eq({symbol_name(target_symbol)}, "
                                    f"{symbol_name(source_constant.symbol)})"
                                ),
                                "symbols": [
                                    symbol_name(source_constant.symbol),
                                    symbol_name(target_symbol),
                                ],
                                "source_statements": [],
                                "metadata": {
                                    "bridge": "trig_alias",
                                    "trig_kind": kind,
                                    "angle_relation": relation.relation,
                                    "angle_relation_formula_id": relation.formula_id,
                                },
                            },
                        ),
                        source=source,
                    )
                    or changed
                )
                constants_by_name = _known_by_name(constants)
    return changed


def _run_trig_bridge_steps(
    *,
    constants: dict[Any, KnownConstant],
    events: list[ConstantEvent],
    event_by_symbol: dict[str, ConstantEvent],
    angle_relations: Iterable[_AngleRelation],
    round_index: int,
    source: ConstantSource = "discovery",
) -> bool:
    changed = False
    before = len(events)
    updated = _seed_trig_events(
        constants=constants,
        events=events,
        event_by_symbol=event_by_symbol,
        round_index=round_index,
    )
    constants.clear()
    constants.update(updated)
    changed = changed or len(events) > before
    changed = (
        _materialize_trig_angle_events(
            constants=constants,
            events=events,
            event_by_symbol=event_by_symbol,
            round_index=round_index,
            source=source,
        )
        or changed
    )
    changed = (
        _propagate_trig_alias_events(
            constants=constants,
            events=events,
            event_by_symbol=event_by_symbol,
            angle_relations=angle_relations,
            round_index=round_index,
            source=source,
        )
        or changed
    )
    before = len(events)
    updated = _seed_trig_events(
        constants=constants,
        events=events,
        event_by_symbol=event_by_symbol,
        round_index=round_index,
    )
    constants.clear()
    constants.update(updated)
    return changed or len(events) > before


def _run_compute_closure(
    state: ComputeDiscoveryState,
    *,
    baseline_constants: Mapping[Any, KnownConstant],
    max_rounds: int,
) -> PropagationResult:
    if sp is None:
        raise RuntimeError("sympy is required for compute closure")

    constants = dict(baseline_constants)
    events: list[ConstantEvent] = []
    event_by_symbol: dict[str, ConstantEvent] = {}
    constants = _seed_trig_events(
        constants=constants,
        events=events,
        event_by_symbol=event_by_symbol,
        round_index=0,
    )

    angle_pool = _angle_formula_pool(state.angle_records)
    angle_relations = _angle_relations(angle_pool)
    pools = (
        ("length", state.length_pool),
        ("angle3", angle_pool),
        ("cross", state.cross_domain_pool),
    )
    residual_by_pool = {
        name: set(pool.instances)
        for name, pool in pools
    }
    inconsistent: set[str] = set()

    for round_index in range(1, max_rounds + 1):
        changed = _run_angle_affine_step(
            state,
            constants=constants,
            events=events,
            event_by_symbol=event_by_symbol,
            round_index=round_index,
        )
        for pool_name, pool in pools:
            residual = residual_by_pool[pool_name]
            for formula_id in sorted(tuple(residual)):
                solved = _solve_formula(
                    formula_pool=pool,
                    formula_id=formula_id,
                    constants=constants,
                    event_by_symbol=event_by_symbol,
                    relative_facts=state.relative_facts,
                )
                if solved is None:
                    continue
                if solved.target is None:
                    residual.discard(formula_id)
                    continue
                target_name = symbol_name(solved.target)
                if target_name in _known_by_name(constants):
                    residual.discard(formula_id)
                    continue
                target_domain = domain_for_symbol(solved.target)
                if target_domain is None:
                    continue
                _add_constant_event(
                    constants=constants,
                    events=events,
                    event_by_symbol=event_by_symbol,
                    symbol=solved.target,
                    value=solved.value,
                    domain=target_domain,
                    round_index=round_index,
                witness_formula_id=formula_id,
                support_event_ids=solved.support_event_ids,
                support_formula_ids=solved.support_formula_ids,
                known_names_before=solved.known_names_before,
                effective_input_symbols=solved.effective_input_symbols,
                presentation_evidence=solved.presentation_evidence,
                semantic_steps=solved.semantic_steps,
                )
                residual.discard(formula_id)
                changed = True

        changed = (
            _run_trig_bridge_steps(
                constants=constants,
                events=events,
                event_by_symbol=event_by_symbol,
                angle_relations=angle_relations,
                round_index=round_index,
            )
            or changed
        )
        changed = (
            _run_length_linearized_affine_step(
                state,
                constants=constants,
                events=events,
                event_by_symbol=event_by_symbol,
                round_index=round_index,
            )
            or changed
        )
        if not changed:
            break

    residual = tuple(
        sorted(f"{pool_name}:{formula_id}" for pool_name, ids in residual_by_pool.items() for formula_id in ids)
    )
    return PropagationResult(
        known_constants=constants,
        events=tuple(events),
        residual_formula_ids=residual,
        inconsistent_formula_ids=tuple(sorted(inconsistent)),
    )


def _run_initial_private_baseline(
    state: ComputeDiscoveryState,
    *,
    baseline_constants: Mapping[Any, KnownConstant],
    max_rounds: int,
) -> PropagationResult:
    """Close single-domain facts that base can obtain before cross-domain help."""

    if sp is None:
        raise RuntimeError("sympy is required for compute closure")

    constants = dict(baseline_constants)
    events: list[ConstantEvent] = []
    event_by_symbol: dict[str, ConstantEvent] = {}
    constants = _seed_trig_events(
        constants=constants,
        events=events,
        event_by_symbol=event_by_symbol,
        round_index=0,
    )

    angle_pool = _angle_formula_pool(state.angle_records)
    pools = (
        ("length", state.length_pool),
        ("angle3", angle_pool),
    )
    residual_by_pool = {
        name: set(pool.instances)
        for name, pool in pools
    }

    for round_index in range(1, max_rounds + 1):
        changed = _run_angle_affine_step(
            state,
            constants=constants,
            events=events,
            event_by_symbol=event_by_symbol,
            round_index=round_index,
            source="private",
        )
        for pool_name, pool in pools:
            residual = residual_by_pool[pool_name]
            for formula_id in sorted(tuple(residual)):
                solved = _solve_formula(
                    formula_pool=pool,
                    formula_id=formula_id,
                    constants=constants,
                    event_by_symbol=event_by_symbol,
                    relative_facts=state.relative_facts,
                )
                if solved is None:
                    continue
                if solved.target is None:
                    residual.discard(formula_id)
                    continue
                target_name = symbol_name(solved.target)
                if target_name in _known_by_name(constants):
                    residual.discard(formula_id)
                    continue
                target_domain = domain_for_symbol(solved.target)
                if target_domain is None:
                    continue
                _add_constant_event(
                    constants=constants,
                    events=events,
                    event_by_symbol=event_by_symbol,
                    symbol=solved.target,
                    value=solved.value,
                    domain=target_domain,
                    round_index=round_index,
                    witness_formula_id=formula_id,
                    support_event_ids=solved.support_event_ids,
                    support_formula_ids=solved.support_formula_ids,
                    known_names_before=solved.known_names_before,
                    effective_input_symbols=solved.effective_input_symbols,
                    presentation_evidence=solved.presentation_evidence,
                    semantic_steps=solved.semantic_steps,
                    source="private",
                )
                residual.discard(formula_id)
                changed = True

        before = len(events)
        bridge_changed = _run_trig_bridge_steps(
            constants=constants,
            events=events,
            event_by_symbol=event_by_symbol,
            angle_relations=_angle_relations(angle_pool),
            round_index=round_index,
            source="private",
        )
        changed = changed or bridge_changed or len(events) > before
        if not changed:
            break

    residual = tuple(
        sorted(f"{pool_name}:{formula_id}" for pool_name, ids in residual_by_pool.items() for formula_id in ids)
    )
    return PropagationResult(
        known_constants=constants,
        events=tuple(events),
        residual_formula_ids=residual,
        inconsistent_formula_ids=(),
    )


def _run_initial_length_replay_baseline(
    state: ComputeDiscoveryState,
    *,
    premise_constants: Mapping[Any, KnownConstant],
    max_rounds: int = 8,
) -> PropagationResult:
    """Find length values a single strict goal can solve from the raw DSL.

    The inference solver may eliminate several length equations while
    answering one ``lcompute`` goal.  Such deductions establish direct-query
    capability, but not an initially materialized value for a later
    cross-domain formula: a consumer must still materialize this value as B.
    """

    if sp is None:
        raise RuntimeError("sympy is required for compute closure")

    # Use the same bounded equation closure as the inference-side target
    # query: Pythagorean records are registered in the cross pool for legacy
    # reasons even when every numeric symbol is a length.  We therefore run
    # the complete discovery closure, then certify only length events whose
    # entire numeric ancestry remains inside the length system.
    raw = _run_compute_closure(
        state,
        baseline_constants=premise_constants,
        max_rounds=max_rounds,
    )
    event_by_id = {event.event_id: event for event in raw.events}
    safe_cache: dict[str, bool] = {}
    visiting: set[str] = set()

    def is_safe_length_event(event: ConstantEvent) -> bool:
        cached = safe_cache.get(event.event_id)
        if cached is not None:
            return cached
        if event.event_id in visiting or event.constant.domain != "length":
            return False
        visiting.add(event.event_id)
        try:
            input_names = (
                event.materialization_input_symbols
                or event.effective_input_symbols
            )
            if any(
                (domain := _symbol_domain_name(str(name))) is not None
                and domain != "length"
                for name in input_names
            ):
                safe_cache[event.event_id] = False
                return False
            for parent_id in event.support_event_ids:
                parent = event_by_id.get(parent_id)
                if parent is None or not is_safe_length_event(parent):
                    safe_cache[event.event_id] = False
                    return False
            safe_cache[event.event_id] = True
            return True
        finally:
            visiting.discard(event.event_id)

    events = tuple(event for event in raw.events if is_safe_length_event(event))
    constants = {
        symbol: constant
        for symbol, constant in premise_constants.items()
        if constant.domain == "length"
    }
    for event in events:
        constants.setdefault(event.constant.symbol, event.constant)
    return PropagationResult(
        known_constants=constants,
        events=events,
        residual_formula_ids=raw.residual_formula_ids,
        inconsistent_formula_ids=raw.inconsistent_formula_ids,
    )


def _run_initial_angle_replay_baseline(
    state: ComputeDiscoveryState,
) -> PropagationResult:
    """Find angles available to one strict query from the original DSL.

    This deliberately starts with angle-domain facts only.  It mirrors the
    inference-side angle closure but cannot smuggle in a cosine, sine, length
    result, or a metric-only visual split.  Such values remain ordinary
    teaching subgoals when a cross-domain bridge is required.
    """

    if sp is None:
        raise RuntimeError("sympy is required for compute closure")
    constants = {
        symbol: constant
        for symbol, constant in state.known_constants.items()
        if _is_angle_symbol(symbol)
    }
    events: list[ConstantEvent] = []
    event_by_symbol: dict[str, ConstantEvent] = {}
    _run_angle_affine_step(
        state,
        constants=constants,
        events=events,
        event_by_symbol=event_by_symbol,
        round_index=0,
        source="private",
        all_angle_targets=True,
    )
    return PropagationResult(
        known_constants=constants,
        events=tuple(events),
        residual_formula_ids=(),
        inconsistent_formula_ids=(),
    )


def _run_initial_cross_baseline(
    state: ComputeDiscoveryState,
    *,
    baseline_constants: Mapping[Any, KnownConstant],
    max_rounds: int,
) -> PropagationResult:
    """Materialize one-shot cross-domain values from initial replay facts.

    The temporary ``constants`` mapping collects outputs for reporting only.
    Every formula is solved against the frozen initial mapping so one direct
    formula cannot make a second cross-domain formula look base-direct.
    """

    if sp is None:
        raise RuntimeError("sympy is required for compute closure")

    constants = dict(baseline_constants)
    events: list[ConstantEvent] = []
    event_by_symbol: dict[str, ConstantEvent] = {}
    constants = _seed_trig_events(
        constants=constants,
        events=events,
        event_by_symbol=event_by_symbol,
        round_index=0,
    )
    initial_constants = dict(constants)
    initial_event_by_symbol = dict(event_by_symbol)

    residual = set(state.cross_domain_pool.instances)
    for formula_id in sorted(tuple(residual)):
        solved = _solve_formula(
            formula_pool=state.cross_domain_pool,
            formula_id=formula_id,
            constants=initial_constants,
            event_by_symbol=initial_event_by_symbol,
            relative_facts=state.relative_facts,
        )
        if solved is None:
            continue
        if solved.target is None:
            residual.discard(formula_id)
            continue
        target_name = symbol_name(solved.target)
        if target_name in _known_by_name(constants):
            residual.discard(formula_id)
            continue
        target_domain = domain_for_symbol(solved.target)
        if target_domain is None:
            continue
        _add_constant_event(
            constants=constants,
            events=events,
            event_by_symbol=event_by_symbol,
            symbol=solved.target,
            value=solved.value,
            domain=target_domain,
            round_index=1,
            witness_formula_id=formula_id,
            support_event_ids=solved.support_event_ids,
            support_formula_ids=solved.support_formula_ids,
            known_names_before=solved.known_names_before,
            effective_input_symbols=solved.effective_input_symbols,
            presentation_evidence=solved.presentation_evidence,
            semantic_steps=solved.semantic_steps,
            source="private",
        )
        residual.discard(formula_id)

    _run_trig_bridge_steps(
        constants=constants,
        events=events,
        event_by_symbol=event_by_symbol,
        angle_relations=_angle_relations(_angle_formula_pool(state.angle_records)),
        round_index=2,
        source="private",
    )

    return PropagationResult(
        known_constants=constants,
        events=tuple(events),
        residual_formula_ids=tuple(sorted(residual)),
        inconsistent_formula_ids=(),
    )


def _run_private_seeded_direct_cross_baseline(
    state: ComputeDiscoveryState,
    *,
    baseline_constants: Mapping[Any, KnownConstant],
) -> PropagationResult:
    """Find cross-domain goals base can solve directly after private closure.

    This models a fresh base query: local length/angle facts derived from the
    problem predicates may be used inside the goal solver, then one cross-domain
    formula can solve the queried value.  The resulting constants are usable as
    queryable leaf B goals, but they are not shared materialized state.
    """

    if sp is None:
        raise RuntimeError("sympy is required for compute closure")

    constants = dict(baseline_constants)
    events: list[ConstantEvent] = []
    event_by_symbol: dict[str, ConstantEvent] = {}
    constants = _seed_trig_events(
        constants=constants,
        events=events,
        event_by_symbol=event_by_symbol,
        round_index=0,
    )
    solve_constants = dict(constants)
    solve_event_by_symbol = dict(event_by_symbol)
    residual = set(state.cross_domain_pool.instances)

    def direct_formula_priority(formula_id: str) -> tuple[int, str]:
        formula = state.cross_domain_pool.instances.get(formula_id)
        name = formula.formula_name if formula is not None else ""
        # A right-triangle sine certificate states the intended direct
        # hypotenuse/acute-angle route.  Prefer it over a generic sine-law
        # rearrangement when both solve the same base quantity.
        rank = {
            "right_triangle_sin": 0,
            "right_triangle_cos": 1,
            "right_triangle_tan": 1,
            "law_of_sines": 2,
            "pythagorean": 3,
        }.get(name, 4)
        return rank, formula_id

    for formula_id in sorted(tuple(residual), key=direct_formula_priority):
        solved = _solve_formula(
            formula_pool=state.cross_domain_pool,
            formula_id=formula_id,
            constants=solve_constants,
            event_by_symbol=solve_event_by_symbol,
            relative_facts=state.relative_facts,
        )
        if solved is None:
            continue
        if solved.target is None:
            residual.discard(formula_id)
            continue
        target_name = symbol_name(solved.target)
        if target_name in _known_by_name(constants):
            residual.discard(formula_id)
            continue
        target_domain = domain_for_symbol(solved.target)
        if target_domain is None:
            continue
        _add_constant_event(
            constants=constants,
            events=events,
            event_by_symbol=event_by_symbol,
            symbol=solved.target,
            value=solved.value,
            domain=target_domain,
            round_index=1,
            witness_formula_id=formula_id,
            support_event_ids=solved.support_event_ids,
            support_formula_ids=solved.support_formula_ids,
            known_names_before=solved.known_names_before,
            effective_input_symbols=solved.effective_input_symbols,
            presentation_evidence=solved.presentation_evidence,
            semantic_steps=solved.semantic_steps,
            source="private",
        )
        residual.discard(formula_id)

    _run_trig_bridge_steps(
        constants=constants,
        events=events,
        event_by_symbol=event_by_symbol,
        angle_relations=_angle_relations(_angle_formula_pool(state.angle_records)),
        round_index=2,
        source="private",
    )

    return PropagationResult(
        known_constants=constants,
        events=tuple(events),
        residual_formula_ids=tuple(sorted(residual)),
        inconsistent_formula_ids=(),
    )


def _private_direct_cross_leaf_names(result: PropagationResult) -> set[str]:
    """Constants a fresh base query can use as one-shot B goals.

    Trig-to-angle outputs are still one-shot query results for base-style
    compute goals.  Topological trig aliases are not leaves: they depend on an
    earlier computed value and must enter the support-plan DAG explicitly.
    """

    return {
        symbol_name(event.constant.symbol)
        for event in result.events
        if ":trig_alias:" not in (event.witness_formula_id or "")
    }


def _trig_alias_output_names(*results: PropagationResult) -> set[str]:
    return {
        symbol_name(event.constant.symbol)
        for result in results
        for event in result.events
        if ":trig_alias:" in (event.witness_formula_id or "")
    }


def _event_domains(events: Iterable[ConstantEvent]) -> set[str]:
    return {event.constant.domain for event in events}


def _route_for_closure(target: ConstantEvent, ancestors: tuple[ConstantEvent, ...]) -> str | None:
    target_domain = target.constant.domain
    support_domains = _event_domains(ancestors)
    witness = _formula_name(target.witness_formula_id)
    if target_domain == "area":
        return "length_angle_to_area"
    if target_domain in {"length", "perimeter", "radius", "arc"}:
        if support_domains & {"angle3", "trig"}:
            return "angle_to_length"
        if witness in {
            "polygon_perimeter",
            "circle_circumference",
            "arc_length",
            "circle_area",
            "sector_area",
        }:
            return "metric_bridge"
    if target_domain in {"angle3", "trig"} and support_domains & {
        "length",
        "area",
        "perimeter",
        "radius",
        "arc",
    }:
        return "length_to_trig"
    if support_domains and support_domains <= {target_domain}:
        return "local_compute"
    return None


def _action_events_for_target(
    target: ConstantEvent,
    events: tuple[ConstantEvent, ...],
    *,
    max_actions: int,
) -> tuple[ConstantEvent, ...]:
    ancestors = _event_ancestors(target, events)
    target_angle = _angle_parts(target.constant.symbol)
    action_angle_names = {
        symbol_name(event.constant.symbol)
        for event in ancestors
        if _angle_parts(event.constant.symbol) is not None
    }
    actions = [
        event
        for event in ancestors
        if event.constant.compute_goal
        and event.constant.source == "discovery"
        and event.witness_formula_id != "angle_to_trig"
        and event.event_id != target.event_id
    ]
    compressed: list[ConstantEvent] = []
    for event in actions:
        trig = _trig_parts(event.constant.symbol)
        if trig is not None:
            _kind, a, b, c = trig
            angle_symbol = _angle_symbol_from_names(a, b, c)
            if (
                target_angle == (a, b, c)
                or symbol_name(angle_symbol) in action_angle_names
            ):
                continue
        compressed.append(event)
    dedup: dict[str, ConstantEvent] = {}
    for event in sorted(compressed, key=lambda item: (item.round_index, item.event_id)):
        dedup.setdefault(event.constant.compute_goal or event.event_id, event)
    return tuple(dedup.values())[:max_actions]


def _build_formula_index(*pools: FormulaPool) -> dict[str, FormulaInstance]:
    index: dict[str, FormulaInstance] = {}
    for pool in pools:
        index.update(pool.instances)
    return index


def _event_by_symbol(events: Iterable[ConstantEvent]) -> dict[str, ConstantEvent]:
    by_symbol: dict[str, ConstantEvent] = {}
    for event in events:
        by_symbol.setdefault(symbol_name(event.constant.symbol), event)
    return by_symbol


def _canonical_support_event(
    symbol: Any,
    *,
    event_by_symbol: Mapping[str, ConstantEvent],
) -> ConstantEvent | None:
    trig = _trig_parts(symbol)
    if trig is not None:
        _kind, a, b, c = trig
        angle_event = event_by_symbol.get(symbol_name(_angle_symbol_from_names(a, b, c)))
        if angle_event is not None:
            return angle_event
    return event_by_symbol.get(symbol_name(symbol))


def _formula_can_output_event(
    formula: FormulaInstance,
    target: ConstantEvent,
    *,
    cross_only: bool,
) -> bool:
    if cross_only and formula.formula_domain not in {"cross", "cross_domain"}:
        return False
    if target.constant.domain not in formula.allowed_output_domains:
        return False
    target_name = symbol_name(target.constant.symbol)
    return any(symbol_name(symbol) == target_name for symbol in formula.symbols)


def _event_semantic_transfer_inputs(event: ConstantEvent) -> tuple[str, ...]:
    """Return the semantic parents of an execution-only relative transfer.

    ``ConstantEvent.constant`` names the value that was materialized by the
    numeric solver.  When ``semantic_steps`` is present, its last matching
    transfer says which quantity must be established first in a teaching
    proof.  This is intentionally separate from ``effective_input_symbols``:
    the latter records arithmetic substitution inputs, not proof direction.
    """

    output_name = symbol_name(event.constant.symbol)
    for step in reversed(event.semantic_steps):
        if not isinstance(step, Mapping):
            continue
        if str(step.get("kind") or "") != "relative_transfer":
            continue
        if str(step.get("output_symbol") or "") != output_name:
            continue
        return tuple(
            str(item)
            for item in step.get("input_symbols") or ()
            if str(item)
        )
    return ()


def _event_is_semantically_independent_leaf(
    event: ConstantEvent,
    *,
    formula_index: Mapping[str, FormulaInstance],
) -> bool:
    """Whether a mounted value may be used as a teaching leaf.

    A formula-projected event such as ``DE`` obtained through
    ``Pythagorean -> BE -> (BE = DE)`` is numerically known, but it is not a
    pedagogically independent prior fact.  Letting it become a leaf reverses
    the chain when the target is ``BE``.  Formula roots without a registered
    formula (for example an immutable angle closure) remain valid leaves.
    """

    if _event_semantic_transfer_inputs(event):
        return False
    formula = formula_index.get(event.witness_formula_id or "")
    return formula is None or _formula_can_output_event(
        formula,
        event,
        cross_only=False,
    )


def _event_matches_declared_semantic_transfer(
    event: ConstantEvent,
    *,
    formula_index: Mapping[str, FormulaInstance],
) -> bool:
    """Whether an event variant is the exact transfer named by its trace."""

    transfer_inputs = _event_semantic_transfer_inputs(event)
    if not transfer_inputs:
        return False
    formula = formula_index.get(event.witness_formula_id or "")
    if formula is None:
        return False
    output_name = symbol_name(event.constant.symbol)
    formula_inputs = {
        symbol_name(symbol)
        for symbol in formula.symbols
        if symbol_name(symbol) != output_name
    }


def _base_direct_certificates(
    result: PropagationResult,
    *,
    capability_kind: str = "cross_domain_direct",
) -> tuple[dict[str, Any], ...]:
    """Serialize immutable one-step teaching certificates for direct leaves.

    These values are intentionally *not* candidates.  The event is retained
    in the bounded planning universe so another target may select it as an
    explicit B goal, while the target symbol remains forbidden as A for every
    later closure route.
    """

    premise_symbols = {
        symbol_name(symbol)
        for symbol, constant in result.known_constants.items()
        if constant.source == "premise"
    }

    def semantic_dependency_certificate(event: ConstantEvent) -> dict[str, Any]:
        """State which non-premise values a direct event truly requires.

        A direct closure event may have been numerically evaluated after other
        derived constants were mounted.  Its affine residual can therefore be
        deceptively small (or even constant).  This audit reconstructs the
        dependency boundary from the geometric formula instances instead of
        mistaking solver cache contents for givens.
        """

        target = symbol_name(event.constant.symbol)
        semantic_evidence = [
            item
            for item in event.presentation_evidence
            if isinstance(item, Mapping)
            and str(item.get("formula_name") or "")
            not in {"", "minimal_equation_system", "length_affine_linearization"}
        ]
        semantic_formula_ids = tuple(sorted({
            str(item.get("formula_id")) for item in semantic_evidence
            if item.get("formula_id")
        }))
        semantic_symbols = {
            str(symbol)
            for item in semantic_evidence
            for symbol in (item.get("symbols") or ())
            if str(symbol)
        }
        # Symbols eliminated inside a verified joint system (AB/AD in this
        # example) are algebraic unknowns, not prior teaching actions.
        internal_symbols: set[str] = set()
        for item in event.presentation_evidence:
            if not isinstance(item, Mapping) or item.get("evidence_type") != "minimal_linear_system":
                continue
            for row in item.get("equations") or ():
                if not isinstance(row, Mapping):
                    continue
                equation_text = str(row.get("equation") or "")
                if not equation_text:
                    continue
                try:
                    equation = sp.sympify(equation_text)
                except Exception:
                    continue
                internal_symbols.update(
                    str(symbol)
                    for symbol in equation.free_symbols
                    if str(symbol) != target and str(symbol) in semantic_symbols
                )
        required_symbols = sorted(
            semantic_symbols - {target} - premise_symbols - internal_symbols
        )
        legacy_inputs = tuple(str(item) for item in event.teaching_input_symbols if str(item))
        return {
            "status": "verified" if semantic_evidence else "opaque",
            "target_symbol": target,
            "premise_symbols": sorted(premise_symbols),
            "semantic_formula_ids": list(semantic_formula_ids),
            "semantic_symbols": sorted(semantic_symbols),
            "joint_internal_symbols": sorted(internal_symbols),
            "required_computed_symbols": required_symbols,
            "unexpected_legacy_teaching_symbols": sorted(
                set(legacy_inputs) - set(required_symbols)
            ),
            "closed_under_dsl_premises": bool(semantic_evidence) and not required_symbols,
        }

    certificates: list[dict[str, Any]] = []
    for event in result.events:
        if ":trig_alias:" in (event.witness_formula_id or ""):
            continue
        goal = event.constant.compute_goal
        if not goal:
            continue
        dependency = semantic_dependency_certificate(event)
        certificates.append(
            {
                "target_symbol": symbol_name(event.constant.symbol),
                "compute_goal": goal,
                "event_id": event.event_id,
                "witness_formula_id": event.witness_formula_id,
                "effective_input_symbols": list(event.effective_input_symbols),
                "teaching_input_symbols": list(event.teaching_input_symbols),
                "support_event_ids": list(event.support_event_ids),
                "presentation_evidence": list(event.presentation_evidence),
                "event": event.to_dict(),
                "source": "initial_replay_capability",
                "capability_kind": capability_kind,
                "semantic_dependency_certificate": dependency,
                "replay_scope": (
                    "original_dsl_single_goal"
                    if dependency["closed_under_dsl_premises"]
                    else "requires_materialized_inputs"
                ),
            }
        )
    return tuple(sorted(certificates, key=lambda item: (item["target_symbol"], item["event_id"])))


def _event_from_base_direct_certificate(
    certificate: Mapping[str, Any],
) -> ConstantEvent | None:
    """Rehydrate an inherited root certificate as an expandable B event."""

    raw = certificate.get("event")
    if not isinstance(raw, Mapping) or sp is None:
        return None
    constant = raw.get("constant")
    if not isinstance(constant, Mapping):
        return None
    symbol_text = str(constant.get("symbol") or certificate.get("target_symbol") or "")
    goal = str(constant.get("compute_goal") or certificate.get("compute_goal") or "")
    domain = str(constant.get("domain") or domain_for_symbol(symbol_text) or "")
    if not symbol_text or not goal or domain not in {
        "length", "ratio", "angle3", "trig", "area", "perimeter", "radius", "arc"
    }:
        return None
    try:
        value = sp.sympify(str(constant.get("value") or "0"))
    except Exception:
        value = sp.Symbol(f"BASE_DIRECT_VALUE__{symbol_text}")
    return ConstantEvent(
        event_id=str(raw.get("event_id") or certificate.get("event_id") or f"base_direct:{symbol_text}"),
        constant=KnownConstant(
            symbol=sp.Symbol(symbol_text),
            value=value,
            domain=domain,  # type: ignore[arg-type]
            source="private",
            statement=constant.get("statement"),
            compute_goal=goal,
            provenance_ids=tuple(str(item) for item in constant.get("provenance_ids") or ()),
        ),
        branch=str(raw.get("branch") or "base_direct_inherited"),
        round_index=int(raw.get("round_index") or 0),
        witness_formula_id=str(raw.get("witness_formula_id") or certificate.get("witness_formula_id") or "") or None,
        support_event_ids=tuple(str(item) for item in raw.get("support_event_ids") or ()),
        support_formula_ids=tuple(str(item) for item in raw.get("support_formula_ids") or ()),
        known_names_before=tuple(str(item) for item in raw.get("known_names_before") or ()),
        effective_input_symbols=tuple(str(item) for item in raw.get("effective_input_symbols") or ()),
        materialization_input_symbols=tuple(
            str(item)
            for item in (
                raw.get("materialization_input_symbols")
                or raw.get("effective_input_symbols")
                or ()
            )
        ),
        teaching_input_symbols=tuple(
            str(item)
            for item in (
                raw.get("teaching_input_symbols")
                or raw.get("materialization_input_symbols")
                or raw.get("effective_input_symbols")
                or ()
            )
        ),
        structural_proof_bundle=dict(raw.get("structural_proof_bundle") or {}),
        presentation_evidence=tuple(
            dict(item) for item in raw.get("presentation_evidence") or () if isinstance(item, Mapping)
        ),
        linearization_trace=tuple(
            dict(item) for item in raw.get("linearization_trace") or () if isinstance(item, Mapping)
        ),
        semantic_steps=tuple(
            dict(item) for item in raw.get("semantic_steps") or () if isinstance(item, Mapping)
        ),
    )
    return formula_inputs == set(transfer_inputs)


def _formula_name_static_rank(
    name: str,
    target_domain: str | None,
    formula_id: str = "",
) -> int:
    if target_domain == "area":
        return {
            "area_const": 0,
            "area_affine": 0,
            "midpoint_area_halving": 0,
            "sconst": 0,
            "triangle_area_base_height": 1,
            "rectangle_area": 1,
            "square_area": 1,
            "triangle_area_sine": 2,
            "parallelogram_area_sine": 2,
            "rhombus_diagonals": 1,
            "heron": 4,
            "heron_area": 4,
            "triangle_split_area": 9,
            "area_split": 9,
        }.get(name, 5)
    if target_domain in {"length", "perimeter", "radius", "arc"}:
        return {
            "minimal_equation_system": -1,
            "length_affine": 0,
            "midp_length_halving": 0,
            "right_triangle_pythagorean": 1,
            "right_triangle_pythagorean_from_angle": 1,
            "pythagorean": 1,
            "law_of_cosines": 2,
            # Formula family is only a tie-breaker after teaching-plan cost;
            # do not make an indirect Pythagorean route beat a one-step
            # trigonometric certificate solely by static category.
            "right_triangle_sin": 1,
            "right_triangle_cos": 1,
            "right_triangle_tan": 1,
            "law_of_sines": 4,
            "polygon_perimeter": 5,
            "circle_circumference": 5,
            "circle_area": 5,
            "sector_area": 5,
            "arc_length": 5,
        }.get(name, 6)
    if target_domain == "angle3":
        if name in {"angle3_const", "angle_affine_closure"}:
            return 0
        # ``angle3_supp`` is a valid topology witness in its own right.  It
        # must be considered beside equality witnesses; otherwise a spurious
        #/earlier equality can hide the shorter supplementary-angle route.
        if "angle3_supp" in formula_id:
            return 0
        if name == "angle3_eq" or (
            "angle3_eq" in formula_id and ":trig_alias:" not in formula_id
        ):
            return 1
        if ":trig_alias:" in formula_id:
            return 2
        if name in {"angle3_topology", "same_ray", "opposite_ray"}:
            return 3
        if name == "global_angle_split_numeric" or "global_angle_split_numeric" in formula_id:
            return 4
        return {
            "triangle_sum": 5,
            "supplementary": 5,
            "parallel_transversal": 6,
            "trig_to_angle3": 8,
            "right_triangle_sin": 9,
            "right_triangle_cos": 9,
            "right_triangle_tan": 9,
            "law_of_cosines": 10,
            "law_of_sines": 10,
        }.get(name, 7)
    if target_domain == "trig":
        return {
            "angle_to_trig": 0,
            "trig_alias": 1,
            "right_triangle_sin": 2,
            "right_triangle_cos": 2,
            "right_triangle_tan": 2,
            "law_of_cosines": 3,
            "law_of_sines": 3,
        }.get(name, 4)
    return 9


def _formula_static_rank(formula: FormulaInstance, target_domain: str | None) -> int:
    return _formula_name_static_rank(
        formula.formula_name,
        target_domain,
        formula.formula_id or "",
    )


def _event_formula_variants(
    target: ConstantEvent,
    formula_index: Mapping[str, FormulaInstance],
    *,
    cross_only: bool,
    max_variants: int | None = None,
) -> tuple[ConstantEvent, ...]:
    variants: list[ConstantEvent] = []
    seen: set[str] = set()
    seen_semantic_variants: set[tuple[Any, ...]] = set()

    def semantic_variant_key(event: ConstantEvent) -> tuple[Any, ...]:
        """Collapse duplicate formula ids without collapsing proof routes.

        Formula pools often contain several IDs for the same geometric move.
        Keep distinct formula families and distinct concrete input symbols, so
        ``angle3_supp AOB AOD`` survives beside ``angle3_eq COD AOD`` while
        repeated copies of either witness do not consume the bounded budget.
        """

        formula = formula_index.get(event.witness_formula_id or "")
        if formula is None:
            return (event.witness_formula_id or "",)
        target_name = symbol_name(event.constant.symbol)
        input_names = tuple(
            sorted(
                symbol_name(symbol)
                for symbol in formula.symbols
                if symbol_name(symbol) != target_name
            )
        )
        return (formula.formula_name, input_names)

    if target.witness_formula_id:
        witness_formula = formula_index.get(target.witness_formula_id)
        # The discovery witness may be an execution-only result of relative
        # substitution.  Keep it for numeric audit, but do not offer it as a
        # teaching option unless that formula can actually establish this
        # event's symbol.  The valid relative-transfer formula will still be
        # considered below and will expose its true input direction.
        witness_is_semantic_output = (
            witness_formula is not None
            and _formula_can_output_event(
                witness_formula,
                target,
                cross_only=cross_only,
            )
        )
        if witness_is_semantic_output or (
            witness_formula is None
            and not cross_only
            and not _event_semantic_transfer_inputs(target)
        ):
            variants.append(target)
            seen.add(target.witness_formula_id)
            seen_semantic_variants.add(semantic_variant_key(target))
    for formula in sorted(
        formula_index.values(),
        key=lambda item: (
            _formula_static_rank(item, target.constant.domain),
            item.formula_id,
        ),
    ):
        if formula.formula_id in seen:
            continue
        if not _formula_can_output_event(formula, target, cross_only=cross_only):
            continue
        variant = replace(
            target,
            witness_formula_id=formula.formula_id,
            support_event_ids=(),
            effective_input_symbols=(),
            # These fields describe the formula that originally discovered
            # the constant.  Once a planning variant selects another valid
            # formula, retaining them makes `_event_input_names` silently
            # reuse (for example) Heron's three sides for a midpoint-area
            # theorem.  Empty values deliberately fall back to the selected
            # FormulaInstance's own symbols.
            materialization_input_symbols=(),
            teaching_input_symbols=(),
        )
        semantic_key = semantic_variant_key(variant)
        if semantic_key in seen_semantic_variants:
            continue
        variants.append(variant)
        seen.add(formula.formula_id)
        seen_semantic_variants.add(semantic_key)
    ranked = tuple(sorted(variants, key=lambda event: (
        _formula_static_rank(
            formula_index[event.witness_formula_id],
            event.constant.domain,
        )
        if event.witness_formula_id in formula_index
        else 99,
        event.witness_formula_id or "",
        event.event_id,
    )))
    return ranked if max_variants is None else ranked[:max_variants]


def _minimal_support_events_for_formula(
    *,
    target: ConstantEvent,
    core_formula: FormulaInstance,
    events: tuple[ConstantEvent, ...],
    materialized_names: set[str],
    max_actions: int,
) -> tuple[ConstantEvent, ...] | None:
    target_name = symbol_name(target.constant.symbol)
    by_symbol = _event_by_symbol(events)
    actions: list[ConstantEvent] = []
    unresolved: list[str] = []
    for symbol in sorted(core_formula.symbols, key=symbol_name):
        name = symbol_name(symbol)
        if name == target_name or name in materialized_names:
            continue
        event = _canonical_support_event(symbol, event_by_symbol=by_symbol)
        if event is None or not event.constant.compute_goal:
            unresolved.append(name)
            continue
        actions.append(event)
    if unresolved:
        return None
    dedup: dict[str, ConstantEvent] = {}
    for event in sorted(actions, key=lambda item: (item.round_index, item.event_id)):
        dedup.setdefault(event.constant.compute_goal or event.event_id, event)
    return tuple(dedup.values())[:max_actions]


def _candidate_confidence(
    *,
    target: ConstantEvent,
    actions: tuple[ConstantEvent, ...],
    core_formula: FormulaInstance,
) -> str:
    if not actions:
        return "low"
    witness_name = _formula_name(target.witness_formula_id)
    has_internal_bridge = any(
        (event.witness_formula_id or "").startswith(("trig_to_angle3", "angle_to_trig"))
        or ":trig_alias:" in (event.witness_formula_id or "")
        for event in actions
    )
    has_trig_action = any(event.constant.domain == "trig" for event in actions)
    if witness_name in {
        "law_of_cosines",
        "law_of_sines",
        "right_triangle_sin",
        "right_triangle_cos",
        "right_triangle_tan",
        "triangle_area_sine",
        "triangle_area_base_height",
        "heron_area",
    } and not has_trig_action:
        return "medium" if has_internal_bridge else "high"
    return "medium"


def _is_cross_event(
    event: ConstantEvent,
    formula_index: Mapping[str, FormulaInstance],
) -> bool:
    formula = formula_index.get(event.witness_formula_id or "")
    return formula is not None and formula.formula_domain in {"cross", "cross_domain"}


def _event_can_be_planned(formula: FormulaInstance) -> bool:
    return formula.formula_domain in {"length", "angle3", "area", "cross", "cross_domain"}


def _symbol_domain_name(name: str) -> str | None:
    prefix = name.split("__", 1)[0]
    if prefix == "LEN":
        return "length"
    if prefix == "ANG3":
        return "angle3"
    if prefix in {"SIN", "COS", "TAN"}:
        return "trig"
    if prefix == "AREA":
        return "area"
    if prefix == "PERIM":
        return "perimeter"
    if prefix == "RAD":
        return "radius"
    if prefix == "ARC":
        return "arc"
    return None


def _event_input_names(
    event: ConstantEvent,
    formula: FormulaInstance,
) -> tuple[str, ...]:
    """Return the concrete formula inputs known when this event was solved.

    FormulaInstance.symbols is a structural superset.  An event's recorded
    effective inputs are the symbols that were actually substituted at the
    solve instant, after the current discovery state and relative facts had
    been applied.
    """

    if event.materialization_input_symbols:
        return event.materialization_input_symbols
    if event.effective_input_symbols:
        return event.effective_input_symbols
    target_name = symbol_name(event.constant.symbol)
    return tuple(
        symbol_name(symbol)
        for symbol in sorted(formula.symbols, key=symbol_name)
        if symbol_name(symbol) != target_name
    )


def _event_for_input(
    name: str,
    *,
    event_by_symbol: Mapping[str, ConstantEvent],
) -> ConstantEvent | None:
    event = event_by_symbol.get(name)
    if event is None:
        return None
    return _canonical_support_event(event.constant.symbol, event_by_symbol=event_by_symbol)


def _events_for_input(
    name: str,
    *,
    event_by_symbol: Mapping[str, ConstantEvent],
    formula_index: Mapping[str, FormulaInstance],
) -> tuple[ConstantEvent, ...]:
    event = event_by_symbol.get(name)
    if event is None:
        return ()
    canonical = _canonical_support_event(event.constant.symbol, event_by_symbol=event_by_symbol)
    if canonical is None:
        canonical = event
    return _event_formula_variants(
        canonical,
        formula_index,
        cross_only=False,
        max_variants=_MAX_PROOF_VARIANTS,
    )


def _input_is_committed_or_private_bridge(name: str, committed_names: set[str]) -> bool:
    """Whether a formula input is usable from the current base-style state.

    A committed angle is not a globally committed SIN/COS/TAN constant.  Base
    nevertheless derives its trig value inside the private goal solver.  The
    planner models that as a private bridge, while keeping the shared table
    unchanged.
    """

    if name in committed_names:
        return True
    parts = name.split("__")
    if len(parts) != 4 or parts[0] not in {"SIN", "COS", "TAN"}:
        return False
    _kind, a, b, c = parts
    return (
        symbol_name(_angle_symbol_from_names(a, b, c)) in committed_names
        or symbol_name(_angle_symbol_from_names(c, b, a)) in committed_names
    )


def _angle_cycle_key(a: str, b: str, c: str) -> tuple[str, str, tuple[str, str]]:
    endpoints = tuple(sorted((a.lower(), c.lower())))
    return ("angle_family", b.lower(), endpoints)


def _goal_cycle_key(goal: str | None) -> tuple[Any, ...] | None:
    if not goal:
        return None
    try:
        spec = ComputeGoalSpec.from_text(goal)
    except Exception:
        return ("goal", " ".join(str(goal).split()).lower())
    tokens = tuple(token.lower() for token in spec.tokens)
    if len(tokens) == 3 and tokens[0] == "lcompute":
        return ("length", tuple(sorted(tokens[1:])))
    if len(tokens) == 4 and tokens[0] in {
        "angle3_compute",
        "sin_compute",
        "cos_compute",
        "tan_compute",
    }:
        return _angle_cycle_key(tokens[1], tokens[2], tokens[3])
    if len(tokens) >= 3 and tokens[0] == "scompute" and tokens[1] == "triangle":
        return ("area", "triangle", tuple(sorted(tokens[2:])))
    return ("goal", spec.display.lower())


def _symbol_cycle_key(name: str) -> tuple[Any, ...] | None:
    parts = name.lower().split("__")
    if len(parts) == 3 and parts[0] == "len":
        return ("length", tuple(sorted(parts[1:])))
    if len(parts) == 4 and parts[0] in {"ang3", "angle3", "sin", "cos", "tan"}:
        return _angle_cycle_key(parts[1], parts[2], parts[3])
    if len(parts) >= 5 and parts[0] == "area" and parts[1] == "triangle":
        return ("area", "triangle", tuple(sorted(parts[2:])))
    return None


def _goal_symbol_name(goal: str | None) -> str | None:
    if not goal:
        return None
    try:
        spec = ComputeGoalSpec.from_text(goal)
    except Exception:
        return None
    tokens = tuple(token.lower() for token in spec.tokens)
    if len(tokens) == 3 and tokens[0] == "lcompute":
        a, b = tokens[1], tokens[2]
        return f"LEN__{a}__{b}"
    if len(tokens) == 4 and tokens[0] == "angle3_compute":
        a, b, c = tokens[1], tokens[2], tokens[3]
        return f"ANG3__{a}__{b}__{c}"
    if len(tokens) == 4 and tokens[0] in {"sin_compute", "cos_compute", "tan_compute"}:
        prefix = {"sin_compute": "SIN", "cos_compute": "COS", "tan_compute": "TAN"}[tokens[0]]
        a, b, c = tokens[1], tokens[2], tokens[3]
        return f"{prefix}__{a}__{b}__{c}"
    if len(tokens) >= 5 and tokens[0] == "scompute" and tokens[1] == "triangle":
        return "AREA__triangle__" + "__".join(tokens[2:5])
    return None


def _goal_target_priority(goal: str | None) -> int:
    if not goal:
        return 99
    try:
        spec = ComputeGoalSpec.from_text(goal)
    except Exception:
        return 99
    if not spec.tokens:
        return 99
    return {
        "angle3_compute": 0,
        "sin_compute": 1,
        "cos_compute": 2,
        "tan_compute": 3,
    }.get(spec.tokens[0], 0)


def _candidate_has_cycle(candidate: ComputeCandidate) -> bool:
    final_key = _goal_cycle_key(candidate.a_goal.display)
    if final_key is None:
        return False
    action_keys: list[tuple[Any, ...]] = []
    for action in candidate.action_log:
        key = _goal_cycle_key(action)
        if key is not None:
            action_keys.append(key)
    if not action_keys:
        return True
    if action_keys[-1] != final_key:
        return True
    if final_key in action_keys[:-1]:
        return True
    seen: set[tuple[Any, ...]] = set()
    for key in action_keys[:-1]:
        if key in seen:
            return True
        seen.add(key)
    b_keys = [_goal_cycle_key(goal.display) for goal in candidate.b_goals]
    return any(key == final_key for key in b_keys if key is not None)


def _candidate_depends_on_key(
    candidate: ComputeCandidate,
    key: tuple[Any, ...] | None,
) -> bool:
    if key is None:
        return False
    if _goal_cycle_key(candidate.a_goal.display) == key:
        return True
    for goal in candidate.b_goals:
        if _goal_cycle_key(goal.display) == key:
            return True
    plan = candidate.discovery_debug.get("state_tree_plan")
    if not isinstance(plan, Mapping):
        return False
    for step in plan.get("steps") or ():
        if not isinstance(step, Mapping):
            continue
        if _goal_cycle_key(str(step.get("a_goal") or "")) == key:
            return True
        for goal in step.get("b_goals") or ():
            if _goal_cycle_key(str(goal)) == key:
                return True
    return False


def _event_needs_prior_step(
    event: ConstantEvent,
    *,
    formula_index: Mapping[str, FormulaInstance],
    event_by_symbol: Mapping[str, ConstantEvent],
    committed_names: set[str],
    visiting_keys: set[tuple[Any, ...]] | None = None,
    needs_memo: dict[tuple[str, str, tuple[str, ...]], bool] | None = None,
) -> bool:
    """Whether a local dependency must be expanded before it can be used.

    A dependency that base_newclid can plausibly solve as one private compute
    goal should stay in the current B set.  A dependency whose own formula needs
    another unmaterialized compute value must become an earlier state-tree step.
    """

    event_name = symbol_name(event.constant.symbol)
    if event_name in committed_names:
        return False
    needs_memo = needs_memo or {}
    use_memo = not visiting_keys
    memo_key = (
        event_name,
        event.witness_formula_id or "",
        tuple(sorted(committed_names)),
    )
    if use_memo and memo_key in needs_memo:
        return needs_memo[memo_key]

    def remember(result: bool) -> bool:
        if use_memo:
            needs_memo[memo_key] = result
        return result

    visiting_keys = visiting_keys or set()
    event_key = _goal_cycle_key(event.constant.compute_goal) or _symbol_cycle_key(event_name)
    if event_key is not None:
        if event_key in visiting_keys:
            return remember(True)
        visiting_keys.add(event_key)
    formula = formula_index.get(event.witness_formula_id or "")
    if formula is None:
        result = bool(event.support_event_ids)
        if event_key is not None:
            visiting_keys.remove(event_key)
        return remember(result)
    if formula.formula_domain in {"cross", "cross_domain"}:
        if event_key is not None:
            visiting_keys.remove(event_key)
        return remember(True)
    if not _event_can_be_planned(formula):
        result = bool(event.support_event_ids)
        if event_key is not None:
            visiting_keys.remove(event_key)
        return remember(result)
    try:
        for input_name in _event_input_names(event, formula):
            if _input_is_committed_or_private_bridge(input_name, committed_names):
                continue
            dependencies = _events_for_input(
                input_name,
                event_by_symbol=event_by_symbol,
                formula_index=formula_index,
            )
            if not dependencies:
                return remember(True)
            has_one_shot_variant = False
            for dependency in dependencies:
                dependency_formula = formula_index.get(dependency.witness_formula_id or "")
                if dependency_formula is None:
                    if not dependency.support_event_ids:
                        has_one_shot_variant = True
                    continue
                if dependency_formula.formula_domain in {"cross", "cross_domain"}:
                    continue
                if not _event_needs_prior_step(
                    dependency,
                    formula_index=formula_index,
                    event_by_symbol=event_by_symbol,
                    committed_names=committed_names,
                    visiting_keys=visiting_keys,
                    needs_memo=needs_memo,
                ):
                    has_one_shot_variant = True
                    break
            if not has_one_shot_variant:
                return remember(True)
        return remember(False)
    finally:
        if event_key is not None:
            visiting_keys.discard(event_key)


def _plan_cross_chain(
    *,
    target: ConstantEvent,
    formula_index: Mapping[str, FormulaInstance],
    event_by_symbol: Mapping[str, ConstantEvent],
    committed_names: set[str],
    max_actions: int,
) -> tuple[tuple[dict[str, Any], ...], tuple[str, ...]] | None:
    """Plan a provisional S_i-local chain ending in a cross-domain target.

    Discovery may use every derived value at once.  Planning reverses that
    optimism: only constants already committed in S_i, or goals placed earlier
    in this chain, may satisfy a formula input.  Cross-domain dependencies
    become earlier A steps.  In contrast, a local input is kept as its own B
    goal: its internal angle aliases and trig bridges belong to its private
    base-style solve, not to the displayed prerequisite set.
    """

    steps: list[dict[str, Any]] = []
    visiting: set[str] = set()
    needs_prior_memo: dict[tuple[str, str, tuple[str, ...]], bool] = {}
    committed_cycle_keys = {
        key
        for key in (_symbol_cycle_key(name) for name in committed_names)
        if key is not None
    }
    event_by_id = {
        event.event_id: event for event in event_by_symbol.values()
    }

    def is_committed_symbol(name: str) -> bool:
        key = _symbol_cycle_key(name)
        return _input_is_committed_or_private_bridge(name, committed_names) or (
            key is not None and key in committed_cycle_keys
        )

    def commit_event(event: ConstantEvent) -> None:
        name = symbol_name(event.constant.symbol)
        committed_names.add(name)
        key = _goal_cycle_key(event.constant.compute_goal) or _symbol_cycle_key(name)
        if key is not None:
            committed_cycle_keys.add(key)

    def snapshot_state() -> tuple[int, set[str], set[tuple[Any, ...]]]:
        return (len(steps), set(committed_names), set(committed_cycle_keys))

    def restore_state(snapshot: tuple[int, set[str], set[tuple[Any, ...]]]) -> None:
        step_count, names, keys = snapshot
        del steps[step_count:]
        committed_names.clear()
        committed_names.update(names)
        committed_cycle_keys.clear()
        committed_cycle_keys.update(keys)

    def event_static_key(event: ConstantEvent) -> tuple[Any, ...]:
        formula = formula_index.get(event.witness_formula_id or "")
        formula_rank = (
            _formula_static_rank(formula, event.constant.domain)
            if formula is not None
            else 99
        )
        input_count = len(_event_input_names(event, formula)) if formula is not None else 99
        return (formula_rank, input_count, event.round_index, event.event_id)

    def event_needs_prior_step_fast(event: ConstantEvent) -> bool:
        event_name = symbol_name(event.constant.symbol)
        if is_committed_symbol(event_name):
            return False
        formula = formula_index.get(event.witness_formula_id or "")
        if formula is None:
            return bool(event.support_event_ids)
        if formula.formula_domain in {"cross", "cross_domain"}:
            return True
        if not _event_can_be_planned(formula):
            return bool(event.support_event_ids)
        for input_name in _event_input_names(event, formula):
            if is_committed_symbol(input_name):
                continue
            dependencies = _events_for_input(
                input_name,
                event_by_symbol=event_by_symbol,
                formula_index=formula_index,
            )
            if not dependencies:
                return True
            if all(
                (
                    formula_index.get(dependency.witness_formula_id or "") is not None
                    and formula_index[dependency.witness_formula_id or ""].formula_domain
                    in {"cross", "cross_domain"}
                )
                for dependency in dependencies
            ):
                return True
        return False

    def added_steps_key(added_steps: tuple[dict[str, Any], ...]) -> tuple[Any, ...]:
        return (
            len(added_steps),
            sum(len(step["b_events"]) for step in added_steps),
            tuple(
                _formula_static_rank(step["core_formula"], step["a_domain"])
                for step in added_steps
            ),
            tuple(step["a_goal"] for step in added_steps),
        )

    def resolve_best_event(
        variants: tuple[ConstantEvent, ...],
        *,
        require_cross_step: bool = False,
    ) -> bool:
        base_snapshot = snapshot_state()
        best_snapshot: tuple[int, set[str], set[tuple[Any, ...]]] | None = None
        best_key: tuple[Any, ...] | None = None
        for variant in sorted(variants, key=event_static_key):
            restore_state(base_snapshot)
            if not resolve_event(variant, require_cross_step=require_cross_step):
                continue
            candidate_snapshot = snapshot_state()
            added = tuple(steps[base_snapshot[0] :])
            key = added_steps_key(added)
            if best_key is None or key < best_key:
                best_key = key
                best_snapshot = candidate_snapshot
        restore_state(base_snapshot)
        if best_snapshot is None:
            return False
        restore_state(best_snapshot)
        return True

    def resolve_event(event: ConstantEvent, *, require_cross_step: bool = False) -> bool:
        target_name = symbol_name(event.constant.symbol)
        target_key = _goal_cycle_key(event.constant.compute_goal) or _symbol_cycle_key(target_name)
        if target_name in committed_names or (
            target_key is not None and target_key in committed_cycle_keys
        ):
            return True
        if target_name in visiting:
            return False
        formula = formula_index.get(event.witness_formula_id or "")
        if formula is None:
            if require_cross_step or not event.support_event_ids:
                return False
            visiting.add(target_name)
            try:
                for support_event_id in event.support_event_ids:
                    support_event = event_by_id.get(support_event_id)
                    if support_event is None:
                        return False
                    if not resolve_event(support_event):
                        return False
                commit_event(event)
                return True
            finally:
                visiting.remove(target_name)
        is_cross = formula.formula_domain in {"cross", "cross_domain"}
        if require_cross_step and not is_cross:
            return False
        if not _event_can_be_planned(formula):
            return False
        if not event.constant.compute_goal:
            return False
        visiting.add(target_name)
        try:
            # First materialize any prerequisite that cannot be used from the
            # current base-style state.  Cross-domain events and local topology
            # events with compute-only inputs become explicit earlier steps;
            # local one-shot computable values remain in this step's B set.
            for input_name in _event_input_names(event, formula):
                if is_committed_symbol(input_name):
                    continue
                dependencies = _events_for_input(
                    input_name,
                    event_by_symbol=event_by_symbol,
                    formula_index=formula_index,
                )
                if not dependencies:
                    return False
                expandable_dependencies: list[ConstantEvent] = []
                has_one_shot_dependency = False
                for dependency in dependencies:
                    dependency_formula = formula_index.get(dependency.witness_formula_id or "")
                    should_expand = (
                        dependency_formula is not None
                        and dependency_formula.formula_domain in {"cross", "cross_domain"}
                    ) or event_needs_prior_step_fast(dependency)
                    if should_expand:
                        expandable_dependencies.append(dependency)
                    else:
                        has_one_shot_dependency = True
                if (
                    not has_one_shot_dependency
                    and not resolve_best_event(tuple(expandable_dependencies))
                ):
                    return False

            if target_key is not None and target_key in committed_cycle_keys:
                return True

            # This is the actual start of this event's round: all preceding A
            # steps are now committed.  Extract B directly from the core
            # formula, mirroring base's "query then materialize" behavior.
            state_before = tuple(sorted(committed_names))
            direct_new_inputs: list[str] = []
            direct_b_events: list[ConstantEvent] = []
            has_cross_domain_input = False
            for input_name in _event_input_names(event, formula):
                input_domain = _symbol_domain_name(input_name)
                if input_domain is not None and input_domain != event.constant.domain:
                    has_cross_domain_input = True
                if is_committed_symbol(input_name):
                    continue
                dependencies = _events_for_input(
                    input_name,
                    event_by_symbol=event_by_symbol,
                    formula_index=formula_index,
                )
                if not dependencies:
                    return False
                dependency = min(dependencies, key=event_static_key)
                if not dependency.constant.compute_goal:
                    return False
                dependency_key = _goal_cycle_key(dependency.constant.compute_goal)
                if dependency_key is not None and dependency_key == target_key:
                    return False
                direct_new_inputs.append(input_name)
                direct_b_events.append(dependency)
            dedup_b_events: dict[tuple[Any, ...], ConstantEvent] = {}
            for item in direct_b_events:
                item_key = _goal_cycle_key(item.constant.compute_goal)
                if item_key is None:
                    item_key = ("event", item.event_id)
                if item_key in committed_cycle_keys:
                    continue
                dedup_b_events.setdefault(item_key, item)
            b_events = tuple(dedup_b_events.values())
            if len(b_events) > max_actions:
                return False
            has_prior_step = bool(steps)
            steps.append(
                {
                    "a_event": event,
                    "a_goal": event.constant.compute_goal,
                    "a_symbol": target_name,
                    "a_domain": event.constant.domain,
                    "core_formula": formula,
                    "b_events": b_events,
                    "b_goals": tuple(item.constant.compute_goal for item in b_events),
                    "new_input_symbols": tuple(sorted(set(direct_new_inputs))),
                    "state_constant_names_before": state_before,
                    "static_materializability": "formula_inputs_committed",
                    "bootstrap": not b_events and not has_prior_step,
                    "direct_after_prior_state": not b_events and has_prior_step,
                    "has_cross_domain_input": has_cross_domain_input,
                }
            )
            for item in b_events:
                commit_event(item)
            commit_event(event)
            return True
        finally:
            visiting.remove(target_name)

    if not resolve_event(target, require_cross_step=True) or not steps:
        return None
    # A chain needs at least one genuine cross-domain B -> A transition.  Once
    # that transition commits new constants, later cross equations may validly
    # yield A1 -> A2 without a fresh B.
    if not any(
        any(item.constant.domain != step["a_domain"] for item in step["b_events"])
        or bool(step.get("has_cross_domain_input"))
        for step in steps
    ):
        return None
    action_log: list[str] = []
    seen_action_keys: set[tuple[Any, ...]] = set()
    for step in steps:
        for goal in step["b_goals"]:
            key = _goal_cycle_key(goal)
            if key is not None and key in seen_action_keys:
                continue
            if goal:
                action_log.append(goal)
            if key is not None:
                seen_action_keys.add(key)
        key = _goal_cycle_key(step["a_goal"])
        if key is not None and key in seen_action_keys:
            return None
        action_log.append(step["a_goal"])
        if key is not None:
            seen_action_keys.add(key)
    return tuple(steps), tuple(action_log)


def _chain_display(steps: Iterable[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for step in steps:
        goals = [str(goal) for goal in step.get("b_goals", ()) if goal]
        if goals:
            parts.append("{" + ", ".join(goals) + "}")
        a_goal = step.get("a_goal")
        if a_goal:
            parts.append(str(a_goal))
    return " -> ".join(parts)


def _plan_parent_ids(candidate: ComputeCandidate) -> tuple[str, ...]:
    plan = (
        candidate.discovery_debug.get("state_tree_plan")
        if isinstance(candidate.discovery_debug, Mapping)
        else None
    ) or {}
    raw_parent_ids = plan.get("parent_candidate_ids", ())
    if not isinstance(raw_parent_ids, (list, tuple)):
        return ()
    return tuple(str(item) for item in raw_parent_ids)


def _plan_direct_steps(candidate: ComputeCandidate) -> tuple[dict[str, Any], ...]:
    plan = (
        candidate.discovery_debug.get("state_tree_plan")
        if isinstance(candidate.discovery_debug, Mapping)
        else None
    ) or {}
    raw_steps = plan.get("steps", ())
    if not isinstance(raw_steps, (list, tuple)):
        return ()
    return tuple(dict(step) for step in raw_steps if isinstance(step, Mapping))


def _expanded_plan_steps(
    candidate: ComputeCandidate,
    *,
    candidates_by_id: Mapping[str, ComputeCandidate],
    seen_ids: set[str] | None = None,
) -> tuple[dict[str, Any], ...]:
    seen_ids = set(seen_ids or set())
    if candidate.candidate_id in seen_ids:
        return _plan_direct_steps(candidate)
    seen_ids.add(candidate.candidate_id)

    steps: list[dict[str, Any]] = []
    seen_step_keys: set[tuple[tuple[str, ...], str]] = set()
    for parent_id in _plan_parent_ids(candidate):
        parent = candidates_by_id.get(parent_id)
        if parent is None:
            continue
        for step in _expanded_plan_steps(
            parent,
            candidates_by_id=candidates_by_id,
            seen_ids=seen_ids,
        ):
            b_goals = tuple(str(goal) for goal in step.get("b_goals", ()) if goal)
            a_goal = str(step.get("a_goal") or "")
            key = (b_goals, a_goal)
            if key in seen_step_keys:
                continue
            seen_step_keys.add(key)
            steps.append(step)
    for step in _plan_direct_steps(candidate):
        b_goals = tuple(str(goal) for goal in step.get("b_goals", ()) if goal)
        a_goal = str(step.get("a_goal") or "")
        key = (b_goals, a_goal)
        if key in seen_step_keys:
            continue
        seen_step_keys.add(key)
        steps.append(step)
    return tuple(steps)


def _unique_goal_texts(goals: Iterable[Any]) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for goal in goals:
        text = str(goal)
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(text)
    return tuple(ordered)


def _expanded_replay_actions(steps: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    actions: list[str] = []
    for step in steps:
        actions.extend(str(goal) for goal in step.get("b_goals", ()) if goal)
        a_goal = step.get("a_goal")
        if a_goal:
            actions.append(str(a_goal))
    return _unique_goal_texts(actions)


def _display_chain_layer(goals: Iterable[str], *, first_layer: bool) -> str:
    clean_goals = _unique_goal_texts(goals)
    if not clean_goals:
        return ""
    if first_layer and len(clean_goals) > 1:
        return "{" + ", ".join(clean_goals) + "}"
    return " & ".join(clean_goals)


def _expanded_chain_display(steps: Iterable[Mapping[str, Any]]) -> tuple[str, int]:
    ordered_steps = [dict(step) for step in steps]
    if not ordered_steps:
        return "", 0
    layers: list[tuple[str, ...]] = []
    first_b_goals = _unique_goal_texts(ordered_steps[0].get("b_goals", ()))
    if first_b_goals:
        layers.append(first_b_goals)
    for index, step in enumerate(ordered_steps):
        a_goal = str(step.get("a_goal") or "")
        if not a_goal:
            continue
        layer = [a_goal]
        if index + 1 < len(ordered_steps):
            next_b_goals = ordered_steps[index + 1].get("b_goals", ())
            layer.extend(str(goal) for goal in next_b_goals if str(goal) != a_goal)
        layers.append(_unique_goal_texts(layer))
    rendered = [
        _display_chain_layer(layer, first_layer=index == 0)
        for index, layer in enumerate(layers)
        if layer
    ]
    return " -> ".join(part for part in rendered if part), max(0, len(rendered) - 1)


def _with_expanded_state_tree_plan(
    candidate: ComputeCandidate,
    *,
    candidates_by_id: Mapping[str, ComputeCandidate],
) -> ComputeCandidate:
    debug = dict(candidate.discovery_debug)
    raw_plan = debug.get("state_tree_plan")
    if not isinstance(raw_plan, Mapping):
        return candidate
    plan = dict(raw_plan)
    direct_display = str(plan.get("display") or "")
    expanded_steps = _expanded_plan_steps(candidate, candidates_by_id=candidates_by_id)
    expanded_display, thought_depth = _expanded_chain_display(expanded_steps)
    expanded_actions = _expanded_replay_actions(expanded_steps)
    if not expanded_display:
        expanded_display = direct_display
    plan.setdefault("direct_display", direct_display)
    plan["display"] = expanded_display
    plan["expanded_display"] = expanded_display
    plan["expanded_steps"] = list(expanded_steps)
    plan["expanded_replay_actions"] = list(expanded_actions)
    plan["thought_depth"] = thought_depth
    plan["action_depth"] = max(0, len(expanded_actions) - 1)
    debug["state_tree_plan"] = plan
    return replace(candidate, discovery_debug=debug)


def _is_zero_expr(value: Any) -> bool:
    if sp is None:
        return str(value) in {"0", "0.0"}
    try:
        return sp.simplify(value) == 0
    except Exception:
        return str(value) in {"0", "0.0"}


def _is_right_angle_value(value: Any) -> bool:
    if sp is None:
        return str(value) in {"1/2", "0.5"}
    try:
        return sp.simplify(value - sp.Rational(1, 2)) == 0
    except Exception:
        return str(value) in {"1/2", "0.5"}


def _angle_value_from_events(
    *,
    event_by_symbol: Mapping[str, ConstantEvent],
    a: str,
    b: str,
    c: str,
) -> Any | None:
    for angle_symbol in (
        _angle_symbol_from_names(a, b, c),
        _angle_symbol_from_names(c, b, a),
    ):
        event = event_by_symbol.get(symbol_name(angle_symbol))
        if event is not None:
            return event.constant.value
    return None


def _display_formula_for_step(
    step: Mapping[str, Any],
    *,
    event_by_symbol: Mapping[str, ConstantEvent],
) -> dict[str, Any]:
    formula = step["core_formula"]
    payload = formula.to_dict()
    if (
        formula.formula_name != "law_of_cosines"
        or step.get("a_domain") != "length"
        or sp is None
    ):
        return payload

    for symbol in formula.symbols:
        parts = _trig_parts(symbol)
        if parts is None or parts[0] != "cos":
            continue
        _, a, b, c = parts
        cos_event = event_by_symbol.get(symbol_name(symbol))
        angle_value = _angle_value_from_events(
            event_by_symbol=event_by_symbol,
            a=a,
            b=b,
            c=c,
        )
        if not (
            (cos_event is not None and _is_zero_expr(cos_event.constant.value))
            or (angle_value is not None and _is_right_angle_value(angle_value))
        ):
            continue
        try:
            display_equation = formula.equation.subs({symbol: 0})
        except Exception:
            display_equation = formula.equation
        metadata = dict(payload.get("metadata") or {})
        metadata.update(
            {
                "display_alias_of_formula_name": formula.formula_name,
                "display_alias_of_formula_id": formula.formula_id,
                "right_angle_symbol": symbol_name(_angle_symbol_from_names(a, b, c)),
                "right_angle_cos_symbol": symbol_name(symbol),
            }
        )
        payload.update(
            {
                "formula_name": "right_triangle_pythagorean_from_angle",
                "formula_id": formula.formula_id.replace(
                    "law_of_cosines:", "right_triangle_pythagorean_from_angle:", 1
                ),
                "equation": str(display_equation),
                "metadata": metadata,
            }
        )
        return payload
    return payload


def _formula_can_output_target(
    formula: FormulaInstance,
    target: ConstantEvent,
) -> bool:
    return _formula_can_output_event(formula, target, cross_only=True)


def _candidate_target_events(
    target: ConstantEvent,
    formula_index: Mapping[str, FormulaInstance],
) -> tuple[ConstantEvent, ...]:
    """Return target variants using every plausible cross formula for A.

    The discovery closure records the first formula that solved a constant.
    Candidate planning is allowed to choose a later, shorter core formula, as
    long as all of that formula's inputs can be materialized from the same
    fixed-state closure.
    """

    return _event_formula_variants(target, formula_index, cross_only=True)


def _support_target_events(
    target: ConstantEvent,
    formula_index: Mapping[str, FormulaInstance],
) -> tuple[ConstantEvent, ...]:
    """Return target variants that may serve as intermediate plan nodes."""

    return _event_formula_variants(
        target,
        formula_index,
        cross_only=False,
        max_variants=_MAX_PROOF_VARIANTS,
    )


def _event_static_key(
    event: ConstantEvent,
    formula_index: Mapping[str, FormulaInstance],
) -> tuple[Any, ...]:
    formula = formula_index.get(event.witness_formula_id or "")
    formula_rank = (
        _formula_static_rank(formula, event.constant.domain)
        if formula is not None
        else 99
    )
    input_count = len(_event_input_names(event, formula)) if formula is not None else 99
    return (formula_rank, input_count, event.round_index, event.event_id)


def _direct_input_event(
    input_name: str,
    *,
    event_by_symbol: Mapping[str, ConstantEvent],
    formula_index: Mapping[str, FormulaInstance],
    leaf_dependency_names: set[str] | None = None,
    forbidden_symbol: str | None = None,
) -> ConstantEvent | None:
    event = _event_for_input(input_name, event_by_symbol=event_by_symbol)
    if event is None:
        return None
    if (
        leaf_dependency_names is not None
        and input_name in leaf_dependency_names
        and _event_is_semantically_independent_leaf(
            event,
            formula_index=formula_index,
        )
        and (
            not forbidden_symbol
            or not _event_formula_requires_symbol(
                event,
                formula_index=formula_index,
                symbol=forbidden_symbol,
            )
        )
    ):
        return event
    variants = _event_formula_variants(
        event,
        formula_index,
        cross_only=False,
        max_variants=_MAX_PROOF_VARIANTS,
    )
    if forbidden_symbol:
        # A locally cheapest formula can point back to the target currently
        # being planned (BE <- DE while planning DE <- BE).  Do not abandon
        # the whole step in that case: select the next bounded, non-cyclic
        # witness, such as BE from the Pythagorean relation.
        variants = tuple(
            item
            for item in variants
            if not _event_formula_requires_symbol(
                item,
                formula_index=formula_index,
                symbol=forbidden_symbol,
            )
        )
        if not variants:
            return None
    return min(variants or (event,), key=lambda item: _event_static_key(item, formula_index))


def _event_formula_requires_symbol(
    event: ConstantEvent,
    *,
    formula_index: Mapping[str, FormulaInstance],
    symbol: str,
) -> bool:
    # Check semantic transfer direction before the arithmetic substitute list.
    # Example: an execution event for DE may have effective inputs BC and CE,
    # while its semantic route is BC, CE -> BE -> DE.  For a candidate whose
    # target is BE, DE must therefore be rejected as a backwards dependency.
    if symbol in _event_semantic_transfer_inputs(event):
        return True
    formula = formula_index.get(event.witness_formula_id or "")
    if formula is None:
        return symbol in tuple(symbol_name(item) for item in event.effective_input_symbols)
    return symbol in _event_input_names(event, formula)


def _direct_step_for_target(
    *,
    target: ConstantEvent,
    core_formula: FormulaInstance,
    event_by_symbol: Mapping[str, ConstantEvent],
    formula_index: Mapping[str, FormulaInstance],
    materialized_names: set[str],
    leaf_dependency_names: set[str],
    max_actions: int,
    best_plan_by_goal_key: Mapping[tuple[Any, ...], _BestPlanEntry],
    allow_same_domain_step: bool = False,
    allow_unplanned_b_events: bool = False,
) -> tuple[dict[str, Any], tuple[str, ...], tuple[str, ...]] | None:
    target_name = symbol_name(target.constant.symbol)
    target_key = _goal_cycle_key(target.constant.compute_goal) or _symbol_cycle_key(target_name)
    direct_new_inputs: list[str] = []
    direct_b_events: list[ConstantEvent] = []
    has_cross_domain_input = False
    has_semantic_same_domain_input = False
    # Most same-domain values are private algebraic unknowns.  A midpoint
    # area-halving relation is different: its whole-triangle area is the
    # explicit prerequisite for the half-triangle target and must become a B
    # action rather than being silently eliminated.
    structural_same_domain_input = core_formula.formula_name in {
        "midpoint_area_halving",
        "midp_length_halving",
    }

    for input_name in _event_input_names(target, core_formula):
        input_domain = _symbol_domain_name(input_name)
        # The replay solver keeps an algebraic system per domain.  It can
        # eliminate other *same-domain* unknowns while solving this target,
        # so they are not teaching prerequisites.  A boundary crossing is
        # different: values from another system are only visible after they
        # have been explicitly materialized by the DSL or an earlier goal.
        #
        # Do not treat ``ANGLE -> SIN/COS/TAN`` as an invisible private
        # bridge here.  For a trig target the angle must occur earlier in the
        # chain, and for a length/area target the trig value itself must occur
        # earlier.  This mirrors the interactive replay contract exactly.
        if input_domain is None:
            continue
        if input_domain == target.constant.domain:
            # Same-domain formula symbols are often private unknowns that can
            # be eliminated inside one solve.  They become teaching actions
            # only when there is a separate, semantically independent event
            # for the symbol.  Example: AC needs AB in a Pythagorean formula;
            # AB is independently determined by the collinearity + similarity
            # system in geoqa_2340, so omitting it produces an invalid AC leaf.
            same_domain_dependency = _direct_input_event(
                input_name,
                event_by_symbol=event_by_symbol,
                formula_index=formula_index,
                leaf_dependency_names=leaf_dependency_names,
                forbidden_symbol=target_name,
            )
            if not structural_same_domain_input and not (
                same_domain_dependency is not None
                and same_domain_dependency.constant.compute_goal
                and _event_is_semantically_independent_leaf(
                    same_domain_dependency,
                    formula_index=formula_index,
                )
            ):
                continue
            if not structural_same_domain_input:
                has_semantic_same_domain_input = True
        else:
            has_cross_domain_input = True
        if input_name in materialized_names:
            continue
        dependency = (
            same_domain_dependency
            if input_domain == target.constant.domain
            else _direct_input_event(
                input_name,
                event_by_symbol=event_by_symbol,
                formula_index=formula_index,
                leaf_dependency_names=leaf_dependency_names,
                forbidden_symbol=target_name,
            )
        )
        if dependency is None or not dependency.constant.compute_goal:
            return None
        if _event_formula_requires_symbol(
            dependency,
            formula_index=formula_index,
            symbol=target_name,
        ):
            return None
        dependency_key = (
            _goal_cycle_key(dependency.constant.compute_goal)
            or _symbol_cycle_key(symbol_name(dependency.constant.symbol))
        )
        if dependency_key is not None and dependency_key == target_key:
            return None
        parent = best_plan_by_goal_key.get(dependency_key) if dependency_key is not None else None
        if symbol_name(dependency.constant.symbol) not in leaf_dependency_names and parent is None:
            # Area formulas sometimes permit an unplanned mounted input as a
            # compact leaf.  That exception must never bypass a projected
            # relative transfer: DE obtained through BE is not an independent
            # input merely because its numeric value is mounted already.
            if (
                not allow_unplanned_b_events
                or not _event_is_semantically_independent_leaf(
                    dependency,
                    formula_index=formula_index,
                )
            ):
                return None
        if parent is not None and _candidate_depends_on_key(parent.candidate, target_key):
            return None
        direct_new_inputs.append(input_name)
        direct_b_events.append(dependency)

    dedup_b_events: dict[tuple[Any, ...], ConstantEvent] = {}
    parent_ids: list[str] = []
    for item in direct_b_events:
        item_key = _goal_cycle_key(item.constant.compute_goal)
        if item_key is None:
            item_key = ("event", item.event_id)
        dedup_b_events.setdefault(item_key, item)
        parent = best_plan_by_goal_key.get(item_key)
        if parent is not None and parent.candidate.candidate_id not in parent_ids:
            parent_ids.append(parent.candidate.candidate_id)

    b_events = tuple(dedup_b_events.values())
    if len(b_events) > max_actions:
        return None

    chain_has_cross_transition = any(
        item.constant.domain != target.constant.domain for item in b_events
    ) or has_cross_domain_input or structural_same_domain_input or has_semantic_same_domain_input
    if not chain_has_cross_transition and not allow_same_domain_step:
        return None

    step = {
        "a_event": target,
        "a_goal": target.constant.compute_goal,
        "a_symbol": target_name,
        "a_domain": target.constant.domain,
        "core_formula": core_formula,
        "b_events": b_events,
        "b_goals": tuple(item.constant.compute_goal for item in b_events),
        "new_input_symbols": tuple(sorted(set(direct_new_inputs))),
        "state_constant_names_before": tuple(sorted(materialized_names)),
        "static_materializability": "direct_formula_inputs_only",
        "bootstrap": False,
        "direct_after_prior_state": False,
        "has_cross_domain_input": has_cross_domain_input,
        "has_structural_same_domain_input": structural_same_domain_input,
        "has_semantic_same_domain_input": has_semantic_same_domain_input,
    }
    action_log = tuple(goal for goal in (*step["b_goals"], target.constant.compute_goal) if goal)
    return step, action_log, tuple(parent_ids)


def _compressed_length_equation_system_candidate_from_event(
    *,
    target: ConstantEvent,
    events: tuple[ConstantEvent, ...],
    target_skip_names: set[str],
    base_direct_a_forbidden_names: set[str],
    target_skip_goals: set[str],
    materialized_names: set[str],
    known_values_by_name: Mapping[str, Any],
    formula_index: Mapping[str, FormulaInstance],
    construction_dsl: str,
    visual_hints_json: str | None,
    source_problem: str | None,
    max_actions: int,
    trig_replacements: Mapping[str, str],
    lifted_angle_values: Mapping[str, Any],
) -> ComputeCandidate | None:
    """Create a verified leaf-level plan by eliminating event-local aliases.

    Closure events are deliberately chronological: an event for ``AB`` can be
    emitted after ``AC`` has become known, even when the equations producing
    ``AC`` and the equality ``AB = AC`` determine both quantities directly
    from an earlier leaf such as ``CD``.  Candidate planning needs the latter
    view.  This helper is intentionally limited to small length cones so it
    cannot turn general symbolic solving into an unbounded planning cost.
    """

    if sp is None or target.constant.domain != "length":
        return None
    target_name = symbol_name(target.constant.symbol)
    teaching_leaf_names = {
        str(name) for name in target.teaching_input_symbols if str(name)
    }
    if (
        (
            target_name in base_direct_a_forbidden_names
            and not teaching_leaf_names
        )
        or target_name in target_skip_names
        or target.constant.source != "discovery"
        or not target.constant.compute_goal
        or target.constant.compute_goal in target_skip_goals
    ):
        return None

    event_by_id = {event.event_id: event for event in events}
    event_by_symbol = _event_by_symbol(events)
    formula_events: list[tuple[ConstantEvent, FormulaInstance]] = []
    leaf_events: list[ConstantEvent] = []
    seen_event_ids: set[str] = set()
    active_event_ids: set[str] = set()

    def event_formula(event: ConstantEvent) -> FormulaInstance | None:
        """Return the geometric formula behind a closure event when present.

        Numeric affine closure uses an execution-only witness id such as
        ``length_affine_linearization``.  The actual equation is preserved in
        ``presentation_evidence`` so it can be rendered faithfully; use that
        formula here as well, otherwise a final equality such as ``AB = AC``
        disappears from the backtracked certificate.
        """

        formula = formula_index.get(event.witness_formula_id or "")
        if formula is not None:
            return formula
        for evidence in event.presentation_evidence:
            formula_id = evidence.get("formula_id") if isinstance(evidence, Mapping) else None
            if isinstance(formula_id, str):
                formula = formula_index.get(formula_id)
                if formula is not None:
                    return formula
        return None

    def event_relative_formulas(event: ConstantEvent) -> tuple[FormulaInstance, ...]:
        """Recover equality facts retained beside an algebraic event.

        The execution witness for a solved constant can be a Pythagorean
        equation while its indispensable equal-length substitutions are stored
        in ``relative_facts``.  They are part of the certified derivation and
        must participate in backtracking/elimination as well.
        """

        equations = {
            str(fact.get("source_equation"))
            for evidence in event.presentation_evidence
            if isinstance(evidence, Mapping)
            for fact in (evidence.get("relative_facts") or ())
            if isinstance(fact, Mapping) and fact.get("source_equation")
        }
        if not equations:
            return ()
        return tuple(
            formula
            for formula in formula_index.values()
            if formula.formula_domain == "length" and str(formula.equation) in equations
        )

    def visit(event: ConstantEvent, *, is_target: bool = False) -> bool:
        # Formula discovery order is not a logical dependency order: a linear
        # closure can write ``AD = CD`` after it has used a Pythagorean record
        # involving AD.  Permit that independent, later-discovered equation
        # in the certificate.  Reject only an actual recursion cycle.
        if event.event_id in active_event_ids:
            return False
        if event.event_id in seen_event_ids:
            return True
        active_event_ids.add(event.event_id)
        try:
            formula = event_formula(event)
            if formula is None:
                return False

            # A designated teaching input is the actionable frontier.  Other
            # no-parent events may be solver-mounted direct certificates whose
            # formulas still need to be expanded into the joint system.  The
            # old unconditional leaf boundary made AC look independent while
            # the actual CD proof still depended on DF through the ACF and
            # collinearity equations.
            if not is_target and not event.support_event_ids:
                if event.constant.compute_goal:
                    if symbol_name(event.constant.symbol) in teaching_leaf_names:
                        leaf_events.append(event)
                        return True
                else:
                    return False

            formula_events.append((event, formula))
            for relative_formula in event_relative_formulas(event):
                if relative_formula.formula_id != formula.formula_id:
                    formula_events.append((event, relative_formula))
            dependencies: list[ConstantEvent] = []
            for support_id in event.support_event_ids:
                support = event_by_id.get(support_id)
                if support is not None:
                    dependencies.append(support)
            for input_name in _event_input_names(event, formula):
                # The root target is an unknown to be eliminated from the
                # joint system, not a dependency to recursively establish.
                # This matters when an intermediate event (e.g. AC) is
                # represented by a Pythagorean equation containing AB.
                if (
                    input_name in materialized_names
                    or input_name == symbol_name(event.constant.symbol)
                    or input_name == target_name
                ):
                    continue
                input_event = event_by_symbol.get(input_name)
                if input_event is None or input_event.event_id == event.event_id:
                    continue
                dependencies.append(input_event)
            for dependency in sorted(
                {item.event_id: item for item in dependencies}.values(),
                key=lambda item: (item.round_index, item.event_id),
            ):
                if not visit(dependency):
                    return False
            seen_event_ids.add(event.event_id)
            return True
        finally:
            active_event_ids.discard(event.event_id)

    if not visit(target, is_target=True) or len(formula_events) < 2:
        return None
    dedup_leaves = {
        event.event_id: event
        for event in leaf_events
        if event.constant.compute_goal
        and symbol_name(event.constant.symbol) not in materialized_names
    }
    actions = tuple(
        dedup_leaves[event_id]
        for event_id in sorted(dedup_leaves)
    )
    if not actions or len(actions) > max_actions:
        return None

    equations: list[Any] = []
    source_formula_ids: list[str] = []
    all_symbols: set[Any] = set()
    equivalent_symbols: set[str] = {target_name}
    for _event, formula in formula_events:
        try:
            delta = sp.expand(formula.equation.lhs - formula.equation.rhs)
        except Exception:
            return None
        equations.append(delta)
        source_formula_ids.append(formula.formula_id)
        symbols = {
            symbol
            for symbol in getattr(delta, "free_symbols", set())
            if _is_length_symbol(symbol)
        }
        all_symbols.update(symbols)
        if (
            target.constant.symbol in symbols
            and len(symbols) == 2
            and sp.Poly(delta, *sorted(symbols, key=symbol_name)).total_degree() == 1
        ):
            equivalent_symbols.update(symbol_name(symbol) for symbol in symbols)

    leaf_symbols = {event.constant.symbol for event in actions}
    known_symbols = {
        symbol
        for symbol in all_symbols
        if symbol_name(symbol) in materialized_names
    }
    intermediate_symbols = sorted(
        all_symbols - {target.constant.symbol} - leaf_symbols - known_symbols,
        key=symbol_name,
    )
    if not intermediate_symbols:
        return None
    parameter_symbols = sorted(
        all_symbols - set(intermediate_symbols) - {target.constant.symbol},
        key=symbol_name,
    )
    if len(intermediate_symbols) > 4 or len(parameter_symbols) > 6:
        return None

    try:
        basis = sp.groebner(
            equations,
            *intermediate_symbols,
            target.constant.symbol,
            *parameter_symbols,
            order="lex",
        )
    except Exception:
        return None
    derived_options = []
    for polynomial in basis.polys:
        expression = sp.expand(polynomial.as_expr())
        symbols = getattr(expression, "free_symbols", set())
        if (
            target.constant.symbol in symbols
            and not (set(intermediate_symbols) & symbols)
        ):
            derived_options.append(expression)
    if not derived_options:
        return None
    derived = min(
        derived_options,
        key=lambda expression: (sp.count_ops(expression), str(expression)),
    )

    # Validate the derived relation using only root constants and the proposed
    # leaf actions.  The target's already known value is used only as a check,
    # never as an input to the certificate.
    substitutions: dict[Any, Any] = {}
    for symbol in parameter_symbols:
        name = symbol_name(symbol)
        if name in known_values_by_name:
            substitutions[symbol] = known_values_by_name[name]
    for event in actions:
        substitutions[event.constant.symbol] = event.constant.value
    if any(symbol not in substitutions for symbol in parameter_symbols):
        return None
    try:
        numeric_equation = sp.expand(derived.subs(substitutions))
        roots = sp.solve(
            sp.Eq(numeric_equation, 0, evaluate=False),
            target.constant.symbol,
        )
    except Exception:
        return None
    nonnegative_roots: list[Any] = []
    for root in roots if isinstance(roots, list) else [roots]:
        try:
            root = sp.simplify(root)
            numeric_root = float(sp.N(root, 30))
        except Exception:
            continue
        if numeric_root >= -1e-10 and all(
            not _values_equal(root, seen) for seen in nonnegative_roots
        ):
            nonnegative_roots.append(root)
    if (
        len(nonnegative_roots) != 1
        or not _values_equal(nonnegative_roots[0], target.constant.value)
    ):
        return None

    source_formula_ids = list(dict.fromkeys(source_formula_ids))
    formula_digest = hashlib.sha256(
        "|".join(
            (
                target_name,
                *sorted(symbol_name(event.constant.symbol) for event in actions),
                *source_formula_ids,
                str(derived),
            )
        ).encode("utf-8")
    ).hexdigest()[:16]

    # Keep a semantic teaching certificate alongside the compressed equation
    # system.  The latter is intentionally allowed to eliminate intermediate
    # symbols for validation, but it is not a suitable proof plan: for
    # example, eliminating AO from a Pythagorean equation hides the fact that
    # AO is a required geometric input.  Reconstruct the shortest semantic
    # formula chain from the original formula events and expose those inputs
    # explicitly to the teaching-graph builder.
    def _semantic_formula_for_event(
        event: ConstantEvent,
        fallback: FormulaInstance | None,
    ) -> FormulaInstance | None:
        options: list[FormulaInstance] = []
        if fallback is not None:
            options.append(fallback)
        for evidence in event.presentation_evidence:
            formula_id = evidence.get("formula_id")
            if not formula_id:
                continue
            formula = formula_index.get(str(formula_id))
            if formula is not None and formula not in options:
                options.append(formula)
        for formula in options:
            if formula.formula_name not in {
                "minimal_equation_system",
                "length_affine_linearization",
            }:
                return formula
        return fallback

    def _length_goal_for_symbol(symbol: Any) -> str | None:
        name = symbol_name(symbol)
        parts = name.split("__")
        if len(parts) == 3 and parts[0] == "LEN":
            return f"lcompute {parts[1]} {parts[2]}"
        return None

    semantic_formula_by_event_id: dict[str, FormulaInstance] = {}
    for event, formula in formula_events:
        semantic_formula = _semantic_formula_for_event(event, formula)
        if semantic_formula is None:
            continue
        previous = semantic_formula_by_event_id.get(event.event_id)
        if previous is None or previous.formula_name in {
            "minimal_equation_system",
            "length_affine_linearization",
        }:
            semantic_formula_by_event_id[event.event_id] = semantic_formula

    semantic_steps: list[dict[str, Any]] = []
    semantic_seen: set[str] = set()

    def _visit_semantic_event(event: ConstantEvent) -> None:
        if event.event_id in semantic_seen:
            return
        semantic_seen.add(event.event_id)
        formula = semantic_formula_by_event_id.get(event.event_id)
        if formula is None:
            return

        output_symbol = symbol_name(event.constant.symbol)
        input_symbols: list[str] = []
        input_goals: list[str] = []
        for symbol in formula.symbols:
            name = symbol_name(symbol)
            if name == output_symbol or name in known_values_by_name:
                continue
            goal = _length_goal_for_symbol(symbol)
            if goal is None or goal in input_goals:
                continue
            input_symbols.append(name)
            input_goals.append(goal)

        semantic_steps.append(
            {
                "event_id": event.event_id,
                "output_symbol": output_symbol,
                "output_goal": event.constant.compute_goal,
                "formula_id": formula.formula_id,
                "formula_name": formula.formula_name,
                "equation": str(formula.equation),
                "symbols": [symbol_name(symbol) for symbol in formula.symbols],
                "metadata": dict(formula.metadata)
                if isinstance(formula.metadata, Mapping)
                else {},
                "semantic_input_symbols": input_symbols,
                "semantic_input_goals": input_goals,
                "source_statements": list(formula.source_statements),
            }
        )

        for input_symbol in input_symbols:
            input_event = event_by_symbol.get(input_symbol)
            if input_event is not None:
                _visit_semantic_event(input_event)

    _visit_semantic_event(target)
    semantic_required_symbols = sorted(
        {
            symbol
            for item in semantic_steps
            for symbol in item["semantic_input_symbols"]
        }
    )
    core_formula = FormulaInstance(
        formula_id=f"minimal_equation_system:{formula_digest}",
        formula_name="minimal_equation_system",
        equation=sp.Eq(derived, 0, evaluate=False),
        formula_domain="length",
        symbols=tuple(
            sorted(
                {target.constant.symbol, *leaf_symbols, *known_symbols},
                key=symbol_name,
            )
        ),
        structural_dependencies=("backtracked_event_cone", "length_nonnegative"),
        source_statements=tuple(source_formula_ids),
        allowed_output_domains=("length",),
        metadata={
            "equation_kind": "minimal_equation_system",
            "source_formula_ids": source_formula_ids,
            # Persist the original geometric equalities for teaching.  The
            # residual polynomials in ``equations`` are an internal Groebner
            # representation and can start with a negative term, e.g.
            # ``-AB**2 + AD**2 - BD**2``; exposing those residuals produced
            # confusing prose instead of ``AD²=AB²+BD²``.
            "source_equations": list(dict.fromkeys(
                str(formula.equation) for _event, formula in formula_events
            )),
            "derived_equation": str(sp.Eq(derived, 0, evaluate=False)),
            "eliminated_symbols": [symbol_name(symbol) for symbol in intermediate_symbols],
            "leaf_subgoals": [event.constant.compute_goal for event in actions],
            "equivalent_symbols": sorted(equivalent_symbols),
            "teaching_semantic_steps": semantic_steps,
            "teaching_semantic_required_symbols": semantic_required_symbols,
            "validation": {
                "nonnegative_root_count": len(nonnegative_roots),
                "matches_target_event": True,
            },
        },
    )
    b_goals = tuple(event.constant.compute_goal for event in actions if event.constant.compute_goal)
    action_log = tuple((*b_goals, target.constant.compute_goal))
    route = _route_for_closure(target, actions)
    if route is None:
        return None
    step = {
        "a_event": target,
        "a_goal": target.constant.compute_goal,
        "a_symbol": target_name,
        "a_domain": target.constant.domain,
        "core_formula": core_formula,
        "b_events": actions,
        "b_goals": b_goals,
        "new_input_symbols": tuple(symbol_name(event.constant.symbol) for event in actions),
        "state_constant_names_before": tuple(sorted(materialized_names)),
        "static_materializability": "backtracked_minimal_equation_system",
        "bootstrap": False,
        "direct_after_prior_state": False,
        "has_cross_domain_input": False,
    }
    candidate = ComputeCandidate.create(
        construction_dsl=construction_dsl,
        a_goal=target.constant.compute_goal,
        b_goals=b_goals,
        route=route,  # type: ignore[arg-type]
        visual_hints_json=visual_hints_json,
        source_problem=source_problem,
        witness_formula_ids=tuple(source_formula_ids),
        support_constants=tuple(symbol_name(event.constant.symbol) for event in actions),
        support_statements=(),
        discovery_debug={
            "closure_mode": "multi_round_fixed_state",
            "candidate_role": "compressed_equation_system",
            "target_event": target.to_dict(),
            "action_events": [event.to_dict() for event in actions],
            "minimal_support_event_ids": [event.event_id for event in actions],
            "minimal_support_symbols": [symbol_name(event.constant.symbol) for event in actions],
            "chain_has_cross_transition": False,
            "core_formula": core_formula.to_dict(),
            "teaching_semantic_steps": semantic_steps,
            "teaching_semantic_required_symbols": semantic_required_symbols,
            "formula_required_symbols": [
                symbol_name(symbol)
                for symbol in core_formula.symbols
                if symbol_name(symbol) != target_name
            ],
            "confidence": "high",
            "explanation_events": [event.to_dict() for event, _formula in formula_events],
            "ancestor_event_ids": [event.event_id for event, _formula in formula_events[1:]],
            "state_tree_plan": {
                "state_start_constant_names": sorted(materialized_names),
                "planning_mode": "backtracked_minimal_equation_system",
                "candidate_role": "compressed_equation_system",
                "parent_candidate_ids": [],
                "steps": [
                    {
                        "a_event": target.to_dict(),
                        "a_goal": target.constant.compute_goal,
                        "a_symbol": target_name,
                        "a_domain": target.constant.domain,
                        "b_events": [event.to_dict() for event in actions],
                        "b_goals": list(b_goals),
                        "new_input_symbols": list(step["new_input_symbols"]),
                        "state_constant_names_before": list(step["state_constant_names_before"]),
                        "static_materializability": step["static_materializability"],
                        "bootstrap": False,
                        "direct_after_prior_state": False,
                        "core_formula": core_formula.to_dict(),
                        "teaching_semantic_steps": semantic_steps,
                    }
                ],
                "display": _chain_display((step,)),
                "replay_actions": list(action_log),
            },
        },
        action_log=action_log,
        proof_signature="|".join(source_formula_ids),
    )
    candidate = _canonicalize_candidate(
        candidate,
        trig_replacements=trig_replacements,
        lifted_angle_values=lifted_angle_values,
    )
    return None if _candidate_has_cycle(candidate) else candidate


def _candidate_from_event(
    *,
    target: ConstantEvent,
    events: tuple[ConstantEvent, ...],
    target_skip_names: set[str],
    base_direct_a_forbidden_names: set[str],
    target_skip_goals: set[str],
    materialized_names: set[str],
    leaf_dependency_names: set[str],
    formula_index: Mapping[str, FormulaInstance],
    best_plan_by_goal_key: Mapping[tuple[Any, ...], _BestPlanEntry],
    construction_dsl: str,
    visual_hints_json: str | None,
    source_problem: str | None,
    max_actions: int,
    trig_replacements: Mapping[str, str],
    lifted_angle_values: Mapping[str, Any],
    candidate_role: str = "sample_candidate",
    allow_support_formula: bool = False,
) -> ComputeCandidate | None:
    target_name = symbol_name(target.constant.symbol)
    # A direct trig certificate may be present in the frozen replay baseline
    # before the shared planning event list is assembled.  Derive its explicit
    # special-angle bridge locally as a fallback; otherwise the target remains
    # a trig A (or is suppressed as a direct-base value), and no public
    # angle3 candidate can be compared by the final selector.
    if target.constant.compute_goal and target.constant.compute_goal not in trig_replacements:
        trig = _trig_parts(target.constant.symbol)
        if trig is not None and sp is not None:
            kind, a, b, c = trig
            # Inverse trig functions do not symbolically reduce values such as
            # atan(sqrt(3)/3)/pi.  Use the same finite special-angle table as
            # the main lift-map builder before falling back to inverse trig.
            theta = _special_angle_from_values({kind: target.constant.value})
            if theta is None:
                theta = (
                    angle_from_cos_expr(target.constant.value)
                    if kind == "cos"
                    else angle_from_tan_expr(target.constant.value)
                    if kind == "tan"
                    else angle_from_sin_expr(target.constant.value)
                )
            rational = maybe_rational(theta) if theta is not None else None
            if rational is not None and 0 < rational < 1:
                lifted_goal = f"angle3_compute {a} {b} {c}"
                trig_replacements = {
                    **dict(trig_replacements),
                    target.constant.compute_goal: lifted_goal,
                }
                lifted_angle_values = {
                    **dict(lifted_angle_values),
                    lifted_goal: sp.Rational(rational.numerator, rational.denominator),
                }
    # A direct-base quantity can be a teaching B node, but never an A node.
    # The exception is a trig value that is immediately being lifted to a
    # public angle goal.  Its direct certificate is precisely the theorem
    # step needed before the explicit trig->angle bridge; forbidding it here
    # would leave only a longer angle-topology route (geoqa_6695).
    liftable_trig_target = bool(
        target.constant.compute_goal
        and trig_replacements.get(target.constant.compute_goal, "").startswith(
            "angle3_compute "
        )
    )
    if target_name in base_direct_a_forbidden_names and not liftable_trig_target:
        return None
    semantic_transfer_support = bool(_event_semantic_transfer_inputs(target))
    if (
        target_name in target_skip_names or target.constant.source != "discovery"
    ) and not (
        candidate_role == "support_plan" and semantic_transfer_support
    ):
        return None
    if not target.constant.compute_goal:
        return None
    # A root-state angle affine value is a mounted fact, not a new feedback
    # transition.  It can still appear as a B input for another target.
    if target.constant.compute_goal in target_skip_goals:
        return None
    core_formula = formula_index.get(target.witness_formula_id or "")
    allowed_formula_domains = (
        {"length", "angle3", "area", "cross", "cross_domain"}
        if allow_support_formula
        else {"cross", "cross_domain"}
    )
    if core_formula is None or core_formula.formula_domain not in allowed_formula_domains:
        return None
    event_by_symbol = _event_by_symbol(events)
    direct_plan = _direct_step_for_target(
        target=target,
        core_formula=core_formula,
        event_by_symbol=event_by_symbol,
        formula_index=formula_index,
        materialized_names=set(materialized_names),
        leaf_dependency_names=set(leaf_dependency_names),
        max_actions=max_actions,
        best_plan_by_goal_key=best_plan_by_goal_key,
        allow_same_domain_step=allow_support_formula,
        allow_unplanned_b_events=(
            candidate_role == "sample_candidate"
            and core_formula.formula_name == "triangle_area_base_height"
        ),
    )
    if direct_plan is None:
        return None
    final_step, action_log, parent_candidate_ids = direct_plan
    steps = (final_step,)
    actions = tuple(final_step["b_events"])
    route = _route_for_closure(target, actions)
    if route is None and candidate_role == "support_plan":
        route = "local_compute"
    if route is None:
        return None
    b_goals = tuple(goal for goal in action_log[:-1] if goal)
    if not b_goals:
        return None
    if target.constant.compute_goal in b_goals:
        return None
    chain_has_cross_transition = any(
        item.constant.domain != target.constant.domain for item in actions
    ) or bool(final_step.get("has_cross_domain_input")) or bool(
        final_step.get("has_structural_same_domain_input")
    ) or bool(final_step.get("has_semantic_same_domain_input"))
    if not chain_has_cross_transition and candidate_role != "support_plan":
        return None
    candidate = ComputeCandidate.create(
        construction_dsl=construction_dsl,
        a_goal=target.constant.compute_goal,
        b_goals=b_goals,
        route=route,  # type: ignore[arg-type]
        visual_hints_json=visual_hints_json,
        source_problem=source_problem,
        witness_formula_ids=(target.witness_formula_id,) if target.witness_formula_id else (),
        support_constants=tuple(symbol_name(event.constant.symbol) for event in actions),
        support_statements=(),
        discovery_debug={
            "closure_mode": "multi_round_fixed_state",
            "candidate_role": candidate_role,
            "target_event": target.to_dict(),
            "action_events": [event.to_dict() for event in actions],
            "minimal_support_event_ids": [event.event_id for event in actions],
            "minimal_support_symbols": [symbol_name(event.constant.symbol) for event in actions],
            "chain_has_cross_transition": chain_has_cross_transition,
            "core_formula": core_formula.to_dict(),
            "formula_required_symbols": [
                symbol_name(symbol)
                for symbol in core_formula.symbols
                if symbol_name(symbol) != target_name
            ],
            "confidence": _candidate_confidence(
                target=target,
                actions=actions,
                core_formula=core_formula,
            ),
            "explanation_events": [
                event.to_dict() for event in _event_ancestors(target, events)
            ],
            "ancestor_event_ids": [
                event.event_id for event in _event_ancestors(target, events)
            ],
            "state_tree_plan": {
                "state_start_constant_names": sorted(materialized_names),
                "planning_mode": "bottom_up_direct_final_step",
                "candidate_role": candidate_role,
                "parent_candidate_ids": list(parent_candidate_ids),
                "steps": [
                    {
                        "a_event": step["a_event"].to_dict(),
                        "a_goal": step["a_goal"],
                        "a_symbol": step["a_symbol"],
                        "a_domain": step["a_domain"],
                        "b_events": [item.to_dict() for item in step["b_events"]],
                        "b_goals": list(step["b_goals"]),
                        "new_input_symbols": list(step["new_input_symbols"]),
                        "state_constant_names_before": list(step["state_constant_names_before"]),
                        "static_materializability": step["static_materializability"],
                        "bootstrap": step["bootstrap"],
                        "direct_after_prior_state": step["direct_after_prior_state"],
                        "core_formula": _display_formula_for_step(
                            step,
                            event_by_symbol=event_by_symbol,
                        ),
                    }
                    for step in steps
                ],
                "display": _chain_display(steps),
                "replay_actions": list(action_log),
            },
        },
        action_log=action_log,
        proof_signature=core_formula.formula_id,
    )
    canonical_trig_replacements = dict(trig_replacements)
    for goal in action_log[:-1]:
        goal_symbol = _goal_symbol_name(goal)
        if goal_symbol in leaf_dependency_names:
            canonical_trig_replacements.pop(goal, None)
    candidate = _canonicalize_candidate(
        candidate,
        trig_replacements=canonical_trig_replacements,
        lifted_angle_values=lifted_angle_values,
    )
    # Canonicalization can turn a trig target (for example
    # ``cos_compute a b o``) into an ``angle3_compute`` goal.  Re-check the
    # root-angle boundary after that rewrite: otherwise a DDAR-direct angle
    # that is already mounted in S0 can re-enter the A pool through an
    # independently discovered cosine/sine route.
    if candidate.a_goal.display in target_skip_goals:
        return None
    if _candidate_has_cycle(candidate):
        return None
    return candidate


def _bridge_formula_name(witness_formula_id: str | None) -> str | None:
    witness = witness_formula_id or ""
    if witness.startswith("angle_to_trig"):
        return "angle_to_trig"
    if witness.startswith("trig_to_angle3"):
        return "trig_to_angle3"
    if ":trig_alias:" in witness:
        return "trig_alias"
    return None


def _synthetic_bridge_formula(
    target: ConstantEvent,
    support_events: tuple[ConstantEvent, ...],
) -> FormulaInstance | None:
    name = _bridge_formula_name(target.witness_formula_id)
    if name is None or sp is None:
        return None
    support_symbols = tuple(event.constant.symbol for event in support_events)
    symbols = tuple(sorted((target.constant.symbol, *support_symbols), key=symbol_name))
    if support_symbols:
        equation = sp.Eq(target.constant.symbol, support_symbols[0], evaluate=False)
    else:
        equation = sp.Eq(target.constant.symbol, target.constant.symbol, evaluate=False)
    return FormulaInstance(
        formula_id=target.witness_formula_id or name,
        formula_name=name,
        equation=equation,
        formula_domain="angle3",
        symbols=symbols,
        structural_dependencies=("runtime_trig_bridge",),
        source_statements=tuple(event.event_id for event in support_events),
        allowed_output_domains=(target.constant.domain,),
        metadata={"bridge_witness_formula_id": target.witness_formula_id or ""},
    )


def _bridge_support_candidate_from_event(
    *,
    target: ConstantEvent,
    events: tuple[ConstantEvent, ...],
    target_skip_names: set[str],
    base_direct_a_forbidden_names: set[str],
    target_skip_goals: set[str],
    materialized_names: set[str],
    leaf_dependency_names: set[str],
    formula_index: Mapping[str, FormulaInstance],
    best_plan_by_goal_key: Mapping[tuple[Any, ...], _BestPlanEntry],
    construction_dsl: str,
    visual_hints_json: str | None,
    source_problem: str | None,
    max_actions: int,
    trig_replacements: Mapping[str, str],
    lifted_angle_values: Mapping[str, Any],
) -> ComputeCandidate | None:
    target_name = symbol_name(target.constant.symbol)
    if (
        target_name in base_direct_a_forbidden_names
        or target_name in target_skip_names
        or target.constant.source != "discovery"
    ):
        return None
    if not target.constant.compute_goal or _bridge_formula_name(target.witness_formula_id) is None:
        return None
    if target.constant.compute_goal in target_skip_goals:
        return None
    event_by_id = {event.event_id: event for event in events}
    target_key = _goal_cycle_key(target.constant.compute_goal) or _symbol_cycle_key(target_name)
    b_events: list[ConstantEvent] = []
    parent_ids: list[str] = []
    for support_event_id in target.support_event_ids:
        support = event_by_id.get(support_event_id)
        if support is None or not support.constant.compute_goal:
            return None
        support_name = symbol_name(support.constant.symbol)
        if _event_formula_requires_symbol(
            support,
            formula_index=formula_index,
            symbol=target_name,
        ):
            return None
        if _input_is_committed_or_private_bridge(support_name, materialized_names):
            continue
        support_key = (
            _goal_cycle_key(support.constant.compute_goal)
            or _symbol_cycle_key(support_name)
        )
        if support_key is not None and support_key == target_key:
            return None
        parent = best_plan_by_goal_key.get(support_key) if support_key is not None else None
        if support_name not in leaf_dependency_names and parent is None:
            return None
        if parent is not None and _candidate_depends_on_key(parent.candidate, target_key):
            return None
        if parent is not None and parent.candidate.candidate_id not in parent_ids:
            parent_ids.append(parent.candidate.candidate_id)
        b_events.append(support)
    dedup: dict[tuple[Any, ...], ConstantEvent] = {}
    for event in b_events:
        key = _goal_cycle_key(event.constant.compute_goal) or ("event", event.event_id)
        dedup.setdefault(key, event)
    actions = tuple(dedup.values())
    if not actions or len(actions) > max_actions:
        return None
    core_formula = _synthetic_bridge_formula(target, actions)
    if core_formula is None:
        return None
    b_goals = tuple(event.constant.compute_goal for event in actions if event.constant.compute_goal)
    action_log = tuple((*b_goals, target.constant.compute_goal))
    step = {
        "a_event": target,
        "a_goal": target.constant.compute_goal,
        "a_symbol": target_name,
        "a_domain": target.constant.domain,
        "core_formula": core_formula,
        "b_events": actions,
        "b_goals": b_goals,
        "new_input_symbols": tuple(symbol_name(event.constant.symbol) for event in actions),
        "state_constant_names_before": tuple(sorted(materialized_names)),
        "static_materializability": "runtime_bridge_support",
        "bootstrap": False,
        "direct_after_prior_state": False,
        "has_cross_domain_input": any(
            event.constant.domain != target.constant.domain for event in actions
        ),
    }
    candidate = ComputeCandidate.create(
        construction_dsl=construction_dsl,
        a_goal=target.constant.compute_goal,
        b_goals=b_goals,
        route="local_compute",
        visual_hints_json=visual_hints_json,
        source_problem=source_problem,
        witness_formula_ids=(target.witness_formula_id,) if target.witness_formula_id else (),
        support_constants=tuple(symbol_name(event.constant.symbol) for event in actions),
        support_statements=(),
        discovery_debug={
            "closure_mode": "multi_round_fixed_state",
            "candidate_role": "support_plan",
            "target_event": target.to_dict(),
            "action_events": [event.to_dict() for event in actions],
            "minimal_support_event_ids": [event.event_id for event in actions],
            "minimal_support_symbols": [symbol_name(event.constant.symbol) for event in actions],
            "chain_has_cross_transition": bool(step["has_cross_domain_input"]),
            "core_formula": core_formula.to_dict(),
            "formula_required_symbols": [symbol_name(event.constant.symbol) for event in actions],
            "confidence": "medium",
            "explanation_events": [],
            "ancestor_event_ids": list(target.support_event_ids),
            "state_tree_plan": {
                "state_start_constant_names": sorted(materialized_names),
                "planning_mode": "bottom_up_bridge_support_step",
                "candidate_role": "support_plan",
                "parent_candidate_ids": list(parent_ids),
                "steps": [
                    {
                        "a_event": target.to_dict(),
                        "a_goal": target.constant.compute_goal,
                        "a_symbol": target_name,
                        "a_domain": target.constant.domain,
                        "b_events": [event.to_dict() for event in actions],
                        "b_goals": list(b_goals),
                        "new_input_symbols": list(step["new_input_symbols"]),
                        "state_constant_names_before": list(step["state_constant_names_before"]),
                        "static_materializability": step["static_materializability"],
                        "bootstrap": step["bootstrap"],
                        "direct_after_prior_state": step["direct_after_prior_state"],
                        "core_formula": core_formula.to_dict(),
                    }
                ],
                "display": _chain_display((step,)),
                "replay_actions": list(action_log),
            },
        },
        action_log=action_log,
    )
    candidate = _canonicalize_candidate(
        candidate,
        trig_replacements=trig_replacements,
        lifted_angle_values=lifted_angle_values,
    )
    # Keep the same post-canonicalization root-angle guard as the normal event
    # path.  Bridge candidates may also start as a trig goal and become a
    # root-mounted angle after special-value lifting.
    if candidate.a_goal.display in target_skip_goals:
        return None
    if _candidate_has_cycle(candidate):
        return None
    return candidate


def _best_plan_entry(
    candidate: ComputeCandidate,
    *,
    best_plan_by_goal_key: Mapping[tuple[Any, ...], _BestPlanEntry],
) -> _BestPlanEntry | None:
    goal_key = _goal_cycle_key(candidate.a_goal.display)
    if goal_key is None:
        return None
    target_event = candidate.discovery_debug.get("target_event")
    target_symbol = ""
    if isinstance(target_event, Mapping):
        constant = target_event.get("constant")
        if isinstance(constant, Mapping):
            target_symbol = str(constant.get("symbol") or "")
    plan = candidate.discovery_debug.get("state_tree_plan")
    parent_ids: tuple[str, ...] = ()
    if isinstance(plan, Mapping):
        raw_parent_ids = plan.get("parent_candidate_ids", ())
        if isinstance(raw_parent_ids, list):
            parent_ids = tuple(str(item) for item in raw_parent_ids)
    target_domain = ""
    core_formula_name = ""
    core_formula = candidate.discovery_debug.get("core_formula")
    if isinstance(core_formula, Mapping):
        core_formula_name = str(core_formula.get("formula_name") or "")
    if isinstance(target_event, Mapping):
        constant = target_event.get("constant")
        if isinstance(constant, Mapping):
            target_domain = str(constant.get("domain") or "")
    parent_depth = 0
    parent_costs: list[tuple[Any, ...]] = []
    for parent_id in parent_ids:
        for entry in best_plan_by_goal_key.values():
            if entry.candidate.candidate_id == parent_id:
                parent_depth = max(parent_depth, entry.depth)
                parent_costs.append(entry.total_cost)
                break
    witness_name = ""
    if isinstance(target_event, Mapping):
        witness_name = _formula_name(str(target_event.get("witness_formula_id") or ""))
    if core_formula_name:
        witness_name = core_formula_name
    witness_rank = _formula_name_static_rank(witness_name, target_domain)
    edge_cost = (
        len(candidate.b_goals),
        len(candidate.action_log),
        witness_rank,
        witness_name,
        candidate.route,
        candidate.a_goal.display,
        candidate.candidate_id,
    )
    total_cost = (
        _goal_target_priority(candidate.a_goal.display),
        parent_depth + 1,
        len(parent_ids),
        edge_cost,
        tuple(sorted(parent_costs)),
    )
    return _BestPlanEntry(
        candidate=candidate,
        goal_key=goal_key,
        target_symbol=target_symbol,
        parent_candidate_ids=parent_ids,
        depth=parent_depth + 1,
        edge_cost=edge_cost,
        total_cost=total_cost,
    )


def discover_compute_closure_candidates(
    state: ComputeDiscoveryState,
    *,
    construction_dsl: str,
    visual_hints_json: str | None = None,
    source_problem: str | None = None,
    max_rounds: int = 16,
    max_actions_per_candidate: int = 4,
    inherited_base_direct_certificates: Iterable[Mapping[str, Any]] = (),
) -> ComputeInterventionResult:
    """Discover compute candidates by alternating fixed-state formula pools."""

    # Remove only values reachable by *one* cross-domain formula from facts
    # that the replay solver initially owns.  A private closure is useful for
    # discovery, but never proves that one of its values is initially
    # materialized in replay.
    premise_constants = {
        symbol: constant
        for symbol, constant in state.known_constants.items()
        if constant.source == "premise"
    }
    planning_constants, _ = _expand_angle_trig_constants(
        premise_constants,
        branch="baseline",
        start_round=0,
    )
    private_baseline = _run_initial_private_baseline(
        state,
        baseline_constants=state.known_constants,
        max_rounds=max_rounds,
    )
    initial_angle_replay_baseline = _run_initial_angle_replay_baseline(state)
    initial_length_replay_baseline = _run_initial_length_replay_baseline(
        state,
        premise_constants=premise_constants,
    )
    baseline = _run_initial_cross_baseline(
        state,
        baseline_constants=planning_constants,
        max_rounds=1,
    )
    # Initial replay capability is deliberately built only from the frozen
    # original DSL.  In particular, do not seed it with ``private_baseline``:
    # that state contains hidden angle/trig discoveries.
    local_base_direct_certificates = (
        *_base_direct_certificates(
            initial_length_replay_baseline,
            capability_kind="same_domain_local",
        ),
        *_base_direct_certificates(
            baseline,
            capability_kind="cross_domain_direct",
        ),
    )
    # Root certificates are immutable eligibility facts.  Keep them ahead of
    # child-state discoveries so a later proof action cannot replace a shorter
    # base derivation with a longer one.
    certificates_by_symbol: dict[str, dict[str, Any]] = {}
    for certificate in inherited_base_direct_certificates:
        if isinstance(certificate, Mapping) and certificate.get("target_symbol"):
            certificates_by_symbol.setdefault(
                str(certificate["target_symbol"]), dict(certificate)
            )
    for certificate in local_base_direct_certificates:
        certificates_by_symbol.setdefault(str(certificate["target_symbol"]), certificate)
    base_direct_certificates = tuple(
        certificates_by_symbol[key] for key in sorted(certificates_by_symbol)
    )
    # A root event is B-only only if its own semantic certificate closes from
    # DSL premises.  A cached value with unmet inputs (AC <- AB in geoqa_2340)
    # must remain expandable as a support plan instead of becoming a fake leaf.
    base_direct_a_forbidden_names = {
        str(item["target_symbol"])
        for item in base_direct_certificates
        if (
            item.get("target_symbol")
            and str(item.get("replay_scope") or "") == "original_dsl_single_goal"
        )
    }
    # A base-direct certificate is a replayable B capability, not an already
    # materialized fact.  Only numeric facts explicitly present in the DSL may
    # be consumed silently by a later cross-domain formula.
    target_skip_names = _constant_names(premise_constants)
    # Keep the immutable S0 angle-system closure separate from the feedback
    # graph.  Only the angle-only replay baseline is eligible here: the wider
    # private baseline may contain values reached through hidden trig/length
    # constants and therefore is not a one-query base fact.
    base_angle_compute_goals = set(state.base_angle_compute_goals)
    base_angle_compute_goals.update(
        event.constant.compute_goal
        for event in initial_angle_replay_baseline.events
        if (
            event.witness_formula_id == "angle_affine_closure"
            and event.constant.compute_goal
        )
    )
    materialized_names = set(target_skip_names)
    closure = _run_compute_closure(
        state,
        baseline_constants=planning_constants,
        max_rounds=max_rounds,
    )
    angle_pool = _angle_formula_pool(state.angle_records)
    formula_index = _build_formula_index(
        state.length_pool,
        angle_pool,
        state.cross_domain_pool,
    )
    planning_materialized_names = _constant_names(planning_constants)
    planning_known_values = {
        symbol_name(symbol): constant.value
        for symbol, constant in planning_constants.items()
        if not getattr(constant.value, "free_symbols", set())
    }
    # Most private-baseline values remain mounted roots.  The exception is a
    # value whose numeric event was reached only by a recorded semantic
    # relative transfer (for example ``BE -> DE``).  Add those few events to
    # the bounded planning universe so the planner can materialize the
    # transfer in its correct direction instead of treating DE as a leaf.
    semantic_transfer_events = tuple(
        event
        for event in (
            *private_baseline.events,
            *baseline.events,
            *closure.events,
        )
        if _event_semantic_transfer_inputs(event)
    )
    planning_events_list: list[ConstantEvent] = []
    planning_seen_event_ids: set[str] = set()
    for event in (
        *semantic_transfer_events,
        # Keep base-direct events available as explicit, expandable B nodes.
        # Their symbols are nevertheless hard-forbidden as candidate A above.
        *baseline.events,
        *closure.events,
    ):
        if event.event_id in planning_seen_event_ids:
            continue
        planning_seen_event_ids.add(event.event_id)
        planning_events_list.append(event)
    # A certificate inherited from the root may not be rediscovered after a
    # proof action.  Rehydrate it solely as a B-capable planning event.
    for certificate in base_direct_certificates:
        event = _event_from_base_direct_certificate(certificate)
        if event is None or event.event_id in planning_seen_event_ids:
            continue
        planning_seen_event_ids.add(event.event_id)
        planning_events_list.append(event)
    planning_events = tuple(planning_events_list)
    trig_replacements, lifted_angle_values = _trig_lift_map(planning_events)
    planning_event_by_symbol = _event_by_symbol(planning_events)
    raw_leaf_dependency_names = (
        set(target_skip_names)
        | base_direct_a_forbidden_names
    ) - _trig_alias_output_names(
        baseline,
        private_baseline,
    )
    # A mounted private value is a teaching leaf only when its own semantic
    # certificate establishes that same symbol.  This prevents a projected
    # alias such as DE (numerically obtained through BE) from being reused as
    # an allegedly independent input while planning BE.
    leaf_dependency_names = {
        name
        for name in raw_leaf_dependency_names
        if (
            (event := planning_event_by_symbol.get(name)) is None
            or _event_is_semantically_independent_leaf(
                event,
                formula_index=formula_index,
            )
        )
    }
    candidates_by_id: dict[str, ComputeCandidate] = {}
    best_plan_by_goal_key: dict[tuple[Any, ...], _BestPlanEntry] = {}
    plan_alternatives_by_goal_key: dict[
        tuple[Any, ...], list[_BestPlanEntry]
    ] = {}
    ordered_events = sorted(
        {
            event.event_id: event
            for event in (*closure.events, *semantic_transfer_events)
        }.values(),
        key=lambda item: (item.round_index, item.event_id),
    )

    def candidate_parent_ids(candidate: ComputeCandidate) -> tuple[str, ...]:
        plan = (
            candidate.discovery_debug.get("state_tree_plan")
            if isinstance(candidate.discovery_debug, Mapping)
            else None
        ) or {}
        return tuple(str(item) for item in plan.get("parent_candidate_ids", ()))

    def candidate_goal_key(candidate: ComputeCandidate) -> tuple[Any, ...] | None:
        return _goal_cycle_key(candidate.a_goal.display)

    def parent_chain_depends_on_key(
        parent_id: str,
        key: tuple[Any, ...],
        *,
        seen: set[str] | None = None,
    ) -> bool:
        seen = seen or set()
        if parent_id in seen:
            return False
        seen.add(parent_id)
        parent = candidates_by_id.get(parent_id)
        if parent is None:
            return False
        if candidate_goal_key(parent) == key:
            return True
        return any(
            parent_chain_depends_on_key(next_id, key, seen=seen)
            for next_id in candidate_parent_ids(parent)
        )

    def register_candidate(candidate: ComputeCandidate) -> bool:
        entry = _best_plan_entry(
            candidate,
            best_plan_by_goal_key=best_plan_by_goal_key,
        )
        if entry is None:
            candidates_by_id.setdefault(candidate.candidate_id, candidate)
            return False
        if any(
            parent_chain_depends_on_key(parent_id, entry.goal_key)
            for parent_id in entry.parent_candidate_ids
        ):
            return False
        candidates_by_id.setdefault(candidate.candidate_id, candidate)
        alternatives = plan_alternatives_by_goal_key.setdefault(entry.goal_key, [])
        if any(
            existing.candidate.candidate_id == candidate.candidate_id
            for existing in alternatives
        ):
            return False
        alternatives.append(entry)
        alternatives.sort(
            key=lambda item: (item.total_cost, item.candidate.candidate_id)
        )
        del alternatives[_MAX_PLAN_ALTERNATIVES:]
        if not any(
            item.candidate.candidate_id == candidate.candidate_id
            for item in alternatives
        ):
            return False
        previous = best_plan_by_goal_key.get(entry.goal_key)
        best_plan_by_goal_key[entry.goal_key] = alternatives[0]
        return previous is None or (
            previous.candidate.candidate_id != alternatives[0].candidate.candidate_id
            or candidate.candidate_id == alternatives[0].candidate.candidate_id
        )

    for _planning_pass in range(max(1, min(max_rounds, len(ordered_events)))):
        changed = False
        for event in ordered_events:
            support_candidates: list[ComputeCandidate] = []
            for support_variant in _support_target_events(event, formula_index):
                support_formula = formula_index.get(support_variant.witness_formula_id or "")
                if (
                    support_formula is None
                    or support_formula.formula_domain in {"cross", "cross_domain"}
                ):
                    continue
                # A numerical closure event may have been produced by first
                # solving a native quantity and then transferring it through
                # an equality (for example CE -> BE -> DE).  Such an event is
                # a valid *support* only through the declared transfer.  Do
                # not expose every numerically compatible formula variant:
                # that would let a projected DE event masquerade as an
                # independent pythagorean/cosine/sine derivation.
                if (
                    _event_semantic_transfer_inputs(event)
                    and not _event_matches_declared_semantic_transfer(
                        support_variant,
                        formula_index=formula_index,
                    )
                ):
                    continue
                candidate = _candidate_from_event(
                    target=support_variant,
                    events=planning_events,
                    target_skip_names=target_skip_names,
                    base_direct_a_forbidden_names=base_direct_a_forbidden_names,
                    target_skip_goals=base_angle_compute_goals,
                    materialized_names=planning_materialized_names,
                    leaf_dependency_names=leaf_dependency_names,
                    formula_index=formula_index,
                    best_plan_by_goal_key=best_plan_by_goal_key,
                    construction_dsl=construction_dsl,
                    visual_hints_json=visual_hints_json,
                    source_problem=source_problem,
                    max_actions=max_actions_per_candidate,
                    trig_replacements=trig_replacements,
                    lifted_angle_values=lifted_angle_values,
                    candidate_role="support_plan",
                    allow_support_formula=True,
                )
                if candidate is not None:
                    support_candidates.append(candidate)
            bridge_candidate = _bridge_support_candidate_from_event(
                target=event,
                events=planning_events,
                target_skip_names=target_skip_names,
                base_direct_a_forbidden_names=base_direct_a_forbidden_names,
                target_skip_goals=base_angle_compute_goals,
                materialized_names=planning_materialized_names,
                leaf_dependency_names=leaf_dependency_names,
                formula_index=formula_index,
                best_plan_by_goal_key=best_plan_by_goal_key,
                construction_dsl=construction_dsl,
                visual_hints_json=visual_hints_json,
                source_problem=source_problem,
                max_actions=max_actions_per_candidate,
                trig_replacements=trig_replacements,
                lifted_angle_values=lifted_angle_values,
            )
            if bridge_candidate is not None:
                support_candidates.append(bridge_candidate)
            for candidate in support_candidates:
                changed = register_candidate(candidate) or changed

            event_candidates: list[ComputeCandidate] = []
            for target_variant in _candidate_target_events(event, formula_index):
                candidate = _candidate_from_event(
                    target=target_variant,
                    events=planning_events,
                    target_skip_names=target_skip_names,
                    base_direct_a_forbidden_names=base_direct_a_forbidden_names,
                    target_skip_goals=base_angle_compute_goals,
                    materialized_names=planning_materialized_names,
                    leaf_dependency_names=leaf_dependency_names,
                    formula_index=formula_index,
                    best_plan_by_goal_key=best_plan_by_goal_key,
                    construction_dsl=construction_dsl,
                    visual_hints_json=visual_hints_json,
                    source_problem=source_problem,
                    max_actions=max_actions_per_candidate,
                    trig_replacements=trig_replacements,
                    lifted_angle_values=lifted_angle_values,
                )
                if candidate is not None:
                    event_candidates.append(candidate)
                compressed_candidate = _compressed_length_equation_system_candidate_from_event(
                    target=target_variant,
                    events=planning_events,
                    target_skip_names=target_skip_names,
                    base_direct_a_forbidden_names=base_direct_a_forbidden_names,
                    target_skip_goals=base_angle_compute_goals,
                    materialized_names=planning_materialized_names,
                    known_values_by_name=planning_known_values,
                    formula_index=formula_index,
                    construction_dsl=construction_dsl,
                    visual_hints_json=visual_hints_json,
                    source_problem=source_problem,
                    max_actions=max_actions_per_candidate,
                    trig_replacements=trig_replacements,
                    lifted_angle_values=lifted_angle_values,
                )
                if compressed_candidate is not None:
                    event_candidates.append(compressed_candidate)

            # A backtracked equation certificate is deliberately broader than
            # a cross-domain formula application.  In particular, the final
            # equality in a useful cone may be a same-domain relation such as
            # ``AB = AC`` while an earlier cross-domain similarity equation
            # supplies the second equation.  ``_candidate_target_events``
            # only returns cross-domain variants, so it would otherwise never
            # offer the compressed ``CD -> AB`` plan for that common shape.
            # Run once on the event's recorded witness as well; stable
            # candidate ids make this harmless when it duplicates a variant.
            compressed_recorded_candidate = (
                _compressed_length_equation_system_candidate_from_event(
                    target=event,
                    events=planning_events,
                    target_skip_names=target_skip_names,
                    base_direct_a_forbidden_names=base_direct_a_forbidden_names,
                    target_skip_goals=base_angle_compute_goals,
                    materialized_names=planning_materialized_names,
                    known_values_by_name=planning_known_values,
                    formula_index=formula_index,
                    construction_dsl=construction_dsl,
                    visual_hints_json=visual_hints_json,
                    source_problem=source_problem,
                    max_actions=max_actions_per_candidate,
                    trig_replacements=trig_replacements,
                    lifted_angle_values=lifted_angle_values,
                )
            )
            if compressed_recorded_candidate is not None:
                event_candidates.append(compressed_recorded_candidate)
            for candidate in event_candidates:
                changed = register_candidate(candidate) or changed
        if not changed:
            break
    # Export the bounded Pareto frontier, not only the first event that won a
    # local comparison.  The downstream final selector can now compare a
    # complete route (and reject cycles) while the fixed cap keeps this set
    # small.  Parents are expanded from their exact candidate ids so an
    # alternative route is not silently replaced by the current best parent.
    unique = {
        entry.candidate.candidate_id: entry.candidate
        for _, alternatives in sorted(
            plan_alternatives_by_goal_key.items(), key=lambda item: item[0]
        )
        for entry in alternatives
    }
    best_candidate_id_by_goal_key = {
        key: entry.candidate.candidate_id
        for key, entry in best_plan_by_goal_key.items()
    }
    goal_key_by_candidate_id = {
        candidate.candidate_id: candidate_goal_key(candidate)
        for candidate in candidates_by_id.values()
    }
    pending_parent_ids = [
        parent_id
        for candidate in tuple(unique.values())
        for parent_id in candidate_parent_ids(candidate)
    ]
    while pending_parent_ids:
        parent_id = str(pending_parent_ids.pop())
        parent_goal_key = goal_key_by_candidate_id.get(parent_id)
        if parent_id not in unique and parent_goal_key in best_candidate_id_by_goal_key:
            parent_id = best_candidate_id_by_goal_key[parent_goal_key]
        if parent_id in unique:
            continue
        parent = candidates_by_id.get(parent_id)
        if parent is None:
            continue
        unique[parent_id] = parent
        pending_parent_ids.extend(candidate_parent_ids(parent))
    expansion_index = dict(candidates_by_id)
    expansion_index.update(unique)
    enriched_unique = {
        candidate_id: _with_expanded_state_tree_plan(
            candidate,
            candidates_by_id=expansion_index,
        )
        for candidate_id, candidate in unique.items()
    }
    return ComputeInterventionResult(
        candidates=tuple(enriched_unique[key] for key in sorted(enriched_unique)),
        baseline=baseline,
        branch_results={
            "baseline_private": private_baseline,
            "baseline_initial_angle_replay": initial_angle_replay_baseline,
            "baseline_initial_length_replay": initial_length_replay_baseline,
            "baseline_initial_replay_cross": baseline,
            "closure": closure,
        },
        base_angle_compute_goals=tuple(sorted(base_angle_compute_goals)),
        base_direct_certificates=base_direct_certificates,
    )
