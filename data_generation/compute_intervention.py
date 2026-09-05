"""Forward domain interventions that discover compute (A, B_set) candidates."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from newclid.algebraic_reasoning.affine_system import AffineEquationSystem
from newclid.algebraic_reasoning.formula_symbols import trig_symbol
from newclid.data_generation.compute_propagation import PropagationResult, propagate_formula_pool
from newclid.data_generation.compute_state import ComputeDiscoveryState
from newclid.data_generation.compute_symbol_map import domain_for_symbol, goal_for_symbol, symbol_name
from newclid.data_generation.compute_types import (
    ComputeCandidate,
    ComputeGoalSpec,
    ConstantEvent,
    KnownConstant,
)
from newclid.predicates.trig_constants import trig_expr

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


@dataclass(frozen=True)
class ComputeInterventionResult:
    candidates: tuple[ComputeCandidate, ...]
    baseline: PropagationResult
    branch_results: dict[str, PropagationResult]
    # Angle affine values are solved from the immutable S0 angle equation pool.
    # They are usable as base inputs, but are not new feedback A goals.
    base_angle_compute_goals: tuple[str, ...] = ()
    # A base-direct certificate proves that a quantity is computable in one
    # teaching step from the immutable problem state.  It is deliberately not
    # a candidate: the quantity may be used as an expandable B goal, but may
    # never re-enter the A pool through a later closure/support-plan route.
    base_direct_certificates: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_count": len(self.candidates),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "baseline": self.baseline.to_dict(),
            "branches": {
                name: result.to_dict() for name, result in self.branch_results.items()
            },
            "base_angle_compute_goals": list(self.base_angle_compute_goals),
            "base_direct_certificates": list(self.base_direct_certificates),
            "base_direct_a_forbidden_symbols": [
                str(item.get("target_symbol"))
                for item in self.base_direct_certificates
                if isinstance(item, Mapping) and item.get("target_symbol")
            ],
        }


def _constant_names(constants: Mapping[Any, KnownConstant]) -> set[str]:
    return {symbol_name(symbol) for symbol in constants}


def _ddar_direct_angle_seed_events(
    constants: Mapping[Any, KnownConstant],
) -> tuple[ConstantEvent, ...]:
    """Expose root DDAR angle values as replayable teaching leaves.

    DDAR may determine an angle while constructing ``state.known_constants``.
    Such a value is execution-available but, unlike a propagated formula, had
    no ``ConstantEvent``.  Without this seed the exporter later sees only a
    much longer closure reconstruction of the same angle.  These events are
    B-only leaves: candidates still require a newly discovered A target.
    """

    events: list[ConstantEvent] = []
    for constant in sorted(constants.values(), key=lambda item: symbol_name(item.symbol)):
        if constant.source != "ddar" or constant.domain != "angle3":
            continue
        if not constant.compute_goal or _angle_parts(constant.symbol) is None:
            continue
        symbol = symbol_name(constant.symbol)
        events.append(
            ConstantEvent(
                event_id=f"base_direct:ddar:{symbol}",
                constant=constant,
                branch="base_direct_ddar",
                round_index=0,
                witness_formula_id="ddar_direct_angle",
                presentation_evidence=(
                    {
                        "evidence_type": "ddar_direct_angle_leaf",
                        "formula_id": "ddar_direct_angle",
                        "formula_name": "ddar_direct_angle",
                        "equation": f"Eq({symbol}, {constant.value})",
                        "symbols": [symbol],
                        "source_statements": [],
                        "metadata": {
                            "kind": "base_direct_leaf",
                            "source": "ddar",
                            "replayable_from_root": True,
                        },
                    },
                ),
            )
        )
    return tuple(events)


def _angle_parts(symbol: Any) -> tuple[str, str, str] | None:
    parts = symbol_name(symbol).split("__")
    if len(parts) == 4 and parts[0] in {"ANG3", "ANGLE3"}:
        return parts[1], parts[2], parts[3]
    return None


def _trig_parts(symbol: Any) -> tuple[str, str, str, str] | None:
    parts = symbol_name(symbol).split("__")
    if len(parts) == 4 and parts[0] in {"SIN", "COS", "TAN"}:
        return parts[0].casefold(), parts[1], parts[2], parts[3]
    return None


def _goal_trig_parts(goal: str | ComputeGoalSpec) -> tuple[str, str, str, str] | None:
    spec = goal if isinstance(goal, ComputeGoalSpec) else ComputeGoalSpec.from_text(goal)
    if len(spec.tokens) == 4 and spec.tokens[0] in {
        "sin_compute",
        "cos_compute",
        "tan_compute",
    }:
        return (
            spec.tokens[0].split("_", 1)[0],
            spec.tokens[1],
            spec.tokens[2],
            spec.tokens[3],
        )
    return None


def _angle_goal_text(a: str, b: str, c: str) -> str:
    return f"angle3_compute {a} {b} {c}"


def _same_expr(lhs: Any, rhs: Any) -> bool:
    if sp is None:
        return False
    try:
        return sp.simplify(lhs - rhs) == 0
    except Exception:
        return False


def _special_angle_from_values(values: Mapping[str, Any]) -> Any | None:
    """Return a unique special angle value in pi-units when trig evidence fixes it."""

    if sp is None:
        return None
    special_angles = (sp.Rational(1, 6), sp.Rational(1, 4), sp.Rational(1, 3))
    if "angle3" in values:
        angle_value = sp.simplify(values["angle3"])
        return angle_value if any(_same_expr(angle_value, item) for item in special_angles) else None

    # cos is monotone on (0, pi), so these special cos values identify the
    # angle branch.  sin alone is intentionally not used: sin(pi/6)=sin(5pi/6).
    cos_value = values.get("cos")
    if cos_value is not None:
        cos_to_angle = (
            (sp.sqrt(3) / 2, sp.Rational(1, 6)),
            (sp.sqrt(2) / 2, sp.Rational(1, 4)),
            (sp.Rational(1, 2), sp.Rational(1, 3)),
        )
        for expected, angle_value in cos_to_angle:
            if _same_expr(cos_value, expected):
                return angle_value

    tan_value = values.get("tan")
    # Teaching angles are ordinary (non-reflex) triangle/line angles in
    # ``[0, pi]``.  A positive special tangent therefore identifies the unique
    # acute branch; the other tangent-periodic solution lies outside this
    # interval.  Requiring an independently materialised sine used to prevent
    # the direct AD/AB tangent route for geoqa_6695 from ever being lifted.
    if tan_value is not None:
        tan_to_angle = (
            (sp.sqrt(3) / 3, sp.Rational(1, 6)),
            (sp.Integer(1), sp.Rational(1, 4)),
            (sp.sqrt(3), sp.Rational(1, 3)),
        )
        for expected, angle_value in tan_to_angle:
            if _same_expr(tan_value, expected):
                return angle_value

    sin_value = values.get("sin")
    if sin_value is not None and tan_value is not None:
        sin_tan_to_angle = (
            (sp.Rational(1, 2), sp.sqrt(3) / 3, sp.Rational(1, 6)),
            (sp.sqrt(2) / 2, sp.Integer(1), sp.Rational(1, 4)),
            (sp.sqrt(3) / 2, sp.sqrt(3), sp.Rational(1, 3)),
        )
        for expected_sin, expected_tan, angle_value in sin_tan_to_angle:
            if _same_expr(sin_value, expected_sin) and _same_expr(tan_value, expected_tan):
                return angle_value
    return None


def _trig_lift_map(events: Iterable[ConstantEvent]) -> tuple[dict[str, str], dict[str, Any]]:
    values_by_angle: dict[tuple[str, str, str], dict[str, Any]] = {}
    for event in events:
        angle = _angle_parts(event.constant.symbol)
        if angle is not None:
            values_by_angle.setdefault(angle, {})["angle3"] = event.constant.value
            continue
        trig = _trig_parts(event.constant.symbol)
        if trig is None:
            continue
        kind, a, b, c = trig
        values_by_angle.setdefault((a, b, c), {})[kind] = event.constant.value

    replacements: dict[str, str] = {}
    angle_values: dict[str, Any] = {}
    for (a, b, c), values in values_by_angle.items():
        angle_value = _special_angle_from_values(values)
        if angle_value is None:
            continue
        angle_goal = _angle_goal_text(a, b, c)
        angle_values[angle_goal] = angle_value
        for kind in ("sin", "cos", "tan"):
            if kind in values:
                replacements[f"{kind}_compute {a} {b} {c}"] = angle_goal
    return replacements, angle_values


def _dedupe_goal_texts(goals: Iterable[str]) -> tuple[str, ...]:
    ordered: list[tuple[str, Any]] = []
    best_by_angle: dict[tuple[str, str, str], str] = {}
    passthrough_keys: set[str] = set()
    priority = {
        "angle3_compute": 0,
        "cos_compute": 1,
        "sin_compute": 2,
        "tan_compute": 3,
    }

    for goal in goals:
        spec = ComputeGoalSpec.from_text(goal)
        angle_key: tuple[str, str, str] | None = None
        if spec.tokens[0] == "angle3_compute" and len(spec.tokens) == 4:
            angle_key = (spec.tokens[1], spec.tokens[2], spec.tokens[3])
        else:
            trig = _goal_trig_parts(spec)
            if trig is not None:
                _kind, a, b, c = trig
                angle_key = (a, b, c)
        if angle_key is None:
            key = ("goal", spec.display)
            if spec.display not in passthrough_keys:
                ordered.append(key)
                passthrough_keys.add(spec.display)
            continue
        current = best_by_angle.get(angle_key)
        if current is None:
            best_by_angle[angle_key] = spec.display
            ordered.append(("angle", angle_key))
            continue
        current_spec = ComputeGoalSpec.from_text(current)
        if priority.get(spec.tokens[0], 99) < priority.get(current_spec.tokens[0], 99):
            best_by_angle[angle_key] = spec.display

    deduped: list[str] = []
    seen_output: set[str] = set()
    for kind, key in ordered:
        if kind == "angle":
            goal = best_by_angle.get(key)
        else:
            goal = str(key)
        if goal and goal not in seen_output:
            deduped.append(goal)
            seen_output.add(goal)
    return tuple(deduped)


def _expand_angle_trig_constants(
    constants: Mapping[Any, KnownConstant],
    *,
    branch: str,
    start_round: int,
    source_events: Mapping[str, ConstantEvent] | None = None,
) -> tuple[dict[Any, KnownConstant], tuple[ConstantEvent, ...]]:
    expanded = dict(constants)
    existing_names = _constant_names(expanded)
    events: list[ConstantEvent] = []
    source_events = source_events or {}
    for constant in sorted(constants.values(), key=lambda item: symbol_name(item.symbol)):
        parts = _angle_parts(constant.symbol)
        if parts is None:
            continue
        a, b, c = parts
        for offset, kind in enumerate(("sin", "cos", "tan"), 1):
            value = trig_expr(kind, constant.value)
            if value is None or value in (sp.nan, sp.zoo, sp.oo, -sp.oo):
                continue
            symbol = trig_symbol(kind, a, b, c)
            if symbol_name(symbol) in existing_names:
                continue
            goal = goal_for_symbol(symbol)
            derived = KnownConstant(
                symbol=symbol,
                value=sp.simplify(value),
                domain="trig",
                source="discovery" if constant.source == "discovery" else constant.source,
                compute_goal=goal.display if goal is not None else None,
                provenance_ids=constant.provenance_ids + ("angle_to_trig",),
            )
            expanded[symbol] = derived
            existing_names.add(symbol_name(symbol))
            parent = source_events.get(symbol_name(constant.symbol))
            if parent is not None:
                angle_symbol_name = symbol_name(constant.symbol)
                trig_symbol_name = symbol_name(symbol)
                events.append(
                    ConstantEvent(
                        event_id=f"{branch}:{start_round + offset:02d}:{symbol_name(symbol)}",
                        constant=derived,
                        branch=branch,
                        round_index=start_round + offset,
                        witness_formula_id="angle_to_trig",
                        support_event_ids=(parent.event_id,),
                        known_names_before=tuple(sorted(existing_names)),
                        effective_input_symbols=(angle_symbol_name,),
                        presentation_evidence=(
                            {
                                "evidence_type": "deterministic_domain_bridge",
                                "formula_id": "angle_to_trig",
                                "formula_name": "angle_to_trig",
                                "equation": (
                                    f"Eq({trig_symbol_name}, "
                                    f"{kind}(pi*{angle_symbol_name}))"
                                ),
                                "symbols": [angle_symbol_name, trig_symbol_name],
                                "source_statements": [],
                                "metadata": {
                                    "bridge": "angle3_to_trig",
                                    "trig_kind": kind,
                                    "input_angle_goal": constant.compute_goal,
                                    "output_trig_goal": derived.compute_goal,
                                },
                            },
                        ),
                    )
                )
    return expanded, tuple(events)


def _solve_angle_branch(
    state: ComputeDiscoveryState,
    baseline_constants: Mapping[Any, KnownConstant],
) -> tuple[dict[Any, KnownConstant], tuple[ConstantEvent, ...]]:
    if sp is None:
        return dict(baseline_constants), ()
    system = AffineEquationSystem("compute_discovery_angle3")
    system.bulk_add(list(state.angle_records))
    # The angle solver keeps exact S0 values in its known-value table rather
    # than duplicating every value as an equation record.  Substitute those
    # values before solving the copied equation pool so affine discovery sees
    # the same base facts as the symbolic solver.
    known_angle_values = {
        constant.symbol: constant.value
        for constant in baseline_constants.values()
        if constant.domain == "angle3"
    }
    system.substitute_knowns(known_angle_values)
    solved = system.solve_exact()
    known_names = _constant_names(baseline_constants)
    constants = dict(baseline_constants)
    angle_events: list[ConstantEvent] = []
    for symbol, value in sorted(solved.items(), key=lambda item: symbol_name(item[0])):
        # The angle3 system currently emits ANGLE3__ symbols, while older
        # serialized states may still contain the shorter ANG3__ spelling.
        # Both represent the same angle3 domain and must enter the S0 base set.
        if _angle_parts(symbol) is None or symbol_name(symbol) in known_names:
            continue
        goal = goal_for_symbol(symbol)
        constant = KnownConstant(
            symbol=symbol,
            value=sp.simplify(value),
            domain="angle3",
            source="discovery",
            compute_goal=goal.display if goal is not None else None,
            provenance_ids=("angle_affine_closure",),
        )
        constants[symbol] = constant
        angle_events.append(
            ConstantEvent(
                event_id=f"angle:{len(angle_events) + 1:02d}:{symbol_name(symbol)}",
                constant=constant,
                branch="angle",
                round_index=1,
                witness_formula_id="angle_affine_closure",
            )
        )
    source_events = {
        symbol_name(event.constant.symbol): event for event in angle_events
    }
    constants, trig_events = _expand_angle_trig_constants(
        constants,
        branch="angle",
        start_round=1,
        source_events=source_events,
    )
    return constants, tuple(angle_events) + trig_events


def _base_angle_affine_goals(
    state: ComputeDiscoveryState,
    baseline_constants: Mapping[Any, KnownConstant],
) -> set[str]:
    """Find angle goals directly determined by the root angle equation pool.

    ``solve_exact`` intentionally returns only a complete solution of the whole
    linear system.  The angle pool can contain unrelated underdetermined
    components, so query each angle symbol independently and keep only constant
    results.  This mirrors the symbolic angle solver's per-goal affine query.
    """

    if sp is None:
        return set()
    system = AffineEquationSystem("compute_discovery_base_angle3")
    core_records = tuple(
        record
        for record in state.angle_records
        if str(getattr(record, "source_rule", ""))
        in {"angle3_const", "angle3_eq", "angle3_supp", "triangle_sum", "angle3_affine"}
    )
    system.bulk_add(list(core_records))
    known_angle_values = {
        constant.symbol: constant.value
        for constant in baseline_constants.values()
        if constant.domain == "angle3"
    }
    system.substitute_knowns(known_angle_values)
    symbols = sorted(
        {
            symbol
            for record in core_records
            for symbol in getattr(record.eq, "free_symbols", ())
            if _angle_parts(symbol) is not None
        },
        key=symbol_name,
    )
    goals = {
        constant.compute_goal
        for constant in baseline_constants.values()
        if constant.domain == "angle3" and constant.compute_goal
    }
    for symbol in symbols:
        result = system.solve_expr(symbol, include_support=False)
        if result.value is None or getattr(result.value, "free_symbols", set()):
            continue
        goal = goal_for_symbol(symbol)
        if goal is not None:
            goals.add(goal.display)
    return {goal for goal in goals if goal}


def _event_ancestors(
    target: ConstantEvent,
    events: Iterable[ConstantEvent],
) -> tuple[ConstantEvent, ...]:
    by_id = {event.event_id: event for event in events}
    visited: set[str] = set()
    ordered: list[ConstantEvent] = []

    def visit(event_id: str) -> None:
        if event_id in visited or event_id not in by_id:
            return
        visited.add(event_id)
        event = by_id[event_id]
        for parent_id in event.support_event_ids:
            visit(parent_id)
        ordered.append(event)

    for event_id in target.support_event_ids:
        visit(event_id)
    return tuple(ordered)


def _action_subsets(
    target: ConstantEvent,
    events: Iterable[ConstantEvent],
    *,
    max_subset_size: int = 4,
) -> tuple[tuple[ConstantEvent, ...], ...]:
    ancestors = _event_ancestors(target, events)
    actions = [
        event
        for event in ancestors
        if event.constant.compute_goal
        and event.witness_formula_id != "angle_to_trig"
        and event.event_id != target.event_id
    ]
    dedup: dict[str, ConstantEvent] = {}
    for event in actions:
        dedup[event.constant.compute_goal or event.event_id] = event
    actions = sorted(
        dedup.values(),
        key=lambda event: (event.round_index, event.event_id),
    )
    if not actions:
        return ()
    subsets: list[tuple[ConstantEvent, ...]] = []
    for size in range(1, min(len(actions), max_subset_size) + 1):
        subsets.extend(itertools.combinations(actions, size))
    return tuple(subsets)


def _canonicalize_candidate(
    candidate: ComputeCandidate,
    *,
    trig_replacements: Mapping[str, str],
    lifted_angle_values: Mapping[str, Any],
) -> ComputeCandidate:
    # Candidate producers do not all receive the same event view.  In
    # particular, closure candidates can be canonicalised after their target
    # event has already been compacted to an evidence reference.  Recover a
    # special-angle lift from the target event while the full event payload is
    # still available, so every producer has the same trig -> angle behaviour.
    # Rebinding these mappings locally keeps the caller-owned dictionaries
    # immutable.
    trig_replacements = dict(trig_replacements)
    lifted_angle_values = dict(lifted_angle_values)
    original_a = candidate.a_goal.display
    if original_a not in trig_replacements:
        trig_parts = _goal_trig_parts(original_a)
        target_event = candidate.discovery_debug.get("target_event")
        target_constant = (
            target_event.get("constant")
            if isinstance(target_event, Mapping)
            else None
        )
        if trig_parts is not None and isinstance(target_constant, Mapping):
            kind = trig_parts[0]
            raw_value = target_constant.get("value")
            value = raw_value
            if sp is not None and isinstance(raw_value, str):
                try:
                    value = sp.sympify(raw_value)
                except Exception:
                    value = raw_value
            angle_value = _special_angle_from_values({kind: value})
            if angle_value is not None:
                _kind, a, b, c = trig_parts
                lifted_goal = _angle_goal_text(a, b, c)
                trig_replacements[original_a] = lifted_goal
                lifted_angle_values[lifted_goal] = angle_value
    original_b = tuple(goal.display for goal in candidate.b_goals)
    a_goal = trig_replacements.get(original_a, original_a)
    is_target_representation_lift = bool(
        a_goal != original_a
        and a_goal in lifted_angle_values
        and original_a.split()[:1]
        and original_a.split()[0] in {"sin_compute", "cos_compute", "tan_compute"}
        and a_goal.startswith("angle3_compute ")
    )
    # When A is lifted from a trig value to its special angle, its original
    # trig-valued prerequisites remain genuine teaching inputs.  Canonicalising
    # those B goals to angles as well turns a valid trig->angle route into an
    # apparently same-domain route, after which ``_has_cross_domain_b`` drops
    # it.  Preserve the pre-lift B boundary; the explicit bridge appended below
    # is responsible only for converting the public A value.
    b_goals = _dedupe_goal_texts(
        (
            goal.display
            if is_target_representation_lift
            else trig_replacements.get(goal.display, goal.display)
        )
        for goal in candidate.b_goals
    )
    canonical_actions: list[str] = []
    for goal in candidate.action_log:
        mapped_goal = (
            goal
            if is_target_representation_lift and goal != original_a
            else trig_replacements.get(goal, goal)
        )
        if is_target_representation_lift and goal == original_a:
            # Computing the special trig value and converting that value to
            # an angle are two distinct teaching actions.  Keep both in the
            # replay trace; replacing the former with the latter used to
            # erase the theorem application that actually computed COS/SIN/TAN.
            canonical_actions.extend((goal, mapped_goal))
        else:
            canonical_actions.append(mapped_goal)
    # The ordinary deduper intentionally collapses all representations of one
    # angle.  A lifted trace is the one place where both representations are
    # semantically required, so use exact-text deduplication here.
    action_log = tuple(dict.fromkeys(canonical_actions))
    if a_goal == original_a and b_goals == original_b and action_log == candidate.action_log:
        return candidate

    debug = dict(candidate.discovery_debug)
    if a_goal != original_a and a_goal in lifted_angle_values:
        target_event = debug.get("target_event")
        if isinstance(target_event, Mapping):
            target_event = dict(target_event)
            constant = target_event.get("constant")
            if isinstance(constant, Mapping):
                constant = dict(constant)
                tokens = ComputeGoalSpec.from_text(a_goal).tokens
                constant.update(
                    {
                        "compute_goal": a_goal,
                        "domain": "angle3",
                        "symbol": f"ANG3__{tokens[1]}__{tokens[2]}__{tokens[3]}",
                        "value": str(lifted_angle_values[a_goal]),
                    }
                )
                target_event["constant"] = constant
            debug["target_event"] = target_event
    state_tree_plan = debug.get("state_tree_plan")
    if isinstance(state_tree_plan, Mapping):
        plan = dict(state_tree_plan)
        normalized_steps: list[dict[str, Any]] = []
        teaching_steps: list[dict[str, Any]] = []
        for raw_step in plan.get("steps", ()):
            if not isinstance(raw_step, Mapping):
                continue
            step = dict(raw_step)
            raw_a = str(step.get("a_goal") or "")
            mapped_a = trig_replacements.get(raw_a, raw_a)
            step["a_goal"] = mapped_a
            if (
                raw_a != mapped_a
                and raw_a.split()[:1]
                and raw_a.split()[0] in {"sin_compute", "cos_compute", "tan_compute"}
                and mapped_a.startswith("angle3_compute ")
            ):
                trig_tokens = ComputeGoalSpec.from_text(raw_a).tokens
                angle_tokens = ComputeGoalSpec.from_text(mapped_a).tokens
                trig_kind = trig_tokens[0].split("_", 1)[0]
                trig_symbol = f"{trig_kind.upper()}__{'__'.join(trig_tokens[1:4])}"
                angle_symbol = f"ANG3__{'__'.join(angle_tokens[1:4])}"
                bridge_formula = {
                    "formula_id": f"trig_to_angle3:{trig_kind}",
                    "formula_name": "trig_to_angle3",
                    "formula_domain": "angle3",
                    "allowed_output_domains": ["angle3"],
                    "equation": (
                        f"Eq({angle_symbol}, "
                        f"{trig_kind}_inverse({trig_symbol})/pi)"
                    ),
                    "symbols": [trig_symbol, angle_symbol],
                    "semantic_required_symbols": [trig_symbol],
                    "input_symbols": [trig_symbol],
                    "solve_for": angle_symbol,
                    "source_statements": [],
                    "structural_dependencies": ["runtime_trig_bridge"],
                    "metadata": {
                        "bridge": "trig_to_angle3",
                        "trig_kind": trig_kind,
                        "input_trig_goal": raw_a,
                        "output_angle_goal": mapped_a,
                    },
                }
                step["a_symbol"] = angle_symbol
                step["a_domain"] = "angle3"
                step["new_input_symbols"] = [trig_symbol]
                step["pre_lift_a_goal"] = raw_a
                step["representation_lift"] = {
                    "kind": "trig_to_angle3",
                    "input_trig_goal": raw_a,
                    "output_angle_goal": mapped_a,
                    "input_trig_symbol": trig_symbol,
                    "output_angle_symbol": angle_symbol,
                }
                step["core_formula"] = bridge_formula
                raw_event = step.get("a_event")
                if isinstance(raw_event, Mapping):
                    mapped_event = dict(raw_event)
                    mapped_constant = mapped_event.get("constant")
                    if isinstance(mapped_constant, Mapping):
                        mapped_constant = dict(mapped_constant)
                        mapped_constant.update(
                            {
                                "compute_goal": mapped_a,
                                "domain": "angle3",
                                "symbol": angle_symbol,
                                "value": str(lifted_angle_values.get(mapped_a, "")),
                            }
                        )
                        mapped_event["constant"] = mapped_constant
                    mapped_event["witness_formula_id"] = bridge_formula["formula_id"]
                    mapped_event["effective_input_symbols"] = [trig_symbol]
                    mapped_event["materialization_input_symbols"] = [trig_symbol]
                    mapped_event["presentation_evidence"] = [bridge_formula]
                    step["a_event"] = mapped_event
            raw_b = step.get("b_goals", ())
            if isinstance(raw_b, list):
                step["b_goals"] = list(
                    _dedupe_goal_texts(
                        (
                            str(goal)
                            if raw_a != mapped_a
                            else trig_replacements.get(str(goal), str(goal))
                        )
                        for goal in raw_b
                    )
                )
            if (
                raw_a != mapped_a
                and raw_a.split()[:1]
                and raw_a.split()[0] in {"sin_compute", "cos_compute", "tan_compute"}
                and mapped_a.startswith("angle3_compute ")
            ):
                trig_tokens = ComputeGoalSpec.from_text(raw_a).tokens
                angle_tokens = ComputeGoalSpec.from_text(mapped_a).tokens
                trig_kind = trig_tokens[0].split("_", 1)[0]
                trig_symbol = f"{trig_kind.upper()}__{'__'.join(trig_tokens[1:4])}"
                angle_symbol = f"ANG3__{'__'.join(angle_tokens[1:4])}"
                representation_lift = {
                    "kind": "trig_to_angle3",
                    "input_trig_goal": raw_a,
                    "output_angle_goal": mapped_a,
                    "input_trig_symbol": trig_symbol,
                    "output_angle_symbol": angle_symbol,
                }
                step["pre_lift_a_goal"] = raw_a
                step["representation_lift"] = representation_lift

                # ``steps`` remains the execution-facing canonical plan.  Its
                # teaching counterpart preserves the original theorem output
                # and then adds a deterministic representation bridge.
                trig_step = dict(raw_step)
                trig_step["a_goal"] = raw_a
                trig_step["teaching_role"] = "pre_lift_trig_computation"
                # Structural/closure event steps often carry their theorem
                # only inside ``a_event.presentation_evidence``.  Promote the
                # first theorem edge (the one that actually outputs the trig
                # symbol) to ``core_formula`` so the export-time teaching DAG
                # can bind the pre-lift node instead of treating it as an
                # unexplained leaf.
                if not isinstance(trig_step.get("core_formula"), Mapping):
                    event = trig_step.get("a_event")
                    evidence = (
                        event.get("presentation_evidence")
                        if isinstance(event, Mapping)
                        else ()
                    )
                    for formula in evidence or ():
                        if not isinstance(formula, Mapping):
                            continue
                        if str(formula.get("formula_name") or "") in {
                            "angle_to_trig",
                            "trig_to_angle3",
                        }:
                            continue
                        trig_step["core_formula"] = dict(formula)
                        break
                teaching_steps.append(trig_step)
                teaching_steps.append(
                    {
                        "a_goal": mapped_a,
                        "a_symbol": angle_symbol,
                        "a_domain": "angle3",
                        "b_goals": [raw_a],
                        "new_input_symbols": [trig_symbol],
                        "teaching_role": "representation_lift_bridge",
                        "representation_lift": representation_lift,
                        "core_formula": {
                            "formula_id": f"trig_to_angle3:{trig_kind}",
                            "formula_name": "trig_to_angle3",
                            "formula_domain": "angle3",
                            "equation": (
                                f"Eq({angle_symbol}, "
                                f"{trig_kind}_inverse({trig_symbol})/pi)"
                            ),
                            "symbols": [trig_symbol, angle_symbol],
                            "semantic_required_symbols": [trig_symbol],
                            "input_symbols": [trig_symbol],
                            "solve_for": angle_symbol,
                            "source_statements": [],
                            "structural_dependencies": ["runtime_trig_bridge"],
                            "metadata": {
                                "bridge": "trig_to_angle3",
                                "trig_kind": trig_kind,
                                "input_trig_goal": raw_a,
                                "output_angle_goal": mapped_a,
                                "semantic_origin": "candidate_representation_lift",
                            },
                        },
                    }
                )
            else:
                teaching_steps.append(dict(step))
            normalized_steps.append(step)
        display_parts: list[str] = []
        for step in normalized_steps:
            step_b = [str(goal) for goal in step.get("b_goals", ()) if goal]
            if step_b:
                display_parts.append("{" + ", ".join(step_b) + "}")
            if step.get("a_goal"):
                display_parts.append(str(step["a_goal"]))
        plan["steps"] = normalized_steps
        plan["teaching_steps"] = teaching_steps
        plan["display"] = " -> ".join(display_parts)
        plan["teaching_display"] = " -> ".join(
            str(step.get("a_goal") or "") for step in teaching_steps if step.get("a_goal")
        )
        plan["replay_actions"] = list(action_log)
        # The final dataset chain is replay-facing and must include both sides
        # of a representation lift.  Structural candidates previously kept
        # the pre-canonical ``expanded_replay_actions`` here, which silently
        # dropped the tan/cos computation from the exported teaching chain.
        plan["expanded_replay_actions"] = list(action_log)
        plan["expanded_display"] = " -> ".join(action_log)
        debug["state_tree_plan"] = plan
    debug["canonicalization"] = {
        "original_candidate_id": candidate.candidate_id,
        "original_a_goal": original_a,
        "original_b_goals": list(original_b),
        "lifted_a_value": str(lifted_angle_values[a_goal])
        if a_goal in lifted_angle_values
        else None,
        "trig_replacements": {
            key: value
            for key, value in sorted(trig_replacements.items())
            if key == original_a or key in original_b
        },
        "representation_lift": (
            {
                "kind": "trig_to_angle3",
                "input_trig_goal": original_a,
                "output_angle_goal": a_goal,
            }
            if is_target_representation_lift
            else None
        ),
    }
    return ComputeCandidate.create(
        construction_dsl=candidate.construction_dsl,
        a_goal=a_goal,
        b_goals=b_goals,
        route=candidate.route,
        visual_hints_json=candidate.visual_hints_json,
        source_problem=candidate.source_problem,
        original_goal=candidate.original_goal,
        witness_formula_ids=candidate.witness_formula_ids,
        support_constants=candidate.support_constants,
        support_statements=candidate.support_statements,
        discovery_debug=debug,
        parent_id=candidate.parent_id,
        action_log=action_log,
        proof_signature=candidate.proof_signature,
        state_fingerprint_before=candidate.state_fingerprint_before,
        state_fingerprint_after=candidate.state_fingerprint_after,
    )


def _local_domain_for_candidate(candidate: ComputeCandidate) -> str | None:
    target_event = candidate.discovery_debug.get("target_event")
    branch = target_event.get("branch") if isinstance(target_event, Mapping) else None
    if branch == "length":
        return "length"
    if branch == "angle":
        return "angle3"
    return None


def _action_event_cost(candidate: ComputeCandidate) -> tuple[int, int, int]:
    events = candidate.discovery_debug.get("action_events", ())
    if not isinstance(events, list):
        return (0, 0, 0)
    support_count = 0
    round_sum = 0
    formula_cost = 0
    for event in events:
        if not isinstance(event, Mapping):
            continue
        support_ids = event.get("support_event_ids", ())
        if isinstance(support_ids, list):
            support_count += len(support_ids)
        round_index = event.get("round_index")
        if isinstance(round_index, int):
            round_sum += round_index
        witness = str(event.get("witness_formula_id") or "")
        if not witness.startswith(("length_affine:", "angle_affine_closure")):
            formula_cost += 1
    return (support_count, round_sum, formula_cost)


def _candidate_score(candidate: ComputeCandidate) -> tuple[Any, ...]:
    local_domain = _local_domain_for_candidate(candidate)
    local_mismatch = (
        sum(1 for goal in candidate.b_goals if goal.domain != local_domain)
        if local_domain is not None
        else 0
    )
    domain_count = len({goal.domain for goal in candidate.b_goals})
    trig_count = sum(1 for goal in candidate.b_goals if goal.domain == "trig")
    action_cost = _action_event_cost(candidate)
    return (
        local_mismatch,
        len(candidate.b_goals),
        domain_count,
        trig_count,
        *action_cost,
        tuple(goal.display for goal in candidate.b_goals),
        candidate.candidate_id,
    )


def _state_tree_steps(candidate: ComputeCandidate) -> tuple[Mapping[str, Any], ...]:
    plan = candidate.discovery_debug.get("state_tree_plan")
    if not isinstance(plan, Mapping):
        return ()
    steps = plan.get("steps")
    if not isinstance(steps, list):
        return ()
    return tuple(step for step in steps if isinstance(step, Mapping))


def _final_step(candidate: ComputeCandidate) -> Mapping[str, Any] | None:
    steps = _state_tree_steps(candidate)
    return steps[-1] if steps else None


def _final_formula_name(candidate: ComputeCandidate) -> str:
    step = _final_step(candidate)
    if step is not None:
        formula = step.get("core_formula")
        if isinstance(formula, Mapping):
            name = formula.get("formula_name")
            if name:
                return str(name)
    family = _core_formula_family(candidate)
    return family[0] if family else ""


def _formula_family_rank(candidate: ComputeCandidate) -> int:
    name = _final_formula_name(candidate)
    target_domain = candidate.a_goal.domain
    if target_domain == "area":
        return {
            "area_const": 0,
            "area_affine": 0,
            "midpoint_area_halving": 0,
            "sconst": 0,
            "triangle_area_sine": 1,
            "parallelogram_area_sine": 1,
            "rectangle_area": 1,
            "rhombus_diagonals": 1,
            "square_area": 1,
            "triangle_area_base_height": 2,
            "heron": 3,
            "heron_area": 3,
            "triangle_split_area": 9,
            "area_split": 9,
        }.get(name, 5)
    if target_domain in {"length", "perimeter", "radius", "arc"}:
        return {
            "length_affine": 0,
            "midp_length_halving": 0,
            "right_triangle_pythagorean": 1,
            "right_triangle_pythagorean_from_angle": 1,
            "pythagorean": 1,
            "law_of_cosines": 2,
            "right_triangle_sin": 3,
            "right_triangle_cos": 3,
            "right_triangle_tan": 3,
            "law_of_sines": 4,
            "polygon_perimeter": 5,
            "circle_circumference": 5,
            "circle_area": 5,
            "sector_area": 5,
            "arc_length": 5,
        }.get(name, 6)
    if target_domain == "angle3":
        return {
            "angle3_const": 0,
            "angle_affine_closure": 0,
            "angle3_topology": 1,
            "angle3_eq": 1,
            "triangle_sum": 2,
            "supplementary": 2,
            "parallel_transversal": 3,
            "trig_to_angle3": 8,
            "right_triangle_sin": 9,
            "right_triangle_cos": 9,
            "right_triangle_tan": 9,
            "law_of_cosines": 10,
            "law_of_sines": 10,
        }.get(name, 5)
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


def _chain_depth(candidate: ComputeCandidate) -> int:
    steps = _state_tree_steps(candidate)
    if steps:
        return len(steps)
    return max(1, len(candidate.action_log))


def _uses_trig_inverse(candidate: ComputeCandidate) -> bool:
    if candidate.a_goal.domain != "angle3":
        return False
    names = {_final_formula_name(candidate), *_core_formula_family(candidate)}
    return bool(
        names
        & {
            "trig_to_angle3",
            "right_triangle_sin",
            "right_triangle_cos",
            "right_triangle_tan",
            "law_of_cosines",
            "law_of_sines",
        }
    )


def _private_bridge_count(candidate: ComputeCandidate) -> int:
    count = 0
    for event in candidate.discovery_debug.get("action_events", ()):
        if not isinstance(event, Mapping):
            continue
        witness = str(event.get("witness_formula_id") or "")
        if (
            witness.startswith(("trig_to_angle3", "angle_to_trig"))
            or ":trig_alias:" in witness
        ):
            count += 1
    return count


def _feedback_match(candidate: ComputeCandidate) -> bool:
    debug = candidate.discovery_debug
    return bool(
        debug.get("base_feedback_match")
        or debug.get("feedback_match")
        or debug.get("feedback_missing_overlap")
    )


def _prefer_if_any(
    candidates: tuple[ComputeCandidate, ...],
    predicate: Any,
) -> tuple[ComputeCandidate, ...]:
    preferred = tuple(candidate for candidate in candidates if predicate(candidate))
    return preferred or candidates


def _prefer_min(
    candidates: tuple[ComputeCandidate, ...],
    key: Any,
) -> tuple[ComputeCandidate, ...]:
    if not candidates:
        return candidates
    best = min(key(candidate) for candidate in candidates)
    return tuple(candidate for candidate in candidates if key(candidate) == best)


def _select_best_candidate_for_goal(
    candidates: tuple[ComputeCandidate, ...],
) -> ComputeCandidate:
    narrowed = candidates
    narrowed = _prefer_if_any(narrowed, _feedback_match)
    narrowed = _prefer_if_any(
        narrowed,
        lambda candidate: any(goal.domain != candidate.a_goal.domain for goal in candidate.b_goals),
    )
    narrowed = _prefer_min(narrowed, _chain_depth)
    narrowed = _prefer_min(narrowed, _formula_family_rank)
    narrowed = _prefer_min(narrowed, lambda candidate: len(candidate.b_goals))
    narrowed = _prefer_if_any(narrowed, lambda candidate: not _uses_trig_inverse(candidate))
    narrowed = _prefer_min(narrowed, _private_bridge_count)
    return min(narrowed, key=_candidate_score)


_SHAPE_SPECIFICITY = {
    "polygon": 0,
    "quadrilateral": 1,
    "trapezoid": 2,
    "parallelogram": 3,
    "kite": 4,
    "rectangle": 5,
    "rhombus": 6,
    "square": 7,
    "regular_polygon": 8,
}


def _shape_area_key(candidate: ComputeCandidate) -> tuple[tuple[str, ...], str] | None:
    tokens = candidate.a_goal.tokens
    if len(tokens) < 3 or tokens[0] != "scompute":
        return None
    shape = tokens[1]
    if shape not in _SHAPE_SPECIFICITY:
        return None
    return tuple(tokens[2:]), shape


def _filter_more_general_shape_areas(
    candidates: Iterable[ComputeCandidate],
) -> tuple[ComputeCandidate, ...]:
    items = tuple(candidates)
    best_shape_by_points: dict[tuple[str, ...], str] = {}
    for candidate in items:
        parsed = _shape_area_key(candidate)
        if parsed is None:
            continue
        points, shape = parsed
        current = best_shape_by_points.get(points)
        if current is None or _SHAPE_SPECIFICITY[shape] > _SHAPE_SPECIFICITY[current]:
            best_shape_by_points[points] = shape

    filtered: list[ComputeCandidate] = []
    for candidate in items:
        parsed = _shape_area_key(candidate)
        if parsed is None:
            filtered.append(candidate)
            continue
        points, shape = parsed
        if shape == best_shape_by_points.get(points):
            filtered.append(candidate)
    return tuple(filtered)


_ANGLE_TARGET_PRIORITY = {
    "angle3_compute": 0,
    "cos_compute": 1,
    "sin_compute": 2,
    "tan_compute": 3,
}


_CORE_FORMULA_FAMILY_ALIASES = {
    "right_triangle_sin": "right_triangle_trig",
    "right_triangle_cos": "right_triangle_trig",
    "right_triangle_tan": "right_triangle_trig",
}


def _target_angle_key(goal: ComputeGoalSpec) -> tuple[str, str, str] | None:
    tokens = goal.tokens
    if len(tokens) != 4 or tokens[0] not in _ANGLE_TARGET_PRIORITY:
        return None
    left, vertex, right = (token.casefold() for token in tokens[1:4])
    endpoint0, endpoint1 = sorted((left, right))
    return vertex, endpoint0, endpoint1


def _formula_name_from_id(formula_id: str) -> str:
    return formula_id.split(":", 1)[0]


def _core_formula_family(candidate: ComputeCandidate) -> tuple[str, ...]:
    formula_ids = list(candidate.witness_formula_ids)
    target_event = candidate.discovery_debug.get("target_event")
    if isinstance(target_event, Mapping):
        witness = target_event.get("witness_formula_id")
        if witness:
            formula_ids.append(str(witness))
    names = {
        _CORE_FORMULA_FAMILY_ALIASES.get(name, name)
        for name in (_formula_name_from_id(formula_id) for formula_id in formula_ids)
        if name
    }
    return tuple(sorted(names))


def _angle_target_redundancy_key(
    candidate: ComputeCandidate,
) -> tuple[Any, ...] | None:
    angle_key = _target_angle_key(candidate.a_goal)
    if angle_key is None:
        return None
    return angle_key


def _angle_target_representative_score(candidate: ComputeCandidate) -> tuple[Any, ...]:
    return (
        _ANGLE_TARGET_PRIORITY.get(candidate.a_goal.tokens[0], 99),
        _candidate_score(candidate),
    )


def _filter_redundant_angle_targets(
    candidates: Iterable[ComputeCandidate],
) -> tuple[ComputeCandidate, ...]:
    passthrough: list[ComputeCandidate] = []
    best_by_key: dict[tuple[Any, ...], ComputeCandidate] = {}
    for candidate in candidates:
        key = _angle_target_redundancy_key(candidate)
        if key is None:
            passthrough.append(candidate)
            continue
        current = best_by_key.get(key)
        if current is None or (
            _angle_target_representative_score(candidate)
            < _angle_target_representative_score(current)
        ):
            best_by_key[key] = candidate
    return tuple(passthrough) + tuple(best_by_key[key] for key in sorted(best_by_key))


def _select_minimal_candidates(candidates: Iterable[ComputeCandidate]) -> tuple[ComputeCandidate, ...]:
    by_goal: dict[str, list[ComputeCandidate]] = {}
    filtered = _filter_redundant_angle_targets(
        _filter_more_general_shape_areas(candidates)
    )
    for candidate in filtered:
        by_goal.setdefault(candidate.a_goal.display, []).append(candidate)
    return tuple(
        _select_best_candidate_for_goal(tuple(by_goal[key])) for key in sorted(by_goal)
    )


_METRIC_BRIDGE_FORMULAS = {
    "polygon_perimeter",
    "circle_circumference",
    "arc_length",
    "circle_area",
    "sector_area",
}


def _route_for(
    source_branch: str,
    target_domain: str,
    witness_formula_id: str | None,
) -> str | None:
    if source_branch == "angle" and target_domain == "length":
        return "angle_to_length"
    if source_branch == "length" and target_domain in {"trig", "angle3"}:
        return "length_to_trig"
    if target_domain == "area":
        return "length_angle_to_area"
    witness_name = (witness_formula_id or "").split(":", 1)[0]
    if (
        target_domain in {"length", "perimeter", "radius", "arc"}
        and witness_name in _METRIC_BRIDGE_FORMULAS
    ):
        return "metric_bridge"
    return None


def _candidates_from_branch(
    *,
    construction_dsl: str,
    visual_hints_json: str | None,
    source_problem: str | None,
    source_branch: str,
    baseline_names: set[str],
    branch_events: tuple[ConstantEvent, ...],
    base_angle_compute_goals: set[str] | None = None,
) -> list[ComputeCandidate]:
    candidates: list[ComputeCandidate] = []
    base_angle_compute_goals = base_angle_compute_goals or set()
    trig_replacements, lifted_angle_values = _trig_lift_map(branch_events)
    for target in branch_events:
        target_name = symbol_name(target.constant.symbol)
        if target_name in baseline_names or target.constant.source != "discovery":
            continue
        route = _route_for(
            source_branch,
            target.constant.domain,
            target.witness_formula_id,
        )
        a_goal = target.constant.compute_goal
        if route is None or not a_goal:
            continue
        for action_subset in _action_subsets(target, branch_events):
            b_goals = [event.constant.compute_goal for event in action_subset]
            if not all(b_goals):
                continue
            if not action_subset:
                continue
            if not any(event.constant.domain != target.constant.domain for event in action_subset):
                continue
            base_b_goals = [
                event.constant.compute_goal
                for event in action_subset
                if event.witness_formula_id == "angle_affine_closure"
            ]
            new_b_goals = [
                event.constant.compute_goal
                for event in action_subset
                if event.witness_formula_id != "angle_affine_closure"
            ]
            candidate = ComputeCandidate.create(
                construction_dsl=construction_dsl,
                a_goal=a_goal,
                b_goals=[goal for goal in b_goals if goal is not None],
                route=route,  # type: ignore[arg-type]
                visual_hints_json=visual_hints_json,
                source_problem=source_problem,
                witness_formula_ids=(target.witness_formula_id,)
                if target.witness_formula_id
                else (),
                support_constants=tuple(
                    symbol_name(event.constant.symbol) for event in action_subset
                ),
                support_statements=(),
                discovery_debug={
                    "target_event": target.to_dict(),
                    "action_events": [event.to_dict() for event in action_subset],
                    "base_b_goals": [goal for goal in base_b_goals if goal],
                    "new_b_goals": [goal for goal in new_b_goals if goal],
                    "base_angle_affine_target": target.constant.compute_goal
                    in base_angle_compute_goals,
                },
                action_log=tuple(goal for goal in b_goals if goal is not None),
            )
            candidate = _canonicalize_candidate(
                candidate,
                trig_replacements=trig_replacements,
                lifted_angle_values=lifted_angle_values,
            )
            # A trig-to-angle presentation must not resurrect an angle that was
            # already solved by the root state's angle3 affine closure.  Such a
            # value remains available as a base B input, but cannot be emitted
            # as a new A feedback target.
            if candidate.a_goal.display in base_angle_compute_goals:
                continue
            if _has_cross_domain_b(candidate):
                candidates.append(candidate)
    return candidates


def _has_cross_domain_b(candidate: ComputeCandidate) -> bool:
    return bool(candidate.b_goals) and any(
        goal.domain != candidate.a_goal.domain for goal in candidate.b_goals
    )


def discover_compute_candidates(
    state: ComputeDiscoveryState,
    *,
    construction_dsl: str,
    visual_hints_json: str | None = None,
    source_problem: str | None = None,
) -> ComputeInterventionResult:
    """Discover A only after a domain-local branch adds new actionable constants B."""

    baseline_constants, baseline_trig_events = _expand_angle_trig_constants(
        state.known_constants,
        branch="baseline",
        start_round=0,
    )
    # Preserve DDAR-direct angle values as explicit B leaves.  Their derived
    # trig constants are intentionally not separate leaves: the angle itself
    # must be materialised first when a cross-domain formula needs it.
    baseline_seed_events = (
        *_ddar_direct_angle_seed_events(baseline_constants),
        *baseline_trig_events,
    )
    private_baseline = propagate_formula_pool(
        initial_constants=baseline_constants,
        formula_pool=state.length_pool,
        relative_facts=state.relative_facts,
        branch="baseline_private_length",
        initial_events=baseline_seed_events,
        source_for_new_constants="private",
    )
    baseline = propagate_formula_pool(
        initial_constants=private_baseline.known_constants,
        formula_pool=state.cross_domain_pool,
        relative_facts=state.relative_facts,
        branch="baseline",
        initial_events=private_baseline.events,
        source_for_new_constants="private",
    )
    baseline_names = _constant_names(baseline.known_constants)
    branch_results: dict[str, PropagationResult] = {
        "baseline_private_length": private_baseline,
    }
    candidates: list[ComputeCandidate] = []

    angle_constants, angle_seed_events = _solve_angle_branch(
        state,
        baseline.known_constants,
    )
    base_angle_compute_goals = _base_angle_affine_goals(
        state,
        baseline.known_constants,
    )
    base_angle_compute_goals.update(state.base_angle_compute_goals)
    base_angle_compute_goals.update(
        event.constant.compute_goal
        for event in angle_seed_events
        if event.witness_formula_id == "angle_affine_closure"
        and event.constant.compute_goal
    )
    angle_result = propagate_formula_pool(
        initial_constants=angle_constants,
        formula_pool=state.cross_domain_pool,
        relative_facts=state.relative_facts,
        branch="angle",
        initial_events=(*baseline.events, *angle_seed_events),
    )
    branch_results["angle"] = angle_result
    candidates.extend(
        _candidates_from_branch(
            construction_dsl=construction_dsl,
            visual_hints_json=visual_hints_json,
            source_problem=source_problem,
            source_branch="angle",
            baseline_names=baseline_names,
            branch_events=angle_result.events,
            base_angle_compute_goals=base_angle_compute_goals,
        )
    )

    length_result = propagate_formula_pool(
        initial_constants=baseline.known_constants,
        formula_pool=state.length_pool,
        relative_facts=state.relative_facts,
        branch="length",
    )
    length_cross = propagate_formula_pool(
        initial_constants=length_result.known_constants,
        formula_pool=state.cross_domain_pool,
        relative_facts=state.relative_facts,
        branch="length",
        initial_events=length_result.events,
    )
    branch_results["length"] = length_cross
    candidates.extend(
        _candidates_from_branch(
            construction_dsl=construction_dsl,
            visual_hints_json=visual_hints_json,
            source_problem=source_problem,
            source_branch="length",
            baseline_names=baseline_names,
            branch_events=length_cross.events,
            base_angle_compute_goals=base_angle_compute_goals,
        )
    )

    candidates = list(_select_minimal_candidates(candidates))
    unique = {candidate.candidate_id: candidate for candidate in candidates}
    return ComputeInterventionResult(
        candidates=tuple(unique[key] for key in sorted(unique)),
        baseline=baseline,
        branch_results=branch_results,
        base_angle_compute_goals=tuple(sorted(base_angle_compute_goals)),
    )
