"""Formula snapshots and node-local compute candidate delta filtering."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable as IterableABC
from dataclasses import replace
from typing import Any, Iterable, Mapping

from newclid.data_generation.compute_closure import build_angle_formula_pool
from newclid.data_generation.compute_state import ComputeDiscoveryState
from newclid.data_generation.compute_types import (
    ComputeCandidate,
    relative_fact_id,
)
from newclid.data_generation.hybrid_types import FormulaDelta, FormulaSnapshot


def build_formula_snapshot(state: ComputeDiscoveryState) -> FormulaSnapshot:
    angle_pool = build_angle_formula_pool(state.angle_records)
    return FormulaSnapshot(
        length_formula_ids=tuple(sorted(state.length_pool.instances)),
        angle3_formula_ids=tuple(sorted(angle_pool.instances)),
        cross_formula_ids=tuple(sorted(state.cross_domain_pool.instances)),
        relative_fact_ids=tuple(
            sorted(relative_fact_id(fact) for fact in state.relative_facts)
        ),
    )


def diff_formula_snapshots(
    parent: FormulaSnapshot | None,
    child: FormulaSnapshot,
) -> FormulaDelta:
    if parent is None:
        added = child.all_formula_ids
        removed: frozenset[str] = frozenset()
    else:
        added = child.all_formula_ids - parent.all_formula_ids
        removed = parent.all_formula_ids - child.all_formula_ids

    domain_sets = {
        "length": frozenset(child.length_formula_ids),
        "angle3": frozenset(child.angle3_formula_ids),
        "cross": frozenset(child.cross_formula_ids),
        "relative": frozenset(child.relative_fact_ids),
    }
    return FormulaDelta(
        added_formula_ids=tuple(sorted(added)),
        removed_formula_ids=tuple(sorted(removed)),
        added_counts_by_domain={
            domain: len(added & formula_ids)
            for domain, formula_ids in domain_sets.items()
        },
    )


def compute_candidate_key(candidate: ComputeCandidate) -> str:
    payload = {
        "a_goal": candidate.a_goal.display.casefold(),
        "b_goals": sorted(goal.display.casefold() for goal in candidate.b_goals),
    }
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def compute_candidate_key_digest(candidate: ComputeCandidate) -> str:
    return hashlib.sha256(compute_candidate_key(candidate).encode("utf-8")).hexdigest()[:16]


def _collect_formula_ids(value: Any, output: set[str]) -> None:
    if isinstance(value, Mapping):
        witness = value.get("witness_formula_id")
        if witness:
            output.add(str(witness))
        formula_id = value.get("formula_id")
        if formula_id:
            output.add(str(formula_id))
        for formula in value.get("support_formula_ids") or ():
            output.add(str(formula))
        for nested in value.values():
            _collect_formula_ids(nested, output)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _collect_formula_ids(nested, output)


def candidate_formula_ancestors(candidate: ComputeCandidate) -> frozenset[str]:
    formula_ids = {str(item) for item in candidate.witness_formula_ids}
    _collect_formula_ids(candidate.discovery_debug, formula_ids)
    return frozenset(formula_ids)


def _normalize_structural_actions(
    structural_action_log: Iterable[Any],
) -> tuple[tuple[str, ...], ...]:
    actions: list[tuple[str, ...]] = []
    for raw_action in structural_action_log:
        if isinstance(raw_action, (str, bytes)):
            tokens = tuple(str(raw_action).split())
            if tokens:
                actions.append(tokens)
            continue
        if not isinstance(raw_action, IterableABC):
            continue
        raw_items = list(raw_action)
        if raw_items and all(
            isinstance(item, IterableABC) and not isinstance(item, (str, bytes))
            for item in raw_items
        ):
            for nested in raw_items:
                tokens = tuple(str(token) for token in nested)
                if tokens:
                    actions.append(tokens)
        else:
            tokens = tuple(str(token) for token in raw_items)
            if tokens:
                actions.append(tokens)
    return tuple(actions)


def _prove_action_display(tokens: Iterable[str]) -> str:
    return "prove " + " ".join(str(token) for token in tokens)


def _compute_action_display(goal: str) -> str:
    return str(goal)


def _hybrid_chain_payload(
    candidate: ComputeCandidate,
    *,
    structural_actions: tuple[tuple[str, ...], ...],
) -> dict[str, Any]:
    debug = candidate.discovery_debug if isinstance(candidate.discovery_debug, Mapping) else {}
    plan = debug.get("state_tree_plan") if isinstance(debug, Mapping) else {}
    if not isinstance(plan, Mapping):
        plan = {}
    compute_actions = tuple(
        str(goal)
        for goal in (
            plan.get("expanded_replay_actions")
            or candidate.action_log
            or (*[goal.display for goal in candidate.b_goals], candidate.a_goal.display)
        )
        if goal
    )
    typed_actions: list[dict[str, Any]] = [
        {
            "type": "prove",
            "goal": " ".join(tokens),
            "tokens": list(tokens),
        }
        for tokens in structural_actions
    ]
    typed_actions.extend(
        {
            "type": "compute",
            "goal": goal,
            "tokens": goal.split(),
        }
        for goal in compute_actions
    )
    display = " -> ".join(
        (
            _prove_action_display(action["tokens"])
            if action["type"] == "prove"
            else _compute_action_display(str(action["goal"]))
        )
        for action in typed_actions
    )
    return {
        "typed_action_chain": typed_actions,
        "typed_action_display": display,
        "structural_action_count": len(structural_actions),
        "compute_action_count": len(compute_actions),
        "total_chain_depth": max(0, len(typed_actions) - 1),
    }


def filter_delta_compute_candidates(
    candidates: Iterable[ComputeCandidate],
    *,
    delta_formula_ids: Iterable[str],
    inherited_candidate_keys: Iterable[str],
    origin_state_id: str,
    structural_action_log: Iterable[Iterable[str]],
) -> tuple[
    tuple[ComputeCandidate, ...],
    tuple[dict[str, Any], ...],
    tuple[str, ...],
]:
    delta = frozenset(str(item) for item in delta_formula_ids)
    inherited = set(str(item) for item in inherited_candidate_keys)
    accepted: list[ComputeCandidate] = []
    suppressed: list[dict[str, Any]] = []
    new_keys: set[str] = set()
    structural_actions = _normalize_structural_actions(structural_action_log)
    structural_log = [list(action) for action in structural_actions]

    for candidate in candidates:
        key = compute_candidate_key(candidate)
        ancestors = candidate_formula_ancestors(candidate)
        reasons: list[str] = []
        if key in inherited or key in new_keys:
            reasons.append("candidate_seen_in_ancestor")
        if not (ancestors & delta):
            reasons.append("candidate_does_not_depend_on_delta_formula")
        if reasons:
            suppressed.append(
                {
                    "candidate": candidate.to_dict(),
                    "candidate_key": key,
                    "candidate_formula_ancestors": sorted(ancestors),
                    "reasons": reasons,
                }
            )
            continue

        debug = dict(candidate.discovery_debug)
        chain_payload = _hybrid_chain_payload(
            candidate,
            structural_actions=structural_actions,
        )
        debug["hybrid_origin"] = {
            "origin_state_id": origin_state_id,
            "structural_action_log": structural_log,
            "delta_formula_ids": sorted(delta),
            "candidate_formula_ancestors": sorted(ancestors),
            "novelty": "new",
            **chain_payload,
        }
        plan = debug.get("state_tree_plan")
        if isinstance(plan, Mapping):
            updated_plan = dict(plan)
            updated_plan.setdefault(
                "compute_display",
                updated_plan.get("expanded_display") or updated_plan.get("display") or "",
            )
            updated_plan["hybrid_typed_action_chain"] = chain_payload["typed_action_chain"]
            updated_plan["hybrid_typed_action_display"] = chain_payload[
                "typed_action_display"
            ]
            updated_plan["hybrid_chain_depth"] = chain_payload["total_chain_depth"]
            if chain_payload["typed_action_display"]:
                updated_plan["display"] = chain_payload["typed_action_display"]
                updated_plan["expanded_display"] = chain_payload["typed_action_display"]
            debug["state_tree_plan"] = updated_plan
        accepted.append(replace(candidate, discovery_debug=debug))
        new_keys.add(key)

    return (
        tuple(accepted),
        tuple(suppressed),
        tuple(sorted(new_keys)),
    )
