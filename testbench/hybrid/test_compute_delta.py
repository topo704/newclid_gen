from newclid.data_generation.compute_delta import (
    candidate_formula_ancestors,
    compute_candidate_key,
    diff_formula_snapshots,
    filter_delta_compute_candidates,
)
from newclid.data_generation.compute_types import ComputeCandidate
from newclid.data_generation.hybrid_types import FormulaSnapshot


def _snapshot(*, length=(), angle=(), cross=(), relative=()):
    return FormulaSnapshot(
        length_formula_ids=tuple(length),
        angle3_formula_ids=tuple(angle),
        cross_formula_ids=tuple(cross),
        relative_fact_ids=tuple(relative),
    )


def _candidate(formula_id: str) -> ComputeCandidate:
    return ComputeCandidate.create(
        construction_dsl="a = free a; b = free b; c = free c;",
        a_goal="lcompute a b",
        b_goals=("angle3_compute a b c",),
        route="angle_to_length",
        witness_formula_ids=(formula_id,),
        discovery_debug={
            "target_event": {
                "witness_formula_id": formula_id,
                "support_formula_ids": ["relative_fact:test"],
            }
        },
    )


def test_formula_delta_empty_for_identical_snapshots():
    snapshot = _snapshot(length=("length:a",), cross=("cross:b",))
    delta = diff_formula_snapshots(snapshot, snapshot)
    assert delta.empty
    assert delta.added_formula_ids == ()


def test_delta_filter_requires_new_formula_and_suppresses_ancestor_key():
    candidate = _candidate("cross:new")
    assert candidate_formula_ancestors(candidate) == frozenset(
        {"cross:new", "relative_fact:test"}
    )

    accepted, suppressed, keys = filter_delta_compute_candidates(
        (candidate,),
        delta_formula_ids=("cross:new",),
        inherited_candidate_keys=(),
        origin_state_id="state_child",
        structural_action_log=(("perp", "a", "b", "b", "c"),),
    )
    assert len(accepted) == 1
    assert not suppressed
    assert keys == (compute_candidate_key(candidate),)

    accepted, suppressed, _ = filter_delta_compute_candidates(
        (candidate,),
        delta_formula_ids=("cross:new",),
        inherited_candidate_keys=keys,
        origin_state_id="state_grandchild",
        structural_action_log=(),
    )
    assert not accepted
    assert suppressed[0]["reasons"] == ["candidate_seen_in_ancestor"]


def test_relative_fact_can_be_the_delta_cause():
    candidate = _candidate("cross:old")
    accepted, _, _ = filter_delta_compute_candidates(
        (candidate,),
        delta_formula_ids=("relative_fact:test",),
        inherited_candidate_keys=(),
        origin_state_id="state_child",
        structural_action_log=(),
    )
    assert len(accepted) == 1
