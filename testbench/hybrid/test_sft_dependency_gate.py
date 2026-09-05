from newclid.data_generation.hybrid_pipeline import (
    _final_enforce_compute_sft_dependency_gate,
    _final_formula_semantic_dependencies,
    _final_teaching_difficulty_metrics,
)
from newclid.data_generation.compute_intervention import (
    _canonicalize_candidate,
    _special_angle_from_values,
)
import sympy as sp
from newclid.data_generation.compute_types import ComputeCandidate
from newclid.data_generation.reasoning_graph import (
    _apply_compute_sft_quality_gate,
    build_teaching_reasoning_text,
    _formula_application_teaching_reasoning,
    _normalize_teaching_reasoning_graph,
    _teaching_binding_audit,
)


def test_reasoning_gate_rejects_formula_that_does_not_contain_its_output():
    sample = {
        "type": "compute",
        "a_goal": "lcompute c d",
        "chain": ["lcompute c d"],
        "raw_candidate": {"construction_dsl": "assume shape parallelogram a b c d"},
        "teaching_reasoning_graph": {
            "root": "lcompute c d",
            "teaching_order": ["lcompute c d"],
            "hyperedges": [{
                "id": "teaching:lcompute c d",
                "kind": "formula_application",
                "output": "lcompute c d",
                "inputs": [],
                "core_formula": {
                    "formula_id": "bad:ad_bc",
                    "formula_name": "length_affine",
                    "equation": "Eq(LEN__a__d - LEN__b__c, 0)",
                    "symbols": ["LEN__a__d", "LEN__b__c"],
                    "solve_for": "LEN__c__d",
                    "source_statements": ["shape parallelogram a b c d"],
                },
                "local_reasoning": {
                    "planning": "由已知关系建立方程。",
                    "derivation": "因此可以求出目标。",
                    "template_key": "test",
                    "evidence": {"evidence_status": "trace_backed"},
                },
            }],
            "binding_audit": {"unbound_goals": [], "complete": True},
        },
    }

    build_teaching_reasoning_text(sample, raw_graph={"root": "lcompute c d"})

    mismatches = sample["teaching_reasoning_graph"]["reasoning_quality"][
        "formula_output_direction_mismatches"
    ]
    assert [item["output"] for item in mismatches] == ["lcompute c d"]
    assert sample["teaching_reasoning_graph"]["reasoning_quality"]["complete"] is False


def test_reasoning_gate_rejects_an_empty_rendered_conclusion():
    sample = {
        "type": "compute",
        "a_goal": "lcompute a e",
        "chain": ["lcompute a e"],
        "teaching_reasoning_graph": {
            "root": "lcompute a e",
            "teaching_order": ["lcompute a e"],
            "nodes": [{"goal": "lcompute a e"}],
            "hyperedges": [{
                "id": "teaching:lcompute a e",
                "kind": "formula_application",
                "output": "lcompute a e",
                "inputs": [],
                "core_formula": {
                    "formula_id": "length_affine:test",
                    "formula_name": "length_affine",
                    "equation": "Eq(LEN__a__e, LEN__a__b/2)",
                    "symbols": ["LEN__a__e", "LEN__a__b"],
                },
                "local_reasoning": {
                    "planning": "由全等三角形的对应边相等，可得。",
                    "derivation": "因此可以确定线段 ae 的长度。",
                    "template_key": "test",
                    "evidence": {"evidence_status": "trace_backed"},
                },
            }],
            "binding_audit": {"unbound_goals": [], "complete": True},
        },
    }

    build_teaching_reasoning_text(sample, raw_graph={"root": "lcompute a e"})

    quality = sample["teaching_reasoning_graph"]["reasoning_quality"]
    assert quality["empty_conclusion_goals"] == ["lcompute a e"]
    assert quality["complete"] is False


def _cyclic_length_sample():
    return {
        "type": "compute",
        "id": "compute_cycle_test",
        "a_goal": "lcompute a c",
        "chain": ["lcompute a b", "lcompute a c"],
        "raw_candidate": {
            "construction_dsl": "assume cong a b a c; assume lconst b c 12"
        },
        "teaching_reasoning_graph": {
            "root": "lcompute a c",
            "cycle_detected": False,
            "cycle_nodes": [],
            "hyperedges": [
                {
                    "id": "teaching:lcompute a b",
                    "kind": "formula_application",
                    "output": "lcompute a b",
                    "inputs": ["lcompute a c"],
                    "source_event_id": "event:ab",
                    "core_formula": {
                        "formula_name": "length_affine",
                        "input_symbols": ["LEN__a__c"],
                    },
                },
                {
                    "id": "teaching:lcompute a c",
                    "kind": "formula_application",
                    "output": "lcompute a c",
                    "inputs": ["lcompute a b"],
                    "source_event_id": "event:ac",
                    "core_formula": {
                        "formula_name": "law_of_cosines",
                        "input_symbols": ["LEN__a__b"],
                    },
                },
            ],
        },
    }


def test_normalized_teaching_graph_marks_mutual_length_dependency_as_cycle():
    sample = _cyclic_length_sample()

    _normalize_teaching_reasoning_graph(sample)

    graph = sample["teaching_reasoning_graph"]
    assert graph["cycle_detected"] is True
    assert set(graph["cycle_nodes"]) == {"lcompute a b", "lcompute a c"}
    metrics = _final_teaching_difficulty_metrics(graph, sample["chain"])
    assert metrics["status"] == "invalid_plan"
    assert metrics["difficulty_depth"] is None


def test_compute_sft_gate_rejects_unresolved_difficulty_metric():
    sample = _cyclic_length_sample()
    sample["reasoning_quality"] = {"complete": True}
    sample["teaching_depth_metrics"] = {
        "status": "cycle_or_unresolved",
        "teaching_chain_node_count": None,
        "difficulty_depth": None,
    }

    _apply_compute_sft_quality_gate(sample)

    assert sample["sft_eligible"] is False
    assert sample["reasoning_quality"]["complete"] is False
    assert sample["reasoning_quality"]["difficulty_metric_complete"] is False
    assert (
        sample["reasoning_quality"]["difficulty_metric_status"]
        == "cycle_or_unresolved"
    )


def test_compute_sft_gate_accepts_complete_reasoning_and_metric():
    sample = {
        "type": "compute",
        "reasoning_quality": {"complete": True},
        "teaching_depth_metrics": {
            "status": "ok",
            "teaching_chain_node_count": 3,
            "difficulty_depth": 3,
        },
        "teaching_reasoning_graph": {},
    }

    _apply_compute_sft_quality_gate(sample)

    assert sample["sft_eligible"] is True
    assert sample["reasoning_quality"]["complete"] is True
    assert sample["reasoning_quality"]["difficulty_metric_complete"] is True


def test_final_dataset_gate_defensively_overrides_stale_true_flag():
    sample = {
        "type": "compute",
        "sft_eligible": True,
        "reasoning_quality": {"complete": True},
        "teaching_depth_metrics": {
            "status": "cycle_or_unresolved",
            "teaching_chain_node_count": None,
            "difficulty_depth": None,
        },
    }

    accepted = _final_enforce_compute_sft_dependency_gate(sample)

    assert accepted is False
    assert sample["sft_eligible"] is False
    assert sample["reasoning_quality"]["complete"] is False


def test_final_dataset_gate_rejects_collapsed_decomposable_equation_system():
    sample = {
        "type": "compute",
        "a_goal": "lcompute a d",
        "sft_eligible": True,
        "reasoning_quality": {"complete": True},
        "teaching_depth_metrics": {
            "status": "ok",
            "teaching_chain_node_count": 2,
            "difficulty_depth": 2,
        },
        "reasoning_core_formula": {
            "formula_name": "minimal_equation_system",
            "metadata": {
                "teaching_semantic_steps": [
                    {
                        "output_goal": "lcompute a d",
                        "semantic_input_goals": [
                            "lcompute a b",
                            "lcompute b d",
                        ],
                    },
                    {
                        "output_goal": "lcompute b d",
                        "semantic_input_goals": ["lcompute a b"],
                    },
                ]
            },
        },
    }

    accepted = _final_enforce_compute_sft_dependency_gate(sample)

    assert accepted is False
    assert sample["sft_eligible"] is False
    assert sample["reasoning_quality"]["complete"] is False
    assert sample["reasoning_quality"]["decomposable_system_collapsed"] is True


def _lifted_angle_sample(*, include_bridge: bool, include_trig_formula: bool):
    edges = []
    if include_trig_formula:
        edges.append(
            {
                "id": "teaching:cos",
                "output": "cos_compute a b o",
                "inputs": ["lcompute b o"],
                "core_formula": {
                    "formula_name": "law_of_cosines",
                    "solve_for": "COS__a__b__o",
                },
            }
        )
    if include_bridge:
        edges.append(
            {
                "id": "teaching:angle",
                "output": "angle3_compute a b o",
                "inputs": ["cos_compute a b o"],
                "core_formula": {
                    "formula_name": "trig_to_angle3",
                    "solve_for": "ANG3__a__b__o",
                },
            }
        )
    return {
        "type": "compute",
        "a_goal": "angle3_compute a b o",
        "sft_eligible": True,
        "reasoning_quality": {"complete": True},
        "teaching_depth_metrics": {
            "status": "ok",
            "teaching_chain_node_count": 3,
            "difficulty_depth": 2,
        },
        "raw_candidate": {
            "discovery_debug": {
                "canonicalization": {
                    "original_a_goal": "cos_compute a b o",
                },
                "state_tree_plan": {
                    "steps": [
                        {
                            "a_goal": "angle3_compute a b o",
                            "a_symbol": "COS__a__b__o",
                        }
                    ]
                },
            }
        },
        "teaching_reasoning_graph": {"hyperedges": edges},
    }


def test_final_dataset_gate_rejects_representation_lift_without_bridge():
    sample = _lifted_angle_sample(include_bridge=False, include_trig_formula=True)

    accepted = _final_enforce_compute_sft_dependency_gate(sample)

    assert accepted is False
    assert sample["reasoning_quality"]["representation_lift_without_bridge"] is True
    assert sample["reasoning_quality"]["representation_lift_bridge_audit"]["missing"] == [
        "bridge:cos_compute a b o->angle3_compute a b o"
    ]


def test_final_dataset_gate_accepts_explicit_trig_then_angle_bridge():
    sample = _lifted_angle_sample(include_bridge=True, include_trig_formula=True)

    accepted = _final_enforce_compute_sft_dependency_gate(sample)

    assert accepted is True
    assert sample["reasoning_quality"]["representation_lift_without_bridge"] is False


def test_canonicalization_preserves_pre_lift_trig_teaching_step():
    formula = {
        "formula_id": "law_of_cosines:test",
        "formula_name": "law_of_cosines",
        "formula_domain": "length_trig",
        "equation": "Eq(LEN__a__o**2, LEN__a__b**2 + LEN__b__o**2 - 2*LEN__a__b*LEN__b__o*COS__a__b__o)",
        "symbols": ["LEN__a__o", "LEN__a__b", "LEN__b__o", "COS__a__b__o"],
    }
    candidate = ComputeCandidate.create(
        construction_dsl="assume lconst a b 2; assume lconst a o 2",
        a_goal="cos_compute a b o",
        b_goals=["lcompute b o"],
        action_log=("lcompute b o", "cos_compute a b o"),
        discovery_debug={
            "state_tree_plan": {
                "steps": [
                    {
                        "a_goal": "cos_compute a b o",
                        "a_symbol": "COS__a__b__o",
                        "a_domain": "trig",
                        "b_goals": ["lcompute b o"],
                        "core_formula": formula,
                    }
                ]
            }
        },
    )

    lifted = _canonicalize_candidate(
        candidate,
        trig_replacements={"cos_compute a b o": "angle3_compute a b o"},
        lifted_angle_values={"angle3_compute a b o": "1/6"},
    )

    assert lifted.action_log == (
        "lcompute b o",
        "cos_compute a b o",
        "angle3_compute a b o",
    )
    plan = lifted.discovery_debug["state_tree_plan"]
    assert [step["a_goal"] for step in plan["teaching_steps"]] == [
        "cos_compute a b o",
        "angle3_compute a b o",
    ]
    assert plan["teaching_steps"][1]["core_formula"]["formula_name"] == "trig_to_angle3"


def test_canonicalization_keeps_trig_b_boundary_for_lifted_angle_target():
    candidate = ComputeCandidate.create(
        construction_dsl="assume shape rectangle a b c d",
        a_goal="tan_compute a b d",
        b_goals=["tan_compute b a c"],
        action_log=("tan_compute b a c", "tan_compute a b d"),
        discovery_debug={
            "state_tree_plan": {
                "steps": [{
                    "a_goal": "tan_compute a b d",
                    "a_symbol": "TAN__a__b__d",
                    "a_domain": "trig",
                    "b_goals": ["tan_compute b a c"],
                }]
            }
        },
    )

    lifted = _canonicalize_candidate(
        candidate,
        trig_replacements={
            "tan_compute a b d": "angle3_compute a b d",
            "tan_compute b a c": "angle3_compute b a c",
        },
        lifted_angle_values={
            "angle3_compute a b d": "1/6",
            "angle3_compute b a c": "1/6",
        },
    )

    assert lifted.a_goal.display == "angle3_compute a b d"
    assert [goal.display for goal in lifted.b_goals] == ["tan_compute b a c"]
    assert lifted.action_log == (
        "tan_compute b a c",
        "tan_compute a b d",
        "angle3_compute a b d",
    )
    assert lifted.discovery_debug["state_tree_plan"]["steps"][0]["b_goals"] == [
        "tan_compute b a c"
    ]


def test_positive_special_tangent_uniquely_lifts_to_ordinary_acute_angle():
    assert _special_angle_from_values({"tan": sp.sqrt(3) / 3}) == sp.Rational(1, 6)


def test_sft_gate_rejects_relational_ddar_angle_leaf_without_numeric_anchor():
    sample = {
        "type": "compute",
        "a_goal": "angle3_compute b o c",
        "reasoning_quality": {"complete": True},
        "teaching_depth_metrics": {
            "status": "ok",
            "teaching_chain_node_count": 2,
            "difficulty_depth": 2,
        },
        "teaching_reasoning_graph": {
            "hyperedges": [{
                "id": "teaching:angle3_compute c o d",
                "kind": "synthetic_teaching_leaf",
                "output": "angle3_compute c o d",
                "inputs": [],
                "core_formula": None,
                "source_event_id": None,
                "local_reasoning": {
                    "evidence": {
                        "evidence_status": "trace_backed",
                        "statement": "angle3_eq a o b c o d",
                        "reason": "Angle3Bridge[angle3_relation_topology_alias_left]",
                        "premises": [
                            "angle3_supp b o c c o d",
                            "opp_ray a o c",
                        ],
                    }
                },
            }]
        },
    }

    _apply_compute_sft_quality_gate(sample)

    assert sample["sft_eligible"] is False
    assert sample["reasoning_quality"]["angle_value_anchor_missing"] == [
        "angle3_compute c o d"
    ]


def test_formula_dependencies_do_not_promote_explicit_angle_constant_to_goal():
    formula = {
        "formula_id": "angle3_topology:central_inscribed:test",
        "formula_name": "global_circle_central_inscribed_minor",
        "formula_domain": "angle3",
        "equation": "Eq(2*ANG3__a__c__b, ANG3__a__o__b)",
        "symbols": ["ANG3__a__c__b", "ANG3__a__o__b"],
        "semantic_required_symbols": ["ANG3__a__c__b"],
    }

    dependencies, annotated = _final_formula_semantic_dependencies(
        formula,
        output_goal="angle3_compute a o b",
        construction_dsl=(
            "assume circle o a b c; "
            "assume lconst o a 6; "
            "assume angle3_const a c b 1pi/3"
        ),
    )

    assert dependencies == ()
    # Retain the equation's semantic boundary for auditing even though the
    # value is already supplied by the DSL and needs no teaching action.
    assert annotated["semantic_required_symbols"] == ["ANG3__a__c__b"]


def test_circle_angle_reasoning_keeps_explicit_angle_value_as_a_premise():
    reasoning = _formula_application_teaching_reasoning(
        details={
            "formula_name": "global_circle_central_inscribed_minor",
            "symbols": ["ANG3__a__c__b", "ANG3__a__o__b"],
            "source_statements": ["circle o a b c"],
        },
        goal="angle3_compute a o b",
        output="∠AOB 的度数",
        input_display=[],
        sample={
            "raw_candidate": {
                "construction_dsl": (
                    "assume circle o a b c; "
                    "assume lconst o a 6; "
                    "assume angle3_const a c b 1pi/3"
                )
            }
        },
    )

    assert reasoning is not None
    planning, _, _ = reasoning
    assert planning.startswith("已知∠ACB=π/3。")
    assert "∠AOB=2∠ACB" in planning


def test_binding_audit_accepts_trace_backed_premise_after_evidence_attachment():
    graph = {
        "hyperedges": [
            {
                "id": "teaching:angle3_compute a c b",
                "kind": "synthetic_teaching_leaf",
                "output": "angle3_compute a c b",
                "inputs": [],
                "core_formula": None,
                "source_event_id": None,
                "local_reasoning": {
                    "evidence": {
                        "evidence_status": "trace_backed",
                        "reason": "Premise",
                        "statement": "angle3_const a c b 1pi/3",
                    }
                },
            }
        ]
    }

    assert _teaching_binding_audit(graph) == {
        "unbound_goals": [],
        "complete": True,
    }
