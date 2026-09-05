from newclid.data_generation.hybrid_pipeline import (
    _base_direct_explicit_teaching_steps,
    _declared_shape_explicit_teaching_steps,
    _final_formula_semantic_dependencies,
    _final_semantic_teaching_certificate,
    _joint_midpoint_cosine_teaching_steps,
)
from newclid.data_generation.reasoning_graph import (
    _construction_angle_leaf_reasoning,
    _derived_midpoint_length_reasoning,
    display_statement,
    _expand_nontrivial_structural_teaching_nodes,
    _formula_application_teaching_reasoning,
    _joint_midpoint_cosine_local_reasoning,
    _merge_linearized_semantic_provenance,
    _minimal_system_source_equation_display,
    _normalize_teaching_reasoning_graph,
    _structural_teaching_local_reasoning,
)


def test_congruent_triangle_statement_is_not_rendered_as_vague_correspondence():
    assert display_statement("contri a b c a c d") == "△ABC与△ACD全等"


def test_declared_parallelogram_side_macro_keeps_target_in_formula():
    record = {
        "a_goal": "lcompute c d",
        "construction_dsl": (
            "assume shape parallelogram a b c d; "
            "assume lconst a b 5"
        ),
        "raw_candidate": {
            "discovery_debug": {
                "base_direct_certificates": [
                    {"compute_goal": "lcompute c d"},
                    {"compute_goal": "lcompute a d"},
                ]
            }
        },
    }

    steps = _declared_shape_explicit_teaching_steps(record)
    cd = steps["lcompute c d"]
    assert cd["dependencies"] == ()
    assert "LEN__c__d" in cd["core_formula"]["symbols"]
    assert "LEN__a__b" in cd["core_formula"]["symbols"]
    ad = steps["lcompute a d"]
    assert ad["dependencies"] == ("lcompute b c",)
    assert set(ad["core_formula"]["symbols"]) == {"LEN__a__d", "LEN__b__c"}


def test_explicit_rectangle_side_macro_beats_direct_congruence_replay():
    record = {
        "a_goal": "lcompute c d",
        "construction_dsl": (
            "assume shape rectangle a b c d; "
            "assume lconst a b sqrt(3); assume lconst b c 1"
        ),
        "raw_candidate": {
            "discovery_debug": {
                "base_direct_certificates": [{
                    "compute_goal": "lcompute c d",
                    "replay_scope": "original_dsl_single_goal",
                    "witness_formula_id": "global_contri:test",
                }]
            }
        },
    }

    steps = _declared_shape_explicit_teaching_steps(record)

    assert steps["lcompute c d"]["dependencies"] == ()
    formula = steps["lcompute c d"]["core_formula"]
    assert formula["formula_id"].startswith("shape_side_equality:rectangle:")
    assert set(formula["symbols"]) == {"LEN__a__b", "LEN__c__d"}


def test_structural_steps_do_not_reprove_an_explicit_side_premise():
    formula = {
        "formula_id": "global_contrir:test",
        "formula_name": "global_contrir",
        "equation": "Eq(LEN__a__d, LEN__b__d)",
        "symbols": ["LEN__a__d", "LEN__b__d"],
        "source_statements": ["contrir a d e b d e"],
        "metadata": {"variant": 1, "teaching_proof_status": "ddar_complete"},
    }
    record = {
        "a_goal": "lcompute c d",
        "construction_dsl": "assume cong a d b d; assume lconst a c 12",
        "raw_candidate": {
            "discovery_debug": {
                "base_direct_certificates": [{
                    "compute_goal": "lcompute c d",
                    "target_symbol": "LEN__c__d",
                    "replay_scope": "original_dsl_single_goal",
                    "teaching_formula_bundle": [formula],
                    "event": {"event_id": "test:event"},
                }]
            }
        },
    }

    steps = _base_direct_explicit_teaching_steps(record)

    assert "prove contrir a d e b d e" not in steps
    assert "prove cong a d b d" not in steps


def test_structural_renderer_distinguishes_congruence_from_similarity():
    local = _structural_teaching_local_reasoning({
        "kind": "structural_relation_prove",
        "output": "prove cong a d b d",
        "core_formula": {
            "formula_id": "global_contrir:test",
            "formula_name": "global_contrir",
            "equation": "Eq(LEN__a__d, LEN__b__d)",
            "source_statements": ["contrir a d e b d e"],
            "metadata": {
                "teaching_relation_node": True,
                "teaching_relation_statement": "cong a d b d",
            },
        },
    })

    assert local is not None
    assert "由全等三角形的对应边相等" in local["planning"]
    assert "相似三角形" not in local["planning"]


def test_structural_renderer_hides_formal_orientation_guards():
    relation = "contrir a d e b d e"
    local = _structural_teaching_local_reasoning({
        "kind": "structural_prove",
        "core_formula": {
            "formula_id": "teaching_structural_proof:test",
            "formula_name": "structural_triangle_proof",
            "equation": relation,
            "source_statements": [relation],
            "metadata": {
                "triangle_relation": relation,
                "ddar_proof_bundle": {
                    "roots": [{
                        "statement": relation,
                        "reason": "r67 SAS Congruence of triangles (Reverse)",
                        "premises": [
                            {"statement": "angle3_eq a d e b d e"},
                            {"statement": "cong a d b d"},
                            {"statement": "cong d e d e"},
                            {"statement": "ncoll a d e"},
                            {"statement": "sameclock a d e b e d"},
                        ],
                    }],
                },
            },
        },
    })

    assert local is not None
    assert "DE为公共边" in local["planning"]
    assert "不共线" not in local["planning"]
    assert "方向关系" not in local["planning"]


def test_similarity_renderer_uses_compact_proof_facts_and_actual_right_vertices():
    relation = "simtri a b c a e d"
    facts = [
        {"statement": relation, "reason": "r34 AA Similarity of triangles (direct)"},
        {"statement": "angle3_const a c b 1pi/2", "reason": "Angle3Bridge[perp_to_angle3_const]"},
        {"statement": "perp a c b c", "reason": "Premise"},
        {"statement": "angle3_const a d e 1pi/2", "reason": "Angle3Bridge[perp_to_angle3_const]"},
        {"statement": "perp a d d e", "reason": "Premise"},
        {"statement": "angle3_eq a b c a e d", "reason": "Angle3 Affine"},
        {"statement": "same_ray b a e", "reason": "DiagramTopology[trusted_problem_coordinates]"},
        {"statement": "same_ray c a d", "reason": "DiagramTopology[trusted_problem_coordinates]"},
    ]
    local = _structural_teaching_local_reasoning({
        "kind": "structural_prove",
        "output": "prove " + relation,
        "core_formula": {
            "formula_id": "teaching_structural_proof:" + relation,
            "formula_name": "structural_triangle_proof",
            "equation": relation,
            "source_statements": [relation],
            "metadata": {
                "triangle_relation": relation,
                "proof_facts": facts,
                "teaching_proof_status": "ddar_complete",
            },
        },
    })

    assert local is not None
    assert "由已记录的结构证明" not in local["planning"]
    assert "射线AB与射线AE方向相同" in local["planning"]
    assert "射线AC与射线AD方向相同" in local["planning"]
    assert "∠ACB=∠ADE=90°" in local["planning"]
    assert "∠BAC=∠EAD" in local["planning"]
    assert "AA相似判定" in local["planning"]


def test_derived_midpoint_keeps_half_equation_and_congruence_bridge():
    details = {
        "equation": "Eq(LEN__a__e, LEN__a__b/2)",
        "symbols": ["LEN__a__b", "LEN__a__e"],
        "source_statements": ["midp e a b"],
        "metadata": {
            "ddar_proof_bundle": {
                "roots": [{
                    "statement": "midp e a b",
                    "premises": [
                        {"statement": "coll a e b"},
                        {"statement": "cong a e b e", "premises": [
                            {"statement": "contrir a d e b d e"}
                        ]},
                    ],
                }],
            }
        },
    }

    text = _derived_midpoint_length_reasoning(
        details,
        "AE=AB/2",
        {"raw_candidate": {"construction_dsl": "assume coll a e b"}},
    )

    assert text is not None
    assert "△ADE与△BDE全等" in text
    assert "AE=BE" in text
    assert "E是AB的中点" in text
    assert text.endswith("AE=AB/2。")


def test_graph_expander_does_not_reprove_triangle_for_given_side_equality():
    relation = "contrir a d e b d e"
    component = {
        "formula_name": "global_contrir",
        "symbols": ["LEN__a__d", "LEN__b__d"],
        "source_statements": [relation],
    }
    sample = {
        "chain": ["lcompute b d"],
        "raw_candidate": {"construction_dsl": "assume cong a d b d"},
        "teaching_reasoning_graph": {
            "hyperedges": [{
                "output": "lcompute b d",
                "inputs": [],
                "core_formula": {
                    "formula_name": "minimal_equation_system",
                    "symbols": ["LEN__a__d", "LEN__b__d"],
                    "metadata": {
                        "component_formulas": [component],
                        "ddar_proof_bundle": {
                            "complete": True,
                            "roots": [{
                                "statement": relation,
                                "source_kind": "ddar_derived",
                                "premises": [],
                            }],
                        },
                    },
                },
            }],
        },
    }

    _expand_nontrivial_structural_teaching_nodes(sample, None)

    assert sample["chain"] == ["lcompute b d"]
    assert all(
        edge.get("kind") != "structural_prove"
        for edge in sample["teaching_reasoning_graph"]["hyperedges"]
    )


def _ab_ad_formula():
    return {
        "formula_id": "length_affine:test:ab_ad",
        "formula_name": "length_affine",
        "formula_domain": "length",
        "equation": "Eq(LEN__a__b - LEN__a__d, 0)",
        "symbols": ["LEN__a__b", "LEN__a__d"],
        "input_symbols": ["LEN__a__b"],
        "source_statements": ["length_affine a b 1/1 a d -1/1 0/1"],
        "metadata": {},
    }


def test_square_side_transfer_is_rendered_from_the_declared_shape():
    details = _ab_ad_formula()
    sample = {
        "raw_candidate": {
            "construction_dsl": "assume shape square a b c d; assume lconst a b 4"
        }
    }

    rendered = _formula_application_teaching_reasoning(
        details=details,
        goal="lcompute a d",
        output="线段 ad 的长度",
        input_display=["AB=4"],
        sample=sample,
    )

    assert rendered is not None
    planning, derivation, template_key = rendered
    assert template_key == "shape_side_equality_teaching"
    assert "ABCD是正方形" in planning
    assert "正方形四边相等" in planning
    assert "AD=AB" in planning
    assert "BD" not in planning
    assert "DDAR" not in planning


def test_unselected_pythagorean_trace_cannot_overwrite_direct_side_formula():
    details = _ab_ad_formula()
    event = {
        "presentation_evidence": [
            {
                **details,
                "metadata": {
                    "provenance_kind": "ddar_derived",
                    "ddar_proof_bundle": {"complete": True, "roots": []},
                },
            }
        ],
        "linearization_trace": [
            {
                "semantic_origin": "pythagorean",
                "original_formula": "pythagorean",
                "original_equation": "Eq(LEN__b__d**2, LEN__a__b**2 + LEN__a__d**2)",
                "known_inputs": [
                    {"symbol": "LEN__a__b"},
                    {"symbol": "LEN__b__d"},
                ],
            }
        ],
    }

    merged = _merge_linearized_semantic_provenance(
        details,
        event,
        allowed_input_symbols={"LEN__a__b"},
    )

    metadata = merged["metadata"]
    assert metadata.get("semantic_origin") != "pythagorean"
    assert "LEN__b__d" not in str(metadata.get("semantic_equation") or "")
    assert "semantic_provenance" not in merged


def test_virtual_teaching_formula_uses_semantic_inputs_not_reduced_replay_inputs():
    formula = {
        "formula_id": "length_affine:test:ad_bc",
        "formula_name": "length_affine",
        "equation": "Eq(LEN__a__d - LEN__b__c, 0)",
        "symbols": ["LEN__a__d", "LEN__b__c"],
        # This is the compact state-tree/replay boundary that used to leak
        # into the teaching edge in GeoLaux 331_6_2.
        "input_symbols": ["COS__b__a__e"],
    }

    dependencies, annotated = _final_formula_semantic_dependencies(
        formula,
        output_goal="lcompute a d",
        construction_dsl="assume shape rhombus a b c d; assume lconst b e sqrt(3)",
    )

    assert dependencies == ("lcompute b c",)
    assert annotated["semantic_required_symbols"] == ["LEN__b__c"]
    assert annotated["input_symbols"] == ["COS__b__a__e"]


def test_virtual_teaching_formula_keeps_trig_bridge_and_omits_only_explicit_lengths():
    formula = {
        "formula_id": "law_of_cosines:test",
        "formula_name": "law_of_cosines",
        "equation": "Eq(LEN__a__b**2, LEN__a__e**2 + LEN__b__e**2 - 2*LEN__a__e*LEN__b__e*COS__b__a__e)",
        "symbols": ["LEN__a__b", "LEN__a__e", "LEN__b__e", "COS__b__a__e"],
        "input_symbols": ["COS__b__a__e"],
    }

    dependencies, annotated = _final_formula_semantic_dependencies(
        formula,
        output_goal="lcompute a b",
        construction_dsl="assume lconst b e sqrt(3)",
    )

    assert dependencies == ("lcompute a e", "cos_compute b a e")
    assert "LEN__b__e" in annotated["semantic_required_symbols"]


def test_rhombus_midpoint_cosine_is_a_joint_system_not_an_ab_ae_cycle():
    record = {
        "raw_candidate": {
            "construction_dsl": (
                "assume shape rhombus a b c d; assume midp e a d; "
                "assume lconst b e sqrt(3); assume angle3_const b c d 1pi/3"
            )
        }
    }

    steps = _joint_midpoint_cosine_teaching_steps(record)

    assert steps["lcompute a b"]["dependencies"] == ("cos_compute b a e",)
    assert steps["lcompute a e"]["dependencies"] == ("lcompute a b",)
    assert steps["cos_compute b a e"]["dependencies"] == (
        "angle3_compute b a e",
    )
    assert steps["angle3_compute b a e"]["core_formula"]["formula_name"] == "angle3_topology"
    assert steps["lcompute a b"]["core_formula"]["formula_name"] == "law_of_cosines"


def test_trace_backed_premise_leaf_is_bound_without_an_event_id():
    sample = {
        "a_goal": "angle3_compute b a c",
        "chain": ["angle3_compute b a c"],
        "raw_candidate": {"construction_dsl": "assume angle3_const c a b 1pi/6"},
        "teaching_reasoning_graph": {
            "root": "angle3_compute b a c",
            "hyperedges": [
                {
                    "output": "angle3_compute b a c",
                    "inputs": [],
                    "evidence": {
                        "evidence_status": "trace_backed",
                        "reason": "Premise",
                    },
                }
            ],
        },
    }

    _normalize_teaching_reasoning_graph(sample)

    assert sample["teaching_reasoning_graph"]["binding_audit"]["complete"]


def test_pythagorean_trace_requires_every_teaching_input_to_be_materialized():
    details = _ab_ad_formula()
    event = {
        "linearization_trace": [
            {
                "semantic_origin": "pythagorean",
                "original_formula": "pythagorean",
                "original_equation": "Eq(LEN__b__d**2, LEN__a__b**2 + LEN__a__d**2)",
                "known_inputs": [
                    {"symbol": "LEN__a__b"},
                    {"symbol": "LEN__b__d"},
                ],
            }
        ]
    }

    merged = _merge_linearized_semantic_provenance(
        details,
        event,
        allowed_input_symbols={"LEN__a__b"},
    )

    assert "semantic_provenance" not in merged
    assert "semantic_equation" not in merged["metadata"]


def test_base_direct_teaching_step_keeps_its_source_event_id():
    formula = _ab_ad_formula()
    record = {
        "raw_candidate": {
            "construction_dsl": "assume shape square a b c d; assume lconst a b 4",
            "discovery_debug": {
                "base_direct_certificates": [
                    {
                        "replay_scope": "original_dsl_single_goal",
                        "compute_goal": "lcompute a d",
                        "target_symbol": "LEN__a__d",
                        "teaching_formula": formula,
                        "event": {"event_id": "closure:01:0031:LEN__a__d"},
                    }
                ]
            },
        }
    }

    steps = _base_direct_explicit_teaching_steps(record)

    assert steps["lcompute a d"]["source_event_id"] == "closure:01:0031:LEN__a__d"


def test_reversed_given_angle_supplies_the_trig_teaching_bridge():
    formula = {
        "formula_id": "right_triangle_tan:test",
        "formula_name": "right_triangle_tan",
        "formula_domain": "cross_domain",
        "equation": "Eq(LEN__b__c, LEN__a__c*TAN__b__a__c)",
        "symbols": ["LEN__a__c", "LEN__b__c", "TAN__b__a__c"],
        "input_symbols": ["LEN__a__c", "TAN__b__a__c"],
        "source_statements": ["perp a c b c"],
        "metadata": {},
    }
    record = {
        "raw_candidate": {
            "construction_dsl": (
                "assume angle3_const c a b 1pi/6; assume lconst a c 6.928"
            ),
            "discovery_debug": {
                "base_direct_certificates": [
                    {
                        "replay_scope": "original_dsl_single_goal",
                        "compute_goal": "lcompute b c",
                        "target_symbol": "LEN__b__c",
                        "teaching_formula": formula,
                        "event": {"event_id": "closure:01:0002:LEN__b__c"},
                    }
                ]
            },
        }
    }

    steps = _base_direct_explicit_teaching_steps(record)

    assert "tan_compute b a c" in steps
    assert steps["lcompute b c"]["dependencies"] == ("tan_compute b a c",)


def test_derived_angle_leaf_is_bound_to_explicit_shape_midpoint_and_angle():
    sample = {
        "raw_candidate": {
            "construction_dsl": (
                "assume shape rhombus a b c d; assume midp e a d; "
                "assume lconst b e sqrt(3); assume angle3_const b c d 1pi/3"
            )
        }
    }

    text = _construction_angle_leaf_reasoning(
        goal="angle3_compute b a e",
        equation="Eq(ANG3__b__a__e, 1/3)",
        sample=sample,
    )

    assert "题设给出∠BCD=π/3" in text
    assert "ABCD是菱形" in text
    assert "E是AD的中点" in text
    assert "∠BAE=∠BAD=∠BCD=π/3" in text
    assert "当前已有相关的角度事实" not in text


def test_midpoint_cosine_lengths_are_rendered_as_one_joint_system():
    sample = {
        "chain": [
            "angle3_compute b a e",
            "cos_compute b a e",
            "lcompute a b",
            "lcompute a e",
        ],
        "raw_candidate": {
            "construction_dsl": (
                "assume shape rhombus a b c d; assume midp e a d; "
                "assume lconst b e sqrt(3); assume angle3_const b c d 1pi/3"
            )
        },
    }

    local = _joint_midpoint_cosine_local_reasoning(sample, "lcompute a b")

    assert local is not None
    assert local["template_key"] == "joint_midpoint_cosine_leader"
    assert local["joint_group"]["co_solved_outputs"] == ["AB", "AE"]
    assert "AE=AB/2" in local["planning"]
    assert "BE²=AB²+AE²−2·AB·AE·cos∠BAE" in local["planning"]
    assert "AB=2" in local["planning"]
    assert "AE=1" in local["planning"]


def test_materialized_base_direct_certificate_expands_intermediate_lengths():
    right_triangle_cos = {
        "formula_id": "right_triangle_cos:test",
        "formula_name": "right_triangle_cos",
        "formula_domain": "cross_domain",
        "equation": "Eq(LEN__a__c, COS__b__a__c*LEN__a__b)",
        "symbols": ["COS__b__a__c", "LEN__a__b", "LEN__a__c"],
        "source_statements": ["perp a c b c"],
        "metadata": {},
    }
    record = {
        "raw_candidate": {
            "construction_dsl": (
                "assume angle3_const c a b 1pi/6; assume lconst a c 6.928; "
                "assume coll o a b"
            ),
            "discovery_debug": {
                "base_direct_certificates": [
                    {
                        "replay_scope": "requires_materialized_inputs",
                        "compute_goal": "lcompute a o",
                        "target_symbol": "LEN__a__o",
                        "event": {
                            "event_id": "closure:01:0013:LEN__a__o",
                            "presentation_evidence": [right_triangle_cos],
                            "semantic_steps": [
                                {
                                    "formula_id": "right_triangle_cos:test",
                                    "formula_name": "right_triangle_cos",
                                    "equation": right_triangle_cos["equation"],
                                    "input_symbols": ["COS__b__a__c", "LEN__a__c"],
                                    "output_symbol": "LEN__a__b",
                                    "source_statements": ["perp a c b c"],
                                },
                                {
                                    "formula_id": "midp_length_halving:test",
                                    "formula_name": "length_affine",
                                    "equation": "Eq(LEN__a__o, LEN__a__b/2)",
                                    "input_symbols": ["LEN__a__b"],
                                    "output_symbol": "LEN__a__o",
                                    "source_statements": ["midp o a b"],
                                    "kind": "relative_transfer",
                                },
                            ],
                        },
                    }
                ]
            },
        }
    }

    steps = _base_direct_explicit_teaching_steps(record)

    assert steps["lcompute a b"]["dependencies"] == (
        "cos_compute b a c",
        "lcompute a c",
    )
    assert steps["lcompute a o"]["dependencies"] == ("lcompute a b",)
    assert steps["lcompute a o"]["source_event_id"] == "closure:01:0013:LEN__a__o"


def test_materialized_joint_system_is_one_explicit_teaching_edge():
    formulas = [
        {
            "formula_id": "global_circle_radius:test",
            "formula_name": "global_circle_radius",
            "formula_domain": "length",
            "equation": "Eq(LEN__a__o, LEN__c__o)",
            "symbols": ["LEN__a__o", "LEN__c__o"],
            "source_statements": ["circle o a b c"],
        },
        {
            "formula_id": "global_coll_between_numeric:test",
            "formula_name": "global_coll_between_numeric",
            "formula_domain": "length",
            "equation": "Eq(LEN__c__d, LEN__c__o + LEN__d__o)",
            "symbols": ["LEN__c__d", "LEN__c__o", "LEN__d__o"],
            "source_statements": ["coll c o d"],
        },
        {
            "formula_id": "pythagorean:test",
            "formula_name": "pythagorean",
            "formula_domain": "length",
            "equation": "Eq(LEN__a__o**2, LEN__a__d**2 + LEN__d__o**2)",
            "symbols": ["LEN__a__o", "LEN__a__d", "LEN__d__o"],
            "source_statements": ["perp a b c d"],
        },
    ]
    record = {
        "raw_candidate": {
            "construction_dsl": (
                "assume circle o a b c; assume coll c o d; "
                "assume perp a b c d; assume lconst c d 4"
            ),
            "discovery_debug": {
                "base_direct_certificates": [
                    {
                        "replay_scope": "requires_materialized_inputs",
                        "compute_goal": "lcompute d o",
                        "target_symbol": "LEN__d__o",
                        "teaching_formula_bundle": formulas,
                        "semantic_dependency_certificate": {
                            "status": "verified",
                            "target_symbol": "LEN__d__o",
                            "premise_symbols": ["LEN__c__d"],
                            "required_computed_symbols": ["LEN__a__d"],
                            "joint_internal_symbols": ["LEN__a__o", "LEN__c__o"],
                            "semantic_symbols": [
                                "LEN__a__d",
                                "LEN__a__o",
                                "LEN__c__d",
                                "LEN__c__o",
                                "LEN__d__o",
                            ],
                        },
                        "event": {
                            "event_id": "closure:01:0020:LEN__d__o",
                            "presentation_evidence": formulas,
                            "semantic_steps": [],
                        },
                    }
                ]
            },
        }
    }

    steps = _base_direct_explicit_teaching_steps(record)

    step = steps["lcompute d o"]
    formula = step["core_formula"]
    assert step["kind"] == "materialized_joint_equation_system"
    assert step["dependencies"] == ("lcompute a d",)
    assert step["source_event_id"] == "closure:01:0020:LEN__d__o"
    assert formula["formula_name"] == "minimal_equation_system"
    assert formula["semantic_required_symbols"] == ["LEN__a__d"]
    assert formula["metadata"]["eliminated_symbols"] == [
        "LEN__a__o",
        "LEN__c__o",
    ]
    assert formula["metadata"]["source_equations"] == [
        item["equation"] for item in formulas
    ]

    rendered = _formula_application_teaching_reasoning(
        details=formula,
        goal="lcompute d o",
        output="线段 do 的长度",
        input_display=["线段 ad 的长度"],
        sample=record,
    )
    assert rendered is not None
    planning, derivation, template_key = rendered
    assert template_key == "minimal_equation_system_teaching"
    assert "AO=CO" in planning
    assert "CD=CO + DO" in planning
    assert "AO²=AD² + DO²" in planning
    assert "联立这些方程并消去中间量AO和CO" in planning
    assert "得到目标方程。" not in planning
    assert derivation == ""


def test_parallel_transversal_similarity_does_not_invent_midpoints():
    details = {
        "formula_id": "global_parallel_transversal_similarity:test",
        "formula_name": "global_parallel_transversal_similarity",
        "formula_domain": "length",
        "equation": "Eq(LEN__a__d*LEN__b__c, LEN__a__b*LEN__d__e)",
        "symbols": ["LEN__a__d", "LEN__b__c", "LEN__a__b", "LEN__d__e"],
        "source_statements": ["coll a b d", "coll a c e", "para b c d e"],
        "metadata": {
            "center": "a",
            "parallel_left": ["b", "c"],
            "parallel_right": ["d", "e"],
        },
    }
    sample = {
        "raw_candidate": {
            "construction_dsl": (
                "assume coll d a b; assume coll e a c; assume para d e b c; "
                "assume lconst a d 2; assume lconst d b 1; assume lconst d e 1.6"
            )
        }
    }

    rendered = _formula_application_teaching_reasoning(
        details=details,
        goal="lcompute b c",
        output="线段 bc 的长度",
        input_display=["线段 ab 的长度", "AD=2", "DE=1.6"],
        sample=sample,
    )

    assert rendered is not None
    planning, derivation, template_key = rendered
    assert template_key == "parallel_transversal_similarity_teaching"
    assert "平行线截线所形成的相似三角形" in planning
    assert "AD·BC=AB·DE" in planning
    assert "相似三角形的比例关系" in derivation
    assert "中点" not in planning + derivation


def test_materialized_single_formula_certificate_restores_bd_before_ad():
    similarity = {
        "formula_id": "global_simtri:test:abd_ace",
        "formula_name": "global_simtri",
        "formula_domain": "length",
        "equation": "Eq(LEN__a__b*LEN__c__e, LEN__a__c*LEN__b__d)",
        "symbols": ["LEN__a__b", "LEN__a__c", "LEN__b__d", "LEN__c__e"],
        "source_statements": ["simtri a b d a c e"],
        "metadata": {"variant": 1},
    }
    pythagorean = {
        "formula_id": "pythagorean:test:abd",
        "formula_name": "pythagorean",
        "formula_domain": "length",
        "equation": "Eq(LEN__a__d**2, LEN__a__b**2 + LEN__b__d**2)",
        "symbols": ["LEN__a__b", "LEN__a__d", "LEN__b__d"],
        "source_statements": ["coll a b c", "perp b c b d"],
        "metadata": {},
    }

    def certificate(goal, target, required, formula, event_id):
        return {
            "compute_goal": goal,
            "target_symbol": target,
            "replay_scope": "requires_materialized_inputs",
            "semantic_dependency_certificate": {
                "status": "verified",
                "joint_internal_symbols": [],
                "required_computed_symbols": required,
            },
            "teaching_formula_bundle": [formula],
            "event": {"event_id": event_id, "semantic_steps": []},
        }

    bd_certificate = certificate(
        "lcompute b d",
        "LEN__b__d",
        ["LEN__a__b"],
        similarity,
        "closure:01:0002:LEN__b__d",
    )
    ad_certificate = certificate(
        "lcompute a d",
        "LEN__a__d",
        ["LEN__a__b", "LEN__b__d"],
        pythagorean,
        "closure:01:0005:LEN__a__d",
    )
    minimal_system = {
        "formula_name": "minimal_equation_system",
        "metadata": {
            "equation_kind": "minimal_equation_system",
            "leaf_subgoals": ["lcompute a b"],
        },
    }
    record = {
        "a_goal": "lcompute a d",
        "raw_candidate": {
            "discovery_debug": {
                "core_formula": minimal_system,
                "base_direct_certificates": [bd_certificate, ad_certificate],
            }
        },
    }

    steps = _base_direct_explicit_teaching_steps(record)
    assert steps["lcompute b d"]["dependencies"] == ("lcompute a b",)
    assert steps["lcompute b d"]["core_formula"]["formula_name"] == "global_simtri"
    assert steps["lcompute a d"]["dependencies"] == (
        "lcompute a b",
        "lcompute b d",
    )
    assert steps["lcompute a d"]["core_formula"]["formula_name"] == "pythagorean"

    semantic = _final_semantic_teaching_certificate(record)
    assert semantic is not None
    dependencies, formula = semantic
    assert dependencies == ("lcompute a b", "lcompute b d")
    assert formula is not None and formula["formula_name"] == "pythagorean"


def test_minimal_system_residual_with_leading_negative_is_rearranged():
    assert _minimal_system_source_equation_display(
        "-LEN__a__b**2 + LEN__a__d**2 - LEN__b__d**2"
    ) == "AD²=AB²+BD²"
