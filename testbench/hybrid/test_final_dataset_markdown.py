from newclid.data_generation.evidence_catalog import EvidenceCatalog
from newclid.data_generation.hybrid_pipeline import (
    FINAL_EVIDENCE_CATALOG_NAME,
    _format_compute_answer_value,
    _write_final_dataset_markdown,
)
from newclid.data_generation.reasoning_graph import build_teaching_reasoning_text


def test_final_dataset_markdown_includes_answer_difficulty_and_sft_status(tmp_path):
    catalog = EvidenceCatalog(path=tmp_path / FINAL_EVIDENCE_CATALOG_NAME)
    target_event = catalog.reference(
        "event",
        {
            "event_id": "closure:01:0030:LEN__a__c",
            "constant": {
                "compute_goal": "lcompute a c",
                "symbol": "LEN__a__c",
                "value": "4*sqrt(2)",
            },
        },
    )
    catalog.write()
    sample = {
        "type": "compute",
        "a_goal": "lcompute a c",
        "b_goals": ["lcompute a d", "lcompute c d"],
        "route": "local_compute",
        "difficulty_depth": 3,
        "difficulty_metric": "teaching_chain_nodes_minus_discounted_transitions_v1",
        "sft_eligible": True,
        "raw_candidate": {"discovery_debug": {"target_event": target_event}},
        "reasoning_text": "第 1 个目标：\n示例推理。",
    }

    output = tmp_path / "final_dataset.md"
    _write_final_dataset_markdown(output, [sample])
    markdown = output.read_text(encoding="utf-8")

    assert "标准答案" in markdown
    assert "AC = 4√2" in markdown
    assert "难度系数" in markdown
    assert "`3 (teaching_chain_nodes_minus_discounted_transitions_v1)`" in markdown
    assert "SFT 接收" in markdown
    assert "是" in markdown


def test_angle_standard_answer_uses_pi_units(tmp_path):
    catalog = EvidenceCatalog(path=tmp_path / FINAL_EVIDENCE_CATALOG_NAME)
    target_event = catalog.reference(
        "event",
        {
            "event_id": "closure:01:0030:ANG__a__b__c",
            "constant": {
                "compute_goal": "angle3_compute a b c",
                "symbol": "ANG__a__b__c",
                "value": "1/2",
            },
        },
    )
    catalog.write()
    sample = {
        "type": "compute",
        "a_goal": "angle3_compute a b c",
        "difficulty_depth": 1,
        "sft_eligible": True,
        "raw_candidate": {"discovery_debug": {"target_event": target_event}},
    }

    output = tmp_path / "final_dataset.md"
    _write_final_dataset_markdown(output, [sample])
    markdown = output.read_text(encoding="utf-8")

    assert "∠ABC = π/2" in markdown


def test_angle_answer_value_formats_common_pi_multiples():
    goal = "angle3_compute a b c"

    assert _format_compute_answer_value("1", goal=goal) == "π"
    assert _format_compute_answer_value("1/3", goal=goal) == "π/3"
    assert _format_compute_answer_value("-1/2", goal=goal) == "-π/2"
    assert _format_compute_answer_value("0", goal=goal) == "0"


def test_reasoning_numbers_each_teaching_subgoal_as_a_target():
    sample = {
        "a_goal": "lcompute a c",
        "raw_candidate": {"construction_dsl": "assume lconst a b 4"},
        "reasoning_graph": {"nodes": [], "hyperedges": []},
        "teaching_reasoning_graph": {
            "nodes": [
                {"goal": "lcompute a d"},
                {"goal": "lcompute c d"},
                {"goal": "lcompute a c"},
            ],
            "teaching_order": ["lcompute a d", "lcompute c d", "lcompute a c"],
            "branch_blocks": [["lcompute a d"], ["lcompute c d"], ["lcompute a c"]],
            "hyperedges": [
                {
                    "output": "lcompute a d",
                    "inputs": [],
                    "core_formula": {"formula_name": "length_affine"},
                    "local_reasoning": {
                        "planning": "由题设可得AD=AB。",
                        "derivation": "因此可确定AD。",
                        "evidence": {"source": "test"},
                    },
                },
                {
                    "output": "lcompute c d",
                    "inputs": ["lcompute a d"],
                    "core_formula": {"formula_name": "length_affine"},
                    "local_reasoning": {
                        "planning": "由正方形边长关系可得CD=AD。",
                        "derivation": "因此可确定CD。",
                        "evidence": {"source": "test"},
                    },
                },
                {
                    "output": "lcompute a c",
                    "inputs": ["lcompute a d", "lcompute c d"],
                    "core_formula": {"formula_name": "pythagorean"},
                    "local_reasoning": {
                        "planning": "由勾股定理可建立AC²=AD²+CD²。",
                        "derivation": "因此可确定AC。",
                        "evidence": {"source": "test"},
                    },
                },
            ],
        },
    }

    reasoning = build_teaching_reasoning_text(sample, raw_graph=sample["reasoning_graph"])

    assert "第 1 个目标：" in reasoning
    assert "第 2 个目标：" in reasoning
    assert "第 3 个目标：" in reasoning
    assert "推理分支" not in reasoning
