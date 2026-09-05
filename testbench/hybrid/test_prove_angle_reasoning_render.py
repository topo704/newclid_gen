from __future__ import annotations

from newclid.data_generation.reasoning_graph import (
    _prove_angle_subgoal_text,
    _prove_trace_equation_display,
)


def test_prove_angle_equations_restore_implicit_pi_units() -> None:
    assert (
        _prove_trace_equation_display(
            "Eq(ANG3__a__o__c + ANG3__b__o__c, 1)"
        )
        == "∠AOC + ∠BOC=π"
    )
    assert (
        _prove_trace_equation_display("Eq(ANG3__a__b__d, 1/6)")
        == "∠ABD=π/6"
    )
    assert (
        _prove_trace_equation_display(
            "Eq(2*ANG3__a__b__c - ANG3__a__o__c, 0)"
        )
        == "2·∠ABC - ∠AOC=0"
    )
    assert (
        _prove_trace_equation_display(
            "Eq(2*ANG3__b__c__d + ANG3__b__o__d - 2, 0)"
        )
        == "2·∠BCD + ∠BOD - 2π=0"
    )


def test_prove_angle_reasoning_hides_synthetic_same_ray_label() -> None:
    synthetic = "angle alias via same ray"
    step = {
        "support_dependencies": [
            "angle3_const a b d 1pi/6",
            "same_ray a b o",
        ],
        "support_equations": [
            "Eq(ANG3__a__b__d, 1/6)",
            synthetic,
        ],
        "support_equation_metadata": [
            {
                "equation": "Eq(ANG3__a__b__d, 1/6)",
                "rule_name": "angle3_const",
            },
            {
                "equation": synthetic,
                "equation_key": (
                    "angle_closure::synthetic::same_ray_alias::"
                    "angle alias via same ray"
                ),
                "rule_name": "angle_closure::same_ray_alias",
            },
        ],
    }

    text = _prove_angle_subgoal_text("angle3_eq b c o c o d", step)

    assert "∠ABD=π/6" in text
    assert "射线AB与射线OB方向相同" in text
    assert synthetic not in text
