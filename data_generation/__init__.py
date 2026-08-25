"""Utilities for building Gen-Newclid solver-failure training data.

Exports are loaded lazily so lightweight schema and replay tools do not import
the complete solver stack just by entering the ``data_generation`` package.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS: dict[str, tuple[str, str]] = {
    "CandidateProbeResult": ("candidate_probe", "CandidateProbeResult"),
    "CandidateStatus": ("candidate_probe", "CandidateStatus"),
    "CandidateWorkspace": ("candidate_probe", "CandidateWorkspace"),
    "enumerate_angle3_eq_candidates": ("candidate_probe", "enumerate_angle3_eq_candidates"),
    "enumerate_cong_candidates": ("candidate_probe", "enumerate_cong_candidates"),
    "enumerate_generation_candidates": ("candidate_probe", "enumerate_generation_candidates"),
    "enumerate_perp_candidates": ("candidate_probe", "enumerate_perp_candidates"),
    "probe_angle_candidate": ("candidate_probe", "probe_angle_candidate"),
    "probe_candidate": ("candidate_probe", "probe_candidate"),
    "probe_cong_candidate": ("candidate_probe", "probe_cong_candidate"),
    "DEFAULT_OUTPUT_ROOT": ("cong_pipeline", "DEFAULT_OUTPUT_ROOT"),
    "CongPipelineResult": ("cong_pipeline", "CongPipelineResult"),
    "run_cong_candidate_pipeline": ("cong_pipeline", "run_cong_candidate_pipeline"),
    "CongGenerationResult": ("cong_rounds", "CongGenerationResult"),
    "run_cong_generation_rounds": ("cong_rounds", "run_cong_generation_rounds"),
    "DEFAULT_COMPUTE_DISCOVERY_ROOT": ("compute_pipeline", "DEFAULT_COMPUTE_DISCOVERY_ROOT"),
    "DEFAULT_COMPUTE_OUTPUT_ROOT": ("compute_pipeline", "DEFAULT_COMPUTE_OUTPUT_ROOT"),
    "load_compute_candidates": ("compute_pipeline", "load_compute_candidates"),
    "run_compute_candidate_pipeline": ("compute_pipeline", "run_compute_candidate_pipeline"),
    "run_compute_discovery_pipeline": ("compute_pipeline", "run_compute_discovery_pipeline"),
    "discover_compute_from_proof_state": (
        "compute_pipeline",
        "discover_compute_from_proof_state",
    ),
    "DEFAULT_BASE_ROOT": ("compute_replay", "DEFAULT_BASE_ROOT"),
    "DEFAULT_BASE_SCRIPT": ("compute_replay", "DEFAULT_BASE_SCRIPT"),
    "DEFAULT_COMPAT_LAUNCHER": ("compute_replay", "DEFAULT_COMPAT_LAUNCHER"),
    "DEFAULT_TEST_ROOT": ("compute_replay", "DEFAULT_TEST_ROOT"),
    "run_base_interactive_sequence": ("compute_replay", "run_base_interactive_sequence"),
    "validate_compute_candidate": ("compute_replay", "validate_compute_candidate"),
    "BaseReplayResult": ("compute_types", "BaseReplayResult"),
    "ComputeCandidate": ("compute_types", "ComputeCandidate"),
    "ComputeGenerationResult": ("compute_types", "ComputeGenerationResult"),
    "ComputeGoalSpec": ("compute_types", "ComputeGoalSpec"),
    "ComputeReplayResult": ("compute_types", "ComputeReplayResult"),
    "ConstantEvent": ("compute_types", "ConstantEvent"),
    "FormulaInstance": ("compute_types", "FormulaInstance"),
    "FormulaPool": ("compute_types", "FormulaPool"),
    "KnownConstant": ("compute_types", "KnownConstant"),
    "RelativeFact": ("compute_types", "RelativeFact"),
    "ReplayRound": ("compute_types", "ReplayRound"),
    "VisibleTriangle": ("compute_types", "VisibleTriangle"),
    "split_problem_dsl": ("compute_types", "split_problem_dsl"),
    "ProofStateFingerprint": ("state_fingerprint", "ProofStateFingerprint"),
    "proof_state_fingerprint": ("state_fingerprint", "proof_state_fingerprint"),
    "DEFAULT_HYBRID_OUTPUT_ROOT": ("hybrid_pipeline", "DEFAULT_HYBRID_OUTPUT_ROOT"),
    "run_hybrid_generation": ("hybrid_pipeline", "run_hybrid_generation"),
    "FormulaDelta": ("hybrid_types", "FormulaDelta"),
    "FormulaSnapshot": ("hybrid_types", "FormulaSnapshot"),
    "HybridGenerationResult": ("hybrid_types", "HybridGenerationResult"),
    "HybridStateNode": ("hybrid_types", "HybridStateNode"),
    "ProveTransition": ("hybrid_types", "ProveTransition"),
    "VisualHints": ("visual_hints", "VisualHints"),
    "VisualHintsValidation": ("visual_hints", "VisualHintsValidation"),
    "load_visible_segments": ("visual_hints", "load_visible_segments"),
    "load_visual_hints": ("visual_hints", "load_visual_hints"),
    "validate_visual_hints": ("visual_hints", "validate_visual_hints"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(import_module(f"{__name__}.{module_name}"), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
