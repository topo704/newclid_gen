import newclid
import json
import os
from pathlib import Path
from typing import Any, Dict


def default_configs_path() -> Path:
    return Path(newclid.__file__).parent.joinpath("default_configs")


def default_defs_path() -> Path:
    return default_configs_path().joinpath("defs.txt")


def default_rules_path() -> Path:
    return default_configs_path().joinpath("rules.txt")


def default_solver_config_path() -> Path:
    return default_configs_path().joinpath("solver_config.json")


def _sync_algebraic_global_config(config: Dict[str, Any]) -> None:
    try:
        from newclid.algebraic_reasoning import algebraic_manipulator

        algebraic_manipulator.config.update(config)
    except Exception:
        pass


def load_solver_config(config_path: Path = None, **overrides) -> Dict[str, Any]:
    """
    Load solver configuration from JSON file with optional overrides.

    Args:
        config_path: Path to config file. If None, uses default.
        **overrides: Temporary parameter overrides (e.g., using_log=True)

    Returns:
        Dict with all bool configuration values
    """
    if config_path is None:
        config_path = default_solver_config_path()

    with open(config_path, 'r') as f:
        config = json.load(f)

    env_enable_numeric = os.getenv("GENESISGEO_ENABLE_NUMERIC_SOLVER")
    env_numeric_debug = os.getenv("GENESISGEO_NUMERIC_DEBUG")
    env_numeric_hops = os.getenv("GENESISGEO_NUMERIC_MAX_NEIGHBOR_HOPS")
    env_numeric_use_sympy = os.getenv("GENESISGEO_NUMERIC_USE_SYMPY")
    env_numeric_writeback = os.getenv("GENESISGEO_NUMERIC_WRITEBACK")
    env_numeric_allow_non_strict_writeback = os.getenv(
        "GENESISGEO_NUMERIC_ALLOW_NON_STRICT_WRITEBACK"
    )
    env_numeric_symbolic_feedback = os.getenv("GENESISGEO_NUMERIC_SYMBOLIC_FEEDBACK")
    env_algebraic_message_passing = os.getenv("GENESISGEO_ALGEBRAIC_MESSAGE_PASSING")
    env_algebraic_max_rounds = os.getenv("GENESISGEO_ALGEBRAIC_MAX_ROUNDS")
    env_algebraic_keep_residuals = os.getenv("GENESISGEO_ALGEBRAIC_KEEP_RESIDUALS")
    env_algebraic_small_residual_max_vars = os.getenv("GENESISGEO_ALGEBRAIC_SMALL_RESIDUAL_MAX_VARS")
    env_algebraic_stage1_fallback = os.getenv("GENESISGEO_ALGEBRAIC_STAGE1_FALLBACK_LEGACY_SOLVE")
    env_equation_fingerprint_dedup = os.getenv("GENESISGEO_EQUATION_FINGERPRINT_DEDUP")
    env_emit_angle3_semantic_affine = os.getenv("GENESISGEO_EMIT_ANGLE3_SEMANTIC_AFFINE")
    env_use_visual_segments = os.getenv("GENESISGEO_USE_VISUAL_SEGMENTS")
    env_angle_closure_numeric_topology = os.getenv(
        "GENESISGEO_ANGLE_CLOSURE_NUMERIC_TOPOLOGY"
    )
    env_angle_closure_numeric_local_split = os.getenv(
        "GENESISGEO_ANGLE_CLOSURE_NUMERIC_LOCAL_SPLIT"
    )
    env_angle_bridge_numeric_topology = os.getenv(
        "GENESISGEO_ANGLE_BRIDGE_NUMERIC_TOPOLOGY"
    )
    env_angle_bridge_numeric_split = os.getenv(
        "GENESISGEO_ANGLE_BRIDGE_NUMERIC_SPLIT"
    )
    env_angle_closure_numeric_angle_bridge = os.getenv(
        "GENESISGEO_ANGLE_CLOSURE_NUMERIC_ANGLE_BRIDGE"
    )
    env_angle_bridge_numeric_angle_bridge = os.getenv(
        "GENESISGEO_ANGLE_BRIDGE_NUMERIC_ANGLE_BRIDGE"
    )

    if env_enable_numeric is not None:
        config["enable_numeric_solver"] = env_enable_numeric == "1"
    if env_numeric_debug is not None:
        config["numeric_debug"] = env_numeric_debug == "1"
    if env_numeric_hops is not None:
        try:
            config["numeric_max_neighbor_hops"] = int(env_numeric_hops)
        except ValueError:
            pass
    if env_numeric_use_sympy is not None:
        config["numeric_use_sympy"] = env_numeric_use_sympy == "1"
    if env_numeric_writeback is not None:
        config["numeric_writeback"] = env_numeric_writeback == "1"
    if env_numeric_allow_non_strict_writeback is not None:
        config["numeric_allow_non_strict_writeback"] = (
            env_numeric_allow_non_strict_writeback == "1"
        )
    if env_numeric_symbolic_feedback is not None:
        config["numeric_symbolic_feedback"] = env_numeric_symbolic_feedback == "1"
    if env_algebraic_message_passing is not None:
        config["algebraic_message_passing"] = env_algebraic_message_passing == "1"
    if env_algebraic_max_rounds is not None:
        try:
            config["algebraic_max_rounds"] = int(env_algebraic_max_rounds)
        except ValueError:
            pass
    if env_algebraic_keep_residuals is not None:
        config["algebraic_keep_residuals"] = env_algebraic_keep_residuals == "1"
    if env_algebraic_small_residual_max_vars is not None:
        try:
            config["algebraic_small_residual_max_vars"] = int(
                env_algebraic_small_residual_max_vars
            )
        except ValueError:
            pass
    if env_algebraic_stage1_fallback is not None:
        config["algebraic_stage1_fallback_legacy_solve"] = (
            env_algebraic_stage1_fallback == "1"
        )
    if env_equation_fingerprint_dedup is not None:
        config["equation_fingerprint_dedup"] = env_equation_fingerprint_dedup == "1"
    if env_emit_angle3_semantic_affine is not None:
        config["emit_angle3_semantic_affine"] = env_emit_angle3_semantic_affine == "1"
    if env_use_visual_segments is not None:
        config["use_visual_segments"] = env_use_visual_segments == "1"
    if env_angle_closure_numeric_topology is not None:
        config["angle_closure_allow_numeric_topology"] = (
            env_angle_closure_numeric_topology == "1"
        )
    if env_angle_closure_numeric_local_split is not None:
        config["angle_closure_allow_numeric_local_split"] = (
            env_angle_closure_numeric_local_split == "1"
        )
    if env_angle_bridge_numeric_topology is not None:
        config["angle_bridge_allow_numeric_topology"] = (
            env_angle_bridge_numeric_topology == "1"
        )
    if env_angle_bridge_numeric_split is not None:
        config["angle_bridge_allow_numeric_split"] = (
            env_angle_bridge_numeric_split == "1"
        )
    if env_angle_closure_numeric_angle_bridge is not None:
        config["angle_closure_allow_numeric_angle_bridge"] = (
            env_angle_closure_numeric_angle_bridge == "1"
        )
    if env_angle_bridge_numeric_angle_bridge is not None:
        config["angle_bridge_allow_numeric_angle_bridge"] = (
            env_angle_bridge_numeric_angle_bridge == "1"
        )

    config.setdefault("enable_numeric_solver", False)
    config.setdefault("numeric_debug", False)
    config.setdefault("numeric_max_neighbor_hops", 2)
    config.setdefault("numeric_use_sympy", True)
    config.setdefault("numeric_writeback", False)
    config.setdefault("numeric_allow_non_strict_writeback", False)
    config.setdefault("numeric_symbolic_feedback", False)
    config.setdefault("use_angle_closure", True)
    config.setdefault("llm_include_premises", False)
    config.setdefault("algebraic_message_passing", True)
    config.setdefault("algebraic_max_rounds", 5)
    config.setdefault("algebraic_keep_residuals", True)
    config.setdefault("algebraic_small_residual_max_vars", 2)
    config.setdefault("algebraic_stage1_fallback_legacy_solve", True)
    config.setdefault("length_closure_message_passing", True)
    config.setdefault("length_closure_residual_solve", True)
    config.setdefault("length_closure_residual_global_solve", False)
    config.setdefault("length_closure_residual_relative_substitution", True)
    config.setdefault("length_closure_residual_relative_max_vars", 3)
    config.setdefault("length_closure_residual_relative_max_queries", 24)
    config.setdefault("length_closure_residual_affine_elimination", True)
    config.setdefault("length_closure_residual_affine_elimination_max_symbols", 8)
    config.setdefault("length_closure_residual_affine_elimination_max_queries", 24)
    config.setdefault("rcompute_unit_length_closure", True)
    config.setdefault("lcompute_legacy_fallback", False)
    config.setdefault("equation_fingerprint_dedup", True)
    config.setdefault("angle_local_split_rounds", 1)
    config.setdefault("emit_angle3_semantic_affine", False)
    config.setdefault("use_visual_segments", True)
    config.setdefault("angle_closure_allow_numeric_topology", True)
    config.setdefault("angle_closure_allow_numeric_local_split", True)
    config.setdefault("angle_closure_allow_numeric_angle_bridge", False)
    config.setdefault("angle_bridge_allow_numeric_topology", True)
    config.setdefault("angle_bridge_allow_numeric_split", False)
    config.setdefault("angle_bridge_allow_numeric_angle_bridge", False)
    config.setdefault("compute_symbolic_retry", True)
    config.setdefault("compute_symbolic_retry_lcompute", True)
    config.setdefault("compute_symbolic_retry_scompute", True)
    config.setdefault("compute_symbolic_retry_require_goal_blocker", True)
    config.setdefault("compute_symbolic_retry_after_coordinate_only", False)
    config.setdefault("compute_symbolic_retry_timeout", 30)

    # Apply overrides
    config.update(overrides)

    _sync_algebraic_global_config(config)

    return config
