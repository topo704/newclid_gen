"""Serializable state-tree types for mixed prove/compute generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FormulaSnapshot:
    length_formula_ids: tuple[str, ...]
    angle3_formula_ids: tuple[str, ...]
    cross_formula_ids: tuple[str, ...]
    relative_fact_ids: tuple[str, ...]

    @property
    def all_formula_ids(self) -> frozenset[str]:
        return frozenset(
            (
                *self.length_formula_ids,
                *self.angle3_formula_ids,
                *self.cross_formula_ids,
                *self.relative_fact_ids,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["formula_count"] = len(self.all_formula_ids)
        return payload


@dataclass(frozen=True)
class FormulaDelta:
    added_formula_ids: tuple[str, ...]
    removed_formula_ids: tuple[str, ...]
    added_counts_by_domain: dict[str, int]

    @property
    def empty(self) -> bool:
        return not self.added_formula_ids

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["empty"] = self.empty
        return payload


@dataclass(frozen=True)
class ProveTransition:
    parent_id: str
    child_id: str
    action_tokens: tuple[str, ...]
    action_goal: str
    b_set_tokens: tuple[tuple[str, ...], ...]
    derived_a_statement: str | None
    source_b: tuple[str, ...]
    chain_display: str
    committed: tuple[dict[str, Any], ...]
    derived_a: tuple[dict[str, Any], ...]
    child_proof_fingerprint: str
    merged_into_node_id: str | None = None
    teaching_proof_trace: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HybridStateNode:
    node_id: str
    parent_id: str | None
    depth: int
    prove_action_log: tuple[Any, ...]
    proof_fingerprint: str
    state_semantics: str
    initial_ddar_timed_out: bool
    ddar_timeout_count: int
    incoming_transition: ProveTransition | None
    formula_snapshot: FormulaSnapshot
    formula_delta: FormulaDelta
    inherited_compute_candidate_keys: tuple[str, ...]
    new_compute_candidate_keys: tuple[str, ...]
    prove_candidate_count: int
    proved_action_count: int
    compute_candidate_count_all: int
    compute_candidate_count_new: int
    compute_skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["incoming_transition"] = (
            self.incoming_transition.to_dict() if self.incoming_transition else None
        )
        payload["formula_snapshot"] = self.formula_snapshot.to_dict()
        payload["formula_delta"] = self.formula_delta.to_dict()
        return payload


@dataclass(frozen=True)
class HybridGenerationResult:
    run_dir: Path
    node_count: int
    transition_count: int
    prove_sample_count: int
    compute_candidate_count_all: int
    compute_candidate_count_new: int
    suppressed_compute_candidate_count: int
    compute_replay_accepted_count: int
    compute_replay_rejected_count: int
    compute_replay_error_count: int
    stop_reason: str
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["run_dir"] = str(self.run_dir)
        return payload
