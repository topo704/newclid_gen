"""Serializable types shared by compute discovery and base replay validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence


ComputeDomain = Literal[
    "length",
    "ratio",
    "angle3",
    "trig",
    "area",
    "perimeter",
    "radius",
    "arc",
]
ComputeRoute = Literal[
    "length_to_trig",
    "angle_to_length",
    "length_angle_to_area",
    "metric_bridge",
    "local_compute",
    "manual",
]
ConstantSource = Literal["premise", "ddar", "query", "private", "discovery"]


def _expr_text(value: Any) -> str:
    return getattr(value, "name", None) or str(value)


def serialize_dependency_proof(
    statement: Any,
    *,
    max_depth: int = 8,
    seen: set[str] | None = None,
) -> dict[str, Any]:
    """Serialize the DDAR certificate attached to ``statement``.

    Algebraic formula pools keep only the equation and a one-hop list of
    source statements.  That is sufficient for solving, but it loses the
    distinction between a DSL premise and a conclusion produced by DDAR.
    Statements retain their originating dependency graph, so we can preserve
    a bounded proof tree here without importing any solver implementation.
    The result is JSON-compatible and is used as presentation/audit evidence;
    it never changes the numerical closure.
    """

    def text_of(item: Any) -> str:
        try:
            value = item.to_str() if hasattr(item, "to_str") else str(item)
        except Exception:
            value = str(item)
        return " ".join(str(value).strip().split())

    text = text_of(statement)
    key = text or repr(statement)
    visited = set(seen or ())
    predicate = getattr(getattr(statement, "predicate", None), "NAME", "")
    if not predicate and text:
        predicate = text.split(None, 1)[0]

    graph = getattr(statement, "dep_graph", None)
    dependency = None
    if graph is not None:
        try:
            dependency = getattr(graph, "hyper_graph", {}).get(statement)
        except (TypeError, AttributeError):
            dependency = None

    reason = str(getattr(dependency, "reason", "") or "") if dependency else ""
    premise = reason.strip().casefold() in {"premise", "assumption", "given"}
    result: dict[str, Any] = {
        "statement": text,
        "predicate": str(predicate or ""),
        "source_kind": "premise" if premise or dependency is None else "ddar_derived",
        "reason": reason,
        "premises": [],
        "complete": True,
    }
    if dependency is None:
        # A statement with no hyper-edge is either an explicit premise from a
        # lightweight graph snapshot or an unavailable legacy record.  The
        # distinction is retained in ``source_kind``; callers can decide how
        # conservative to be when rendering it.
        return result
    if key in visited:
        result["complete"] = False
        result["cycle"] = True
        return result
    if max_depth <= 0:
        result["complete"] = False
        result["truncated"] = True
        return result
    visited.add(key)
    children = []
    for child in getattr(dependency, "why", ()) or ():
        children.append(
            serialize_dependency_proof(
                child,
                max_depth=max_depth - 1,
                seen=visited,
            )
        )
    result["premises"] = children
    return result


@dataclass(frozen=True)
class KnownConstant:
    symbol: Any
    value: Any
    domain: ComputeDomain
    source: ConstantSource
    statement: str | None = None
    compute_goal: str | None = None
    provenance_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": _expr_text(self.symbol),
            "value": str(self.value),
            "domain": self.domain,
            "source": self.source,
            "statement": self.statement,
            "compute_goal": self.compute_goal,
            "provenance_ids": list(self.provenance_ids),
        }


@dataclass(frozen=True)
class RelativeFact:
    lhs: Any
    rhs: Any
    domain: ComputeDomain
    source_equation: str
    support_statements: tuple[str, ...] = ()
    provenance_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "lhs": _expr_text(self.lhs),
            "rhs": str(self.rhs),
            "domain": self.domain,
            "source_equation": self.source_equation,
            "support_statements": list(self.support_statements),
            "provenance_ids": list(self.provenance_ids),
        }


def relative_fact_id(fact: RelativeFact) -> str:
    payload = {
        "domain": fact.domain,
        "lhs": _expr_text(fact.lhs),
        "rhs": str(fact.rhs),
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return f"relative_fact:{digest}"


@dataclass(frozen=True)
class ConstantEvent:
    event_id: str
    constant: KnownConstant
    branch: str
    round_index: int
    witness_formula_id: str | None = None
    support_event_ids: tuple[str, ...] = ()
    support_formula_ids: tuple[str, ...] = ()
    # These fields describe the discovery sandbox at the instant this value was
    # obtained.  They deliberately do not imply that the value was written back
    # to the base solver's shared constant table.
    known_names_before: tuple[str, ...] = ()
    effective_input_symbols: tuple[str, ...] = ()
    # ``effective_input_symbols`` records every symbol substituted by the
    # numeric closure.  The teaching planner needs the same information under
    # an explicit name: these are values which have to be materialized before
    # replaying this compute step.  Structural proof facts (DDAR, ray aliases,
    # congruence, etc.) deliberately live in ``structural_proof_bundle`` and
    # are not expanded into compute-chain nodes.
    materialization_input_symbols: tuple[str, ...] = ()
    # ``teaching_input_symbols`` is the pedagogical dependency boundary.  It
    # may be wider than the symbols substituted by the final residual: an
    # affine solver can eliminate an intermediate quantity numerically while
    # the replayable proof still needs that quantity to be materialized by a
    # preceding B action.
    teaching_input_symbols: tuple[str, ...] = ()
    structural_proof_bundle: dict[str, Any] = field(default_factory=dict)
    # When a numeric affine closure is the execution mechanism, this preserves
    # the geometrically meaningful formula instances that supplied its minimal
    # support.  It is deliberately separate from ``witness_formula_id``: the
    # latter remains an exact replay/debug operator.
    presentation_evidence: tuple[dict[str, Any], ...] = ()
    # Preserve the geometric formula when a nonlinear metric relation is
    # linearised before it reaches the affine closure.  The language layer
    # must not mistake a solved residual such as ``AC - 5 = 0`` for the
    # original geometric reasoning.
    linearization_trace: tuple[dict[str, Any], ...] = ()
    # A numeric substitution may expose a different execution target from the
    # formula's semantic output.  For example, a Pythagorean relation may
    # first determine ``BE`` and then use ``BE = DE`` to materialize ``DE``.
    # Keep that ordered semantic certificate so pedagogical planning never
    # reverses the dependency merely because the numeric elimination did.
    semantic_steps: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "constant": self.constant.to_dict(),
            "branch": self.branch,
            "round_index": self.round_index,
            "witness_formula_id": self.witness_formula_id,
            "support_event_ids": list(self.support_event_ids),
            "support_formula_ids": list(self.support_formula_ids),
            "known_names_before": list(self.known_names_before),
            "effective_input_symbols": list(self.effective_input_symbols),
            "materialization_input_symbols": list(self.materialization_input_symbols),
            "teaching_input_symbols": list(self.teaching_input_symbols),
            "structural_proof_bundle": self.structural_proof_bundle,
            "presentation_evidence": list(self.presentation_evidence),
            "linearization_trace": list(self.linearization_trace),
            "semantic_steps": list(self.semantic_steps),
        }


@dataclass(frozen=True)
class FormulaInstance:
    formula_id: str
    formula_name: str
    equation: Any
    formula_domain: str
    symbols: tuple[Any, ...]
    structural_dependencies: tuple[str, ...] = ()
    source_statements: tuple[str, ...] = ()
    allowed_output_domains: tuple[ComputeDomain, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula_id": self.formula_id,
            "formula_name": self.formula_name,
            "equation": str(self.equation),
            "formula_domain": self.formula_domain,
            "symbols": [_expr_text(symbol) for symbol in self.symbols],
            "structural_dependencies": list(self.structural_dependencies),
            "source_statements": list(self.source_statements),
            "allowed_output_domains": list(self.allowed_output_domains),
            "metadata": self.metadata,
        }


@dataclass
class FormulaPool:
    instances: dict[str, FormulaInstance] = field(default_factory=dict)
    formula_ids_by_symbol: dict[Any, set[str]] = field(default_factory=dict)

    def add(self, instance: FormulaInstance) -> bool:
        if instance.formula_id in self.instances:
            return False
        self.instances[instance.formula_id] = instance
        for symbol in instance.symbols:
            self.formula_ids_by_symbol.setdefault(symbol, set()).add(instance.formula_id)
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula_count": len(self.instances),
            "instances": [
                self.instances[key].to_dict() for key in sorted(self.instances)
            ],
            "formula_ids_by_symbol": {
                _expr_text(symbol): sorted(formula_ids)
                for symbol, formula_ids in sorted(
                    self.formula_ids_by_symbol.items(),
                    key=lambda item: _expr_text(item[0]),
                )
            },
        }


def hydrate_formula_pool_provenance(pool: FormulaPool, dep_graph: Any) -> None:
    """Attach DDAR ancestry to formulas whose sources are statements.

    Formula builders intentionally keep a compact string representation for
    ``source_statements``.  This helper resolves those strings against the
    live dependency graph and stores a bounded proof bundle in metadata.  It
    is shared by length and cross-domain pools so every DDAR-derived formula
    follows the same provenance contract.
    """

    try:
        statements = tuple(dep_graph.hyper_graph)
    except Exception:
        return
    by_text: dict[str, Any] = {}
    for statement in statements:
        try:
            text = statement.to_str() if hasattr(statement, "to_str") else str(statement)
        except Exception:
            text = str(statement)
        text = " ".join(str(text).strip().split())
        if text:
            by_text.setdefault(text, statement)
    if not by_text:
        return
    for instance in pool.instances.values():
        roots = [
            serialize_dependency_proof(by_text[normalized])
            for value in instance.source_statements
            for normalized in (" ".join(str(value).strip().split()),)
            if normalized in by_text
        ]
        if not roots:
            continue
        metadata = dict(instance.metadata or {})
        existing = metadata.get("ddar_proof_bundle")
        if isinstance(existing, Mapping) and existing.get("roots"):
            continue
        complete = all(bool(root.get("complete", True)) for root in roots)
        source_kind = (
            "premise"
            if all(str(root.get("source_kind") or "") == "premise" for root in roots)
            else "ddar_derived"
        )
        metadata["ddar_proof_bundle"] = {
            "roots": roots,
            "complete": complete,
            "source_kind": source_kind,
        }
        metadata.setdefault("semantic_origin", instance.formula_name)
        metadata.setdefault("provenance_kind", source_kind)
        instance.metadata.clear()
        instance.metadata.update(metadata)


@dataclass(frozen=True)
class VisibleTriangle:
    names: tuple[str, str, str]
    visible_edges: tuple[tuple[str, str], ...]
    ncoll_statement: str
    source_statements: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_GOAL_DOMAINS: dict[str, ComputeDomain] = {
    "lcompute": "length",
    "rcompute": "ratio",
    "acompute": "angle3",
    "angle3_compute": "angle3",
    "sin_compute": "trig",
    "cos_compute": "trig",
    "tan_compute": "trig",
    "scompute": "area",
    "scompute_affine": "area",
    "pcompute": "perimeter",
    "radius_compute": "radius",
    "circumference_compute": "radius",
    "arc_measure_compute": "arc",
    "arc_length_compute": "arc",
    "length_affine": "length",
    "angle3_affine": "angle3",
    "area3_affine": "area",
}


def _normalize_goal_text(text: str) -> str:
    normalized = " ".join(text.strip().lstrip("?").split())
    if not normalized:
        raise ValueError("compute goal is empty")
    return normalized


def split_problem_dsl(text: str) -> tuple[str, str | None]:
    """Return construction-only DSL and the optional original goal."""

    normalized = " ".join(line.strip() for line in text.splitlines() if line.strip())
    if "?" not in normalized:
        construction = normalized.strip()
        if not construction:
            raise ValueError("construction DSL is empty")
        return construction, None
    construction, original_goal = normalized.rsplit("?", 1)
    construction = construction.strip()
    original_goal = _normalize_goal_text(original_goal)
    if not construction:
        raise ValueError("construction DSL before '?' is empty")
    return construction, original_goal


@dataclass(frozen=True)
class ComputeGoalSpec:
    tokens: tuple[str, ...]
    domain: ComputeDomain
    quantity_key: str
    display: str

    @classmethod
    def from_text(cls, text: str) -> "ComputeGoalSpec":
        display = _normalize_goal_text(text)
        tokens = tuple(display.split())
        predicate = tokens[0].lower()
        domain = _GOAL_DOMAINS.get(predicate)
        if domain is None:
            raise ValueError(f"unsupported compute predicate: {tokens[0]}")
        if len(tokens) < 2:
            raise ValueError(f"compute goal has no arguments: {display}")
        quantity_key = "__".join((predicate, *(token.lower() for token in tokens[1:])))
        return cls(tokens=tokens, domain=domain, quantity_key=quantity_key, display=display)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ComputeGoalSpec":
        if payload.get("display"):
            return cls.from_text(str(payload["display"]))
        tokens = payload.get("tokens")
        if not isinstance(tokens, Sequence) or isinstance(tokens, (str, bytes)):
            raise ValueError("compute goal requires 'display' or a token list")
        return cls.from_text(" ".join(str(token) for token in tokens))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComputeCandidate:
    candidate_id: str
    construction_dsl: str
    a_goal: ComputeGoalSpec
    b_goals: tuple[ComputeGoalSpec, ...]
    route: ComputeRoute = "manual"
    visual_hints_json: str | None = None
    source_problem: str | None = None
    original_goal: str | None = None
    witness_formula_ids: tuple[str, ...] = ()
    support_constants: tuple[str, ...] = ()
    support_statements: tuple[str, ...] = ()
    discovery_debug: dict[str, Any] = field(default_factory=dict)
    parent_id: str | None = None
    action_log: tuple[str, ...] = ()
    # Distinguishes otherwise identical A/B action sequences that use a
    # different final geometric certificate (for example Heron versus a
    # DDAR-derived midpoint area relation).
    proof_signature: str | None = None
    state_fingerprint_before: str | None = None
    state_fingerprint_after: str | None = None

    @classmethod
    def create(
        cls,
        *,
        construction_dsl: str,
        a_goal: str | Mapping[str, Any] | ComputeGoalSpec,
        b_goals: Sequence[str | Mapping[str, Any] | ComputeGoalSpec],
        candidate_id: str | None = None,
        route: ComputeRoute = "manual",
        **kwargs: Any,
    ) -> "ComputeCandidate":
        construction, embedded_goal = split_problem_dsl(construction_dsl)
        a_spec = goal_from_value(a_goal)
        b_specs = tuple(goal_from_value(goal) for goal in b_goals)
        action_log = tuple(str(goal) for goal in kwargs.get("action_log", ()))
        stable_payload = {
            "construction_dsl": construction,
            "a_goal": a_spec.display,
            "b_goals": [goal.display for goal in b_specs],
            "route": route,
            "action_log": action_log,
        }
        proof_signature = kwargs.get("proof_signature")
        if proof_signature:
            stable_payload["proof_signature"] = str(proof_signature)
        stable_id = hashlib.sha256(
            json.dumps(stable_payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()[:16]
        return cls(
            candidate_id=candidate_id or f"compute_{stable_id}",
            construction_dsl=construction,
            a_goal=a_spec,
            b_goals=b_specs,
            route=route,
            original_goal=kwargs.pop("original_goal", embedded_goal),
            **kwargs,
        )

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        base_dir: Path | None = None,
    ) -> "ComputeCandidate":
        raw = dict(payload)
        dsl_path_value = raw.pop("dsl_path", None)
        construction_dsl = raw.pop("construction_dsl", None)
        source_problem = raw.pop("source_problem", None)
        if construction_dsl is None:
            if dsl_path_value is None:
                raise ValueError("candidate requires construction_dsl or dsl_path")
            dsl_path = _resolve_path(dsl_path_value, base_dir)
            construction_dsl = dsl_path.read_text(encoding="utf-8-sig")
            source_problem = source_problem or str(dsl_path)

        construction, embedded_goal = split_problem_dsl(str(construction_dsl))
        a_value = raw.pop("a_goal", None) or embedded_goal
        if a_value is None:
            raise ValueError("candidate requires a_goal when the DSL has no original goal")
        b_values = raw.pop("b_goals", ())
        if not isinstance(b_values, Sequence) or isinstance(b_values, (str, bytes)):
            raise ValueError("b_goals must be a list")

        visual_value = raw.pop("visual_hints_json", None)
        if visual_value is None and dsl_path_value is not None:
            dsl_path = _resolve_path(dsl_path_value, base_dir)
            discovered = dsl_path.parent / "vision" / "projected_visual_segments_for_newclid.json"
            if discovered.is_file():
                visual_value = str(discovered)
        elif visual_value is not None:
            visual_value = str(_resolve_path(visual_value, base_dir))

        tuple_fields = (
            "witness_formula_ids",
            "support_constants",
            "support_statements",
            "action_log",
        )
        for name in tuple_fields:
            if name in raw:
                raw[name] = tuple(str(item) for item in raw[name])

        return cls.create(
            construction_dsl=construction,
            a_goal=a_value,
            b_goals=b_values,
            candidate_id=raw.pop("candidate_id", None),
            route=raw.pop("route", "manual"),
            visual_hints_json=visual_value,
            source_problem=source_problem,
            original_goal=raw.pop("original_goal", embedded_goal),
            **raw,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def goal_from_value(
    value: str | Mapping[str, Any] | ComputeGoalSpec,
) -> ComputeGoalSpec:
    if isinstance(value, ComputeGoalSpec):
        return value
    if isinstance(value, str):
        return ComputeGoalSpec.from_text(value)
    if isinstance(value, Mapping):
        return ComputeGoalSpec.from_dict(value)
    raise TypeError(f"unsupported compute goal value: {type(value).__name__}")


def _resolve_path(value: str | Path, base_dir: Path | None) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


@dataclass(frozen=True)
class ReplayRound:
    round_id: int
    goal: str
    status: str
    strict_success: bool
    strict_validation: bool | None
    strict_validation_reason: str | None
    method: str | None
    answer: Any
    inserted_predicate: Any
    feedback: str | None
    record: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BaseReplayResult:
    name: str
    goals: tuple[str, ...]
    output_dir: str
    command: tuple[str, ...]
    returncode: int | None
    timed_out: bool
    rounds: tuple[ReplayRound, ...]
    stdout: str
    stderr: str
    error: str | None = None

    @property
    def process_succeeded(self) -> bool:
        return not self.timed_out and self.returncode == 0 and self.error is None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["process_succeeded"] = self.process_succeeded
        return payload


@dataclass(frozen=True)
class ComputeReplayResult:
    candidate_id: str
    accepted: bool
    rejection_reasons: tuple[str, ...]
    a_initial: BaseReplayResult
    b_then_a: BaseReplayResult
    transcript: BaseReplayResult | None = None
    ablations: tuple[BaseReplayResult, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "accepted": self.accepted,
            "rejection_reasons": list(self.rejection_reasons),
            "a_initial": self.a_initial.to_dict(),
            "b_then_a": self.b_then_a.to_dict(),
            "transcript": self.transcript.to_dict() if self.transcript else None,
            "ablations": [replay.to_dict() for replay in self.ablations],
        }


@dataclass(frozen=True)
class ComputeGenerationResult:
    run_dir: str
    candidate_count: int
    accepted_count: int
    rejected_count: int
    error_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
