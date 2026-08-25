"""Construction of the immutable baseline state used by compute discovery."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from newclid.algebraic_reasoning.formula_symbols import (
    arc_length_symbol,
    arc_measure_symbol,
    area_symbol,
    circumference_symbol,
    length_symbol,
    perimeter_symbol,
    radius_symbol,
    trig_symbol,
)
from newclid.data_generation.compute_angle_pool import build_global_angle_topology_records
from newclid.data_generation.compute_formula_pool import build_cross_domain_formula_pool
from newclid.data_generation.compute_length_pool import (
    build_length_formula_pool,
    extract_length_relative_facts,
)
from newclid.data_generation.compute_symbol_map import domain_for_symbol, goal_for_symbol, symbol_name
from newclid.data_generation.compute_types import FormulaPool, KnownConstant, RelativeFact
from newclid.data_generation.state_fingerprint import proof_state_fingerprint
from newclid.tools import length_expr_to_sympy

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


@dataclass(frozen=True)
class ComputeDiscoveryState:
    proof_fingerprint: str
    known_constants: dict[Any, KnownConstant]
    relative_facts: tuple[RelativeFact, ...]
    length_pool: FormulaPool
    cross_domain_pool: FormulaPool
    angle_records: tuple[Any, ...]
    topology_expansion: dict[str, Any]
    visible_segments: tuple[tuple[str, str], ...]
    base_angle_compute_goals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "proof_fingerprint": self.proof_fingerprint,
            "known_constants": [
                self.known_constants[symbol].to_dict()
                for symbol in sorted(self.known_constants, key=symbol_name)
            ],
            "relative_facts": [fact.to_dict() for fact in self.relative_facts],
            "length_pool": self.length_pool.to_dict(),
            "cross_domain_pool": self.cross_domain_pool.to_dict(),
            "angle_record_count": len(self.angle_records),
            "angle_records": [str(record.eq) for record in self.angle_records],
            "topology_expansion": self.topology_expansion,
            "visible_segments": [list(segment) for segment in self.visible_segments],
            "base_angle_compute_goals": list(self.base_angle_compute_goals),
        }


def _statement_text(statement: Any) -> str:
    return statement.to_str() if hasattr(statement, "to_str") else str(statement)


def _source_for_statement(dep_graph: Any, statement: Any) -> str:
    dependency = dep_graph.hyper_graph.get(statement)
    reason = str(getattr(dependency, "reason", "")).casefold()
    if any(marker in reason for marker in ("premise", "assumption", "given")):
        return "premise"
    if any(marker in reason for marker in ("numericgoal", "compute", "query")):
        return "query"
    return "ddar"


def _known(
    symbol: Any,
    value: Any,
    *,
    source: str,
    statement: Any | None = None,
) -> KnownConstant | None:
    if sp is None:
        return None
    try:
        value = sp.simplify(length_expr_to_sympy(value))
    except Exception:
        try:
            value = sp.simplify(value)
        except Exception:
            return None
    if getattr(value, "free_symbols", set()):
        return None
    domain = domain_for_symbol(symbol)
    if domain is None:
        return None
    goal = goal_for_symbol(symbol)
    return KnownConstant(
        symbol=symbol,
        value=value,
        domain=domain,
        source=source,  # type: ignore[arg-type]
        statement=_statement_text(statement) if statement is not None else None,
        compute_goal=goal.display if goal is not None else None,
    )


def _iter_statement_constants(dep_graph: Any) -> Iterable[KnownConstant]:
    for statement in dep_graph.hyper_graph:
        name = statement.predicate.NAME
        args = statement.args
        symbol = None
        value = None
        if name == "lconst" and len(args) >= 3:
            symbol = length_symbol(args[0], args[1])
            value = args[-1]
        elif name == "l2const" and len(args) >= 3:
            symbol = length_symbol(args[0], args[1])
            value = sp.sqrt(length_expr_to_sympy(args[-1])) if sp is not None else None
        elif name in {"angle3_const", "angle3_value"} and len(args) >= 4:
            symbol = dep_graph.ar.angle3_system.symbol_for_points(*args[:3])
            value = args[-1]
        elif name in {"sinconst", "cosconst", "tanconst"} and len(args) >= 4:
            symbol = trig_symbol(name[:-5], *args[:3])
            value = args[-1]
        elif name == "sconst" and len(args) >= 3:
            shape = str(args[0])
            symbol = area_symbol(shape, *args[1:-1])
            value = args[-1]
        elif name == "pconst" and len(args) >= 5:
            shape = str(args[0])
            symbol = perimeter_symbol(shape, *args[1:-1])
            value = args[-1]
        elif name == "radius_const" and len(args) >= 2:
            symbol = radius_symbol(args[0])
            value = args[-1]
        elif name == "circumference_const" and len(args) >= 2:
            symbol = circumference_symbol(args[0])
            value = args[-1]
        elif name == "arc_measure_const" and len(args) >= 4:
            symbol = arc_measure_symbol(args[0], *args[1:-1])
            value = args[-1]
        elif name == "arc_length_const" and len(args) >= 4:
            symbol = arc_length_symbol(args[0], *args[1:-1])
            value = args[-1]
        if symbol is None:
            continue
        constant = _known(
            symbol,
            value,
            source=_source_for_statement(dep_graph, statement),
            statement=statement,
        )
        if constant is not None:
            yield constant


def _system_known_constants(dep_graph: Any) -> Iterable[KnownConstant]:
    systems = (
        dep_graph.ar.length_system,
        dep_graph.ar.angle3_system,
        dep_graph.ar.area3_system,
        dep_graph.ar.ratio_system,
    )
    for system in systems:
        # Angle3 keeps exact values obtained by its affine closure in the
        # feedback-known table before they are committed as new statements.
        # They are still facts of the immutable root proof state, so compute
        # discovery must see them as base constants rather than rediscovering
        # them through a cross-domain path.
        if system is dep_graph.ar.angle3_system:
            values = system.export_feedback_known_values()
        else:
            values = system.export_known_values()
        for symbol, value in values.items():
            constant = _known(symbol, value, source="ddar")
            if constant is not None:
                yield constant


def _root_angle_compute_goals(
    dep_graph: Any,
    cross_domain_pool: FormulaPool,
    constants: Mapping[Any, KnownConstant],
) -> tuple[str, ...]:
    """Return angle values already committed in the immutable root state."""

    # The multi-round closure performs one shared affine solve after the
    # complete angle topology pool has been constructed.  Do not call the
    # target-driven Angle3 solver once per possible angle here: each call
    # repeats a full symbolic elimination and can dominate generation time.
    # Existing committed angle constants are still root facts immediately;
    # newly solved values are added to the private root baseline downstream.
    goals = {
        constant.compute_goal
        for constant in constants.values()
        if constant.domain == "angle3" and constant.compute_goal
    }
    return tuple(sorted(goals))


def build_compute_discovery_state(proof: Any) -> ComputeDiscoveryState:
    """Build S0 without writing discovery equations back into the proof state."""

    before = proof_state_fingerprint(proof)
    dep_graph = proof.dep_graph
    constants: dict[Any, KnownConstant] = {}
    for constant in (*_system_known_constants(dep_graph), *_iter_statement_constants(dep_graph)):
        existing = constants.get(constant.symbol)
        if existing is None or (
            existing.source != "premise" and constant.source == "premise"
        ):
            constants[constant.symbol] = constant

    length_pool = build_length_formula_pool(dep_graph)
    cross_pool = build_cross_domain_formula_pool(dep_graph)
    base_angle_compute_goals = _root_angle_compute_goals(
        dep_graph,
        cross_pool,
        constants,
    )
    angle_system = dep_graph.ar.angle3_system
    original_angle_records = tuple(
        list(angle_system.system.equations_by_key.values())
        + list(angle_system.triangle_equations.values())
    )
    global_angle_records, angle_topology_report = build_global_angle_topology_records(
        dep_graph
    )
    angle_records_by_fingerprint = {
        record.equation_fingerprint: record for record in original_angle_records
    }
    global_angle_added = 0
    for record in global_angle_records:
        if record.equation_fingerprint in angle_records_by_fingerprint:
            continue
        angle_records_by_fingerprint[record.equation_fingerprint] = record
        global_angle_added += 1
    angle_records = tuple(
        sorted(angle_records_by_fingerprint.values(), key=lambda record: record.canonical_key)
    )
    length_counts = Counter(
        instance.formula_name for instance in length_pool.instances.values()
    )
    topology_expansion = {
        "length_formula_count": len(length_pool.instances),
        "length_formula_counts_by_name": dict(sorted(length_counts.items())),
        "global_line_split_count": length_counts.get("global_coll_between_numeric", 0),
        "original_angle_record_count": len(original_angle_records),
        "global_angle_generated_record_count": angle_topology_report[
            "generated_record_count"
        ],
        "global_angle_added_record_count": global_angle_added,
        "global_angle_generated_counts_by_rule": angle_topology_report[
            "generated_record_counts_by_rule"
        ],
        "final_angle_record_count": len(angle_records),
    }
    state = ComputeDiscoveryState(
        proof_fingerprint=before.digest,
        known_constants=constants,
        relative_facts=extract_length_relative_facts(length_pool),
        length_pool=length_pool,
        cross_domain_pool=cross_pool,
        angle_records=angle_records,
        topology_expansion=topology_expansion,
        visible_segments=tuple(
            sorted(tuple(segment) for segment in getattr(dep_graph, "visible_segments", set()))
        ),
        base_angle_compute_goals=base_angle_compute_goals,
    )
    after = proof_state_fingerprint(proof)
    if after.digest != before.digest:
        raise RuntimeError(
            "compute discovery state construction mutated ProofState: "
            f"before={before.digest} after={after.digest}"
        )
    return state
