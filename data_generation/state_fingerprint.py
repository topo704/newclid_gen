from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from newclid.dependencies.symbols import Point


@dataclass(frozen=True)
class ProofStateFingerprint:
    digest: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"digest": self.digest, "payload": self.payload}


def _statement_text(statement: Any) -> str:
    try:
        return statement.to_str()
    except Exception:
        return repr(statement)


def _record_payload(record: Any) -> dict[str, Any]:
    return {
        "key": str(getattr(record, "canonical_key", "")),
        "fingerprint": str(getattr(record, "equation_fingerprint", "")),
        "equation": str(getattr(record, "eq", "")),
        "kind": str(getattr(record, "kind", "")),
        "source_rule": str(getattr(record, "source_rule", "")),
        "dependencies": sorted(
            _statement_text(statement)
            for statement in getattr(record, "dependencies", tuple())
        ),
    }


def _affine_payload(system: Any) -> dict[str, Any]:
    records = getattr(system, "equations_by_key", {})
    known = getattr(system, "solved_values", {})
    return {
        "records": [
            _record_payload(record)
            for _, record in sorted(records.items(), key=lambda item: str(item[0]))
        ],
        "known_values": sorted(
            (str(symbol), str(value)) for symbol, value in known.items()
        ),
    }


def _table_payload(table: Any) -> dict[str, Any]:
    rows = []
    for variable, expression in sorted(getattr(table, "v2e", {}).items()):
        rows.append(
            (
                str(variable),
                sorted((str(name), str(coefficient)) for name, coefficient in expression.items()),
            )
        )
    return {
        "rows": rows,
        "dependencies": [
            {
                "statement": _statement_text(getattr(dep, "statement", None)),
                "reason": str(getattr(dep, "reason", "")),
            }
            for dep in getattr(table, "deps", [])
        ],
    }


def _point_payload(dep_graph: Any) -> list[dict[str, Any]]:
    points = []
    for point in dep_graph.symbols_graph.nodes_of_type(Point):
        num = getattr(point, "num", None)
        points.append(
            {
                "name": point.name,
                "x": repr(getattr(num, "x", None)),
                "y": repr(getattr(num, "y", None)),
            }
        )
    return sorted(points, key=lambda row: row["name"])


def proof_state_fingerprint(proof_state: Any) -> ProofStateFingerprint:
    """Fingerprint semantic and persistent solver state without mutating it."""

    dep_graph = proof_state.dep_graph
    ar = dep_graph.ar
    hyper_graph = []
    for statement, dependency in dep_graph.hyper_graph.items():
        hyper_graph.append(
            {
                "statement": _statement_text(statement),
                "reason": str(getattr(dependency, "reason", "")),
                "why": sorted(
                    _statement_text(item)
                    for item in getattr(dependency, "why", tuple())
                ),
            }
        )
    angle3 = ar.angle3_system
    area3 = ar.area3_system
    cache_names = (
        "numerical_checked_eqangle",
        "numerical_checked_eqratio",
        "numerical_checked_midp",
        "numerical_checked_simtri",
        "numerical_checked_simtrir",
        "numerical_checked_cong",
        "numerical_checked_para",
        "numerical_checked_perp",
        "numerical_checked_angle3_eq",
    )
    payload: dict[str, Any] = {
        "points": _point_payload(dep_graph),
        "hyper_graph": sorted(hyper_graph, key=lambda row: row["statement"]),
        "visible_segments": sorted(tuple(segment) for segment in dep_graph.visible_segments),
        "use_visual_segments": bool(dep_graph.use_visual_segments),
        "algebraic_epoch": int(dep_graph.algebraic_epoch),
        "algebraic_emitted_statements": sorted(
            _statement_text(statement)
            for statement in dep_graph.algebraic_emitted_statements
        ),
        "length_system": _affine_payload(ar.length_system),
        "ratio_system": _affine_payload(ar.ratio_system),
        "angle3_system": {
            "affine": _affine_payload(angle3.system),
            "triangle_equations": [
                _record_payload(record)
                for _, record in sorted(
                    angle3.triangle_equations.items(), key=lambda item: str(item[0])
                )
            ],
            "known_values": sorted(
                (str(symbol), str(value))
                for symbol, value in angle3.known_values.items()
            ),
        },
        "area3_system": _affine_payload(area3.system),
        "residual_pool": [
            _record_payload(record)
            for _, record in sorted(
                ar.residual_pool.active.items(), key=lambda item: str(item[0])
            )
        ],
        "atable": _table_payload(ar.atable),
        "rtable": _table_payload(ar.rtable),
        "candidate_caches": {
            name: sorted(tuple(str(token) for token in item) for item in getattr(dep_graph, name))
            for name in cache_names
        },
        "segment_parent": sorted(
            (tuple(key), tuple(value))
            for key, value in dep_graph.symbols_graph.segment_parent.items()
        ),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return ProofStateFingerprint(
        digest=hashlib.sha256(encoded).hexdigest(),
        payload=payload,
    )
