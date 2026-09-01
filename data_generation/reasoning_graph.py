"""Export auditable DAG reasoning and Chinese template text for hybrid samples.

This module intentionally has no dependency on the live solver.  It consumes
the persisted event/proof evidence in ``final_dataset.json`` (and, for compute
records, the adjacent ``intervention.json``), so the generated language cannot
invent a dependency that is absent from the symbolic trace.
"""

from __future__ import annotations

import json
import re
import tempfile
from fractions import Fraction
from heapq import heappop, heappush
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


def _angle3_symbol_parts(value: Any) -> tuple[str, str, str] | None:
    parts = str(value).split("__")
    if len(parts) == 4 and parts[0] in {"ANG3", "ANGLE3"}:
        return parts[1], parts[2], parts[3]
    return None


def _nonlocal_supplementary_edges(graph: Mapping[str, Any]) -> list[dict[str, str]]:
    """Find legacy ``angle3_supp`` edges that are not local linear pairs.

    Candidate generation now filters these relations.  This export-time guard
    protects previously materialized states and any alternate generation path:
    two angles at different vertices, or without a shared ray, may sum to pi
    only as a compound affine conclusion and must not be narrated as a single
    supplementary-angle teaching step.
    """

    invalid: list[dict[str, str]] = []
    for edge in graph.get("hyperedges") or ():
        if not isinstance(edge, Mapping):
            continue
        formula = edge.get("core_formula")
        if not isinstance(formula, Mapping):
            continue
        if str(formula.get("formula_name") or "") != "angle3_supp":
            continue
        parts = [
            parsed
            for parsed in (_angle3_symbol_parts(symbol) for symbol in formula.get("symbols") or ())
            if parsed is not None
        ]
        if len(parts) != 2:
            invalid.append({"goal": str(edge.get("output") or ""), "reason": "malformed_angle3_supp"})
            continue
        (left_a, left_vertex, left_c), (right_a, right_vertex, right_c) = parts
        if left_vertex != right_vertex:
            invalid.append({"goal": str(edge.get("output") or ""), "reason": "different_vertices"})
        elif len({left_a, left_c} & {right_a, right_c}) != 1:
            invalid.append({"goal": str(edge.get("output") or ""), "reason": "no_common_ray"})
    return invalid


# Kept explicit rather than inferred from English descriptions: this is the
# pedagogical vocabulary contract for every DDAR rule in unabridged_rules.txt.
RULE_NL: dict[str, str] = {
    "r00": "垂直于同一直线的两直线平行",
    "r01": "圆的定义",
    "r02": "由倾角相等判定平行",
    "r02a": "平行线的内错角相等",
    "r03": "同弧所对圆周角相等",
    "r04": "等圆周角确定同圆",
    "r05": "同弧所对弦相等",
    "r06": "三角形底边中点的中线性质",
    "r07": "泰勒斯定理（平行线分线段成比例）",
    "r08": "直角三角形公共锐角的边比关系",
    "r10": "等比关系的约分",
    "r11": "角平分线定理（正向）",
    "r12": "角平分线定理（逆向）",
    "r13": "等腰三角形的两底角相等",
    "r13a": "等腰三角形的两底角相等",
    "r14": "两底角相等的三角形为等腰三角形",
    "r15": "切线所成角等于同弧圆周角",
    "r16": "同弧所对的切线角相等",
    "r16a": "切线的定义",
    "r16b": "切线垂直于过切点的半径",
    "r16c": "割线的定义",
    "r16d": "割线幂定理",
    "r16e": "切割线幂定理",
    "r17": "圆心角与圆周角的关系（正向）",
    "r18": "圆心角与圆周角的关系（逆向）",
    "r19": "直角三角形斜边是外接圆直径",
    "r20": "直径所对圆周角为直角",
    "r20b": "直角所对弦为直径",
    "r21": "圆内接梯形的性质",
    "r21a": "等腰梯形同底角相等（第一组）",
    "r21b": "等腰梯形同底角相等（第二组）",
    "r22": "角平分线的构造性质",
    "r23": "角平分线垂直关系",
    "r24": "圆内接风筝形的性质",
    "r25": "平行四边形对角线互相平分（正向）",
    "r26": "对角线互相平分可判定平行四边形",
    "r27": "泰勒斯定理（平行线比例关系）",
    "r28": "平行线的传递关系",
    "r29": "中点给出等比关系",
    "r30": "直角三角形公共锐角的边比关系",
    "r31": "等比关系的分母约去",
    "r34": "AA 相似判定（正向）",
    "r35": "AA 相似判定（逆向）",
    "r36": "ASA 全等判定（正向）",
    "r37": "ASA 全等判定（逆向）",
    "r41": "泰勒斯定理（平行线比例关系）",
    "r42": "泰勒斯定理（平行线比例关系）",
    "r43": "三角形垂心定理",
    "r44": "帕普斯定理",
    "r45": "西姆松线定理",
    "r46": "三角形内心定理",
    "r47": "三角形外心定理",
    "r48": "三角形重心定理",
    "r49": "圆心的共圆识别性质",
    "r50": "由等距识别圆心",
    "r51": "中点将线段分成两段相等",
    "r52": "相似三角形对应边成比例（正向）",
    "r52a": "相似三角形对应角相等（正向）",
    "r53": "相似三角形对应边成比例（逆向）",
    "r53a": "相似三角形对应角相等（逆向）",
    "r54": "中点的定义",
    "r55": "中点的等长性质",
    "r56": "中点的共线性质",
    "r57": "勾股定理",
    "r57a": "角平分线定理",
    "r57b": "垂直于弦的直径平分弦",
    "r58": "等弦所对弧相等（正向）",
    "r59": "等弦所对弧相等（逆向）",
    "r60": "SSS 相似判定（正向）",
    "r61": "SSS 相似判定（逆向）",
    "r62": "SAS 相似判定（正向）",
    "r63": "SAS 相似判定（逆向）",
    "r64": "SSS 全等判定（正向）",
    "r65": "SSS 全等判定（逆向）",
    "r66": "SAS 全等判定（正向）",
    "r67": "SAS 全等判定（逆向）",
    "r68": "无缩放相似关系（正向）",
    "r69": "无缩放相似关系（逆向）",
    "r70": "HL 直角三角形全等判定（正向）",
    "r71": "HL 直角三角形全等判定（逆向）",
    "r70s": "共用斜边端点的 HL 全等判定（正向）",
    "r71s": "共用斜边端点的 HL 全等判定（逆向）",
    "r70a": "HL 全等直角三角形对应锐角相等（正向）",
    "r71a": "HL 全等直角三角形对应锐角相等（逆向）",
    "r72": "全等三角形对应边相等（正向）",
    "r73": "全等三角形对应角相等（正向）",
    "r73a": "全等三角形三点角相等（正向）",
    "r74": "镜像全等三角形对应边相等",
    "r75": "镜像全等三角形对应角相等",
    "r75a": "镜像全等三角形三点角相等",
}

_SYSTEM_RULE_NL = {
    "Angle Chasing": "角度追逐关系",
    "Angle3 Affine": "角度的仿射关系",
    "Same Line": "同一直线关系",
    "Same Circle": "同圆关系",
    "Pythagoras Verification": "勾股定理的直角和边长前提",
}

_FORMULA_NL = {
    "law_of_cosines": "余弦定理",
    "law_of_sines": "正弦定理",
    "pythagorean": "勾股定理",
    "heron_area": "海伦公式",
    "triangle_area_sine": "三角形面积公式（两边及夹角）",
    "triangle_area_base_height": "三角形面积公式（底乘高除以二）",
    "right_triangle_sin": "直角三角形的正弦定义",
    "right_triangle_cos": "直角三角形的余弦定义",
    "right_triangle_tan": "直角三角形的正切定义",
    "trig_to_angle3": "三角函数值与角的对应关系",
    "length_affine": "线段长度关系联立",
    "length_affine_linearization": "线段长度关系联立",
    "global_coll_between_numeric": "共线线段的和差关系",
    "global_contri": "三角形对应边关系",
    "global_contrir": "逆向三角形对应边关系",
    "global_simtri": "三角形相似比例关系",
    "global_simtrir": "逆向三角形相似比例关系",
    "global_parallel_transversal_similarity": "平行线截线的比例关系",
    "global_right_triangle_altitude_geometric_mean": "直角三角形斜边高的比例关系",
    "global_circle_radius": "同圆半径相等关系",
    "trig_alias": "等角或补角的三角函数关系",
    "rectangle_area": "矩形面积公式",
    "square_area": "正方形面积公式",
    "angle3_topology": "角的几何关系",
    "triangle_sum": "三角形内角和",
    "parallelogram_area_sine": "平行四边形面积公式（两边及夹角）",
    "rhombus_area_sine": "菱形面积公式（两边及夹角）",
    "parallelogram_area_height": "平行四边形面积公式（底乘高）",
    "minimal_equation_system": "已验证方程组的等价关系",
    "right_triangle_pythagorean_from_angle": "直角三角形的勾股关系",
}

_PEDAGOGICAL_FORMULAS = {
    "law_of_cosines", "law_of_sines", "pythagorean", "heron_area",
    "triangle_area_sine", "triangle_area_base_height", "right_triangle_sin",
    "right_triangle_cos", "right_triangle_tan", "trig_to_angle3", "triangle_sum",
}

_LEGACY_FORMULA_INDEX_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_REPLAYED_COMPUTE_EVENT_CACHE: dict[str, list[dict[str, Any]]] = {}
_DDAR_PROVENANCE_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_CANDIDATE_RECORD_INDEX_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_CANDIDATE_FORMULA_INDEX_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_CANDIDATE_REASONING_CACHE: dict[tuple[str, str], tuple[dict[str, Any] | None, dict[str, Any] | None]] = {}

# These phrases describe the renderer's implementation state rather than the
# geometry.  They are retained as a quality gate so an old persisted local
# paragraph cannot silently re-enter the SFT-facing text during refresh.
_GENERIC_REASONING_MARKERS = (
    "中间日志记录了",
    "日志直接记录了",
    "根据已验证的长度比例关系",
    "根据已验证的角度关系",
    "根据前面已经验证的几何关系",
    "可利用已验证的长度关系",
    "日志记录并验证了",
)
_GENERIC_REASONING_TEMPLATE_KEYS = {
    "compute_symbolic_fallback",
    "compute_evidence_fallback",
}
_NON_RENDERABLE_REASONING_TEMPLATE_KEYS = {
    *_GENERIC_REASONING_TEMPLATE_KEYS,
    "evidence_unavailable",
}


def _candidate_record_index(run_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Load every persisted compute candidate that belongs to one run.

    The final dataset intentionally keeps only the selected A/B rows.  The
    teaching DAG, however, can refer to a useful auxiliary candidate that was
    not selected as a standalone final sample.  ``candidates_all.jsonl`` is
    the immutable candidate universe for that run, so using it here restores
    the missing local evidence without rerunning the solver or changing the
    selected teaching chain.
    """

    if run_dir is None:
        return {}
    cache_key = str(run_dir.resolve())
    cached = _CANDIDATE_RECORD_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    indexed: dict[str, dict[str, Any]] = {}
    paths = sorted(
        {
            path
            for name in ("candidates_all.jsonl", "candidates_new.jsonl")
            for path in run_dir.rglob(name)
            if path.is_file()
        },
        key=lambda path: ("candidates_all" not in path.name, str(path)),
    )
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, Mapping):
                continue
            candidate_id = str(row.get("candidate_id") or row.get("id") or "")
            if candidate_id:
                # candidates_all is preferred over compatibility snapshots;
                # the path ordering above makes the first row authoritative.
                indexed.setdefault(candidate_id, dict(row))
    _CANDIDATE_RECORD_INDEX_CACHE[cache_key] = indexed
    return indexed


def _candidate_formula_index(run_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Index formula presentation evidence from the complete candidate pool.

    Private/action compute events in older runs often retain only a witness
    formula id.  Another candidate from the same immutable run may contain
    the full ``presentation_evidence`` for that very formula.  Reusing that
    record is safe because the formula id is content-addressed within the
    run; it does not import a different candidate's dependency path.
    """

    if run_dir is None:
        return {}
    cache_key = str(run_dir.resolve())
    cached = _CANDIDATE_FORMULA_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    indexed: dict[str, dict[str, Any]] = {}

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            formula_id = str(value.get("formula_id") or "")
            formula_name = str(value.get("formula_name") or "")
            if formula_id and formula_name and (
                value.get("equation") or value.get("source_statements")
            ):
                indexed.setdefault(formula_id, dict(value))
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    for row in _candidate_record_index(run_dir).values():
        walk(row)
    # Compact candidate rows are not the only source of evidence.  The
    # intervention trace keeps full FormulaInstance records for discovery
    # events that were materialized privately, including their source facts
    # and geometric roles.
    for path in run_dir.rglob("intervention.json"):
        try:
            walk(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    _CANDIDATE_FORMULA_INDEX_CACHE[cache_key] = indexed
    return indexed


def _candidate_goal_text(row: Mapping[str, Any]) -> str:
    value = row.get("a_goal")
    if isinstance(value, Mapping):
        display = value.get("display")
        if display:
            return str(display)
        tokens = value.get("tokens")
        if isinstance(tokens, (list, tuple)):
            return " ".join(str(item) for item in tokens)
    return str(value or row.get("original_goal") or "")


def _candidate_sample_wrapper(
    parent_sample: Mapping[str, Any],
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """Present a candidate-universe row in the sample shape used by graphs."""

    wrapper = dict(parent_sample)
    wrapper["a_goal"] = _candidate_goal_text(row)
    wrapper["raw_candidate"] = dict(row)
    wrapper["construction_dsl"] = str(row.get("construction_dsl") or "")
    # Candidate rows are usually generated from s/r.  Keeping the parent
    # node id is important for DDAR log lookup and is safe when the row's
    # candidate-owned event trace is already embedded in discovery_debug.
    wrapper["node_id"] = str(parent_sample.get("node_id") or "r")
    return wrapper


def _candidate_local_reasoning(
    parent_sample: Mapping[str, Any],
    candidate_id: Any,
    goal: str,
    run_dir: Path | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Recover one auxiliary candidate's audited local reasoning edge."""

    if run_dir is None:
        return None, None
    candidate_key = str(candidate_id or "")
    cache_key = (str(run_dir.resolve()), candidate_key or f"goal:{goal}")
    cached = _CANDIDATE_REASONING_CACHE.get(cache_key)
    if cached is not None:
        return cached
    index = _candidate_record_index(run_dir)
    row = index.get(candidate_key) if candidate_key else None
    if row is None and not candidate_key:
        # Synthetic teaching leaves have no selected candidate id, but an
        # equivalent candidate often exists in the complete candidate
        # universe.  Recover it by exact A-goal rather than importing raw
        # ancestry into the teaching DAG.
        matching = [
            item
            for item in index.values()
            if _candidate_goal_text(item) == str(goal)
        ]
        row = sorted(
            matching,
            key=lambda item: str(item.get("candidate_id") or item.get("id") or ""),
        )[0] if matching else None
    if row is None:
        # Some closure quantities are mounted as private/action events and
        # therefore never receive a standalone candidate row.  The selected
        # parent candidate still stores that event in action_events; replay
        # it in a goal-specific wrapper so only that event is rendered.
        raw_parent = parent_sample.get("raw_candidate")
        if not isinstance(raw_parent, Mapping):
            result = (None, None)
            _CANDIDATE_REASONING_CACHE[cache_key] = result
            return result
        wrapper = dict(parent_sample)
        wrapper["a_goal"] = str(goal)
        wrapper["raw_candidate"] = dict(raw_parent)
    else:
        wrapper = _candidate_sample_wrapper(parent_sample, row)
    try:
        graph = build_compute_reasoning_graph(wrapper, run_dir)
        local, operator = _graph_local_reasoning_for_goal(graph, goal)
    except Exception:
        local, operator = None, None
    result = (
        dict(local) if isinstance(local, Mapping) else None,
        dict(operator) if isinstance(operator, Mapping) else None,
    )
    _CANDIDATE_REASONING_CACHE[cache_key] = result
    return result


def _canonical_statement(statement: Any) -> str:
    """Normalise a persisted DDAR statement without changing its meaning."""
    return " ".join(str(statement or "").strip().split())


def _load_ddar_provenance(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Index the immutable DDAR dependency logs belonging to one run.

    Compute propagation stores a relative equality as an algebraic
    substitution.  The logs retain the missing geometric provenance.  Keeping
    the lookup here makes reasoning refreshes reproducible and avoids a live
    solver invocation.
    """
    cache_key = str(run_dir.resolve())
    cached = _DDAR_PROVENANCE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    indexed: dict[str, dict[str, Any]] = {}
    paths = sorted(
        run_dir.rglob("*ddar*_dependencies.jsonl"),
        key=lambda path: ("pre_initial" not in path.name, str(path)),
    )
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, Mapping):
                continue
            statement = _canonical_statement(row.get("statement"))
            if not statement:
                continue
            # A derived row is more useful than an earlier compatibility copy
            # of the same statement, but do not replace an existing proof by
            # an equally derived duplicate from a later diagnostic snapshot.
            current = indexed.get(statement)
            if current is None or (
                bool(row.get("is_new_statement"))
                and not bool(current.get("is_new_statement"))
            ):
                item = dict(row)
                item["statement"] = statement
                item["premises"] = [
                    _canonical_statement(value)
                    for value in row.get("premises") or ()
                    if _canonical_statement(value)
                ]
                item["trace_path"] = str(path)
                indexed[statement] = item
    _DDAR_PROVENANCE_CACHE[cache_key] = indexed
    return indexed


def _angle_goal_points(goal: Any) -> tuple[str, str, str] | None:
    tokens = str(goal or "").split()
    if len(tokens) == 4 and tokens[0] == "angle3_compute":
        return tuple(item.lower() for item in tokens[1:4])  # type: ignore[return-value]
    return None


def _angle_statement_has_points(statement: Any, points: tuple[str, str, str]) -> bool:
    tokens = _canonical_statement(statement).split()
    if len(tokens) >= 4 and tokens[0] in {"angle3_const", "angle3_value"}:
        return tuple(item.lower() for item in tokens[1:4]) == points
    if len(tokens) >= 7 and tokens[0] in {"angle3_eq", "angle3_supp"}:
        return (
            tuple(item.lower() for item in tokens[1:4]) == points
            or tuple(item.lower() for item in tokens[4:7]) == points
        )
    return False


def _ddar_angle_row_for_goal(
    goal: Any,
    index: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    points = _angle_goal_points(goal)
    if points is None:
        return None
    candidates = [
        row for row in index.values()
        if isinstance(row, Mapping) and _angle_statement_has_points(row.get("statement"), points)
    ]
    if not candidates:
        return None

    def score(row: Mapping[str, Any]) -> tuple[int, int, int, str]:
        tokens = _canonical_statement(row.get("statement")).split()
        kind = tokens[0] if tokens else ""
        kind_cost = {"angle3_const": 0, "angle3_value": 1, "angle3_eq": 2, "angle3_supp": 3}.get(kind, 9)
        reason = str(row.get("reason") or "")
        if "Angle3 Affine" in reason:
            kind_cost += 20
        if "Angle Chasing" in reason:
            kind_cost += 6
        if "topology_alias" in reason or "same_ray_to_angle_alias" in reason or "opp_ray_to_angle_alias" in reason:
            # A topology alias is a useful bridge, but it normally does not
            # determine an angle by itself.  Prefer a logged constant or a
            # theorem-based equal-angle proof when both are available.
            kind_cost += 12
        return (kind_cost, len(row.get("premises") or ()), _ddar_relation_cost(row), str(row.get("statement") or ""))

    return min(candidates, key=score)


def _ddar_reasoning_rule_text(reason: Any) -> str:
    text = str(reason or "").strip()
    lowered = text.lower()
    if "ratio chasing" in lowered:
        return "长度关系"
    if "angle chasing" in lowered:
        return "角度关系"
    if "angle3 affine" in lowered:
        return "角度之间的线性关系"
    bridge = {
        "trigconst_to_angle3_const": "三角函数值与角的对应关系",
        "perp_to_angle3_const": "垂直关系确定直角",
        "angle3_const_to_angle3_value": "角度常量的已验证表示",
        "angle3_const_to_aconst": "角度常量的等价表示",
        "angle3_const_topology_alias": "共线方向关系保持角度不变",
        "eqangle_to_angle3_relation": "已验证的角相等关系",
        "angle3_relation_topology_alias_left": "共线方向关系保持角度对应关系",
        "angle3_relation_topology_alias_right": "共线方向关系保持角度对应关系",
        "same_ray_to_angle_alias_left": "共线方向关系保持角度对应关系",
        "same_ray_to_angle_alias_right": "共线方向关系保持角度对应关系",
        "opp_ray_to_angle_alias_left": "反向共线关系对应补角",
        "opp_ray_to_angle_alias_right": "反向共线关系对应补角",
    }
    if text.startswith("Angle3Bridge[") and text.endswith("]"):
        return bridge.get(text[12:-1], "角度关系的等价转换")
    return rule_display(text)[0]


def _is_generic_reasoning_text(value: Any) -> bool:
    text = str(value or "")
    return any(marker in text for marker in _GENERIC_REASONING_MARKERS)


def _is_generic_local_reasoning(value: Any) -> bool:
    if isinstance(value, Mapping):
        if str(value.get("template_key") or "") in _GENERIC_REASONING_TEMPLATE_KEYS:
            return True
        value = str(value.get("planning") or "") + str(value.get("derivation") or "")
    return _is_generic_reasoning_text(value)


def _is_non_renderable_local_reasoning(value: Any) -> bool:
    """Return whether a local edge must not become teaching prose."""

    if isinstance(value, Mapping):
        if str(value.get("template_key") or "") in _NON_RENDERABLE_REASONING_TEMPLATE_KEYS:
            return True
    return _is_generic_local_reasoning(value)


def _teaching_statement_display(statement: Any) -> str:
    """Render a proof statement as a mathematical fact, not a log label."""

    relation = _parse_teaching_segment_relation(statement)
    if relation is not None:
        return f"{relation[0]}={relation[1]}"
    additive = _parse_teaching_additive_relation(statement)
    if additive is not None:
        return f"{additive[0]}={additive[1]}+{additive[2]}"
    return display_statement(statement)


def _circle_context_text(sample: Mapping[str, Any] | None) -> str:
    if not isinstance(sample, Mapping):
        return ""
    for statement in _construction_statements(sample):
        tokens = str(statement or "").split()
        if len(tokens) >= 5 and tokens[0] == "circle":
            center = tokens[1].upper()
            points = [item.upper() for item in tokens[2:]]
            if points:
                return (
                    f"题设给出{'、'.join(points)}在以{center}为圆心的同一个圆上，"
                    f"所以这些点到{center}的距离相等"
                )
    return ""


def _same_quantity_relation_text(
    row: Mapping[str, Any],
    premise_texts: list[str],
    *,
    sample: Mapping[str, Any] | None = None,
) -> str | None:
    """Explain X=Y and X=Z as equality transitivity.

    DDAR labels this operation ``Ratio Chasing`` because it is produced by
    the metric closure.  For teaching, the actual premises determine the
    semantics: two equalities sharing one quantity mean equality transitivity,
    not a ratio theorem.
    """

    relations: list[tuple[str, str]] = []
    for premise in row.get("premises") or ():
        relation = _parse_teaching_segment_relation(premise)
        if relation is not None and relation[0] != relation[1]:
            relations.append(relation)
    if len(relations) < 2:
        return None
    for index, first in enumerate(relations):
        for second in relations[index + 1:]:
            shared = set(first) & set(second)
            if len(shared) != 1:
                continue
            common = next(iter(shared))
            other = [item for item in first + second if item != common]
            if len(other) != 2 or other[0] == other[1]:
                continue
            circle = _circle_context_text(sample)
            prefix = f"{circle}。" if circle else ""
            facts = "且".join(premise_texts[:2])
            return (
                f"{prefix}由{facts}，因为{other[0]}和{other[1]}都等于{common}，"
                f"所以{other[0]}={other[1]}。"
            )
    return None


def _ddar_fact_reasoning_text(
    row: Mapping[str, Any],
    *,
    index: Mapping[str, Mapping[str, Any]],
    sample: Mapping[str, Any] | None = None,
    depth: int = 0,
    seen: set[str] | None = None,
) -> str:
    """Explain one DDAR row using its persisted premises.

    This is deliberately a small evidence renderer, not a theorem prover: it
    only expands statements that are present in the dependency log and falls
    back to their serialized fact when a premise has no stored parent.
    """
    seen = set(seen or ())
    statement = _canonical_statement(row.get("statement"))
    if not statement or statement in seen:
        return display_statement(statement)
    seen.add(statement)
    conclusion = _teaching_statement_display(statement)
    tokens = statement.split()
    if tokens and tokens[0] in {"sinconst", "cosconst", "tanconst"}:
        return conclusion
    premise_rows = [
        index.get(_canonical_statement(item))
        for item in row.get("premises") or ()
    ]
    premise_rows = [item for item in premise_rows if isinstance(item, Mapping)]
    premise_texts: list[str] = []
    for premise in premise_rows[:6]:
        if depth < 2:
            rendered = _ddar_fact_reasoning_text(
                premise, index=index, sample=sample, depth=depth + 1, seen=seen
            )
        else:
            rendered = _teaching_statement_display(premise.get("statement"))
        if rendered:
            premise_texts.append(rendered)
    premise_texts = list(dict.fromkeys(premise_texts))
    premise_texts = [item.lstrip("由").rstrip("。") for item in premise_texts if item]
    premise_clause = "；".join(premise_texts)
    reason = str(row.get("reason") or "")
    rule = _ddar_reasoning_rule_text(reason)
    if not premise_texts:
        if statement.startswith("angle3_const") and "perp_to_angle3_const" in reason:
            return f"由垂直关系可知{conclusion}，这是一个直角。"
        return conclusion
    if statement.startswith("angle3_const") and any("⊥" in item for item in premise_texts):
        return f"由{premise_clause}，可知{conclusion}。"
    if statement.startswith("angle3_const") and any(item.startswith(("sin∠", "cos∠", "tan∠")) for item in premise_texts):
        return f"由{premise_clause}，根据三角函数值与角的对应关系，可知{conclusion}。"
    same_quantity = _same_quantity_relation_text(
        row,
        premise_texts,
        sample=sample,
    )
    if same_quantity is not None:
        return same_quantity
    for premise in row.get("premises") or ():
        tokens = _canonical_statement(premise).split()
        if len(tokens) != 4 or tokens[0] != "midp":
            continue
        midpoint, first, second = (item.upper() for item in tokens[1:])
        whole = _canonical_segment(first, second)
        half_first = _canonical_segment(first, midpoint)
        half_second = _canonical_segment(midpoint, second)
        return (
            f"{midpoint}是{whole}的中点，因此{half_first}={half_second}，"
            f"且{whole}={half_first}+{half_second}。"
        )
    # The DDAR rule name is an implementation label.  The premises are the
    # auditable facts; when no more specific semantic template applies, state
    # that derivation directly instead of exposing a vague rule description.
    return f"由{premise_clause}，可得{conclusion}。"


def _synthesized_ddar_angle_local_reasoning(
    sample: Mapping[str, Any],
    goal: str,
    run_dir: Path | None,
) -> dict[str, Any] | None:
    """Render a synthetic angle leaf from the DDAR log when no child row exists."""
    if run_dir is None or _angle_goal_points(goal) is None:
        return None
    index = _load_ddar_provenance(run_dir)
    row = _ddar_angle_row_for_goal(goal, index)
    if row is None:
        return None
    proof = _ddar_fact_reasoning_text(row, index=index, sample=sample)
    if not proof:
        return None
    output = display_goal(goal)
    if not proof.endswith(("。", "！", "？")):
        proof += "。"
    return {
        "template_key": "synthetic_ddar_angle_provenance",
        "planning": proof,
        "derivation": f"因此可以得到{output}所需的角度关系。",
        "pedagogical_status": "teaching_synthesized_from_ddar",
        "evidence": {
            "source": "initial_ddar_new_dependencies",
            "target": goal,
            "statement": row.get("statement"),
            "reason": row.get("reason"),
            "premises": list(row.get("premises") or ()),
            "trace_path": row.get("trace_path"),
        },
    }


def _oriented_metric_relation_text(
    sample: Mapping[str, Any],
    relation: tuple[str, str],
    target: str,
    inputs: Iterable[str] = (),
) -> str | None:
    """Explain an equality in the direction used by one teaching edge."""

    left, right = relation
    if left == right:
        return None
    shape_text = _parallelogram_relation_text(sample, f"{left}={right}")
    input_segments = {
        segment
        for item in inputs
        if (segment := _goal_segment_label(item))
    }
    source = right if left == target else left if right == target else ""
    if shape_text:
        if source and source in input_segments:
            return f"当前已知线段{source}的长度。{shape_text}，因此可以确定线段{target}的长度。"
        return f"{shape_text}，因此可以确定线段{target}的长度。"
    return None


def _synthesized_ddar_metric_local_reasoning(
    sample: Mapping[str, Any],
    goal: str,
    run_dir: Path | None,
    edge: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Explain a length result from the selected teaching edge evidence.

    The old implementation searched every DDAR row containing the target
    segment.  That allowed a large algebraic closure row such as ``BD=BD``
    to replace the proof selected by the teaching chain.  An edge-owned
    evidence record is authoritative; the global search is only a legacy
    fallback and rejects tautologies.
    """
    if run_dir is None or not str(goal or "").startswith("lcompute "):
        return None
    target = _goal_segment_label(goal)
    if not target:
        return None
    index = _load_ddar_provenance(run_dir)
    candidates: list[Mapping[str, Any]] = []
    edge_evidence = {}
    if isinstance(edge, Mapping):
        value = edge.get("evidence") or edge.get("local_evidence")
        if isinstance(value, Mapping):
            edge_evidence = dict(value)
    evidence_statement = _canonical_statement(edge_evidence.get("statement"))
    if evidence_statement:
        row = index.get(evidence_statement)
        if row is None:
            row = {
                "statement": evidence_statement,
                "reason": edge_evidence.get("reason"),
                "premises": list(edge_evidence.get("premises") or ()),
            }
        relation = _parse_teaching_segment_relation(evidence_statement)
        if relation is not None and (
            relation[0] == relation[1] or target not in relation
        ):
            return None
        candidates.append(row)
    else:
        candidates = []
    for row in index.values() if not candidates else ():
        statement = _canonical_statement(row.get("statement"))
        tokens = statement.split()
        relation: tuple[str, str] | None = None
        if len(tokens) == 5 and tokens[0] == "cong":
            relation = (
                _canonical_segment(tokens[1], tokens[2]),
                _canonical_segment(tokens[3], tokens[4]),
            )
        elif len(tokens) >= 5 and tokens[0] == "length_affine":
            relation = _parse_teaching_segment_relation(statement)
        if relation is None or target not in relation or relation[0] == relation[1]:
            continue
        # Ignore the zero/zero closure marker and prefer a concrete equation
        # whose premises retain the geometric theorem that produced it.
        if tokens[0] == "length_affine" and len(tokens) >= 4 and tokens[3] == "0/1":
            continue
        candidates.append(row)
    if not candidates:
        return None
    row = min(
        candidates,
        key=lambda item: (
            0 if item.get("premises") else 1,
            0 if str(item.get("reason") or "").lower() not in {"premise", ""} else 1,
            0 if str(item.get("reason") or "").startswith("r57") else 1,
            len(item.get("premises") or ()),
            str(item.get("statement") or ""),
        ),
    )
    row_relation = _parse_teaching_segment_relation(row.get("statement"))
    if row_relation is not None and row_relation[0] == row_relation[1]:
        return None
    row_tokens = _canonical_statement(row.get("statement")).split()
    if len(row_tokens) >= 5 and str(row.get("reason") or "").startswith("r57"):
        pythagorean_premise = next(
            (
                _canonical_statement(item)
                for item in row.get("premises") or ()
                if _canonical_statement(item).startswith("PythagoreanPremises ")
            ),
            "",
        )
        pythagorean_row = index.get(pythagorean_premise)
        vertices = pythagorean_premise.split()[1:] if pythagorean_premise else []
        perp = next(
            (
                _canonical_statement(item)
                for item in (pythagorean_row or {}).get("premises") or ()
                if _canonical_statement(item).startswith("perp ")
            ),
            "",
        )
        perp_tokens = perp.split()
        if len(vertices) == 3 and len(perp_tokens) == 5:
            leg_one = _canonical_segment(perp_tokens[1], perp_tokens[2])
            leg_two = _canonical_segment(perp_tokens[3], perp_tokens[4])
            hypotenuse = next(
                (
                    _canonical_segment(left, right)
                    for index_left, left in enumerate(vertices)
                    for right in vertices[index_left + 1 :]
                    if _canonical_segment(left, right) not in {leg_one, leg_two}
                ),
                "",
            )
            if hypotenuse:
                facts = [
                    display_statement(item)
                    for item in (pythagorean_row or {}).get("premises") or ()
                    if display_statement(item)
                ]
                triangle_name = "△" + "".join(item.upper() for item in vertices)
                equation = f"{hypotenuse}²={leg_one}²+{leg_two}²"
                output = display_goal(goal)
                return {
                    "template_key": "ddar_pythagorean_metric_provenance",
                    "planning": (
                        f"已知{_join(facts)}。在直角三角形{triangle_name}中，"
                        f"由勾股定理可建立{equation}，因此可以确定{output}。"
                    ),
                    "derivation": "这里不展开数值计算。",
                    "pedagogical_status": "teaching_synthesized_from_ddar",
                    "evidence": {
                        "source": "initial_ddar_new_dependencies",
                        "target": goal,
                        "statement": row.get("statement"),
                        "reason": row.get("reason"),
                        "premises": list(row.get("premises") or ()),
                        "trace_path": row.get("trace_path"),
                    },
                }
    relation = _parse_teaching_segment_relation(row.get("statement"))
    if relation is None:
        tokens = _canonical_statement(row.get("statement")).split()
        if len(tokens) == 5 and tokens[0] == "cong":
            relation = (
                _canonical_segment(tokens[1], tokens[2]),
                _canonical_segment(tokens[3], tokens[4]),
            )
    if relation is not None and not row.get("premises"):
        relation_text = _oriented_metric_relation_text(
            sample,
            relation,
            target,
            (edge or {}).get("inputs") or (),
        )
        if relation_text:
            return {
                "template_key": "ddar_metric_construction_relation",
                "planning": relation_text,
                "derivation": "",
                "pedagogical_status": "teaching_synthesized_from_ddar",
                "evidence": {
                    "source": "initial_ddar_new_dependencies",
                    "target": goal,
                    "statement": row.get("statement"),
                    "reason": row.get("reason"),
                    "premises": list(row.get("premises") or ()),
                    "trace_path": row.get("trace_path"),
                    "semantic_rule": "parallelogram_opposite_sides",
                },
            }
    proof = _ddar_fact_reasoning_text(row, index=index, sample=sample)
    if not proof:
        return None
    return {
        "template_key": "ddar_metric_provenance",
        "planning": proof if proof.endswith(("。", "！", "？")) else f"{proof}。",
        "derivation": f"因此可以确定{display_goal(goal)}。",
        "pedagogical_status": "teaching_synthesized_from_ddar",
        "evidence": {
            "source": "initial_ddar_new_dependencies",
            "target": goal,
            "statement": row.get("statement"),
            "reason": row.get("reason"),
            "premises": list(row.get("premises") or ()),
            "trace_path": row.get("trace_path"),
            "semantic_rule": "ddar_premises",
        },
    }


def _ddar_log_proof_bundle(
    source_statements: Iterable[Any],
    run_dir: Path | None,
    *,
    max_depth: int = 8,
) -> dict[str, Any]:
    """Rebuild a proof tree from persisted DDAR JSONL when needed.

    Older runs (and some dynamically added DDAR facts) have only the root
    statement in ``linearization_trace``.  The immutable dependency log still
    contains each root's premises, so use it as a compatibility fallback.
    """

    if run_dir is None:
        return {}
    index = _load_ddar_provenance(run_dir)
    if not index:
        return {}
    visiting: set[str] = set()

    def visit(statement: Any, depth: int) -> dict[str, Any]:
        text = _canonical_statement(statement)
        if not text:
            return {"statement": "", "source_kind": "unknown", "premises": [], "complete": False}
        if text in visiting:
            return {"statement": text, "source_kind": "ddar_derived", "premises": [], "complete": False, "cycle": True}
        row = index.get(text)
        if row is None:
            return {"statement": text, "source_kind": "unknown", "reason": "", "premises": [], "complete": False}
        reason = str(row.get("reason") or "")
        source_kind = "premise" if reason.strip().casefold() in {"premise", "assumption", "given"} else "ddar_derived"
        item: dict[str, Any] = {
            "statement": text,
            "predicate": text.split(None, 1)[0] if text else "",
            "source_kind": source_kind,
            "reason": reason,
            "premises": [],
            "complete": True,
        }
        if depth <= 0:
            item["complete"] = False
            item["truncated"] = True
            return item
        visiting.add(text)
        item["premises"] = [visit(child, depth - 1) for child in row.get("premises") or ()]
        visiting.discard(text)
        item["complete"] = bool(item["complete"]) and all(
            bool(child.get("complete", True)) for child in item["premises"] if isinstance(child, Mapping)
        )
        return item

    roots = [visit(statement, max_depth) for statement in source_statements if _canonical_statement(statement)]
    if not roots:
        return {}
    return {
        "roots": roots,
        "complete": all(bool(item.get("complete", True)) for item in roots),
        "source_kind": "premise" if all(item.get("source_kind") == "premise" for item in roots) else "ddar_derived",
        "source": "persisted_ddar_dependencies",
    }


def _merge_linearized_semantic_provenance(
    details: Mapping[str, Any],
    event: Mapping[str, Any] | None,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Overlay an event's semantic/DDAR certificate on a solver formula.

    A linearized event commonly exposes ``length_affine`` as its executable
    core formula, while ``linearization_trace`` points back to the geometric
    DDAR relation that justified it.  Keep the executable equation intact,
    but copy the semantic origin and proof bundle into metadata so renderers
    cannot describe a derived equality as a DSL premise.
    """

    merged = dict(details)
    metadata = dict(details.get("metadata") or {}) if isinstance(details, Mapping) else {}
    if not isinstance(event, Mapping):
        merged["metadata"] = metadata
        return merged
    traces = [item for item in event.get("linearization_trace") or () if isinstance(item, Mapping)]
    trace = traces[0] if traces else None
    if trace is not None:
        origin = str(trace.get("semantic_origin") or trace.get("original_formula") or "")
        if origin:
            metadata.setdefault("semantic_origin", origin)
            metadata.setdefault("semantic_formula_name", origin)
        provenance_kind = str(trace.get("provenance_kind") or "")
        if provenance_kind:
            metadata.setdefault("provenance_kind", provenance_kind)
        bundle = trace.get("ddar_proof_bundle")
        if isinstance(bundle, Mapping) and bundle:
            metadata.setdefault("ddar_proof_bundle", dict(bundle))
        semantic_metadata = trace.get("semantic_metadata")
        if isinstance(semantic_metadata, Mapping):
            metadata.setdefault("semantic_metadata", dict(semantic_metadata))
        statements = trace.get("source_statements")
        if statements:
            metadata.setdefault("semantic_source_statements", list(statements))
            if not metadata.get("ddar_proof_bundle"):
                log_bundle = _ddar_log_proof_bundle(statements, run_dir)
                if log_bundle:
                    metadata["ddar_proof_bundle"] = log_bundle
        if trace.get("original_equation"):
            metadata.setdefault("semantic_equation", str(trace.get("original_equation")))
        merged["semantic_provenance"] = dict(trace)

    # A non-linearized event may carry the semantic FormulaInstance directly
    # in presentation evidence.  Prefer it over an execution-only residual.
    for evidence in event.get("presentation_evidence") or ():
        if not isinstance(evidence, Mapping):
            continue
        name = str(evidence.get("formula_name") or "")
        if not name or name in {"minimal_equation_system", "length_affine", "length_affine_linearization"}:
            continue
        metadata.setdefault("semantic_formula_name", name)
        if evidence.get("formula_id"):
            metadata.setdefault("semantic_formula_id", str(evidence.get("formula_id")))
        if evidence.get("equation"):
            metadata.setdefault("semantic_equation", str(evidence.get("equation")))
        if evidence.get("source_statements"):
            metadata.setdefault("semantic_source_statements", list(evidence.get("source_statements") or ()))
        if isinstance(evidence.get("metadata"), Mapping):
            metadata.setdefault("semantic_metadata", dict(evidence.get("metadata") or {}))
        bundle = (evidence.get("metadata") or {}).get("ddar_proof_bundle") if isinstance(evidence.get("metadata"), Mapping) else None
        if isinstance(bundle, Mapping) and bundle:
            metadata.setdefault("ddar_proof_bundle", dict(bundle))
        break
    if metadata:
        merged["metadata"] = metadata
    return merged


def _teaching_edge_formula_details(
    sample: Mapping[str, Any],
    edge: Mapping[str, Any],
    run_dir: Path | None = None,
) -> Mapping[str, Any] | None:
    """Resolve formula evidence even when the teaching edge is synthetic."""
    core = edge.get("core_formula")
    if isinstance(core, Mapping) and core.get("formula_name"):
        # The core is often an execution residual (``length_affine``).  When
        # a selected event is available, overlay its pre-linearisation DDAR
        # certificate before returning the details to the language layer.
        selected_event = None
        if run_dir is not None:
            try:
                selected_event, _trace = _teaching_event_trace(sample, edge, run_dir)
            except Exception:
                selected_event = None
        return _merge_linearized_semantic_provenance(core, selected_event, run_dir)
    operator = edge.get("operator")
    formula_id = operator.get("formula_id") if isinstance(operator, Mapping) else None
    evidence_formula: Mapping[str, Any] | None = None
    if not formula_id:
        # Selected-plan edges can be synthetic after candidate filtering.  In
        # that case the formula operator may have been dropped, while the
        # selected formula is still preserved in the edge's trace-backed
        # supporting evidence.  Recover that formula before considering DDAR
        # relation fallbacks.
        def find_formula(value: Any) -> Mapping[str, Any] | None:
            if isinstance(value, Mapping):
                candidate_id = value.get("formula_id")
                candidate_name = str(value.get("formula_name") or "")
                if candidate_id and candidate_name not in {
                    "",
                    "minimal_equation_system",
                    "length_affine_linearization",
                }:
                    return value
                for child in value.values():
                    found = find_formula(child)
                    if found is not None:
                        return found
            elif isinstance(value, (list, tuple)):
                for child in value:
                    found = find_formula(child)
                    if found is not None:
                        return found
            return None

        evidence_formula = find_formula(edge.get("evidence"))
        if evidence_formula is not None:
            formula_id = evidence_formula.get("formula_id")
    if not formula_id:
        return None
    details = _formula_details(sample)
    value = details.get(str(formula_id))
    if isinstance(value, Mapping):
        selected_event = None
        if run_dir is not None:
            try:
                selected_event, _trace = _teaching_event_trace(sample, edge, run_dir)
            except Exception:
                selected_event = None
        return _merge_linearized_semantic_provenance(value, selected_event, run_dir)
    value = _candidate_formula_index(run_dir).get(str(formula_id))
    if isinstance(value, Mapping):
        selected_event = None
        if run_dir is not None:
            try:
                selected_event, _trace = _teaching_event_trace(sample, edge, run_dir)
            except Exception:
                selected_event = None
        return _merge_linearized_semantic_provenance(value, selected_event, run_dir)
    if isinstance(evidence_formula, Mapping):
        selected_event = None
        if run_dir is not None:
            try:
                selected_event, _trace = _teaching_event_trace(sample, edge, run_dir)
            except Exception:
                selected_event = None
        return _merge_linearized_semantic_provenance(evidence_formula, selected_event, run_dir)
    formula_name = str(operator.get("formula_name") or "") if isinstance(operator, Mapping) else ""
    if not formula_name and isinstance(evidence_formula, Mapping):
        formula_name = str(evidence_formula.get("formula_name") or "")
    output_goal = str(edge.get("output") or "")
    output_tokens = output_goal.split()
    # A trig bridge is sometimes materialised under a closure-specific
    # witness id, while the complete FormulaInstance is retained under the
    # underlying ``angle3_eq/angle3_supp`` bridge id.  Match that immutable
    # record by its output symbol so the teaching edge can still state the
    # exact angle relation instead of falling back to solver meta-language.
    if formula_name in {"angle3_topology", "trig_alias"}:
        target_symbol = _goal_symbol(output_goal)
        candidates = []
        for candidate in _candidate_formula_index(run_dir).values():
            candidate_name = str(candidate.get("formula_name") or "")
            equation = str(candidate.get("equation") or "")
            symbols = {str(item) for item in candidate.get("symbols") or ()}
            if candidate_name != "trig_alias":
                continue
            if target_symbol and target_symbol not in symbols and target_symbol not in equation:
                continue
            candidates.append(candidate)
        if candidates:
            return min(
                candidates,
                key=lambda item: (
                    0 if target_symbol in {str(v) for v in item.get("symbols") or ()} else 1,
                    len(item.get("source_statements") or ()),
                    str(item.get("formula_id") or ""),
                ),
            )
    if (
        formula_name == "global_parallel_transversal_similarity"
        and len(output_tokens) == 3
        and output_tokens[0] == "lcompute"
    ):
        target = _canonical_segment(output_tokens[1], output_tokens[2])
        midpoint_rows: list[tuple[str, str, str, str]] = []
        for statement in _construction_statements(sample):
            tokens = statement.split()
            if len(tokens) == 4 and tokens[0] == "midp":
                midpoint_rows.append((tokens[1].lower(), tokens[2].lower(), tokens[3].lower(), statement))
        for index, (m1, x1, y1, s1) in enumerate(midpoint_rows):
            for m2, x2, y2, s2 in midpoint_rows[index + 1:]:
                if m1 == m2:
                    continue
                # Two midpoints on two sides sharing one vertex determine the
                # third side and the corresponding mid-segment relation.
                shared = ({x1, y1} & {x2, y2})
                if len(shared) != 1:
                    continue
                common = next(iter(shared))
                outer1 = next(item for item in (x1, y1) if item != common)
                outer2 = next(item for item in (x2, y2) if item != common)
                if _canonical_segment(m1, m2) != target:
                    continue
                base = _canonical_segment(outer1, outer2)
                return {
                    "formula_id": formula_id,
                    "formula_name": formula_name,
                    "equation": f"Eq(LEN__{base[0].lower()}__{base[1].lower()}, 2*LEN__{m1}__{m2})",
                    "metadata": {
                        "midpoints": [m1, m2],
                        "midpoint_sides": [[x1, y1], [x2, y2]],
                        "common_vertex": common,
                        "base": list(base.lower()),
                        "target": target,
                    },
                    "source_statements": [s1, s2],
                    "symbols": [
                        f"LEN__{base[0].lower()}__{base[1].lower()}",
                        f"LEN__{m1}__{m2}",
                    ],
                }
    if formula_name == "global_coll_between_numeric" and len(output_tokens) == 3 and output_tokens[0] == "lcompute":
        target = _canonical_segment(output_tokens[1], output_tokens[2])
        for statement in _construction_statements(sample):
            tokens = statement.split()
            if len(tokens) != 4 or tokens[0] != "coll":
                continue
            line = [str(item).lower() for item in tokens[1:]]
            if not {output_tokens[1].lower(), output_tokens[2].lower()} <= set(line):
                continue
            middle = next((item for item in line if item not in {output_tokens[1].lower(), output_tokens[2].lower()}), "")
            if not middle:
                continue
            first = _canonical_segment(output_tokens[1], middle)
            second = _canonical_segment(middle, output_tokens[2])
            return {
                "formula_id": formula_id,
                "formula_name": formula_name,
                "equation": f"Eq(LEN__{output_tokens[1]}__{output_tokens[2]}, LEN__{output_tokens[1]}__{middle} + LEN__{output_tokens[2]}__{middle})",
                "metadata": {
                    "left": output_tokens[1].lower(),
                    "line_group": line,
                    "middle": middle,
                    "right": output_tokens[2].lower(),
                },
                "source_statements": [statement],
                "symbols": [
                    f"LEN__{output_tokens[1]}__{output_tokens[2]}",
                    f"LEN__{output_tokens[1]}__{middle}",
                    f"LEN__{output_tokens[2]}__{middle}",
                ],
            }
    if len(output_tokens) == 3 and output_tokens[0] == "lcompute":
        target = _canonical_segment(output_tokens[1], output_tokens[2])
        for statement in _construction_statements(sample):
            tokens = statement.split()
            if len(tokens) != 5 or tokens[0] != "cong":
                continue
            first = _canonical_segment(tokens[1], tokens[2])
            second = _canonical_segment(tokens[3], tokens[4])
            source = second if first == target else first if second == target else ""
            if not source:
                continue
            source_parts = list(source.lower())
            target_parts = [output_tokens[1].lower(), output_tokens[2].lower()]
            return {
                "formula_id": formula_id,
                "formula_name": "length_affine",
                "equation": (
                    f"Eq(LEN__{target_parts[0]}__{target_parts[1]} - "
                    f"LEN__{source_parts[0]}__{source_parts[1]}, 0)"
                ),
                "metadata": {"equation_kind": "length_affine", "origin": "construction_cong"},
                "source_statements": [statement],
                "symbols": [
                    f"LEN__{target_parts[0]}__{target_parts[1]}",
                    f"LEN__{source_parts[0]}__{source_parts[1]}",
                ],
            }
    return None


def _synthesized_trig_teaching_reasoning(
    sample: Mapping[str, Any],
    goal: str,
    run_dir: Path | None,
    edge: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Explain a trig leaf from its logged angle parent.

    ``angle_to_trig`` events in compact historical candidates often have no
    ``presentation_evidence`` of their own.  Their support event still names
    the exact angle goal, and the intervention trace may contain the formula
    that established that angle.  Use both records and never expose the
    solver's evaluated sine/cosine value.
    """

    if run_dir is None:
        return None
    tokens = str(goal or "").split()
    if len(tokens) != 4 or tokens[0] not in {"sin_compute", "cos_compute", "tan_compute"}:
        return None
    # Synthetic teaching leaves do not necessarily have a raw-event parent
    # in the selected final candidate.  In that case the teaching edge still
    # identifies the immutable candidate row for this goal; resolve its own
    # event trace instead of borrowing the root candidate's unrelated trace.
    if isinstance(edge, Mapping):
        target_event, events = _teaching_event_trace(sample, edge, run_dir)
    else:
        events = _read_compute_events(sample, run_dir)
        target_event = next((item for item in events if _event_goal(item) == goal), None)
    if target_event is None:
        return None
    by_id = {
        str(item.get("event_id")): item
        for item in events
        if item.get("event_id")
    }
    angle_event = next(
        (
            by_id.get(str(event_id))
            for event_id in target_event.get("support_event_ids") or ()
            if by_id.get(str(event_id)) is not None
            and _event_goal(by_id[str(event_id)]).startswith("angle3_compute ")
        ),
        None,
    )
    if angle_event is None:
        angle_event = next(
            (item for item in events if _event_goal(item).startswith("angle3_compute ")
             and _event_symbol(item) in set(target_event.get("known_names_before") or ())),
            None,
        )
    if angle_event is None:
        return None
    # The selected support event may be a private closure node without
    # presentation evidence, while a later confirmation event with the same
    # goal carries the immutable FormulaInstance.  Use that confirmation for
    # wording but keep the selected event id in the audit record.
    if not angle_event.get("presentation_evidence"):
        alternative = next(
            (
                item for item in events
                if _event_goal(item) == _event_goal(angle_event)
                and item.get("presentation_evidence")
            ),
            None,
        )
        if alternative is not None:
            angle_event = alternative
    angle_goal = _event_goal(angle_event)
    angle_display = display_goal(angle_goal)
    angle_label = angle_display.removesuffix(" 的度数")
    trig_name = tokens[0].split("_", 1)[0]
    trig_display = f"{trig_name}{angle_label}"
    angle_formula = next(
        (
            item for item in angle_event.get("presentation_evidence") or ()
            if isinstance(item, Mapping)
            and item.get("equation")
            and str(item.get("evidence_type") or "") != "minimal_linear_system"
        ),
        None,
    )
    angle_basis_text: str | None = None
    if angle_formula is not None:
        angle_input_display = [
            _math_symbol(item)
            for item in angle_event.get("effective_input_symbols") or ()
            if _math_symbol(item)
        ]
        angle_formula_name = str(angle_formula.get("formula_name") or "")
        angle_relation = _formula_equation(angle_formula)
        # For an angle-equality event, state the actual equality once.  The
        # generic formula renderer describes the equation as a "geometric
        # condition" and then repeats it, which is both awkward and weaker
        # than the selected event's concrete evidence.
        if angle_formula_name == "angle3_eq" and angle_relation:
            known_text = _join(angle_input_display)
            angle_basis_text = (
                f"当前已知{known_text}的度数。" if known_text
                else ""
            )
            angle_basis_text += (
                f"由角度关系{angle_relation}，可以确定{angle_label}的度数。"
            )
            angle_text = None
        else:
            angle_text = _formula_application_teaching_reasoning(
                details=angle_formula,
                goal=angle_goal,
                output=angle_display,
                input_display=angle_input_display,
            )
    else:
        angle_text = None
    if angle_basis_text is not None:
        planning = (
            f"{angle_basis_text}角度关系确定后，"
            f"由{trig_name}的定义，可以建立{trig_display}与相应边长之间的关系。"
        )
    elif angle_text is not None:
        planning = (
            f"{angle_text[0]}角度关系确定后，"
            f"由{trig_name}的定义，可以建立{trig_display}与相应边长之间的关系。"
        )
    else:
        presentation = next(
            (
                item for item in angle_event.get("presentation_evidence") or ()
                if isinstance(item, Mapping)
            ),
            {},
        )
        source_facts = [
            display_statement(item)
            for item in presentation.get("source_statements") or ()
            if display_statement(item)
        ]
        equation = _formula_equation(presentation)
        if source_facts and equation:
            premise = f"由{_join(source_facts)}可得{equation}。"
        elif source_facts:
            premise = f"由{_join(source_facts)}可以确定该角度关系。"
        elif equation:
            premise = f"由角度关系{equation}可以确定相应角度。"
        else:
            return None
        planning = (
            f"{premise}先由这些记录确定{angle_display}，再由{trig_name}函数与角度的对应关系，"
            f"建立{trig_display}与相应边长之间的关系。"
        )
    return {
        "template_key": "angle_to_trig_from_logged_angle",
        "planning": planning,
        "derivation": f"因此可以确定{display_goal(goal)}。",
        "pedagogical_status": "teaching_synthesized_from_compute_trace",
        "evidence": {
            "source": "intervention_event_support_chain",
            "target": goal,
            "angle_event_id": angle_event.get("event_id"),
            "angle_goal": angle_goal,
            "angle_presentation_evidence": list(angle_event.get("presentation_evidence") or ()),
        },
    }


_LENGTH_EQUALITY_RE = re.compile(
    r"^length_affine\s+([a-z0-9]+)\s+([a-z0-9]+)\s+1/1\s+"
    r"([a-z0-9]+)\s+([a-z0-9]+)\s+-1/1\s+0/1$",
    re.IGNORECASE,
)


def _length_equality_from_statement(statement: Any) -> tuple[str, str] | None:
    """Return the two segments for a simple persisted equality ``AB=CD``."""
    match = _LENGTH_EQUALITY_RE.fullmatch(_canonical_statement(statement))
    if match is None:
        return None
    return (
        f"{match.group(1)}{match.group(2)}".upper(),
        f"{match.group(3)}{match.group(4)}".upper(),
    )


def _ddar_relation_cost(row: Mapping[str, Any]) -> int:
    """Prefer short geometric facts over ratio-chasing by-products."""
    reason = str(row.get("reason") or "")
    if reason == "Premise":
        return 1
    if reason.startswith("r14"):
        return 2
    if "Ratio Chasing" in reason or reason.startswith("r31"):
        return 8
    if "Angle Chasing" in reason:
        return 3
    return 4


def _symbol_segment(symbol: Any) -> str | None:
    parts = str(symbol or "").split("__")
    if len(parts) == 3 and parts[0] == "LEN":
        return f"{parts[1]}{parts[2]}".upper()
    return None


def _find_ddar_ancestor(
    row: Mapping[str, Any],
    index: Mapping[str, Mapping[str, Any]],
    predicate: str,
    seen: set[str] | None = None,
) -> Mapping[str, Any] | None:
    seen = seen or set()
    statement = _canonical_statement(row.get("statement"))
    if statement in seen:
        return None
    seen.add(statement)
    if str(row.get("predicate") or "") == predicate:
        return row
    for premise in row.get("premises") or ():
        parent = index.get(_canonical_statement(premise))
        if parent is None:
            continue
        found = _find_ddar_ancestor(parent, index, predicate, seen)
        if found is not None:
            return found
    return None


def _eqangle_human_display(statement: Any) -> str | None:
    """Render an equal-angle DDAR fact as ordinary vertex-angle notation."""
    tokens = _canonical_statement(statement).split()
    if len(tokens) != 9 or tokens[0] != "eqangle":
        return None

    def angle(left_a: str, left_b: str, right_a: str, right_b: str) -> str | None:
        common = set((left_a, left_b)) & set((right_a, right_b))
        if len(common) != 1:
            return None
        vertex = next(iter(common)).upper()
        first = next(item for item in (left_a, left_b) if item not in common).upper()
        second = next(item for item in (right_a, right_b) if item not in common).upper()
        return f"∠{first}{vertex}{second}"

    left = angle(tokens[1], tokens[2], tokens[3], tokens[4])
    right = angle(tokens[5], tokens[6], tokens[7], tokens[8])
    return f"{left}={right}" if left and right else None


def _construction_geometry_summary(sample: Mapping[str, Any]) -> str:
    statements = _construction_statements(sample)
    labels: list[str] = []
    if any(item.startswith(("para ", "shape parallelogram ")) for item in statements):
        labels.append("平行关系")
    if any(item.startswith("angle_bisector ") for item in statements):
        labels.append("角平分线")
    if any(item.startswith("coll ") for item in statements):
        labels.append("共线关系")
    return "、".join(labels) or "题设中的几何关系"


def _parallel_fact_text(
    statement: Any,
    *,
    sample: Mapping[str, Any],
) -> tuple[str, tuple[str, str]] | None:
    """Render one verified ``para`` fact without inventing a shape source."""
    tokens = _canonical_statement(statement).split()
    if len(tokens) != 5 or tokens[0] != "para":
        return None
    left = f"{tokens[1].upper()}{tokens[2].upper()}"
    right = f"{tokens[3].upper()}{tokens[4].upper()}"
    shape = _construction_shape(sample, "parallelogram")
    if shape and len(shape) == 4:
        a, b, c, d = (str(item).lower() for item in shape)
        opposite_pairs = {
            frozenset((f"{a}{b}", f"{c}{d}")),
            frozenset((f"{a}{d}", f"{b}{c}")),
        }
        if frozenset((left.lower(), right.lower())) in opposite_pairs:
            name = "".join(item.upper() for item in shape)
            return f"由平行四边形{name}可知{left}∥{right}", (left, right)
    # A plain parallel fact may have come from a theorem, a premise, or a
    # different construction.  Do not attribute it to a parallelogram unless
    # the exact opposite-side relation was verified above.
    return f"已知{left}∥{right}", (left, right)


def _collinear_fact_text(statement: Any) -> tuple[str, tuple[str, ...]] | None:
    tokens = _canonical_statement(statement).split()
    if len(tokens) != 4 or tokens[0] != "coll":
        return None
    points = tuple(item.upper() for item in tokens[1:])
    return f"{points[0]}、{points[1]}、{points[2]}三点共线", points


def _parallel_line_from_collinear(
    parallel: tuple[str, str],
    collinear_points: tuple[str, ...],
) -> tuple[str, str] | None:
    """Replace a parallel line by a collinear segment when justified."""
    p_left, p_right = parallel
    line_points = ({p_left[0], p_left[1]}, {p_right[0], p_right[1]})
    collinear_set = set(collinear_points)
    for index, candidate in enumerate(line_points):
        if not candidate <= collinear_set:
            continue
        outside = [item for item in collinear_points if item not in candidate]
        if not outside:
            continue
        shared = next((item for item in collinear_points if item in candidate), None)
        if shared is None:
            continue
        replacement = f"{shared}{outside[0]}"
        other = p_right if index == 0 else p_left
        return other, replacement
    return None


def _angle_bisector_fact_text(
    statement: Any,
    *,
    sample: Mapping[str, Any],
) -> str | None:
    """Explain an angle equality when it is backed by an angle-bisector DSL fact."""
    angle_text = _eqangle_human_display(statement)
    if not angle_text:
        return None
    actual = {part.strip() for part in angle_text.split("=", 1)}
    for source in _construction_statements(sample):
        tokens = source.split()
        if len(tokens) != 5 or tokens[0] != "angle_bisector":
            continue
        ray, side_left, center, side_right = (item.upper() for item in tokens[1:])
        expected = {
            f"∠{side_left}{center}{ray}",
            f"∠{ray}{center}{side_right}",
        }
        if actual == expected:
            return (
                f"{center}{ray}是∠{side_left}{center}{side_right}的角平分线，"
                f"所以{angle_text}"
            )
    return None


def _render_ddar_angle_chain(
    angle_row: Mapping[str, Any],
    *,
    ddar_index: Mapping[str, Mapping[str, Any]],
    sample: Mapping[str, Any],
) -> str | None:
    """Expand an Angle Chasing fact from its persisted DDAR premises."""
    target_text = _eqangle_human_display(angle_row.get("statement"))
    if not target_text:
        return None
    premise_rows = [
        ddar_index.get(_canonical_statement(item))
        for item in angle_row.get("premises") or ()
    ]
    premise_rows = [item for item in premise_rows if isinstance(item, Mapping)]
    para_row = next(
        (item for item in premise_rows if str(item.get("predicate") or "") == "para"),
        None,
    )
    coll_row = next(
        (item for item in premise_rows if str(item.get("predicate") or "") == "coll"),
        None,
    )
    source_angle_row = next(
        (item for item in premise_rows if str(item.get("predicate") or "") == "eqangle"),
        None,
    )
    if para_row is None or coll_row is None or source_angle_row is None:
        return None
    parallel = _parallel_fact_text(para_row.get("statement"), sample=sample)
    collinear = _collinear_fact_text(coll_row.get("statement"))
    if parallel is None or collinear is None:
        return None
    parallel_text, parallel_pair = parallel
    collinear_text, collinear_points = collinear
    same_line = _parallel_line_from_collinear(parallel_pair, collinear_points)
    if same_line is None:
        return None
    parallel_line_text = f"{same_line[0]}∥{same_line[1]}"
    source_angle_text = _eqangle_human_display(source_angle_row.get("statement"))
    bisector_text = _angle_bisector_fact_text(
        source_angle_row.get("statement"),
        sample=sample,
    )
    if not source_angle_text or not bisector_text:
        return None
    target_parts = [part.strip() for part in target_text.split("=", 1)]
    source_parts = [part.strip() for part in source_angle_text.split("=", 1)]
    if len(target_parts) != 2 or len(source_parts) != 2:
        return None
    sentences = [f"{parallel_text}。"]
    sentences.append(
        f"又因为{collinear_text}，所以{parallel_line_text}。"
    )
    sentences.append(f"又因为{bisector_text}。")
    if source_parts[0] == target_parts[0] and source_parts[1] != target_parts[1]:
        sentences.append(
            f"由{parallel_line_text}可得{source_parts[1]}={target_parts[1]}，"
            f"因此{target_text}。"
        )
    else:
        sentences.append(f"结合这些角度关系，可得{target_text}。")
    return "".join(sentences)


def _length_path_text(
    path: list[Mapping[str, Any]],
    *,
    sample: Mapping[str, Any],
    ddar_index: Mapping[str, Mapping[str, Any]],
) -> str:
    """Describe DDAR length facts without exposing solver-internal rule names."""
    sentences: list[str] = []
    for row in path:
        relation = _length_equality_from_statement(row.get("statement"))
        if relation is None:
            continue
        equality = f"{relation[0]}={relation[1]}"
        if str(row.get("reason") or "").startswith("r14"):
            # The caller attaches the nearest equal-angle premise from the
            # persisted DDAR dependency DAG.
            angle_row = row.get("_eqangle_premise") if isinstance(row.get("_eqangle_premise"), Mapping) else None
            angle_text = _eqangle_human_display(angle_row.get("statement")) if isinstance(angle_row, Mapping) else None
            vertices = "".join(dict.fromkeys("".join(relation)))
            if angle_text and len(vertices) == 3:
                detailed_chain = _render_ddar_angle_chain(
                    angle_row,
                    ddar_index=ddar_index,
                    sample=sample,
                ) if isinstance(angle_row, Mapping) else None
                if detailed_chain:
                    sentences.append(
                        f"{detailed_chain}在△{vertices}中，这两个角相等，所以{equality}。"
                    )
                else:
                    sentences.append(
                        f"由题设中的{_construction_geometry_summary(sample)}，可得{angle_text}。"
                        f"在△{vertices}中，这两个角相等，所以{equality}。"
                    )
            else:
                sentences.append(f"由题设中的几何关系可得{equality}。")
        else:
            sentences.append(f"由题设和前面已经成立的几何关系，可得{equality}。")
    return "".join(dict.fromkeys(sentences))


def _ddar_length_bridge(
    *,
    event: Mapping[str, Any],
    evidence: Mapping[str, Any] | None,
    sample: Mapping[str, Any],
    index: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Find the clearest DDAR equality from a known length to this output.

    This is display-only: it never changes the symbolic solver result.  It
    replaces an opaque substitution such as ``BC=DE`` by the shortest logged
    geometric route, e.g. ``AD=DE``.
    """
    if not evidence or not index:
        return None
    output = _symbol_segment(_event_symbol(event))
    starts = [
        _symbol_segment(item.get("symbol"))
        for item in evidence.get("known_inputs") or ()
        if isinstance(item, Mapping)
    ]
    starts = [item for item in starts if item]
    if not output:
        return None

    # Newer closure events may store the DDAR equality as a formula
    # presentation item rather than as a ``relative_fact``.  For example,
    # the event for BE contains ``Eq(LEN__a__b - LEN__b__e, 0)`` while the
    # DDAR dependency log contains the actual angle-to-isosceles proof of
    # AB=BE.  Recover that equality here and let the same audited path
    # renderer expand it below.
    equality_candidates: list[tuple[str, str]] = []
    for item in event.get("presentation_evidence") or ():
        if not isinstance(item, Mapping):
            continue
        relation = _semantic_equation_display(item.get("equation"))
        if not relation:
            continue
        parts = [part.strip() for part in relation.split("=", 1)]
        if len(parts) != 2 or not all(re.fullmatch(r"[A-Z0-9]{2,}", part) for part in parts):
            continue
        equality_candidates.append((parts[0], parts[1]))
    known_before = {str(item) for item in event.get("known_names_before") or ()}
    for left, right in equality_candidates:
        for segment in (left, right):
            other = right if segment == left else left
            symbol = f"LEN__{segment[0].lower()}__{segment[1].lower()}"
            if segment != output and symbol in known_before:
                starts.append(segment)
        if output in {left, right}:
            # This equality itself is the candidate DDAR bridge.  It is
            # enough to search from the known side even when the affine
            # event did not expose a separate known-input row.
            starts.extend(segment for segment in (left, right) if segment != output)
    starts = list(dict.fromkeys(item for item in starts if item))
    if not starts:
        return None

    adjacency: dict[str, list[tuple[str, int, Mapping[str, Any]]]] = defaultdict(list)
    for row in index.values():
        relation = _length_equality_from_statement(row.get("statement"))
        if relation is None:
            continue
        left, right = relation
        cost = _ddar_relation_cost(row)
        adjacency[left].append((right, cost, row))
        adjacency[right].append((left, cost, row))

    queue: list[tuple[int, int, str, int, list[Mapping[str, Any]]]] = []
    serial = 0
    for start in sorted(set(starts)):
        heappush(queue, (0, 0, start, serial, []))
        serial += 1
    best: dict[str, tuple[int, int]] = {}
    chosen: list[Mapping[str, Any]] | None = None
    while queue:
        cost, hops, segment, _serial, path = heappop(queue)
        if (cost, hops) >= best.get(segment, (10**9, 10**9)):
            continue
        best[segment] = (cost, hops)
        if segment == output and path:
            chosen = path
            break
        for next_segment, edge_cost, row in adjacency.get(segment, ()):
            if hops >= 4:
                continue
            heappush(queue, (cost + edge_cost, hops + 1, next_segment, serial, [*path, row]))
            serial += 1
    if not chosen:
        return None

    prepared: list[dict[str, Any]] = []
    for row in chosen:
        item = dict(row)
        angle_row = _find_ddar_ancestor(row, index, "eqangle")
        if angle_row is not None:
            item["_eqangle_premise"] = dict(angle_row)
        prepared.append(item)
    text = _length_path_text(prepared, sample=sample, ddar_index=index)
    if not text:
        return None
    return {
        "text": text,
        "relations": [str(item.get("statement") or "") for item in prepared],
        "reasons": [str(item.get("reason") or "") for item in prepared],
    }


def _rule_id(reason: str) -> str | None:
    match = re.match(r"^(r\d+[a-z]?)\b", reason.strip(), re.IGNORECASE)
    return match.group(1).lower() if match else None


def rule_display(reason: Any) -> tuple[str, str]:
    """Return ``(Chinese wording, coverage status)`` without guessing DDAR rules."""
    text = str(reason or "").strip()
    rule_id = _rule_id(text)
    if rule_id:
        return RULE_NL.get(rule_id, f"未登记的 DDAR 规则 {rule_id}"), (
            "catalog" if rule_id in RULE_NL else "missing_catalog"
        )
    return _SYSTEM_RULE_NL.get(text, text or "求解器推导规则"), "system"


def validate_rule_catalog(rule_file: Path) -> dict[str, Any]:
    """Validate exact coverage against the actual configured rule file."""
    ids = set(re.findall(r"^\s*(r\d+[a-z]?)\b", rule_file.read_text(encoding="utf-8"), re.M | re.I))
    ids = {item.lower() for item in ids}
    return {
        "rule_file": str(rule_file), "rule_count": len(ids),
        "mapped_count": len(ids & set(RULE_NL)),
        "missing_rule_ids": sorted(ids - set(RULE_NL)),
        "orphan_catalog_ids": sorted(set(RULE_NL) - ids),
    }


def _join(items: Iterable[str]) -> str:
    values = [item for item in items if item]
    if not values:
        return ""
    if len(values) == 1:
        return values[0]
    return "、".join(values[:-1]) + "和" + values[-1]


def _clause_join(items: Iterable[str], *, separator: str = "，") -> str:
    return separator.join(dict.fromkeys(item for item in items if item))


def display_goal(goal: Any) -> str:
    tokens = str(goal or "").split()
    if len(tokens) == 3 and tokens[0] == "lcompute":
        return f"线段 {tokens[1]}{tokens[2]} 的长度"
    if len(tokens) == 4 and tokens[0] == "angle3_compute":
        return f"∠{tokens[1]}{tokens[2]}{tokens[3]}".upper() + " 的度数"
    if len(tokens) == 4 and tokens[0] in {"sin_compute", "cos_compute", "tan_compute"}:
        return f"{tokens[0].split('_', 1)[0]}∠{''.join(tokens[1:]).upper()}"
    if len(tokens) >= 3 and tokens[0] == "scompute":
        shape = "" if tokens[1] == "triangle" else tokens[1]
        return f"{shape} {' '.join(tokens[2:]).upper()} 的面积"
    return str(goal or "未知计算量")


def display_symbol(symbol: Any) -> str:
    parts = str(symbol or "").split("__")
    if len(parts) == 3 and parts[0] == "LEN":
        return f"线段 {parts[1]}{parts[2]} 的长度"
    if len(parts) == 4 and parts[0] in {"ANG3", "ANGLE3"}:
        return f"∠{parts[1]}{parts[2]}{parts[3]} 的度数"
    if len(parts) == 4 and parts[0] in {"SIN", "COS", "TAN"}:
        return f"{parts[0].lower()}∠{parts[1]}{parts[2]}{parts[3]}"
    if len(parts) >= 4 and parts[0] == "AREA":
        return f"{' '.join(parts[2:]).upper()} 的面积"
    return str(symbol or "未知量")


def _angle_value_display(value: Any) -> str:
    """Render angle fractions in the repository's implicit unit of pi."""

    text = "" if value is None else str(value).strip()
    text = re.sub(
        r"Fraction\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)",
        r"\1/\2",
        text,
    ).replace(" ", "")

    def render_fraction(numerator: int, denominator: int) -> str:
        if denominator == 0:
            return text
        ratio = Fraction(numerator, denominator)
        numerator, denominator = ratio.numerator, ratio.denominator
        if numerator == 0:
            return "0"
        coefficient = "" if numerator == 1 else "-" if numerator == -1 else str(numerator)
        return f"{coefficient}π" if denominator == 1 else f"{coefficient}π/{denominator}"

    compact = re.fullmatch(
        r"([+-]?\d+)(?:\*?pi)(?:/([+-]?\d+))?",
        text,
        re.IGNORECASE,
    )
    if compact:
        return render_fraction(int(compact.group(1)), int(compact.group(2) or "1"))
    numeric = re.fullmatch(r"([+-]?\d+)(?:/([+-]?\d+))?", text)
    if numeric:
        return render_fraction(int(numeric.group(1)), int(numeric.group(2) or "1"))
    return text.replace("pi", "π").replace("PI", "π")


def display_statement(statement: Any) -> str:
    raw = str(statement or "").strip()
    # Formula metadata sometimes serialises angle facts in a compact
    # ``predicate[a,b,c,...]`` form rather than the DSL token form.
    compact_const = re.fullmatch(
        r"(angle3_const|angle3_value)\[([^,]+),([^,]+),([^,]+),(.+),\]",
        raw,
    )
    if compact_const:
        predicate, first, vertex, last, value = compact_const.groups()
        value = re.sub(
            r"Fraction\(([-+]?\d+)\s*,\s*([-+]?\d+)\)",
            r"\1/\2",
            value.strip(),
        )
        return f"∠{first}{vertex}{last}".upper() + f" = {_angle_value_display(value)}"
    compact = re.fullmatch(r"(angle3_const|angle3_value|angle3_eq|angle3_supp|circle)\[([^]]*)\]", raw)
    if compact:
        predicate = compact.group(1)
        values = [item.strip() for item in compact.group(2).split(",") if item.strip()]
        values = [
            re.sub(r"Fraction\(([-+]?\d+)\s*,\s*([-+]?\d+)\)", r"\1/\2", item)
            for item in values
        ]
        if predicate in {"angle3_const", "angle3_value"} and len(values) >= 4:
            return f"∠{''.join(item.upper() for item in values[:3])} = {_angle_value_display(values[3])}"
        if predicate in {"angle3_eq", "angle3_supp"} and len(values) >= 6:
            left = f"∠{''.join(values[:3]).upper()}"
            right = f"∠{''.join(values[3:6]).upper()}"
            return f"{left} = {right}" if predicate == "angle3_eq" else f"{left} 与 {right} 互补"
        if predicate == "circle" and values:
            return f"{'、'.join(item.upper() for item in values)} 四点共圆"
    bracket = re.fullmatch(r"(angle3_eq|angle3_supp)\[([^]]*)\]", raw)
    if bracket:
        values = [item.strip().upper() for item in bracket.group(2).split(",") if item.strip()]
        if len(values) == 6:
            left = f"∠{''.join(values[:3])}"
            right = f"∠{''.join(values[3:])}"
            return f"{left} = {right}" if bracket.group(1) == "angle3_eq" else f"{left} 与 {right} 互补"
    t = raw.split()
    point = lambda item: str(item).upper()
    if len(t) >= 6 and t[0] == "shape":
        shape = str(t[1]).lower()
        points = "".join(point(item) for item in t[2:])
        shape_names = {
            "parallelogram": "平行四边形",
            "rectangle": "矩形",
            "rhombus": "菱形",
            "square": "正方形",
            "trapezoid": "梯形",
        }
        return f"{points} 是{shape_names.get(shape, shape)}"
    if len(t) == 5 and t[0] == "angle_bisector":
        x, a, center, c = (point(item) for item in t[1:])
        return f"{center}{x} 是∠{a}{center}{c} 的角平分线"
    if len(t) == 5 and t[0] == "cong": return f"{point(t[1])}{point(t[2])} = {point(t[3])}{point(t[4])}"
    if len(t) == 7 and t[0] in {"contri", "contrir", "simtri", "simtrir"}:
        left = "".join(point(item) for item in t[1:4])
        right = "".join(point(item) for item in t[4:7])
        relation = "相似" if t[0] in {"simtri", "simtrir"} else "存在对应关系"
        return f"三角形{left}与三角形{right}{relation}"
    if len(t) == 5 and t[0] == "para": return f"{point(t[1])}{point(t[2])} ∥ {point(t[3])}{point(t[4])}"
    if len(t) == 5 and t[0] == "perp": return f"{point(t[1])}{point(t[2])} ⟂ {point(t[3])}{point(t[4])}"
    if len(t) == 4 and t[0] == "coll": return f"{point(t[1])}、{point(t[2])}、{point(t[3])} 三点共线"
    if len(t) == 4 and t[0] == "ncoll": return f"{point(t[1])}、{point(t[2])}、{point(t[3])} 三点不共线"
    if len(t) == 4 and t[0] == "midp": return f"{point(t[1])} 是 {point(t[2])}{point(t[3])} 的中点"
    if len(t) >= 5 and t[0] == "cyclic": return f"{'、'.join(t[1:])} 四点共圆"
    if len(t) >= 5 and t[0] == "circle": return f"{'、'.join(item.upper() for item in t[1:])} 四点共圆"
    if len(t) == 7 and t[0] == "angle3_eq": return f"∠{t[1]}{t[2]}{t[3]} = ∠{t[4]}{t[5]}{t[6]}"
    if len(t) == 9 and t[0] == "eqangle":
        left_rays = ({t[1], t[2]}, {t[3], t[4]})
        right_rays = ({t[5], t[6]}, {t[7], t[8]})
        def angle_name(rays: tuple[set[str], set[str]]) -> str:
            common = set(rays[0]) & set(rays[1])
            if len(common) == 1:
                vertex = next(iter(common))
                outer = [item for ray in rays for item in ray if item != vertex]
                if len(outer) >= 2:
                    return f"∠{outer[0]}{vertex}{outer[-1]}".upper()
            return f"∠({''.join(sorted(rays[0]))}, {''.join(sorted(rays[1]))})"
        return f"{angle_name(left_rays)} = {angle_name(right_rays)}"
    if len(t) == 9 and t[0] in {"eqratio", "eqratio3"}:
        return f"{t[1]}{t[2]}/{t[3]}{t[4]} = {t[5]}{t[6]}/{t[7]}{t[8]}"
    if len(t) == 6 and t[0] == "aconst":
        return f"∠({t[1]}{t[2]}, {t[3]}{t[4]}) = {t[5]}"
    if len(t) == 5 and t[0] == "angle3_const":
        return f"∠{t[1].upper()}{t[2].upper()}{t[3].upper()} = {_angle_value_display(t[4])}"
    if len(t) == 5 and t[0] in {"sinconst", "cosconst", "tanconst"}:
        return f"{t[0][:-5]}∠{t[1].upper()}{t[2].upper()}{t[3].upper()} = {t[4]}"
    if len(t) == 5 and t[0] == "angle3_value":
        return f"∠{t[1].upper()}{t[2].upper()}{t[3].upper()} = {_angle_value_display(t[4])}"
    if len(t) == 7 and t[0] == "angle3_supp":
        return f"∠{t[1].upper()}{t[2].upper()}{t[3].upper()} 与 ∠{t[4].upper()}{t[5].upper()}{t[6].upper()} 互补"
    if len(t) == 4 and t[0] == "same_ray":
        return f"射线{t[1].upper()}{t[2].upper()}与射线{t[3].upper()}{t[2].upper()}方向相同"
    if len(t) == 4 and t[0] == "opp_ray":
        return f"射线{t[1].upper()}{t[2].upper()}与射线{t[3].upper()}{t[2].upper()}方向相反"
    if len(t) == 4 and t[0] == "between":
        return f"{t[2].upper()}位于{t[1].upper()}和{t[3].upper()}之间"
    if len(t) == 7 and t[0] == "sameclock":
        return f"∠{t[1].upper()}{t[2].upper()}{t[3].upper()}与∠{t[4].upper()}{t[5].upper()}{t[6].upper()}方向关系一致"
    if t and t[0] == "length_affine":
        if len(t) == 8 and t[3] == "1/1" and t[6] == "-1/1" and t[7] == "0/1":
            return f"{t[1].upper()}{t[2].upper()} = {t[4].upper()}{t[5].upper()}"
        if len(t) >= 3:
            return f"{t[1].upper()}{t[2].upper()} 的长度满足相应的长度方程"
    if t and t[0] == "PythagoreanPremises" and len(t) >= 4:
        return f"直角三角形{t[1].upper()}{t[2].upper()}{t[3].upper()}的勾股条件"
    if len(t) == 4 and t[0] == "lconst":
        return f"{t[1].upper()}{t[2].upper()} = {t[3]}"
    return str(statement or "未知关系")


def _formula_name(formula_id: Any) -> str:
    value = str(formula_id or "")
    return value.split(":", 1)[0] or "symbolic_formula"


def formula_display(formula_id: Any) -> str:
    name = _formula_name(formula_id)
    return _FORMULA_NL.get(name, "相关几何关系")


def _math_symbol(symbol: Any) -> str:
    """Return a compact mathematical label, suitable for an equation."""
    parts = str(symbol or "").split("__")
    if len(parts) == 3 and parts[0] == "LEN":
        return f"{parts[1].upper()}{parts[2].upper()}"
    if len(parts) == 4 and parts[0] in {"ANG3", "ANGLE3"}:
        return f"∠{parts[1].upper()}{parts[2].upper()}{parts[3].upper()}"
    if len(parts) == 4 and parts[0] in {"SIN", "COS", "TAN"}:
        return f"{parts[0].lower()}∠{parts[1].upper()}{parts[2].upper()}{parts[3].upper()}"
    if len(parts) >= 4 and parts[0] == "AREA":
        shape = parts[1].lower()
        points = "".join(item.upper() for item in parts[2:])
        return f"S△{points}" if shape == "triangle" else f"S（{points}）"
    return str(symbol or "")


_SERIALIZED_SYMBOL_RE = re.compile(
    r"(?:AREA|LEN|ANG3|ANGLE3|SIN|COS|TAN)(?:__[A-Za-z0-9]+)+"
)


def _equation_display(equation: Any) -> str:
    """Turn serialised SymPy equations into short, non-executing math text."""
    text = str(equation or "").strip()
    if text.startswith("Eq(") and text.endswith(")"):
        body = text[3:-1]
        depth = 0
        split_at = -1
        for index, char in enumerate(body):
            if char == "(": depth += 1
            elif char == ")": depth -= 1
            elif char == "," and depth == 0:
                split_at = index
                break
        if split_at >= 0:
            text = f"{body[:split_at]} = {body[split_at + 1:].strip()}"
    text = _SERIALIZED_SYMBOL_RE.sub(lambda match: _math_symbol(match.group(0)), text)
    text = text.replace("**", "^")
    text = re.sub(r"\^2\b", "²", text)
    text = re.sub(r"\^3\b", "³", text)
    text = text.replace("*", "·")
    text = re.sub(r"sqrt\(([^()]+)\)", r"√(\1)", text)
    return text


def _contains_numeric_literal(text: Any) -> bool:
    """Detect a numeric value in a rendered equation or residual."""
    return bool(
        re.search(
            r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:/\d+)?",
            str(text or ""),
        )
    )


def _equation_parts(equation: Any) -> tuple[str, str] | None:
    text = str(equation or "").strip()
    if not (text.startswith("Eq(") and text.endswith(")")):
        return None
    body = text[3:-1]
    depth = 0
    for index, char in enumerate(body):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            return body[:index].strip(), body[index + 1 :].strip()
    return None


def _semantic_equation_display(equation: Any) -> str:
    """Render the geometric equality, never the residual used by the solver."""
    parts = _equation_parts(equation)
    if parts is None:
        return ""
    left, right = parts
    left = _equation_display(f"Eq({left}, 0)").split(" = ", 1)[0]
    right = _equation_display(f"Eq({right}, 0)").split(" = ", 1)[0]
    if right == "0":
        simple = re.fullmatch(r"\s*([A-Z0-9]{2,})\s*-\s*([A-Z0-9]{2,})\s*", left)
        if simple:
            return f"{simple.group(1)}={simple.group(2)}"
        split_sum = re.fullmatch(
            r"\s*([A-Z0-9]{2,})\s*-\s*([A-Z0-9]{2,})\s*-\s*([A-Z0-9]{2,})\s*",
            left,
        )
        if split_sum:
            return f"{split_sum.group(1)}={split_sum.group(2)}+{split_sum.group(3)}"
    return f"{left}={right}"


def _construction_statements(sample: Mapping[str, Any]) -> tuple[str, ...]:
    raw = sample.get("raw_candidate") or {}
    dsl = raw.get("construction_dsl") if isinstance(raw, Mapping) else ""
    statements: list[str] = []
    for chunk in str(dsl or "").split(";"):
        chunk = chunk.strip()
        if chunk.startswith("assume "):
            statements.append(chunk[7:].strip())
        elif re.match(r"^[a-z0-9]+\s*=\s*midpoint\s+", chunk, re.IGNORECASE):
            # The constructor serializes a midpoint as an assignment rather
            # than ``assume midp ...`` in some older runs.  Normalize it to
            # the same semantic fact for teaching text generation.
            statements.append("midp " + chunk.split("midpoint", 1)[1].strip())
    return tuple(statements)


def _construction_length_constants(sample: Mapping[str, Any]) -> dict[str, str]:
    values: dict[str, str] = {}
    for statement in _construction_statements(sample):
        tokens = statement.split()
        if len(tokens) == 4 and tokens[0] == "lconst":
            values[f"LEN__{tokens[1]}__{tokens[2]}"] = tokens[3]
            values[f"LEN__{tokens[2]}__{tokens[1]}"] = tokens[3]
    return values


def _is_compute_goal_text(goal: Any) -> bool:
    tokens = str(goal or "").split()
    return bool(tokens) and tokens[0] in {
        "lcompute",
        "angle3_compute",
        "sin_compute",
        "cos_compute",
        "tan_compute",
        "scompute",
    }


def _canonical_segment(first: str, second: str) -> str:
    return "".join(sorted((str(first).upper(), str(second).upper())))


def _goal_segment_label(goal: Any) -> str:
    tokens = str(goal or "").split()
    if len(tokens) == 3 and tokens[0] == "lcompute":
        return _canonical_segment(tokens[1], tokens[2])
    return str(goal or "")


def _goal_symbol(goal: Any) -> str:
    """Return the algebraic symbol represented by a compute goal."""

    tokens = str(goal or "").split()
    if len(tokens) == 3 and tokens[0] == "lcompute":
        return f"LEN__{tokens[1].lower()}__{tokens[2].lower()}"
    if len(tokens) == 4 and tokens[0] == "angle3_compute":
        return f"ANG3__{tokens[1].lower()}__{tokens[2].lower()}__{tokens[3].lower()}"
    if len(tokens) == 4 and tokens[0] in {"sin_compute", "cos_compute", "tan_compute"}:
        return f"{tokens[0].split('_', 1)[0].upper()}__{tokens[1].lower()}__{tokens[2].lower()}__{tokens[3].lower()}"
    if len(tokens) >= 3 and tokens[0] == "scompute":
        return f"AREA__{'__'.join(tokens[1:]).lower()}"
    return ""


def _midpoint_teaching_context(
    sample: Mapping[str, Any],
    goal: str,
) -> tuple[str, str, str, str, str] | None:
    """Return midpoint wording data for a length teaching goal.

    This deliberately reads the immutable construction DSL rather than a
    solver event.  It lets a selected teaching B goal be explained even when
    candidate filtering did not retain a standalone candidate whose A is that
    goal.
    """

    target = _goal_segment_label(goal)
    if not target:
        return None
    for statement in _construction_statements(sample):
        tokens = statement.split()
        if len(tokens) != 4 or tokens[0] != "midp":
            continue
        midpoint, first, second = (item.upper() for item in tokens[1:])
        half_first = _canonical_segment(midpoint, first)
        half_second = _canonical_segment(midpoint, second)
        whole = _canonical_segment(first, second)
        if target not in {half_first, half_second}:
            continue
        return (
            midpoint,
            first.upper(),
            second.upper(),
            whole,
            f"{half_first}={half_second}",
        )
    return None


def _ddar_midpoint_teaching_context(
    sample: Mapping[str, Any],
    goal: str,
    run_dir: Path | None,
) -> tuple[str, str, str, str, str] | None:
    """Recover a midpoint fact proved by DDAR rather than written in DSL."""

    target = _goal_segment_label(goal)
    if not target:
        return None
    for row in _read_teaching_ddr_records(sample, run_dir):
        tokens = str(row.get("statement") or "").split()
        if len(tokens) != 4 or tokens[0].lower() != "midp":
            continue
        midpoint, first, second = (item.upper() for item in tokens[1:])
        half_first = _canonical_segment(midpoint, first)
        half_second = _canonical_segment(midpoint, second)
        if target not in {half_first, half_second}:
            continue
        return (
            midpoint,
            first,
            second,
            _canonical_segment(first, second),
            f"{half_first}={half_second}",
        )
    return None


def _synthesized_shape_length_reasoning(
    sample: Mapping[str, Any],
    goal: str,
    inputs: Iterable[str],
) -> dict[str, Any] | None:
    """Explain an opposite-side transfer when the child candidate is absent."""
    points = _construction_shape(sample, "parallelogram")
    if not points or len(points) != 4:
        return None
    target = _goal_segment_label(goal)
    input_segments = [_goal_segment_label(item) for item in inputs]
    a, b, c, d = (str(item).upper() for item in points)
    pairs = {
        frozenset((f"{a}{b}", f"{c}{d}")),
        frozenset((f"{a}{d}", f"{b}{c}")),
    }
    source = next(
        (
            segment for segment in input_segments
            if frozenset((segment, target)) in pairs
        ),
        None,
    )
    if source is None:
        return None
    figure = "".join(item.upper() for item in points)
    return {
        "template_key": "teaching_parallelogram_opposite_side",
        "planning": f"当前已知线段{source}的长度。由平行四边形{figure}的对边相等，可得{source}={target}。",
        "derivation": f"因此可以确定线段{target}的长度。",
        "pedagogical_status": "teaching_synthesized",
        "evidence": {
            "source": "construction_dsl",
            "target": goal,
            "construction_fact": f"shape parallelogram {' '.join(item.lower() for item in points)}",
            "relation": f"{source}={target}",
        },
    }


def _read_teaching_ddr_records(
    sample: Mapping[str, Any],
    run_dir: Path | None,
) -> list[dict[str, Any]]:
    """Read the selected run's DDAR dependency records for teaching evidence."""

    if run_dir is None:
        return []
    node_id = str(sample.get("node_id") or "r")
    candidates = (
        run_dir / "s" / node_id / "materialization_logs" / "initial_ddar_new_dependencies.jsonl",
        run_dir / "states" / node_id / "materialization_logs" / "initial_ddar_new_dependencies.jsonl",
    )
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        return []
    records: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if isinstance(item, Mapping):
                records.append(dict(item))
    except (OSError, json.JSONDecodeError):
        return []
    return records


def _parse_teaching_segment_relation(statement: Any) -> tuple[str, str] | None:
    """Parse equality facts from ``cong`` and two-term ``length_affine``."""

    tokens = str(statement or "").split()
    if len(tokens) == 5 and tokens[0] == "cong":
        return (
            _canonical_segment(tokens[1], tokens[2]),
            _canonical_segment(tokens[3], tokens[4]),
        )
    if not tokens or tokens[0] != "length_affine":
        return None
    terms: list[tuple[str, str, str]] = []
    index = 1
    while index + 2 < len(tokens):
        coefficient = tokens[index + 2]
        if not re.fullmatch(r"[-+]?\d+/\d+", coefficient):
            break
        terms.append((tokens[index], tokens[index + 1], coefficient))
        index += 3
    if len(terms) != 2:
        return None
    first, second = terms
    if {first[2], second[2]} != {"1/1", "-1/1"}:
        return None
    left = _canonical_segment(first[0], first[1])
    right = _canonical_segment(second[0], second[1])
    return None if left == right else (left, right)


def _parse_teaching_additive_relation(
    statement: Any,
) -> tuple[str, str, str] | None:
    """Parse a three-term relation of the form ``whole=part+part``."""

    tokens = str(statement or "").split()
    if not tokens or tokens[0] != "length_affine":
        return None
    terms: list[tuple[str, str, str]] = []
    index = 1
    while index + 2 < len(tokens):
        coefficient = tokens[index + 2]
        if not re.fullmatch(r"[-+]?\d+/\d+", coefficient):
            return None
        terms.append((tokens[index], tokens[index + 1], coefficient))
        index += 3
    if len(terms) != 3:
        return None
    positive = [item for item in terms if item[2] == "1/1"]
    negative = [item for item in terms if item[2] == "-1/1"]
    if len(positive) != 1 or len(negative) != 2:
        return None
    return (
        _canonical_segment(positive[0][0], positive[0][1]),
        _canonical_segment(negative[0][0], negative[0][1]),
        _canonical_segment(negative[1][0], negative[1][1]),
    )


def _teaching_relation_edge_cost(source: str, reason: str) -> int:
    source = str(source or "")
    reason = str(reason or "").lower()
    if source == "construction_parallelogram":
        return 1
    if "r14" in reason or "equal base angles" in reason:
        return 1
    if "r31" in reason or "ratio chasing" in reason:
        return 3
    if source == "ddar":
        return 2
    return 4


def _teaching_relation_text(
    relation: tuple[str, str],
    *,
    source: str,
    reason: str,
    sample: Mapping[str, Any],
    statement: str = "",
    premises: Iterable[str] = (),
    additive: tuple[str, str, str] | None = None,
) -> str:
    left, right = relation
    equality = f"{left}={right}"
    if source == "construction_parallelogram":
        text = _parallelogram_relation_text(sample, equality)
        if text:
            return text + "。"
    if source in {"construction_midpoint", "ddar_midpoint"}:
        tokens = str(statement or "").split()
        if len(tokens) == 4 and tokens[0] == "midp":
            midpoint, first, second = (item.upper() for item in tokens[1:])
            whole = _canonical_segment(first, second)
            half_first = _canonical_segment(first, midpoint)
            half_second = _canonical_segment(midpoint, second)
            prefix = ""
            if source == "ddar_midpoint" and premises:
                facts = _join(
                    display_statement(item)
                    for item in premises
                    if display_statement(item)
                )
                if facts:
                    prefix = f"由{facts}，因此"
            if left == whole and right in {half_first, half_second}:
                return f"{prefix}{midpoint}是{whole}的中点，因此{whole}=2{right}。"
            return (
                f"{prefix}{midpoint}是{whole}的中点，因此{half_first}={half_second}，"
                f"且{whole}={half_first}+{half_second}。"
            )
    if source == "ddar_additive" and additive is not None:
        whole, first, second = additive
        return f"由共线线段的和差关系{whole}={first}+{second}，可建立{equality}的关系。"
    reason_lower = str(reason or "").lower()
    if "r19" in reason_lower:
        premise_text: list[str] = []
        for item in premises:
            tokens = str(item or "").split()
            if len(tokens) == 4 and tokens[0] == "midp":
                premise_text.append(
                    f"{tokens[1].upper()}是{_canonical_segment(tokens[2], tokens[3])}的中点"
                )
            elif len(tokens) == 5 and tokens[0] == "perp":
                premise_text.append(
                    f"{_canonical_segment(tokens[1], tokens[2])}⊥{_canonical_segment(tokens[3], tokens[4])}"
                )
        prefix = "以及".join(dict.fromkeys(premise_text))
        prefix = f"由{prefix}，" if prefix else "由题设中的中点和垂直关系，"
        return f"{prefix}利用直角三角形斜边是外接圆直径的性质，可得{equality}。"
    if "r14" in reason_lower or "equal base angles" in reason_lower:
        points = "".join(sorted(set(left + right)))
        return f"在三角形{points}中，由两个底角相等，可得{equality}。"
    if "r31" in reason_lower or "ratio chasing" in reason_lower:
        facts = _join(
            display_statement(item)
            for item in premises
            if display_statement(item)
        )
        if facts:
            relation_facts = "，且".join(
                _teaching_statement_display(item)
                for item in premises
                if _teaching_statement_display(item)
            )
            return f"由{relation_facts}，可得{equality}。"
        return f"由已知的等式关系，可得{equality}。"
    facts = _join(
        display_statement(item)
        for item in premises
        if display_statement(item)
    )
    if facts:
        relation_facts = "，且".join(
            _teaching_statement_display(item)
            for item in premises
            if _teaching_statement_display(item)
        )
        return f"由{relation_facts}，可得{equality}。"
    if str(reason or "").strip().lower() == "premise":
        return f"题设给出{equality}。"
    return f"由已保存的直接几何关系，可得{equality}。"


def _select_teaching_affine_proof(
    sample: Mapping[str, Any],
    target: str,
    records: Iterable[Mapping[str, Any]],
    known_inputs: Iterable[str] = (),
) -> dict[str, Any] | None:
    """Select a short semantic equality path from explicit constants to target."""

    constants = _construction_length_constants(sample)
    known_segments: list[str] = []
    for item in known_inputs:
        segment = _goal_segment_label(item)
        if segment and segment not in known_segments:
            known_segments.append(segment)
    for key in constants:
        parts = key.split("__")
        if len(parts) == 3 and parts[0] == "LEN":
            segment = _canonical_segment(parts[1], parts[2])
            if segment not in known_segments:
                known_segments.append(segment)
    known_segments = list(dict.fromkeys(known_segments))
    if not known_segments or not target:
        return None

    edges: list[dict[str, Any]] = []
    points = _construction_shape(sample, "parallelogram")
    if points and len(points) == 4:
        a, b, c, d = (str(item) for item in points)
        for left, right in ((f"{a}{b}", f"{c}{d}"), (f"{a}{d}", f"{b}{c}")):
            relation = (_canonical_segment(*left), _canonical_segment(*right))
            edges.append(
                {
                    "relation": relation,
                    "source": "construction_parallelogram",
                    "reason": "parallelogram opposite sides",
                    "cost": 1,
                }
            )

    for record in records:
        statement = record.get("statement")
        relation = _parse_teaching_segment_relation(statement)
        reason = str(record.get("reason") or "")
        tokens = str(statement or "").split()
        if len(tokens) == 4 and tokens[0] == "midp":
            midpoint, first, second = (item.upper() for item in tokens[1:])
            whole = _canonical_segment(first, second)
            half_first = _canonical_segment(first, midpoint)
            half_second = _canonical_segment(midpoint, second)
            for component in (half_first, half_second):
                edges.append(
                    {
                        "relation": (whole, component),
                        "source": "ddar_midpoint",
                        "reason": reason or "midpoint",
                        "premises": list(record.get("premises") or ()),
                        "statement": str(statement or ""),
                        "cost": _teaching_relation_edge_cost("ddar", reason),
                    }
                )
        if relation is not None and relation[0] != relation[1]:
            edges.append(
                {
                    "relation": relation,
                    "source": "ddar",
                    "reason": reason,
                    "premises": list(record.get("premises") or ()),
                    "statement": str(statement or ""),
                    "cost": _teaching_relation_edge_cost("ddar", reason),
                }
            )
        additive = _parse_teaching_additive_relation(statement)
        if additive is not None:
            whole, first, second = additive
            # This is a semantic bridge, not an equality between the whole
            # and a half.  The renderer uses the retained three-term relation
            # while the graph search uses it only to reach either component.
            for component in (first, second):
                edges.append(
                    {
                        "relation": (whole, component),
                        "source": "ddar_additive",
                        "reason": reason,
                        "premises": list(record.get("premises") or ()),
                        "statement": str(statement or ""),
                        "additive": additive,
                        "cost": _teaching_relation_edge_cost("ddar", reason) + 1,
                    }
                )

    # A midpoint is an explicit construction fact even when the associated
    # rconst/length-affine expansion is absent from an older log.
    for statement in _construction_statements(sample):
        tokens = statement.split()
        if len(tokens) != 4 or tokens[0] != "midp":
            continue
        midpoint, first, second = (item.upper() for item in tokens[1:])
        whole = _canonical_segment(first, second)
        half_first = _canonical_segment(first, midpoint)
        half_second = _canonical_segment(midpoint, second)
        for component in (half_first, half_second):
            edges.append(
                {
                    "relation": (whole, component),
                    "source": "construction_midpoint",
                    "reason": "midpoint split",
                    "statement": statement,
                    "cost": 1,
                }
            )
    if not edges:
        return None

    adjacency: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        left, right = edge["relation"]
        adjacency.setdefault(left, []).append({**edge, "next": right})
        adjacency.setdefault(right, []).append({**edge, "next": left})

    queue: list[tuple[int, int, str, str, list[dict[str, Any]]]] = []
    serial = 0
    for segment in known_segments:
        heappush(queue, (0, serial, segment, segment, []))
        serial += 1
    best: dict[str, int] = {}
    while queue:
        cost, _serial, current, start, path = heappop(queue)
        if cost >= best.get(current, 10**9):
            continue
        best[current] = cost
        if current == target:
            return {
                "target": target,
                "start": start,
                "start_value": constants.get(f"LEN__{start[0].lower()}__{start[1].lower()}"),
                "steps": path,
            }
        for edge in adjacency.get(current, ()):
            next_segment = str(edge["next"])
            if next_segment == current:
                continue
            heappush(
                queue,
                (cost + int(edge["cost"]), serial, next_segment, start, [*path, edge]),
            )
            serial += 1
    return None


def _synthesized_affine_teaching_reasoning(
    sample: Mapping[str, Any],
    goal: str,
    *,
    run_dir: Path | None,
    known_inputs: Iterable[str] = (),
) -> dict[str, Any] | None:
    target = _goal_segment_label(goal)
    if not target:
        return None
    records = _read_teaching_ddr_records(sample, run_dir)
    proof = _select_teaching_affine_proof(sample, target, records, known_inputs)
    if proof is None or not proof.get("steps"):
        return None
    start = str(proof.get("start") or "")
    start_value = proof.get("start_value")
    lines: list[str] = []
    if start and start_value not in (None, ""):
        lines.append(f"已知{start}={start_value}。")
    elif start:
        lines.append(f"当前已知线段{start}的长度。")
    for edge in proof["steps"]:
        lines.append(
            _teaching_relation_text(
                tuple(edge["relation"]),
                source=str(edge.get("source") or ""),
                reason=str(edge.get("reason") or ""),
                sample=sample,
                statement=str(edge.get("statement") or ""),
                premises=edge.get("premises") or (),
                additive=tuple(edge["additive"]) if edge.get("additive") else None,
            )
        )
    lines.append(f"结合这些关系，可以确定线段{target}的长度。")
    return {
        "template_key": "teaching_affine_provenance",
        "planning": "".join(lines),
        "derivation": "",
        "pedagogical_status": "teaching_synthesized",
        "evidence": {
            "source": "construction_dsl_and_initial_ddar",
            "target": target,
            "start": start,
            "proof_steps": [
                {
                    "relation": list(edge["relation"]),
                    "source": edge.get("source"),
                    "reason": edge.get("reason"),
                    "statement": edge.get("statement"),
                }
                for edge in proof["steps"]
            ],
        },
    }


def _synthesized_teaching_local_reasoning(
    sample: Mapping[str, Any],
    goal: str,
    inputs: Iterable[str] = (),
    *,
    run_dir: Path | None = None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build local teaching prose without requiring a child candidate row.

    The solver may have materialized a midpoint half through an unrelated
    event path.  That path is valid provenance, but it is not the selected
    teaching explanation.  For midpoint length goals, the construction DSL
    contains enough semantic information to generate the intended local edge.
    """

    input_goals = tuple(str(item) for item in inputs if _is_compute_goal_text(item))
    input_display = [display_goal(item) for item in input_goals]
    output = display_goal(goal)
    if details is None and goal == str(sample.get("a_goal") or ""):
        core = sample.get("reasoning_core_formula")
        if isinstance(core, Mapping) and core.get("formula_name"):
            details = core
    formula_local = None
    if details:
        construction_constants = _construction_length_constants(sample)
        for symbol in details.get("symbols") or ():
            symbol_text = str(symbol)
            value = construction_constants.get(symbol_text)
            parts = symbol_text.split("__")
            if value is None or len(parts) != 3 or parts[0] != "LEN":
                continue
            constant_display = f"{parts[1].upper()}{parts[2].upper()}={value}"
            if constant_display not in input_display:
                input_display.append(constant_display)
        if str(details.get("formula_name") or "") in {
            "global_contri", "global_contrir"
        }:
            shape_local = _synthesized_shape_length_reasoning(
                sample, goal, input_goals
            )
            if shape_local is not None:
                return shape_local
        formula_local = _formula_application_teaching_reasoning(
            details=details,
            goal=goal,
            output=display_goal(goal),
            input_display=input_display,
            sample=sample,
        )
    if formula_local is not None:
        planning, derivation, template_key = formula_local
        return {
            "template_key": template_key,
            "planning": planning,
            "derivation": derivation,
            "pedagogical_status": "teaching_synthesized",
            "evidence": {
                "source": "selected_teaching_core_formula",
                "formula_id": details.get("formula_id") if details else None,
                "formula_name": details.get("formula_name") if details else None,
                "source_statements": list(details.get("source_statements") or ()) if details else [],
            },
        }

    goal_tokens = str(goal or "").split()
    if len(goal_tokens) == 4 and goal_tokens[0] in {"sin_compute", "cos_compute", "tan_compute"}:
        angle_goal = "angle3_compute " + " ".join(goal_tokens[1:])
        if angle_goal in input_goals:
            trig_name = goal_tokens[0].split("_", 1)[0]
            angle = "∠" + "".join(item.upper() for item in goal_tokens[1:])
            return {
                "template_key": "angle_to_trig_teaching",
                "planning": f"当前已知{angle}的度数。由{trig_name}函数与角度的对应关系，可以建立{trig_name}{angle}的关系。",
                "derivation": f"由这个关系可以确定{output}。",
                "pedagogical_status": "teaching_synthesized",
                "evidence": {
                    "source": "selected_teaching_angle_subgoal",
                    "target": goal,
                    "input_angle_goal": angle_goal,
                },
            }

    context = _midpoint_teaching_context(sample, goal)
    context_from_ddr = False
    if context is None:
        context = _ddar_midpoint_teaching_context(sample, goal, run_dir)
        context_from_ddr = context is not None
    if context is None:
        shape_local = _synthesized_shape_length_reasoning(sample, goal, input_goals)
        if shape_local is not None:
            return shape_local
        return _synthesized_affine_teaching_reasoning(
            sample,
            goal,
            run_dir=run_dir,
            known_inputs=input_goals,
        )
    midpoint, first, second, whole, equal_halves = context
    target = _goal_segment_label(goal)
    input_labels = [_goal_segment_label(item) for item in input_goals]
    input_labels = list(dict.fromkeys(item for item in input_labels if item))
    constants = _construction_length_constants(sample)
    whole_value = constants.get(f"LEN__{first.lower()}__{second.lower()}")
    if whole_value is None:
        whole_value = constants.get(f"LEN__{second.lower()}__{first.lower()}")

    if input_labels:
        known = "、".join(input_labels)
        planning = (
            f"当前已知{known}，且{midpoint}是{whole}的中点，因此{equal_halves}。"
            f"所以可以确定线段{target}的长度。"
        )
    else:
        known = f"已知{whole}={whole_value}，" if whole_value is not None else "已知"
        if context_from_ddr:
            points = _construction_shape(sample, "parallelogram")
            figure = "".join(str(item).upper() for item in points or ())
            diagonal = ""
            if points and len(points) == 4:
                p0, p1, p2, p3 = (str(item).upper() for item in points)
                other = (
                    _canonical_segment(p1, p3)
                    if whole == _canonical_segment(p0, p2)
                    else _canonical_segment(p0, p2)
                )
                diagonal = f"对角线{whole}和{other}相交于{midpoint}，"
            shape_sentence = (
                f"因为平行四边形{figure}的{diagonal}"
                f"所以{midpoint}是{whole}的中点，"
                if figure and diagonal
                else f"由已验证的中点关系可知{midpoint}是{whole}的中点，"
            )
            planning = (
                f"{known}{shape_sentence}因此{equal_halves}，"
                f"且{whole}={_canonical_segment(first, midpoint)}+{_canonical_segment(second, midpoint)}。"
                f"由这两个关系可以确定线段{target}的长度。"
            )
        else:
            planning = (
                f"{known}且{midpoint}是{whole}的中点，因此{equal_halves}，"
                f"且{whole}={_canonical_segment(first, midpoint)}+{_canonical_segment(second, midpoint)}。"
                f"由这两个关系可以确定线段{target}的长度。"
            )
    midpoint_statement = (
        f"midp {midpoint.lower()} {first.lower()} {second.lower()}"
    )
    midpoint_evidence: dict[str, Any] = {
        "source": "construction_dsl",
        "target": goal,
        "statement": midpoint_statement,
        "construction_fact": midpoint_statement,
    }
    for row in _read_teaching_ddr_records(sample, run_dir):
        if str(row.get("statement") or "").strip().lower() != midpoint_statement:
            continue
        midpoint_evidence = {
            "source": "initial_ddar_new_dependencies",
            "target": goal,
            "statement": midpoint_statement,
            "reason": row.get("reason"),
            "premises": list(row.get("premises") or ()),
            "trace_path": row.get("trace_path"),
            "semantic_rule": "ddar_midpoint",
            "evidence_status": "trace_backed",
        }
        break
    return {
        "template_key": "teaching_midpoint_synthetic",
        "planning": planning,
        "derivation": "",
        "pedagogical_status": "teaching_synthesized",
        "evidence": midpoint_evidence,
    }


def _teaching_base_displays(sample: Mapping[str, Any]) -> list[str]:
    """Return only construction constants relevant to midpoint teaching text."""

    midpoint_segments: set[str] = set()
    for statement in _construction_statements(sample):
        tokens = statement.split()
        if len(tokens) == 4 and tokens[0] == "midp":
            midpoint_segments.add(_canonical_segment(tokens[2], tokens[3]))
    if not midpoint_segments:
        return []
    displays: list[str] = []
    for statement in _construction_statements(sample):
        tokens = statement.split()
        if len(tokens) != 4 or tokens[0] != "lconst":
            continue
        segment = _canonical_segment(tokens[1], tokens[2])
        if segment in midpoint_segments:
            displays.append(f"{segment}={tokens[3]}")
    return list(dict.fromkeys(displays))


def _branch_linearize_teaching_graph(
    root: str,
    dependencies_by_goal: Mapping[str, Iterable[str]],
    *,
    node_order: Iterable[str] = (),
) -> tuple[tuple[str, ...], ...]:
    """Serialize a fixed teaching DAG branch by branch.

    The persisted topological layers are still authoritative for dependency
    validation.  This separate order is only for the teaching chain and its
    prose: each direct prerequisite of the root is completed with a
    dependency-first post-order walk before the next prerequisite is visited.
    """

    ordered_nodes = tuple(dict.fromkeys(str(item) for item in node_order if str(item)))
    visited: set[str] = set()
    active: set[str] = set()
    blocks: list[tuple[str, ...]] = []

    def visit(node: str, block: list[str]) -> None:
        if not node or node in visited or node in active:
            return
        active.add(node)
        for dependency in dependencies_by_goal.get(node, ()):
            dependency_text = str(dependency)
            if dependency_text:
                visit(dependency_text, block)
        active.discard(node)
        if node not in visited:
            visited.add(node)
            block.append(node)

    for branch_root in dependencies_by_goal.get(root, ()):
        branch_root = str(branch_root)
        if not branch_root or branch_root == root:
            continue
        block: list[str] = []
        visit(branch_root, block)
        if block:
            blocks.append(tuple(block))

    root_block: list[str] = []
    visit(root, root_block)
    if root_block:
        blocks.append(tuple(root_block))

    for node in ordered_nodes:
        if node in visited:
            continue
        block: list[str] = []
        visit(node, block)
        if block:
            blocks.append(tuple(block))
    return tuple(blocks)


def _normalize_teaching_reasoning_graph(sample: dict[str, Any]) -> None:
    """Remove raw-event-only parents from a persisted teaching graph.

    The authoritative teaching chain still controls the dependency DAG, but
    formula inputs must never be silently discarded merely because an older
    chain omitted their producing B-goal.  Such inputs are retained under
    ``formula_required_inputs`` and make the sample ineligible until they are
    either supplied by the chain or verified as an initial premise.
    """

    graph = sample.get("teaching_reasoning_graph")
    if not isinstance(graph, Mapping):
        return
    chain = tuple(
        str(item)
        for item in (sample.get("chain") or sample.get("dataset_dependency_chain") or ())
        if _is_compute_goal_text(item)
    )
    if not chain:
        return
    chain_set = set(chain)
    root = str(sample.get("a_goal") or graph.get("root") or chain[-1])
    old_edges = {
        str(edge.get("output")): dict(edge)
        for edge in graph.get("hyperedges") or ()
        if isinstance(edge, Mapping) and edge.get("output") in chain_set
    }
    raw = sample.get("raw_candidate") if isinstance(sample, Mapping) else None
    raw_debug = (
        raw.get("discovery_debug")
        if isinstance(raw, Mapping) and isinstance(raw.get("discovery_debug"), Mapping)
        else {}
    )
    # A base-direct certificate does not make its output an initial fact.  If
    # the output appears in the teaching chain it is an explicit B action,
    # whose complete local/cross-domain calculation is replayed from the raw
    # DSL.  Therefore its formula's internal inputs must not be expanded a
    # second time by this graph normalizer.
    initial_replay_capability_goals = {
        str(item.get("compute_goal"))
        for item in (raw_debug.get("base_direct_certificates") or ())
        if isinstance(item, Mapping)
        and str(item.get("replay_scope") or "") == "original_dsl_single_goal"
        and item.get("compute_goal")
    }

    def formula_symbol_goal(symbol: str) -> str | None:
        parts = symbol.split("__")
        if len(parts) == 3 and parts[0] == "LEN":
            return f"lcompute {parts[1]} {parts[2]}"
        if len(parts) == 4 and parts[0] in {"ANG3", "ANGLE3"}:
            return f"angle3_compute {parts[1]} {parts[2]} {parts[3]}"
        if len(parts) == 4 and parts[0] in {"SIN", "COS", "TAN"}:
            return f"{parts[0].lower()}_compute {parts[1]} {parts[2]} {parts[3]}"
        if len(parts) >= 2 and parts[0] == "AREA":
            return f"scompute {' '.join(parts[1:])}"
        return None

    # Only explicit DSL givens are allowed to satisfy a formula input without
    # appearing in the teaching chain.  A mounted/private closure value is
    # deliberately not a premise: treating it as one recreated the BC-free
    # Pythagorean explanation for geoqa_3073.
    construction = str(
        sample.get("construction_dsl")
        or (raw.get("construction_dsl") if isinstance(raw, Mapping) else "")
        or ""
    )
    premise_goals: set[str] = set()
    for statement in construction.split(";"):
        tokens = statement.strip().split()
        if tokens and tokens[0] == "assume":
            tokens = tokens[1:]
        if not tokens:
            continue
        predicate, args = tokens[0], tokens[1:]
        if predicate in {"lconst", "l2const"} and len(args) >= 2:
            premise_goals.add(f"lcompute {args[0]} {args[1]}")
            # Segment length is unoriented; formulas may spell the premise
            # in the reverse direction.
            premise_goals.add(f"lcompute {args[1]} {args[0]}")
        elif predicate in {"angle3_const", "angle3_value"} and len(args) >= 3:
            angle = f"angle3_compute {' '.join(args[:3])}"
            premise_goals.add(angle)
            # Keep angle and trig as separate replay domains.  An angle
            # premise permits its own angle-system use, but does not make its
            # sine/cosine/tangent an already-materialized strict fact.
        elif predicate in {"sinconst", "cosconst", "tanconst"} and len(args) >= 3:
            premise_goals.add(f"{predicate[:-5]}_compute {' '.join(args[:3])}")
    dependencies: dict[str, list[str]] = {}
    missing_formula_inputs: list[dict[str, str]] = []
    edge_rows: list[dict[str, Any]] = []
    for goal in chain:
        edge = old_edges.get(goal)
        original_inputs = list(edge.get("inputs") or ()) if edge else []
        formula = edge.get("core_formula") if isinstance(edge, Mapping) else None
        # ``input_symbols`` is the directed, replay-aware materialization
        # boundary selected by the teaching planner.  For an angle-system
        # query it can intentionally be smaller than the full equation
        # symbol set: other same-domain angles are eliminated internally from
        # certified initial facts.  Fall back to all formula symbols only
        # when no directed boundary was supplied.
        formula_symbols = (
            list(formula.get("input_symbols") or ())
            if isinstance(formula, Mapping) and "input_symbols" in formula
            else (
                list(formula.get("symbols") or ())
                if isinstance(formula, Mapping)
                else []
            )
        )
        formula_inputs = (
            []
            if goal in initial_replay_capability_goals
            else [formula_symbol_goal(str(symbol)) for symbol in formula_symbols]
        )
        required_inputs = list(dict.fromkeys(
            item
            for item in (*original_inputs, *formula_inputs)
            if item and item != goal
        ))
        filtered_inputs = [item for item in required_inputs if item in chain_set]
        for item in required_inputs:
            if (
                _is_compute_goal_text(str(item))
                and item not in chain_set
                and item not in premise_goals
            ):
                missing_formula_inputs.append({"output": goal, "input": str(item)})
        if goal == root and not filtered_inputs and len(chain) > 1:
            filtered_inputs = [chain[-2]]
        dependencies[goal] = list(dict.fromkeys(filtered_inputs))
        if edge is None:
            edge = {
                "id": f"teaching:{goal}",
                "kind": "synthetic_teaching_leaf",
                "output": goal,
                "candidate_id": None,
            }
        # Keep the selected formula prose and operator.  The coverage record
        # above, rather than deleting evidence, is what prevents an incomplete
        # historical chain from becoming an apparently valid one-step proof.
        edge["formula_required_inputs"] = required_inputs
        edge["inputs"] = list(dict.fromkeys(filtered_inputs))
        if not filtered_inputs and edge.get("kind") == "selected_plan_application":
            edge["kind"] = "synthetic_teaching_leaf"
        edge_rows.append(edge)

    remaining = set(chain)
    layers: list[list[str]] = []
    while remaining:
        layer = [goal for goal in chain if goal in remaining and not (set(dependencies.get(goal, ())) & remaining)]
        if not layer:
            layer = [goal for goal in chain if goal in remaining]
        layers.append(layer)
        remaining.difference_update(layer)

    nodes = [
        {
            "goal": goal,
            "kind": "derived_goal" if dependencies.get(goal) else "subgoal_leaf",
        }
        for goal in reversed(chain)
    ]
    planning_steps = [
        {
            "current_goal": goal,
            "required_subgoals": list(dependencies[goal]),
            "next_subgoal_frontier": list(dependencies[goal]),
            "candidate_id": edge.get("candidate_id"),
            "core_formula": edge.get("core_formula"),
        }
        for goal, edge in zip(chain, edge_rows)
        if dependencies.get(goal)
    ]
    normalized = dict(graph)
    normalized["root"] = root
    normalized["nodes"] = nodes
    normalized["hyperedges"] = edge_rows
    normalized["topological_layers"] = layers
    branch_blocks = _branch_linearize_teaching_graph(
        root,
        dependencies,
        node_order=chain,
    )
    teaching_order = tuple(
        dict.fromkeys(item for block in branch_blocks for item in block)
    )
    normalized["branch_blocks"] = [list(block) for block in branch_blocks]
    normalized["teaching_order"] = list(teaching_order)
    normalized["ordering"] = {"mode": "branch_postorder_v1"}
    normalized["planning_steps"] = planning_steps
    normalized["normalization"] = {
        "mode": "teaching_chain_authoritative_with_formula_coverage_v2",
        "removed_raw_event_only_inputs": False,
        "missing_formula_inputs": missing_formula_inputs,
    }
    normalized["formula_input_coverage"] = {
        "missing": missing_formula_inputs,
        "complete": not missing_formula_inputs,
    }
    sample["teaching_reasoning_graph"] = normalized
    sample["dataset_dependency_chain"] = list(teaching_order)
    sample["dataset_dependency_chain_display"] = " -> ".join(teaching_order)
    sample["chain"] = list(teaching_order)
    sample["chain_display"] = " -> ".join(teaching_order)
    sample["teaching_node_count"] = len(teaching_order)
    sample["chain_depth"] = max(0, len(teaching_order) - 1)
    sample["chain_layers"] = [list(layer) for layer in layers]
    sample["chain_layer_display"] = " -> ".join(
        "{" + ", ".join(layer) + "}" if len(layer) > 1 else layer[0]
        for layer in layers
        if layer
    )
    sample["subgoal_planning_steps"] = planning_steps
    sample["teaching_branch_blocks"] = [list(block) for block in branch_blocks]
    sample["teaching_branch_display"] = " -> ".join(
        " -> ".join(block) for block in branch_blocks if block
    )


def _pythagorean_render_details(
    sample: Mapping[str, Any],
    event: Mapping[str, Any],
    formulas: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Find the geometric Pythagorean evidence behind a solved residual.

    New runs provide this through ``linearization_trace``.  Older runs did
    not persist that field, but their candidate debug still records the
    Pythagorean formula family and their immutable construction DSL records
    the right triangle.  The narrow fallback below restores only that
    verifiable case; it does not infer a triangle from a numeric value.
    """
    target_symbol = _event_symbol(event)
    target_parts = _length_endpoints(target_symbol)

    for details in formulas.values():
        if str(details.get("formula_name") or "") != "pythagorean":
            continue
        if target_symbol in {str(item) for item in details.get("symbols") or ()}:
            return dict(details)

    for trace in event.get("linearization_trace") or ():
        if not isinstance(trace, Mapping):
            continue
        if str(trace.get("original_formula") or "") != "pythagorean":
            continue
        item = {
            "formula_id": str(trace.get("original_formula_id") or "pythagorean:trace"),
            "formula_name": "pythagorean",
            "equation": str(trace.get("original_equation") or ""),
            "source_statements": list(trace.get("source_statements") or ()),
            "symbols": [],
            "metadata": {},
        }
        if item["equation"]:
            return item

    statements = _construction_statements(sample)
    constants = _construction_length_constants(sample)
    for statement in statements:
        tokens = statement.split()
        if len(tokens) != 5 or tokens[0] != "perp":
            continue
        first = {tokens[1], tokens[2]}
        second = {tokens[3], tokens[4]}
        shared = first & second
        if len(shared) != 1:
            continue
        right = next(iter(shared))
        left = next(item for item in first if item != right)
        other = next(item for item in second if item != right)
        hypotenuse = {f"LEN__{left}__{other}", f"LEN__{other}__{left}"}
        if target_symbol not in hypotenuse:
            continue
        leg_symbols = (
            f"LEN__{left}__{right}",
            f"LEN__{right}__{other}",
        )
        if not all(symbol in constants for symbol in leg_symbols):
            # The geometric formula is still valid without explicit numeric
            # legs, but the fallback is intended for a metric target whose
            # inputs are actually present in the construction.
            continue
        equation = (
            f"Eq({target_symbol}**2, {leg_symbols[0]}**2 + "
            f"{leg_symbols[1]}**2)"
        )
        return {
            "formula_id": "pythagorean:legacy_render",
            "formula_name": "pythagorean",
            "equation": equation,
            "formula_domain": "length",
            "symbols": [target_symbol, *leg_symbols],
            "source_statements": [statement],
            "metadata": {
                "triangle": [left, right, other],
                "right_vertex": right,
                "legacy_render_reconstruction": True,
            },
        }
    return None


def _construction_shape(sample: Mapping[str, Any], name: str) -> tuple[str, ...] | None:
    for statement in _construction_statements(sample):
        tokens = statement.split()
        if len(tokens) >= 6 and tokens[0] == "shape" and tokens[1] == name:
            return tuple(tokens[2:])
    return None


def _semantic_relation_segments(relation: str) -> tuple[str, str] | None:
    parts = [part.strip() for part in relation.split("=", 1)]
    if len(parts) != 2 or not all(re.fullmatch(r"[A-Z0-9]{2,}", part) for part in parts):
        return None
    return parts[0], parts[1]


def _parallelogram_relation_text(sample: Mapping[str, Any], relation: str) -> str | None:
    points = _construction_shape(sample, "parallelogram")
    segments = _semantic_relation_segments(relation)
    if not points or len(points) != 4 or segments is None:
        return None
    a, b, c, d = (str(item).upper() for item in points)
    opposite_pairs = {
        frozenset((f"{a}{b}", f"{c}{d}")),
        frozenset((f"{a}{d}", f"{b}{c}")),
    }
    if frozenset(segments) not in opposite_pairs:
        return None
    return f"由平行四边形{a}{b}{c}{d}的对边相等可知{segments[0]}={segments[1]}"


def _angle_bisector_bridge_text(
    sample: Mapping[str, Any],
    relation: str,
    known: list[str],
    output: str,
) -> tuple[str, str] | None:
    points = _construction_shape(sample, "parallelogram")
    segments = _semantic_relation_segments(relation)
    if not points or len(points) != 4 or segments is None:
        return None
    a, b, c, d = (str(item).lower() for item in points)
    for statement in _construction_statements(sample):
        tokens = statement.split()
        if len(tokens) != 5 or tokens[0] != "angle_bisector":
            continue
        x, angle_a, center, angle_c = tokens[1:]
        if (angle_a, center, angle_c) != (b, c, d):
            continue
        if not any(
            set((a, x, d)) == set(item.split()[1:])
            for item in _construction_statements(sample)
            if item.startswith("coll ")
        ):
            continue
        de = f"{d}{x}".upper()
        cd = f"{c}{d}".upper()
        ab = f"{a}{b}".upper()
        if set(segments) != {ab, de}:
            continue
        known_text = _clause_join(known)
        premise = f"当前已知{known_text}。" if known_text else "当前可使用题设中的几何关系。"
        planning = (
            f"{premise}由于{c.upper()}{x.upper()}是∠{b.upper()}{c.upper()}{d.upper()}的角平分线，"
            f"且{a.upper()}{d.upper()}∥{b.upper()}{c.upper()}、{a.upper()}、{x.upper()}、{d.upper()}三点共线，"
            f"因此∠{d.upper()}{x.upper()}{c.upper()}=∠{d.upper()}{c.upper()}{x.upper()}，所以{de}={cd}。"
            f"又因为{a.upper()}{b.upper()}{c.upper()}{d.upper()}是平行四边形，{cd}={ab}，从而{ab}={de}。"
        )
        derivation = f"结合这些关系，可以求出{output}。"
        return planning, derivation
    return None


def _affine_evidence(event: Mapping[str, Any]) -> Mapping[str, Any] | None:
    for item in event.get("presentation_evidence") or ():
        if isinstance(item, Mapping) and item.get("evidence_type") == "minimal_linear_system":
            return item
    return None


def _formula_application_evidence(event: Mapping[str, Any]) -> Mapping[str, Any] | None:
    for item in event.get("presentation_evidence") or ():
        if isinstance(item, Mapping) and item.get("evidence_type") == "formula_application":
            return item
    return None


def _known_input_text(
    evidence: Mapping[str, Any] | None,
    fallback_inputs: list[str],
    *,
    known_symbols: Iterable[str] = (),
    known_values: Mapping[str, str] | None = None,
    allowed_value_symbols: Iterable[str] = (),
) -> list[str]:
    known: list[str] = []
    known_values = known_values or {}
    allowed_value_symbols = {str(item) for item in allowed_value_symbols}
    for item in (evidence or {}).get("known_inputs") or ():
        if not isinstance(item, Mapping):
            continue
        symbol = str(item.get("symbol") or "")
        label = _math_symbol(symbol)
        value = item.get("value")
        # Only constants explicitly supplied as premises may expose their
        # numeric value.  Values discovered by compute/DDAR are deliberately
        # rendered as labels so downstream SFT does not learn to copy a
        # solver's arithmetic result.
        source = str(item.get("source") or "")
        show_value = value not in (None, "") and source == "premise"
        known.append(f"{label}={value}" if show_value else label)
    for symbol in known_symbols:
        symbol = str(symbol)
        label = _math_symbol(symbol)
        if not label or any(item.split("=", 1)[0] == label for item in known):
            continue
        value = known_values.get(symbol)
        show_value = value not in (None, "") and symbol in allowed_value_symbols
        known.append(f"{label}={value}" if show_value else label)
    return list(dict.fromkeys(known)) or fallback_inputs


def _formula_application_local_reasoning(
    *,
    event: Mapping[str, Any],
    details: Mapping[str, Any] | None,
    output: str,
    fallback_inputs: list[str],
    ddar_bridge: Mapping[str, Any] | None = None,
) -> tuple[str, str, str] | None:
    evidence = _formula_application_evidence(event)
    if evidence is None or details is None:
        return None
    known = _known_input_text(evidence, fallback_inputs)
    if ddar_bridge is not None:
        facts = _clause_join(known)
        premise = f"当前已知{facts}。" if facts else ""
        planning = premise + str(ddar_bridge.get("text") or "")
        derivation = f"因此可以求出{output}。"
        return planning, derivation, "ddar_geometry"
    structural_facts = [
        display_statement(item)
        for item in details.get("source_statements") or ()
        if not str(item).startswith("length_affine ")
    ]
    equations = [
        _semantic_equation_display(details.get("equation"))
        or _equation_display(details.get("equation"))
    ]
    for fact in evidence.get("relative_facts") or ():
        if not isinstance(fact, Mapping):
            continue
        structural_facts.extend(
            display_statement(item)
            for item in fact.get("support_statements") or ()
            if not str(item).startswith("length_affine ")
        )
        equation = _semantic_equation_display(fact.get("source_equation")) or _equation_display(
            fact.get("source_equation")
        )
        if equation:
            equations.append(equation)
    structural_facts = list(dict.fromkeys(item for item in structural_facts if item))
    formula_name = str(details.get("formula_name") or "")
    equations = list(
        dict.fromkeys(
            item
            for item in equations
            if item
            and not (
                formula_name in {"length_affine", "length_affine_linearization"}
                and _contains_numeric_literal(item)
            )
        )
    )
    facts = _clause_join(known)
    structure_text = _clause_join(structural_facts)
    premise = (
        f"当前已知{facts}" + (f"，且{structure_text}" if structure_text else "")
        if facts else f"当前条件中已有{structure_text}" if structure_text else "当前已有题设给出的相关事实"
    )
    equation_text = _clause_join(equations, separator="；")
    if not equation_text:
        return None
    planning = f"{premise}。由{equation_text}可建立{output}的关系。"
    derivation = f"结合这些已知关系，可以求出{output}。"
    return planning, derivation, "equation_system"


def _pythagorean_local_reasoning(
    *,
    sample: Mapping[str, Any],
    event: Mapping[str, Any],
    details: Mapping[str, Any] | None,
    output: str,
) -> tuple[str, str, str] | None:
    """Render Pythagorean reasoning without doing the numeric calculation."""
    if not details or str(details.get("formula_name") or "") != "pythagorean":
        return None
    target = _length_endpoints(_event_symbol(event))
    metadata = details.get("metadata") or {}
    triangle = tuple(str(item) for item in metadata.get("triangle") or ())
    right = str(metadata.get("right_vertex") or "")
    source_statements = [str(item) for item in details.get("source_statements") or ()]
    if not (len(triangle) == 3 and right in triangle):
        for statement in _construction_statements(sample):
            tokens = statement.split()
            if len(tokens) != 5 or tokens[0] != "perp":
                continue
            first = {tokens[1], tokens[2]}
            second = {tokens[3], tokens[4]}
            shared = first & second
            if len(shared) != 1:
                continue
            right = next(iter(shared))
            left = next(item for item in first if item != right)
            other = next(item for item in second if item != right)
            triangle = (left, right, other)
            source_statements = [statement]
            break
    if len(triangle) != 3 or not right:
        return None
    left, _right, other = triangle
    hypotenuse = {f"LEN__{left}__{other}", f"LEN__{other}__{left}"}
    if target is not None and {f"LEN__{target[0]}__{target[1]}"}.isdisjoint(hypotenuse):
        return None
    leg_symbols = (
        f"LEN__{left}__{right}",
        f"LEN__{right}__{other}",
    )
    construction_constants = _construction_length_constants(sample)
    known = [
        f"{_math_symbol(symbol)}={construction_constants[symbol]}"
        if symbol in construction_constants
        else _math_symbol(symbol)
        for symbol in leg_symbols
    ]
    relation = _semantic_equation_display(details.get("equation")) or _equation_display(
        details.get("equation")
    )
    relation = relation.replace(" + ", "+")
    if not relation:
        relation = (
            f"{_math_symbol(_event_symbol(event))}²="
            f"{_math_symbol(leg_symbols[0])}²+{_math_symbol(leg_symbols[1])}²"
        )
    perp_text = next(
        (
            display_statement(statement).replace(" ⟂ ", "⊥")
            for statement in source_statements
            if statement.startswith("perp ")
        ),
        "",
    )
    triangle_text = "".join(item.upper() for item in triangle)
    premise = f"已知{_clause_join(known)}"
    if perp_text:
        premise += f"，且{perp_text}"
    target_label = _math_symbol(_event_symbol(event))
    planning = (
        f"{premise}。在直角三角形{triangle_text}中，由勾股定理{relation}，"
        f"因此可以得到线段 {target_label} 的长度。"
    )
    # Deliberately leave the numerical evaluation to the downstream model.
    return planning, "", "pythagorean_geometry"


def _affine_local_reasoning(
    *,
    event: Mapping[str, Any],
    output: str,
    fallback_inputs: list[str],
    sample: Mapping[str, Any],
    semantic_details: Mapping[str, Any] | None,
    ddar_bridge: Mapping[str, Any] | None = None,
) -> tuple[str, str, str] | None:
    """Render persisted affine evidence without revealing the target value.

    The result is deliberately an action-level explanation: it names the
    currently usable facts and equations, then says that they determine the
    subgoal.  Numeric values of *inputs* are legitimate known facts; the value
    of the output is never inserted here.
    """
    evidence = _affine_evidence(event)
    if evidence is None:
        return None
    target_symbol = _event_symbol(event)
    known_before = {str(item) for item in event.get("known_names_before") or ()}
    known_symbols = (
        str(item)
        for item in (semantic_details or {}).get("symbols") or ()
        if str(item) != target_symbol and str(item) in known_before
    )
    known = _known_input_text(
        evidence,
        fallback_inputs,
        known_symbols=known_symbols,
        known_values=_construction_length_constants(sample),
        allowed_value_symbols=_construction_length_constants(sample),
    )
    midpoint_semantic = bool(
        semantic_details
        and str(semantic_details.get("formula_name") or "") == "global_coll_between_numeric"
        and any(
            str(item).startswith("midp ")
            for item in semantic_details.get("source_statements") or ()
        )
    )
    if ddar_bridge is not None and not midpoint_semantic:
        facts = _clause_join(known)
        premise = f"当前已知{facts}。" if facts else ""
        planning = premise + str(ddar_bridge.get("text") or "")
        derivation = f"因此可以求出{output}。"
        return planning, derivation, "ddar_geometry"
    structural_facts: list[str] = []
    equations: list[str] = []
    formula_name = str((semantic_details or {}).get("formula_name") or "")
    semantic_relation = _semantic_equation_display(
        (semantic_details or {}).get("equation")
    )
    if (
        formula_name in {"length_affine", "length_affine_linearization"}
        and _contains_numeric_literal(semantic_relation)
    ):
        semantic_relation = ""
    if semantic_relation:
        equations.append(semantic_relation)
    if semantic_details:
        metadata = semantic_details.get("metadata") or {}
        if formula_name != "global_coll_between_numeric":
            structural_facts.extend(
                display_statement(item)
                for item in semantic_details.get("source_statements") or ()
                if not str(item).startswith("length_affine ")
            )
        if formula_name == "global_coll_between_numeric":
            left = str(metadata.get("left") or "").upper()
            middle = str(metadata.get("middle") or "").upper()
            right = str(metadata.get("right") or "").upper()
            midpoint_text = next(
                (
                    str(item)
                    for item in semantic_details.get("source_statements") or ()
                    if str(item).startswith("midp ")
                ),
                "",
            )
            if midpoint_text:
                midpoint_tokens = midpoint_text.split()
                if len(midpoint_tokens) == 4:
                    point, segment_left, segment_right = (
                        item.upper() for item in midpoint_tokens[1:]
                    )
                    structural_facts.append(
                        f"{point}是{segment_left}{segment_right}的中点，因此"
                        f"{segment_left}{point}={point}{segment_right}，且"
                        f"{segment_left}、{point}、{segment_right}三点共线"
                    )
            elif left and middle and right:
                structural_facts.append(
                    f"{left}、{middle}、{right}三点共线且{middle}位于{left}{right}上"
                )
    if not semantic_relation:
        for fact in evidence.get("relative_facts") or ():
            if not isinstance(fact, Mapping):
                continue
            structural_facts.extend(display_statement(item) for item in fact.get("support_statements") or ())
            source_equation = _equation_display(fact.get("source_equation"))
            if source_equation and not (
                formula_name in {"length_affine", "length_affine_linearization"}
                and _contains_numeric_literal(source_equation)
            ):
                equations.append(source_equation)
        for row in evidence.get("equations") or ():
            if not isinstance(row, Mapping):
                continue
            equation = _equation_display(row.get("equation"))
            if equation and not (
                formula_name in {"length_affine", "length_affine_linearization"}
                and _contains_numeric_literal(equation)
            ):
                equations.append(equation)
    structural_facts = list(dict.fromkeys(item for item in structural_facts if item))
    equations = list(dict.fromkeys(item for item in equations if item))
    facts = _clause_join(known)
    bridge = _angle_bisector_bridge_text(
        sample,
        semantic_relation,
        known,
        output,
    ) if semantic_relation else None
    if bridge is not None:
        return bridge[0], bridge[1], "semantic_geometry"
    structure_text = _clause_join(structural_facts)
    premise = (
        f"当前已知{facts}" + (f"，且{structure_text}" if structure_text else "")
        if facts else f"当前条件中已有{structure_text}" if structure_text else "当前已有题设给出的相关事实"
    )
    equation_text = _clause_join(equations, separator="；")
    if equation_text:
        relation_structure = ""
        if semantic_relation:
            relation_structure = _parallelogram_relation_text(sample, semantic_relation) or ""
        if relation_structure:
            planning = f"{premise}。{relation_structure}，可建立{output}的关系。"
        else:
            planning = f"{premise}。可利用{equation_text}建立{output}的关系。"
        derivation = f"由这些已知关系联立，可以求出{output}。"
        return planning, derivation, "equation_system"
    # A newly generated event should normally have equations.  Retain a
    # neutral fallback for interrupted/legacy traces, without the former
    # meta-claim that evidence is insufficient.
    return None


def _formula_details(sample: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect serialised FormulaInstance objects retained in candidate debug."""
    found: dict[str, dict[str, Any]] = {}
    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            formula_id = value.get("formula_id")
            if formula_id and "formula_name" in value:
                found[str(formula_id)] = dict(value)
            for child in value.values(): walk(child)
        elif isinstance(value, list):
            for child in value: walk(child)
    raw = sample.get("raw_candidate") or {}
    if isinstance(raw, Mapping): walk(raw.get("discovery_debug") or {})
    return found


def _formula_conditions(details: Mapping[str, Any] | None) -> list[str]:
    if not details:
        return []
    return [display_statement(item) for item in details.get("source_statements") or ()]


def _right_triangle_template_prefix(details: Mapping[str, Any] | None) -> str:
    """Render only facts stored by the FormulaInstance; never infer a triangle."""
    if not details:
        return ""
    metadata = details.get("metadata") or {}
    triangle = metadata.get("triangle")
    right_vertex = metadata.get("right_vertex")
    symbols = [str(item) for item in details.get("symbols") or ()]
    trig = next((item for item in symbols if item.startswith(("SIN__", "COS__", "TAN__"))), "")
    parts = trig.split("__")
    angle = f"∠{parts[1]}{parts[2]}{parts[3]}" if len(parts) == 4 else "该锐角"
    if isinstance(triangle, list) and len(triangle) == 3 and right_vertex:
        name = "".join(str(item).upper() for item in triangle)
        return f"在直角三角形△{name}中（{str(right_vertex).upper()}为直角），已知{angle}。"
    return f"在相应的直角三角形中，已知{angle}。"


def _right_triangle_local_reasoning(
    *,
    details: Mapping[str, Any] | None,
    formula_kind: str,
    output: str,
    input_display: list[str],
) -> tuple[str, str] | None:
    if not details:
        return None
    metadata = details.get("metadata") or {}
    triangle = metadata.get("triangle")
    right = metadata.get("right_vertex")
    acute = metadata.get("acute_vertex")
    if not (isinstance(triangle, list) and len(triangle) == 3 and right in triangle and acute in triangle and right != acute):
        return None
    opposite = next(item for item in triangle if item not in {right, acute})
    segment = lambda left, right_: f"{str(left).upper()}{str(right_).upper()}"
    angle = f"∠{str(opposite).upper()}{str(acute).upper()}{str(right).upper()}"
    adjacent, opposite_side, hypotenuse = segment(acute, right), segment(opposite, right), segment(acute, opposite)
    if formula_kind == "right_triangle_cos":
        relation = f"cos{angle}={adjacent}/{hypotenuse}"
        role_text = f"{adjacent}是{angle}的邻边，{hypotenuse}是斜边"
    elif formula_kind == "right_triangle_tan":
        relation = f"tan{angle}={opposite_side}/{adjacent}"
        role_text = f"{opposite_side}是{angle}的对边，{adjacent}是邻边"
    elif formula_kind == "right_triangle_sin":
        relation = f"sin{angle}={opposite_side}/{hypotenuse}"
        role_text = f"{opposite_side}是{angle}的对边，{hypotenuse}是斜边"
    else:
        return None
    planning = f"为求{output}，在直角三角形△{''.join(str(item).upper() for item in triangle)}中，{role_text}。根据{relation}，可建立{output}的关系。"
    non_trig_inputs = [
        item for item in input_display
        if not item.startswith(("sin∠", "cos∠", "tan∠"))
    ]
    given = _join(non_trig_inputs)
    derivation = f"{given}和{angle}均已知后，由{relation}可确定{output}。" if given else f"{angle}已知后，由{relation}可确定{output}。"
    return planning, derivation


def _formula_symbol_for_goal(goal: Any) -> str:
    """Map a compute goal to the serialized symbol used in FormulaInstance."""

    tokens = str(goal or "").split()
    if len(tokens) == 3 and tokens[0] == "lcompute":
        return f"LEN__{tokens[1]}__{tokens[2]}"
    if len(tokens) == 4 and tokens[0] == "angle3_compute":
        return f"ANG3__{tokens[1]}__{tokens[2]}__{tokens[3]}"
    if len(tokens) == 4 and tokens[0] in {"sin_compute", "cos_compute", "tan_compute"}:
        return f"{tokens[0].split('_', 1)[0].upper()}__{'__'.join(tokens[1:])}"
    if len(tokens) >= 3 and tokens[0] == "scompute":
        return f"AREA__{'__'.join(tokens[1:])}"
    return ""


def _formula_triangle_text(details: Mapping[str, Any] | None) -> str:
    metadata = details.get("metadata") if isinstance(details, Mapping) else None
    triangle = metadata.get("triangle") if isinstance(metadata, Mapping) else None
    if isinstance(triangle, (list, tuple)) and len(triangle) == 3:
        return "△" + "".join(str(item).upper() for item in triangle)
    # ``triangle_sum`` is an Angle3-system formula and historically stores its
    # three vertices in the formula id rather than in FormulaInstance.metadata.
    # Recovering it here avoids the unhelpful "相应三角形" in otherwise fully
    # specified angle-sum explanations.
    formula_id = str((details or {}).get("formula_id") or "")
    match = re.search(r"triangle_sum::([^|:]+)\|([^|:]+)\|([^|:]+)", formula_id)
    if match:
        return "△" + "".join(item.upper() for item in match.groups())
    return "相应三角形"


def _construction_angle_leaf_reasoning(
    *,
    goal: str,
    equation: str,
    sample: Mapping[str, Any] | None,
) -> str:
    """Recover a compact DSL-level explanation for a direct angle value.

    Angle closure deliberately represents a derived numeric angle as an
    ``angle3_const``.  That is suitable for algebra, but its immediate source
    statement often becomes the synthetic ``angle3_const`` itself.  Before
    falling back to a generic angle-fact template, inspect the original DSL
    for two replay-safe cases: a perpendicular pair that forms the target
    angle, and a same-ray alias of a stated angle constant.  This keeps the
    wording faithful to the actual geometric input without expanding either
    fact into extra teaching-chain nodes.
    """

    if sample is None:
        return ""
    goal_tokens = str(goal or "").split()
    if len(goal_tokens) != 4 or goal_tokens[0] != "angle3_compute":
        return ""
    first, vertex, third = (item.lower() for item in goal_tokens[1:])
    raw = str(
        sample.get("construction_dsl")
        or (
            (sample.get("raw_candidate") or {}).get("construction_dsl")
            if isinstance(sample.get("raw_candidate"), Mapping)
            else ""
        )
        or ""
    )
    if not raw:
        return ""

    statements: list[list[str]] = []
    coordinates: dict[str, tuple[float, float]] = {}
    for fragment in raw.split(";"):
        text = fragment.strip()
        coordinate = re.match(
            r"^([A-Za-z0-9]+)@([-+0-9.eE]+)_([-+0-9.eE]+)\s*=",
            text,
        )
        if coordinate:
            try:
                coordinates[coordinate.group(1).lower()] = (
                    float(coordinate.group(2)),
                    float(coordinate.group(3)),
                )
            except ValueError:
                pass
            continue
        tokens = text.split()
        if tokens[:1] == ["assume"]:
            tokens = tokens[1:]
        if tokens:
            statements.append([item.lower() for item in tokens])

    target_angle = "∠" + "".join(item.upper() for item in (first, vertex, third))
    equation_text = equation.replace("=", " = ") if equation else ""

    # A perpendicular declaration has exactly the information needed to make
    # the target angle a right angle.  Keep the segment order from the DSL so
    # the explanation can be traced straight back to the question statement.
    target_rays = {frozenset((first, vertex)), frozenset((vertex, third))}
    for tokens in statements:
        if len(tokens) != 5 or tokens[0] != "perp":
            continue
        left = frozenset(tokens[1:3])
        right = frozenset(tokens[3:5])
        if {left, right} != target_rays:
            continue
        left_text = "".join(item.upper() for item in tokens[1:3])
        right_text = "".join(item.upper() for item in tokens[3:5])
        result = equation_text or target_angle
        return f"当前题干中已知{left_text}垂直{right_text}，因此可以得到{result}。"

    def same_ray(ray_end: str, source_end: str) -> bool:
        for tokens in statements:
            if len(tokens) < 4 or tokens[0] != "coll":
                continue
            points = set(tokens[1:])
            if {vertex, ray_end, source_end}.issubset(points):
                # Collinearity alone does not distinguish a same ray from an
                # opposite ray.  The construction coordinates are the same
                # deterministic topology witness used while building this
                # projected instance, so require a positive dot product.
                base = coordinates.get(vertex)
                end = coordinates.get(ray_end)
                source = coordinates.get(source_end)
                if base is None or end is None or source is None:
                    return False
                dot = (end[0] - base[0]) * (source[0] - base[0]) + (
                    (end[1] - base[1]) * (source[1] - base[1])
                )
                return dot > 1e-10
        return False

    # A direct angle constant may be transported through a verified same-ray
    # alias.  Render the stated three-point angle, not DDAR's lower-level
    # line-angle representation, which keeps the reasoning readable.
    for tokens in statements:
        if len(tokens) < 5 or tokens[0] != "angle3_const":
            continue
        source_first, source_vertex, source_third = tokens[1:4]
        if source_first != first or source_vertex != vertex or source_third == third:
            continue
        if not same_ray(third, source_third):
            continue
        value = _angle_value_display(tokens[4].replace("pi", "")) if "pi" in tokens[4] else tokens[4]
        source_angle = "∠" + "".join(item.upper() for item in (source_first, source_vertex, source_third))
        return (
            f"当前题干中已知{source_angle}={value}，而{target_angle}={source_angle}，"
            f"因此可以得到{target_angle} 的度数。"
        )
    return ""


def _formula_trig_symbol(details: Mapping[str, Any] | None, kind: str = "") -> str:
    for symbol in (details or {}).get("symbols") or ():
        text = str(symbol)
        if text.startswith((kind.upper() + "__",) if kind else ("SIN__", "COS__", "TAN__")):
            return _math_symbol(text)
    equation = str((details or {}).get("equation") or "")
    match = re.search(r"(SIN|COS|TAN)__[A-Za-z0-9_]+", equation)
    return _math_symbol(match.group(0)) if match else ""


def _formula_length_symbols(details: Mapping[str, Any] | None) -> list[str]:
    return list(
        dict.fromkeys(
            _math_symbol(item)
            for item in (details or {}).get("symbols") or ()
            if str(item).startswith("LEN__")
        )
    )


def _formula_equation(details: Mapping[str, Any] | None) -> str:
    if not details:
        return ""
    equation = _semantic_equation_display(details.get("equation")) or _equation_display(
        details.get("equation")
    )
    # Angle values in the algebra system are coefficients of pi.  They are
    # intentionally stored as ``1/3`` or ``1`` internally, but exposing those
    # coefficients without the unit makes the teaching text mathematically
    # wrong (for example, ``∠ACB=1/3``).  Only convert equations whose result
    # is an absolute angle value; do not rewrite numeric coefficients such as
    # the ``2`` in a central-angle/inscribed-angle relation.
    formula_name = str(details.get("formula_name") or "")
    if formula_name in {
        "angle3_const",
        "angle3_value",
        "angle3_eq",
        "angle3_supp",
        "triangle_sum",
        "angle3_topology",
    }:
        match = re.fullmatch(
            r"\s*(.*?)\s*=\s*([+-]?\d+(?:/[+-]?\d+)?)\s*",
            equation,
        )
        if match:
            equation = f"{match.group(1)}={_angle_value_display(match.group(2))}"
    return equation


def _trig_alias_local_reasoning(
    *,
    event: Mapping[str, Any],
    output: str,
    support_events: Iterable[Mapping[str, Any]],
) -> tuple[str, str, str] | None:
    """Explain a persisted angle-equality/supplement trig transfer.

    The closure event's witness id is the exact persisted bridge evidence.  It
    is preferable to a generic "symbolic fallback" because it records both
    angles and whether cosine/sine/tangent changes sign under supplementation.
    """

    witness = str(event.get("witness_formula_id") or "")
    if ":trig_alias:" not in witness:
        return None
    match = re.search(
        r"(angle3_(?:eq|supp)\s+[a-z0-9]+\s+[a-z0-9]+\s+[a-z0-9]+\s+"
        r"[a-z0-9]+\s+[a-z0-9]+\s+[a-z0-9]+):trig_alias:"
        r"(?:eq|supp):(?P<kind>sin|cos|tan)$",
        witness,
        re.IGNORECASE,
    )
    if match is None:
        return None
    tokens = match.group(1).split()
    alias_kind = match.group("kind")
    left = "∠" + "".join(item.upper() for item in tokens[1:4])
    right = "∠" + "".join(item.upper() for item in tokens[4:7])
    kind = alias_kind.rsplit(":", 1)[-1].lower()
    trig_name = {"sin": "sin", "cos": "cos", "tan": "tan"}.get(kind)
    if trig_name is None:
        return None
    relation = "相等" if tokens[0] == "angle3_eq" else "互补"
    if tokens[0] == "angle3_eq":
        transfer = f"{trig_name}{left}={trig_name}{right}"
    elif kind == "sin":
        transfer = f"sin{left}=sin{right}"
    elif kind in {"cos", "tan"}:
        transfer = f"{trig_name}{left}=-{trig_name}{right}"
    else:
        transfer = f"{trig_name}{left}与{trig_name}{right}满足相应的补角关系"
    support_names = [
        _math_symbol(_event_symbol(item))
        for item in support_events
        if _event_symbol(item)
    ]
    support_text = f"，并以前一步得到的{_join(support_names)}为参照" if support_names else ""
    planning = (
        f"几何角关系是{left}与{right}{relation}{support_text}。"
        f"由三角函数的{('等角' if relation == '相等' else '补角')}关系可得{transfer}。"
    )
    derivation = f"因此可以得到{output}。"
    return planning, derivation, "trig_alias_geometry"


def _semantic_derived_length_reasoning(
    details: Mapping[str, Any],
    equation: str,
) -> str | None:
    """Render a derived length equality from its DDAR certificate.

    ``length_affine`` is an execution representation and must not be used as
    evidence wording.  This helper reads the semantic origin copied from the
    linearization trace and emits one compact theorem sentence.  It returns
    ``None`` when no auditable provenance is present, allowing the caller to
    avoid claiming that an unverified equality was a premise.
    """

    metadata = details.get("metadata") if isinstance(details, Mapping) else {}
    metadata = metadata if isinstance(metadata, Mapping) else {}
    origin = str(
        metadata.get("semantic_formula_name")
        or metadata.get("semantic_origin")
        or details.get("semantic_origin")
        or ""
    )
    provenance_kind = str(metadata.get("provenance_kind") or "")
    bundle = metadata.get("ddar_proof_bundle")
    if not isinstance(bundle, Mapping):
        bundle = details.get("ddar_proof_bundle")
    if not isinstance(bundle, Mapping):
        bundle = {}

    roots = bundle.get("roots") if isinstance(bundle, Mapping) else ()
    roots = [item for item in roots or () if isinstance(item, Mapping)]
    statements: list[str] = []

    def collect(item: Mapping[str, Any], depth: int = 0) -> None:
        if depth > 8:
            return
        text = " ".join(str(item.get("statement") or "").split())
        if text and text not in statements:
            statements.append(text)
        for child in item.get("premises") or ():
            if isinstance(child, Mapping):
                collect(child, depth + 1)

    for root in roots:
        collect(root)

    def triangle_text(statement: str) -> tuple[str, str] | None:
        tokens = statement.split()
        if len(tokens) >= 7 and tokens[0].lower() in {"contri", "contrir", "simtri", "simtrir"}:
            return (
                "△" + "".join(item.upper() for item in tokens[1:4]),
                "△" + "".join(item.upper() for item in tokens[4:7]),
            )
        return None

    congruent_pair = next(
        (pair for statement in statements if (pair := triangle_text(statement)) and "simtri" not in statement.split()[0].lower()),
        None,
    )
    similar_pair = next(
        (pair for statement in statements if (pair := triangle_text(statement)) and "simtri" in statement.split()[0].lower()),
        None,
    )
    if origin in {"global_contri", "global_contrir"} or congruent_pair is not None:
        if congruent_pair is not None:
            return f"由全等三角形{congruent_pair[0]}与{congruent_pair[1]}的对应边相等，可得{equation}。"
        if provenance_kind == "ddar_derived":
            return f"由DDAR推导的全等三角形对应边关系，可得{equation}。"
    if origin in {"global_simtri", "global_simtrir"} or similar_pair is not None:
        if similar_pair is not None:
            return f"由相似三角形{similar_pair[0]}与{similar_pair[1]}的对应边成比例，可得{equation}。"
        if provenance_kind == "ddar_derived":
            return f"由DDAR推导的相似三角形对应边比例，可得{equation}。"
    if provenance_kind == "ddar_derived" and statements:
        # Keep a derived fact explicitly marked as such when its DDAR rule is
        # not yet mapped to a specialized Chinese template.
        root_text = display_statement(statements[0])
        if root_text:
            return f"由DDAR推导得到{root_text}，可得{equation}。"
    return None


def _formula_application_teaching_reasoning(
    *,
    details: Mapping[str, Any] | None,
    goal: str,
    output: str,
    input_display: list[str],
    sample: Mapping[str, Any] | None = None,
) -> tuple[str, str, str] | None:
    """Render a formula with its persisted geometric roles, without solving."""

    if not details:
        return None
    formula_name = str(details.get("formula_name") or "")
    triangle = _formula_triangle_text(details)
    source_facts = list(
        dict.fromkeys(
            display_statement(item)
            for item in details.get("source_statements") or ()
            if display_statement(item)
        )
    )
    structure = f"几何条件为{_join(source_facts)}" if source_facts else ""
    known = _join(input_display)

    def right_angle_origin() -> str:
        """Recover the diameter explanation when the DSL explicitly has it."""

        if sample is None:
            return ""
        raw = str(
            sample.get("construction_dsl")
            or (
                (sample.get("raw_candidate") or {}).get("construction_dsl")
                if isinstance(sample.get("raw_candidate"), Mapping)
                else ""
            )
            or ""
        )
        metadata = details.get("metadata") if isinstance(details, Mapping) else {}
        right_vertex = str((metadata or {}).get("right_vertex") or "").lower()
        if not raw or not right_vertex:
            return ""
        circles: list[tuple[str, list[str]]] = []
        collinear: list[set[str]] = []
        for statement in raw.split(";"):
            tokens = statement.strip().split()
            if tokens and tokens[0] == "assume":
                tokens = tokens[1:]
            if len(tokens) >= 4 and tokens[0] == "circle":
                circles.append((tokens[1].lower(), [item.lower() for item in tokens[2:]]))
            elif len(tokens) >= 4 and tokens[0] == "coll":
                collinear.append({item.lower() for item in tokens[1:]})
        for center, points in circles:
            if right_vertex not in points:
                continue
            for line in collinear:
                diameter = [point for point in points if point != right_vertex and point in line]
                if center in line and len(diameter) >= 2:
                    first, second = diameter[:2]
                    return (
                        f"又因{first.upper()}、{center.upper()}、{second.upper()}共线，"
                        f"且{first.upper()}、{second.upper()}、{right_vertex.upper()}在同一圆上，"
                        f"{first.upper()}{second.upper()}为直径，故∠{first.upper()}{right_vertex.upper()}{second.upper()}=π/2"
                    )
        return ""

    if formula_name == "angle_system_replay_closure":
        metadata = details.get("metadata") or {}
        if metadata.get("teaching_strategy") == "rectangle_diagonal_angle":
            points = tuple(str(item).upper() for item in metadata.get("rectangle_points") or ())
            if len(points) == 4:
                a, b, c, d = points
                known_angle = "∠" + "".join(
                    str(item).upper()
                    for item in str(metadata.get("known_angle_goal") or "").split()[1:]
                )
                known_clause = f"已求得{known_angle}的度数"
                return (
                    f"在矩形{a}{b}{c}{d}中，∠{a}{b}{c}=π/2。结合{known_clause}，"
                    f"由△{a}{b}{c}的内角和可确定∠{b}{a}{c}；又因{a}{b}∥{c}{d}，"
                    f"可得∠{a}{c}{d}=∠{b}{a}{c}。",
                    f"因此可以确定{output}。",
                    "rectangle_diagonal_angle_replay",
                )
        known_clause = f"当前已知{known}。" if known else ""
        return (
            known_clause + "结合题设直接给出的同域角度关系，可在角度系统中联立求解。",
            f"因此可以确定{output}。",
            "angle_system_replay",
        )

    if formula_name in {"right_triangle_sin", "right_triangle_cos", "right_triangle_tan"}:
        metadata = details.get("metadata") or {}
        right = str(metadata.get("right_vertex") or "").upper()
        kind_text = {
            "right_triangle_sin": "正弦",
            "right_triangle_cos": "余弦",
            "right_triangle_tan": "正切",
        }[formula_name]
        equation = _formula_equation(details)
        premise = f"在{triangle}中，已知{known}" if known else f"在{triangle}中"
        if right:
            premise += f"，{right}为直角"
        origin = right_angle_origin()
        planning = f"{premise}。{origin+'。' if origin else ''}{structure+'。' if structure else ''}由直角三角形的{kind_text}定义"
        planning += f"可建立{equation}" if equation else "可建立相应的边角关系"
        planning += "。"
        return planning, f"结合这些已知关系，可以确定{output}。", f"{formula_name}_teaching"

    if formula_name == "law_of_cosines":
        equation = _formula_equation(details)
        premise = f"在{triangle}中，已知{known}" if known else f"在{triangle}中"
        planning = f"{premise}。{structure+'。' if structure else ''}由余弦定理"
        if equation:
            planning += f"可建立{equation}"
        else:
            planning += f"可建立与{output}有关的边角关系"
        planning += "。"
        return planning, f"这些量齐备后，可以确定{output}。", "law_of_cosines_teaching"

    if formula_name == "law_of_sines":
        equation = _formula_equation(details)
        premise = f"在{triangle}中，已知{known}" if known else f"在{triangle}中"
        planning = f"{premise}。{structure+'。' if structure else ''}由正弦定理"
        if equation:
            planning += f"可建立{equation}"
        else:
            planning += f"可建立与{output}有关的边角比例关系"
        planning += "。"
        return planning, f"这些量齐备后，可以确定{output}。", "law_of_sines_teaching"

    if formula_name in {"rectangle_area", "square_area"}:
        metadata = details.get("metadata") or {}
        shape = str(metadata.get("output_shape") or ("square" if formula_name == "square_area" else "rectangle")).lower()
        points = metadata.get("points") or ()
        figure = "".join(str(item).upper() for item in points) if points else "相应图形"
        shape_name = "正方形" if shape == "square" else "矩形"
        equation = _formula_equation(details)
        premise = f"在{shape_name}{figure}中，已知{known}" if known else f"在{shape_name}{figure}中"
        fact_text = f"题干记录了{_join(source_facts)}。" if source_facts else ""
        planning = f"{premise}。{fact_text}由{shape_name}面积公式"
        planning += f"可建立{equation}" if equation else "可建立相邻两边乘积（正方形为边长平方）的面积关系"
        planning += "。"
        return planning, f"这些量齐备后，可以确定{output}。", f"{formula_name}_teaching"

    if formula_name == "regular_polygon_area":
        metadata = details.get("metadata") or {}
        points = tuple(str(item).upper() for item in metadata.get("points") or ())
        figure = "".join(points) or "相应图形"
        if len(points) == 3:
            shape_name = "正三角形"
            relation = "S=√3/4·边长²"
        else:
            shape_name = f"正{len(points)}边形" if points else "正多边形"
            relation = "正多边形的边长面积公式"
        premise = f"{shape_name}{figure}中，已知{known}" if known else f"已知{figure}是{shape_name}"
        planning = f"{premise}。由{shape_name}的面积公式{relation}，可以建立面积关系。"
        return planning, f"因此可以确定{shape_name}{figure}的面积。", "regular_polygon_area_teaching"

    if formula_name in {"quadrilateral_area_split", "polygon_area_split"}:
        metadata = details.get("metadata") or {}
        points = tuple(str(item).upper() for item in metadata.get("points") or ())
        figure = "".join(points) or "相应多边形"
        input_triangles: list[tuple[str, ...]] = []
        # ``input_display`` is intentionally prose-oriented; recover the exact
        # triangle names from the persisted formula symbols instead.
        for symbol in details.get("symbols") or ():
            parts = str(symbol).split("__")
            if len(parts) == 5 and parts[:2] == ["AREA", "triangle"]:
                input_triangles.append(tuple(item.upper() for item in parts[2:5]))
        triangle_names = ["△" + "".join(item) for item in input_triangles]
        shared = (
            [point for point in input_triangles[0] if point in input_triangles[1]]
            if len(input_triangles) >= 2
            else []
        )
        diagonal = "".join(shared) if len(shared) == 2 else "一条对角线"
        split_text = _join(triangle_names) or "两个三角形"
        planning = (
            f"沿对角线{diagonal}将四边形{figure}分成{split_text}。"
            f"当前已知这两个三角形的面积，所以四边形{figure}的面积等于它们的面积之和。"
        )
        return planning, f"因此可以确定四边形{figure}的面积。", "quadrilateral_area_split_teaching"

    if formula_name == "heron_area":
        sides = _formula_length_symbols(details)
        side_text = _join(sides) or known
        planning = f"在{triangle}中，已知{side_text}。由海伦公式可根据三边长度建立面积关系。"
        return planning, f"这些边长齐备后，可以确定{output}。", "heron_area_teaching"

    if formula_name in {"pythagorean", "right_triangle_pythagorean_from_angle"}:
        metadata = details.get("metadata") or {}
        vertices = metadata.get("triangle")
        if not (isinstance(vertices, (list, tuple)) and len(vertices) == 3):
            vertex = str(metadata.get("vertex") or "")
            left = str(metadata.get("left") or "")
            right = str(metadata.get("right") or "")
            vertices = sorted((vertex, left, right)) if vertex and left and right else []
        triangle_name = "△" + "".join(str(item).upper() for item in vertices) if len(vertices) == 3 else triangle
        equation = _formula_equation(details)
        right_angle = str(metadata.get("right_angle_symbol") or "")
        perp_facts = [item for item in source_facts if "⊥" in item]
        premise = f"在{triangle_name}中，已知{known}" if known else f"在{triangle_name}中"
        if right_angle:
            angle_tokens = right_angle.split("__")
            if len(angle_tokens) == 4:
                premise += f"，∠{''.join(item.upper() for item in angle_tokens[1:])}为直角"
        elif all(str(metadata.get(key) or "") for key in ("vertex", "left", "right")):
            vertex = str(metadata.get("vertex")).upper()
            left = str(metadata.get("left")).upper()
            right = str(metadata.get("right")).upper()
            premise += f"，且{left}{vertex}⊥{right}{vertex}"
        elif perp_facts:
            premise += f"，且{_join(perp_facts)}"
        if structure:
            premise += f"。{structure}"
        planning = f"{premise}。由勾股定理"
        planning += f"可建立{equation}" if equation else "可建立斜边平方等于两直角边平方和的关系"
        planning += "。"
        return planning, f"结合这些已知关系，可以确定{output}。", f"{formula_name}_teaching"

    if formula_name in {
        "global_circle_central_inscribed_minor",
        "global_circle_central_inscribed_major",
    }:
        # The affine closure stores this as (central angle) = 2 *
        # (inscribed angle).  Recover the named chord and circle centre from
        # the persisted symbols/DSL facts so the teaching text describes the
        # actual circle theorem instead of exposing an opaque residual.
        angle_symbols = [
            str(symbol)
            for symbol in details.get("symbols") or ()
            if str(symbol).startswith(("ANG3__", "ANGLE3__"))
        ]

        def angle_parts(symbol: str) -> tuple[str, str, str] | None:
            parts = symbol.split("__")
            if len(parts) == 4 and parts[0] in {"ANG3", "ANGLE3"}:
                return tuple(item.upper() for item in parts[1:4])
            return None

        centre = ""
        for statement in details.get("source_statements") or ():
            tokens = str(statement).replace("[", " ").replace("]", " ").replace(",", " ").split()
            if tokens and tokens[0].lower() == "circle" and len(tokens) >= 2:
                centre = tokens[1].upper()
                break
        parsed = [item for item in (angle_parts(symbol) for symbol in angle_symbols) if item]
        central = next((item for item in parsed if centre and item[1] == centre), None)
        inscribed = next((item for item in parsed if item != central), None)
        if central is not None and inscribed is not None:
            chord = f"{central[0]}{central[2]}"
            planning = (
                f"点{central[0]}、{inscribed[1]}、{central[2]}在以{centre}为圆心的同一圆上。"
                f"∠{''.join(central)}是弦{chord}所对的圆心角，"
                f"∠{''.join(inscribed)}是同弦所对的圆周角，"
                f"因此∠{''.join(central)}=2∠{''.join(inscribed)}。"
            )
        else:
            equation = _formula_equation(details)
            premise = f"当前已知{known}。" if known else "由同圆中的圆心角与圆周角关系，"
            planning = premise + (
                f"可以建立{equation}。" if equation else "可以建立相应的角度倍数关系。"
            )
        return planning, f"因此可以确定{output}。", "circle_central_inscribed_angle_teaching"

    if formula_name in {"length_affine", "length_affine_linearization", "global_coll_between_numeric"}:
        equation = _formula_equation(details)
        if formula_name in {"length_affine", "length_affine_linearization"} and _contains_numeric_literal(equation):
            # A residual such as ``AP-2√3=0`` is a solver result, not a
            # geometric premise.  Keep the teaching text at the relation
            # level and never expose that computed value.
            equation = ""
        if formula_name == "global_coll_between_numeric":
            metadata = details.get("metadata") or {}
            teaching_system = metadata.get("teaching_equation_system")
            if isinstance(teaching_system, Mapping):
                statement = str(teaching_system.get("source_statement") or "")
                tokens = statement.split()
                if len(tokens) == 4 and tokens[0].lower() == "midp":
                    middle, left, right = (item.upper() for item in tokens[1:4])
                    whole = left + right
                    first = left + middle
                    second = right + middle
                    premise = f"当前已知{known}，且" if known else "已知"
                    planning = (
                        f"{premise}{middle}是{whole}的中点，所以{first}={second}，"
                        f"且{whole}={first}+{second}。"
                    )
                    return planning, f"由这两个关系可以确定{output}。", "midpoint_equation_system_teaching"
            line = metadata.get("line_group") or ()
            middle = str(metadata.get("middle") or "").upper()
            if len(line) == 3 and middle:
                line_text = "、".join(str(item).upper() for item in line)
                structure = f"{line_text}三点共线，且{middle}位于两端点之间"
        semantic_metadata = details.get("metadata") if isinstance(details, Mapping) else {}
        semantic_equation = (
            semantic_metadata.get("semantic_equation")
            if isinstance(semantic_metadata, Mapping)
            else None
        )
        semantic_relation = _semantic_equation_display(semantic_equation) or equation
        derived_text = _semantic_derived_length_reasoning(details, semantic_relation)
        if derived_text:
            premise = f"当前已知{known}。" if known else ""
            return (
                f"{premise}{derived_text}",
                f"结合这条长度关系，可以确定{output}。",
                "ddar_derived_length_teaching",
            )
        premise = f"当前已知{known}。" if known else ""
        if equation:
            planning = f"{premise}由长度关系{equation}可以建立相应的方程。"
        else:
            planning = f"{premise}由题设中的线段关系可以建立与{output}对应的方程。"
        if source_facts:
            planning += f"相关几何事实为{_join(source_facts)}。"
        if formula_name == "global_coll_between_numeric" and structure:
            planning += f"根据{structure}，可以使用这条关系。"
        return planning, f"结合这组线段关系，可以确定{output}。", f"{formula_name}_teaching"

    if formula_name in {"global_contri", "global_contrir", "global_simtri", "global_simtrir"}:
        equation = _formula_equation(details)
        premise = f"当前已知{known}。" if known else "当前已有相关线段长度。"
        relation_fact = _join(source_facts)
        if formula_name in {"global_simtri", "global_simtrir"}:
            if relation_fact:
                planning = f"{premise}由{relation_fact}可知两个三角形对应边成比例，可建立{equation or '相应的边长比例关系'}。"
            else:
                planning = f"{premise}由相似三角形的对应边成比例，可建立{equation or '相应的边长比例关系'}。"
            template = f"{formula_name}_teaching"
        else:
            if relation_fact:
                planning = f"{premise}由{relation_fact}和对应三角形的边对应关系，可得{equation or '相应的线段相等关系'}。"
            else:
                planning = f"{premise}由两个三角形的对应边关系，可得{equation or '相应的线段相等关系'}。"
            template = f"{formula_name}_teaching"
        return planning, f"结合这条几何关系，可以确定{output}。", template

    if formula_name == "global_right_triangle_altitude_geometric_mean":
        metadata = details.get("metadata") or {}
        vertex = str(metadata.get("vertex") or "").upper()
        foot = str(metadata.get("foot") or "").upper()
        hypotenuse = "".join(str(item).upper() for item in metadata.get("hypotenuse") or ())
        equation = _formula_equation(details)
        premise = f"当前已知{known}。" if known else "当前已有直角三角形中的相关线段。"
        source_text = f"由{_join(source_facts)}可知。" if source_facts else ""
        triangle_text = f"直角三角形{vertex}{hypotenuse}" if vertex and hypotenuse else "相应的直角三角形"
        planning = (
            f"{premise}{source_text}{triangle_text}中，{foot}是斜边上的高的垂足，"
            f"由直角三角形斜边高的比例关系可建立{equation or '高的平方等于斜边两段乘积'}。"
        )
        return planning, f"结合这条几何关系，可以确定{output}。", "right_triangle_altitude_geometric_mean_teaching"

    if formula_name == "trig_alias":
        equation = _formula_equation(details)
        metadata = details.get("metadata") or {}
        bridge = str(metadata.get("bridge_witness_formula_id") or details.get("formula_id") or "")
        match = re.search(
            r"(angle3_(?:eq|supp)\s+[a-z0-9]+\s+[a-z0-9]+\s+[a-z0-9]+\s+"
            r"[a-z0-9]+\s+[a-z0-9]+\s+[a-z0-9]+)",
            bridge,
            re.IGNORECASE,
        )
        angle_fact = display_statement(match.group(1)) if match else ""
        premise = f"当前已知{known}。" if known else "当前已有相关的角度关系。"
        if angle_fact and equation:
            planning = f"{premise}由{angle_fact}，根据相等角或互补角的三角函数关系，可建立{equation}。"
        elif angle_fact:
            planning = f"{premise}由{angle_fact}和相应的三角函数关系，可以建立与{output}对应的关系。"
        elif equation:
            planning = f"{premise}由三角函数关系{equation}可以建立相应关系。"
        else:
            return None
        return planning, f"结合这条角度关系，可以确定{output}。", "trig_alias_teaching"

    if formula_name == "global_parallel_transversal_similarity":
        metadata = details.get("metadata") or {}
        midpoints = [str(item).upper() for item in metadata.get("midpoints") or ()]
        sides = metadata.get("midpoint_sides") or ()
        base = "".join(str(item).upper() for item in metadata.get("base") or ())
        target_label = "".join(str(item).upper() for item in metadata.get("target") or ())
        if len(midpoints) == 2 and len(sides) == 2 and base and target_label:
            side_text = "、".join(
                f"{midpoint}是{''.join(str(item).upper() for item in side)}的中点"
                for midpoint, side in zip(midpoints, sides)
            )
            premise = f"当前已知{known}。" if known else "当前已知前面各层得到的相关线段长度。"
            planning = (
                f"{premise}{side_text}。连接这两个中点所得的{target_label}平行于{base}，"
                f"且{base}=2·{target_label}，所以可以由中点关系确定{output}。"
            )
            return planning, f"结合这条中点线关系，可以确定{output}。", "midpoint_segment_similarity_teaching"
        if source_facts:
            planning = f"当前已知{known}。" if known else "当前已有前面各层得到的相关量。"
            equation = _formula_equation(details)
            planning += f"由{_join(source_facts)}和中点关系，可知连接两个中点所得线段与{equation or '相应的线段'}存在比例关系。"
            return planning, f"结合这条中点线关系，可以确定{output}。", "parallel_transversal_evidence_teaching"
        return None

    if formula_name == "minimal_equation_system":
        metadata = details.get("metadata") or {}
        source_names = []
        for formula_id in metadata.get("source_formula_ids") or ():
            name = _formula_name(formula_id)
            label = formula_display(formula_id)
            if name and label not in source_names:
                source_names.append(label)
        source_text = _join(source_names) or "已知的几何关系"
        premise = f"当前已知{known}。" if known else "当前已有相关量。"
        planning = f"{premise}由{source_text}整理出关于{output}的长度关系。"
        return planning, f"结合这组关系，可以确定{output}。", "minimal_equation_system_teaching"

    if formula_name in {"parallelogram_area_sine", "rhombus_area_sine", "parallelogram_area_height"}:
        metadata = details.get("metadata") or {}
        points = metadata.get("points") or ()
        shape = str(metadata.get("shape") or metadata.get("output_shape") or "")
        shape_name = {"parallelogram": "平行四边形", "rhombus": "菱形"}.get(shape, shape)
        figure = "".join(str(item).upper() for item in points) if points else "相应图形"
        if formula_name == "parallelogram_area_height":
            base = "".join(str(item).upper() for item in metadata.get("base") or ())
            height = "".join(str(item).upper() for item in metadata.get("height") or ())
            relation = f"S（{figure}）={base}·{height}" if base and height else "底·高"
            method = "平行四边形的底乘高面积公式"
        else:
            lengths = _formula_length_symbols(details)
            trig = _formula_trig_symbol(details, "sin")
            relation = f"S（{figure}）={('·'.join(lengths)+'·' if lengths else '')}{trig}" if trig else "两边与夹角正弦的乘积"
            method = f"{shape_name}的两边及夹角面积公式"
        premise = f"在{shape_name}{figure}中，已知{known}" if known else f"在{shape_name}{figure}中"
        if source_facts:
            premise += f"。{structure}"
        planning = f"{premise}。由{method}可建立{relation}。"
        return planning, f"这些量齐备后，可以确定{output}。", f"{formula_name}_teaching"

    if formula_name == "global_circle_radius":
        equation = _formula_equation(details)
        premise = f"当前已知{known}。" if known else "当前已知相关圆的几何条件。"
        planning = f"{premise}{structure+'。' if structure else ''}同一圆的半径相等"
        planning += f"，可建立{equation}" if equation else "，可建立圆心到各点的半径相等关系"
        planning += "。"
        return planning, f"结合这个圆的等半径关系，可以确定{output}。", "global_circle_radius_teaching"

    if formula_name == "angle3_eq":
        metadata = details.get("metadata") or {}
        bundle = metadata.get("structural_proof_bundle") if isinstance(metadata, Mapping) else None
        relation_kind = str(bundle.get("relation_kind") or "") if isinstance(bundle, Mapping) else ""
        equation = _formula_equation(details)
        premise = f"当前已知{known}。" if known else "当前已知前面步骤物化的相关角度。"
        if relation_kind == "topology_angle_alias":
            planning = (
                f"{premise}由已验证的角相等关系，并利用同向射线替换不改变三点角，"
                f"可得{equation or '目标角与已知角相等'}。"
            )
            return planning, f"因此可以确定{output}。", "compressed_topology_angle_alias"
        if relation_kind == "theorem_angle_equality":
            planning = (
                f"{premise}由已验证的几何定理得到角相等关系"
                f"{equation or ''}。"
            )
            return planning, f"因此可以确定{output}。", "compressed_theorem_angle_equality"
        planning = f"{premise}由已验证的角度关系"
        planning += f"可得到{equation}" if equation else f"可得到与{output}对应的角度关系"
        planning += "。"
        return planning, f"因此可以得到{output}。", "angle3_eq_teaching"

    if formula_name in {"angle3_const", "angle3_value", "angle3_supp"}:
        equation = _formula_equation(details)
        construction_explanation = _construction_angle_leaf_reasoning(
            goal=goal,
            equation=equation,
            sample=sample,
        )
        if construction_explanation:
            return construction_explanation, "", "angle3_dsl_geometry_leaf"
        premise = f"当前已知{known}。" if known else "当前已有相关的角度事实。"
        planning = f"{premise}{structure+'。' if structure else ''}由这些角度事实"
        planning += f"可得到{equation}" if equation else f"可得到与{output}对应的角度关系"
        planning += "。"
        return planning, f"因此可以得到{output}。", "angle3_fact_teaching"

    if formula_name == "triangle_area_sine":
        sides = _formula_length_symbols(details)
        trig = _formula_trig_symbol(details, "sin")
        side_text = _join(sides) or known
        relation = f"S{triangle}={('·'.join(sides)+'·' if sides else '')}{trig}/2"
        planning = f"在{triangle}中，已知{side_text}"
        if trig:
            planning += f"以及{trig}"
        planning += f"。由三角形面积公式{relation}，可以建立面积关系。"
        return planning, f"这些量齐备后，可以确定{output}。", "triangle_area_sine_teaching"

    if formula_name == "triangle_area_base_height":
        sides = _formula_length_symbols(details)
        planning = f"在{triangle}中，已知{known or _join(sides)}。由底乘高除以二的三角形面积公式，可以建立面积关系。"
        return planning, f"底和高齐备后，可以确定{output}。", "triangle_area_base_height_teaching"

    if formula_name == "triangle_sum":
        equation = _formula_equation(details)
        triangle_name = triangle[1:] if triangle.startswith("△") else triangle
        triangle_text = f"三角形{triangle_name}" if triangle_name != "相应三角形" else triangle
        planning = f"在{triangle_text}中，{structure+'。' if structure else ''}由三角形内角和可建立"
        planning += equation or "三个内角之和等于180°的关系"
        planning += "。"
        return planning, f"由这些角的关系可以确定{output}。", "triangle_sum_teaching"

    if formula_name == "baseline_compute_premise":
        planning = f"题设或初始验证关系已经给出{output}，因此该量可以直接使用。"
        return planning, "", "baseline_compute_premise_teaching"

    if formula_name == "ddar_direct_angle":
        equation = _formula_equation(details)
        origin = right_angle_origin()
        if origin:
            planning = f"{origin}。"
        else:
            tokens = str(goal or "").split()
            angle = (
                "∠" + "".join(token.upper() for token in tokens[1:4])
                if len(tokens) == 4 and tokens[0] == "angle3_compute"
                else output
            )
            raw_equation = str(details.get("equation") or "")
            match = re.search(r",\s*([^,)]+)\)$", raw_equation)
            try:
                value = Fraction(match.group(1)) if match else None
            except (ValueError, ZeroDivisionError):
                value = None
            if value is None:
                angle_equation = equation
            elif value == 0:
                angle_equation = f"{angle}=0"
            elif value.denominator == 1:
                coefficient = "π" if value.numerator == 1 else f"{value.numerator}π"
                angle_equation = f"{angle}={coefficient}"
            elif value.numerator == 1:
                angle_equation = f"{angle}=π/{value.denominator}"
            else:
                angle_equation = f"{angle}={value.numerator}π/{value.denominator}"
            planning = "由题设的基础几何条件经 DDAR 直接推出"
            planning += angle_equation if angle_equation else output
            planning += "。"
        return planning, f"因此可直接得到{output}。", "ddar_direct_angle_leaf"

    if formula_name == "angle_to_trig":
        goal_tokens = str(goal or "").split()
        trig_name = (
            goal_tokens[0].split("_", 1)[0]
            if len(goal_tokens) == 4
            else "三角函数"
        )
        angle_goal = (
            "angle3_compute " + " ".join(goal_tokens[1:])
            if len(goal_tokens) == 4
            else ""
        )
        angle_display = display_goal(angle_goal) if angle_goal else "相应角的度数"
        premise = f"当前已知{angle_display}。"
        planning = (
            f"{premise}根据{trig_name}函数与角度的对应关系，"
            f"可以建立{output}。"
        )
        return planning, f"因此可以确定{output}。", "angle_to_trig_teaching"

    if formula_name == "trig_to_angle3":
        premise = f"当前已知{known}。" if known else "当前已知相应的三角函数值。"
        planning = (
            f"{premise}根据三角函数值与角度的对应关系，"
            f"可以建立与{output}对应的角度关系。"
        )
        return planning, f"因此可以确定{output}。", "trig_to_angle3_teaching"

    if formula_name == "angle3_topology":
        equation = _formula_equation(details)
        premise = f"当前已知{known}" if known else "当前已有相关的角或三角函数关系"
        planning = f"{premise}。{structure+'。' if structure else ''}"
        planning += f"由{formula_display(details.get('formula_id') or formula_name)}"
        if equation:
            planning += f"可建立{equation}"
        else:
            planning += f"可建立与{output}对应的关系"
        planning += "。"
        return planning, f"因此可以得到{output}。", "angle_trig_teaching"

    return None


def _read_compute_events(sample: Mapping[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """Return the event trace selected by this candidate, when available.

    An intervention stores several valid closure branches for one state.  They
    are useful for audit, but must not compete with the candidate's own
    ``target_event`` when rendering an SFT teaching trace.  In particular,
    choosing the highest-round event with the same goal can silently replace
    the selected A/B plan with an unrelated solver route.
    """
    raw = sample.get("raw_candidate") or {}
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else {}
    selected_events: list[dict[str, Any]] = []
    target = debug.get("target_event") if isinstance(debug, Mapping) else None
    if isinstance(target, Mapping):
        selected_events.append(dict(target))
    if isinstance(debug, Mapping):
        for field_name in ("action_events", "explanation_events"):
            selected_events.extend(
                dict(event)
                for event in debug.get(field_name) or ()
                if isinstance(event, Mapping)
            )
        plan = debug.get("state_tree_plan")
        if isinstance(plan, Mapping):
            for step_name in ("expanded_steps", "steps"):
                for step in plan.get(step_name) or ():
                    if not isinstance(step, Mapping):
                        continue
                    event = step.get("a_event")
                    if isinstance(event, Mapping):
                        selected_events.append(dict(event))
                    selected_events.extend(
                        dict(event)
                        for event in step.get("b_events") or ()
                        if isinstance(event, Mapping)
                    )

    def unique_events(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        unique: dict[str, dict[str, Any]] = {}
        for event in events:
            event_id = str(event.get("event_id") or "")
            if event_id:
                # Keep the first record: candidate logs are the authoritative
                # selected trace, while later sources may be alternate routes.
                unique.setdefault(event_id, dict(event))
        return list(unique.values())

    # A selected target event identifies a candidate-specific provenance
    # trace.  Do not append every intervention branch to this trace.  Older
    # selected events may nevertheless point at support events that were
    # omitted from the compact candidate record, so load only those ancestors
    # from the immutable intervention trace.
    if isinstance(target, Mapping):
        selected = unique_events(selected_events)
        known = {str(item.get("event_id")) for item in selected}
        node_id = str(sample.get("node_id") or "")
        path = run_dir / "s" / node_id / "compute" / "intervention.json"
        if not path.is_file():  # compatibility with pre-shortening runs
            path = run_dir / "states" / node_id / "compute" / "intervention.json"
        intervention_events: dict[str, dict[str, Any]] = {}
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                results = [payload.get("baseline")] + list((payload.get("branches") or {}).values())
                for result in results:
                    if not isinstance(result, Mapping):
                        continue
                    for event in result.get("events") or ():
                        if isinstance(event, Mapping) and event.get("event_id"):
                            intervention_events.setdefault(str(event["event_id"]), dict(event))
            except (OSError, json.JSONDecodeError):
                intervention_events = {}
        pending = [
            str(support_id)
            for event in selected
            for support_id in event.get("support_event_ids") or ()
        ]
        while pending:
            event_id = pending.pop(0)
            if event_id in known:
                continue
            event = intervention_events.get(event_id)
            if event is None:
                continue
            selected.append(event)
            known.add(event_id)
            pending.extend(str(item) for item in event.get("support_event_ids") or ())
        # Private closure events and their later discovery confirmations share
        # the same semantic goal, but only the latter may carry presentation
        # evidence.  Keep that confirmation as an evidence alias without
        # changing the selected event id or its dependency path.
        selected_goals = {_event_goal(item) for item in selected}
        for goal in selected_goals:
            if not goal or any(
                _event_goal(item) == goal and item.get("presentation_evidence")
                for item in selected
            ):
                continue
            alternate = next(
                (
                    item for item in intervention_events.values()
                    if _event_goal(item) == goal and item.get("presentation_evidence")
                ),
                None,
            )
            if alternate is not None and str(alternate.get("event_id")) not in known:
                selected.append(alternate)
                known.add(str(alternate.get("event_id")))
        return selected

    events: list[dict[str, Any]] = []
    node_id = str(sample.get("node_id") or "")
    path = run_dir / "s" / node_id / "compute" / "intervention.json"
    if not path.is_file():  # compatibility with pre-shortening runs
        path = run_dir / "states" / node_id / "compute" / "intervention.json"
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            results = [payload.get("baseline")] + list((payload.get("branches") or {}).values())
            for result in results:
                if isinstance(result, Mapping):
                    events.extend(dict(item) for item in result.get("events") or () if isinstance(item, Mapping))
        except (OSError, json.JSONDecodeError):
            pass
    return unique_events(events)


def _legacy_formula_index_for_run(
    run_dir: Path,
    rules_path: Path | None,
) -> dict[str, dict[str, Any]]:
    """Rebuild immutable formula metadata for older intervention files.

    Historical files stored support formula IDs but not FormulaInstance details.
    Reconstructing the pool from the immutable construction DSL is safe: it
    creates its solver artefacts in a temporary directory and never rewrites
    the original run.
    """
    cache_key = str(run_dir.resolve())
    if cache_key in _LEGACY_FORMULA_INDEX_CACHE:
        return _LEGACY_FORMULA_INDEX_CACHE[cache_key]
    if rules_path is None or not rules_path.is_file():
        return {}
    construction_path = run_dir / "inputs" / "construction.dsl"
    visual_path = run_dir / "inputs" / "visual_hints.filtered.json"
    manifest_path = run_dir / "manifest.json"
    if not construction_path.is_file() or not visual_path.is_file():
        return {}
    try:
        from newclid.data_generation.compute_closure import build_angle_formula_pool
        from newclid.data_generation.compute_state import build_compute_discovery_state
        from newclid.data_generation.cong_pipeline import _build_solver
        from newclid.data_generation.visual_hints import load_visual_hints

        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        with tempfile.TemporaryDirectory(prefix="newclid_reasoning_formula_") as temp:
            _problem, _builder, solver = _build_solver(
                dsl_text=construction_path.read_text(encoding="utf-8"),
                hints=load_visual_hints(visual_path),
                rules_path=rules_path,
                run_dir=Path(temp),
                seed=int(manifest.get("seed") or 998244353),
                metric_max_attempts=1,
                metric_enabled=False,
            )
            state = build_compute_discovery_state(solver.proof)
            pools = (state.length_pool, state.cross_domain_pool, build_angle_formula_pool(state.angle_records))
            index = {
                formula_id: instance.to_dict()
                for pool in pools for formula_id, instance in pool.instances.items()
            }
    except Exception:
        index = {}
    _LEGACY_FORMULA_INDEX_CACHE[cache_key] = index
    return index


def _replayed_compute_events_for_run(
    run_dir: Path,
    rules_path: Path | None,
) -> list[dict[str, Any]]:
    """Recompute event evidence for a legacy run without touching its trace.

    Older intervention files predate ``presentation_evidence``.  The original
    construction DSL and hints are immutable inputs, so replaying the closure
    in a temporary directory is a safe way to backfill the new audit fields.
    The returned events are explicitly labelled as an evidence replay and are
    used only when their target goal matches a historical sample.
    """
    cache_key = str(run_dir.resolve())
    if cache_key in _REPLAYED_COMPUTE_EVENT_CACHE:
        return _REPLAYED_COMPUTE_EVENT_CACHE[cache_key]
    if rules_path is None or not rules_path.is_file():
        return []
    construction_path = run_dir / "inputs" / "construction.dsl"
    visual_path = run_dir / "inputs" / "visual_hints.filtered.json"
    manifest_path = run_dir / "manifest.json"
    if not construction_path.is_file() or not visual_path.is_file():
        return []
    try:
        from newclid.data_generation.compute_closure import _run_compute_closure
        from newclid.data_generation.compute_state import build_compute_discovery_state
        from newclid.data_generation.cong_pipeline import _build_solver
        from newclid.data_generation.visual_hints import load_visual_hints

        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        with tempfile.TemporaryDirectory(prefix="newclid_reasoning_replay_") as temp:
            _problem, _builder, solver = _build_solver(
                dsl_text=construction_path.read_text(encoding="utf-8"),
                hints=load_visual_hints(visual_path),
                rules_path=rules_path,
                run_dir=Path(temp),
                seed=int(manifest.get("seed") or 998244353),
                metric_max_attempts=1,
                metric_enabled=False,
            )
            state = build_compute_discovery_state(solver.proof)
            closure = _run_compute_closure(
                state,
                baseline_constants=state.known_constants,
                max_rounds=int(manifest.get("closure_max_rounds") or 24),
            )
            events = []
            for event in closure.events:
                row = event.to_dict()
                row["evidence_replay"] = "current_code_from_immutable_inputs"
                events.append(row)
    except Exception:
        events = []
    _REPLAYED_COMPUTE_EVENT_CACHE[cache_key] = events
    return events


def _event_goal(event: Mapping[str, Any]) -> str:
    constant = event.get("constant") or {}
    return str(constant.get("compute_goal") or "") if isinstance(constant, Mapping) else ""


def _event_symbol(event: Mapping[str, Any]) -> str:
    constant = event.get("constant") or {}
    return str(constant.get("symbol") or "") if isinstance(constant, Mapping) else ""


def _length_endpoints(symbol: str) -> tuple[str, str] | None:
    parts = symbol.split("__")
    return (parts[1], parts[2]) if len(parts) == 3 and parts[0] == "LEN" else None


def _infer_legacy_right_triangle_evidence(
    event: Mapping[str, Any],
    support_events: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Recover a unique right-triangle role assignment from old event data.

    This is intentionally narrow: it activates only when one support formula
    is a right-triangle sine/cosine/tangent instance and the target/input side
    topology uniquely fixes the three vertices.  It never guesses from a
    generic affine equation.
    """
    formula_ids = [str(item) for item in event.get("support_formula_ids") or ()]
    if len(formula_ids) != 1:
        return {}
    formula_id = formula_ids[0]
    kind = _formula_name(formula_id)
    if kind not in {"right_triangle_sin", "right_triangle_cos", "right_triangle_tan"}:
        return {}
    target = _length_endpoints(_event_symbol(event))
    input_symbols = [str(item) for item in event.get("effective_input_symbols") or ()]
    input_symbols.extend(_event_symbol(item) for item in support_events)
    input_symbols = list(dict.fromkeys(item for item in input_symbols if item))
    sides = [_length_endpoints(item) for item in input_symbols]
    sides = [item for item in sides if item is not None]
    if target is None or len(sides) != 1:
        return {}
    source = sides[0]
    shared = set(target) & set(source)
    if len(shared) != 1:
        return {}
    common = next(iter(shared))
    target_other = next(item for item in target if item != common)
    source_other = next(item for item in source if item != common)
    if kind == "right_triangle_cos":
        # hypotenuse(target) and adjacent(source) meet at the acute vertex.
        acute, opposite, right = common, target_other, source_other
    elif kind == "right_triangle_tan":
        # opposite(target) and adjacent(source) meet at the right vertex.
        right, opposite, acute = common, target_other, source_other
    else:
        # For sine, the target must be the hypotenuse and source the opposite
        # side for the role assignment to be unique.
        acute, opposite, right = common, source_other, target_other
    trig_name = {"right_triangle_sin": "SIN", "right_triangle_cos": "COS", "right_triangle_tan": "TAN"}[kind]
    trig_symbol = f"{trig_name}__{opposite}__{acute}__{right}"
    known_before = {str(item) for item in event.get("known_names_before") or ()}
    if trig_symbol not in known_before:
        return {}
    return {formula_id: {
        "formula_id": formula_id,
        "formula_name": kind,
        "symbols": [_event_symbol(event), *input_symbols, trig_symbol],
        "metadata": {"triangle": [acute, opposite, right], "right_vertex": right,
                     "acute_vertex": acute, "legacy_role_reconstruction": True},
        "source_statements": [],
    }}


def build_compute_reasoning_graph(
    sample: Mapping[str, Any],
    run_dir: Path,
    *,
    legacy_formula_index: Mapping[str, Mapping[str, Any]] | None = None,
    replayed_events: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    events = _read_compute_events(sample, run_dir)
    raw = sample.get("raw_candidate") or {}
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else {}
    selected_target = debug.get("target_event") if isinstance(debug, Mapping) else None
    selected_target_id = (
        str(selected_target.get("event_id") or "")
        if isinstance(selected_target, Mapping)
        else ""
    )
    # Replayed events are a legacy-evidence fallback.  A modern candidate
    # already carries its selected trace, so adding every replayed event would
    # reintroduce the same cross-route replacement this function avoids above.
    if not selected_target_id:
        events.extend(dict(item) for item in replayed_events if isinstance(item, Mapping))
    ddar_index = _load_ddar_provenance(run_dir)
    target_goal = str(sample.get("a_goal") or "")
    by_id = {str(event.get("event_id")): event for event in events if event.get("event_id")}
    formulas = _formula_details(sample)
    if legacy_formula_index:
        formulas.update({str(key): dict(value) for key, value in legacy_formula_index.items()})
    targets = [event for event in events if _event_goal(event) == target_goal]
    target = next(
        (
            event
            for event in targets
            if str(event.get("event_id") or "") == selected_target_id
        ),
        None,
    )
    # Only legacy records without a candidate-owned target event need a
    # deterministic fallback over the intervention event universe.
    if target is None:
        target = max(targets, key=lambda x: int(x.get("round_index") or -1), default=None)
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    visiting: set[str] = set()

    def add_base(symbol: str) -> str:
        node_id = f"base:{symbol}"
        nodes.setdefault(node_id, {"id": node_id, "kind": "available_quantity", "symbol": symbol, "display": display_symbol(symbol)})
        return node_id

    def visit(event: Mapping[str, Any]) -> str:
        event_id = str(event.get("event_id"))
        node_id = f"event:{event_id}"
        if node_id in nodes: return node_id
        constant = event.get("constant") or {}
        symbol = _event_symbol(event)
        goal = _event_goal(event) or display_symbol(symbol)
        nodes[node_id] = {"id": node_id, "kind": "computed_quantity", "event_id": event_id, "symbol": symbol, "goal": goal, "display": display_goal(goal) if _event_goal(event) else display_symbol(symbol)}
        if event_id in visiting: return node_id
        visiting.add(event_id)
        support_ids = [str(v) for v in event.get("support_event_ids") or ()]
        support_events = [by_id[item] for item in support_ids if item in by_id]
        input_nodes = [visit(item) for item in support_events]
        supported_symbols = {_event_symbol(item) for item in support_events}
        presentation = [dict(item) for item in event.get("presentation_evidence") or () if isinstance(item, Mapping)]
        for item in presentation:
            if item.get("formula_id"):
                formulas[str(item["formula_id"])] = item
        formula_id = str(event.get("witness_formula_id") or "")
        support_formula_ids = [str(item) for item in event.get("support_formula_ids") or ()]
        inferred = _infer_legacy_right_triangle_evidence(event, support_events)
        formulas.update(inferred)
        evidence_ids = [str(item["formula_id"]) for item in presentation if item.get("formula_id")]
        usable_ids = [item for item in (evidence_ids or support_formula_ids) if item in formulas]
        # A single minimal support formula represents the geometric idea; the
        # linearized witness remains only as solver audit metadata.
        pedagogical_formula_id = usable_ids[0] if len(usable_ids) == 1 else formula_id
        details = formulas.get(pedagogical_formula_id)
        semantic_details = next(
            (
                item
                for item in presentation
                if str(item.get("formula_name") or "") != "minimal_equation_system"
                and item.get("equation")
            ),
            details
            if details and str(details.get("formula_name") or "") != "minimal_equation_system"
            else None,
        )
        # A linearised metric event may have selected ``length_affine`` as
        # its executable witness even though the persisted candidate still
        # proves the target with a Pythagorean relation.  Prefer that
        # geometric evidence for presentation and keep the solver witness in
        # the edge metadata.
        pythagorean_details = _pythagorean_render_details(
            sample,
            event,
            formulas,
        )
        if pythagorean_details is not None:
            details = pythagorean_details
            semantic_details = pythagorean_details
            pedagogical_formula_id = str(
                pythagorean_details.get("formula_id") or "pythagorean:rendered"
            )
            formulas[pedagogical_formula_id] = pythagorean_details
        formula_input_symbols: list[str] = []
        if details and pedagogical_formula_id != formula_id:
            target_symbol = _event_symbol(event)
            known_before = {str(item) for item in event.get("known_names_before") or ()}
            formula_input_symbols = [
                str(item) for item in details.get("symbols") or ()
                if str(item) != target_symbol and str(item) in known_before
            ]
        for symbol_input in list(event.get("effective_input_symbols") or ()) + formula_input_symbols:
            symbol_input = str(symbol_input)
            if symbol_input and symbol_input not in supported_symbols:
                input_nodes.append(add_base(symbol_input))
        if input_nodes or formula_id:
            inputs = list(dict.fromkeys(input_nodes))
            input_display = [nodes[item]["display"] for item in inputs]
            formula = formula_display(pedagogical_formula_id)
            conditions = _formula_conditions(details)
            formula_kind = _formula_name(pedagogical_formula_id)
            pedagogical = formula_kind in _PEDAGOGICAL_FORMULAS
            output = nodes[node_id]["display"]
            condition_text = f"其结构依据为{_join(conditions)}。" if conditions else ""
            formula_evidence = _formula_application_evidence(event)
            affine_evidence = _affine_evidence(event)
            ddar_bridge = _ddar_length_bridge(
                event=event,
                evidence=formula_evidence or affine_evidence,
                sample=sample,
                index=ddar_index,
            )
            affine_text = _affine_local_reasoning(
                event=event,
                output=output,
                fallback_inputs=input_display,
                sample=sample,
                semantic_details=semantic_details,
                ddar_bridge=ddar_bridge,
            ) if formula_id == "length_affine_linearization" else None
            pythagorean_text = _pythagorean_local_reasoning(
                sample=sample,
                event=event,
                details=pythagorean_details,
                output=output,
            )
            formula_text = _formula_application_local_reasoning(
                event=event,
                details=details,
                output=output,
                fallback_inputs=input_display,
                ddar_bridge=ddar_bridge,
            ) if (formula_kind == "pythagorean" or not pedagogical) else None
            formula_teaching_text = _formula_application_teaching_reasoning(
                details=details,
                goal=_event_goal(event),
                output=output,
                input_display=input_display,
                sample=sample,
            )
            trig_alias_text = _trig_alias_local_reasoning(
                event=event,
                output=output,
                support_events=support_events,
            )
            if pythagorean_text is not None:
                planning, derivation, pedagogical_status = pythagorean_text
                template_key = "compute_pythagorean_geometry"
            elif affine_text is not None:
                planning, derivation, pedagogical_status = affine_text
                template_key = "compute_minimal_equation_system"
            elif trig_alias_text is not None:
                planning, derivation, pedagogical_status = trig_alias_text
                template_key = "compute_trig_alias_geometry"
            elif formula_teaching_text is not None:
                planning, derivation, pedagogical_status = formula_teaching_text
                template_key = f"compute_{formula_teaching_text[2]}"
            elif formula_text is not None:
                planning, derivation, pedagogical_status = formula_text
                template_key = "compute_equation_application"
            elif pedagogical:
                right_triangle_text = _right_triangle_local_reasoning(
                    details=details, formula_kind=formula_kind, output=output, input_display=input_display,
                ) if formula_kind.startswith("right_triangle_") else None
                if right_triangle_text is not None:
                    planning, derivation = right_triangle_text
                else:
                    prefix = _right_triangle_template_prefix(details) if formula_kind.startswith("right_triangle_") else ""
                    planning = (f"为求{output}，{prefix}可利用{formula}；该关系需要{_join(input_display)}。{condition_text}"
                                if input_display else f"为求{output}，{prefix}可利用{formula}。{condition_text}")
                    derivation = (f"{_join(input_display)}齐备后，由{formula}可确定{output}。"
                                  if input_display else f"由{formula}可直接确定{output}。")
                pedagogical_status = "ready"
                template_key = "compute_formula_hyperedge"
            else:
                # A raw provenance event without a usable formula/proof is
                # still valuable for audit, but must not be converted into a
                # vague natural-language assertion.  The teaching graph will
                # either recover a separate evidence-backed explanation or
                # mark the corresponding subgoal incomplete.
                planning = ""
                derivation = ""
                pedagogical_status = "evidence_unavailable"
                template_key = "evidence_unavailable"
            edges.append({"id": f"edge:{event_id}", "kind": "formula_application", "inputs": inputs, "output": node_id,
                          "operator": {"formula_id": pedagogical_formula_id, "formula_name": _formula_name(pedagogical_formula_id), "display": formula,
                          "solver_formula_id": formula_id, "support_formula_ids": support_formula_ids},
                          "all_inputs_required": True, "evidence": {"event_id": event_id, "support_event_ids": support_ids,
                          "effective_input_symbols": list(event.get("effective_input_symbols") or ()),
                          "ddar_provenance": dict(ddar_bridge) if ddar_bridge is not None else None},
                          "structural_conditions": conditions,
                          "local_reasoning": {"template_key": template_key, "planning": planning, "derivation": derivation,
                          "pedagogical_status": pedagogical_status}})
        visiting.discard(event_id)
        return node_id

    root = visit(target) if target else f"goal:{target_goal}"
    if root not in nodes:
        nodes[root] = {"id": root, "kind": "compute_goal", "goal": target_goal, "display": display_goal(target_goal)}
    levels: dict[str, int] = {node_id: 0 for node_id, node in nodes.items() if node["kind"] == "available_quantity"}
    pending = list(edges)
    while pending:
        next_pending = []
        advanced = False
        for edge in pending:
            if all(item in levels for item in edge["inputs"]):
                levels[edge["output"]] = max((levels[item] for item in edge["inputs"]), default=-1) + 1
                advanced = True
            else: next_pending.append(edge)
        if not advanced:
            for edge in next_pending: levels.setdefault(edge["output"], 0)
            break
        pending = next_pending
    layers: dict[int, list[str]] = defaultdict(list)
    for node_id, level in levels.items(): layers[level].append(node_id)
    ordered_edges = sorted(edges, key=lambda edge: (levels.get(edge["output"], 0), edge["id"]))
    paragraphs = [f"当前目标是求{display_goal(target_goal)}。", "以下按依赖 DAG 分层；同一层的量可并行准备。"]
    base_displays = [nodes[node_id]["display"] for node_id in sorted(layers.get(0, ())) if nodes[node_id]["kind"] == "available_quantity"]
    if base_displays:
        paragraphs.append(f"第 0 层（已知或已可用）：{_join(base_displays)}。")
    edges_by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for edge in ordered_edges: edges_by_level[levels.get(edge["output"], 0)].append(edge)
    for level, layer_edges in sorted(edges_by_level.items()):
        tag = "第 0 层（可直接由题设和前面得到的关系推出）" if level == 0 else f"第 {level} 层（前提齐备后可并行推出）"
        paragraphs.append(tag + "：")
        for edge in layer_edges:
            paragraphs.append(edge["local_reasoning"]["planning"] + edge["local_reasoning"]["derivation"])
    fallback_count = sum(
        edge["local_reasoning"]["pedagogical_status"] == "symbolic_fallback"
        for edge in ordered_edges
    )
    evidence_unavailable_count = sum(
        str(edge["local_reasoning"].get("template_key") or "") == "evidence_unavailable"
        for edge in ordered_edges
    )
    return {"schema_version": "reasoning_dag_v1", "root": root, "nodes": list(nodes.values()), "hyperedges": ordered_edges,
            "topological_layers": [sorted(items) for _, items in sorted(layers.items())],
            "quality": {"event_evidence_complete": target is not None, "cycle_detected": bool(pending),
                        "symbolic_fallback_edge_count": fallback_count,
                        "evidence_unavailable_edge_count": evidence_unavailable_count,
                        "pedagogical_status": (
                            "contains_evidence_unavailable"
                            if evidence_unavailable_count
                            else "contains_symbolic_fallback"
                            if fallback_count
                            else "ready"
                        )},
            "reasoning_text": "\n".join(dict.fromkeys(paragraphs))}


def _teaching_segment_label(points: Any) -> str:
    values = [str(item).upper() for item in points or () if str(item)]
    return "".join(sorted(dict.fromkeys(values)))


def _teaching_support_line(
    segment: Any,
    source_statements: Iterable[Any],
    *,
    preferred_lines: Iterable[str | None] = (),
) -> str | None:
    """Find the geometric line containing a base/height segment.

    Older rendering only recognized ``midp``.  A named altitude often comes
    from a collinear statement such as ``coll c d o`` and a perpendicular
    statement such as ``perp a b d o``.  Prefer the explicit perpendicular
    line when it contains the segment, then fall back to midpoint/collinear
    source statements.
    """

    segment_points = {str(item).lower() for item in segment or () if str(item)}
    source_lines: list[set[str]] = []
    source_labels: list[str] = []
    for raw in source_statements:
        tokens = str(raw or "").split()
        if len(tokens) == 4 and tokens[0] == "midp":
            left, right = (item.lower() for item in tokens[2:])
            source_lines.append({left, right})
            source_labels.append("".join(sorted((left, right))).upper())
        elif len(tokens) >= 4 and tokens[0] == "coll":
            points = {item.lower() for item in tokens[1:]}
            source_lines.append(points)
            source_labels.append("".join(item.upper() for item in tokens[1:]))
    for line in preferred_lines:
        line_text = str(line or "")
        line_points = {item.lower() for item in line_text if item.isalpha()}
        if not segment_points:
            continue
        if segment_points <= line_points:
            return line_text
        if any(
            segment_points <= source_line and line_points <= source_line
            for source_line in source_lines
        ):
            return line_text
    for source_line, source_label in zip(source_lines, source_labels):
        if segment_points and segment_points <= source_line:
            return source_label
    return None


def _teaching_perpendicular_lines(source_statements: Iterable[Any]) -> tuple[str | None, str | None]:
    for raw in source_statements:
        tokens = str(raw or "").split()
        if len(tokens) == 5 and tokens[0] == "perp":
            return (
                "".join(sorted((tokens[1].upper(), tokens[2].upper()))),
                "".join(sorted((tokens[3].upper(), tokens[4].upper()))),
            )
    return None, None


def _teaching_base_height_sentence(sample: Mapping[str, Any]) -> str | None:
    formula = sample.get("reasoning_core_formula")
    if not isinstance(formula, Mapping):
        return None
    metadata = formula.get("metadata")
    if not isinstance(metadata, Mapping):
        return None
    triangle = _teaching_segment_label(metadata.get("triangle"))
    base = _teaching_segment_label(metadata.get("base"))
    height = _teaching_segment_label(metadata.get("height"))
    foot = str(metadata.get("foot") or "").upper()
    vertex = str(metadata.get("vertex") or "").upper()
    sources = formula.get("source_statements") or ()
    perp_left, perp_right = _teaching_perpendicular_lines(sources)
    preferred_lines = (perp_left, perp_right)
    base_line = _teaching_support_line(
        metadata.get("base"),
        sources,
        preferred_lines=preferred_lines,
    )
    height_line = _teaching_support_line(
        metadata.get("height"),
        sources,
        preferred_lines=preferred_lines,
    )
    if not all((triangle, base, height, foot, vertex, base_line, height_line, perp_left, perp_right)):
        return None
    # Keep this target paragraph intentionally compact.  The preceding layers
    # still use the detailed local reasoning generated from the solver events.
    return (
        f"当前已知线段{base}和线段{height}的长度，且{perp_left} ⟂ {perp_right}。"
        f"由于{foot}位于{base_line}，{height}位于{height_line}，"
        f"{foot}为从{vertex}到{base}的高的垂足。"
        f"由三角形面积公式 S（{triangle}） = {base}·{height}/2可直接求出三角形{triangle}的面积。"
    )


def build_teaching_reasoning_text(
    sample: Mapping[str, Any],
    *,
    raw_graph: Mapping[str, Any] | None = None,
) -> str:
    """Render reasoning from the selected teaching plan, not raw provenance.

    Raw solver events can materialize the same target through a longer valid
    route, such as Heron's formula.  The final teaching text must follow the
    selected ``reasoning_core_formula`` and ``teaching_reasoning_graph`` while
    retaining the existing detailed layer prose for prerequisite goals.
    """
    raw_graph = raw_graph or sample.get("reasoning_graph")
    if not isinstance(raw_graph, Mapping):
        return str(sample.get("reasoning_text") or "")
    teaching_graph = sample.get("teaching_reasoning_graph")
    if not isinstance(teaching_graph, Mapping):
        return str(raw_graph.get("reasoning_text") or "")

    target = str(sample.get("a_goal") or teaching_graph.get("root") or "")
    if bool(teaching_graph.get("cycle_detected")):
        cycle_nodes = [
            str(item)
            for item in teaching_graph.get("cycle_nodes") or ()
            if str(item)
        ]
        detail = f"涉及：{'、'.join(cycle_nodes)}。" if cycle_nodes else ""
        diagnostic = (
            f"当前目标是求{display_goal(target)}。"
            "当前候选的教学依赖存在循环，无法形成按前提逐层展开的证明链；"
            f"{detail}该候选不生成正常的自然语言 reasoning，仅保留为诊断样本。"
        )
        if isinstance(teaching_graph, dict):
            teaching_graph["reasoning_quality"] = {
                "expected_goals": [],
                "rendered_goals": [],
                "missing_goals": [],
                "evidence_missing_goals": [],
                "evidence_unresolved_goals": [],
                "generic_reasoning_goals": [],
                "orphan_trig_goals": [],
                "event_route_conflicts": list(
                    teaching_graph.get("event_route_conflicts") or ()
                ),
                "route_conflict_only": False,
                "cycle_detected": True,
                "complete": False,
            }
        return diagnostic
    teaching_nodes = {
        str(node.get("goal"))
        for node in teaching_graph.get("nodes") or ()
        if isinstance(node, Mapping) and node.get("goal")
    }
    raw_nodes = {
        str(node.get("id")): node
        for node in raw_graph.get("nodes") or ()
        if isinstance(node, Mapping) and node.get("id")
    }
    raw_edges = []
    for edge in raw_graph.get("hyperedges") or ():
        if not isinstance(edge, Mapping):
            continue
        output_node = raw_nodes.get(str(edge.get("output")))
        output_goal = str(output_node.get("goal") or "") if output_node else ""
        if output_goal in teaching_nodes:
            raw_edges.append(edge)

    teaching_edge_by_goal = {
        str(edge.get("output")): edge
        for edge in teaching_graph.get("hyperedges") or ()
        if isinstance(edge, Mapping) and edge.get("output")
    }

    paragraphs = [
        f"当前目标是求{display_goal(target)}。",
        "以下按依赖分支依次说明；每个分支先说明前提，再说明由此前提得到的结论。",
    ]
    # Base quantities must come from the selected teaching plan (or its
    # construction facts), never from raw provenance inputs.  Otherwise a
    # discarded route such as CD -> AD can reappear as a misleading layer-0
    # premise even though the teaching chain is BD -> AD.
    base_displays = _teaching_base_displays(sample)
    if base_displays:
        paragraphs.append(f"第 0 层（已知或已可用）：{_join(base_displays)}。")

    edge_by_goal: dict[str, Mapping[str, Any]] = {}
    for edge in raw_edges:
        output_node = raw_nodes.get(str(edge.get("output")))
        if output_node and output_node.get("goal"):
            edge_by_goal[str(output_node["goal"])] = edge

    formula = sample.get("reasoning_core_formula")
    formula_name = str(formula.get("formula_name") or "") if isinstance(formula, Mapping) else ""
    layers = teaching_graph.get("topological_layers") or ()
    branch_blocks = [
        [str(goal) for goal in block if str(goal)]
        for block in teaching_graph.get("branch_blocks") or ()
        if block
    ]
    render_groups = branch_blocks or [
        [str(goal) for goal in layer if str(goal)]
        for layer in layers
        if layer
    ]
    branch_order_mode = bool(branch_blocks)
    rendered_goals: list[str] = []
    missing_goals: list[str] = []
    evidence_missing_goals: list[str] = []
    evidence_unresolved_goals: list[str] = []
    generic_reasoning_goals: list[str] = []
    for level, group in enumerate(render_groups, 1):
        goals = [str(goal) for goal in group if str(goal)]
        if not goals:
            continue
        rendered: list[str] = []
        for goal in goals:
            if goal == target and formula_name == "triangle_area_base_height":
                sentence = _teaching_base_height_sentence(sample)
                if sentence:
                    rendered_goals.append(goal)
                    rendered.append(sentence)
                    continue
                # If the compact geometry-specific sentence cannot recover
                # the altitude foot, let the normal formula/evidence path
                # render the edge.  A failed shortcut must not turn an
                # otherwise evidenced teaching edge into a false omission.
            # A teaching edge can intentionally contain only dependency
            # structure.  In that case retain the audited local explanation
            # from the corresponding raw compute edge.
            teaching_edge = teaching_edge_by_goal.get(goal)
            raw_edge = edge_by_goal.get(goal)
            local = teaching_edge.get("local_reasoning") if teaching_edge else None
            raw_local = raw_edge.get("local_reasoning") if raw_edge else None
            if _is_non_renderable_local_reasoning(local):
                local = None
            teaching_inputs = tuple(
                str(item) for item in (teaching_edge.get("inputs") or ())
            ) if teaching_edge else ()
            if not isinstance(local, Mapping):
                local = _synthesized_teaching_local_reasoning(
                    sample,
                    goal,
                    teaching_inputs,
                )
            # A raw explanation is safe only when it has no raw-only compute
            # parent.  This prevents DF's provenance wording from being used
            # for the selected BD teaching edge in geoqa_12350.
            if (
                not isinstance(local, Mapping)
                and isinstance(raw_local, Mapping)
                and teaching_edge
                and teaching_edge.get("candidate_id")
            ):
                raw_compute_inputs = _graph_compute_inputs_for_edge(raw_graph, raw_edge)
                # A raw edge with no computed parents is safe only for a
                # synthetic teaching leaf.  Otherwise it may be a shortcut
                # that bypasses the selected teaching prerequisites.
                raw_inputs_are_safe = bool(raw_compute_inputs) and set(
                    raw_compute_inputs
                ).issubset(set(teaching_inputs))
                if not raw_compute_inputs and not teaching_inputs:
                    raw_inputs_are_safe = True
                if raw_inputs_are_safe and not _is_non_renderable_local_reasoning(raw_local):
                    local = raw_local
            if isinstance(local, Mapping):
                planning = str(local.get("planning") or "").strip()
                derivation = str(local.get("derivation") or "").strip()
                evidence = local.get("evidence")
                if not isinstance(evidence, Mapping) or not evidence:
                    evidence_missing_goals.append(goal)
                elif str(evidence.get("evidence_status") or "") == "metadata_only":
                    evidence_unresolved_goals.append(goal)
                if planning or derivation:
                    rendered_text = planning + derivation
                    if _is_non_renderable_local_reasoning(local) or _is_generic_reasoning_text(rendered_text):
                        generic_reasoning_goals.append(goal)
                        missing_goals.append(goal)
                    else:
                        rendered_goals.append(goal)
                        rendered.append(rendered_text)
                else:
                    # A local edge without prose is not a rendered goal.
                    # Record it explicitly instead of silently dropping the
                    # goal from its teaching layer.
                    missing_goals.append(goal)
            else:
                missing_goals.append(goal)
        # Preserve every teaching layer in the exported text.  A missing
        # local paragraph is a quality failure recorded below, never a reason
        # to silently remove the layer from the SFT-facing document.
        if branch_order_mode:
            paragraphs.append(f"第 {level} 个推理分支：")
        else:
            paragraphs.append(
                f"第 {level} 层（前提齐备后可{'并行' if len(goals) > 1 else ''}推出）："
            )
        paragraphs.extend(rendered)

    teaching_order = [
        str(goal) for goal in teaching_graph.get("teaching_order") or () if str(goal)
    ]
    if not teaching_order:
        teaching_order = [
            str(goal)
            for block in branch_blocks
            for goal in block
            if str(goal)
        ]
    if not teaching_order:
        teaching_order = [
            str(goal)
            for layer in layers
            for goal in layer
            if str(goal)
        ]
    expected_goals = list(dict.fromkeys(teaching_order))
    orphan_trig_goals: list[str] = []
    for goal in expected_goals:
        tokens = goal.split()
        if not tokens or tokens[0] not in {
            "sin_compute", "cos_compute", "tan_compute"
        }:
            continue
        edge = teaching_edge_by_goal.get(goal)
        inputs = [
            str(item) for item in (edge.get("inputs") or ())
        ] if isinstance(edge, Mapping) else []
        # A trig value can be obtained either from its angle or directly from
        # side lengths (for example by the cosine rule or a right-triangle
        # definition).  The real defect is an empty, unevidenced synthetic
        # leaf—not a length-to-trig derivation.
        local = edge.get("local_reasoning") if isinstance(edge, Mapping) else None
        formula = edge.get("core_formula") if isinstance(edge, Mapping) else None
        if not inputs and not isinstance(local, Mapping) and not isinstance(formula, Mapping):
            orphan_trig_goals.append(goal)
    route_conflicts = [
        dict(item)
        for item in teaching_graph.get("event_route_conflicts") or ()
        if isinstance(item, Mapping)
    ]
    formula_coverage = teaching_graph.get("formula_input_coverage") or {}
    missing_formula_inputs = [
        dict(item)
        for item in formula_coverage.get("missing") or ()
        if isinstance(item, Mapping)
    ] if isinstance(formula_coverage, Mapping) else []
    invalid_nonlocal_angle_relations = _nonlocal_supplementary_edges(teaching_graph)
    quality = {
        "expected_goals": expected_goals,
        "rendered_goals": list(dict.fromkeys(rendered_goals)),
        "missing_goals": list(dict.fromkeys(missing_goals)),
        "evidence_missing_goals": list(dict.fromkeys(evidence_missing_goals)),
        "evidence_unresolved_goals": list(dict.fromkeys(evidence_unresolved_goals)),
        "generic_reasoning_goals": list(dict.fromkeys(generic_reasoning_goals)),
        "orphan_trig_goals": list(dict.fromkeys(orphan_trig_goals)),
        "missing_formula_inputs": missing_formula_inputs,
        "invalid_nonlocal_angle_relations": invalid_nonlocal_angle_relations,
        "event_route_conflicts": route_conflicts,
        # A goal can have more than one solver provenance event because
        # closure explores independent branches.  The teaching graph has
        # already selected one event and verified/rendered that event's
        # evidence.  Keep the other routes as an audit signal, but do not
        # reject an otherwise trace-backed teaching chain for this alone.
        "route_conflict_only": bool(route_conflicts) and not (
            missing_goals
            or evidence_missing_goals
            or evidence_unresolved_goals
            or generic_reasoning_goals
            or orphan_trig_goals
            or missing_formula_inputs
            or invalid_nonlocal_angle_relations
            or bool(teaching_graph.get("cycle_detected"))
        ),
        "cycle_detected": bool(teaching_graph.get("cycle_detected")),
        "complete": (
            not missing_goals
            and not evidence_missing_goals
            and not evidence_unresolved_goals
            and not generic_reasoning_goals
            and not orphan_trig_goals
            and not missing_formula_inputs
            and not invalid_nonlocal_angle_relations
            and not bool(teaching_graph.get("cycle_detected"))
        ),
    }
    if isinstance(teaching_graph, dict):
        teaching_graph["reasoning_quality"] = quality

    return "\n".join(dict.fromkeys(paragraphs))


def build_prove_reasoning_graph(sample: Mapping[str, Any]) -> dict[str, Any]:
    prove = sample.get("prove_a") or {}
    premises = [str(item) for item in prove.get("immediate_dependencies") or ()]
    source_b = [str(item) for item in prove.get("source_b") or sample.get("b_goals") or ()]
    raw_output = str(prove.get("statement") or sample.get("a_goal") or "")
    output = display_statement(sample.get("a_goal") or raw_output)
    rule, status = rule_display(prove.get("reason"))
    nodes = []
    inputs = []
    for index, item in enumerate(premises):
        node_id = f"premise:{index}"
        inputs.append(node_id); nodes.append({"id": node_id, "kind": "premise_fact", "statement": item, "display": display_statement(item)})
    output_id = "conclusion"
    nodes.append({"id": output_id, "kind": "proved_relation", "statement": raw_output, "display": output})
    premise_display = [display_statement(item) for item in premises]
    support_display = [display_statement(item) for item in source_b]
    prefix = f"当前要证明{output}。"
    # The layer-0 line below already enumerates every direct premise.  Do not
    # repeat that full list in the rule-application sentence: doing so makes
    # short one-step prove samples read as the same proof twice.
    condition = (
        f"满足第 0 层列出的直接前提后，可应用{rule}。"
        if premise_display
        else f"该步没有保存可展示的直接前提，不能把它写成完整定理证明。"
    )
    support = f"本轮引入的关联事实为{_join(support_display)}。" if support_display and set(source_b) != set(premises) else ""
    result = (
        f"据此，可推出{output}。"
        if premise_display
        else "该样本仅保留求解器结论，不生成强断言式推理文本。"
    )
    edge = {"id": "edge:prove", "kind": "rule_application", "inputs": inputs, "output": output_id, "all_inputs_required": True,
            "operator": {"rule_reason": str(prove.get("reason") or ""), "display": rule, "catalog_status": status},
            "evidence": {"immediate_dependencies": premises, "source_b": source_b},
            "local_reasoning": {"template_key": "prove_rule_hyperedge", "planning": condition, "derivation": result}}
    text = "\n".join(item for item in (prefix, support, "第 0 层（规则直接前提）：" + _join(premise_display) if premise_display else "", "第 1 层（规则结论）：" + output, condition, result) if item)
    return {"schema_version": "reasoning_dag_v1", "root": output_id, "nodes": nodes, "hyperedges": [edge],
            "topological_layers": [inputs, [output_id]], "quality": {"rule_catalog_status": status, "has_direct_premises": bool(premises)},
            "reasoning_text": text}


def _graph_local_reasoning_for_goal(
    graph: Mapping[str, Any] | None,
    goal: str,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    """Find a persisted local-reasoning edge for a compute goal."""

    edge = _graph_edge_for_goal(graph, goal)
    if edge is not None:
        local = edge.get("local_reasoning")
        operator = edge.get("operator")
        return (
            dict(local) if isinstance(local, Mapping) else None,
            dict(operator) if isinstance(operator, Mapping) else None,
        )
    return None, None


def _graph_edge_for_goal(
    graph: Mapping[str, Any] | None,
    goal: str,
) -> Mapping[str, Any] | None:
    """Find the complete persisted raw edge for one compute goal.

    Local prose and operator metadata are not sufficient audit evidence by
    themselves.  This helper keeps the matching logic in one place so the
    teaching graph can also recover the raw event/evidence payload.
    """

    if not isinstance(graph, Mapping):
        return None
    nodes = {
        str(node.get("id")): node
        for node in graph.get("nodes") or ()
        if isinstance(node, Mapping) and node.get("id")
    }
    for edge in graph.get("hyperedges") or ():
        if not isinstance(edge, Mapping):
            continue
        output = str(edge.get("output") or "")
        output_node = nodes.get(output)
        output_goal = str(output_node.get("goal") or "") if output_node else output
        if output_goal == str(goal):
            return edge
    return None


def _teaching_candidate_row(
    sample: Mapping[str, Any],
    edge: Mapping[str, Any],
    run_dir: Path | None,
) -> Mapping[str, Any] | None:
    """Resolve the candidate-owned trace for a teaching edge.

    Synthetic leaves frequently have no final-dataset sample of their own.
    They still have an immutable row in ``candidates_all.jsonl``; resolving it
    here lets evidence hydration use that row without adding a new A/B sample.
    """

    if run_dir is None:
        return None
    index = _candidate_record_index(run_dir)
    candidate_id = str(
        edge.get("source_candidate_id") or edge.get("candidate_id") or ""
    )
    row = index.get(candidate_id) if candidate_id else None
    if row is not None:
        return row
    goal = str(edge.get("output") or "")
    matches = [
        item for item in index.values()
        if _candidate_goal_text(item) == goal
    ]
    if not matches:
        return None
    return min(
        matches,
        key=lambda item: str(item.get("candidate_id") or item.get("id") or ""),
    )


def _compact_presentation_evidence(
    records: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the fact-bearing parts of formula presentation evidence."""

    compact: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        item: dict[str, Any] = {}
        for key in (
            "evidence_type", "formula_id", "formula_name", "equation",
            "source_statements", "structural_dependencies", "symbols",
        ):
            value = record.get(key)
            if value not in (None, "", [], ()):
                item[key] = value
        known_inputs = []
        for known in record.get("known_inputs") or ():
            if not isinstance(known, Mapping):
                continue
            entry = {
                key: known.get(key)
                for key in ("compute_goal", "symbol", "source", "statement")
                if known.get(key) not in (None, "")
            }
            # A premise value is part of the question's explicit facts.  A
            # discovered value is intentionally excluded from teaching audit
            # metadata for the same reason it is excluded from the prose.
            if str(known.get("source") or "") == "premise" and known.get("value") not in (None, ""):
                entry["value"] = known.get("value")
            if entry:
                known_inputs.append(entry)
        if known_inputs:
            item["known_inputs"] = known_inputs
        if item:
            compact.append(item)
    return compact


def _teaching_event_trace(
    sample: Mapping[str, Any],
    edge: Mapping[str, Any],
    run_dir: Path | None,
) -> tuple[Mapping[str, Any] | None, list[dict[str, Any]]]:
    """Return the selected event and its candidate-owned event trace."""

    if run_dir is None:
        return None, []
    row = _teaching_candidate_row(sample, edge, run_dir)
    raw = row if isinstance(row, Mapping) else sample.get("raw_candidate")
    if not isinstance(raw, Mapping):
        return None, []
    wrapper = dict(sample)
    wrapper["a_goal"] = str(edge.get("output") or "")
    wrapper["raw_candidate"] = dict(raw)
    events = _read_compute_events(wrapper, run_dir)
    goal = str(edge.get("output") or "")
    matches = [item for item in events if _event_goal(item) == goal]
    if not matches:
        return None, events
    source_event_id = str(edge.get("source_event_id") or "")
    if source_event_id:
        exact = next(
            (
                item
                for item in matches
                if str(item.get("event_id") or "") == source_event_id
            ),
            None,
        )
        if exact is not None:
            return exact, events
    selected = max(
        matches,
        key=lambda item: (
            bool(item.get("presentation_evidence")),
            bool(item.get("support_event_ids")),
            int(item.get("round_index") or -1),
            str(item.get("event_id") or ""),
        ),
    )
    return selected, events


def _ensure_teaching_edge_evidence(
    sample: Mapping[str, Any],
    edge: dict[str, Any],
    local: Mapping[str, Any] | None,
    run_dir: Path | None,
) -> dict[str, Any] | None:
    """Attach auditable evidence to every teaching edge with local prose.

    Older teaching graphs persisted only ``planning``/``derivation``.  The
    prose may look reasonable, but without its formula or event source it is
    impossible to tell whether a subgoal was actually supported by the
    solver trace.  This backfills a compact, machine-readable link to the
    formula record, raw event, structural facts, and DDAR provenance.
    """

    if not isinstance(local, Mapping):
        return None
    local_copy = dict(local)
    existing = local_copy.get("evidence")
    prior_evidence: dict[str, Any] = {}
    if isinstance(existing, Mapping) and existing:
        existing_copy = dict(existing)
        prior_evidence = existing_copy

        # A synthetic angle-to-trigonometry edge may only say which angle
        # subgoal it consumes.  The actual geometric fact is on that angle
        # edge, so carry its evidence across the representation boundary.
        linked_goals = [
            str(item) for item in edge.get("inputs") or () if str(item)
        ]
        linked_goals.extend(
            str(existing_copy.get("input_angle_goal") or "")
        )
        linked_evidence: list[dict[str, Any]] = []
        teaching_graph = sample.get("teaching_reasoning_graph")
        if isinstance(teaching_graph, Mapping):
            for candidate_edge in teaching_graph.get("hyperedges") or ():
                if not isinstance(candidate_edge, Mapping):
                    continue
                if str(candidate_edge.get("output") or "") not in linked_goals:
                    continue
                candidate_local = candidate_edge.get("local_reasoning")
                candidate_evidence = (
                    candidate_local.get("evidence")
                    if isinstance(candidate_local, Mapping)
                    else None
                )
                if isinstance(candidate_evidence, Mapping) and candidate_evidence:
                    linked_evidence.append(dict(candidate_evidence))
        if linked_evidence:
            prior_evidence["supporting_input_evidence"] = linked_evidence

        detailed_keys = {
            "formula_id", "formula_name", "equation", "statement",
            "source_statements", "premises", "proof_steps", "trace_path",
            "angle_presentation_evidence", "raw_event_evidence",
            "event", "formula",
        }
        detailed = bool(detailed_keys.intersection(prior_evidence)) or bool(
            linked_evidence
            and any(
                str(item.get("evidence_status") or "") == "trace_backed"
                for item in linked_evidence
            )
        )
        if detailed:
            prior_evidence["evidence_status"] = "trace_backed"
            local_copy["evidence"] = prior_evidence
            edge["evidence"] = dict(prior_evidence)
            return local_copy

    goal = str(edge.get("output") or "")
    details = _teaching_edge_formula_details(sample, edge, run_dir)
    raw_edge = _graph_edge_for_goal(sample.get("reasoning_graph"), goal)
    selected_event, trace = _teaching_event_trace(sample, edge, run_dir)

    evidence: dict[str, Any] = {
        "source": "teaching_edge_audit",
        "target": goal,
        "inputs": [str(item) for item in edge.get("inputs") or ()],
        "template_key": str(local_copy.get("template_key") or ""),
    }
    if prior_evidence:
        evidence["previous_evidence"] = prior_evidence
    if isinstance(details, Mapping):
        formula: dict[str, Any] = {}
        for key in (
            "formula_id", "formula_name", "equation", "metadata",
            "source_statements", "structural_dependencies", "symbols",
        ):
            value = details.get(key)
            if value not in (None, "", [], ()):
                formula[key] = value
        if formula:
            evidence["formula"] = formula
    operator = edge.get("operator")
    if isinstance(operator, Mapping):
        operator_meta = {
            key: operator.get(key)
            for key in ("formula_id", "formula_name", "solver_formula_id", "support_formula_ids")
            if operator.get(key) not in (None, "", [], ())
        }
        if operator_meta:
            evidence["operator"] = operator_meta
    if isinstance(raw_edge, Mapping):
        raw_evidence = raw_edge.get("evidence")
        conditions = raw_edge.get("structural_conditions")
        if isinstance(raw_evidence, Mapping) and raw_evidence:
            evidence["raw_event_evidence"] = dict(raw_evidence)
        if conditions:
            evidence["structural_conditions"] = list(conditions)

    if selected_event is not None:
        event_evidence: dict[str, Any] = {
            "event_id": selected_event.get("event_id"),
            "support_event_ids": list(selected_event.get("support_event_ids") or ()),
            "support_formula_ids": list(selected_event.get("support_formula_ids") or ()),
            "witness_formula_id": selected_event.get("witness_formula_id"),
            "provenance_ids": list((selected_event.get("constant") or {}).get("provenance_ids") or ())
            if isinstance(selected_event.get("constant"), Mapping) else [],
        }
        presentations = _compact_presentation_evidence(
            item for item in selected_event.get("presentation_evidence") or ()
            if isinstance(item, Mapping)
        )
        if presentations:
            event_evidence["presentation_evidence"] = presentations
        if trace:
            event_evidence["trace_event_ids"] = [
                str(item.get("event_id")) for item in trace if item.get("event_id")
            ]
        evidence["event"] = event_evidence

    # DDAR provenance can be produced by a synthetic local renderer and may
    # not be present on the compact raw edge.  Preserve it as first-class
    # audit data instead of treating the generated paragraph as self-evidence.
    if isinstance(local_copy.get("evidence"), Mapping):
        evidence["ddar_provenance"] = dict(local_copy["evidence"])

    meaningful = any(
        key in evidence
        for key in ("formula", "raw_event_evidence", "structural_conditions", "event", "ddar_provenance")
    )
    evidence["evidence_status"] = "trace_backed" if meaningful else "metadata_only"
    local_copy["evidence"] = evidence
    edge["evidence"] = dict(evidence)
    return local_copy


def _graph_compute_inputs_for_edge(
    graph: Mapping[str, Any] | None,
    edge: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    """Translate raw event-node inputs into compute-goal strings.

    Raw provenance edges use identifiers such as ``event:closure:...`` while
    the teaching DAG uses goals such as ``lcompute b o``.  Comparing those
    identifiers directly makes a valid raw local explanation look unsafe and
    causes an entire teaching layer to disappear during refresh.
    """

    if not isinstance(graph, Mapping) or not isinstance(edge, Mapping):
        return ()
    nodes = {
        str(node.get("id")): node
        for node in graph.get("nodes") or ()
        if isinstance(node, Mapping) and node.get("id")
    }
    goals: list[str] = []
    for input_id in edge.get("inputs") or ():
        node = nodes.get(str(input_id))
        if not isinstance(node, Mapping):
            continue
        goal = str(node.get("goal") or "")
        if goal and _is_compute_goal_text(goal):
            goals.append(goal)
    return tuple(dict.fromkeys(goals))


def _attach_teaching_edge_reasoning(
    samples: list[dict[str, Any]],
    *,
    run_dir: Path | None = None,
) -> None:
    """Make the selected teaching DAG self-contained for later rendering.

    A teaching edge may point at a selected child candidate that is also
    present in the final dataset.  Copy that child's local semantic edge into
    the teaching graph so the renderer does not have to reconstruct teaching
    prose from a different provenance route (for example Heron's formula).
    """

    by_id = {
        str(sample.get("id")): sample
        for sample in samples
        if sample.get("id")
    }
    by_goal = {
        str(sample.get("a_goal")): sample
        for sample in samples
        if sample.get("a_goal")
    }
    for sample in samples:
        teaching_graph = sample.get("teaching_reasoning_graph")
        if not isinstance(teaching_graph, Mapping):
            continue
        for edge in teaching_graph.get("hyperedges") or ():
            if not isinstance(edge, dict):
                continue
            output_goal = str(edge.get("output") or "")
            if not output_goal:
                continue
            if output_goal == str(sample.get("a_goal") or ""):
                # A semantic core formula (for example base-times-height)
                # intentionally overrides solver provenance.  Otherwise the
                # root must retain the selected candidate event's own local
                # explanation; dropping it creates a silent final layer.
                formula_details = _teaching_edge_formula_details(sample, edge, run_dir)
                edge.pop("local_reasoning", None)
                edge.pop("operator", None)
                local = _synthesized_teaching_local_reasoning(
                    sample,
                    output_goal,
                    edge.get("inputs") or (),
                    run_dir=run_dir,
                    details=formula_details,
                )
                if local is None:
                    local = _synthesized_ddar_angle_local_reasoning(
                        sample,
                        output_goal,
                        run_dir,
                    )
                formula_local = _synthesized_teaching_local_reasoning(
                    sample,
                    output_goal,
                    edge.get("inputs") or (),
                    run_dir=run_dir,
                    details=formula_details,
                )
                if formula_local is not None and isinstance(formula_details, Mapping):
                    local = formula_local
                formula = sample.get("reasoning_core_formula")
                has_semantic_core_formula = bool(
                    isinstance(formula, Mapping) and formula.get("formula_name")
                )
                if local is None and not has_semantic_core_formula:
                    local, operator = _candidate_local_reasoning(
                        sample,
                        sample.get("id"),
                        output_goal,
                        run_dir,
                    )
                if local is None and not has_semantic_core_formula:
                    local, operator = _graph_local_reasoning_for_goal(
                        sample.get("reasoning_graph"),
                        output_goal,
                    )
                    if operator is not None:
                        edge["operator"] = operator
                if (
                    _angle_goal_points(output_goal) is not None
                    and not isinstance(formula_details, Mapping)
                ):
                    ddar_local = _synthesized_ddar_angle_local_reasoning(
                        sample, output_goal, run_dir
                    )
                    if ddar_local is not None:
                        local = ddar_local
                if output_goal.split() and output_goal.split()[0] in {
                    "sin_compute", "cos_compute", "tan_compute"
                } and (
                    local is None
                    or _is_non_renderable_local_reasoning(local)
                ):
                    trig_local = _synthesized_trig_teaching_reasoning(
                        sample, output_goal, run_dir, edge=edge
                    )
                    if trig_local is not None:
                        local = trig_local
                metric_local = _synthesized_ddar_metric_local_reasoning(
                    sample, output_goal, run_dir, edge=edge
                )
                operator_name = str(
                    (edge.get("operator") or {}).get("formula_name") or ""
                ) if isinstance(edge.get("operator"), Mapping) else ""
                has_selected_formula = isinstance(formula_details, Mapping) or (
                    bool(operator_name)
                    and operator_name != "length_affine_linearization"
                )
                current_text = ""
                if isinstance(local, Mapping):
                    current_text = (
                        str(local.get("planning") or "")
                        + str(local.get("derivation") or "")
                    )
                if metric_local is not None and (
                    local is None
                    or _is_non_renderable_local_reasoning(local)
                ):
                    local = metric_local
                local = _ensure_teaching_edge_evidence(
                    sample, edge, local, run_dir
                )
                if local is not None:
                    edge["local_reasoning"] = local
                continue

            # A missing candidate id denotes a synthetic teaching leaf.  It
            # may be needed because the final candidate selector omitted an
            # intermediate (for example AO or BD), but it is not permission
            # to borrow the first raw event with the same goal.  That fallback
            # is how an alternate provenance route such as AD=CD used to leak
            # into a teaching chain whose selected relation was AD=BD.
            candidate_id = str(edge.get("candidate_id") or "")
            child = by_id.get(candidate_id) if candidate_id else None
            if not candidate_id or child is None:
                formula_details = _teaching_edge_formula_details(sample, edge, run_dir)
                if isinstance(formula_details, Mapping) and not isinstance(
                    edge.get("operator"), Mapping
                ):
                    edge["operator"] = {
                        key: formula_details.get(key)
                        for key in ("formula_id", "formula_name", "display")
                        if formula_details.get(key) not in (None, "")
                    }
                local = _synthesized_teaching_local_reasoning(
                    sample,
                    output_goal,
                    edge.get("inputs") or (),
                    run_dir=run_dir,
                    details=formula_details,
                )
                if local is None:
                    local = _synthesized_ddar_angle_local_reasoning(
                        sample, output_goal, run_dir
                    )
                metric_local = _synthesized_ddar_metric_local_reasoning(
                    sample, output_goal, run_dir, edge=edge
                )
                operator_name = str(
                    (edge.get("operator") or {}).get("formula_name") or ""
                ) if isinstance(edge.get("operator"), Mapping) else ""
                has_selected_formula = isinstance(formula_details, Mapping) or (
                    bool(operator_name)
                    and operator_name != "length_affine_linearization"
                )
                if metric_local is not None and (
                    local is None
                    or _is_non_renderable_local_reasoning(local)
                ):
                    local = metric_local
                local = _ensure_teaching_edge_evidence(
                    sample, edge, local, run_dir
                )
                if local is not None:
                    edge["local_reasoning"] = local
                continue

            local, operator = _graph_local_reasoning_for_goal(
                child.get("reasoning_graph") if isinstance(child, Mapping) else None,
                output_goal,
            )
            # Bind the child's selected formula before synthesizing local
            # prose.  Otherwise a child edge can first contribute an older
            # provenance paragraph (for example midpoint equality), while
            # ``_teaching_edge_formula_details`` still sees no operator and
            # cannot restore the selected Pythagorean explanation.
            if isinstance(operator, Mapping) and not isinstance(edge.get("operator"), Mapping):
                edge["operator"] = dict(operator)
            if _is_non_renderable_local_reasoning(local):
                local = None
            if local is None:
                local, operator = _candidate_local_reasoning(
                    sample,
                    edge.get("candidate_id"),
                    output_goal,
                    run_dir,
                )
            if local is None:
                local = _synthesized_teaching_local_reasoning(
                    sample,
                    output_goal,
                    edge.get("inputs") or (),
                    run_dir=run_dir,
                    details=_teaching_edge_formula_details(sample, edge, run_dir),
                )
            if local is None:
                local = _synthesized_ddar_angle_local_reasoning(
                    sample,
                    output_goal,
                    run_dir,
                )
            formula_local = _synthesized_teaching_local_reasoning(
                sample,
                output_goal,
                edge.get("inputs") or (),
                run_dir=run_dir,
                details=_teaching_edge_formula_details(sample, edge, run_dir),
            )
            if formula_local is not None and isinstance(
                _teaching_edge_formula_details(sample, edge, run_dir), Mapping
            ):
                local = formula_local
            # A synthetic angle/trigonometric leaf may first obtain a generic
            # raw fallback from its compact action event.  The DDAR record is
            # the stronger teaching evidence and must replace that fallback,
            # even when the leaf is not the root candidate.
            if not isinstance(
                _teaching_edge_formula_details(sample, edge, run_dir), Mapping
            ):
                ddar_angle_local = _synthesized_ddar_angle_local_reasoning(
                    sample, output_goal, run_dir
                )
                if ddar_angle_local is not None:
                    local = ddar_angle_local
            if output_goal.split() and output_goal.split()[0] in {
                "sin_compute", "cos_compute", "tan_compute"
            } and (
                local is None
                or _is_non_renderable_local_reasoning(local)
            ):
                trig_local = _synthesized_trig_teaching_reasoning(
                    sample, output_goal, run_dir, edge=edge
                )
                if trig_local is not None:
                    local = trig_local
            if output_goal.split() and output_goal.split()[0] in {"sin_compute", "cos_compute", "tan_compute"}:
                trig_local = _synthesized_teaching_local_reasoning(
                    sample,
                    output_goal,
                    edge.get("inputs") or (),
                    run_dir=run_dir,
                    details=_teaching_edge_formula_details(sample, edge, run_dir),
                )
                if trig_local is not None:
                    local = trig_local
            metric_local = _synthesized_ddar_metric_local_reasoning(
                sample, output_goal, run_dir, edge=edge
            )
            formula_details = _teaching_edge_formula_details(sample, edge, run_dir)
            operator_name = str(
                (edge.get("operator") or {}).get("formula_name") or ""
            ) if isinstance(edge.get("operator"), Mapping) else ""
            has_selected_formula = isinstance(formula_details, Mapping) or (
                bool(operator_name)
                and operator_name != "length_affine_linearization"
            )
            current_text = ""
            if isinstance(local, Mapping):
                current_text = (
                    str(local.get("planning") or "")
                    + str(local.get("derivation") or "")
                )
            if metric_local is not None and (
                local is None
                or _is_non_renderable_local_reasoning(local)
            ):
                local = metric_local
            local = _ensure_teaching_edge_evidence(
                sample, edge, local, run_dir
            )
            if local is None:
                raw_graph = sample.get("reasoning_graph")
                raw_edge = _graph_edge_for_goal(raw_graph, output_goal)
                raw_local = raw_edge.get("local_reasoning") if isinstance(raw_edge, Mapping) else None
                raw_compute_inputs = _graph_compute_inputs_for_edge(raw_graph, raw_edge)
                raw_inputs_are_safe = bool(raw_compute_inputs) and set(
                    raw_compute_inputs
                ).issubset(set(edge.get("inputs") or ()))
                if not raw_compute_inputs and not (edge.get("inputs") or ()):
                    raw_inputs_are_safe = True
                if raw_inputs_are_safe and isinstance(raw_local, Mapping) and not _is_non_renderable_local_reasoning(raw_local):
                    local = raw_local
            if local is not None:
                # A persisted teaching graph can contain prose produced by an
                # older renderer.  During a reasoning-only refresh, the
                # current child graph is the authoritative local evidence.
                local = _ensure_teaching_edge_evidence(
                    sample, edge, local, run_dir
                )
                edge["local_reasoning"] = local
            if operator is not None:
                edge["operator"] = operator


def enrich_final_dataset_file(
    final_dataset_path: Path,
    *,
    rules_path: Path | None = None,
    replay_compute_evidence: bool = False,
) -> dict[str, Any]:
    """Add reasoning fields in place and write an auditable sidecar JSON file."""
    final_dataset_path = final_dataset_path.resolve()
    payload = json.loads(final_dataset_path.read_text(encoding="utf-8"))
    run_dir = final_dataset_path.parent
    rule_check = validate_rule_catalog(rules_path) if rules_path and rules_path.is_file() else None
    legacy_formula_index = _legacy_formula_index_for_run(run_dir, rules_path)
    replayed_events = (
        _replayed_compute_events_for_run(run_dir, rules_path)
        if replay_compute_evidence else []
    )
    enriched: list[dict[str, Any]] = []
    for raw in payload.get("samples") or ():
        sample = dict(raw)
        if sample.get("type") == "compute":
            graph = build_compute_reasoning_graph(
                sample,
                run_dir,
                legacy_formula_index=legacy_formula_index,
                replayed_events=replayed_events,
            )
        elif sample.get("type") == "prove": graph = build_prove_reasoning_graph(sample)
        else:
            enriched.append(sample); continue
        sample["reasoning_graph"] = graph
        sample["provenance_reasoning_graph"] = graph
        sample["provenance_reasoning_text"] = graph["reasoning_text"]
        enriched.append(sample)

    # The persisted teaching chain is authoritative for SFT text.  Normalize
    # older graphs before attaching local prose so raw event-only parents do
    # not survive a reasoning-only refresh.
    for sample in enriched:
        if sample.get("type") == "compute":
            _normalize_teaching_reasoning_graph(sample)

    # Keep reasoning-only refreshes consistent with generation-time metrics.
    # Import lazily to avoid a module-level cycle: hybrid_pipeline imports the
    # reasoning renderer only when it writes a final dataset.
    from newclid.data_generation.hybrid_pipeline import (
        _final_teaching_difficulty_metrics,
    )

    for sample in enriched:
        if sample.get("type") != "compute":
            continue
        teaching_graph = sample.get("teaching_reasoning_graph")
        if not isinstance(teaching_graph, Mapping):
            continue
        metrics = _final_teaching_difficulty_metrics(
            teaching_graph,
            sample.get("chain") or sample.get("dataset_dependency_chain") or (),
        )
        sample["teaching_depth_metrics"] = metrics
        sample["difficulty_metric"] = metrics.get("metric_name")
        sample["difficulty_chain_node_count"] = metrics.get(
            "teaching_chain_node_count"
        )
        sample["raw_teaching_depth"] = metrics.get("raw_depth")
        sample["difficulty_depth"] = metrics.get("difficulty_depth")
        sample["discounted_transition_count"] = metrics.get(
            "discounted_transition_count", 0
        )
        sample["discounted_transitions"] = list(
            metrics.get("discounted_transitions") or ()
        )

    # First build every raw graph, then enrich teaching edges from sibling
    # candidates.  This is necessary when the selected teaching path and the
    # solver's root provenance path use different formulas.
    _attach_teaching_edge_reasoning(enriched, run_dir=run_dir)
    for sample in enriched:
        graph = sample.get("reasoning_graph")
        if not isinstance(graph, Mapping):
            continue
        sample["teaching_reasoning_text"] = build_teaching_reasoning_text(
            sample,
            raw_graph=graph,
        )
        sample["reasoning_text"] = sample["teaching_reasoning_text"]
        teaching_graph = sample.get("teaching_reasoning_graph")
        if isinstance(teaching_graph, Mapping):
            sample["reasoning_quality"] = dict(
                teaching_graph.get("reasoning_quality") or {}
            )
            sample["sft_eligible"] = bool(sample["reasoning_quality"].get("complete"))
    payload["samples"] = enriched
    payload["reasoning_export"] = {
        "schema_version": "reasoning_dag_v1",
        "rule_catalog_validation": rule_check,
        "compute_evidence_replayed": replay_compute_evidence,
    }
    final_dataset_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sidecar = run_dir / "reasoning_export.json"
    sidecar.write_text(json.dumps({"dataset": str(final_dataset_path), "rule_catalog_validation": rule_check,
                                   "samples": [{"id": s.get("id"), "type": s.get("type"), "reasoning_graph": s.get("reasoning_graph"), "provenance_reasoning_text": s.get("provenance_reasoning_text"), "teaching_reasoning_text": s.get("teaching_reasoning_text"), "reasoning_text": s.get("reasoning_text"), "reasoning_quality": s.get("reasoning_quality"), "sft_eligible": s.get("sft_eligible"), "teaching_reasoning_graph": s.get("teaching_reasoning_graph"), "subgoal_planning_steps": s.get("subgoal_planning_steps")} for s in enriched]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compute_samples = [item for item in enriched if item.get("type") == "compute"]
    incomplete = [
        item for item in compute_samples
        if not bool((item.get("reasoning_quality") or {}).get("complete"))
    ]
    missing_goals = sum(
        len((item.get("reasoning_quality") or {}).get("missing_goals") or ())
        for item in incomplete
    )
    evidence_missing_goals = sum(
        len((item.get("reasoning_quality") or {}).get("evidence_missing_goals") or ())
        for item in compute_samples
    )
    evidence_unresolved_goals = sum(
        len((item.get("reasoning_quality") or {}).get("evidence_unresolved_goals") or ())
        for item in compute_samples
    )
    generic_reasoning_goals = sum(
        len((item.get("reasoning_quality") or {}).get("generic_reasoning_goals") or ())
        for item in compute_samples
    )
    return {
        "path": str(final_dataset_path),
        "sidecar": str(sidecar),
        "sample_count": len(enriched),
        "compute_sample_count": len(compute_samples),
        "reasoning_complete_count": len(compute_samples) - len(incomplete),
        "reasoning_incomplete_count": len(incomplete),
        "reasoning_missing_goal_count": missing_goals,
        "reasoning_evidence_missing_goal_count": evidence_missing_goals,
        "reasoning_evidence_unresolved_goal_count": evidence_unresolved_goals,
        "reasoning_generic_goal_count": generic_reasoning_goals,
        "rule_catalog_validation": rule_check,
    }
