from __future__ import annotations

import re
from typing import Any

from newclid.dependencies.dependency import IN_PREMISES, NUMERIC_COMPUTE


REASON_LABELS = {
    IN_PREMISES: {"zh": "题目已知", "en": "given premise"},
    "Premise": {"zh": "题目已知", "en": "given premise"},
    "Angle3 Affine": {"zh": "角度线性关系消元", "en": "angle affine elimination"},
    "Length Affine": {"zh": "长度线性关系消元", "en": "length affine elimination"},
    "Area3 Affine": {"zh": "面积线性关系消元", "en": "area affine elimination"},
    "Ratio Chase": {"zh": "长度比例推理", "en": "ratio chase"},
    NUMERIC_COMPUTE: {"zh": "数值代数求解", "en": "numeric algebraic solve"},
    "NumericCompute": {"zh": "数值代数求解", "en": "numeric algebraic solve"},
    "Length Closure": {"zh": "长度闭包", "en": "length closure"},
    "Angle Closure": {"zh": "角度闭包", "en": "angle closure"},
}


RULE_METHOD_LABELS = {
    ("right_triangle_trig", "sinconst"): {
        "zh": "直角三角形 sin 定义",
        "en": "right-triangle sine definition",
    },
    ("right_triangle_trig", "cosconst"): {
        "zh": "直角三角形 cos 定义",
        "en": "right-triangle cosine definition",
    },
    ("right_triangle_trig", "tanconst"): {
        "zh": "直角三角形 tan 定义",
        "en": "right-triangle tangent definition",
    },
    ("right_triangle_definition", None): {
        "zh": "直角三角函数定义",
        "en": "right-triangle trigonometric definition",
    },
    ("pythagorean", None): {"zh": "勾股定理", "en": "Pythagorean theorem"},
    ("hypotenuse_midpoint", None): {
        "zh": "直角三角形斜边中点性质",
        "en": "hypotenuse midpoint theorem",
    },
    ("circle_radius", None): {"zh": "圆半径相等", "en": "equal radii of a circle"},
    ("midp", None): {"zh": "中点长度关系", "en": "midpoint length relation"},
    ("coll_between", None): {"zh": "共线线段加法", "en": "collinear segment addition"},
    ("coll_between_numeric", None): {"zh": "共线线段加法", "en": "collinear segment addition"},
    ("triangle_sum", None): {"zh": "三角形内角和", "en": "triangle angle sum"},
    ("diameter_right_angle", None): {
        "zh": "直径所对圆周角是直角",
        "en": "angle subtending a diameter is right",
    },
    ("circle_isosceles", None): {
        "zh": "圆中等腰三角形",
        "en": "isosceles triangle from equal radii",
    },
    ("perp", None): {"zh": "垂直得到直角", "en": "perpendicular gives a right angle"},
    ("same_ray_alias", None): {"zh": "同射线角关系", "en": "same-ray angle alias"},
    ("opp_ray_alias", None): {"zh": "对射线补角关系", "en": "opposite-ray angle alias"},
    ("between_opp", None): {"zh": "介于关系对应对射线", "en": "between-to-opposite-ray"},
    ("between_same_left", None): {"zh": "介于关系对应同射线", "en": "between-to-same-ray"},
    ("between_same_right", None): {"zh": "介于关系对应同射线", "en": "between-to-same-ray"},
    ("eqangle", None): {"zh": "等角转换", "en": "equal-angle conversion"},
    ("aconst", None): {"zh": "已知角度转换", "en": "known-angle conversion"},
    ("existing_angle3_const", None): {"zh": "已知三点角", "en": "existing three-point angle constant"},
    ("existing_angle3_eq", None): {"zh": "已知角相等", "en": "existing angle equality"},
    ("existing_angle3_supp", None): {"zh": "已知补角关系", "en": "existing supplementary-angle relation"},
    ("existing_angle3_affine", None): {"zh": "已知角度线性关系", "en": "existing angle affine relation"},
    ("length_affine", None): {"zh": "长度线性关系", "en": "length affine relation"},
    ("parallel_transversal_similarity", None): {"zh": "平行截线相似", "en": "parallel-transversal similarity"},
    ("trapezoid_midline", None): {"zh": "梯形中位线", "en": "trapezoid midline"},
    ("lconst", None): {"zh": "已知长度", "en": "known length"},
    ("cong", None): {"zh": "等长关系", "en": "segment congruence"},
    ("rconst", None): {"zh": "比例关系", "en": "constant ratio"},
    ("eqratio", None): {"zh": "比例方程", "en": "ratio equation"},
    ("simtri", None): {"zh": "相似三角形比例", "en": "similar-triangle ratio"},
    ("simtrir", None): {"zh": "相似三角形比例", "en": "similar-triangle ratio"},
    ("perimeter_definition", None): {"zh": "周长定义", "en": "perimeter definition"},
    ("radius_const", None): {"zh": "已知半径", "en": "known radius"},
    ("circumference_formula", None): {"zh": "圆周长公式", "en": "circumference formula"},
    ("angle_fallback", None): {"zh": "角度计算回退", "en": "angle-computation fallback"},
}


SOLVE_METHOD_LABELS = {
    "length_system_affine_query": {"zh": "高斯消元", "en": "Gaussian elimination"},
    "angle_system_affine_query": {"zh": "高斯消元", "en": "Gaussian elimination"},
    "local_symbolic_solve": {"zh": "符号方程求解", "en": "symbolic equation solving"},
    "algebraic_message_passing": {"zh": "代数消息传播", "en": "algebraic message passing"},
    "ratio_message_passing": {"zh": "比例消息传播", "en": "ratio message passing"},
    "angle_closure": {"zh": "角度闭包求解", "en": "angle closure"},
    "length_closure": {"zh": "长度闭包求解", "en": "length closure"},
    "coordinate_rationalized": {"zh": "坐标模型有理化验证", "en": "coordinate-model rationalization"},
}


BLOCKER_LABELS = {
    "missing_right_angle_for_trig_triangle": {
        "zh": "当前已有三角函数关系，但缺少对应直角",
        "en": "A trigonometric relation exists, but the matching right angle is missing.",
    },
    "missing_length_relation": {
        "zh": "缺少连接目标线段的长度关系",
        "en": "The target segment is not connected by enough length relations.",
    },
    "numerically_true_but_symbolically_unproven": {
        "zh": "数值上成立，但尚未形成严格符号证明",
        "en": "Numerically true, but not yet symbolically proven.",
    },
    "coordinate_model_only": {
        "zh": "当前只能依赖坐标模型，尚未形成严格符号证明",
        "en": "Currently only supported by the coordinate model, not yet by a strict symbolic proof.",
    },
    "single_vertex_angle_ambiguous": {
        "zh": "单点角目标不唯一",
        "en": "The single-vertex angle target is ambiguous.",
    },
    "tan_of_right_angle_undefined": {
        "zh": "目标正切在直角处未定义",
        "en": "The target tangent is undefined at a right angle.",
    },
}


ANGLE_RULE_BASES = (
    "angle3_const",
    "angle3_eq",
    "angle3_supp",
    "angle3_affine",
    "triangle_sum",
    "diameter_right_angle",
    "circle_isosceles",
    "perp",
    "para_simple",
    "same_ray_alias",
    "opp_ray_alias",
    "between_opp",
    "between_same_left",
    "between_same_right",
    "coll_numeric_topology",
    "eqangle",
    "aconst",
    "local_split",
    "parallel_transversal",
    "existing_angle3_const",
    "existing_angle3_eq",
    "existing_angle3_supp",
    "existing_angle3_affine",
)


RULE_NAME_EXTRA_LABELS = {
    "angle3_const": {"zh": "已知三点角", "en": "known three-point angle"},
    "angle3_eq": {"zh": "已知角相等", "en": "known equal angles"},
    "angle3_supp": {"zh": "已知补角关系", "en": "known supplementary angles"},
    "angle3_affine": {"zh": "角度线性关系", "en": "angle affine relation"},
    "local_split": {"zh": "角拆分", "en": "angle splitting"},
    "parallel_transversal": {"zh": "平行截线角关系", "en": "parallel transversal angle relation"},
    "lconst_log": {"zh": "已知长度", "en": "known length"},
    "l2const_log": {"zh": "已知平方长度", "en": "known squared length"},
    "cong_log": {"zh": "等长关系", "en": "segment congruence"},
    "rconst_log": {"zh": "比例关系", "en": "constant ratio"},
    "r2const_log": {"zh": "平方比例关系", "en": "squared ratio"},
    "eqratio_log": {"zh": "比例方程", "en": "ratio equation"},
    "midp_log": {"zh": "中点比例关系", "en": "midpoint ratio relation"},
    "simtri_log": {"zh": "相似三角形比例", "en": "similar-triangle ratio"},
    "simtrir_log": {"zh": "相似三角形比例", "en": "similar-triangle ratio"},
    "contri_log": {"zh": "全等三角形等长", "en": "congruent-triangle equality"},
    "contrir_log": {"zh": "全等三角形等长", "en": "congruent-triangle equality"},
    "perimeter_definition": {"zh": "周长定义", "en": "perimeter definition"},
    "radius_const": {"zh": "已知半径", "en": "known radius"},
    "circumference_formula": {"zh": "圆周长公式", "en": "circumference formula"},
    "right_triangle_definition": {"zh": "直角三角函数定义", "en": "right-triangle trigonometric definition"},
    "angle_fallback": {"zh": "角度计算回退", "en": "angle-computation fallback"},
    "arc_length_radius_formula": {"zh": "弧长半径公式", "en": "arc length-radius formula"},
    "arc_length_formula": {"zh": "弧长公式", "en": "arc length formula"},
    "central_angle_fallback": {"zh": "中心角回退", "en": "central-angle fallback"},
    "arc_order": {"zh": "弧分支信息", "en": "arc branch/order information"},
}


RULE_NAME_EXTRA_LABELS.update(
    {
        "teqarea": {"zh": "等面积关系", "en": "equal-area relation"},
        "trconst": {"zh": "面积比例关系", "en": "area-ratio relation"},
        "contri": {"zh": "全等三角形面积相等", "en": "congruent-triangle area equality"},
        "contrir": {"zh": "全等三角形面积相等", "en": "congruent-triangle area equality"},
        "midpoint_equal_area": {"zh": "中点等面积关系", "en": "midpoint equal-area relation"},
        "midpoint_split_area": {"zh": "中点分割面积关系", "en": "midpoint split-area relation"},
        "triangle_split_area": {"zh": "共线分割面积关系", "en": "collinear split-area relation"},
        "area3_affine_formula": {"zh": "面积线性关系", "en": "area affine relation"},
    }
)

RULE_NAME_EXTRA_LABELS.update(
    {
        "sconst": {"zh": "已知面积", "en": "known area"},
    }
)


def _normalize_lang(lang: str | None) -> str:
    return "en" if str(lang or "").lower().startswith("en") else "zh"


def _goal_text(goal: Any) -> str:
    if hasattr(goal, "to_str"):
        try:
            return goal.to_str()
        except Exception:
            pass
    return str(goal)


def _label_for(table: dict[Any, dict[str, str]], key: Any, *, lang: str) -> str | None:
    labels = table.get(key)
    if not labels:
        return None
    return labels.get(lang) or labels.get("zh") or labels.get("en")


def _dedup_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _normalize_rule_name(rule_name: str | None) -> str:
    name = str(rule_name or "")
    for prefix in ("promoted::", "angle_closure::", "length_closure::"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    for base in ANGLE_RULE_BASES:
        if name == base or name.startswith(base + "::"):
            return base
    legacy_bases = (
        "right_triangle_trig",
        "right_triangle_definition",
        "pythagorean",
        "hypotenuse_midpoint",
        "circle_radius",
        "midp",
        "coll_between",
        "coll_between_numeric",
        "length_affine",
        "lconst",
        "cong",
        "rconst",
        "eqratio",
        "simtri",
        "simtrir",
        "perimeter_definition",
        "radius_const",
        "circumference_formula",
        "angle_fallback",
    )
    for base in legacy_bases:
        if name == base or name.startswith(base + "::"):
            return base
    return name


def rule_name_label(
    rule_name: str | None,
    *,
    lang: str = "zh",
    source_predicates: list[str] | None = None,
) -> str:
    normalized = _normalize_rule_name(rule_name)
    predicates = [str(item) for item in (source_predicates or [])]
    trig_name = next(
        (name for name in predicates if name in {"sinconst", "cosconst", "tanconst"}),
        None,
    )
    return (
        _label_for(RULE_METHOD_LABELS, (normalized, trig_name), lang=lang)
        or _label_for(RULE_METHOD_LABELS, (normalized, None), lang=lang)
        or _label_for(RULE_NAME_EXTRA_LABELS, normalized, lang=lang)
        or normalized
    )


def _render_relation_lines(
    relations: list[dict[str, Any]],
    *,
    lang: str,
) -> list[str]:
    lines: list[str] = []
    for idx, relation in enumerate(relations, start=1):
        source_labels = _dedup_keep_order(
            [
                rule_name_label(
                    rule_name,
                    lang=lang,
                    source_predicates=list(relation.get("source_predicates") or []),
                )
                for rule_name in relation.get("rule_names") or []
            ]
        )
        involves = [str(item) for item in relation.get("related_quantities") or [] if item]
        equation = (
            relation.get("simplified_equation")
            or relation.get("equation")
            or ""
        )
        if lang == "en":
            line = (
                f"{idx}. {equation}; "
                f"Source: {' / '.join(source_labels) if source_labels else 'unknown'}"
            )
            if involves:
                line += f"; Involves: {', '.join(involves)}"
        else:
            line = (
                f"{idx}. {equation}；"
                f"来源：{' / '.join(source_labels) if source_labels else '未知'}"
            )
            if involves:
                line += f"；涉及：{'、'.join(involves)}"
        lines.append(line)
    return lines


def format_success(
    goal: Any,
    *,
    dependency: Any = None,
    debug: Any = None,
    before_facts: Any = None,
    after_facts: Any = None,
    include_premises: bool = False,
) -> dict[str, Any]:
    del before_facts, after_facts, include_premises
    conclusion = None
    reason = None
    if dependency is not None:
        statement = getattr(dependency, "statement", None)
        conclusion = _goal_text(statement) if statement is not None else _goal_text(goal)
        reason = getattr(dependency, "reason", None)
    else:
        conclusion = _goal_text(goal)
    lang = "zh"
    reason_text = _label_for(REASON_LABELS, reason, lang=lang) if reason else None
    explanation = f"已完成目标：{_goal_text(goal)}。"
    if reason_text:
        explanation += f" 来源：{reason_text}。"
    return {
        "status": "solved",
        "goal": _goal_text(goal),
        "conclusion": conclusion,
        "explanation": explanation,
        "raw_debug": debug if isinstance(debug, dict) else {"debug": debug},
    }


def format_failure(goal: Any, payload: Any, *, lang: str = "zh") -> dict[str, Any]:
    lang = _normalize_lang(lang)
    data = payload if isinstance(payload, dict) else {"raw_debug": payload}
    failure_code = (
        data.get("failure_code")
        or data.get("unsupported_reason")
        or data.get("reason")
        or "unknown_failure"
    )
    blocker = data.get("blocker") or _label_for(BLOCKER_LABELS, failure_code, lang=lang)
    if not blocker:
        blocker = (
            "Current information is insufficient."
            if lang == "en"
            else "当前条件不足。"
        )
    suggested = data.get("suggested_next_goals") or []
    return {
        "status": "failed",
        "goal": _goal_text(goal),
        "blocker": blocker,
        "failure_code": failure_code,
        "suggested_next_goals": suggested,
        "raw_debug": data,
    }


def format_lcompute_local_relations_feedback(
    debug: dict[str, Any],
    lang: str = "zh",
) -> str:
    lang = _normalize_lang(lang)
    seg = list(debug.get("target_segment") or [])
    target = "".join(str(x).upper() for x in seg) if len(seg) == 2 else str(debug.get("target_variable") or "AB")
    in_system = bool(debug.get("target_in_length_system"))
    relations = list(debug.get("target_local_relations") or [])
    pending_hints = list(debug.get("pending_formula_hints") or [])
    if lang == "en":
        lines = [f"Target: {target}", ""]
        lines.append(
            f"{target} has entered the length equation system."
            if in_system
            else f"{target} has not entered the length equation system."
        )
        if relations:
            lines.extend(["", "Existing relations:"])
            lines.extend(_render_relation_lines(relations, lang=lang))
        elif not in_system:
            lines.extend(["", f"No direct length equation currently contains {target}."])
        if pending_hints:
            lines.extend(["", "Pending formulas suggested by numeric evidence:"])
            lines.extend(
                f"{idx}. {str(row.get('message') or '')}"
                for idx, row in enumerate(pending_hints, start=1)
                if row.get("message")
            )
        return "\n".join(lines)

    lines = [f"目标：{target}", ""]
    lines.append(
        f"{target} 已进入长度方程系统。"
        if in_system
        else f"{target} 未进入长度方程系统。"
    )
    if relations:
        lines.extend(["", "已有关系："])
        lines.extend(_render_relation_lines(relations, lang=lang))
    elif not in_system:
        lines.extend(["", f"暂无直接包含 {target} 的长度方程。"])
    if pending_hints:
        lines.extend(["", "待触发公式："])
        lines.extend(
            f"{idx}. {str(row.get('message') or '')}"
            for idx, row in enumerate(pending_hints, start=1)
            if row.get("message")
        )
    return "\n".join(lines)


def format_rcompute_ratio_feedback(debug: dict[str, Any], lang: str = "zh") -> str | None:
    lang = _normalize_lang(lang)
    payload = debug.get("ratio_target_feedback") or {}
    if not payload:
        return None
    target = str(payload.get("target") or "AB / CD")
    left = str(payload.get("left_segment") or "AB")
    right = str(payload.get("right_segment") or "CD")
    left_in = bool(payload.get("left_in_ratio_system"))
    right_in = bool(payload.get("right_in_ratio_system"))
    target_relations = list(payload.get("target_relations") or [])
    left_relations = list(payload.get("left_relations") or [])
    right_relations = list(payload.get("right_relations") or [])

    if lang == "en":
        lines = [f"Target: {target}", ""]
        if left_in and right_in:
            lines.append(f"{left} and {right} have both entered the ratio equation system.")
        elif left_in:
            lines.append(f"{left} has entered the ratio equation system, but {right} has not.")
        elif right_in:
            lines.append(f"{right} has entered the ratio equation system, but {left} has not.")
        else:
            lines.append(f"{left} and {right} have both not entered the ratio equation system.")
        if target_relations:
            lines.extend(["", "Target ratio relations:"])
            lines.extend(_render_relation_lines(target_relations, lang=lang))
        if left_relations:
            lines.extend(["", f"Local relations for {left}:"])
            lines.extend(_render_relation_lines(left_relations, lang=lang))
        elif not left_in:
            lines.extend(["", f"No direct ratio relation for {left}."])
        if right_relations:
            lines.extend(["", f"Local relations for {right}:"])
            lines.extend(_render_relation_lines(right_relations, lang=lang))
        elif not right_in:
            lines.extend(["", f"No direct ratio relation for {right}."])
        return "\n".join(lines)

    lines = [f"目标：{target}", ""]
    if left_in and right_in:
        lines.append(f"{left}、{right} 均已进入比例方程系统。")
    elif left_in:
        lines.append(f"{left} 已进入比例方程系统，但 {right} 未进入比例方程系统。")
    elif right_in:
        lines.append(f"{right} 已进入比例方程系统，但 {left} 未进入比例方程系统。")
    else:
        lines.append(f"{left}、{right} 均未进入比例方程系统。")
    if target_relations:
        lines.extend(["", "目标比例关系："])
        lines.extend(_render_relation_lines(target_relations, lang=lang))
    if left_relations:
        lines.extend(["", f"{left} 的局部关系："])
        lines.extend(_render_relation_lines(left_relations, lang=lang))
    elif not left_in:
        lines.extend(["", f"{left} 暂无直接比例关系。"])
    if right_relations:
        lines.extend(["", f"{right} 的局部关系："])
        lines.extend(_render_relation_lines(right_relations, lang=lang))
    elif not right_in:
        lines.extend(["", f"{right} 暂无直接比例关系。"])
    return "\n".join(lines)


def format_affine_feedback(debug: dict[str, Any], lang: str = "zh") -> str | None:
    lang = _normalize_lang(lang)
    payload = debug.get("affine_feedback") or {}
    if not isinstance(payload, dict) or not payload:
        return None

    target_type = str(payload.get("target_type") or "")
    target_labels = {
        "length_affine": {"zh": "长度线性关系", "en": "length affine relation"},
        "angle3_affine": {"zh": "角度线性关系", "en": "angle affine relation"},
        "area3_affine": {"zh": "三角形面积线性关系", "en": "triangle-area affine relation"},
        "scompute_affine": {"zh": "面积线性表达式", "en": "area affine expression"},
    }

    def display_text(text: Any) -> str:
        shown = str(text or "")
        shown = re.sub(r"S\(triangle ([A-Z]+)\)", r"S(△\1)", shown)
        return shown

    if target_type == "scompute_affine":
        expression = display_text(payload.get("expression"))
        known_terms = [display_text(item) for item in payload.get("known_terms") or [] if item]
        missing_terms = [display_text(item) for item in payload.get("missing_terms") or [] if item]
        target_text = target_labels.get(target_type, {}).get(lang, target_type or "affine")
        if lang == "en":
            lines = [f"Target: {target_text}", ""]
            lines.append(f"Expression: {expression}")
            lines.append("Status: the current value of this expression cannot be determined.")
            if known_terms:
                lines.extend(["", "Known terms:"])
                lines.extend(f"{idx}. {item}" for idx, item in enumerate(known_terms, start=1))
            else:
                lines.extend(["", "Known terms: none"])
            if missing_terms:
                lines.extend(["", "Missing terms:"])
                lines.extend(f"{idx}. {item}" for idx, item in enumerate(missing_terms, start=1))
            else:
                lines.extend(["", "Missing terms: none"])
            return "\n".join(lines)

        lines = [f"目标：{target_text}", ""]
        lines.append(f"表达式：{expression}")
        lines.append("状态：当前无法确定表达式数值。")
        if known_terms:
            lines.extend(["", "已知项："])
            lines.extend(f"{idx}. {item}" for idx, item in enumerate(known_terms, start=1))
        else:
            lines.extend(["", "已知项：无"])
        if missing_terms:
            lines.extend(["", "缺少项："])
            lines.extend(f"{idx}. {item}" for idx, item in enumerate(missing_terms, start=1))
        else:
            lines.extend(["", "缺少项：无"])
        return "\n".join(lines)

    relation = display_text(payload.get("relation"))
    related_relations = list(payload.get("related_relations") or [])
    known_values = [display_text(item) for item in payload.get("known_values") or [] if item]
    unconnected_terms = [display_text(item) for item in payload.get("unconnected_terms") or [] if item]
    system = str(payload.get("system") or "")
    target_text = target_labels.get(target_type, {}).get(lang, target_type or "affine")

    if lang == "en":
        lines = [f"Target: {target_text}", ""]
        lines.append(f"Relation: {relation}")
        lines.append(f"Status: the current {system or 'affine'} system has not proven this relation.")
        if related_relations:
            lines.extend(["", "Related relations:"])
            lines.extend(_render_relation_lines(related_relations, lang=lang))
        else:
            lines.extend(["", "Related relations: none"])
        lines.append("")
        lines.append(f"Known values: {', '.join(known_values) if known_values else 'None'}")
        lines.append(f"Unconnected terms: {', '.join(unconnected_terms) if unconnected_terms else 'None'}")
        return "\n".join(lines)

    lines = [f"目标：{target_text}", ""]
    lines.append(f"关系：{relation}")
    lines.append(f"状态：当前{system or '仿射'}系统未能证明该关系。")
    if related_relations:
        lines.extend(["", "相关关系："])
        lines.extend(_render_relation_lines(related_relations, lang=lang))
    else:
        lines.extend(["", "相关关系：无"])
    lines.append("")
    lines.append(f"数值已知：{'；'.join(known_values) if known_values else '无'}")
    lines.append(f"未连接项：{'、'.join(unconnected_terms) if unconnected_terms else '无'}")
    return "\n".join(lines)


def format_pcompute_feedback(debug: dict[str, Any], lang: str = "zh") -> str:
    lang = _normalize_lang(lang)
    payload = debug.get("perimeter_feedback") or {}
    target = str(payload.get("target") or "P")
    formula = str(payload.get("formula") or target)
    missing = [str(item) for item in payload.get("missing_segments") or [] if item]
    if lang == "en":
        lines = [f"Target: {target}", "", f"Formula: {formula}."]
        if missing:
            lines.append(f"Currently missing side lengths: {', '.join(missing)}.")
        return "\n".join(lines)
    lines = [f"目标：{target}", "", f"公式：{formula}。"]
    if missing:
        lines.append(f"当前缺少边长：{'、'.join(missing)}。")
    return "\n".join(lines)


def _legacy_format_scompute_feedback_triangle_only(debug: dict[str, Any], lang: str = "zh") -> str | None:
    lang = _normalize_lang(lang)
    payload = debug.get("scompute_feedback") or {}
    if not isinstance(payload, dict) or not payload:
        return None
    if payload.get("shape") != "triangle":
        return None

    points = [str(item) for item in payload.get("points") or [] if item]
    tri = "".join(points) if points else "ABC"
    candidates = list(payload.get("formula_candidates") or [])
    fallback = payload.get("fallback")

    formula_labels = {
        "base_height": {"zh": "底高公式", "en": "base-height formula"},
        "sine_area": {"zh": "两边夹角正弦面积公式", "en": "two-sides-with-sine area formula"},
        "heron": {"zh": "海伦公式", "en": "Heron's formula"},
        "inradius": {"zh": "内切圆半径公式", "en": "inradius area formula"},
    }
    formula_labels.update(
        {
            "circle_area": {"zh": "圆面积公式", "en": "circle area formula"},
            "sector_area": {"zh": "扇形面积公式", "en": "sector area formula"},
        }
    )
    missing_summary_labels = {
        "side_lengths": {"zh": "边长", "en": "side lengths"},
        "altitudes": {"zh": "高线", "en": "altitudes"},
        "included_angle_sine": {"zh": "夹角正弦值", "en": "included-angle sine values"},
        "triangle_inradius": {"zh": "内切圆半径", "en": "triangle inradius"},
        "area_relations": {"zh": "面积关系", "en": "area relations"},
    }

    def localize_missing(candidate: dict[str, Any], item: str) -> str:
        if candidate.get("formula_name") == "base_height" and item == candidate.get("height_label"):
            if lang == "en":
                return f"{item}, namely the altitude from {candidate.get('height_vertex')} to {candidate.get('base_label')}"
            return f"{item}，即 {candidate.get('height_vertex')} 到 {candidate.get('base_label')} 的高"
        if candidate.get("formula_name") == "inradius" and item == "r":
            return "r, the triangle inradius" if lang == "en" else "r，即三角形内切圆半径"
        return item

    def pretty_formula(text: Any) -> str:
        return str(text or "").replace(" * ", " · ")

    if lang == "en":
        lines = [f"Target: S(triangle {tri})", ""]
        if not candidates and fallback == "no_formula_entry":
            missing_summary = ", ".join(
                missing_summary_labels.get(key, {}).get("en", str(key))
                for key in payload.get("missing_summary") or []
            )
            lines.append("There is currently no usable triangle-area formula entry.")
            lines.append(f"Missing: {missing_summary}.")
            return "\n".join(lines)
        for idx, candidate in enumerate(candidates, start=1):
            label = formula_labels.get(candidate.get("formula_name"), {}).get("en", str(candidate.get("formula_name") or "formula"))
            known = [str(item) for item in candidate.get("known") or [] if item]
            missing = [localize_missing(candidate, str(item)) for item in candidate.get("missing") or [] if item]
            lines.append(f"Candidate Formula {idx}: {label}")
            lines.append(f"Formula: {pretty_formula(candidate.get('formula'))}")
            lines.append(f"Known: {', '.join(known) if known else 'None'}")
            lines.append(f"Missing: {', '.join(missing) if missing else 'None'}")
            if idx != len(candidates):
                lines.append("")
        return "\n".join(lines)

    lines = [f"目标：S(△{tri})", ""]
    if not candidates and fallback == "no_formula_entry":
        missing_summary = "、".join(
            missing_summary_labels.get(key, {}).get("zh", str(key))
            for key in payload.get("missing_summary") or []
        )
        lines.append("当前没有可用的三角形面积公式入口。")
        lines.append(f"缺少：{missing_summary}。")
        return "\n".join(lines)
    for idx, candidate in enumerate(candidates, start=1):
        label = formula_labels.get(candidate.get("formula_name"), {}).get("zh", str(candidate.get("formula_name") or "公式"))
        known = [str(item) for item in candidate.get("known") or [] if item]
        missing = [localize_missing(candidate, str(item)) for item in candidate.get("missing") or [] if item]
        lines.append(f"候选公式 {idx}：{label}")
        lines.append(f"公式：{pretty_formula(candidate.get('formula'))}")
        lines.append(f"已知：{'、'.join(known) if known else '无'}")
        lines.append(f"缺少：{'、'.join(missing) if missing else '无'}")
        if idx != len(candidates):
            lines.append("")
    return "\n".join(lines)


def format_scompute_feedback(debug: dict[str, Any], lang: str = "zh") -> str | None:
    lang = _normalize_lang(lang)
    payload = debug.get("scompute_feedback") or {}
    if not isinstance(payload, dict) or not payload:
        return None

    shape = str(payload.get("shape") or "")
    points = [str(item) for item in payload.get("points") or [] if item]
    target = str(payload.get("target") or "")
    candidates = list(payload.get("formula_candidates") or [])
    area_relations = list(payload.get("area_system_relations") or [])
    fallback = payload.get("fallback")
    partial_expression = payload.get("partial_expression")
    unresolved_symbols = [
        str(item) for item in payload.get("unresolved_symbols") or [] if item
    ]

    formula_labels = {
        "base_height": {"zh": "底高公式", "en": "base-height formula"},
        "sine_area": {"zh": "两边夹角正弦面积公式", "en": "two-sides-with-sine area formula"},
        "heron": {"zh": "海伦公式", "en": "Heron's formula"},
        "inradius": {"zh": "内切圆半径面积公式", "en": "inradius area formula"},
        "rectangle_area": {"zh": "矩形面积公式", "en": "rectangle area formula"},
        "square_area": {"zh": "正方形面积公式", "en": "square area formula"},
        "diagonal_area": {"zh": "对角线面积公式", "en": "diagonal area formula"},
        "trapezoid_area": {"zh": "梯形面积公式", "en": "trapezoid area formula"},
        "regular_polygon_side": {"zh": "正多边形边长公式", "en": "regular-polygon side formula"},
        "regular_polygon_radius": {"zh": "正多边形外接圆半径公式", "en": "regular-polygon circumradius formula"},
        "regular_polygon_apothem": {"zh": "正多边形边心距公式", "en": "regular-polygon apothem formula"},
        "polygon_triangulation": {"zh": "多边形三角剖分公式", "en": "polygon triangulation formula"},
    }
    missing_summary_labels = {
        "side_lengths": {"zh": "边长", "en": "side lengths"},
        "altitudes": {"zh": "高线", "en": "altitudes"},
        "included_angle_sine": {"zh": "夹角正弦值", "en": "included-angle sine values"},
        "triangle_inradius": {"zh": "内切圆半径", "en": "triangle inradius"},
        "area_relations": {"zh": "面积关系", "en": "area relations"},
    }

    def display_target(text: str) -> str:
        shown = text or (f"S({shape} {''.join(points)})" if points else "S")
        if lang == "zh":
            shown = re.sub(r"S\(triangle ([A-Z]+)\)", r"S(△\1)", shown)
        return shown

    def display_text(text: Any) -> str:
        shown = str(text or "").replace(" * ", " · ")
        if lang == "zh":
            shown = re.sub(r"S\(triangle ([A-Z]+)\)", r"S(△\1)", shown)
        return shown

    def localize_missing(candidate: dict[str, Any], item: str) -> str:
        if candidate.get("formula_name") == "base_height" and item == candidate.get("height_label"):
            if lang == "en":
                return f"{item}, namely the altitude from {candidate.get('height_vertex')} to {candidate.get('base_label')}"
            return f"{item}，即 {candidate.get('height_vertex')} 到 {candidate.get('base_label')} 的高"
        if candidate.get("formula_name") == "inradius" and item == "r":
            return "r, the triangle inradius" if lang == "en" else "r，即三角形内切圆半径"
        return display_text(item)

    if lang == "en":
        lines = [f"Target: {display_target(target)}", ""]
        if partial_expression:
            lines.append(f"Current expression: {display_text(partial_expression)}")
            if unresolved_symbols:
                lines.append(f"Unresolved symbols: {', '.join(unresolved_symbols)}")
            lines.append("")
        if payload.get("target_in_area_system") and area_relations:
            lines.append(f"{display_target(target)} has entered the area relation system.")
            lines.append("")
            for idx, relation in enumerate(area_relations, start=1):
                label = rule_name_label(str(relation.get("relation_name") or ""), lang=lang) or "relation"
                known = [display_text(item) for item in relation.get("known") or [] if item]
                missing = [display_text(item) for item in relation.get("missing") or [] if item]
                lines.append(f"Area Relation {idx}: {label}")
                lines.append(f"Relation: {display_text(relation.get('equation'))}")
                lines.append(f"Known: {', '.join(known) if known else 'None'}")
                lines.append(f"Missing: {', '.join(missing) if missing else 'None'}")
                if idx != len(area_relations):
                    lines.append("")
            return "\n".join(lines)

        if not candidates and fallback == "no_formula_entry":
            missing_summary = ", ".join(
                missing_summary_labels.get(key, {}).get("en", str(key))
                for key in payload.get("missing_summary") or []
            )
            lines.append("There is currently no usable area formula entry.")
            if missing_summary:
                lines.append(f"Missing: {missing_summary}.")
            return "\n".join(lines)

        for idx, candidate in enumerate(candidates, start=1):
            label = formula_labels.get(candidate.get("formula_name"), {}).get(
                "en", str(candidate.get("formula_name") or "formula")
            )
            known = [display_text(item) for item in candidate.get("known") or [] if item]
            missing = [localize_missing(candidate, str(item)) for item in candidate.get("missing") or [] if item]
            lines.append(f"Candidate Formula {idx}: {label}")
            lines.append(f"Formula: {display_text(candidate.get('formula'))}")
            lines.append(f"Known: {', '.join(known) if known else 'None'}")
            lines.append(f"Missing: {', '.join(missing) if missing else 'None'}")
            if idx != len(candidates):
                lines.append("")
        return "\n".join(lines)

    lines = [f"目标：{display_target(target)}", ""]
    if partial_expression:
        lines.append(f"当前已得到表达式：{display_text(partial_expression)}")
        if unresolved_symbols:
            lines.append(f"尚未解出的量：{'、'.join(unresolved_symbols)}")
        lines.append("")
    if payload.get("target_in_area_system") and area_relations:
        lines.append(f"{display_target(target)} 已进入面积关系系统。")
        lines.append("")
        for idx, relation in enumerate(area_relations, start=1):
            label = rule_name_label(str(relation.get("relation_name") or ""), lang=lang) or "关系"
            known = [display_text(item) for item in relation.get("known") or [] if item]
            missing = [display_text(item) for item in relation.get("missing") or [] if item]
            lines.append(f"面积关系 {idx}：{label}")
            lines.append(f"关系：{display_text(relation.get('equation'))}")
            lines.append(f"已知：{'、'.join(known) if known else '无'}")
            lines.append(f"缺少：{'、'.join(missing) if missing else '无'}")
            if idx != len(area_relations):
                lines.append("")
        return "\n".join(lines)

    if not candidates and fallback == "no_formula_entry":
        missing_summary = "、".join(
            missing_summary_labels.get(key, {}).get("zh", str(key))
            for key in payload.get("missing_summary") or []
        )
        lines.append("当前没有可用的面积公式入口。")
        if missing_summary:
            lines.append(f"缺少：{missing_summary}。")
        return "\n".join(lines)

    for idx, candidate in enumerate(candidates, start=1):
        label = formula_labels.get(candidate.get("formula_name"), {}).get(
            "zh", str(candidate.get("formula_name") or "公式")
        )
        known = [display_text(item) for item in candidate.get("known") or [] if item]
        missing = [localize_missing(candidate, str(item)) for item in candidate.get("missing") or [] if item]
        lines.append(f"候选公式 {idx}：{label}")
        lines.append(f"公式：{display_text(candidate.get('formula'))}")
        lines.append(f"已知：{'、'.join(known) if known else '无'}")
        lines.append(f"缺少：{'、'.join(missing) if missing else '无'}")
        if idx != len(candidates):
            lines.append("")
    return "\n".join(lines)


def format_radius_compute_feedback(debug: dict[str, Any], lang: str = "zh") -> str:
    lang = _normalize_lang(lang)
    payload = debug.get("radius_feedback") or {}
    center = str(payload.get("center") or "O")
    target = str(payload.get("target") or f"radius({center})")
    in_system = bool(payload.get("target_in_radius_system"))
    known_radius = payload.get("known_radius")
    relations = list(payload.get("local_relations") or [])
    missing = [str(item) for item in payload.get("missing_lengths") or [] if item]
    if lang == "en":
        lines = [f"Target: {target}", ""]
        lines.append(
            f"radius({center}) has entered the radius relation."
            if in_system
            else f"radius({center}) has not entered the radius relation."
        )
        if known_radius is not None:
            lines.append(f"{target} = {known_radius}.")
        elif relations:
            lines.extend(["", "Existing relations:"])
            lines.extend(_render_relation_lines(relations, lang=lang))
        if missing:
            lines.extend(["", f"Currently missing lengths: {', '.join(missing)}."])
        return "\n".join(lines)
    lines = [f"目标：{target}", ""]
    lines.append(
        f"radius({center}) 已进入半径关系。"
        if in_system
        else f"radius({center}) 未进入半径关系。"
    )
    if known_radius is not None:
        lines.append(f"{target} = {known_radius}。")
    elif relations:
        lines.extend(["", "已有关系："])
        lines.extend(_render_relation_lines(relations, lang=lang))
    if missing:
        lines.extend(["", f"当前缺少长度：{'、'.join(missing)}。"])
    return "\n".join(lines)


def format_circumference_compute_feedback(debug: dict[str, Any], lang: str = "zh") -> str:
    lang = _normalize_lang(lang)
    payload = debug.get("circumference_feedback") or {}
    center = str(payload.get("center") or "O")
    formula = str(payload.get("formula") or f"C({center}) = 2πr({center})")
    radius_feedback = payload.get("radius_feedback") or {}
    radius_status = str(payload.get("radius_status") or "missing")
    if lang == "en":
        lines = [f"Target: circumference({center})", "", f"Formula: {formula}."]
        if radius_status == "known":
            lines.append(f"radius({center}) already has a known value: {radius_feedback.get('known_radius')}.")
        elif radius_status == "entered":
            missing = [str(item) for item in radius_feedback.get("missing_lengths") or [] if item]
            if missing:
                lines.append(f"radius({center}) has entered the radius relation, but {', '.join(missing)} is missing.")
            else:
                lines.append(f"radius({center}) has entered the radius relation.")
        else:
            lines.append(f"radius({center}) has not entered the radius relation.")
        return "\n".join(lines)
    lines = [f"目标：circumference({center})", "", f"公式：{formula}。"]
    if radius_status == "known":
        lines.append(f"radius({center}) 已有半径常量：{radius_feedback.get('known_radius')}。")
    elif radius_status == "entered":
        missing = [str(item) for item in radius_feedback.get("missing_lengths") or [] if item]
        if missing:
            lines.append(f"radius({center}) 已进入半径关系，但缺少 {'、'.join(missing)} 的长度。")
        else:
            lines.append(f"radius({center}) 已进入半径关系。")
    else:
        lines.append(f"radius({center}) 未进入半径关系。")
    return "\n".join(lines)


def format_angle3_compute_feedback(debug: dict[str, Any], lang: str = "zh") -> str | None:
    lang = _normalize_lang(lang)
    payload = debug.get("angle3_target_feedback") or {}
    if not payload:
        return None
    target = str(payload.get("target") or "∠ABC")
    target_in = bool(payload.get("target_in_angle_system"))
    target_const = payload.get("target_const")
    relations = list(payload.get("target_local_relations") or [])
    if lang == "en":
        lines = [f"Target: {target}", ""]
        lines.append(
            f"{target} has entered the angle equation system."
            if target_in
            else f"{target} has not entered the angle equation system."
        )
        if target_const:
            lines.extend(["", "Known angle constant:", f"{target} = {target_const}"])
        if relations:
            lines.extend(["", "Existing angle relations:"])
            lines.extend(_render_relation_lines(relations, lang=lang))
        elif not target_const:
            lines.extend(["", f"No strict angle relation directly contains {target}."])
        return "\n".join(lines)
    lines = [f"目标：{target}", ""]
    lines.append(
        f"{target} 已进入角度方程系统。"
        if target_in
        else f"{target} 未进入角度方程系统。"
    )
    if target_const:
        lines.extend(["", "已有角度常量：", f"{target} = {target_const}"])
    if relations:
        lines.extend(["", "已有角度关系："])
        lines.extend(_render_relation_lines(relations, lang=lang))
    elif not target_const:
        lines.extend(["", f"暂无直接包含 {target} 的严格角度关系。"])
    return "\n".join(lines)


def format_trig_compute_feedback(debug: dict[str, Any], lang: str = "zh") -> str | None:
    lang = _normalize_lang(lang)
    payload = debug.get("trig_target_feedback") or {}
    if not isinstance(payload, dict) or not payload:
        return None
    target = str(payload.get("target") or "sin∠ABC")
    target_kind = str(payload.get("target_kind") or "")
    angle = str(payload.get("angle") or "")
    target_in = bool(payload.get("target_in_trig_relations"))
    relations = list(payload.get("target_local_relations") or [])
    fallback_goal = payload.get("angle_fallback_goal")
    ambiguous = bool(payload.get("single_vertex_ambiguous"))
    candidates = [str(item) for item in payload.get("candidate_neighbors") or [] if item]
    undefined_reason = str(payload.get("undefined_reason") or "")

    if ambiguous:
        vertex_name = target[target.find("(") + 1 : target.rfind(")")] if "(" in target and ")" in target else "A"
        if lang == "en":
            lines = [f"Target: {target}", ""]
            lines.append(f"Cannot uniquely determine the angle at {vertex_name}.")
            if candidates:
                lines.append(f"Candidate neighbors: {', '.join(candidates)}.")
            lines.append(f"Please specify the target angle explicitly, for example {target_kind}_compute B A C.")
            return "\n".join(lines)
        lines = [f"目标：{target}", ""]
        lines.append(f"无法唯一确定 {vertex_name} 处的角。")
        if candidates:
            lines.append(f"候选邻点：{'、'.join(candidates)}。")
        lines.append(f"请明确目标角，例如 {target_kind}_compute B A C。")
        return "\n".join(lines)

    if undefined_reason == "tan_of_right_angle_undefined":
        if lang == "en":
            lines = [f"Target: {target}", ""]
            lines.append(f"{target} is undefined in the current right-angle configuration.")
            lines.append(f"Reason: {angle or 'the target angle'} is a right angle.")
            return "\n".join(lines)
        lines = [f"目标：{target}", ""]
        lines.append(f"{target} 在当前直角结构下未定义。")
        lines.append(f"原因：{angle or '目标角'} 是直角。")
        return "\n".join(lines)

    missing = _dedup_keep_order(
        [
            str(item)
            for relation in relations
            for item in relation.get("missing_quantities") or []
            if item
        ]
    )

    if lang == "en":
        lines = [f"Target: {target}", ""]
        if target_in:
            lines.append(f"{target} has entered the trigonometric relation system.")
            if relations:
                lines.extend(["", "Existing relations:"])
                lines.extend(_render_relation_lines(relations, lang=lang))
            if missing:
                lines.extend(["", f"Currently missing the lengths of: {', '.join(missing)}."])
        else:
            lines.append(f"{target} has not entered the trigonometric relation system.")
            if angle:
                lines.append(f"Currently you may need to compute {angle} first.")
            if fallback_goal:
                lines.append(f"Suggested next goal: {fallback_goal}.")
        return "\n".join(lines)

    lines = [f"目标：{target}", ""]
    if target_in:
        lines.append(f"{target} 已进入直角三角函数关系。")
        if relations:
            lines.extend(["", "已有关系："])
            lines.extend(_render_relation_lines(relations, lang=lang))
        if missing:
            lines.extend(["", f"当前缺少：{'、'.join(missing)} 的长度。"])
    else:
        lines.append(f"{target} 未进入三角函数关系。")
        if angle:
            lines.append(f"当前可能需要先计算 {angle}。")
        if fallback_goal:
            lines.append(f"建议下一步目标：{fallback_goal}。")
    return "\n".join(lines)


def _arc_central_angle_text(payload: dict[str, Any]) -> str:
    points = [str(item) for item in payload.get("points") or [] if item]
    center = str(payload.get("center") or "")
    if len(points) >= 2 and center:
        return f"∠{points[0]}{center}{points[-1]}"
    return "central angle"


def format_arc_measure_compute_feedback(
    debug: dict[str, Any], lang: str = "zh"
) -> str | None:
    lang = _normalize_lang(lang)
    payload = debug.get("arc_measure_feedback") or {}
    if not isinstance(payload, dict) or not payload:
        return None

    target = str(payload.get("target") or "m(arc_O AB)")
    target_in = bool(payload.get("target_in_arc_measure_relations"))
    relations = list(payload.get("relations") or [])
    missing = [str(item) for item in payload.get("missing_quantities") or [] if item]
    fallback_goal = payload.get("angle_fallback_goal")
    missing_arc_order = bool(payload.get("missing_arc_order"))
    central_angle = _arc_central_angle_text(payload)
    suggested = [str(item) for item in payload.get("suggested_next_goals") or [] if item]

    if lang == "en":
        lines = [f"Target: {target}", ""]
        if missing_arc_order:
            lines.append("Current arc branch/order information is missing.")
            lines.append(
                "Cannot determine whether the intermediate point lies on the minor arc or the major arc."
            )
            lines.append(
                "Please provide an arc_measure_const statement or a condition that fixes the arc order."
            )
            return "\n".join(lines)

        if target_in:
            lines.append(f"{target} has entered the arc length-radius relation.")
            if relations:
                lines.extend(["", "Existing relations:"])
                lines.extend(_render_relation_lines(relations, lang=lang))
            if missing:
                lines.extend(["", f"Currently missing: {', '.join(missing)}."])
            if suggested:
                lines.append(f"Suggested next goal: {' or '.join(suggested)}.")
            return "\n".join(lines)

        lines.append("No usable arc-measure relation is currently available.")
        lines.append(f"You may first compute the central angle {central_angle}.")
        if fallback_goal:
            lines.append(f"Suggested next goal: {fallback_goal}.")
        return "\n".join(lines)

    lines = [f"目标：{target}", ""]
    if missing_arc_order:
        lines.append("当前缺少弧分支信息。")
        lines.append("无法判断中间点位于小弧还是大弧上。")
        lines.append("请补充 arc_measure_const，或提供能够确定弧顺序的条件。")
        return "\n".join(lines)

    if target_in:
        lines.append(f"{target} 已进入弧长-半径关系。")
        if relations:
            lines.extend(["", "已有关系："])
            lines.extend(_render_relation_lines(relations, lang=lang))
        if missing:
            lines.extend(["", f"当前缺少：{'、'.join(missing)}。"])
        if suggested:
            lines.append(f"建议下一步目标：{' 或 '.join(suggested)}。")
        return "\n".join(lines)

    lines.append("当前未找到可用的弧度量关系。")
    lines.append(f"可以先尝试计算中心角 {central_angle}。")
    if fallback_goal:
        lines.append(f"建议下一步目标：{fallback_goal}。")
    return "\n".join(lines)


def format_arc_length_compute_feedback(
    debug: dict[str, Any], lang: str = "zh"
) -> str | None:
    lang = _normalize_lang(lang)
    payload = debug.get("arc_length_feedback") or {}
    if not isinstance(payload, dict) or not payload:
        return None

    target = str(payload.get("target") or "L(arc_O AB)")
    formula = str(payload.get("formula") or "")
    radius_status = str(payload.get("radius_status") or "missing")
    arc_measure_status = str(payload.get("arc_measure_status") or "missing")
    missing = [str(item) for item in payload.get("missing_quantities") or [] if item]
    suggested = [str(item) for item in payload.get("suggested_next_goals") or [] if item]

    if lang == "en":
        lines = [f"Target: {target}", ""]
        lines.append(f"{target} has entered the arc length formula:")
        if formula:
            lines.append(formula)
        if arc_measure_status == "missing_order":
            lines.extend(
                [
                    "",
                    "Current arc branch/order information is missing.",
                    "Cannot determine the requested minor/major arc branch.",
                ]
            )
            return "\n".join(lines)
        if missing:
            lines.extend(["", f"Currently missing: {', '.join(missing)}."])
        if suggested:
            lines.append(f"Suggested next goal: {' or '.join(suggested)}.")
        return "\n".join(lines)

    lines = [f"目标：{target}", ""]
    lines.append(f"{target} 已进入弧长公式：")
    if formula:
        lines.append(formula)
    if arc_measure_status == "missing_order":
        lines.extend(["", "当前缺少弧分支信息。", "无法确定请求的是小弧还是大弧。"])
        return "\n".join(lines)
    if missing:
        lines.extend(["", f"当前缺少：{'、'.join(missing)}。"])
    if suggested:
        lines.append(f"建议下一步目标：{' 或 '.join(suggested)}。")
    return "\n".join(lines)
