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
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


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
    "angle3_topology": "角的几何关系",
    "triangle_sum": "三角形内角和",
}

_PEDAGOGICAL_FORMULAS = {
    "law_of_cosines", "law_of_sines", "pythagorean", "heron_area",
    "triangle_area_sine", "triangle_area_base_height", "right_triangle_sin",
    "right_triangle_cos", "right_triangle_tan", "trig_to_angle3", "triangle_sum",
}

_LEGACY_FORMULA_INDEX_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_REPLAYED_COMPUTE_EVENT_CACHE: dict[str, list[dict[str, Any]]] = {}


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
        return f"∠{tokens[1]}{tokens[2]}{tokens[3]} 的度数"
    if len(tokens) == 4 and tokens[0] in {"sin_compute", "cos_compute", "tan_compute"}:
        return f"{tokens[0].split('_', 1)[0]}∠{tokens[1]}{tokens[2]}{tokens[3]}"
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


def display_statement(statement: Any) -> str:
    raw = str(statement or "").strip()
    # Formula metadata sometimes serialises angle facts in a compact
    # ``predicate[a,b,c,...]`` form rather than the DSL token form.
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
    if len(t) == 5 and t[0] == "para": return f"{point(t[1])}{point(t[2])} ∥ {point(t[3])}{point(t[4])}"
    if len(t) == 5 and t[0] == "perp": return f"{point(t[1])}{point(t[2])} ⟂ {point(t[3])}{point(t[4])}"
    if len(t) == 4 and t[0] == "coll": return f"{point(t[1])}、{point(t[2])}、{point(t[3])} 三点共线"
    if len(t) == 4 and t[0] == "ncoll": return f"{point(t[1])}、{point(t[2])}、{point(t[3])} 三点不共线"
    if len(t) == 4 and t[0] == "midp": return f"{point(t[1])} 是 {point(t[2])}{point(t[3])} 的中点"
    if len(t) >= 5 and t[0] == "cyclic": return f"{'、'.join(t[1:])} 四点共圆"
    if len(t) == 7 and t[0] == "angle3_eq": return f"∠{t[1]}{t[2]}{t[3]} = ∠{t[4]}{t[5]}{t[6]}"
    if len(t) == 9 and t[0] == "eqangle": return f"∠({t[1]}{t[2]}, {t[3]}{t[4]}) = ∠({t[5]}{t[6]}, {t[7]}{t[8]})"
    if len(t) == 9 and t[0] in {"eqratio", "eqratio3"}:
        return f"{t[1]}{t[2]}/{t[3]}{t[4]} = {t[5]}{t[6]}/{t[7]}{t[8]}"
    if len(t) == 6 and t[0] == "aconst":
        return f"∠({t[1]}{t[2]}, {t[3]}{t[4]}) = {t[5]}"
    if len(t) == 5 and t[0] == "angle3_const":
        return f"∠{t[1]}{t[2]}{t[3]} = {t[4]}"
    if len(t) == 4 and t[0] == "lconst":
        return f"{t[1]}{t[2]} = {t[3]}"
    return str(statement or "未知关系")


def _formula_name(formula_id: Any) -> str:
    value = str(formula_id or "")
    return value.split(":", 1)[0] or "symbolic_formula"


def formula_display(formula_id: Any) -> str:
    name = _formula_name(formula_id)
    return _FORMULA_NL.get(name, "已验证的符号关系")


def _math_symbol(symbol: Any) -> str:
    """Return a compact mathematical label, suitable for an equation."""
    parts = str(symbol or "").split("__")
    if len(parts) == 3 and parts[0] == "LEN":
        return f"{parts[1].upper()}{parts[2].upper()}"
    if len(parts) == 4 and parts[0] in {"ANG3", "ANGLE3"}:
        return f"∠{parts[1].upper()}{parts[2].upper()}{parts[3].upper()}"
    if len(parts) == 4 and parts[0] in {"SIN", "COS", "TAN"}:
        return f"{parts[0].lower()}∠{parts[1].upper()}{parts[2].upper()}{parts[3].upper()}"
    return str(symbol or "")


_SERIALIZED_SYMBOL_RE = re.compile(
    r"(?:LEN|ANG3|ANGLE3|SIN|COS|TAN)(?:__[A-Za-z0-9]+)+"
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
    return tuple(statements)


def _construction_length_constants(sample: Mapping[str, Any]) -> dict[str, str]:
    values: dict[str, str] = {}
    for statement in _construction_statements(sample):
        tokens = statement.split()
        if len(tokens) == 4 and tokens[0] == "lconst":
            values[f"LEN__{tokens[1]}__{tokens[2]}"] = tokens[3]
            values[f"LEN__{tokens[2]}__{tokens[1]}"] = tokens[3]
    return values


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
) -> list[str]:
    known: list[str] = []
    known_values = known_values or {}
    for item in (evidence or {}).get("known_inputs") or ():
        if not isinstance(item, Mapping):
            continue
        symbol = str(item.get("symbol") or "")
        label = _math_symbol(symbol)
        value = item.get("value")
        known.append(f"{label}={value}" if value not in (None, "") else label)
    for symbol in known_symbols:
        symbol = str(symbol)
        label = _math_symbol(symbol)
        if not label or any(item.split("=", 1)[0] == label for item in known):
            continue
        value = known_values.get(symbol)
        known.append(f"{label}={value}" if value not in (None, "") else label)
    return list(dict.fromkeys(known)) or fallback_inputs


def _formula_application_local_reasoning(
    *,
    event: Mapping[str, Any],
    details: Mapping[str, Any] | None,
    output: str,
    fallback_inputs: list[str],
) -> tuple[str, str, str] | None:
    evidence = _formula_application_evidence(event)
    if evidence is None or details is None:
        return None
    known = _known_input_text(evidence, fallback_inputs)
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
    equations = list(dict.fromkeys(item for item in equations if item))
    facts = _clause_join(known)
    structure_text = _clause_join(structural_facts)
    premise = (
        f"当前已知{facts}" + (f"，且{structure_text}" if structure_text else "")
        if facts else f"当前条件中已有{structure_text}" if structure_text else "当前可使用已验证的关系"
    )
    equation_text = _clause_join(equations, separator="；")
    if not equation_text:
        return None
    planning = f"{premise}。由{equation_text}可建立{output}的关系。"
    derivation = f"结合这些已知关系，可以求出{output}。"
    return planning, derivation, "equation_system"


def _affine_local_reasoning(
    *,
    event: Mapping[str, Any],
    output: str,
    fallback_inputs: list[str],
    sample: Mapping[str, Any],
    semantic_details: Mapping[str, Any] | None,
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
    )
    structural_facts: list[str] = []
    equations: list[str] = []
    semantic_relation = _semantic_equation_display(
        (semantic_details or {}).get("equation")
    )
    if semantic_relation:
        equations.append(semantic_relation)
    if semantic_details:
        metadata = semantic_details.get("metadata") or {}
        formula_name = str(semantic_details.get("formula_name") or "")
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
            if left and middle and right:
                structural_facts.append(
                    f"{left}、{middle}、{right}三点共线且{middle}位于{left}{right}上"
                )
    if not semantic_relation:
        for fact in evidence.get("relative_facts") or ():
            if not isinstance(fact, Mapping):
                continue
            structural_facts.extend(display_statement(item) for item in fact.get("support_statements") or ())
            source_equation = _equation_display(fact.get("source_equation"))
            if source_equation:
                equations.append(source_equation)
        for row in evidence.get("equations") or ():
            if not isinstance(row, Mapping):
                continue
            equation = _equation_display(row.get("equation"))
            if equation:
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
        if facts else f"当前条件中已有{structure_text}" if structure_text else "当前可使用已验证的关系"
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
    planning = f"{premise}。可利用已验证的长度关系建立{output}的关系。"
    derivation = f"由这些已知关系，可以求出{output}。"
    return planning, derivation, "equation_system_partial"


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


def _read_compute_events(sample: Mapping[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    raw = sample.get("raw_candidate") or {}
    debug = raw.get("discovery_debug") if isinstance(raw, Mapping) else {}
    events: list[dict[str, Any]] = []
    target = debug.get("target_event") if isinstance(debug, Mapping) else None
    if isinstance(target, Mapping): events.append(dict(target))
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
    unique: dict[str, dict[str, Any]] = {}
    for event in events:
        event_id = str(event.get("event_id") or "")
        if event_id: unique[event_id] = event
    return list(unique.values())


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
    events.extend(dict(item) for item in replayed_events if isinstance(item, Mapping))
    target_goal = str(sample.get("a_goal") or "")
    by_id = {str(event.get("event_id")): event for event in events if event.get("event_id")}
    formulas = _formula_details(sample)
    if legacy_formula_index:
        formulas.update({str(key): dict(value) for key, value in legacy_formula_index.items()})
    targets = [event for event in events if _event_goal(event) == target_goal]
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
            affine_text = _affine_local_reasoning(
                event=event,
                output=output,
                fallback_inputs=input_display,
                sample=sample,
                semantic_details=semantic_details,
            ) if formula_id == "length_affine_linearization" else None
            formula_text = _formula_application_local_reasoning(
                event=event,
                details=details,
                output=output,
                fallback_inputs=input_display,
            ) if (formula_kind == "pythagorean" or not pedagogical) else None
            if affine_text is not None:
                planning, derivation, pedagogical_status = affine_text
                template_key = "compute_minimal_equation_system"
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
                planning = (f"为确定{output}，求解器需要联立{_join(input_display)}相关的已验证符号关系。"
                            if input_display else f"为确定{output}，求解器使用了已验证的符号关系联立。")
                derivation = f"由这些已验证关系，可以求出{output}。"
                pedagogical_status = "symbolic_fallback"
                template_key = "compute_symbolic_fallback"
            edges.append({"id": f"edge:{event_id}", "kind": "formula_application", "inputs": inputs, "output": node_id,
                          "operator": {"formula_id": pedagogical_formula_id, "formula_name": _formula_name(pedagogical_formula_id), "display": formula,
                          "solver_formula_id": formula_id, "support_formula_ids": support_formula_ids},
                          "all_inputs_required": True, "evidence": {"event_id": event_id, "support_event_ids": support_ids,
                          "effective_input_symbols": list(event.get("effective_input_symbols") or ())},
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
        tag = "第 0 层（可直接由题设和已验证关系得到）" if level == 0 else f"第 {level} 层（前提齐备后可并行推出）"
        paragraphs.append(tag + "：")
        for edge in layer_edges:
            paragraphs.append(edge["local_reasoning"]["planning"] + edge["local_reasoning"]["derivation"])
    fallback_count = sum(
        edge["local_reasoning"]["pedagogical_status"] == "symbolic_fallback"
        for edge in ordered_edges
    )
    return {"schema_version": "reasoning_dag_v1", "root": root, "nodes": list(nodes.values()), "hyperedges": ordered_edges,
            "topological_layers": [sorted(items) for _, items in sorted(layers.items())],
            "quality": {"event_evidence_complete": target is not None, "cycle_detected": bool(pending),
                        "symbolic_fallback_edge_count": fallback_count,
                        "pedagogical_status": "ready" if not fallback_count else "contains_symbolic_fallback"},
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

    relevant_base_nodes: dict[str, Mapping[str, Any]] = {}
    for edge in raw_edges:
        for input_id in edge.get("inputs") or ():
            node = raw_nodes.get(str(input_id))
            if node and node.get("kind") == "available_quantity":
                relevant_base_nodes[str(input_id)] = node

    paragraphs = [
        f"当前目标是求{display_goal(target)}。",
        "以下按依赖 DAG 分层；同一层的量可并行准备。",
    ]
    base_displays = [str(node.get("display") or node.get("symbol") or "") for node in relevant_base_nodes.values()]
    if base_displays:
        paragraphs.append(f"第 0 层（已知或已可用）：{_join(base_displays)}。")

    edge_by_goal: dict[str, Mapping[str, Any]] = {}
    for edge in raw_edges:
        output_node = raw_nodes.get(str(edge.get("output")))
        if output_node and output_node.get("goal"):
            edge_by_goal[str(output_node["goal"])] = edge

    formula = sample.get("reasoning_core_formula")
    formula_name = str(formula.get("formula_name") or "") if isinstance(formula, Mapping) else ""
    has_teaching_evidence = any(
        isinstance(edge.get("local_reasoning"), Mapping)
        for edge in teaching_edge_by_goal.values()
    )
    if formula_name != "triangle_area_base_height" and not has_teaching_evidence:
        return str(raw_graph.get("reasoning_text") or "")

    layers = teaching_graph.get("topological_layers") or ()
    for level, layer in enumerate(layers, 1):
        goals = [str(goal) for goal in layer if str(goal)]
        if not goals:
            continue
        rendered: list[str] = []
        for goal in goals:
            if goal == target and formula_name == "triangle_area_base_height":
                sentence = _teaching_base_height_sentence(sample)
                if sentence:
                    rendered.append(sentence)
                continue
            edge = teaching_edge_by_goal.get(goal) or edge_by_goal.get(goal)
            local = edge.get("local_reasoning") if edge else None
            if isinstance(local, Mapping):
                planning = str(local.get("planning") or "").strip()
                derivation = str(local.get("derivation") or "").strip()
                if planning or derivation:
                    rendered.append(planning + derivation)
        if rendered:
            paragraphs.append(
                f"第 {level} 层（前提齐备后可{'并行' if len(goals) > 1 else ''}推出）："
            )
            paragraphs.extend(rendered)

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
    condition = f"要应用{rule}，直接前提是{_join(premise_display)}。" if premise_display else f"该步没有保存可展示的直接前提，不能把它写成完整定理证明。"
    support = f"本轮引入的关联事实为{_join(support_display)}。" if support_display and set(source_b) != set(premises) else ""
    result = f"由{_join(premise_display)}，根据{rule}，可推出{output}。" if premise_display else "该样本仅保留求解器结论，不生成强断言式推理文本。"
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

    if not isinstance(graph, Mapping):
        return None, None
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
        if output_goal == goal:
            local = edge.get("local_reasoning")
            operator = edge.get("operator")
            return (
                dict(local) if isinstance(local, Mapping) else None,
                dict(operator) if isinstance(operator, Mapping) else None,
            )
    return None, None


def _attach_teaching_edge_reasoning(samples: list[dict[str, Any]]) -> None:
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
                # The root edge already carries the selected teaching formula;
                # do not copy the root's raw provenance wording (for example
                # Heron's formula) back into a base-height teaching edge.
                edge.pop("local_reasoning", None)
                edge.pop("operator", None)
                continue
            if isinstance(edge.get("local_reasoning"), Mapping):
                continue
            child = by_id.get(str(edge.get("candidate_id") or "")) or by_goal.get(output_goal)
            local, operator = _graph_local_reasoning_for_goal(
                child.get("reasoning_graph") if isinstance(child, Mapping) else None,
                output_goal,
            )
            if local is not None:
                edge["local_reasoning"] = local
            if operator is not None and not isinstance(edge.get("operator"), Mapping):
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

    # First build every raw graph, then enrich teaching edges from sibling
    # candidates.  This is necessary when the selected teaching path and the
    # solver's root provenance path use different formulas.
    _attach_teaching_edge_reasoning(enriched)
    for sample in enriched:
        graph = sample.get("reasoning_graph")
        if not isinstance(graph, Mapping):
            continue
        sample["teaching_reasoning_text"] = build_teaching_reasoning_text(
            sample,
            raw_graph=graph,
        )
        sample["reasoning_text"] = sample["teaching_reasoning_text"]
    payload["samples"] = enriched
    payload["reasoning_export"] = {
        "schema_version": "reasoning_dag_v1",
        "rule_catalog_validation": rule_check,
        "compute_evidence_replayed": replay_compute_evidence,
    }
    final_dataset_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sidecar = run_dir / "reasoning_export.json"
    sidecar.write_text(json.dumps({"dataset": str(final_dataset_path), "rule_catalog_validation": rule_check,
                                   "samples": [{"id": s.get("id"), "type": s.get("type"), "reasoning_graph": s.get("reasoning_graph"), "provenance_reasoning_text": s.get("provenance_reasoning_text"), "teaching_reasoning_text": s.get("teaching_reasoning_text"), "reasoning_text": s.get("reasoning_text"), "teaching_reasoning_graph": s.get("teaching_reasoning_graph"), "subgoal_planning_steps": s.get("subgoal_planning_steps")} for s in enriched]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"path": str(final_dataset_path), "sidecar": str(sidecar), "sample_count": len(enriched), "rule_catalog_validation": rule_check}
